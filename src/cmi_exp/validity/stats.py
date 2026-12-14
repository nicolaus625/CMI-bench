"""exp-002 statistics (plan section 3) from one implementation's run (cmi_exp.validity.run output).

    python -m cmi_exp.validity.stats --runs DIR --sources S1.json[,S2.json] --out DIR [--new qwen3_omni,...] [--old m1,...]
                                     [--B 2000] [--B-pairs 10000] [--seed 20261210]

Rows are aligned to the task files' test rows: new runs carry the test row ("row"); a record of the repository's format is
matched, in file order, to the first test row not yet taken that has its audio path, its span when the record carries one
(audio_start and audio_end, as model/new_results does), and its gold answer; failing the gold answer, to the first such row
not yet taken (a gold mismatch). With complete files this is the (path, occurrence) match; spans and gold answers keep files
that skip rows (long spans, sampled subsets) aligned. The records' uuid is not used: in most new_results files it is not the
test row's. An old record's path matches a test row when the test row's path from the dataset folder on
("GTZAN/Data/...", after "data/") is a whole-component suffix of it, whatever prefix the run used ("../testdata/",
an absolute path). The deliverable rows are the test rows with one audio file and at most 300 s (exp-001's rule).
Outputs in DIR:
  cells.csv     per (model, task): test, deliverable, obtained (aligned deliverable rows), extra (aligned rows outside the
                deliverable ones), unaligned records, gold mismatches; the count of each primary class among the obtained rows;
                validity = valid / obtained with its cluster-bootstrap and Wilson 95% intervals, validity among deliverable
                rows (missing = invalid), format-error share, music-error share (VALID_WRONG / valid, single-answer tasks),
                parsed share (scorer view), mismatch (TASK_/INSTRUCTION_MISMATCH: the cell is kept out of families and pairs)
  flags.csv     per (model, task, flag): rows with the flag among the obtained rows
  decomposition.csv  per-row metrics (accuracy, key score, beat F, melody accuracy, WER, Lyra exact match): the official
                mean over the obtained rows = valid share x mean over valid rows + invalid share x mean over invalid rows
  families.csv  per (model, family): equal-weight mean validity of the family's tasks the model has (mismatched cells out),
                the tasks used, and its cluster-bootstrap interval (all tasks' source units resampled jointly)
  pairs.csv     per (new model, old model, family or task): the paired difference new - old on the rows both have, with
                the paired cluster-bootstrap interval (B-pairs draws)
  report.json   the settings, the unit counts, and every alignment problem
Resampling units (plan section 3): MTT clips by source track (the path without "-<start>-<end>.mp3"), GS_key clips by track
(without "-<n>.wav"), every other task by audio file (MedleyDB, Guzheng, DSing and SDD rows are spans of shared files; the
ArabAndalusian rows of a recording share its file); a family's draws resample the union of its tasks' units, so tasks that share recordings share weights.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from cmi_exp import ROOT

TASK_FILES = {
    "GTZAN": "data/GTZAN/CMI_GTZAN.jsonl", "VocalSet_tech": "data/VocalSet/CMI_VocalSet_tech.jsonl",
    "Nsynth_instrument": "data/NSynth/CMI_Nsynth_instrument.jsonl", "Nsynth_pitch": "data/NSynth/CMI_Nsynth_pitch.jsonl",
    "ArabAndalusian_nawba": "data/arab_andalusian/CMI_ArabAndalusian_nawba.jsonl",
    "ArabAndalusian_tab": "data/arab_andalusian/CMI_ArabAndalusian_tab.jsonl",
    "ArabAndalusian_form": "data/arab_andalusian/CMI_ArabAndalusian_form.jsonl",
    "ArabAndalusian_mizan": "data/arab_andalusian/CMI_ArabAndalusian_mizan.jsonl",
    "GS_key": "data/GS-key/CMI_GS_key.jsonl", "EMO_arousal": "data/EMO/CMI_EMO_arousal.jsonl",
    "EMO_valence": "data/EMO/CMI_EMO_valence.jsonl", "MTT": "data/MTT/CMI_MTT.jsonl",
    "MTG_instrument": "data/MTG/CMI_MTG_instrument.jsonl", "MTG_genre": "data/MTG/CMI_MTG_genre.jsonl",
    "MTG_emotion": "data/MTG/CMI_MTG_emotion.jsonl", "MTG_top50tags": "data/MTG/CMI_MTG_top50tags.jsonl",
    "gtzan_beat": "data/Beat-Transformer/CMI_gtzan_beat.jsonl", "gtzan_downbeat": "data/Beat-Transformer/CMI_gtzan_downbeat.jsonl",
    "ballroom_beat": "data/Beat-Transformer/CMI_ballroom_beat.jsonl",
    "ballroom_downbeat": "data/Beat-Transformer/CMI_ballroom_downbeat.jsonl", "MedleyDB": "data/MedleyDB/CMI_MedleyDB.jsonl",
    "Guzheng_Tech": "data/Guzheng/CMI_Guzheng_Tech.jsonl", "SongFormBench": "data/songformer/CMI_SongFormBench.jsonl",
    "MusicCaps": "data/MusicCaps/CMI_MusicCaps.jsonl", "SDD": "data/SDD/CMI_SDD.jsonl", "DSing": "data/DSing/CMI_DSing.jsonl",
    "Lyra_instrument": "data/lyra/CMI_Lyra_instrument.jsonl", "Lyra_genre": "data/lyra/CMI_Lyra_genre.jsonl",
    "Lyra_place": "data/lyra/CMI_Lyra_place.jsonl", "Lyra_dance": "data/lyra/CMI_Lyra_dance.jsonl",
}
FAMILIES = {
    "F1_closed": ["GTZAN", "VocalSet_tech", "Nsynth_instrument", "ArabAndalusian_nawba", "ArabAndalusian_tab",
                  "ArabAndalusian_form", "ArabAndalusian_mizan", "Lyra_dance"],
    "F2_single_value": ["GS_key", "Nsynth_pitch", "EMO_arousal", "EMO_valence"],
    "F3_open_tags": ["MTT", "MTG_instrument", "MTG_genre", "MTG_emotion", "MTG_top50tags", "Lyra_instrument", "Lyra_genre",
                     "Lyra_place"],
    "F4_temporal": ["gtzan_beat", "gtzan_downbeat", "ballroom_beat", "ballroom_downbeat", "MedleyDB", "Guzheng_Tech",
                    "SongFormBench"],
    "F5_free_text": ["MusicCaps", "SDD", "DSing"],
}
VALID = {"VALID", "VALID_CORRECT", "VALID_WRONG"}
CLASSES = ["EMPTY", "REFUSAL", "NO_ANSWER", "MULTI_ANSWER", "VALID_CORRECT", "VALID_WRONG", "VALID"]
SINGLE = set(FAMILIES["F1_closed"]) | {"GS_key", "Nsynth_pitch"}
ROW_METRIC = SINGLE | {"gtzan_beat", "gtzan_downbeat", "ballroom_beat", "ballroom_downbeat", "MedleyDB", "DSing",
                       "Lyra_instrument", "Lyra_genre", "Lyra_place"}
MAX_SECONDS = 300.0


def rel(path) -> str:
    """A task file's audio path from the dataset folder on: "data/GTZAN/x.wav" -> "GTZAN/x.wav"."""
    p = str(path)
    if not p.startswith("data/"):
        raise ValueError(f"task file path not under data/: {p!r}")
    return p[len("data/"):]


def suffixes(path):
    """Every whole-component suffix of a path, longest first."""
    parts = str(path).replace("\\", "/").split("/")
    return ["/".join(parts[k:]) for k in range(len(parts))]


def unit_key(task, rel_path):
    if task == "MTT":
        return re.sub(r"-\d+-\d+\.mp3$", "", rel_path)
    if task == "GS_key":
        return re.sub(r"-\d+\.wav$", "", rel_path)
    return rel_path


def test_rows(task):
    rows = []
    for line in open(ROOT / TASK_FILES[task], encoding="utf-8"):
        r = json.loads(line)
        if r["split"][0] != "test":
            continue
        deliverable = len(r["audio_path"]) == 1 and not (r["audio_end"] - r["audio_start"] > MAX_SECONDS)
        rp = rel(r["audio_path"][0])
        rows.append({"rel": rp, "unit": unit_key(task, rp), "gold": str(r["output"]).strip(), "deliverable": deliverable,
                     "span": (float(r["audio_start"]), float(r["audio_end"]))})
    return rows


def wilson(k, n, z=1.959963984540054):
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def draws(n_units, B, seed, name, chunk=250):
    """Multinomial bootstrap weights over n_units, B rows, in chunks (reproducible per name)."""
    for c in range(0, B, chunk):
        size = min(chunk, B - c)
        rng = np.random.default_rng([seed, c, sum(map(ord, name))])
        idx = rng.integers(0, n_units, size=(size, n_units))
        W = np.zeros((size, n_units))
        for b in range(size):
            W[b] = np.bincount(idx[b], minlength=n_units)
        yield W


def pct(a):
    a = np.asarray(a, dtype=float)
    a = a[np.isfinite(a)]
    return (float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))) if len(a) else (math.nan, math.nan)


def load_cells(runs_dir, sources):
    """{(model, task): {"rows": {test_row: run row}, "problems": Counter, "extra": n, "unaligned": n}}"""
    from cmi_exp.validity import scorer_parse as sp
    kinds = {s["model"]: s["kind"] for s in sources}
    tests = {}
    cells = {}
    for path in sorted(Path(runs_dir).glob("*/*.jsonl")):
        out = [json.loads(line) for line in open(path, encoding="utf-8")]
        if not out:
            continue
        model, task = out[0]["model"], out[0]["task"]
        if task not in TASK_FILES:
            continue
        if task not in tests:
            tests[task] = test_rows(task)
        tr = tests[task]
        info = {"rows": {}, "problems": Counter(), "extra": 0, "unaligned": 0}
        if kinds.get(model) == "old":
            src = sp.load_records(ROOT / out[0]["file"])
            by_rel = defaultdict(list)
            for i, t in enumerate(tr):
                by_rel[t["rel"]].append(i)
            taken = set()
            for o in out:
                rec = src[o["row"]]
                rp = next((x for x in suffixes(rec.get("audioid", "")) if x in by_rel), None)
                if rp is None:
                    info["unaligned"] += 1
                    continue
                free = [i for i in by_rel[rp] if i not in taken]
                if rec.get("audio_start") is not None and rec.get("audio_end") is not None:
                    span = (float(rec["audio_start"]), float(rec["audio_end"]))
                    free = [i for i in free if abs(tr[i]["span"][0] - span[0]) < 1e-6 and abs(tr[i]["span"][1] - span[1]) < 1e-6]
                if not free:
                    info["unaligned"] += 1
                    continue
                gold = str(rec.get("correct_answer", "")).strip()
                i = next((j for j in free if tr[j]["gold"] == gold), free[0])
                taken.add(i)
                if gold != tr[i]["gold"]:
                    info["problems"]["gold_mismatch"] += 1
                if tr[i]["deliverable"]:
                    info["rows"][i] = o
                else:
                    info["extra"] += 1
        else:
            for o in out:
                i = o["row"]
                if not 0 <= i < len(tr):
                    info["unaligned"] += 1
                elif tr[i]["deliverable"]:
                    info["rows"][i] = o
                else:
                    info["extra"] += 1
        cells[(model, task)] = info
    return cells, tests


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--sources", required=True, help="comma-separated sources files (as given to run.py)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--new", default="", help="comma-separated new models, compared with every old model")
    ap.add_argument("--old", default="", help="comma-separated models the new ones are compared with (default: every source "
                    "of kind old)")
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--B-pairs", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=20261210)
    args = ap.parse_args(argv)
    sources = [s for f in args.sources.split(",") for s in json.load(open(f, encoding="utf-8"))]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cells, tests = load_cells(args.runs, sources)
    models = sorted({m for m, _ in cells})
    old_models = [s["model"] for s in sources if s["kind"] == "old" and s["model"] in models]
    if args.old:
        keep = args.old.split(",")
        unknown = [m for m in keep if m not in models]
        if unknown:
            raise SystemExit(f"--old names models the runs do not have: {unknown}")
        old_models = [m for m in old_models if m in keep]
    new_models = [m for m in args.new.split(",") if m]

    # unit index per task, and per family (union)
    t_units = {}
    for task, tr in tests.items():
        keys = sorted({t["unit"] for t in tr})
        pos = {k: i for i, k in enumerate(keys)}
        t_units[task] = (len(keys), np.array([pos[t["unit"]] for t in tr]))
    f_units = {}
    for fam, tasks in FAMILIES.items():
        keys = sorted({t["unit"] for task in tasks if task in tests for t in tests[task]})
        pos = {k: i for i, k in enumerate(keys)}
        f_units[fam] = (len(keys), {task: np.array([pos[t["unit"]] for t in tests[task]]) for task in tasks if task in tests})

    def vectors(model, task):
        info = cells[(model, task)]
        idx = np.array(sorted(info["rows"]), dtype=int)
        valid = np.array([info["rows"][i]["primary"] in VALID for i in idx], dtype=float)
        return idx, valid

    def mismatch(model, task):
        rows = cells[(model, task)]["rows"].values()
        return any(("TASK_MISMATCH" in r["flags"]) or ("INSTRUCTION_MISMATCH" in r["flags"]) for r in rows)

    # ---- cells, flags, decomposition
    cell_rows, flag_rows, dec_rows = [], [], []
    boot = {}
    for task in sorted(tests):
        n_u, umap = t_units[task]
        ms = [m for m in models if (m, task) in cells]
        vecs = {m: vectors(m, task) for m in ms}
        acc = {m: [] for m in ms}
        for W in draws(n_u, args.B, args.seed, f"cell:{task}"):
            for m in ms:
                idx, valid = vecs[m]
                if len(idx) == 0:
                    continue
                w = W[:, umap[idx]]
                den = w.sum(1)
                with np.errstate(invalid="ignore", divide="ignore"):
                    acc[m].append((w @ valid) / den)
        for m in ms:
            info = cells[(m, task)]
            tr = tests[task]
            idx, valid = vecs[m]
            n_obt = len(idx)
            n_del = sum(t["deliverable"] for t in tr)
            cls = Counter(info["rows"][i]["primary"] for i in idx)
            k = int(valid.sum())
            lo, hi = pct(np.concatenate(acc[m])) if acc[m] else (math.nan, math.nan)
            wl, wh = wilson(k, n_obt)
            n_valid = k
            row = {"model": m, "task": task, "test_rows": len(tr), "deliverable": n_del, "obtained": n_obt,
                   "extra": info["extra"], "unaligned": info["unaligned"],
                   "gold_mismatch": info["problems"].get("gold_mismatch", 0),
                   **{c: cls.get(c, 0) for c in CLASSES},
                   "validity": k / n_obt if n_obt else math.nan, "validity_lo": lo, "validity_hi": hi,
                   "wilson_lo": wl, "wilson_hi": wh, "validity_of_deliverable": k / n_del if n_del else math.nan,
                   "format_error_share": 1 - k / n_obt if n_obt else math.nan,
                   "music_error_share": (cls.get("VALID_WRONG", 0) / n_valid if (task in SINGLE and n_valid) else math.nan),
                   "parsed_share": (sum(bool(info["rows"][i]["parsed"]) for i in idx) / n_obt) if n_obt else math.nan,
                   "units": n_u, "mismatch": mismatch(m, task)}
            cell_rows.append(row)
            boot[(m, task)] = row
            fl = Counter(f for i in idx for f in info["rows"][i]["flags"])
            for f, n in sorted(fl.items()):
                flag_rows.append({"model": m, "task": task, "flag": f, "rows": n, "share": n / n_obt})
            if task in ROW_METRIC and n_obt:
                sc = np.array([np.nan if info["rows"][i]["score"] is None else float(info["rows"][i]["score"]) for i in idx])
                ok = np.isfinite(sc)
                v = valid.astype(bool)
                dec_rows.append({"model": m, "task": task, "rows_scored": int(ok.sum()), "official_mean": float(np.mean(sc[ok])) if ok.any() else math.nan,
                                 "valid_share": float(v[ok].mean()) if ok.any() else math.nan,
                                 "mean_valid": float(np.mean(sc[ok & v])) if (ok & v).any() else math.nan,
                                 "mean_invalid": float(np.mean(sc[ok & ~v])) if (ok & ~v).any() else math.nan})

    # ---- families
    fam_rows = []
    for fam, tasks in FAMILIES.items():
        n_u, umaps = f_units[fam]
        for m in models:
            used = [t for t in tasks if (m, t) in cells and t in umaps and not mismatch(m, t) and cells[(m, t)]["rows"]]
            if not used:
                continue
            vecs = {t: vectors(m, t) for t in used}
            point = float(np.mean([vecs[t][1].mean() for t in used]))
            vals = []
            for W in draws(n_u, args.B, args.seed, f"family:{fam}"):
                per = []
                for t in used:
                    idx, valid = vecs[t]
                    w = W[:, umaps[t][idx]]
                    with np.errstate(invalid="ignore", divide="ignore"):
                        per.append((w @ valid) / w.sum(1))
                vals.append(np.mean(per, axis=0))
            lo, hi = pct(np.concatenate(vals))
            fam_rows.append({"model": m, "family": fam, "tasks": ";".join(used), "n_tasks": len(used), "validity": point,
                             "lo": lo, "hi": hi})

    # ---- paired differences, new - old, on the rows both have
    pair_rows = []
    for nm in new_models:
        for fam, tasks in FAMILIES.items():
            n_u, umaps = f_units[fam]
            comps = []
            for om in old_models:
                if om == nm:
                    continue
                used = [t for t in tasks if (nm, t) in cells and (om, t) in cells and t in umaps
                        and not mismatch(nm, t) and not mismatch(om, t)]
                common = {}
                for t in used:
                    a, b = cells[(nm, t)]["rows"], cells[(om, t)]["rows"]
                    idx = np.array(sorted(set(a) & set(b)), dtype=int)
                    if len(idx):
                        common[t] = (idx, np.array([a[i]["primary"] in VALID for i in idx], dtype=float),
                                     np.array([b[i]["primary"] in VALID for i in idx], dtype=float))
                if common:
                    comps.append((om, common))
            if not comps:
                continue
            acc = {om: {"fam": [], **{t: [] for t in common}} for om, common in comps}
            for W in draws(n_u, args.B_pairs, args.seed, f"pair:{nm}:{fam}"):
                for om, common in comps:
                    per = []
                    for t, (idx, va, vb) in common.items():
                        w = W[:, umaps[t][idx]]
                        den = w.sum(1)
                        with np.errstate(invalid="ignore", divide="ignore"):
                            d = (w @ va - w @ vb) / den
                        acc[om][t].append(d)
                        per.append(d)
                    acc[om]["fam"].append(np.mean(per, axis=0))
            for om, common in comps:
                pts = {t: float(va.mean() - vb.mean()) for t, (idx, va, vb) in common.items()}
                lo, hi = pct(np.concatenate(acc[om]["fam"]))
                pair_rows.append({"new": nm, "old": om, "unit": fam, "tasks": ";".join(common), "rows": sum(len(c[0]) for c in common.values()),
                                  "difference": float(np.mean(list(pts.values()))), "lo": lo, "hi": hi})
                for t, (idx, va, vb) in common.items():
                    lo, hi = pct(np.concatenate(acc[om][t]))
                    pair_rows.append({"new": nm, "old": om, "unit": t, "tasks": t, "rows": len(idx), "difference": pts[t],
                                      "lo": lo, "hi": hi})

    for name, rows in (("cells", cell_rows), ("flags", flag_rows), ("decomposition", dec_rows), ("families", fam_rows),
                       ("pairs", pair_rows)):
        if not rows:
            continue
        with open(out / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    report = {"runs": args.runs, "sources": args.sources, "B": args.B, "B_pairs": args.B_pairs, "seed": args.seed,
              "new_models": new_models, "old_models": old_models, "max_audio_seconds": MAX_SECONDS,
              "units": {t: t_units[t][0] for t in sorted(t_units)}, "family_units": {f: v[0] for f, v in f_units.items()},
              "alignment": {f"{m}/{t}": {"extra": c["extra"], "unaligned": c["unaligned"], **dict(c["problems"])}
                            for (m, t), c in sorted(cells.items()) if c["extra"] or c["unaligned"] or c["problems"]}}
    json.dump(report, open(out / "report.json", "w"), indent=1)
    print(f"{len(cell_rows)} cells, {len(fam_rows)} family rows, {len(pair_rows)} pair rows -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
