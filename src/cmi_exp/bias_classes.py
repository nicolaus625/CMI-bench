"""exp-004 section 4.6: class differences of the single-label tasks (descriptive only).

    python -m cmi_exp.bias_classes --out OUT/classes --run qwen2=model/results/qwen2 ... --run qwen3_omni=DIR \\
        [--new-models qwen3_omni] [--B 2000]

Tasks: GTZAN and VocalSet_tech for every run that has them; Nsynth_instrument only for --new-models (the old outputs answered an
instruction whose label set differs); the four ArabAndalusian tasks for any run that has them (only the exp-001 run does).
A row is scored as evaluate.py's exclusive_multiclass_acc scores it: the classes it names are evaluate.matched_labels over
evaluate.candidate_labels (the classes listed in the instruction and the golds), and it is correct only when the true class,
and no other, is named. Its prediction is the one class named, else "none" (no class) or "several".
Per (model, task, class), classes.csv: n, correct, recall with a Wilson 95% interval, the rows predicting the class, precision,
the predicted and the true share; ArabAndalusian also a cluster bootstrap interval by recording (B draws), since one recording
gives many excerpts. classes.json per (model, task): accuracy, the shares of "none" and "several", the Spearman rho of class
recall with the class's train count (only where the task file has a train split and the counts differ: VocalSet_tech), and for
VocalSet_tech the recall per singer (the test set has 5 singers, too few to resample, so its Wilson intervals ignore singers).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from cmi_exp import use_repo_imports

use_repo_imports()

TASKS = {"GTZAN": "data/GTZAN/CMI_GTZAN.jsonl", "VocalSet_tech": "data/VocalSet/CMI_VocalSet_tech.jsonl",
         "Nsynth_instrument": "data/NSynth/CMI_Nsynth_instrument.jsonl",
         "ArabAndalusian_nawba": "data/arab_andalusian/CMI_ArabAndalusian_nawba.jsonl",
         "ArabAndalusian_tab": "data/arab_andalusian/CMI_ArabAndalusian_tab.jsonl",
         "ArabAndalusian_form": "data/arab_andalusian/CMI_ArabAndalusian_form.jsonl",
         "ArabAndalusian_mizan": "data/arab_andalusian/CMI_ArabAndalusian_mizan.jsonl"}
NEW_ONLY = ("Nsynth_instrument",)


def wilson(k, n, z=1.959964):
    if n == 0:
        return [None, None]
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [round(c - h, 6), round(c + h, 6)]


def predictions(ev, records):
    """(gold key, predicted key or "none"/"several", correct) per record, as exclusive_multiclass_acc decides."""
    golds = [ev._answer_str(r["correct_answer"]) for r in records]
    labels = ev.candidate_labels(records, golds)
    out = []
    for r, g in zip(records, golds):
        found = {ev._label_key(label) for label in ev.matched_labels(r["response"], labels.values())}
        gk = ev._label_key(g)
        pred = next(iter(found)) if len(found) == 1 else ("none" if not found else "several")
        out.append((gk, pred, found == {gk}))
    return out, {ev._label_key(label): label for label in labels.values()}


def train_counts(ev, task):
    c = Counter()
    for line in open(TASKS[task], encoding="utf-8"):
        r = json.loads(line)
        if r["split"][0] == "train":
            c[ev._label_key(ev._answer_str(r["output"]))] += 1
    return c


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--run", action="append", required=True)
    ap.add_argument("--new-models", default="qwen3_omni")
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20261210)
    args = ap.parse_args(argv)
    import evaluate as ev
    from cmi_exp import bias_data as bd
    from cmi_exp.bias_stats import spearman

    new = set(args.new_models.split(","))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows, summary = [], {}
    for spec in args.run:
        name, run_dir = spec.split("=", 1)
        for task in TASKS:
            if task in NEW_ONLY and name not in new:
                continue
            f = Path(run_dir) / f"{name}_{task}.jsonl"
            if not f.exists():
                continue
            for r in (records := bd.load_outputs(f)):
                r["response"] = ev.clean_response(r["response"]) if "response" in r else ""
            preds, names = predictions(ev, records)
            N = len(preds)
            by_class = defaultdict(list)
            for i, (g, p, ok) in enumerate(preds):
                by_class[g].append(i)
            pred_count = Counter(p for _, p, _ in preds)
            boot = None
            if task.startswith("ArabAndalusian"):
                recs = np.array([str(r["audioid"]) for r in records])
                units, inv = np.unique(recs, return_inverse=True)
                rng = np.random.default_rng([args.seed, sum(map(ord, task)), sum(map(ord, name))])
                boot = {}
                correct = np.array([ok for _, _, ok in preds], dtype=float)
                for g, idx in by_class.items():
                    boot[g] = []
                draws = rng.integers(0, len(units), size=(args.B, len(units)))
                for b in range(args.B):
                    w = np.bincount(draws[b], minlength=len(units))[inv].astype(float)
                    for g, idx in by_class.items():
                        den = w[idx].sum()
                        boot[g].append((w[idx] * correct[idx]).sum() / den if den > 0 else np.nan)
            recall = {}
            for g in sorted(by_class):
                idx = by_class[g]
                k = sum(preds[i][2] for i in idx)
                recall[g] = k / len(idx)
                row = {"model": name, "task": task, "class": names.get(g, g), "n": len(idx), "correct": k,
                       "recall": round(k / len(idx), 6), "wilson_lo": wilson(k, len(idx))[0], "wilson_hi": wilson(k, len(idx))[1],
                       "predicted": pred_count.get(g, 0),
                       "precision": round(k / pred_count[g], 6) if pred_count.get(g) else None,
                       "pred_share": round(pred_count.get(g, 0) / N, 6), "true_share": round(len(idx) / N, 6),
                       "boot_lo": None, "boot_hi": None}
                if boot is not None:
                    v = np.array(boot[g], dtype=float)
                    v = v[np.isfinite(v)]
                    row["boot_lo"], row["boot_hi"] = [round(float(x), 6) for x in np.percentile(v, [2.5, 97.5])]
                rows.append(row)
            s = {"rows": N, "accuracy": round(sum(ok for _, _, ok in preds) / N, 6),
                 "none_share": round(pred_count.get("none", 0) / N, 6), "several_share": round(pred_count.get("several", 0) / N, 6),
                 "classes": len(by_class), "file": str(f)}
            tc = train_counts(ev, task)
            if tc and len(set(tc[g] for g in by_class)) > 1:
                s["spearman_recall_train"] = spearman([recall[g] for g in sorted(by_class)], [tc[g] for g in sorted(by_class)])
                s["train_counts"] = {names.get(g, g): tc[g] for g in sorted(by_class)}
            if task == "VocalSet_tech":
                per = defaultdict(lambda: [0, 0])
                for r, (_, _, ok) in zip(records, preds):
                    singer = Path(str(r["audioid"])).name.split("_")[0]
                    per[singer][0] += ok
                    per[singer][1] += 1
                s["recall_by_singer"] = {k: {"n": v[1], "recall": round(v[0] / v[1], 6)} for k, v in sorted(per.items())}
            summary[f"{name}/{task}"] = s
            print(name, task, json.dumps({k: v for k, v in s.items() if k not in ("train_counts", "recall_by_singer")}), flush=True)
    with open(out / "classes.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (out / "classes.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    main()
