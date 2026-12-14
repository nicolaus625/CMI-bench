"""exp-002 semantic audit (plan section 2, step 6): draw the 300-row risk-based sample from a classification run, and score
the two judges' verdicts.

    python -m cmi_exp.validity.audit draw  --run DIR --sources S1.json[,S2.json] --out DIR [--seed 20261210]
    python -m cmi_exp.validity.audit score --sample DIR/sample.jsonl --verdicts claude.jsonl,codex.jsonl --out DIR

Units (each a simple random sample of (model, task, row) without replacement from all its candidate rows):
  open_valid      120  VALID rows of MusicCaps, SDD, DSing, MTT and the four MTG tasks (missed refusals, meaningless text)
  closed_valid     60  VALID_CORRECT / VALID_WRONG rows of the closed-set tasks and GS_key (false matches; ARTICLE_A_KEY rows
                       are in this frame)
  refusal_dsing    20  REFUSAL rows of DSing (real lyrics taken for a refusal)
  refusal_other    40  REFUSAL rows of every other task
  no_or_multi      60  NO_ANSWER / MULTI_ANSWER rows of every task
draw writes frames/<unit>.jsonl (every candidate row), sample.jsonl (the drawn rows with model, task, row, question, response,
gold, primary, flags, answer; in a random order shared by both judges) and sample_for_judges.md (the same, for reading).
A verdict file has one line per sampled row: {"id", "agree": true/false, "class": the class the judge would give, "reason"}.
score reports, per unit and judge, the precision of the rule's class (agree / judged) with its Wilson 95% interval, the rows
where the two judges differ, and a flag on every unit below 90%.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path

from cmi_exp.validity import scorer_parse as sp

OPEN = ("MusicCaps", "SDD", "DSing", "MTT", "MTG_instrument", "MTG_genre", "MTG_emotion", "MTG_top50tags")
UNITS = [
    ("open_valid", 120, lambda t, p: t in OPEN and p == "VALID"),
    ("closed_valid", 60, lambda t, p: (t in sp.CLOSED or t == "GS_key") and p in ("VALID_CORRECT", "VALID_WRONG")),
    ("refusal_dsing", 20, lambda t, p: t == "DSing" and p == "REFUSAL"),
    ("refusal_other", 40, lambda t, p: t != "DSing" and p == "REFUSAL"),
    ("no_or_multi", 60, lambda t, p: p in ("NO_ANSWER", "MULTI_ANSWER")),
]


def wilson(k, n, z=1.959963984540054):
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def draw(args):
    run = Path(args.run)
    out = Path(args.out)
    (out / "frames").mkdir(parents=True, exist_ok=True)
    frames = {u: [] for u, _, _ in UNITS}
    for path in sorted(run.glob("*/*.jsonl")):
        for line in open(path, encoding="utf-8"):
            r = json.loads(line)
            for u, _, test in UNITS:
                if test(r["task"], r["primary"]):
                    frames[u].append(r)
    sample = []
    for k, (u, n, _) in enumerate(UNITS):
        frame = sorted(frames[u], key=lambda r: (r["model"], r["task"], r["row"]))
        with open(out / "frames" / f"{u}.jsonl", "w", encoding="utf-8") as f:
            for r in frame:
                f.write(json.dumps({x: r[x] for x in ("model", "task", "file", "row", "primary", "flags")}, ensure_ascii=False) + "\n")
        rng = random.Random(f"{args.seed}|{u}")
        chosen = rng.sample(frame, min(n, len(frame)))
        for r in chosen:
            sample.append({"unit": u, "frame_rows": len(frame), **r})
        print(f"{u}: frame {len(frame)} rows, drew {len(chosen)}")
    # the records themselves, for the judges, read as run.py reads them (the row of a new run is its test row, not its index)
    from cmi_exp.validity.run import files_of
    need = {(s["model"], s["task"]) for s in sample}
    recs_of = {}
    for src in (x for f in args.sources.split(",") if f for x in json.load(open(f, encoding="utf-8"))):
        if not any(m == src["model"] for m, _ in need):
            continue
        for task, _, recs in files_of(src):
            if (src["model"], task) in need:
                recs_of[(src["model"], task)] = {r["row"]: r for r in recs}
    rows = []
    for s in sample:
        rec = recs_of.get((s["model"], s["task"]), {}).get(s["row"])
        if rec is None:
            raise KeyError(f"no record for {s['model']}/{s['task']} row {s['row']}: give every sources file of the run")
        rows.append({**s, "question": rec.get("question"), "response": rec.get("response"), "gold": rec.get("correct_answer")})
    random.Random(f"{args.seed}|order").shuffle(rows)
    for i, r in enumerate(rows, 1):
        r["id"] = f"a{i:03d}"
    with open(out / "sample.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
    with open(out / "sample_for_judges.md", "w", encoding="utf-8") as f:
        f.write("# exp-002 semantic audit sample\n\nFor each row: does the rule's class match a careful human reading of the "
                "response, given the instruction? See the plan's appendix A for the classes.\n\n")
        for r in rows:
            f.write(f"## {r['id']} ({r['task']})\n\n- rule class: {r['primary']}; flags: {', '.join(r['flags']) or '-'}\n"
                    f"- parsed answer (format view): {json.dumps(r.get('answer'), ensure_ascii=False, default=str)[:300]}\n"
                    f"- gold: {json.dumps(r['gold'], ensure_ascii=False, default=str)[:300]}\n"
                    f"- instruction: {json.dumps(r['question'], ensure_ascii=False, default=str)[:600]}\n"
                    f"- response: {json.dumps(r['response'], ensure_ascii=False, default=str)[:1500]}\n\n")
    json.dump({"run": args.run, "seed": args.seed, "units": {u: {"frame": len(frames[u]), "drawn": min(n, len(frames[u]))}
                                                              for u, n, _ in UNITS}},
              open(out / "draw.json", "w"), indent=1)
    return 0


def score(args):
    sample = {json.loads(line)["id"]: json.loads(line) for line in open(args.sample, encoding="utf-8")}
    judges = {}
    for path in args.verdicts.split(","):
        judges[Path(path).stem] = {json.loads(line)["id"]: json.loads(line) for line in open(path, encoding="utf-8")}
    report = {"units": {}, "judges_differ": []}
    for u, _, _ in UNITS:
        ids = [i for i, s in sample.items() if s["unit"] == u]
        report["units"][u] = {}
        for j, v in judges.items():
            judged = [i for i in ids if i in v]
            k = sum(bool(v[i]["agree"]) for i in judged)
            lo, hi = wilson(k, len(judged))
            prec = k / len(judged) if judged else math.nan
            report["units"][u][j] = {"judged": len(judged), "agree": k, "precision": prec, "wilson_lo": lo, "wilson_hi": hi,
                                     "below_90": bool(judged) and prec < 0.9, "missing": len(ids) - len(judged)}
    names = list(judges)
    for i, s in sorted(sample.items()):
        vs = [judges[j].get(i) for j in names]
        if all(v is not None for v in vs) and len({bool(v["agree"]) for v in vs}) > 1:
            report["judges_differ"].append({"id": i, "unit": s["unit"], "task": s["task"], "primary": s["primary"],
                                            **{j: {"agree": judges[j][i]["agree"], "class": judges[j][i].get("class"),
                                                   "reason": judges[j][i].get("reason")} for j in names}})
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    json.dump(report, open(out / "audit_scores.json", "w"), indent=1, ensure_ascii=False)
    for u, d in report["units"].items():
        print(u, {j: f"{x['agree']}/{x['judged']} [{x['wilson_lo']:.2f}, {x['wilson_hi']:.2f}]" for j, x in d.items()})
    print(f"judges differ on {len(report['judges_differ'])} rows")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("draw")
    d.add_argument("--run", required=True)
    d.add_argument("--sources", required=True, help="the sources files the run was made from (comma-separated)")
    d.add_argument("--out", required=True)
    d.add_argument("--seed", type=int, default=20261210)
    s = sub.add_parser("score")
    s.add_argument("--sample", required=True)
    s.add_argument("--verdicts", required=True)
    s.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    return draw(args) if args.cmd == "draw" else score(args)


if __name__ == "__main__":
    sys.exit(main())
