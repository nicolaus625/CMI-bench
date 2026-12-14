"""exp-002: the final classification from two implementations' runs (plan section 2, step 5: disagreements are adjudicated).

    python -m cmi_exp.validity.finalize --a RUN_A --b RUN_B --adjudications ADJ.jsonl --out DIR

Rows are joined on (model, task, row). Where the two primary classes agree, the row is A's (its flags and answer). Where they
differ, an adjudication decides; each line of ADJ.jsonl is one of
  {"model", "task", "row", "take": "a" | "b", "reason"}                   one row
  {"pattern": {"task"?, "model"?, "a": A's class, "b": B's class}, "take": "a" | "b", "reason"}
                                                                           every disagreeing row that matches (a decision
                                                                           about one rule's reading, taken on every row it
                                                                           covers)
A row decision wins over a pattern; two patterns that both match a row must agree. A disagreeing row that no line decides
stops the run (the list of them is written to DIR/undecided.jsonl), unless --allow-undecided, which keeps A's row and marks
it. Output: DIR/<model>/<task>.jsonl in run.py's layout, each row with "decided_by" (agree, row, pattern or undecided) and
"source" (a or b); DIR/finalize.json with the counts.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path


def read(path):
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--adjudications", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--allow-undecided", action="store_true")
    args = ap.parse_args(argv)
    adj = read(args.adjudications) if Path(args.adjudications).exists() else []
    by_row = {(x["model"], x["task"], x["row"]): x for x in adj if "pattern" not in x}
    patterns = [x for x in adj if "pattern" in x]
    a_dir, b_dir, out = Path(args.a), Path(args.b), Path(args.out)
    files_a = {p.relative_to(a_dir) for p in a_dir.glob("*/*.jsonl")}
    files_b = {p.relative_to(b_dir) for p in b_dir.glob("*/*.jsonl")}
    if files_a != files_b:
        raise SystemExit(f"the runs cover different files: only A {sorted(map(str, files_a - files_b))[:5]}, "
                         f"only B {sorted(map(str, files_b - files_a))[:5]}")
    counts, undecided, used = Counter(), [], Counter()
    for rel in sorted(files_a):
        ra = {r["row"]: r for r in read(a_dir / rel)}
        rb = {r["row"]: r for r in read(b_dir / rel)}
        if set(ra) != set(rb):
            raise SystemExit(f"{rel}: the runs have different rows")
        rows = []
        for i in sorted(ra):
            a, b = ra[i], rb[i]
            if a["primary"] == b["primary"]:
                rows.append({**a, "decided_by": "agree", "source": "a"})
                counts["agree"] += 1
                continue
            key = (a["model"], a["task"], i)
            take, how = None, None
            if key in by_row:
                take, how = by_row[key]["take"], "row"
                used[f"row:{key}"] += 1
            else:
                hits = [p for p in patterns if p["pattern"]["a"] == a["primary"] and p["pattern"]["b"] == b["primary"]
                        and p["pattern"].get("task", a["task"]) == a["task"] and p["pattern"].get("model", a["model"]) == a["model"]]
                takes = {p["take"] for p in hits}
                if len(takes) > 1:
                    raise SystemExit(f"{key}: patterns disagree: {hits}")
                if hits:
                    take, how = hits[0]["take"], "pattern"
                    for p in hits:
                        used[json.dumps(p["pattern"], sort_keys=True)] += 1
            if take is None:
                undecided.append({"model": a["model"], "task": a["task"], "row": i, "a": a["primary"], "b": b["primary"],
                                  "a_flags": a["flags"], "b_flags": b["flags"]})
                rows.append({**a, "decided_by": "undecided", "source": "a"})
                counts["undecided"] += 1
                continue
            src = a if take == "a" else b
            rows.append({**src, "decided_by": how, "source": take})
            counts[f"{how}:{take}"] += 1
        dest = out / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        with open(dest, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "undecided.jsonl", "w", encoding="utf-8") as f:
        for u in undecided:
            f.write(json.dumps(u, ensure_ascii=False) + "\n")
    json.dump({"a": args.a, "b": args.b, "adjudications": args.adjudications, "counts": dict(counts),
               "adjudications_used": dict(used), "undecided": len(undecided)}, open(out / "finalize.json", "w"), indent=1)
    print(dict(counts))
    if undecided and not args.allow_undecided:
        print(f"{len(undecided)} disagreeing rows have no decision: {out / 'undecided.jsonl'}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
