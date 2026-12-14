"""Compare two format-view runs (cmi_exp.validity.run outputs) row by row (plan section 2, step 5).

    python -m cmi_exp.validity.compare A_DIR B_DIR --out DIR

Joins the rows on (model, task, row) and checks that both runs read the same files. Writes DIR/agreement.json:
  - overall agreement on the primary class, Cohen's kappa, and the confusion matrix (A's class x B's class);
  - per (model, task) cell: rows, agreement, kappa;
  - per flag: rows where only A has it, only B has it, both (the flags are reported, not gated);
  - the gate: overall >= 0.99 and every cell >= 0.97.
and DIR/disagreements.jsonl, every row whose primary class or flag set differs, with the response, for adjudication.
Exit 0 when the gate passes and the two runs cover the same rows.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from cmi_exp import ROOT
from cmi_exp.validity import scorer_parse as sp


def load(run_dir):
    rows = {}
    for path in sorted(Path(run_dir).glob("*/*.jsonl")):
        for line in open(path, encoding="utf-8"):
            r = json.loads(line)
            rows[(r["model"], r["task"], r["row"])] = r
    return rows


def kappa(pairs):
    n = len(pairs)
    if n == 0:
        return None
    po = sum(a == b for a, b in pairs) / n
    ca, cb = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    pe = sum(ca[k] * cb.get(k, 0) for k in ca) / n / n
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--out", required=True)
    ap.add_argument("--overall", type=float, default=0.99)
    ap.add_argument("--cell", type=float, default=0.97)
    args = ap.parse_args(argv)
    A, B = load(args.a), load(args.b)
    only_a, only_b = sorted(set(A) - set(B)), sorted(set(B) - set(A))
    keys = sorted(set(A) & set(B))
    file_mismatch = [k for k in keys if A[k]["file"] != B[k]["file"]]
    pairs = [(A[k]["primary"], B[k]["primary"]) for k in keys]
    cells = defaultdict(list)
    for k, p in zip(keys, pairs):
        cells[f"{k[0]}/{k[1]}"].append(p)
    flag_stats = defaultdict(Counter)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cache = {}
    n_dis = 0
    with open(out / "disagreements.jsonl", "w", encoding="utf-8") as f:
        for k in keys:
            a, b = A[k], B[k]
            fa, fb = set(a["flags"]), set(b["flags"])
            for fl in fa | fb:
                flag_stats[fl]["both" if fl in fa and fl in fb else "only_a" if fl in fa else "only_b"] += 1
            if a["primary"] != b["primary"] or fa != fb:
                n_dis += 1
                if a["file"] not in cache:
                    cache[a["file"]] = sp.load_records(ROOT / a["file"])
                rec = cache[a["file"]][k[2]] if k[2] < len(cache[a["file"]]) else {}
                f.write(json.dumps({"model": k[0], "task": k[1], "row": k[2], "file": a["file"],
                                    "a": {"primary": a["primary"], "flags": a["flags"], "answer": a.get("answer")},
                                    "b": {"primary": b["primary"], "flags": b["flags"], "answer": b.get("answer")},
                                    "response": rec.get("response"), "correct_answer": rec.get("correct_answer")},
                                   ensure_ascii=False, default=str) + "\n")
    agree = sum(a == b for a, b in pairs) / len(pairs) if pairs else None
    cell_rows = {c: {"rows": len(p), "agreement": sum(a == b for a, b in p) / len(p), "kappa": kappa(p)}
                 for c, p in sorted(cells.items())}
    confusion = Counter(f"{a} | {b}" for a, b in pairs)
    gate = (agree is not None and agree >= args.overall and all(v["agreement"] >= args.cell for v in cell_rows.values())
            and not only_a and not only_b and not file_mismatch)
    report = {"a": args.a, "b": args.b, "rows": len(keys), "only_a": len(only_a), "only_b": len(only_b),
              "file_mismatch": len(file_mismatch), "agreement": agree, "kappa": kappa(pairs),
              "rows_with_any_difference": n_dis, "confusion": dict(sorted(confusion.items())),
              "cells": cell_rows, "cells_below": [c for c, v in cell_rows.items() if v["agreement"] < args.cell],
              "flags": {fl: dict(c) for fl, c in sorted(flag_stats.items())}, "gate": gate}
    json.dump(report, open(out / "agreement.json", "w"), indent=1)
    print(json.dumps({k: report[k] for k in ("rows", "only_a", "only_b", "file_mismatch", "agreement", "kappa",
                                              "rows_with_any_difference", "cells_below", "gate")}, indent=1))
    return 0 if gate else 1


if __name__ == "__main__":
    sys.exit(main())
