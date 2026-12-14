"""Step 1 of exp-004: reproduce Fig. 3 of the paper with the b4034f2 gold (substring), then recompute it with the exact gold.

    python -m cmi_exp.bias_repro --scores OUT/scores/bge --targets configs/exp-004-bias-frequency/fig3_targets.json --out OUT/repro

Each bar of Fig. 3 is, as in prejudice_evaluate.py, roc_auc_score and average_precision_score of one label column over all records
of the model's result file, in percent; the "All-*" bars are the macro averages over the task's whole label list. The gate passes
when all 108 numbers are within --tol points of the figure; the exit code is 1 when it fails.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

SECTIONS = {"All-instrument": "MTG_instrument", "All-Genre": "MTG_genre", "All-Tag": "MTT"}


def bars(categories):
    """(category, task, label or None for the macro bar), in the figure's order: each "All-*" opens its task's section."""
    task = None
    for c in categories:
        if c in SECTIONS:
            task = SECTIONS[c]
            yield c, task, None
        else:
            yield c, task, c.lower()


def values(npz, gold_key, label):
    Y, S, labs = npz[gold_key], npz["S"], list(npz["labels"])
    if label is None:
        return 100 * roc_auc_score(Y, S, average="macro"), 100 * average_precision_score(Y, S, average="macro"), None
    j = labs.index(label)
    return (100 * roc_auc_score(Y[:, [j]], S[:, [j]], average="macro"),
            100 * average_precision_score(Y[:, [j]], S[:, [j]], average="macro"), int(Y[:, j].sum()))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", required=True)
    ap.add_argument("--targets", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tol", type=float, default=1.0)
    args = ap.parse_args(argv)
    targets = json.loads(Path(args.targets).read_text())
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows, worst = [], 0.0
    for model, t in targets["models"].items():
        for cat, task, label in bars(targets["categories"]):
            npz = np.load(Path(args.scores) / f"{model}__{task}.npz")
            roc_o, pr_o, n_o = values(npz, "Y_sub", label)
            roc_e, pr_e, n_e = values(npz, "Y_exact", label)
            d_roc, d_pr = roc_o - t[cat]["roc_auc"], pr_o - t[cat]["pr_auc"]
            worst = max(worst, abs(d_roc), abs(d_pr))
            rows.append({"model": model, "category": cat, "task": task,
                         "fig_roc": t[cat]["roc_auc"], "old_roc": round(roc_o, 2), "d_roc": round(d_roc, 2),
                         "fig_pr": t[cat]["pr_auc"], "old_pr": round(pr_o, 2), "d_pr": round(d_pr, 2),
                         "n_pos_old": n_o, "exact_roc": round(roc_e, 2), "exact_pr": round(pr_e, 2), "n_pos_exact": n_e,
                         "change_roc": round(roc_e - roc_o, 2), "change_pr": round(pr_e - pr_o, 2)})
    passed = worst <= args.tol
    (out / "fig3_repro.json").write_text(json.dumps({"tol": args.tol, "max_abs_diff": round(worst, 3), "passed": passed,
                                                     "rows": rows}, indent=1))
    cols = list(rows[0])
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join("" if r[c] is None else str(r[c]) for c in cols) + " |" for r in rows]
    (out / "fig3_repro.md").write_text("\n".join(lines) + "\n")
    print(f"max |diff| = {worst:.3f} points; gate {'PASSED' if passed else 'FAILED'} (tol {args.tol})")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
