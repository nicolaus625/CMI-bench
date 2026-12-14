"""Response-by-label score matrices of each (model, task) for the bias analysis (exp-004), from bias_embed's cache.

    python -m cmi_exp.bias_scores --emb OUT/bge --out OUT/scores/bge --run flamingo=model/results/flamingo ...

For every result file, in file order (the order prejudice_evaluate.py reads it): S, the score of each record against each label
(bge: the script's fp16 cosine, label by label; gte: evaluate.py's query·label × 100); Y_sub and Y_exact, the gold of the record's own
correct_answer under the b4034f2 substring test and the exact comma-separated tags; row, the test row the record aligns to (-1 when
none). Per task: tests/<task>.npz with the test rows' exact gold, source-track ids and train counts. Alignment reports go to
alignment.json.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from cmi_exp import bias_data as bd
from cmi_exp.bias_embed import bge_cos_pairwise, result_file


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb", required=True, help="the <out>/<scorer> folder of bias_embed")
    ap.add_argument("--out", required=True)
    ap.add_argument("--run", action="append", required=True)
    ap.add_argument("--tasks", default=",".join(bd.TASKS))
    args = ap.parse_args(argv)
    emb_dir, out = Path(args.emb), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    scorer = json.loads((emb_dir / "manifest.json").read_text())["scorer"]
    index = {json.loads(line): i for i, line in enumerate(open(emb_dir / "texts.jsonl", encoding="utf-8"))}
    emb = np.load(emb_dir / "emb.npy", mmap_mode="r")
    tasks = args.tasks.split(",")
    reports = {}
    for task in tasks:
        labs = bd.labels(task)
        assert json.loads((emb_dir / "labels" / f"{task}.json").read_text()) == labs, task
        lab_emb = np.load(emb_dir / "labels" / f"{task}.npy")
        rows = bd.test_rows(task)
        tc = bd.train_counts(task)
        np.savez_compressed(out / f"test_{task}.npz", labels=np.array(labs),
                            Y=np.array([bd.gold_exact(r["gold"], labs) for r in rows], dtype=np.int8),
                            track=np.array([r["track"] for r in rows]), rel=np.array([r["rel"] for r in rows]),
                            train=np.array([tc[label] for label in labs], dtype=np.int64))
        cache = {}
        for spec in args.run:
            name, run_dir = spec.split("=", 1)
            f = result_file(run_dir, name, task)
            records = bd.load_outputs(f)
            aligned, report = bd.align(task, records)
            row_of = {id(rec): i for i, rec in enumerate(aligned) if rec is not None}
            S = np.empty((len(records), len(labs)), dtype=np.float64)
            for k, rec in enumerate(records):
                t = index[bd.response_text(rec)]
                if t not in cache:
                    if scorer == "bge":
                        cache[t] = np.asarray(bge_cos_pairwise(np.asarray(emb[t]), lab_emb), dtype=np.float64)
                    else:
                        cache[t] = (np.asarray(emb[t], dtype=np.float32) @ lab_emb.astype(np.float32).T).astype(np.float64) * 100
                S[k] = cache[t]
            np.savez_compressed(out / f"{name}__{task}.npz", S=S, labels=np.array(labs),
                                Y_sub=np.array([bd.gold_substring(r["correct_answer"], labs) for r in records], dtype=np.int8),
                                Y_exact=np.array([bd.gold_exact(r["correct_answer"], labs) for r in records], dtype=np.int8),
                                row=np.array([row_of.get(id(r), -1) for r in records], dtype=np.int64))
            reports[f"{name}/{task}"] = {"file": str(f), **report}
            print(name, task, report, flush=True)
    (out / "alignment.json").write_text(json.dumps(reports, indent=1))


if __name__ == "__main__":
    main()
