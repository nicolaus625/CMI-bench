"""Write task files holding a fixed sample of each task's deliverable test rows (exp-001's smoke and parity gate).

Rows are the task file's test records in file order (row = index among them), as in the full run. Only rows the full run
delivers are drawn: one audio file and at most --max-audio-seconds long by model/infer.py's rule (end - start). Per task,
random.Random(seed).sample(deliverable rows, n), written in row order, records unchanged, to <out>/<dataset folder>/<file name>
(so result files keep the task's name). --manifest gets, per task, the source file and its SHA-256, the drawn rows (row j of
the subset file is source row rows[j]) and the counts; the parity gate checks coverage against it.
--exclude <manifest> (repeatable) leaves out the rows an earlier manifest drew for the same task (a fresh sample for a
confirmation); the earlier manifest must name the same source file with the same SHA-256.

Usage: python -m cmi_exp.subset --n 10 --seed 0 --out /work/sub/parity --manifest parity_rows.json data/GTZAN/CMI_GTZAN.jsonl ...
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

from cmi_exp import use_repo_imports

use_repo_imports()

from adapters.common import load_test_records  # noqa: E402
from infer import _is_too_long_audio  # noqa: E402

from .runtools import sha256_file  # noqa: E402
from .vllm_infer import task_name  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("task_files", nargs="+")
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-audio-seconds", type=float, default=300.0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--exclude", action="append", default=[], help="an earlier manifest whose rows are not drawn again")
    args = ap.parse_args(argv)
    manifest = {"seed": args.seed, "n": args.n, "max_audio_seconds": args.max_audio_seconds, "tasks": {},
                "exclude": [{"manifest": e, "sha256": sha256_file(e)} for e in args.exclude]}
    earlier = [json.load(open(e, encoding="utf-8"))["tasks"] for e in args.exclude]
    for f in args.task_files:
        records = load_test_records(f)
        deliverable = [i for i, r in enumerate(records) if len(r["audio_path"]) == 1
                       and not _is_too_long_audio(r["audio_start"], r["audio_end"], args.max_audio_seconds)]
        used = set()
        for tasks in earlier:
            e = tasks.get(task_name(f))
            if e is None:
                continue
            if e["source_sha256"] != sha256_file(f):
                raise ValueError(f"{f}: an --exclude manifest drew from a different file ({e['source']}, {e['source_sha256']})")
            used.update(e["rows"])
        pool = [i for i in deliverable if i not in used]
        rows = sorted(random.Random(args.seed).sample(pool, min(args.n, len(pool))))
        dest = Path(args.out) / Path(f).parent.name / Path(f).name
        if dest.exists():
            raise FileExistsError(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        with open(dest, "w", encoding="utf-8") as fh:
            for i in rows:
                fh.write(json.dumps(records[i], ensure_ascii=False) + "\n")
        manifest["tasks"][task_name(f)] = {"source": f, "source_sha256": sha256_file(f), "subset": str(dest), "rows": rows,
                                           "test_rows": len(records), "deliverable_rows": len(deliverable),
                                           "excluded_rows": len(used & set(deliverable))}
        print(f"{dest}: rows {rows} of {len(pool)} deliverable rows not excluded ({len(deliverable)} deliverable, "
              f"{len(records)} test rows)", flush=True)
    Path(args.manifest).parent.mkdir(parents=True, exist_ok=True)
    with open(args.manifest, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
