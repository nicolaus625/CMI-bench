"""Coverage and sanity scores of one model's result files (exp-001 steps 5 and 6).

Coverage: for every task file, the result file <results>/<model>_<task>.jsonl must hold exactly the task's deliverable rows
(one audio file and at most --max-audio-seconds by model/infer.py's rule), in row order, each with its record's audio path,
span and reference, and (rows of the p0 arm, or without an arm field) its instruction. The count per task and in all is
reported; any difference is an error.
Scores, offline, with evaluate.py's own functions: multi-label tasks (MTT and the four MTG tasks) only the GTE-Qwen2 ROC-AUC and
PR-AUC (evaluate.multi_label_bert(..., embed="gte"), the metric of the paper's Table V); its BERTScore branch, which reloads
roberta-large for every row, is not run. Every other task through evaluate.evaluate_data, whose printed lines are kept.
--arm-of MODEL_KEY:ARM keeps only the task files the exp-003 arm is run on (prompts.yaml; p2a only where p2 rewords).
Writes <out>/coverage.json, <out>/scores.json (the printed lines per task and the GTE values) and logs as it goes.

Usage: python -m cmi_exp.score --results <dir> --model qwen3_omni --out <dir> data/.../CMI_x.jsonl ...
"""
from __future__ import annotations

import argparse
import ast
import contextlib
import io
import json
import sys
import time
from pathlib import Path

from cmi_exp import ROOT, use_repo_imports

use_repo_imports()

from adapters.common import load_test_records  # noqa: E402
from infer import _is_too_long_audio  # noqa: E402

from .vllm_infer import log, task_name  # noqa: E402

MULTI = ("MTT", "MTG_instrument", "MTG_genre", "MTG_emotion", "MTG_top50tags")


def top50_tags() -> list[str]:
    """The tag list evaluate.evaluate_data writes inline for MTG_top50tags, read from the repository's evaluate.py."""
    seg = (ROOT / "evaluate.py").read_text(encoding="utf-8").split('task == "MTG_top50tags":', 1)[1]
    tags = ast.literal_eval(seg[seg.index("["):seg.index("]") + 1])
    if len(tags) != 50 or len(set(tags)) != 50:
        raise RuntimeError(f"MTG_top50tags: {len(tags)} tags read from evaluate.evaluate_data")
    return tags


def tag_list(task: str, ev) -> list[str]:
    """The tag lists evaluate.evaluate_data passes to multi_label_bert (which sorts them)."""
    import numpy as np
    return {"MTT": lambda: list(np.load("data/MTT/tags.npy")), "MTG_instrument": lambda: list(ev.instrument_set),
            "MTG_genre": lambda: list(ev.genre_set), "MTG_emotion": lambda: list(ev.emotion_set),
            "MTG_top50tags": top50_tags}[task]()


def coverage(task_file: str, results: list[dict], max_audio_seconds: float) -> dict:
    records = load_test_records(task_file)
    rows = [i for i, r in enumerate(records) if len(r["audio_path"]) == 1
            and not _is_too_long_audio(r["audio_start"], r["audio_end"], max_audio_seconds)]
    bad = []
    if len(results) != len(rows):
        bad.append(f"{len(results)} results for {len(rows)} deliverable rows")
    for k, (i, r) in enumerate(zip(rows, results)):
        rec = records[i]
        p0 = r.get("arm", "p0") == "p0"
        want = (rec["audio_path"][0], rec["audio_start"], rec["audio_end"], rec["instruction"] if p0 else None, rec["output"])
        got = (r.get("audioid"), r.get("audio_start"), r.get("audio_end"), r.get("question") if p0 else None, r.get("correct_answer"))
        if want != got:
            bad.append(f"result {k} is not row {i}")
            if len(bad) > 5:
                break
    return {"test_rows": len(records), "deliverable_rows": len(rows), "results": len(results), "problems": bad}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("task_files", nargs="+")
    ap.add_argument("--results", required=True, help="the folder of <model>_<task>.jsonl")
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-audio-seconds", type=float, default=300.0)
    ap.add_argument("--coverage-only", action="store_true")
    ap.add_argument("--arm-of", default=None, help="MODEL_KEY:ARM: only the task files that exp-003 arm is run on")
    args = ap.parse_args(argv)
    if args.arm_of:
        from .prompts import PromptBook
        key, arm = args.arm_of.split(":")
        book = PromptBook()
        kept = [f for f in args.task_files if book.arm_applies(arm, key, task_name(f))]
        log(f"--arm-of {args.arm_of}: {len(kept)} of {len(args.task_files)} task files ({[task_name(f) for f in kept]})")
        args.task_files = kept
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cov, data = {}, {}
    for f in args.task_files:
        task = task_name(f)
        path = Path(args.results) / f"{args.model}_{task}.jsonl"
        results = json.load(open(path, encoding="utf-8")) if path.exists() else []
        cov[task] = coverage(f, results, args.max_audio_seconds)
        data[task] = results
        log(f"coverage {task}: {cov[task]['results']}/{cov[task]['deliverable_rows']} {cov[task]['problems'][:2]}")
    total = {"deliverable_rows": sum(c["deliverable_rows"] for c in cov.values()), "results": sum(c["results"] for c in cov.values()),
             "tasks_with_problems": sorted(t for t, c in cov.items() if c["problems"])}
    json.dump({"total": total, "tasks": cov}, open(out / "coverage.json", "w"), indent=1)
    log(f"COVERAGE {json.dumps(total)}")
    if args.coverage_only:
        return 1 if total["tasks_with_problems"] else 0

    import evaluate as ev
    if Path(ev.__file__).resolve() != ROOT / "evaluate.py":
        raise RuntimeError(f"evaluate was imported from {ev.__file__}, not the repository's evaluate.py")
    scores = {}
    for task, results in data.items():
        if not results:
            continue
        t0 = time.time()
        for r in results:          # as evaluate.load_result_file does before scoring
            if "response" in r:
                r["response"] = ev.clean_response(r["response"])
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                if task in MULTI:
                    v = ev.multi_label_bert(results, tag_list(task, ev), embed="gte")
                    print(f"{args.model}_{task} GTE-Qwen\n ROC-AUC: {v['ROC-AUC']:.4f}\n PR-AUC: {v['PR-AUC']:.4f}")
                else:
                    ev.evaluate_data(args.model, task, results)
            scores[task] = {"printed": buf.getvalue().strip().splitlines()[-12:], "seconds": round(time.time() - t0, 1)}
        except Exception as exc:  # noqa: BLE001
            scores[task] = {"error": f"{type(exc).__name__}: {exc}", "printed": buf.getvalue().strip().splitlines()[-12:]}
        log(f"=== {task}\n" + "\n".join(scores[task]["printed"]) + (f"\nERROR {scores[task]['error']}" if "error" in scores[task] else ""))
        json.dump(scores, open(out / "scores.json", "w"), indent=1, ensure_ascii=False)
    return 1 if total["tasks_with_problems"] or any("error" in s for s in scores.values()) else 0


if __name__ == "__main__":
    sys.exit(main())
