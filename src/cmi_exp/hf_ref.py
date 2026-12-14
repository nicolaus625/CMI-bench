"""The repo's own transformers path as exp-001's parity reference: the repo adapter's predict() on every row of the given task
files (row = index among the file's test records, as in the vLLM runner), under one model load, files in the order given.

Decoding is the adapter's, made explicitly greedy and observed: the model's generate() gets the forced greedy keyword
(qwen3_omni: thinker_do_sample=False; the pinned generation_config samples nothing, so this changes no output) and, per row,
the new token ids, their count, whether the call ended at EOS or at its token cap and its seconds go to
<output-dir>/<model>_meta/<model>_<task>.gen.jsonl (with the run's identity and per-task summaries). Results (the repo's JSON
list, plus `row`) go to <output-dir>/<model>/<model>_<task>.jsonl after every row, so a time limit keeps what was done; a rerun
resumes only an identical run (same files, model, decoding). The exit code is nonzero when a row failed or was
skipped, so a partial reference never passes as a whole one.

Usage: python -m cmi_exp.hf_ref --model qwen3_omni --model-path /work/models/qwen3_omni --output-dir /work/out/hf_ref f1.jsonl ...
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from cmi_exp import use_repo_imports

use_repo_imports()

from adapters.base import get_adapter_class  # noqa: E402
from adapters.common import load_test_records, resolve_audio_path  # noqa: E402
from infer import _is_too_long_audio, _write_results_atomic  # noqa: E402

from .runtools import GreedyCapture, append_jsonl, check_identity, generation_settings, read_jsonl, sha256_file  # noqa: E402
from .vllm_infer import log, task_name  # noqa: E402

# model -> (forced greedy keyword, token cap of the adapter's call, EOS ids that end it)
DECODING = {"qwen3_omni": ({"thinker_do_sample": False}, 1024, (151645,))}


def placement(model) -> str:
    """Where the model's modules went (device_map="auto") and what the GPUs report about reaching each other: a model split over
    two GPUs copies activations between them, directly where peer access is reported (seen in exp-001 on one GPU pair)."""
    import os
    from collections import Counter

    import torch

    n = torch.cuda.device_count()
    peer = {f"{i}->{j}": bool(torch.cuda.can_device_access_peer(i, j)) for i in range(n) for j in range(n) if i != j}
    where = dict(Counter(str(v) for v in (getattr(model, "hf_device_map", None) or {}).values()))
    return json.dumps({"modules_per_device": where, "peer_access_reported": peer, "LD_PRELOAD": os.environ.get("LD_PRELOAD", "")})


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("task_files", nargs="+")
    ap.add_argument("--model", required=True, choices=sorted(DECODING))
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--max-audio-seconds", type=float, default=300.0)
    args = ap.parse_args(argv)
    out_dir = Path(args.output_dir) / args.model
    meta_dir = Path(args.output_dir) / f"{args.model}_meta"
    forced, cap, eos = DECODING[args.model]
    check_identity(meta_dir / "identity.json", {
        "model": args.model, "model_path": args.model_path, "forced": forced, "cap": cap, "eos": list(eos),
        "max_audio_seconds": args.max_audio_seconds,
        "files": {task_name(f): sha256_file(f) for f in args.task_files}})
    t0 = time.time()
    adapter = get_adapter_class(args.model)(model_path=args.model_path, device_map="auto", torch_dtype="auto").load()
    cap_gen = GreedyCapture(adapter.model, forced, cap, eos)
    settings = {"top": generation_settings(adapter.model), "thinker": generation_settings(getattr(adapter.model, "thinker", None))}
    log(f"LOADED {args.model} in {time.time() - t0:.0f}s; generation settings {json.dumps(settings, default=str)}; forced {forced}")
    log(f"DEVICES {placement(adapter.model)}")
    status = 0
    for f in args.task_files:
        t1 = time.time()
        task = task_name(f)
        res_path = out_dir / f"{args.model}_{task}.jsonl"
        meta_path = meta_dir / f"{args.model}_{task}.gen.jsonl"
        records = load_test_records(f)
        done = {m["row"]: m for m in read_jsonl(meta_path)}
        failed, skipped = [], []
        for i, rec in enumerate(records):
            if i in done:
                continue
            if len(rec["audio_path"]) != 1 or _is_too_long_audio(rec["audio_start"], rec["audio_end"], args.max_audio_seconds):
                skipped.append(i)
                continue
            try:
                t_row = time.time()
                response = adapter.predict(prompt=rec["instruction"], audio_path=resolve_audio_path(rec["audio_path"][0]),
                                           start=rec["audio_start"], end=rec["audio_end"])
                gen = cap_gen.take()
                gen["seconds"] = round(time.time() - t_row, 2)
                log(f"ROW {task} {i}: {gen['n_output_tokens']} tokens, {gen['finish_reason']}, {gen['seconds']}s")
            except Exception as exc:
                failed.append({"row": i, "audio": rec["audio_path"][0], "error": f"{type(exc).__name__}: {exc}"})
                log(f"FAILED {task} row {i}: {type(exc).__name__}: {exc}")
                cap_gen.last = None
                continue
            r = {"question": rec["instruction"], "response": response, "correct_answer": rec["output"], "uuid": rec.get("uuid", ""),
                 "audioid": rec["audio_path"][0], "audio_start": rec["audio_start"], "audio_end": rec["audio_end"], "other": "",
                 "row": i}
            m = {"row": i, "result": r, **gen}
            append_jsonl(meta_path, [m])
            done[i] = m
            _write_results_atomic(str(res_path), [done[k]["result"] for k in sorted(done)])
        _write_results_atomic(str(res_path), [done[k]["result"] for k in sorted(done)])
        summary = {"file": f, "file_sha256": sha256_file(f), "rows": len(records), "results": len(done), "failed": failed,
                   "skipped_rows": skipped, "seconds": round(time.time() - t1, 1)}
        with open(meta_dir / f"{args.model}_{task}.summary.json", "w") as fh:
            json.dump(summary, fh, indent=1)
        print("TASK " + json.dumps({k: v for k, v in summary.items() if k != "failed"} | {"failed": len(failed)}), flush=True)
        status = status or int(bool(failed or skipped))
    return status


if __name__ == "__main__":
    sys.exit(main())
