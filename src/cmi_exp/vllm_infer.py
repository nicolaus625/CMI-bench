"""vLLM inference for the Qwen Omni models with exactly the repo adapter's inputs (exp-001, exp-003).

Per record, as model/adapters/hf_audio.py does for qwen3_omni: the waveform from data_loader.load_audio (mono mean, crop to
[audio_start, audio_end], resample to the processor's rate), the conversation [system?, user: audio then text] rendered by
the HF processor's chat template, greedy decoding with at most --max-tokens new tokens, stopping at <|im_end|> (151645), the
new tokens decoded by the HF processor (skip_special_tokens=True, clean_up_tokenization_spaces=False) and passed through
normalize_generation_text.

Audio frames: vLLM pads a waveform to a whole number of hops (160 samples) before its HF processor call and counts frames on
the padded length, while the HF path (Whisper feature extractor) drops the last partial hop: for a length that is not a whole
number of hops vLLM gets one frame more, and then possibly one audio token more, than the repo's HF path. The waveform is
therefore cut to whole hops (at most 159 samples, under 10 ms, at the end) before it goes to vLLM, which gives the HF path's
frame count; per generation the original and the fed sample counts and the number of audio tokens are kept, and
--check-prompt-ids compares the vLLM prompt ids with the HF processor's ids for the original (uncut) waveform.

Records longer than --max-audio-seconds are skipped (model/infer.py's default 300) and listed by row in the summary.
Rows are the task file's test records in file order: every row is kept with its own reference, also where rows repeat the
same (uuid, audio, start, end), as 400 SDD rows and 2 DSing rows do (model/infer.py's key would drop them); rows with the same
audio, span and prompt share one generation. Results are the repo's JSON lists (question, response, correct_answer, uuid,
audioid, audio_start, audio_end, other; with --extra-fields also arm, examples and row) with `audioid` the record's relative
path, rows in file order. Per finished row, <meta-dir>/<run>/<run>_<task>.gen.jsonl holds the result row, the raw decoded text
(before normalize_generation_text), the output token ids, the finish and stop reasons and token counts. A rerun resumes from it
(rows already there are skipped) only when its identity (<run>_<task>.identity.json: task file hash, model, prompts, decoding,
audio settings) is the same, cuts a torn last line before appending, and rewrites the result file after every chunk. A chunk
whose batch call fails is retried one generation at a time, so one bad input fails only its own rows. The summary records each
task file's SHA-256, the skipped, failed and missing rows; the exit code is nonzero when any row failed or is missing.

Usage:
  python -m cmi_exp.vllm_infer --model-key qwen3_omni --model-path /work/models/qwen3-omni --run-name qwen3_omni \
      --out model/results --meta-dir logs/.../meta --arm p0 data/GTZAN/CMI_GTZAN.jsonl ...
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from cmi_exp import use_repo_imports

use_repo_imports()

from adapters.common import build_output_path, load_audio, load_test_records, normalize_generation_text, resolve_audio_path  # noqa: E402
from infer import _is_too_long_audio, _write_results_atomic  # noqa: E402

from .prompts import PromptBook  # noqa: E402
from .runtools import append_jsonl, check_identity, read_jsonl, sha256_file  # noqa: E402

IM_END = 151645          # <|im_end|>, the end of an assistant turn for both Qwen Omni models
AUDIO_PAD = "<|audio_pad|>"


def log(msg: str):
    print(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {msg}", flush=True)


def task_name(dataset_file: str) -> str:
    name = os.path.basename(dataset_file)[:-len(".jsonl")]
    return name[4:] if name.startswith("CMI_") else name


def build_conversation(model_key: str, wrapper: dict, text: str) -> list[dict]:
    user = [{"type": "audio", "audio": "local_audio.wav"}, {"type": "text", "text": text}]
    if wrapper.get("order", "audio_first") != "audio_first":
        raise ValueError("only audio-first wrappers are defined for the Qwen Omni models")
    conv = []
    if wrapper.get("system"):
        conv.append({"role": "system", "content": [{"type": "text", "text": wrapper["system"]}]})
    conv.append({"role": "user", "content": user})
    return conv


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("task_files", nargs="+")
    ap.add_argument("--model-key", required=True, choices=["qwen3_omni", "qwen2_5_omni"])
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--run-name", required=True, help="results go to <out>/<run-name>/<run-name>_<task>.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--meta-dir", required=True)
    ap.add_argument("--arm", default="p0", help="p0, p1, p2a, p2, or several comma-separated (one model load); with several,\n"
                    "results go to <run-name>__<arm>")
    ap.add_argument("--prompts", default=None, help="prompts.yaml (default: configs/exp-003-prompt-ablation/prompts.yaml)")
    ap.add_argument("--extra-fields", action="store_true", help="add arm, example labels and row to each result (exp-003)")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--max-audio-seconds", type=float, default=300.0)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--max-model-len", type=int, default=16384)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    ap.add_argument("--max-num-seqs", type=int, default=128)
    ap.add_argument("--chunk", type=int, default=512)
    ap.add_argument("--decode-workers", type=int, default=16)
    ap.add_argument("--no-custom-all-reduce", action="store_true",
                    help="tensor parallel all-reduce by NCCL only (vLLM's custom all-reduce needs working GPU peer access; with\n"
                         "NCCL_P2P_DISABLE=1 in the environment NCCL goes through host shared memory): the way round a GPU pair\n"
                         "whose reported peer access does not work (seen in exp-001)")
    ap.add_argument("--check-prompt-ids", action="store_true", help="also tokenize with the HF processor and compare")
    ap.add_argument("--check-every", type=int, default=1, help="with --check-prompt-ids: only generations whose first row is a multiple of N")
    ap.add_argument("--show-prompts", type=int, default=1, help="log the first N rendered prompts of each task and arm")
    args = ap.parse_args(argv)

    from transformers import AutoProcessor
    from vllm import LLM, SamplingParams

    book = PromptBook(args.prompts) if args.prompts else PromptBook()
    arms = args.arm.split(",")
    if any(a not in ("p0", "p1", "p2a", "p2") for a in arms):
        raise ValueError(f"arms: {arms}")
    processor = AutoProcessor.from_pretrained(args.model_path)
    sr = processor.feature_extractor.sampling_rate
    hop = int(processor.feature_extractor.hop_length)
    tok = processor.tokenizer
    if tok.convert_tokens_to_ids("<|im_end|>") != IM_END:
        raise ValueError(f"<|im_end|> is {tok.convert_tokens_to_ids('<|im_end|>')}, not {IM_END}")
    audio_pad = tok.convert_tokens_to_ids(AUDIO_PAD)
    log(f"processor: sampling rate {sr}, hop {hop}, eos {tok.eos_token!r} ({tok.eos_token_id}), {AUDIO_PAD} = {audio_pad}")
    log(f"TRANSPORT tp={args.tp} custom_all_reduce={'off' if args.no_custom_all_reduce else 'vLLM default'} "
        f"NCCL_P2P_DISABLE={os.environ.get('NCCL_P2P_DISABLE', '(unset)')}")
    llm = LLM(model=args.model_path, tensor_parallel_size=args.tp, dtype="bfloat16", max_model_len=args.max_model_len,
              limit_mm_per_prompt={"audio": 1, "image": 0, "video": 0}, gpu_memory_utilization=args.gpu_memory_utilization,
              max_num_seqs=args.max_num_seqs, seed=0, generation_config="vllm",
              **({"disable_custom_all_reduce": True} if args.no_custom_all_reduce else {}))
    params = SamplingParams(temperature=0.0, repetition_penalty=1.0, max_tokens=args.max_tokens, skip_special_tokens=True,
                            stop_token_ids=[IM_END])
    ctx = {"processor": processor, "sr": sr, "hop": hop, "audio_pad": audio_pad, "llm": llm, "params": params,
           "pool": ThreadPoolExecutor(args.decode_workers), "book": book,
           "decoding": {"temperature": 0.0, "repetition_penalty": 1.0, "max_tokens": args.max_tokens, "stop_token_ids": [IM_END],
                        "skip_special_tokens": True, "dtype": "bfloat16", "generation_config": "vllm", "seed": 0}}
    status = 0
    for arm in arms:
        status = max(status, run_arm(args, arm, args.run_name if len(arms) == 1 else f"{args.run_name}__{arm}", ctx))
    return status


def run_arm(args, arm, run_name, ctx):
    """One arm over the task files (see the module docstring)."""
    import numpy as np

    book, processor, sr, hop = ctx["book"], ctx["processor"], ctx["sr"], ctx["hop"]
    meta_dir = Path(args.meta_dir) / run_name
    meta_dir.mkdir(parents=True, exist_ok=True)
    summary = {}
    for dataset_file in args.task_files:
        task = task_name(dataset_file)
        if not book.arm_applies(arm, args.model_key, task):
            log(f"{arm} is the same prompt as p2 for {args.model_key} on {task}: not run")
            continue
        wrapper = book.wrapper(arm, args.model_key, task)
        out_path = build_output_path(args.out, run_name, dataset_file)
        meta_path = meta_dir / f"{run_name}_{task}.gen.jsonl"
        file_sha = sha256_file(dataset_file)
        check_identity(meta_dir / f"{run_name}_{task}.identity.json", {
            "task": task, "file_sha256": file_sha, "limit": args.limit, "model_key": args.model_key,
            "model_path": args.model_path, "arm": arm, "wrapper": wrapper, "prompts_sha256": sha256_file(book.path),
            "max_audio_seconds": args.max_audio_seconds, "audio": {"sr": sr, "cut_to_hop": hop}, "decoding": ctx["decoding"],
            "max_model_len": args.max_model_len, "extra_fields": args.extra_fields})
        records = load_test_records(dataset_file, limit=args.limit)
        done = {}
        for m in read_jsonl(meta_path):
            if not 0 <= m["row"] < len(records) or m["result"]["audioid"] != records[m["row"]]["audio_path"][0]:
                raise RuntimeError(f"{meta_path}: row {m['row']} does not match the task file")
            done[m["row"]] = m
        todo, skipped_long, skipped_multi = [], [], []
        for i, rec in enumerate(records):
            if i in done:
                continue
            if len(rec["audio_path"]) != 1:
                skipped_multi.append(i)
                continue
            if _is_too_long_audio(rec["audio_start"], rec["audio_end"], args.max_audio_seconds):
                skipped_long.append(i)
                continue
            todo.append(i)
        log(f"{task}: {len(records)} rows, {len(done)} done, {len(todo)} to run, {len(skipped_long)} longer than {args.max_audio_seconds:g}s")
        failed, n_mismatch, n_gen, n_shown, t0 = [], 0, 0, 0, time.time()

        def write_results():
            _write_results_atomic(out_path, [done[i]["result"] for i in sorted(done)])

        for c in range(0, len(todo), args.chunk):
            chunk = todo[c:c + args.chunk]
            groups = {}                                  # (audio, start, end, text) -> rows sharing one generation
            texts = {}
            for i in chunk:
                rec = records[i]
                text, ex = book.user_text(arm, args.model_key, task, rec)
                texts[i] = (text, ex)
                groups.setdefault((rec["audio_path"][0], str(rec["audio_start"]), str(rec["audio_end"]), text), []).append(i)

            def prepare(key):
                rec = records[groups[key][0]]
                try:
                    audio = load_audio(resolve_audio_path(rec["audio_path"][0]), target_sr=sr, is_mono=True, is_normalize=False,
                                       pad=False, start=rec["audio_start"], end=rec["audio_end"]).squeeze(0).numpy().astype(np.float32)
                    if audio.ndim != 1 or len(audio) < hop:
                        raise ValueError(f"waveform of shape {audio.shape}: shorter than one hop ({hop} samples)")
                    if not np.isfinite(audio).all():
                        raise ValueError("waveform holds non-finite samples")
                    prompt = processor.apply_chat_template(build_conversation(args.model_key, wrapper, key[3]),
                                                           add_generation_prompt=True, tokenize=False)
                    return key, audio, prompt, None
                except Exception as exc:          # recorded and reported, never silently dropped
                    return key, None, None, f"{type(exc).__name__}: {exc}"

            prepared = list(ctx["pool"].map(prepare, list(groups)))
            ok = [p for p in prepared if p[3] is None]
            for key, _, _, err in prepared:
                if err is not None:
                    failed += [{"row": i, "audio": key[0], "error": err} for i in groups[key]]
            inputs = [{"prompt": p[2], "multi_modal_data": {"audio": (p[1][: len(p[1]) // hop * hop], sr)}} for p in ok]
            outs = generate_all(ctx, inputs)
            lines = []
            for (key, audio, prompt, _), o in zip(ok, outs):
                if isinstance(o, str):
                    failed += [{"row": i, "audio": key[0], "error": o} for i in groups[key]]
                    continue
                n_gen += 1
                ids = list(o.outputs[0].token_ids)
                raw = processor.batch_decode([ids], skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
                response = normalize_generation_text(raw)
                prompt_ids = list(o.prompt_token_ids)
                gen = {"finish_reason": o.outputs[0].finish_reason, "stop_reason": o.outputs[0].stop_reason,
                       "n_prompt_tokens": len(prompt_ids), "n_output_tokens": len(ids),
                       "n_audio_tokens": prompt_ids.count(ctx["audio_pad"]), "n_samples": len(audio),
                       "n_samples_fed": len(audio) // hop * hop, "audio_seconds": round(len(audio) / sr, 3),
                       "raw_text": raw, "token_ids": ids, "shared_with": len(groups[key])}
                if args.check_prompt_ids and groups[key][0] % args.check_every == 0:
                    hf_ids = processor(text=prompt, audio=[audio], return_tensors="np", padding=True)["input_ids"][0].tolist()
                    gen["prompt_ids_equal"] = hf_ids == prompt_ids
                    gen["n_audio_tokens_hf"] = hf_ids.count(ctx["audio_pad"])
                    n_mismatch += not gen["prompt_ids_equal"]
                if n_shown < args.show_prompts:
                    log(f"PROMPT {run_name} {task} row {groups[key][0]} ({gen['n_audio_tokens']} audio tokens): {prompt!r}")
                    n_shown += 1
                for i in groups[key]:
                    rec = records[i]
                    text, ex = texts[i]
                    r = {"question": text, "response": response, "correct_answer": rec["output"], "uuid": rec.get("uuid", ""),
                         "audioid": rec["audio_path"][0], "audio_start": rec["audio_start"], "audio_end": rec["audio_end"], "other": ""}
                    if args.extra_fields:
                        r.update(arm=arm, examples=ex, row=i)
                    m = {"row": i, "result": r, **gen}
                    done[i] = m
                    lines.append(m)
            append_jsonl(meta_path, lines)
            write_results()
            log(f"{task}: {min(c + args.chunk, len(todo))}/{len(todo)} rows ({time.time() - t0:.0f}s)")
        write_results()
        failed_rows = {f["row"] for f in failed}
        missing = [i for i in todo if i not in done and i not in failed_rows]
        summary[task] = {"file": dataset_file, "file_sha256": file_sha, "rows": len(records), "results": len(done),
                         "generations_this_run": n_gen, "failed": failed, "missing_rows": missing, "skipped_long_rows": skipped_long,
                         "skipped_multi_audio_rows": skipped_multi, "seconds": round(time.time() - t0, 1)}
        if args.check_prompt_ids:
            summary[task]["prompt_ids_mismatch"] = n_mismatch
        log(f"{task}: done, {len(done)} rows written, {len(failed)} failed, {len(missing)} missing")
    with open(meta_dir / f"summary_{arm}_{int(time.time())}.json", "w") as f:
        json.dump(summary, f, indent=1)
    return 1 if any(v["failed"] or v["missing_rows"] for v in summary.values()) else 0


def generate_all(ctx, inputs):
    """vLLM outputs in input order; when the batch call raises, each input is retried alone and an input that fails again
    gets its error text in place of an output."""
    if not inputs:
        return []
    try:
        outs = ctx["llm"].generate(inputs, ctx["params"], use_tqdm=False)
        if len(outs) != len(inputs):
            raise RuntimeError(f"{len(outs)} outputs for {len(inputs)} inputs")
        return outs
    except Exception as exc:
        log(f"batch of {len(inputs)} failed ({type(exc).__name__}: {exc}); retrying one by one")
    outs = []
    for x in inputs:
        try:
            outs.append(ctx["llm"].generate([x], ctx["params"], use_tqdm=False)[0])
        except Exception as exc:
            outs.append(f"{type(exc).__name__}: {exc}")
    return outs


if __name__ == "__main__":
    sys.exit(main())
