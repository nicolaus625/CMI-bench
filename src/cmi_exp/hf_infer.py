"""transformers inference through the repo adapters, for the prompt arms of exp-003 (Qwen2.5-Omni, AF3, MF).

AF3 and MF: p0 and p1 call the repo adapter's own predict() with the arm's text, so they are the benchmark's code path. p2a and
p2 differ only in the wrapper (configs/exp-003-prompt-ablation/prompts.yaml): the model's own chat template rendered with a
placeholder user turn (so the system prompt is the template's default, as in p0), the placeholder replaced by the native user
layout ("<sound>\\n{text}"), the audio read from the same clipped temp file by transformers' load_audio, as the adapter's
apply_chat_template path does. `--verify-raw N` checks on N records per task that this raw path with the p0 layout reproduces
the adapter's p0 inputs (input ids and audio features) exactly, and that the p2 layout keeps one contiguous run of audio
tokens, as many as p0's and with the same features, before the text.

Qwen2.5-Omni: the adapter's predict() cannot run under transformers 5.x: after disable_talker() deletes the talker, the
model's generate() still reads self.talker.codec_pad_token while it builds the talker's arguments, before its text-only
branch, and raises AttributeError (checked in transformers 5.16.1 and 5.22.2, modeling_qwen2_5_omni.py). q25_predict is the
adapter's predict() line for line with the system text of the arm, except the last call: it calls model.thinker.generate with
the arguments the model's generate() hands the thinker in text mode (max_new_tokens=1024, use_audio_in_video=False and the
processor's tensors), which is the whole of the text path.

Decoding is made explicitly greedy and observed for all three models: the generate() the adapter calls gets do_sample=False
(the pinned generation configs sample nothing, so this changes no output), and per row the number of new tokens and whether
the call ended at EOS or at its token cap (AF3/MF 512, Q25 1024) are kept in the result (n_output_tokens, finish_reason) and,
with the token ids, in the shard's .gen.jsonl. The .gen.jsonl also keeps raw_text, the new tokens decoded as the adapters
decode them but before normalize_generation_text (which deletes every <...> span, e.g. Qwen2.5-Omni's "<0.00>s" beat times),
as vllm_infer keeps it; the response is unchanged.
Rows are the task file's test records in file order (row = index among them); they are split across processes by row
(--shard i --nshards n), each shard writes its own file with the row in every result and resumes only an identical run (same
task file, model, arm, prompts, dtype, decoding). `--merge` joins the shards in row order into the repo's result layout (plus
arm, examples, row, n_output_tokens, finish_reason, and for AF3/MF p2a/p2 the checked audio layout) and fails, writing what
it has and a report, unless every shard finished with no failed row and the rows are exactly the expected ones.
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
from adapters.common import build_output_path, clipped_audio_file, load_audio, load_test_records, resolve_audio_path  # noqa: E402
from adapters.hf_audio import _decode_new_tokens, _move_batch_to_model  # noqa: E402
from infer import _is_too_long_audio, _load_existing_results, _write_results_atomic  # noqa: E402

from .prompts import PromptBook  # noqa: E402
from .runtools import GreedyCapture, append_jsonl, check_identity, generation_settings, read_jsonl, sha256_file  # noqa: E402
from .vllm_infer import log, task_name  # noqa: E402

PLACEHOLDER = "@@CMI_USER_TEXT@@"
CAP = {"qwen2_5_omni": 1024, "audio_flamingo3": 512, "music_flamingo": 512}


def q25_predict(adapter, system: str, prompt: str, audio_path: str, start: float, end: float) -> tuple[str, str]:
    """Qwen25OmniAdapter.predict with the arm's system text (kept line for line, including its second load_audio), the
    generation through the thinker (module docstring). Returns (response, rendered prompt)."""
    with clipped_audio_file(audio_path, adapter.sample_rate, start, end, f"{adapter.model_key}_") as temp_audio:
        conversation = [
            {"role": "system", "content": [{"type": "text", "text": system}]},
            {"role": "user", "content": [{"type": "audio", "audio": temp_audio}, {"type": "text", "text": prompt}]},
        ]
        text = adapter.processor.apply_chat_template(conversation, add_generation_prompt=True, tokenize=False)
        audio = load_audio(temp_audio, target_sr=adapter.sample_rate, is_mono=True, is_normalize=False, pad=False).squeeze(0).numpy()
        inputs = adapter.processor(text=text, audio=[audio], return_tensors="pt", padding=True)
        inputs = _move_batch_to_model(inputs, adapter.model)
        outputs = adapter.model.thinker.generate(**inputs, use_audio_in_video=False, max_new_tokens=1024)
        return _decode_new_tokens(adapter.processor, outputs, inputs["input_ids"]), text


def flamingo_raw_inputs(adapter, user_layout: str, text: str, temp_audio: str):
    from transformers.audio_utils import load_audio as hf_load_audio

    rendered = adapter.processor.apply_chat_template(
        [{"role": "user", "content": [{"type": "text", "text": PLACEHOLDER}]}], add_generation_prompt=True, tokenize=False)
    if rendered.count(PLACEHOLDER) != 1:
        raise ValueError("the chat template did not keep the placeholder exactly once")
    prompt = rendered.replace(PLACEHOLDER, user_layout.replace("{text}", text))
    sound = getattr(adapter.processor, "audio_token", "<sound>")
    if prompt.count(sound) != 1:
        raise ValueError(f"the prompt holds {prompt.count(sound)} {sound} tokens, not 1")
    audio = hf_load_audio(temp_audio, sampling_rate=adapter.processor.feature_extractor.sampling_rate)
    inputs = adapter.processor(text=prompt, audio=audio, return_tensors="pt")
    tid = getattr(adapter.processor, "audio_token_id", None)
    if tid is None:
        tid = adapter.processor.tokenizer.convert_tokens_to_ids(sound)
    ids = inputs["input_ids"][0].tolist()
    pos = [i for i, t in enumerate(ids) if t == tid]
    if not pos or pos[-1] - pos[0] + 1 != len(pos):
        raise ValueError(f"the audio tokens are not one contiguous run ({len(pos)} tokens)")
    inputs.layout = {"audio_tokens": len(pos), "audio_start": pos[0], "prompt_tokens": len(ids),
                     "audio_before_text": prompt.index(sound) < prompt.index(text[:40])}
    inputs.prompt = prompt
    return inputs


def flamingo_predict(adapter, user_layout: str, text: str, audio_path: str, start: float, end: float) -> tuple[str, dict, str]:
    with clipped_audio_file(audio_path, adapter.sample_rate, start, end, f"{adapter.model_key}_") as temp_audio:
        raw = flamingo_raw_inputs(adapter, user_layout, text, temp_audio)
        layout, prompt = raw.layout, raw.prompt
        inputs = _move_batch_to_model(raw, adapter.model)
        outputs = adapter.model.generate(**inputs, max_new_tokens=512)
        return _decode_new_tokens(adapter.processor, outputs, inputs["input_ids"]), layout, prompt


def flamingo_adapter_prompt(adapter, text: str) -> str:
    """The text the adapter's predict() renders for p0/p1 (for the log only)."""
    conversation = [{"role": "user", "content": [{"type": "text", "text": text}, {"type": "audio", "path": "x.wav"}]}]
    return adapter.processor.apply_chat_template(conversation, add_generation_prompt=True, tokenize=False)


def flamingo_verify_raw(adapter, text: str, p2_layout: str, audio_path: str, start: float, end: float) -> dict:
    """Do the adapter's p0 inputs (apply_chat_template, tokenize=True) equal the raw path's with layout "<sound>{text}"? And
    does the p2 layout keep one run of audio tokens, as many as p0's and with the same features, before the text?"""
    import torch

    with clipped_audio_file(audio_path, adapter.sample_rate, start, end, f"{adapter.model_key}_") as temp_audio:
        conversation = [{"role": "user", "content": [{"type": "text", "text": text}, {"type": "audio", "path": temp_audio}]}]
        a = adapter.processor.apply_chat_template(conversation, tokenize=True, add_generation_prompt=True, return_dict=True)
        b = flamingo_raw_inputs(adapter, "<sound>{text}", text, temp_audio)
        c = flamingo_raw_inputs(adapter, p2_layout, text, temp_audio)
    same = {}
    for k in sorted(set(a) | set(b)):
        va, vb = a.get(k), b.get(k)
        if isinstance(va, torch.Tensor) and isinstance(vb, torch.Tensor):
            same[k] = va.shape == vb.shape and bool(torch.equal(va, vb))
        else:
            same[k] = va == vb
    same["p2_audio_before_text"] = c.layout["audio_before_text"]
    same["p2_audio_tokens_as_p0"] = c.layout["audio_tokens"] == b.layout["audio_tokens"]
    same["p2_features_as_p0"] = bool(torch.equal(c["input_features"], b["input_features"])) if "input_features" in b else None
    return {"same": same, "p0_prompt": b.prompt, "p2_prompt": c.prompt, "p2_layout": c.layout}


def run_identity(args, arm, task, wrapper, dataset_file, book) -> dict:
    return {"task": task, "file_sha256": sha256_file(dataset_file), "limit": args.limit, "model_key": args.model_key,
            "model_path": args.model_path, "arm": arm, "wrapper": wrapper, "prompts_sha256": sha256_file(book.path),
            "torch_dtype": args.torch_dtype, "max_audio_seconds": args.max_audio_seconds,
            "decoding": {"do_sample": False, "max_new_tokens": CAP[args.model_key]}, "nshards": args.nshards}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("task_files", nargs="+")
    ap.add_argument("--model-key", required=True, choices=sorted(CAP))
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--shard-dir", required=True)
    ap.add_argument("--arm", default="p0", help="p0, p1, p2a, p2, or several comma-separated (one model load; results to <run-name>__<arm>)")
    ap.add_argument("--prompts", default=None)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--max-audio-seconds", type=float, default=300.0)
    ap.add_argument("--checkpoint-every", type=int, default=20)
    ap.add_argument("--torch-dtype", default="auto", help="the repo's default, auto (the config's dtype: AF3-hf's says float32)")
    ap.add_argument("--verify-raw", type=int, default=0, help="AF3/MF: check the raw p0/p2 paths on the first N records per task, then exit")
    ap.add_argument("--merge", action="store_true", help="join the shard files into the result files and exit")
    args = ap.parse_args(argv)
    book = PromptBook(args.prompts) if args.prompts else PromptBook()
    arms = args.arm.split(",")
    if any(a not in ("p0", "p1", "p2a", "p2") for a in arms):
        raise ValueError(f"arms: {arms}")
    names = {a: (args.run_name if len(arms) == 1 else f"{args.run_name}__{a}") for a in arms}
    if args.merge:
        return merge(args, arms, names, book)

    adapter = get_adapter_class(args.model_key)(model_path=args.model_path, device_map="auto", torch_dtype=args.torch_dtype).load()
    devices = sorted({str(p.device) for p in adapter.model.parameters()})
    log(f"loaded {args.model_key} torch_dtype={args.torch_dtype}: parameters "
        f"{sorted({str(p.dtype) for p in adapter.model.parameters()})}, devices {devices}")
    if any(not d.startswith("cuda") for d in devices):
        raise RuntimeError(f"parameters off the GPU ({devices}): the model does not fit, results would come from CPU offload")
    gen_owner = adapter.model.thinker if args.model_key == "qwen2_5_omni" else adapter.model
    eos = {151645}
    cfg_eos = getattr(getattr(gen_owner, "generation_config", None), "eos_token_id", None)
    eos |= set(cfg_eos if isinstance(cfg_eos, (list, tuple)) else [cfg_eos] if cfg_eos is not None else [])
    log(f"generation settings {json.dumps(generation_settings(gen_owner), default=str)}; forced do_sample=False; "
        f"cap {CAP[args.model_key]}; eos {sorted(eos)}")
    capture = GreedyCapture(gen_owner, {"do_sample": False}, CAP[args.model_key], eos)
    if args.verify_raw:
        if args.model_key == "qwen2_5_omni":
            raise ValueError("--verify-raw is for the Flamingo models")
        report = []
        for dataset_file in args.task_files:
            task = task_name(dataset_file)
            for rec in load_test_records(dataset_file, limit=args.verify_raw):
                v = flamingo_verify_raw(adapter, rec["instruction"], book.wrapper("p2", args.model_key, task)["user"],
                                        resolve_audio_path(rec["audio_path"][0]), rec["audio_start"], rec["audio_end"])
                report.append({"task": task, "audio": rec["audio_path"][0], **v})
        ok = all(all(v is not False for v in r["same"].values()) for r in report)
        print(json.dumps({"verify_raw_ok": ok, "report": report}, indent=1, ensure_ascii=False))
        return 0 if ok else 1

    def predict(arm, wrapper, text, path, start, end):
        """(response, layout check or None, rendered prompt or None)."""
        if args.model_key == "qwen2_5_omni":
            response, prompt = q25_predict(adapter, wrapper["system"], text, path, start, end)
            return response, None, prompt
        if arm in ("p0", "p1"):
            return adapter.predict(prompt=text, audio_path=path, start=start, end=end), None, None
        return flamingo_predict(adapter, wrapper["user"], text, path, start, end)

    status = 0
    for arm in arms:
        shard_root = Path(args.shard_dir) / names[arm]
        shard_root.mkdir(parents=True, exist_ok=True)
        for dataset_file in args.task_files:
            task = task_name(dataset_file)
            if not book.arm_applies(arm, args.model_key, task):
                log(f"{arm} is the same prompt as p2 for {args.model_key} on {task}: not run")
                continue
            wrapper = book.wrapper(arm, args.model_key, task)
            stem = shard_root / f"{task}.shard{args.shard}of{args.nshards}"
            check_identity(f"{stem}.identity.json", run_identity(args, arm, task, wrapper, dataset_file, book))
            records = load_test_records(dataset_file, limit=args.limit)
            rows = list(range(len(records)))[args.shard::args.nshards]     # row = index among the file's test records
            results = _load_existing_results(f"{stem}.json")
            for r in results:
                if r["audioid"] != records[r["row"]]["audio_path"][0] or r["arm"] != arm:
                    raise RuntimeError(f"{stem}.json: row {r['row']} does not match the task file or the arm")
            done = {r["row"] for r in results}
            failed, skipped_long, t0, since, shown = [], [], time.time(), 0, False
            for i in rows:
                rec = records[i]
                rel = rec["audio_path"][0]
                if len(rec["audio_path"]) != 1 or i in done:
                    continue
                if _is_too_long_audio(rec["audio_start"], rec["audio_end"], args.max_audio_seconds):
                    skipped_long.append(i)
                    continue
                text, ex = book.user_text(arm, args.model_key, task, rec)
                try:
                    response, layout, prompt = predict(arm, wrapper, text, resolve_audio_path(rel), rec["audio_start"], rec["audio_end"])
                    gen = capture.take()
                except Exception as exc:
                    capture.last = None
                    failed.append({"row": i, "audio": rel, "error": f"{type(exc).__name__}: {exc}"})
                    log(f"FAILED {task} row {i} {rel}: {type(exc).__name__}: {exc}")
                    continue
                if not shown:
                    shown = True
                    log(f"PROMPT {names[arm]} {task} row {i}: "
                        f"{prompt if prompt is not None else flamingo_adapter_prompt(adapter, text)!r}")
                r = {"question": text, "response": response, "correct_answer": rec["output"], "uuid": rec.get("uuid", ""),
                     "audioid": rel, "audio_start": rec["audio_start"], "audio_end": rec["audio_end"], "other": "",
                     "arm": arm, "examples": ex, "row": i, "n_output_tokens": gen["n_output_tokens"],
                     "finish_reason": gen["finish_reason"]}
                if layout is not None:
                    r["layout"] = layout
                results.append(r)
                try:
                    raw = adapter.processor.batch_decode([gen["token_ids"]], skip_special_tokens=True,
                                                         clean_up_tokenization_spaces=False)[0]
                except Exception as exc:          # a side record only: never lose the row over it
                    raw = None
                    log(f"raw_text not decoded for {task} row {i}: {type(exc).__name__}: {exc}")
                append_jsonl(f"{stem}.gen.jsonl", [{"row": i, **gen, "raw_text": raw}])
                since += 1
                if since >= args.checkpoint_every:
                    _write_results_atomic(f"{stem}.json", results)
                    since = 0
            _write_results_atomic(f"{stem}.json", results)
            got = {r["row"] for r in results}
            failed_rows = {f["row"] for f in failed}
            expected = [i for i in rows if len(records[i]["audio_path"]) == 1
                        and not _is_too_long_audio(records[i]["audio_start"], records[i]["audio_end"], args.max_audio_seconds)]
            missing = [i for i in expected if i not in got and i not in failed_rows]
            with open(f"{stem}.summary.json", "w") as f:
                json.dump({"rows": len(rows), "results": len(results), "failed": failed, "missing_rows": missing,
                           "skipped_long_rows": skipped_long, "seconds": round(time.time() - t0, 1)}, f, indent=1)
            log(f"{names[arm]} {task} shard {args.shard}/{args.nshards}: {len(results)} results, {len(failed)} failed, "
                f"{len(missing)} missing, {time.time() - t0:.0f}s")
            status = status or (1 if failed or missing else 0)
    import torch
    if torch.cuda.is_available():
        log("peak GPU memory GiB: " + ", ".join(f"{torch.cuda.max_memory_allocated(i) / 2**30:.1f}" for i in range(torch.cuda.device_count())))
    return status


def merge(args, arms, names, book) -> int:
    """Join the shard files of each (arm, task) in row order; fail unless every shard of the same run finished with no failed
    or missing row and the rows are exactly the task's deliverable rows, each matching its record."""
    status, report = 0, {}
    for arm in arms:
        shard_root = Path(args.shard_dir) / names[arm]
        for dataset_file in args.task_files:
            task = task_name(dataset_file)
            if not book.arm_applies(arm, args.model_key, task):
                continue
            wrapper = book.wrapper(arm, args.model_key, task)
            identity = json.loads(json.dumps(run_identity(args, arm, task, wrapper, dataset_file, book), sort_keys=True))
            records = load_test_records(dataset_file, limit=args.limit)
            expected = {i for i, r in enumerate(records) if len(r["audio_path"]) == 1
                        and not _is_too_long_audio(r["audio_start"], r["audio_end"], args.max_audio_seconds)}
            problems, got = [], {}
            for s in range(args.nshards):
                stem = shard_root / f"{task}.shard{s}of{args.nshards}"
                for suffix in (".identity.json", ".summary.json", ".json"):
                    if not Path(f"{stem}{suffix}").exists():
                        problems.append(f"shard {s}: no {suffix}")
                if Path(f"{stem}.identity.json").exists() and json.load(open(f"{stem}.identity.json")) != identity:
                    problems.append(f"shard {s}: another run's identity")
                if Path(f"{stem}.summary.json").exists():
                    summ = json.load(open(f"{stem}.summary.json"))
                    if summ["failed"] or summ.get("missing_rows"):
                        problems.append(f"shard {s}: {len(summ['failed'])} failed, {len(summ.get('missing_rows', []))} missing rows")
                gens = {m["row"]: m for m in read_jsonl(f"{stem}.gen.jsonl")}
                for r in _load_existing_results(f"{stem}.json"):
                    i = r["row"]
                    if i in got:
                        problems.append(f"row {i} twice")
                        continue
                    if i % args.nshards != s or i not in expected:
                        problems.append(f"row {i} does not belong to shard {s}")
                    elif (r["audioid"], r["audio_start"], r["audio_end"]) != (records[i]["audio_path"][0], records[i]["audio_start"], records[i]["audio_end"]):
                        problems.append(f"row {i} does not match its record")
                    elif i not in gens or gens[i]["n_output_tokens"] != r["n_output_tokens"]:
                        problems.append(f"row {i} has no matching generation record")
                    got[i] = r
            missing = sorted(expected - set(got))
            if missing:
                problems.append(f"{len(missing)} rows missing (first {missing[:10]})")
            ordered = [got[i] for i in sorted(got)]
            _write_results_atomic(build_output_path(args.out, names[arm], dataset_file), ordered)
            report[f"{names[arm]}/{task}"] = {"expected": len(expected), "merged": len(ordered), "problems": problems}
            log(f"merged {names[arm]} {task}: {len(ordered)}/{len(expected)}" + (f"; PROBLEMS {problems[:5]}" if problems else ""))
            status = status or int(bool(problems))
    out = Path(args.out) / f"merge_report_{args.run_name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    json.dump(report, open(out, "w"), indent=1)
    return status


if __name__ == "__main__":
    sys.exit(main())
