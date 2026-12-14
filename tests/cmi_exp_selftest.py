"""Offline checks of src/cmi_exp (no GPU, no model, no audio): run on a machine with enough memory, not a shared login host.

  PYTHONPATH=src:. python tests/cmi_exp_selftest.py <scratch dir>

Covers: the frozen P1 manifest against every test row of the four exp-003 tasks; the wrappers of every (model, arm, task);
the deliverable-row sampler and its manifest; runtools (identity, torn JSONL tails, greedy capture); the vLLM runner's chunk
logic with a fake engine and processor (cut to whole hops, prompt-id check, one bad input, torn-tail resume, identity
mismatch, missing rows); the HF merge (complete, missing shard, failed rows, duplicate row); and the parity gate (pass,
missing HF row, prompt mismatch, one-sided cap hit, score gap). Prints one line per check and exits nonzero on any failure.
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import traceback
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT / "src"))

from cmi_exp import use_repo_imports  # noqa: E402

use_repo_imports()

RESULTS = []


def check(name):
    def deco(fn):
        try:
            fn()
            RESULTS.append((name, True, ""))
            print(f"PASS {name}", flush=True)
        except Exception as exc:  # noqa: BLE001
            RESULTS.append((name, False, f"{type(exc).__name__}: {exc}"))
            print(f"FAIL {name}: {type(exc).__name__}: {exc}", flush=True)
            traceback.print_exc()
        return fn
    return deco


def expect_raise(fn, kind=Exception, contains=""):
    try:
        fn()
    except kind as exc:
        if contains and contains not in str(exc):
            raise AssertionError(f"raised {exc!r}, expected text {contains!r}") from exc
        return exc
    raise AssertionError("no exception")


SCRATCH = Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/cmi_selftest")
if SCRATCH.exists():
    shutil.rmtree(SCRATCH)
SCRATCH.mkdir(parents=True)

from cmi_exp import hf_infer, parity, prompts, runtools, subset, vllm_infer  # noqa: E402
from adapters.common import load_test_records  # noqa: E402

ABL = {"GTZAN": "data/GTZAN/CMI_GTZAN.jsonl", "EMO_arousal": "data/EMO/CMI_EMO_arousal.jsonl",
       "GS_key": "data/GS-key/CMI_GS_key.jsonl", "gtzan_beat": "data/Beat-Transformer/CMI_gtzan_beat.jsonl"}


@check("p1 manifest: every test row of the four tasks matches, 3,111 rows; a tampered row is caught")
def _():
    book = prompts.PromptBook()
    n = 0
    for task, f in ABL.items():
        for rec in load_test_records(f):
            text, labels = book.user_text("p1", "qwen3_omni", task, rec)
            assert text.startswith(rec["instruction"].rstrip("\n") + "\n\n") and len(labels) == 3
            n += 1
    assert n == 3111, n
    rec = dict(load_test_records(ABL["GTZAN"])[0])
    key = book.manifest_key("GTZAN", rec["audio_path"][0], rec["audio_start"], rec["audio_end"])
    book.manifest[key] = dict(book.manifest[key], examples=["x", "y", "z"])
    expect_raise(lambda: book.user_text("p1", "qwen3_omni", "GTZAN", rec), ValueError, "frozen manifest")


@check("p1 manifest: a changed manifest file fails its SHA-256 check")
def _():
    d = SCRATCH / "badmanifest"
    d.mkdir()
    shutil.copy("configs/exp-003-prompt-ablation/prompts.yaml", d / "prompts.yaml")
    lines = open("configs/exp-003-prompt-ablation/p1_examples.jsonl").read().splitlines()
    (d / "p1_examples.jsonl").write_text("\n".join(lines[:-1]) + "\n")
    expect_raise(lambda: prompts.PromptBook(d / "prompts.yaml"), ValueError, "SHA-256")


@check("wrappers: every (model, arm, task); Q25 p2 system by task; MF/AF3 p2 audio first with a newline; p2a only where p2 rewords")
def _():
    book = prompts.PromptBook()
    for model in ("qwen3_omni", "qwen2_5_omni", "audio_flamingo3", "music_flamingo"):
        for task in ABL:
            for arm in ("p0", "p1", "p2a", "p2"):
                if not book.arm_applies(arm, model, task):
                    assert arm == "p2a" and not book.has_native_question(model, task)
                    continue
                w = book.wrapper(arm, model, task)
                if model == "qwen2_5_omni" and arm in ("p2a", "p2"):
                    assert w["system"].startswith("You are a music ") and w["system"].endswith(" model."), w
                if model in ("audio_flamingo3", "music_flamingo"):
                    assert w["user"] == ("<sound>\n{text}" if arm in ("p2a", "p2") else "<sound>{text}"), w
                if model == "qwen3_omni":
                    assert (w["system"] is None) == (arm in ("p2a", "p2")), w
    assert [t for t in ABL if book.arm_applies("p2a", "music_flamingo", t)] == ["GTZAN", "GS_key"]
    assert not any(book.arm_applies("p2a", "qwen2_5_omni", t) for t in ABL)
    rec = load_test_records(ABL["GS_key"])[0]
    text, _ = book.user_text("p2", "music_flamingo", "GS_key", rec)
    assert text.startswith("What is the key of the track? Select exactly one key") and text.endswith("No explanation.\n"), text


PARITY = ["data/GTZAN/CMI_GTZAN.jsonl", "data/GS-key/CMI_GS_key.jsonl", "data/EMO/CMI_EMO_arousal.jsonl",
          "data/NSynth/CMI_Nsynth_pitch.jsonl", "data/arab_andalusian/CMI_ArabAndalusian_nawba.jsonl",
          "data/VocalSet/CMI_VocalSet_tech.jsonl", "data/MTG/CMI_MTG_instrument.jsonl", "data/DSing/CMI_DSing.jsonl",
          "data/songformer/CMI_SongFormBench.jsonl", "data/MusicCaps/CMI_MusicCaps.jsonl", "data/Guzheng/CMI_Guzheng_Tech.jsonl",
          "data/MedleyDB/CMI_MedleyDB.jsonl", "data/Beat-Transformer/CMI_gtzan_beat.jsonl"]


@check("subset: 13 x 10 parity rows and 13 x 2 other rows, all deliverable, deterministic, manifest rows = subset records")
def _():
    import glob
    other = sorted(f for f in glob.glob("data/*/CMI*.jsonl") if "yra" not in f and f not in PARITY)
    assert len(other) == 13, other
    for run in ("a", "b"):
        assert subset.main(["--n", "10", "--seed", "0", "--out", str(SCRATCH / f"sub_{run}/parity"),
                            "--manifest", str(SCRATCH / f"sub_{run}/parity_rows.json")] + PARITY) == 0
        assert subset.main(["--n", "2", "--seed", "0", "--out", str(SCRATCH / f"sub_{run}/other"),
                            "--manifest", str(SCRATCH / f"sub_{run}/other_rows.json")] + other) == 0
    for name in ("parity_rows.json", "other_rows.json"):
        a = json.load(open(SCRATCH / "sub_a" / name))
        b = json.load(open(SCRATCH / "sub_b" / name))
        for spec in list(a["tasks"].values()) + list(b["tasks"].values()):
            spec["subset"] = Path(spec["subset"]).name
        assert a == b, name
    man = json.load(open(SCRATCH / "sub_a" / "parity_rows.json"))["tasks"]
    assert len(man) == 13 and all(len(s["rows"]) == 10 for s in man.values())
    for task, spec in man.items():
        full = load_test_records(spec["source"])
        sub = load_test_records(spec["subset"])
        assert sub == [full[i] for i in spec["rows"]], task
        assert all(r["audio_end"] - r["audio_start"] <= 300 for r in sub), task
    nawba = man["ArabAndalusian_nawba"]
    assert nawba["deliverable_rows"] == 623 - 236, nawba["deliverable_rows"]
    oth = json.load(open(SCRATCH / "sub_a" / "other_rows.json"))["tasks"]
    assert len(oth) == 13 and all(len(s["rows"]) == 2 for s in oth.values())
    assert sum(s["test_rows"] - s["deliverable_rows"] for s in list(man.values()) + list(oth.values())) == 968


LONG = ["data/MTG/CMI_MTG_instrument.jsonl", "data/DSing/CMI_DSing.jsonl", "data/songformer/CMI_SongFormBench.jsonl",
        "data/MusicCaps/CMI_MusicCaps.jsonl", "data/Guzheng/CMI_Guzheng_Tech.jsonl", "data/MedleyDB/CMI_MedleyDB.jsonl",
        "data/Beat-Transformer/CMI_gtzan_beat.jsonl"]
SMOKE2C_ROWS = Path("logs/exp-001/smoke2c/parity_rows.json")  # optional: the manifest of an earlier smoke run


@check("subset --exclude: seed 0 still draws smoke2c's rows; a fresh 7 x 40 sample avoids them, is deterministic; a changed source is refused")
def _():
    man = json.load(open(SCRATCH / "sub_a" / "parity_rows.json"))["tasks"]
    if SMOKE2C_ROWS.exists():
        old = json.load(open(SMOKE2C_ROWS))["tasks"]
        assert {t: s["rows"] for t, s in man.items()} == {t: s["rows"] for t, s in old.items()}, "seed 0 no longer draws smoke2c's rows"
    else:
        print("   (smoke2c's manifest not found: that comparison skipped)")
    for run in ("a", "b"):
        assert subset.main(["--n", "40", "--seed", "1", "--exclude", str(SCRATCH / "sub_a" / "parity_rows.json"),
                            "--out", str(SCRATCH / f"conf_{run}/confirm"), "--manifest", str(SCRATCH / f"conf_{run}/confirm_rows.json")]
                           + LONG) == 0
    a = json.load(open(SCRATCH / "conf_a" / "confirm_rows.json"))
    b = json.load(open(SCRATCH / "conf_b" / "confirm_rows.json"))
    assert {t: s["rows"] for t, s in a["tasks"].items()} == {t: s["rows"] for t, s in b["tasks"].items()}
    assert sorted(a["tasks"]) == sorted(parity.OPEN), sorted(a["tasks"])
    assert a["exclude"] and a["exclude"][0]["sha256"]
    for task, spec in a["tasks"].items():
        assert len(spec["rows"]) == 40, (task, len(spec["rows"]))
        assert not set(spec["rows"]) & set(man[task]["rows"]), task
        assert spec["excluded_rows"] == 10, (task, spec["excluded_rows"])
        full = load_test_records(spec["source"])
        assert load_test_records(spec["subset"]) == [full[i] for i in spec["rows"]], task
    bad = json.load(open(SCRATCH / "sub_a" / "parity_rows.json"))
    bad["tasks"]["DSing"]["source_sha256"] = "0" * 64
    (SCRATCH / "bad_rows.json").write_text(json.dumps(bad))
    expect_raise(lambda: subset.main(["--n", "5", "--seed", "1", "--exclude", str(SCRATCH / "bad_rows.json"), "--out",
                                      str(SCRATCH / "conf_bad"), "--manifest", str(SCRATCH / "conf_bad.json"), LONG[1]]),
                 ValueError, "different file")


@check("runtools: identity written, accepted, refused when different")
def _():
    p = SCRATCH / "ident" / "x.identity.json"
    runtools.check_identity(p, {"a": 1, "b": [1, 2]})
    runtools.check_identity(p, {"b": [1, 2], "a": 1})
    expect_raise(lambda: runtools.check_identity(p, {"a": 2, "b": [1, 2]}), RuntimeError, "['a']")


@check("runtools: a torn last line (also mid UTF-8 character) is cut; a damaged middle line is an error")
def _():
    p = SCRATCH / "torn.jsonl"
    runtools.append_jsonl(p, [{"row": 0, "t": "é"}, {"row": 1, "t": "ü"}])
    full = p.read_bytes()
    p.write_bytes(full + '{"row": 2, "t": "é'.encode()[:-1])          # cut inside the 2-byte é
    rows = runtools.read_jsonl(p)
    assert [r["row"] for r in rows] == [0, 1] and p.read_bytes() == full
    runtools.append_jsonl(p, [{"row": 2}])
    assert [r["row"] for r in runtools.read_jsonl(p)] == [0, 1, 2]
    p.write_bytes(full.replace(b'"row": 1', b'"row: 1'))
    expect_raise(lambda: runtools.read_jsonl(p), RuntimeError, "line 2")


@check("runtools: greedy capture forces do_sample, sees stop, length and a conflicting caller")
def _():
    import torch

    class Owner:
        def generate(self, **kw):
            self.kw = kw
            n = kw["input_ids"].shape[1]
            new = kw.pop("_new")
            return torch.tensor([list(range(n)) + new])

    o = Owner()
    cap = runtools.GreedyCapture(o, {"do_sample": False}, cap=4, eos_ids=[9])
    o.generate(input_ids=torch.zeros(1, 3, dtype=torch.long), _new=[5, 9])
    g = cap.take()
    assert o.kw["do_sample"] is False and g["finish_reason"] == "stop" and g["n_output_tokens"] == 2 and g["n_prompt_tokens"] == 3
    o.generate(input_ids=torch.zeros(1, 3, dtype=torch.long), _new=[5, 6, 7, 8])
    assert cap.take()["finish_reason"] == "length"
    expect_raise(lambda: cap.take(), RuntimeError)
    expect_raise(lambda: o.generate(input_ids=torch.zeros(1, 3, dtype=torch.long), _new=[1], do_sample=True), ValueError)


# ---- the vLLM runner with a fake engine and processor
AUDIO_ID, HOP = 99, 160


class FakeProcessor:
    def __init__(self):
        self.feature_extractor = SimpleNamespace(sampling_rate=16000, hop_length=HOP)
        self.tokenizer = SimpleNamespace(convert_tokens_to_ids=lambda t: {"<|im_end|>": 151645, "<|audio_pad|>": AUDIO_ID}[t],
                                         eos_token="<|im_end|>", eos_token_id=151645)

    def apply_chat_template(self, conv, add_generation_prompt=True, tokenize=False):
        return json.dumps(conv)

    def batch_decode(self, seqs, skip_special_tokens=True, clean_up_tokenization_spaces=False):
        return [" ".join(map(str, s)) for s in seqs]

    def __call__(self, text, audio, return_tensors="np", padding=True):
        import numpy as np
        frames = len(audio[0]) // HOP                     # Whisper: the last partial hop is dropped
        return {"input_ids": np.array([[1, 2] + [AUDIO_ID] * frames + [3]])}


class FakeLLM:
    def __init__(self, bad_len=None):
        self.bad_len, self.calls = bad_len, []

    def generate(self, inputs, params, use_tqdm=False):
        self.calls.append(len(inputs))
        outs = []
        for x in inputs:
            audio = x["multi_modal_data"]["audio"][0]
            if self.bad_len is not None and len(audio) // HOP == self.bad_len // HOP:
                raise RuntimeError("bad input")
            frames = -(-len(audio) // HOP)                # vLLM pads to whole hops, then counts frames
            outs.append(SimpleNamespace(prompt_token_ids=[1, 2] + [AUDIO_ID] * frames + [3],
                                        outputs=[SimpleNamespace(token_ids=[7, len(audio) % 97], finish_reason="stop", stop_reason=None)]))
        return outs


def fake_runner(tmp, task_file, lengths, bad_len=None, max_tokens=1024):
    import numpy as np
    import torch
    lengths = dict(lengths)

    def fake_load_audio(path, target_sr, is_mono, is_normalize, pad, start, end):
        return torch.from_numpy(np.full((1, lengths[(path, start)]), 0.1, dtype=np.float32))

    vllm_infer.load_audio = fake_load_audio
    vllm_infer.resolve_audio_path = lambda rel: rel
    from concurrent.futures import ThreadPoolExecutor
    args = SimpleNamespace(model_key="qwen3_omni", model_path="/m", out=str(tmp / "out"), meta_dir=str(tmp / "meta"), limit=None,
                           max_audio_seconds=300.0, max_model_len=16384, extra_fields=True, chunk=3, check_prompt_ids=True, check_every=1,
                           show_prompts=1, task_files=[task_file])
    llm = FakeLLM(bad_len)
    ctx = {"processor": FakeProcessor(), "sr": 16000, "hop": HOP, "audio_pad": AUDIO_ID, "llm": llm, "params": None,
           "pool": ThreadPoolExecutor(2), "book": prompts.PromptBook(),
           "decoding": {"max_tokens": max_tokens}}
    return args, ctx, llm


@check("vLLM runner: whole-hop cut gives HF's audio token count; one bad input fails alone; resume after a torn line; identity")
def _():
    tmp = SCRATCH / "vllm"
    sub = json.load(open(SCRATCH / "sub_a" / "parity_rows.json"))["tasks"]["GTZAN"]["subset"]
    recs = load_test_records(sub)
    lengths = {(r["audio_path"][0], r["audio_start"]): 16000 * 30 + 37 * (i + 1) for i, r in enumerate(recs)}
    bad = lengths[(recs[4]["audio_path"][0], recs[4]["audio_start"])] + 3 * HOP + 17
    lengths[(recs[4]["audio_path"][0], recs[4]["audio_start"])] = bad
    args, ctx, llm = fake_runner(tmp, sub, lengths, bad_len=bad)
    code = vllm_infer.run_arm(args, "p0", "q3", ctx)
    assert code == 1, code                                       # row 4 failed
    meta = runtools.read_jsonl(tmp / "meta" / "q3" / "q3_GTZAN.gen.jsonl")
    assert sorted(m["row"] for m in meta) == [i for i in range(10) if i != 4]
    assert all(m["prompt_ids_equal"] and m["n_audio_tokens"] == m["n_audio_tokens_hf"] == m["n_samples"] // HOP for m in meta)
    assert all(m["n_samples_fed"] % HOP == 0 and m["n_samples"] - m["n_samples_fed"] < HOP for m in meta)
    summ = json.load(open(sorted((tmp / "meta" / "q3").glob("summary_p0_*.json"))[-1]))["GTZAN"]
    assert [f["row"] for f in summ["failed"]] == [4] and summ["missing_rows"] == []
    res = json.load(open(tmp / "out" / "q3" / "q3_GTZAN.jsonl"))
    assert [r["row"] for r in res] == [i for i in range(10) if i != 4] and all(r["arm"] == "p0" for r in res)
    # torn last line, then a rerun with the bad input fixed: only row 4 is generated, nothing is duplicated
    with open(tmp / "meta" / "q3" / "q3_GTZAN.gen.jsonl", "ab") as fh:
        fh.write(b'{"row": 4, "result": {"aud')
    args, ctx, llm = fake_runner(tmp, sub, lengths, bad_len=None)
    assert vllm_infer.run_arm(args, "p0", "q3", ctx) == 0
    assert llm.calls == [1], llm.calls
    meta = runtools.read_jsonl(tmp / "meta" / "q3" / "q3_GTZAN.gen.jsonl")
    assert sorted(m["row"] for m in meta) == list(range(10))
    res = json.load(open(tmp / "out" / "q3" / "q3_GTZAN.jsonl"))
    assert [r["row"] for r in res] == list(range(10))
    # without the cut, vLLM's count would be one more frame for these lengths: the fake engine shows the difference
    assert all(-(-n // HOP) == n // HOP + 1 for n in lengths.values())
    # a rerun with other decoding settings is refused
    args, ctx, llm = fake_runner(tmp, sub, lengths, max_tokens=512)
    expect_raise(lambda: vllm_infer.run_arm(args, "p0", "q3", ctx), RuntimeError, "decoding")


@check("vLLM runner: a waveform shorter than one hop fails its rows only")
def _():
    tmp = SCRATCH / "vllm_short"
    sub = json.load(open(SCRATCH / "sub_a" / "parity_rows.json"))["tasks"]["GTZAN"]["subset"]
    recs = load_test_records(sub)
    lengths = {(r["audio_path"][0], r["audio_start"]): 16000 * 30 for r in recs}
    lengths[(recs[0]["audio_path"][0], recs[0]["audio_start"])] = 100
    args, ctx, llm = fake_runner(tmp, sub, lengths)
    assert vllm_infer.run_arm(args, "p0", "q3", ctx) == 1
    summ = json.load(open(sorted((tmp / "meta" / "q3").glob("summary_p0_*.json"))[-1]))["GTZAN"]
    assert [f["row"] for f in summ["failed"]] == [0] and "shorter than one hop" in summ["failed"][0]["error"]


def write_shard(root, task, s, n, rows, recs, failed=(), identity=None):
    stem = root / f"{task}.shard{s}of{n}"
    root.mkdir(parents=True, exist_ok=True)
    res = []
    for i in rows:
        r = recs[i]
        res.append({"question": r["instruction"], "response": "x", "correct_answer": r["output"], "uuid": "",
                    "audioid": r["audio_path"][0], "audio_start": r["audio_start"], "audio_end": r["audio_end"], "other": "",
                    "arm": "p0", "examples": None, "row": i, "n_output_tokens": 2, "finish_reason": "stop"})
        runtools.append_jsonl(f"{stem}.gen.jsonl", [{"row": i, "n_output_tokens": 2}])
    json.dump(res, open(f"{stem}.json", "w"))
    json.dump({"rows": len(rows), "results": len(res), "failed": list(failed), "missing_rows": []}, open(f"{stem}.summary.json", "w"))
    json.dump(identity, open(f"{stem}.identity.json", "w"), sort_keys=True)


@check("HF merge: complete shards pass; a missing shard, failed rows or a repeated row fail")
def _():
    sub = json.load(open(SCRATCH / "sub_a" / "parity_rows.json"))["tasks"]["GTZAN"]["subset"]
    recs = load_test_records(sub)
    book = prompts.PromptBook()

    def run(case, mutate):
        root = SCRATCH / f"merge_{case}"
        args = SimpleNamespace(task_files=[sub], model_key="audio_flamingo3", model_path="/m", run_name="af3", out=str(root / "out"),
                               shard_dir=str(root / "shards"), limit=None, nshards=2, torch_dtype="auto", max_audio_seconds=300.0)
        ident = json.loads(json.dumps(hf_infer.run_identity(args, "p0", "GTZAN", book.wrapper("p0", "audio_flamingo3", "GTZAN"), sub, book), sort_keys=True))
        shard_rows = {0: [0, 2, 4, 6, 8], 1: [1, 3, 5, 7, 9]}
        mutate(shard_rows)
        for s, rows in shard_rows.items():
            write_shard(root / "shards" / "af3", "GTZAN", s, 2, rows, recs, failed=[{"row": 5}] if case == "failed" and s == 1 else (), identity=ident)
        code = hf_infer.merge(args, ["p0"], {"p0": "af3"}, book)
        report = json.load(open(root / "out" / "merge_report_af3.json"))["af3/GTZAN"]
        return code, report

    code, rep = run("ok", lambda r: None)
    assert code == 0 and rep["merged"] == 10 and not rep["problems"], rep
    code, rep = run("missing", lambda r: r.pop(1))
    assert code == 1 and any("no .json" in p for p in rep["problems"]) and any("rows missing" in p for p in rep["problems"]), rep
    code, rep = run("failed", lambda r: r[1].remove(5))
    assert code == 1 and any("1 failed" in p for p in rep["problems"]), rep
    code, rep = run("dup", lambda r: r[1].append(9))
    assert code == 1 and any("twice" in p for p in rep["problems"]), rep


def parity_case(name, mutate=None):
    tmp = SCRATCH / f"parity_{name}"
    man = json.load(open(SCRATCH / "sub_a" / "parity_rows.json"))
    oth = json.load(open(SCRATCH / "sub_a" / "other_rows.json"))
    (tmp / "ref").mkdir(parents=True)
    (tmp / "meta" / "qwen3_omni").mkdir(parents=True)
    logs = {"hf": "", "vllm": ""}
    fmt = {"GTZAN": "x_GTZAN genre Acc: {:.4f}", "GS_key": "G-Mean: {:.4f}", "EMO_arousal": "R2: {:.4f}", "Nsynth_pitch": "Acc: {:.4f}",
           "ArabAndalusian_nawba": "Acc: {:.4f}", "VocalSet_tech": "Acc: {:.4f}", "MTG_instrument": "BERT\n ROC-AUC: 0.5\nx GTE-Qwen\n ROC-AUC: {:.4f}",
           "DSing": "WER: {:.2f}", "SongFormBench": "Song Structure Boundary F1@3.0s: {:.2f}", "MusicCaps": "METEOR Score: {}",
           "Guzheng_Tech": "Macro F1: {:.2f}", "MedleyDB": "Accuracy: {:.4f}", "gtzan_beat": "BEAT_TRACKING F1: {:.2f}"}
    scale = {"DSing": 100, "SongFormBench": 100, "Guzheng_Tech": 100, "gtzan_beat": 100}
    state = {"ref": {}, "vllm": {}, "score": {}}
    for task, spec in list(man["tasks"].items()) + list(oth["tasks"].items()):
        n = len(spec["rows"])
        state["vllm"][task] = [{"row": i, "result": {"response": f"r{i}"}, "finish_reason": "stop", "prompt_ids_equal": True,
                                "n_audio_tokens": 10, "n_audio_tokens_hf": 10} for i in range(n)]
        if task in man["tasks"]:
            state["ref"][task] = [{"row": i, "result": {"response": f"r{i}"}, "finish_reason": "stop"} for i in range(n)]
            state["score"][task] = [0.5, 0.5]
    if mutate:
        mutate(state)
    for task, rows in state["vllm"].items():
        runtools.append_jsonl(tmp / "meta" / "qwen3_omni" / f"qwen3_omni_{task}.gen.jsonl", rows)
    for task, rows in state["ref"].items():
        runtools.append_jsonl(tmp / "ref" / f"qwen3_omni_{task}.gen.jsonl", rows)
    for task, (a, b) in state["score"].items():
        logs["hf"] += f"=== {task}\n" + fmt[task].format(a * scale.get(task, 1)) + "\n"
        logs["vllm"] += f"=== {task}\n" + fmt[task].format(b * scale.get(task, 1)) + "\n"
    for k, v in logs.items():
        (tmp / f"{k}.log").write_text(v)
    code = parity.main(["--rows", str(SCRATCH / "sub_a" / "parity_rows.json"), "--other-rows", str(SCRATCH / "sub_a" / "other_rows.json"),
                        "--ref-meta", str(tmp / "ref"), "--meta", str(tmp / "meta" / "qwen3_omni"),
                        "--ref-eval", str(tmp / "hf.log"), "--new-eval", str(tmp / "vllm.log"), "--out", str(tmp / "p.json")])
    return code, json.load(open(tmp / "p.json"))


@check("parity gate: passes when all agree; fails on a missing HF row, a prompt mismatch, a one-sided cap hit, a score gap, 7/10 short")
def _():
    code, rep = parity_case("ok")
    assert code == 0 and rep["gate"]["pass"] and rep["gate"]["prompt_ids_checked"] == 156, rep["gate"]
    code, rep = parity_case("missing", lambda s: s["ref"]["DSing"].pop())
    assert code == 1 and not rep["gate"]["coverage_ok"], rep["gate"]
    code, rep = parity_case("ids", lambda s: s["vllm"]["SDD"][1].update(prompt_ids_equal=False))
    assert code == 1 and not rep["gate"]["prompt_ids_ok"], rep["gate"]
    code, rep = parity_case("cap", lambda s: s["vllm"]["gtzan_beat"][3].update(finish_reason="length"))
    assert code == 1 and not rep["gate"]["open_ok"] and rep["tasks"]["gtzan_beat"]["cap_hit"]["one_sided_rows"] == [3], rep["tasks"]["gtzan_beat"]
    code, rep = parity_case("score", lambda s: s["score"].update(MedleyDB=[0.5, 0.3]))
    assert code == 1 and rep["tasks"]["MedleyDB"]["gate_reasons"], rep["tasks"]["MedleyDB"]
    code, rep = parity_case("short", lambda s: [s["vllm"]["GTZAN"][i]["result"].update(response="other") for i in range(3)])
    assert code == 1 and not rep["gate"]["short_ok"] and rep["tasks"]["GTZAN"]["identical"] == "7/10", rep["tasks"]["GTZAN"]
    code, rep = parity_case("short_ok", lambda s: [s["vllm"]["GTZAN"][i]["result"].update(response="other") for i in range(2)])
    assert code == 0, rep["gate"]
    code, rep = parity_case("noeval", lambda s: s["score"].pop("DSing"))
    assert code == 1 and "no score in an eval log" in rep["tasks"]["DSing"]["gate_reasons"], rep["tasks"]["DSing"]



def parity_long_case(name, mutate=None):
    """--gate long-v2 on the seven OPEN tasks of sub_a's manifest (no other rows); stop rows end in <|im_end|>."""
    tmp = SCRATCH / f"plong_{name}"
    full = json.load(open(SCRATCH / "sub_a" / "parity_rows.json"))
    man = dict(full, tasks={t: s for t, s in full["tasks"].items() if t in parity.OPEN})
    (tmp / "ref").mkdir(parents=True)
    (tmp / "meta" / "qwen3_omni").mkdir(parents=True)
    (tmp / "rows.json").write_text(json.dumps(man))
    fmt = {"MTG_instrument": "x GTE-Qwen\n ROC-AUC: {:.4f}", "DSing": "WER: {:.2f}", "SongFormBench": "Boundary F1@3.0s: {:.2f}",
           "MusicCaps": "METEOR Score: {}", "Guzheng_Tech": "Macro F1: {:.2f}", "MedleyDB": "Accuracy: {:.4f}",
           "gtzan_beat": "BEAT_TRACKING F1: {:.2f}"}
    scale = {"DSing": 100, "SongFormBench": 100, "Guzheng_Tech": 100, "gtzan_beat": 100}
    state = {"ref": {}, "vllm": {}, "score": {}}
    for task, spec in man["tasks"].items():
        n = len(spec["rows"])
        state["vllm"][task] = [{"row": i, "result": {"response": f"r{i}"}, "finish_reason": "stop", "token_ids": [7, 8, 151645],
                                "prompt_ids_equal": True, "n_audio_tokens": 10, "n_audio_tokens_hf": 10} for i in range(n)]
        state["ref"][task] = [{"row": i, "result": {"response": f"r{i}"}, "finish_reason": "stop", "token_ids": [7, 8, 151645]}
                              for i in range(n)]
        state["score"][task] = [0.5, 0.5]
    if mutate:
        mutate(state)
    for task, rows in state["vllm"].items():
        runtools.append_jsonl(tmp / "meta" / "qwen3_omni" / f"qwen3_omni_{task}.gen.jsonl", rows)
    for task, rows in state["ref"].items():
        runtools.append_jsonl(tmp / "ref" / f"qwen3_omni_{task}.gen.jsonl", rows)
    logs = {"hf": "", "vllm": ""}
    for task, (a, b) in state["score"].items():
        logs["hf"] += f"=== {task}\n" + fmt[task].format(a * scale.get(task, 1)) + "\n"
        logs["vllm"] += f"=== {task}\n" + fmt[task].format(b * scale.get(task, 1)) + "\n"
    for k, v in logs.items():
        (tmp / f"{k}.log").write_text(v)
    code = parity.main(["--gate", "long-v2", "--rows", str(tmp / "rows.json"), "--ref-meta", str(tmp / "ref"),
                        "--meta", str(tmp / "meta" / "qwen3_omni"), "--ref-eval", str(tmp / "hf.log"), "--new-eval", str(tmp / "vllm.log"),
                        "--out", str(tmp / "p.json")])
    return code, json.load(open(tmp / "p.json"))


def cap(state, side, task, i):
    row = state[side][task][i]
    row.update(finish_reason="length", token_ids=[7] * 1024)
    row["result"]["response"] = "loop " * 30


@check("parity --gate long-v2: passes when all agree and on balanced one-sided caps; fails on a lean, a bad ending, a score gap, a SHORT task")
def _():
    code, rep = parity_long_case("ok")
    assert code == 0 and rep["gate"]["pass"] and rep["gate"]["prompt_ids_checked"] == 70 and rep["gate"]["short_ok"] is None, rep["gate"]
    def balanced(s):
        for side, task, i in (("vllm", "gtzan_beat", 1), ("vllm", "MedleyDB", 2), ("ref", "MedleyDB", 5), ("ref", "SongFormBench", 0)):
            cap(s, side, task, i)
    code, rep = parity_long_case("balanced", balanced)
    g = rep["gate"]
    assert code == 0 and g["one_sided"]["rows"] == 4 and g["one_sided"]["capped_vllm_only"] == 2 and g["one_sided_ok"], g
    assert rep["tasks"]["MedleyDB"]["gate_ok"] and rep["tasks"]["MedleyDB"]["cap_hit"]["one_sided_rows"] == [2, 5], rep["tasks"]["MedleyDB"]
    def lean(s):
        for i in range(7):
            cap(s, "vllm", "gtzan_beat", i)
    code, rep = parity_long_case("lean", lean)
    g = rep["gate"]
    assert code == 1 and not g["one_sided_ok"] and g["one_sided"]["capped_vllm_only"] == 7 and abs(g["one_sided"]["sign_test_p"] - 0.015625) < 1e-9, g
    assert parity.sign_test_p(3, 7) == 1.0 and parity.sign_test_p(0, 0) == 1.0 and abs(parity.sign_test_p(1, 6) - 0.21875) < 1e-12
    code, rep = parity_long_case("eot", lambda s: s["vllm"]["DSing"][4].update(token_ids=[7, 151643]))
    assert code == 1 and rep["gate"]["endings_bad"] == ["DSing:4:vllm"], rep["gate"]
    code, rep = parity_long_case("other", lambda s: s["ref"]["MusicCaps"][0].update(finish_reason="other", token_ids=[7, 8]))
    assert code == 1 and rep["gate"]["endings_bad"] == ["MusicCaps:0:hf"], rep["gate"]
    code, rep = parity_long_case("score", lambda s: s["score"].update(MedleyDB=[0.5, 0.3]))
    assert code == 1 and not rep["gate"]["open_ok"] and rep["tasks"]["MedleyDB"]["gate_reasons"], rep["tasks"]["MedleyDB"]
    expect_raise(lambda: parity.main(["--gate", "long-v2", "--rows", str(SCRATCH / "sub_a" / "parity_rows.json"), "--ref-meta", "x",
                                      "--meta", "y", "--ref-eval", "a", "--new-eval", "b", "--out", str(SCRATCH / "x.json")]),
                 ValueError, "are not OPEN")
    expect_raise(lambda: parity.main(["--rows", str(SCRATCH / "sub_a" / "parity_rows.json"), "--ref-meta", "x", "--meta", "y",
                                      "--ref-eval", "a", "--new-eval", "b", "--out", str(SCRATCH / "x.json")]),
                 ValueError, "needs --other-rows")


@check("score: coverage passes the exact deliverable rows (p0 and other arms), fails a missing, moved or changed row; top50 tags; --arm-of")
def _():
    from cmi_exp import score
    for task, f in ABL.items():
        recs = load_test_records(f)
        rows = [{"question": r["instruction"], "response": "x", "correct_answer": r["output"], "uuid": r.get("uuid", ""),
                 "audioid": r["audio_path"][0], "audio_start": r["audio_start"], "audio_end": r["audio_end"], "other": ""} for r in recs]
        assert score.coverage(f, rows, 300.0)["problems"] == [], task
        arm = [dict(r, question="changed", arm="p1") for r in rows]
        assert score.coverage(f, arm, 300.0)["problems"] == [], task
        assert score.coverage(f, [dict(r, arm="p0") if i == 5 else r for i, r in enumerate(arm)], 300.0)["problems"], task
        assert score.coverage(f, rows[:-1], 300.0)["problems"], task
        assert score.coverage(f, rows[1:] + rows[:1], 300.0)["problems"], task
        assert score.coverage(f, [dict(r, correct_answer="y") if i == 7 else r for i, r in enumerate(rows)], 300.0)["problems"], task
    nawba = "data/arab_andalusian/CMI_ArabAndalusian_nawba.jsonl"
    recs = load_test_records(nawba)
    keep = [r for r in recs if r["audio_end"] - r["audio_start"] <= 300]
    rows = [{"question": r["instruction"], "correct_answer": r["output"], "audioid": r["audio_path"][0], "audio_start": r["audio_start"],
             "audio_end": r["audio_end"]} for r in keep]
    c = score.coverage(nawba, rows, 300.0)
    assert c["problems"] == [] and c["deliverable_rows"] == 387 and c["test_rows"] == 623, c
    tags = score.top50_tags()
    assert len(tags) == 50 and tags[0] == "alternative" and tags[-1] == "relaxing" and "acousticguitar" in tags, tags
    out = SCRATCH / "score_armof"
    code = score.main(list(ABL.values()) + ["--results", str(SCRATCH / "none"), "--model", "m", "--out", str(out),
                                            "--coverage-only", "--arm-of", "audio_flamingo3:p2a"])
    cov = json.load(open(out / "coverage.json"))
    assert code == 1 and sorted(cov["tasks"]) == ["GS_key", "GTZAN"], cov



def drop_broken_pandas():
    """In some base environments pandas is an empty namespace directory; sklearn uses sys.modules["pandas"].DataFrame when it is loaded."""
    if "pandas" in sys.modules and not hasattr(sys.modules["pandas"], "DataFrame"):
        del sys.modules["pandas"]


@check("exp-004: weighted AUC/AP equal sklearn's (ties, sample weights, zero weights); Holm; Spearman")
def _():
    drop_broken_pandas()
    import numpy as np
    from sklearn.metrics import average_precision_score, roc_auc_score
    from scipy.stats import spearmanr
    from cmi_exp import bias_stats as bs
    rng = np.random.default_rng(1)
    for trial in range(30):
        n = int(rng.integers(20, 400))
        s = np.round(rng.normal(size=n), int(rng.integers(0, 3)))          # many ties
        y = rng.random(n) < rng.uniform(0.05, 0.5)
        if y.all() or not y.any():
            continue
        W = rng.integers(0, 4, size=(5, n)).astype(float)
        W[0] = 1
        auc, ap = bs.auc_ap(W, y, *bs.prep(s))
        for b in range(5):
            m = W[b] > 0
            if y[m].all() or not y[m].any():
                assert np.isnan(auc[b]), (auc[b], b)
                continue
            drop_broken_pandas()
            assert abs(auc[b] - roc_auc_score(y, s, sample_weight=W[b])) < 1e-10, (trial, b)
            assert abs(ap[b] - average_precision_score(y[m], s[m], sample_weight=W[b][m])) < 1e-10, (trial, b)
    assert bs.holm([0.01, 0.04, 0.03, 0.5]) == [0.04, 0.09, 0.09, 0.5], bs.holm([0.01, 0.04, 0.03, 0.5])
    a, b = rng.normal(size=50).round(1), rng.normal(size=50).round(1)
    assert abs(bs.spearman(a, b) - spearmanr(a, b)[0]) < 1e-12
    # centred p: (count + 1)/(B' + 1) over the defined draws
    assert abs(bs.centred_p(0.5, [0.5] * 9 + [np.nan]) - 0.1) < 1e-12, bs.centred_p(0.5, [0.5] * 9 + [np.nan])
    assert bs.centred_p(0.5, [1.0, 0.0, 0.5]) == 0.75 and bs.centred_p(np.nan, [1.0]) is None
    # fixed weights: estimated once, a constant AUC floored, its index returned
    D = np.c_[rng.normal(0.6, 0.02, 100), np.full(100, 0.7), rng.normal(0.5, 0.05, 100)]
    D[3, 2] = np.nan
    w, floored = bs.inv_var_weights(D)
    assert list(floored) == [1] and w[1] == 1 / bs.VAR_FLOOR and abs(w[0] - 1 / np.nanvar(D[:, 0])) < 1e-9, (w, floored)
    # a fit over a fixed label set is undefined when one of its labels is
    X = np.c_[np.ones(5), np.arange(5.0)]
    y = np.array([0.5, 0.6, np.nan, 0.8, 0.9])
    need = np.ones(5, bool)
    assert np.all(np.isnan(bs.wls(y, X, np.ones(5), need))) and np.all(np.isfinite(bs.wls(y, X, np.ones(5))))
    beta = bs.wls(np.array([0.5, 0.6, 0.7, 0.8, 0.9]), X, np.ones(5), need)
    assert abs(beta[0] - 0.5) < 1e-12 and abs(beta[1] - 0.1) < 1e-12, beta


@check("exp-004: bias_scores and bias_stats end to end on fake outputs (old and row-numbered layouts), B=200")
def _():
    import numpy as np
    from cmi_exp import bias_data as bd, bias_scores, bias_stats
    root = SCRATCH / "e004"
    emb_dir = root / "emb" / "bge"
    (emb_dir / "labels").mkdir(parents=True)
    rng = np.random.default_rng(2)
    vocab = [f"answer {k}" for k in range(40)]
    runs = {}
    for name, old in (("qwen2", True), ("flamingo", True), ("qwen3_omni", False)):
        d = root / "runs" / name
        d.mkdir(parents=True)
        runs[name] = d
        for task in bd.TASKS:
            rows = bd.test_rows(task)
            recs = []
            for r in rows:
                rec = {"question": r["instruction"], "response": vocab[int(rng.integers(0, 40))], "correct_answer": r["gold"],
                       "audioid": ("../testdata/" if old else "data/") + r["rel"]}
                if not old:
                    rec["row"] = r["row"]
                recs.append(rec)
            if name == "flamingo":
                recs = recs[3:]                                   # a model missing rows
            json.dump(recs, open(d / f"{name}_{task}.jsonl", "w"))
    texts = sorted({v.lower().strip() for v in vocab})
    with open(emb_dir / "texts.jsonl", "w") as fh:
        for x in texts:
            fh.write(json.dumps(x) + "\n")
    np.save(emb_dir / "emb.npy", rng.normal(size=(len(texts), 8)).astype(np.float16))
    for task in bd.TASKS:
        labs = bd.labels(task)
        np.save(emb_dir / "labels" / f"{task}.npy", rng.normal(size=(len(labs), 8)).astype(np.float16))
        (emb_dir / "labels" / f"{task}.json").write_text(json.dumps(labs))
    (emb_dir / "manifest.json").write_text(json.dumps({"scorer": "bge"}))
    specs = [f"{n}={d}" for n, d in runs.items()]
    args = ["--emb", str(emb_dir), "--out", str(root / "scores")]
    for sp in specs:
        args += ["--run", sp]
    bias_scores.main(args)
    al = json.load(open(root / "scores" / "alignment.json"))
    assert al["flamingo/MTT"]["missing_rows"] == 3 and al["qwen3_omni/MTG_genre"]["aligned"] == 11479, al
    assert all(v.get("gold_mismatch", 0) == 0 and v.get("unmatched_records", 0) == 0 for v in al.values()), al
    args = ["--scores", str(root / "scores"), "--out", str(root / "stats"), "--B", "200", "--no-naming"]
    for sp in specs:
        args += ["--run", sp]
    bias_stats.main(args)
    import csv
    rows = list(csv.DictReader(open(root / "stats" / "track" / "labels.csv")))
    assert len(rows) == 3 * (50 + 40 + 87 + 56), len(rows)
    bongo = [r for r in rows if r["model"] == "qwen2" and r["task"] == "MTG_instrument" and r["label"] == "bongo"][0]
    assert int(bongo["n_pos"]) == 21 and bongo["small_n"] == "True", bongo
    piano = [r for r in rows if r["model"] == "qwen2" and r["task"] == "MTG_instrument" and r["label"] == "piano"][0]
    assert int(piano["n_pos"]) == 1627, piano
    male = [r for r in rows if r["model"] == "qwen2" and r["task"] == "MTT" and r["label"] == "male"][0]
    assert int(male["n_pos"]) == 264, male
    z = np.load(root / "scores" / "qwen2__MTG_genre.npz")
    drop_broken_pandas()
    from sklearn.metrics import roc_auc_score
    t = np.load(root / "scores" / "test_MTG_genre.npz")
    j = list(t["labels"]).index("world")
    assert abs(float([r for r in rows if r["model"] == "qwen2" and r["task"] == "MTG_genre" and r["label"] == "world"][0]["auc"])
               - roc_auc_score(t["Y"][z["row"], j], z["S"][:, j])) < 1e-5
    for r in rows:
        if r["auc"] and r["auc_lo"]:
            assert float(r["auc_lo"]) - 1e-9 <= float(r["auc"]) + 0.05 and float(r["auc"]) - 0.05 <= float(r["auc_hi"]) + 1e-9, r
    c = json.load(open(root / "stats" / "track" / "contrasts.json"))
    pm = c["per_model"]["qwen3_omni"]
    assert pm["instrument_bongo_minus_matched"]["matched_equals_plan"], pm["instrument_bongo_minus_matched"]
    assert pm["mtt_gender_union"]["clips_female"] == 496 and pm["mtt_gender_union"]["clips_male"] == 394 \
        and pm["mtt_gender_union"]["clips_both"] == 17, pm["mtt_gender_union"]
    assert len(c["main_family"]) == 6 and all("p_holm" in c["per_model"][n][k] for n, k in (x.split("/") for x in c["main_family"]))
    g = pm["genre_world8"]
    assert {"ols_value", "ols_ci", "undefined_draws"} <= set(g) and isinstance(g["undefined_draws"], int), g
    assert g["p"] is None or g["p"] >= 1 / 201, g
    assert "undefined_draws" in pm["instrument_bongo_minus_matched"], pm["instrument_bongo_minus_matched"]
    f = json.load(open(root / "stats" / "track" / "frequency.json"))
    assert set(f) == set(bd.TASKS) and f["MTG_emotion"]["descriptive_only"], list(f)
    for task, v in f.items():
        assert "pooled_fe_undefined_draws" in v, (task, v)
        for m, per in v["models"].items():
            assert {"wls_undefined_draws", "spearman_undefined_draws", "labels_with_floored_variance"} <= set(per), (task, m)
    units = json.load(open(root / "stats" / "units.json"))
    assert units["MTT"] == 1129, units


fails = [r for r in RESULTS if not r[1]]
print(f"\n{len(RESULTS) - len(fails)}/{len(RESULTS)} checks passed")
for name, _, err in fails:
    print(f"FAILED: {name}: {err}")
sys.exit(1 if fails else 0)
