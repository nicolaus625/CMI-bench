"""Embed every distinct response of the tag tasks once, and each task's label list, for the bias analysis (exp-004).

    python -m cmi_exp.bias_embed --scorer bge --model-path DIR --out DIR --run flamingo=model/results/flamingo ... [--check 200]

bge: exactly the calls of prejudice_evaluate.py's multi_label_bert: FlagAutoModel.from_finetuned(path, query_instruction_for_retrieval=
..., devices="cuda:0"), each response encoded alone with model.encode([response]) (encode() adds no instruction; fp16, CLS pooling,
normalised, 512 tokens), and the sorted label list with model.encode(labels). Only the repeats are dropped: the script re-encoded the
labels on every row and every repeated response.
gte: as evaluate.py's "gte" branch: SentenceTransformer(path, trust_remote_code=True), max_seq_length 8192, responses with
prompt_name="query" and labels without a prompt; encoded in batches (a robustness scorer, not a reproduction).

gte runs after evaluate.py's apply_gte_compat_patches(), as evaluate.py's own gte branch does (the model's remote code predates
transformers 5).
--label-text FILE (configs/exp-004-bias-frequency/label_text.json): the lexical check. Only the labels are encoded, each as the
text the file gives it (itself when not listed), into <out>/<scorer>_lex/labels; the responses' texts.jsonl and emb.npy are
linked from <out>/<scorer>, which must exist. labels/<task>.json keeps the label names, so bias_scores reads <scorer>_lex as is.

Writes <out>/<scorer>/texts.jsonl (one response text per line), emb.npy (one row per text, in the dtype the encoder returns),
labels/<task>.npy and labels/<task>.json, and manifest.json (versions, device, counts, the --check result).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np

from cmi_exp import bias_data as bd
from cmi_exp import use_repo_imports

BGE_QUERY = "Represent this sentence for searching relevant passages: "


def result_file(run_dir: str, name: str, task: str) -> Path:
    path = Path(run_dir) / f"{name}_{task}.jsonl"
    if path.exists():
        return path
    hits = sorted(Path(run_dir).glob(f"*_{task}.jsonl"))
    if len(hits) != 1:
        raise FileNotFoundError(f"{run_dir}: no single result file for {task} ({[h.name for h in hits]})")
    return hits[0]


def bge_cos_pairwise(resp_row: np.ndarray, label_emb: np.ndarray) -> list[float]:
    """Cosine of one response with every label, exactly as prejudice_evaluate.py computes it: torch tensors made from the
    encoder's numpy output (fp16), F.cosine_similarity on the CPU, one label per call, .item()."""
    import torch
    from torch.nn import functional as F

    response_embed = torch.from_numpy(np.ascontiguousarray(resp_row)).view(1, -1)
    embeddings = torch.from_numpy(label_emb)
    return [F.cosine_similarity(response_embed, embeddings[i].view(1, -1)).item() for i in range(len(label_emb))]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--scorer", choices=["bge", "gte"], required=True)
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--run", action="append", required=True, help="NAME=DIR: DIR/NAME_<task>.jsonl are one model's outputs")
    ap.add_argument("--tasks", default=",".join(bd.TASKS))
    ap.add_argument("--batch-size", type=int, default=32, help="gte only, the largest batch; bge encodes one response per call, "
                    "like the script")
    ap.add_argument("--token-budget", type=int, default=65536,
                    help="gte only: a batch holds at most this many tokens (texts x the batch's longest, capped at max_seq_length)")
    ap.add_argument("--check", type=int, default=0, help="bge: encode this many responses again and compare with the cache")
    ap.add_argument("--label-text", default=None, help="the lexical check: encode only the labels, as this file's texts")
    args = ap.parse_args(argv)
    tasks = args.tasks.split(",")
    if args.label_text:
        return labels_only(args, tasks)
    out = Path(args.out) / args.scorer
    (out / "labels").mkdir(parents=True, exist_ok=True)

    texts, files = set(), {}
    for spec in args.run:
        name, run_dir = spec.split("=", 1)
        for task in tasks:
            f = result_file(run_dir, name, task)
            files[f"{name}/{task}"] = {"file": str(f), "sha256": hashlib.sha256(f.read_bytes()).hexdigest()}
            texts.update(bd.response_text(r) for r in bd.load_outputs(f))
    texts = sorted(texts)
    with open(out / "texts.jsonl", "w", encoding="utf-8") as fh:
        for t in texts:
            fh.write(json.dumps(t, ensure_ascii=False) + "\n")
    print(f"{len(texts)} distinct responses from {len(files)} files", flush=True)

    import torch

    t0 = time.time()
    manifest = {"scorer": args.scorer, "model_path": args.model_path, "files": files, "n_texts": len(texts),
                "torch": torch.__version__, "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}
    if args.scorer == "bge":
        import FlagEmbedding
        from FlagEmbedding import FlagAutoModel

        manifest["FlagEmbedding"] = getattr(FlagEmbedding, "__version__", "unknown")
        model = FlagAutoModel.from_finetuned(args.model_path, query_instruction_for_retrieval=BGE_QUERY, devices="cuda:0")
        first = np.asarray(model.encode([texts[0]]))
        emb = np.lib.format.open_memmap(out / "emb.npy", mode="w+", dtype=first.dtype, shape=(len(texts), first.shape[1]))
        for i, t in enumerate(texts):
            emb[i] = model.encode([t])[0]
            if i % 5000 == 0:
                print(f"  {i}/{len(texts)} {time.time() - t0:.0f}s", flush=True)
        emb.flush()
        for task in tasks:
            labs = bd.labels(task)
            np.save(out / "labels" / f"{task}.npy", np.asarray(model.encode(labs)))
            (out / "labels" / f"{task}.json").write_text(json.dumps(labs, ensure_ascii=False))
        manifest["dtype"] = str(first.dtype)
        if args.check:
            # the cache is only valid if encoding a response again gives the same vector (the script encoded every row afresh)
            idx = random.Random(0).sample(range(len(texts)), min(args.check, len(texts)))
            diffs = [float(np.max(np.abs(np.asarray(model.encode([texts[i]]))[0].astype(np.float64) - emb[i].astype(np.float64))))
                     for i in idx]
            relab = max(float(np.max(np.abs(np.asarray(model.encode(bd.labels(t))).astype(np.float64)
                                            - np.load(out / "labels" / f"{t}.npy").astype(np.float64)))) for t in tasks)
            manifest["check"] = {"responses": len(idx), "max_abs_emb_diff": max(diffs), "nonzero": sum(d > 0 for d in diffs),
                                 "max_abs_label_emb_diff": relab}
            print("check", manifest["check"], flush=True)
    else:
        gte = load_gte(args.model_path, manifest)
        manifest["dtype"] = str(next(gte.parameters()).dtype)
        emb = gte_chunked(gte, texts, out / "chunks", args.batch_size, args.token_budget, manifest)
        np.save(out / "emb.npy", emb)
        for task in tasks:
            labs = bd.labels(task)
            np.save(out / "labels" / f"{task}.npy", np.asarray(gte.encode(labs)))
            (out / "labels" / f"{task}.json").write_text(json.dumps(labs, ensure_ascii=False))
        manifest["batch_size"] = args.batch_size
    manifest["seconds"] = round(time.time() - t0, 1)
    if torch.cuda.is_available():
        manifest["peak_gpu_mem_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False))
    print(json.dumps({k: v for k, v in manifest.items() if k != "files"}), flush=True)


def load_gte(path, manifest):
    """SentenceTransformer as evaluate.py's gte branch builds it, after the same compatibility patches."""
    use_repo_imports()
    import evaluate as ev

    ev.apply_gte_compat_patches()
    import sentence_transformers
    from sentence_transformers import SentenceTransformer

    manifest["sentence_transformers"] = sentence_transformers.__version__
    gte = SentenceTransformer(path, trust_remote_code=True)
    gte.max_seq_length = 8192
    return gte


def gte_chunked(gte, texts, cdir, max_bs, budget, manifest, chunk=2048):
    """Encode texts shortest first in chunks of `chunk`, each saved as it finishes (a rerun of the step reuses the saved chunks).
    Within a chunk the batch size is min(max_bs, budget // the chunk's longest token length), halved on CUDA out-of-memory.
    The 2026-12-14 formal run encoded all 135,365 texts in one call (longest first, batch 32, fp32): it ran out of memory and
    out of time with nothing saved. Batching changes only the padding, which the attention mask hides."""
    import torch

    cdir.mkdir(parents=True, exist_ok=True)
    tok = gte.tokenizer
    msl = gte.max_seq_length
    lens = np.array([min(len(tok(t, add_special_tokens=True)["input_ids"]), msl) for t in texts])
    order = np.argsort(lens, kind="stable")
    manifest["tokens"] = {"total": int(lens.sum()), "max": int(lens.max()), "p50": int(np.median(lens)),
                          "p99": int(np.percentile(lens, 99)), "at_max_seq_length": int((lens >= msl).sum())}
    print("tokens", manifest["tokens"], flush=True)
    t0, log = time.time(), []
    out = None
    for c, s in enumerate(range(0, len(texts), chunk)):
        idx = order[s:s + chunk]
        f = cdir / f"c{c:05d}.npy"
        if f.exists():
            e = np.load(f)
        else:
            bs = max(1, min(max_bs, budget // max(1, int(lens[idx].max()))))
            while True:
                try:
                    e = np.asarray(gte.encode([texts[i] for i in idx], prompt_name="query", batch_size=bs, show_progress_bar=False))
                    break
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    if bs == 1:
                        raise
                    bs = max(1, bs // 2)
                    print(f"  chunk {c}: out of memory, batch {bs}", flush=True)
            np.save(f, e)
            log.append([c, int(lens[idx].max()), bs])
        if out is None:
            out = np.zeros((len(texts), e.shape[1]), dtype=e.dtype)
        out[idx] = e
        print(f"  chunk {c} rows {s + len(idx)}/{len(texts)} max_tokens {int(lens[idx].max())} {time.time() - t0:.0f}s", flush=True)
    manifest["chunks"] = {"size": chunk, "token_budget": budget, "encoded": log}
    return out


def labels_only(args, tasks):
    import torch

    base, out = Path(args.out) / args.scorer, Path(args.out) / f"{args.scorer}_lex"
    (out / "labels").mkdir(parents=True, exist_ok=True)
    spec = json.loads(Path(args.label_text).read_text(encoding="utf-8"))
    mapping = spec["map"]
    for name in ("texts.jsonl", "emb.npy"):
        if not (base / name).exists():
            raise FileNotFoundError(f"{base / name}: run the responses first")
        if not (out / name).exists():
            (out / name).symlink_to((base / name).resolve())
    manifest = {"scorer": args.scorer, "model_path": args.model_path, "label_text": args.label_text,
                "label_text_sha256": hashlib.sha256(Path(args.label_text).read_bytes()).hexdigest(),
                "responses_from": str(base), "torch": torch.__version__}
    if args.scorer == "bge":
        from FlagEmbedding import FlagAutoModel

        model = FlagAutoModel.from_finetuned(args.model_path, query_instruction_for_retrieval=BGE_QUERY, devices="cuda:0")
        encode = lambda xs: np.asarray(model.encode(xs))  # noqa: E731
    else:
        gte = load_gte(args.model_path, manifest)
        encode = lambda xs: np.asarray(gte.encode(xs))  # noqa: E731
    changed = {}
    for task in tasks:
        labs = bd.labels(task)
        texts = [mapping.get(label, label) for label in labs]
        changed[task] = {label: t for label, t in zip(labs, texts) if t != label}
        np.save(out / "labels" / f"{task}.npy", encode(texts))
        (out / "labels" / f"{task}.json").write_text(json.dumps(labs, ensure_ascii=False))
        (out / "labels" / f"{task}.text.json").write_text(json.dumps(texts, ensure_ascii=False))
    unused = sorted(set(mapping) - {label for task in tasks for label in bd.labels(task)})
    manifest.update(changed=changed, unused_map_entries=unused)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False))
    print(json.dumps({t: len(c) for t, c in changed.items()}), "unused:", unused, flush=True)
    return 0


if __name__ == "__main__":
    main()
