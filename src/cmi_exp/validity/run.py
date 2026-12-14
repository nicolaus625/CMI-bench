"""Run one format-view implementation, with the shared scorer view, over the result files listed in a sources file, writing
one JSON line per row (plan appendix A.4): model, task, file, row, primary, flags, parsed, scorer_answer, answer, score.

    python -m cmi_exp.validity.run --impl cmi_exp.validity.claude_impl --sources SOURCES.json --out DIR [--text raw_text]

SOURCES.json is a list of sources; each gives "model" (the name used in the tables) and "kind":
  old   {"dir": ...}                      the repository's result files (model/results/<m>, eval/output/<m>): one JSON list
                                          per task, the row is the index in it; there is no finish_reason
  vllm  {"results": dir, "meta": dir}     cmi_exp.vllm_infer: <results>/<name>_<task>.jsonl, and <meta>/<name>_<task>.gen.jsonl,
                                          whose lines hold the row, the result record and finish_reason/raw_text (the last line
                                          of a row wins, as in the runner); the records are taken from the meta lines, checked
                                          against the results file
  hf    {"results": dir, "shards": dir}   cmi_exp.hf_infer --merge output (rows, finish_reason in the records); raw_text from
                                          the shards' .gen.jsonl when they have it
Paths are relative to the repository root. --text raw_text replaces each response by the text before
normalize_generation_text where a source has it (a sensitivity run; rows without it keep their response and are counted).
Output: DIR/<model>/<task>.jsonl and DIR/summary.json (rows per primary class per model and task, the files read).
"""
from __future__ import annotations

import argparse
import importlib
import json
import sys
import time
from collections import Counter
from pathlib import Path

from cmi_exp import ROOT
from cmi_exp.validity import scorer_parse as sp


def read_jsonl(path):
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]


def files_of(src):
    """(task, result file, records with "row" and, where known, finish_reason / raw_text)."""
    kind = src["kind"]
    if kind == "old":
        for path in sorted((ROOT / src["dir"]).glob("*.jsonl")):
            recs = sp.load_records(path)
            for i, r in enumerate(recs):
                r["row"] = i
            yield sp.task_of(path), path, recs
    elif kind == "vllm":
        for path in sorted((ROOT / src["results"]).glob("*.jsonl")):
            task = sp.task_of(path)
            meta = ROOT / src["meta"] / path.name.replace(".jsonl", ".gen.jsonl")
            last = {}
            for m in read_jsonl(meta):
                last[m["row"]] = m
            recs = []
            for i in sorted(last):
                m = last[i]
                r = dict(m["result"], row=i, finish_reason=m.get("finish_reason"), raw_text=m.get("raw_text"))
                recs.append(r)
            results = sp.load_records(path)
            if [x.get("response") for x in results] != [r["response"] for r in recs] or len(results) != len(recs):
                raise ValueError(f"{path}: the results file and its meta lines disagree")
            yield task, path, recs
    elif kind == "hf":
        for path in sorted((ROOT / src["results"]).glob("*.jsonl")):
            task = sp.task_of(path)
            recs = sp.load_records(path)
            raw = {}
            shard_dir = ROOT / src["shards"] if src.get("shards") else None
            if shard_dir is not None:
                for g in sorted(shard_dir.glob(f"{task}.shard*of*.gen.jsonl")):
                    for m in read_jsonl(g):
                        raw[m["row"]] = m.get("raw_text")
            for r in recs:
                r.setdefault("raw_text", raw.get(r["row"]))
            yield task, path, recs
    else:
        raise ValueError(f"unknown source kind {kind!r}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--impl", required=True)
    ap.add_argument("--sources", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--text", choices=["response", "raw_text"], default="response")
    ap.add_argument("--models", help="only these models (comma-separated)")
    args = ap.parse_args(argv)
    impl = importlib.import_module(args.impl)
    sources = json.load(open(args.sources, encoding="utf-8"))
    if args.models:
        keep = set(args.models.split(","))
        sources = [s for s in sources if s["model"] in keep]
    out = Path(args.out)
    summary = {"impl": args.impl, "text": args.text, "cells": {}, "files": []}
    t0 = time.time()
    for src in sources:
        model = src["model"]
        for task, path, recs in files_of(src):
            no_raw = 0
            if args.text == "raw_text":
                for r in recs:
                    if r.get("raw_text") is None:
                        no_raw += 1
                    else:
                        r["response"] = r["raw_text"]
            view = sp.scorer_view(task, recs)
            fmt = impl.classify(task, recs)
            if len(fmt) != len(recs):
                raise RuntimeError(f"{path}: {len(fmt)} results for {len(recs)} rows")
            dest = out / model / f"{task}.jsonl"
            dest.parent.mkdir(parents=True, exist_ok=True)
            rel = str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)
            with open(dest, "w", encoding="utf-8") as f:
                for r, v, c in zip(recs, view, fmt):
                    f.write(json.dumps({"model": model, "task": task, "file": rel, "row": r["row"], "primary": c["primary"],
                                        "flags": sorted(c["flags"]), "parsed": v["parsed"], "scorer_answer": v["scorer_answer"],
                                        "answer": c.get("answer"), "score": v["score"]}, ensure_ascii=False, default=str) + "\n")
            summary["cells"][f"{model}/{task}"] = dict(Counter(c["primary"] for c in fmt))
            summary["files"].append({"model": model, "task": task, "file": rel, "rows": len(recs), "no_raw_text": no_raw})
        print(f"{model} done ({time.time() - t0:.0f}s)", flush=True)
    json.dump(summary, open(out / "summary.json", "w"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
