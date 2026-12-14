"""Where the HF reference and the vLLM run part ways, row by row (diagnosis for exp-001's parity gate, plan section 3 step 2:
"不满足就先查原因（音频特征、注意力实现、停止 token）").

For every task with a gen.jsonl on both sides (hf_ref's <model>_<task>.gen.jsonl, the vLLM run's <run>_<task>.gen.jsonl) and
every row on both, it records:
- the token counts and finish reasons of the two paths, and the last token of each ("stop" rows must end in <|im_end|>);
- first_diff: the index of the first new token that differs (None when the sequences are identical), and whether one
  sequence is a prefix of the other (a stop-token difference would show as identical tokens up to the shorter side's stop);
- the response text around the first character that differs, and the last 120 characters of a capped response.
Summary per task and overall: identical rows, one-sided cap rows (which path hit the cap), first_diff of the diverging rows.

Usage: python -m cmi_exp.parity_diverge --ref-meta <hf_ref>/qwen3_omni_meta --meta <vllm_meta>/qwen3_omni --out diverge.json
"""
import argparse
import json
import os
import statistics

from .runtools import read_jsonl

IM_END = 151645


def first_diff(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def text_context(a: str, b: str, width: int = 60):
    i = next((k for k, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
    lo = max(0, i - width)
    return {"char": i, "hf": a[lo:i + width], "vllm": b[lo:i + width]}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref-meta", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--model", default="qwen3_omni")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    run = os.path.basename(os.path.normpath(args.meta))
    prefix = f"{args.model}_"
    tasks = sorted(f[len(prefix):-len(".gen.jsonl")] for f in os.listdir(args.ref_meta)
                   if f.startswith(prefix) and f.endswith(".gen.jsonl"))
    report, overall = {}, {"rows": 0, "identical": 0, "one_sided_cap": [], "first_diff": [], "stop_not_im_end": [],
                           "prefix_pairs": []}
    for task in tasks:
        ref = {m["row"]: m for m in read_jsonl(os.path.join(args.ref_meta, f"{prefix}{task}.gen.jsonl"))}
        path = os.path.join(args.meta, f"{run}_{task}.gen.jsonl")
        if not os.path.exists(path):
            report[task] = {"error": f"no {path}"}
            continue
        new = {m["row"]: m for m in read_jsonl(path)}
        rows = []
        for i in sorted(set(ref) & set(new)):
            a, b = ref[i], new[i]
            ta, tb = a["token_ids"], b["token_ids"]
            fd = first_diff(ta, tb)
            r = {"row": i, "n_hf": len(ta), "n_vllm": len(tb), "finish_hf": a["finish_reason"], "finish_vllm": b["finish_reason"],
                 "last_hf": ta[-1] if ta else None, "last_vllm": tb[-1] if tb else None, "first_diff": fd}
            if fd is not None:
                shorter, longer = (ta, tb) if len(ta) <= len(tb) else (tb, ta)
                r["prefix"] = longer[:len(shorter)] == shorter
                ra, rb = a["result"]["response"], b["result"]["response"]
                r["text"] = text_context(ra, rb)
                for side, m, resp in (("hf", a, ra), ("vllm", b, rb)):
                    if m["finish_reason"] == "length":
                        r[f"tail_{side}"] = resp[-120:]
            for side, m, t in (("hf", a, ta), ("vllm", b, tb)):
                if m["finish_reason"] == "stop" and (not t or t[-1] != IM_END):
                    overall["stop_not_im_end"].append(f"{task}:{i}:{side}")
            rows.append(r)
            overall["rows"] += 1
            if fd is None:
                overall["identical"] += 1
            else:
                overall["first_diff"].append(fd)
                if r.get("prefix"):
                    overall["prefix_pairs"].append(f"{task}:{i}")
            if (a["finish_reason"] == "length") != (b["finish_reason"] == "length"):
                overall["one_sided_cap"].append({"task": task, "row": i, "capped": "hf" if a["finish_reason"] == "length" else "vllm",
                                                 "first_diff": fd, "n_hf": len(ta), "n_vllm": len(tb)})
        div = [r["first_diff"] for r in rows if r["first_diff"] is not None]
        report[task] = {"rows": len(rows), "identical": sum(r["first_diff"] is None for r in rows),
                        "cap_hf": sum(r["finish_hf"] == "length" for r in rows), "cap_vllm": sum(r["finish_vllm"] == "length" for r in rows),
                        "first_diff": div, "detail": [r for r in rows if r["first_diff"] is not None]}
    fds = overall["first_diff"]
    overall["first_diff_summary"] = ({"n": len(fds), "min": min(fds), "median": statistics.median(fds), "max": max(fds)} if fds else None)
    overall["capped_by"] = {s: sum(x["capped"] == s for x in overall["one_sided_cap"]) for s in ("hf", "vllm")}
    with open(args.out, "w") as f:
        json.dump({"overall": overall, "tasks": report}, f, indent=1, ensure_ascii=False)
    print("OVERALL", json.dumps({k: v for k, v in overall.items() if k != "first_diff"}, ensure_ascii=False))
    for task, e in report.items():
        if "error" in e:
            print(f"{task:22s} {e['error']}")
            continue
        print(f"{task:22s} identical {e['identical']:2d}/{e['rows']:2d}  cap hf {e['cap_hf']} vllm {e['cap_vllm']}  first_diff {e['first_diff']}")
    for x in overall["one_sided_cap"]:
        d = next(r for r in report[x["task"]]["detail"] if r["row"] == x["row"]) if x["first_diff"] is not None else {}
        print(f"ONE_SIDED {x['task']} row {x['row']}: capped {x['capped']}, first_diff {x['first_diff']} (n hf {x['n_hf']}, vllm {x['n_vllm']})")
        if d:
            print(f"   at char {d['text']['char']}:\n     hf   ...{d['text']['hf']!r}\n     vllm ...{d['text']['vllm']!r}")
            for side in ("hf", "vllm"):
                if f"tail_{side}" in d:
                    print(f"   tail {side}: {d['tail_' + side]!r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
