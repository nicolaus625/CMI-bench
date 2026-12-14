"""exp-001's release gate: the repo's HF path (src/cmi_exp/hf_ref.py) against the vLLM runner on the frozen smoke samples.

The samples are the rows src/cmi_exp/subset.py drew among each task's deliverable rows (<= 300 s, one audio file): 13 parity
tasks x 10 rows run on both paths, 13 other tasks x 2 rows on vLLM only. Every row is matched by its row number in the subset
file; a missing or failed row fails the gate (it is never dropped from a denominator).
Gates:
- coverage: both paths have every parity row, vLLM every other row;
- prompt ids: every vLLM prompt (audio placeholders expanded, so the audio token count too) equals the HF processor's input
  ids for the same waveform (`prompt_ids_equal`, from the runner's --check-prompt-ids), on all 156 rows;
- short-answer tasks (SHORT): at least 80% of the task's rows have identical responses;
- open-output tasks (OPEN): bf16 MoE routing flips on near ties, so long outputs are not held to identical text. Each must
  have (a) a median response-length ratio (vLLM / HF, characters) in [0.8, 1.25]; (b) no row that ends at the token cap on
  one path only; (c) its main score from evaluate.py, on the same rows, within 0.15 (0-1 scale) of the HF path's, read from
  the two eval step logs (which print "=== <task>" before each task's evaluate.py output).
--gate long-v2 is the confirmation on fresh rows of the seven OPEN tasks only (no SHORT task, --other-rows optional), with
criterion (b) replaced, as written in exp-001's execution log before the confirmation ran:
- (b1) stop tokens: every row on both paths ends at <|im_end|> (151645, its last new token) or at the token cap, nothing else;
- (b2) the rows that end at the cap on one path only lean to neither path: two-sided exact sign test over those rows of all
  seven tasks pooled (capped on vLLM only vs on HF only), p >= 0.05.
(a), (c), coverage and prompt ids as above.
Usage: python -m cmi_exp.parity --rows parity_rows.json --other-rows other_rows.json --ref-meta <hf_ref dir>/qwen3_omni_meta \
         --meta <vllm meta dir>/qwen3_omni --ref-eval hf.log --new-eval vllm.log --out report.json [--gate long-v2]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import statistics
import sys

SHORT = ("GTZAN", "GS_key", "EMO_arousal", "Nsynth_pitch", "ArabAndalusian_nawba", "VocalSet_tech")
OPEN = ("MTG_instrument", "DSing", "SongFormBench", "MusicCaps", "Guzheng_Tech", "MedleyDB", "gtzan_beat")
# task -> (regex of the main score in evaluate.py's output, divisor to a 0-1 scale)
METRIC = {
    "GTZAN": (r"genre Acc: (-?[\d.]+)", 1), "GS_key": (r"G-Mean: (-?[\d.]+)", 1), "EMO_arousal": (r"R2: (-?[\d.]+)", 1),
    "Nsynth_pitch": (r"Acc: (-?[\d.]+)", 1), "ArabAndalusian_nawba": (r"Acc: (-?[\d.]+)", 1),
    "VocalSet_tech": (r"Acc: (-?[\d.]+)", 1), "MTG_instrument": (r"GTE-Qwen\s*\n\s*ROC-AUC: (-?[\d.]+)", 1),
    "DSing": (r"WER: (-?[\d.]+)", 100), "SongFormBench": (r"Boundary F1@3\.0s: (-?[\d.]+)", 100),
    "MusicCaps": (r"METEOR Score: (-?[\d.]+)", 1), "Guzheng_Tech": (r"Macro F1: (-?[\d.]+)", 100),
    "MedleyDB": (r"Accuracy: (-?[\d.]+)", 1), "gtzan_beat": (r"BEAT_TRACKING F1: (-?[\d.]+)", 100),
}
LENGTH_RATIO = (0.8, 1.25)
SCORE_TOL = 0.15
IM_END = 151645
SIGN_ALPHA = 0.05


def sign_test_p(k: int, n: int) -> float:
    """Two-sided exact sign test: k of n discordant rows on one side, under p = 0.5."""
    if n == 0:
        return 1.0
    m = min(k, n - k)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(m + 1)) / 2 ** n)


def bad_ending(gen: dict) -> bool:
    """(b1): a row must end at <|im_end|> (finish "stop", last new token 151645) or at the cap (finish "length")."""
    t = gen.get("token_ids") or []
    if gen.get("finish_reason") == "stop":
        return not t or t[-1] != IM_END
    return gen.get("finish_reason") != "length"


def read_jsonl(path):
    if not os.path.exists(path):
        return []
    out = []
    for line in open(path, encoding="utf-8"):
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return out


def eval_scores(log_path):
    """task -> main score (0-1 scale) from an eval step log; tasks whose score line is absent are left out."""
    if not os.path.exists(log_path):
        return {}
    text = open(log_path, encoding="utf-8", errors="replace").read()
    out = {}
    for block in re.split(r"^=== ", text, flags=re.M)[1:]:
        task, _, body = block.partition("\n")
        task = task.strip()
        if task in METRIC:
            m = re.search(METRIC[task][0], body)
            if m:
                out[task] = float(m.group(1)) / METRIC[task][1]
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", required=True)
    ap.add_argument("--other-rows", help="required by the plan gate; optional with --gate long-v2")
    ap.add_argument("--gate", choices=("plan", "long-v2"), default="plan")
    ap.add_argument("--ref-meta", required=True, help="hf_ref's meta folder (<model>_<task>.gen.jsonl)")
    ap.add_argument("--meta", required=True, help="the vLLM run's meta folder (<run>_<task>.gen.jsonl)")
    ap.add_argument("--ref-eval", required=True)
    ap.add_argument("--new-eval", required=True)
    ap.add_argument("--model", default="qwen3_omni")
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-short", type=float, default=0.8)
    args = ap.parse_args(argv)
    parity = json.load(open(args.rows))["tasks"]
    if args.gate == "plan" and not args.other_rows:
        raise ValueError("the plan gate needs --other-rows")
    other = json.load(open(args.other_rows))["tasks"] if args.other_rows else {}
    expect = SHORT + OPEN if args.gate == "plan" else OPEN
    if sorted(parity) != sorted(expect):
        raise ValueError(f"parity tasks {sorted(parity)} are not {'SHORT + OPEN' if args.gate == 'plan' else 'OPEN'}")
    endings_bad, one_sided_all = [], []
    run = os.path.basename(os.path.normpath(args.meta))
    s_ref, s_new = eval_scores(args.ref_eval), eval_scores(args.new_eval)
    tasks, ids_rows, ids_bad, problems = {}, 0, 0, []
    for task, spec in sorted(parity.items()) + sorted(other.items()):
        n = len(spec["rows"])
        meta = {m["row"]: m for m in read_jsonl(os.path.join(args.meta, f"{run}_{task}.gen.jsonl"))}
        e = {"rows": n, "vllm_rows": len(meta)}
        ids = [m.get("prompt_ids_equal") for m in meta.values()]
        ids_rows += len(ids)
        ids_bad += sum(v is not True for v in ids)
        e["prompt_ids_equal"] = f"{sum(v is True for v in ids)}/{n}"
        e["audio_tokens_vllm_hf"] = sorted({(m.get("n_audio_tokens"), m.get("n_audio_tokens_hf")) for m in meta.values()}, key=str)[:3]
        if set(meta) != set(range(n)):
            problems.append(f"{task}: vLLM rows {sorted(meta)} are not 0..{n - 1}")
        if task in parity:
            ref_gen = {m["row"]: m for m in read_jsonl(os.path.join(args.ref_meta, f"{args.model}_{task}.gen.jsonl"))}
            e["hf_rows"] = len(ref_gen)
            if set(ref_gen) != set(range(n)):
                problems.append(f"{task}: HF rows {sorted(ref_gen)} are not 0..{n - 1}")
            both = sorted(set(meta) & set(ref_gen))
            resp = {i: (ref_gen[i]["result"]["response"], meta[i]["result"]["response"]) for i in both}
            same = sum(a == b for a, b in resp.values())
            e["identical"] = f"{same}/{n}"
            ratios = [len(b) / max(1, len(a)) for a, b in resp.values()]
            e["length_ratio_median"] = round(statistics.median(ratios), 3) if ratios else None
            one_sided = [i for i in both if (ref_gen[i]["finish_reason"] == "length") != (meta[i]["finish_reason"] == "length")]
            one_sided_all += [(task, i, "vllm" if meta[i]["finish_reason"] == "length" else "hf") for i in one_sided]
            endings_bad += [f"{task}:{i}:{side}" for i in both for side, g in (("hf", ref_gen[i]), ("vllm", meta[i])) if bad_ending(g)]
            e["cap_hit"] = {"hf": sum(ref_gen[i]["finish_reason"] == "length" for i in both),
                            "vllm": sum(meta[i]["finish_reason"] == "length" for i in both), "one_sided_rows": one_sided}
            e["score_hf"], e["score_vllm"] = s_ref.get(task), s_new.get(task)
            e["differences"] = [{"row": i, "hf": a[:300], "vllm": b[:300]} for i, (a, b) in resp.items() if a != b][:5]
            if task in SHORT:
                e["kind"] = "short"
                e["gate_ok"] = same >= math.ceil(args.min_short * n - 1e-9)
            else:
                e["kind"] = "open"
                reasons = []
                if e["length_ratio_median"] is None or not LENGTH_RATIO[0] <= e["length_ratio_median"] <= LENGTH_RATIO[1]:
                    reasons.append(f"median length ratio {e['length_ratio_median']}")
                if one_sided and args.gate == "plan":
                    reasons.append(f"cap hit on one path only in rows {one_sided}")
                if e["score_hf"] is None or e["score_vllm"] is None:
                    reasons.append("no score in an eval log")
                elif abs(e["score_vllm"] - e["score_hf"]) > SCORE_TOL:
                    reasons.append(f"score {e['score_vllm']:.3f} vs HF {e['score_hf']:.3f}")
                e["gate_ok"] = not reasons
                e["gate_reasons"] = reasons
            if not e["gate_ok"]:
                problems.append(f"{task}: gate failed")
        tasks[task] = e
    expected_ids = sum(len(s["rows"]) for s in list(parity.values()) + list(other.values()))
    gate = {"coverage_ok": not any("rows" in p for p in problems), "prompt_ids_checked": ids_rows, "prompt_ids_expected": expected_ids,
            "prompt_ids_mismatch": ids_bad, "prompt_ids_ok": ids_bad == 0 and ids_rows == expected_ids,
            "short_ok": all(tasks[t]["gate_ok"] for t in SHORT if t in tasks), "open_ok": all(tasks[t]["gate_ok"] for t in OPEN),
            "problems": problems}
    if args.gate == "plan":
        gate["pass"] = gate["coverage_ok"] and gate["prompt_ids_ok"] and gate["short_ok"] and gate["open_ok"]
    else:
        k = sum(side == "vllm" for _, _, side in one_sided_all)
        n = len(one_sided_all)
        gate["gate"] = "long-v2"
        gate["short_ok"] = None                     # no SHORT task in a long-v2 run
        gate["endings_bad"] = endings_bad
        gate["endings_ok"] = not endings_bad
        gate["one_sided"] = {"rows": n, "capped_vllm_only": k, "capped_hf_only": n - k,
                             "sign_test_p": round(sign_test_p(k, n), 6), "by_row": [f"{t}:{i}:{s}" for t, i, s in one_sided_all]}
        gate["one_sided_ok"] = sign_test_p(k, n) >= SIGN_ALPHA
        if not gate["endings_ok"]:
            problems.append(f"rows ending other than at <|im_end|> or the cap: {endings_bad[:10]}")
        if not gate["one_sided_ok"]:
            problems.append(f"one-sided cap rows lean to one path: vLLM {k}, HF {n - k}, p {gate['one_sided']['sign_test_p']}")
        gate["pass"] = (gate["coverage_ok"] and gate["prompt_ids_ok"] and gate["open_ok"] and gate["endings_ok"]
                        and gate["one_sided_ok"])
    with open(args.out, "w") as fh:
        json.dump({"gate": gate, "tasks": tasks}, fh, indent=1, ensure_ascii=False)
    print(json.dumps(gate, ensure_ascii=False))
    for t in SHORT + OPEN:
        if t not in tasks:
            continue
        e = tasks[t]
        print(f"{t:22s} {e['kind']:5s} identical {e['identical']:>6s} ratio {e['length_ratio_median']} "
              f"score hf {e['score_hf']} vllm {e['score_vllm']} ok {e['gate_ok']}")
    return 0 if gate["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
