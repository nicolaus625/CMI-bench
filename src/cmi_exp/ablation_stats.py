"""exp-003 analysis (plan sections 3.1 and 3.2): the prompt arms of each model compared with P0 on the four ablation tasks.

    python -m cmi_exp.ablation_stats --cells CELLS.json --validity-run DIR --out DIR [--B 10000] [--seed 20261210]
                                     [--text raw_text] [--task-file TASK=PATH ...] [--allow-partial]

CELLS.json is a sources list for cmi_exp.validity.run (the same file is given to run.py to get the exp-002 classification of
these outputs, so "model" is the exp-002 model name, e.g. "e003-MF-p0"), each entry with two more keys: "ablation_model"
(Q3, Q25, AF3, MF) and "arm" (p0, p1, p2a, p2). The records are read as run.py reads them (rows, finish_reason, raw_text).
--validity-run is that run's output folder: <dir>/<model>/<task>.jsonl, one line per row with the exp-002 primary class and
answer. --text raw_text replaces each response by the text before normalize_generation_text where the source has it (the
sensitivity run; give it the validity run made with the same option).

Rows: every test row of the task file, matched by "row" and checked against the record's audio path; every arm must have them
all (--allow-partial instead keeps, per model and task, the rows that every arm has: for tests on smoke outputs only).
Per row, with the repository scorer's own parsing (cmi_exp.validity.scorer_parse): GTZAN accuracy (exclusive_multiclass_acc),
GS_key weighted score (key_ensamble_score) and exact key, gtzan_beat F-measure, CMLt and AMLt (beat_tracking: mir_eval on the
get_beat times, 0 when mir_eval raises), EMO_arousal prediction (cal_r2's extract_int). EMO R2 is cal_r2 on the rows: the
predictions rescaled to the gold's mean and spread on the sample, missing ones at the mean prediction, then torchmetrics'
R2 (1 - SSres / SStot); here with weights (the bootstrap multiplicities), equal to cal_r2 on the resampled rows. EMO
Spearman rho (secondary): gold against the predictions, missing ones set to the mean valid prediction of the arm's full
sample (cal_r2's filling, held fixed across draws).

Outputs in --out:
  cells.csv            per (model, arm, task): rows, primary metric with its cluster-bootstrap 95% interval, secondary
                       metrics, validity, the conditional metric on valid rows, truncation share (finish_reason "length"),
                       share of rows the scorer could parse, the classes
  primary.csv          the primary family (3.1): P1-P0, P2-P0 for every (model, task), P2a-P0 where P2a exists; difference,
                       95% and 90% intervals; three p-values, each Holm-adjusted within the family: the point null (D = 0),
                       the no-substantial-difference null (|D| <= delta) and the TOST null (|D| >= delta); the label; McNemar
                       exact p for GTZAN (a check only)
  validity.csv         the validity family (3.2): the same contrasts on the share of valid rows, point null, Holm
  secondary.csv        the secondary metrics' paired differences (descriptive: intervals only)
  common_valid.csv     paired differences on the rows valid in both arms, with intervals; flagged when either validity < 50%
  p2_vs_p2a.csv        P2-P2a (question wording on top of the native shell) for the primary metric and validity, descriptive
  anchoring.csv        the anchoring family (3.2, P1 vs P0, Holm within it): GTZAN and GS_key, on the rows whose gold is
                       not one of the row's examples (a selection fixed before the run), the share of rows answered validly
                       with an example label, P1 - P0; gtzan_beat, Spearman correlation of (P1 - P0 interval) with the
                       examples' interval, on rows where both arms give one (format-view times de-duplicated, at least 3;
                       rows where either arm echoes the examples left out and counted)
  anchoring_outcomes.csv  descriptive companions of the GTZAN / GS_key test: per arm the shares of example label, correct,
                       other wrong and invalid answers, their differences; the share among rows valid in both arms (a), each
                       arm's share among its own valid wrong answers (b, against the uniform 3 / (K - 1)), and among rows
                       valid and wrong in both arms (c, the v2 definition)
  anchoring_emo.csv    EMO, rows valid in both arms: slope of (P1 - P0) on (example mean - 5) and its Spearman correlation
                       with the last example's value (descriptive)
  gs_key_examples.csv  GS_key rows that list several keys including an example key, and rows whose only key is an example key
  report.json          settings, row counts, alignment checks
Resampling (plan 2.2): GTZAN, EMO_arousal and gtzan_beat by file, GS_key by track (the clip name without "-<n>.wav"). One set
of draws per task, shared by every model and arm, so every difference is paired. Percentile intervals. p-values from the
centred draws, (#{draws as extreme} + 1) / (B + 1): point null #{|D* - D| >= |D|}; no-substantial-difference null the two
one-sided boundary tests (D <= delta, D >= -delta), the smaller doubled; TOST the larger of the two one-sided tests of
D <= -delta and D >= delta. Labels: 提升/下降 when the no-substantial-difference null is rejected after Holm; else 有差异，在等效界内
when the point null and the TOST null are both rejected; 有差异，未达实质阈值 when only the point null is; 等效 when only the TOST
null is; else 证据不足.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from cmi_exp import ROOT
from cmi_exp.validity import scorer_parse as sp
from cmi_exp.validity.run import files_of

ev = sp.ev
TASKS = {"GTZAN": "data/GTZAN/CMI_GTZAN.jsonl", "EMO_arousal": "data/EMO/CMI_EMO_arousal.jsonl",
         "GS_key": "data/GS-key/CMI_GS_key.jsonl", "gtzan_beat": "data/Beat-Transformer/CMI_gtzan_beat.jsonl"}
METRIC = {"GTZAN": "accuracy", "EMO_arousal": "r2", "GS_key": "key_weighted", "gtzan_beat": "beat_f"}
DELTA = {"GTZAN": 0.02, "EMO_arousal": 0.05, "GS_key": 0.02, "gtzan_beat": 0.02}
SECONDARY = {"GTZAN": [], "EMO_arousal": ["spearman"], "GS_key": ["key_exact"], "gtzan_beat": ["cmlt", "amlt"]}
K_LABELS = {"GTZAN": 10, "GS_key": 24}
VALID = {"VALID", "VALID_CORRECT", "VALID_WRONG"}
ARMS = ("p0", "p1", "p2a", "p2")
CHUNK = 250


# ---------------------------------------------------------------- rows and units
def test_rows(path):
    rows = []
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        if r["split"][0] == "test":
            rows.append(r)
    return rows


def unit_key(task, audio_path):
    return re.sub(r"-\d+\.wav$", "", audio_path) if task == "GS_key" else audio_path


def draws(n_units, B, seed, name):
    for c in range(0, B, CHUNK):
        size = min(CHUNK, B - c)
        rng = np.random.default_rng([seed, c, sum(map(ord, name))])
        idx = rng.integers(0, n_units, size=(size, n_units))
        W = np.zeros((size, n_units))
        for b in range(size):
            W[b] = np.bincount(idx[b], minlength=n_units)
        yield W


def pct(a, lo=2.5, hi=97.5):
    a = np.asarray(a, dtype=float)
    a = a[np.isfinite(a)]
    return (float(np.percentile(a, lo)), float(np.percentile(a, hi))) if len(a) else (math.nan, math.nan)


def _finite(d_star, d_hat):
    d = np.asarray(d_star, dtype=float)
    d = d[np.isfinite(d)]
    return d if len(d) and np.isfinite(d_hat) else None


def p_point(d_star, d_hat):
    """Two-sided p of H0: D = 0 from the centred draws: (#{|D* - D| >= |D|} + 1) / (B + 1)."""
    d = _finite(d_star, d_hat)
    return math.nan if d is None else float((np.sum(np.abs(d - d_hat) >= abs(d_hat)) + 1) / (len(d) + 1))


def p_beyond(d_star, d_hat, delta):
    """p of H0: |D| <= delta (no substantial difference): the two one-sided boundary tests (D <= delta, D >= -delta) from the
    centred draws, the smaller p doubled (Bonferroni over the two directions)."""
    d = _finite(d_star, d_hat)
    if d is None:
        return math.nan
    up = (np.sum(d - d_hat >= d_hat - delta) + 1) / (len(d) + 1)
    down = (np.sum(d - d_hat <= d_hat + delta) + 1) / (len(d) + 1)
    return float(min(1.0, 2 * min(up, down)))


def p_tost(d_star, d_hat, delta):
    """TOST p of H0: |D| >= delta (rejecting it = equivalence within +-delta): the larger of the two one-sided p."""
    d = _finite(d_star, d_hat)
    if d is None:
        return math.nan
    lower = (np.sum(d - d_hat >= d_hat + delta) + 1) / (len(d) + 1)      # H0: D <= -delta
    upper = (np.sum(d - d_hat <= d_hat - delta) + 1) / (len(d) + 1)      # H0: D >= +delta
    return float(max(lower, upper))


def holm(ps):
    """Holm-adjusted p-values (step-down), NaN kept as NaN and left out of the family size."""
    idx = [i for i, p in enumerate(ps) if np.isfinite(p)]
    m = len(idx)
    out = [math.nan] * len(ps)
    running = 0.0
    for rank, i in enumerate(sorted(idx, key=lambda i: ps[i])):
        running = max(running, min(1.0, (m - rank) * ps[i]))
        out[i] = running
    return out


def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


# ---------------------------------------------------------------- metrics with weights
def r2_weighted(pred, gold, W):
    """cal_r2 on resampled rows: W (draws x rows) multiplicities; pred -0.5 = missing. Returns one value per draw."""
    W = np.atleast_2d(np.asarray(W, dtype=float))
    pred = np.asarray(pred, dtype=float)
    gold = np.asarray(gold, dtype=float)
    have = pred != -0.5
    n = W.sum(1)
    wv = W * have
    nv = wv.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean_p = np.where(nv > 0, (wv @ np.where(have, pred, 0.0)) / np.where(nv > 0, nv, 1), 0.0)
        var_p = np.where(nv > 0, (wv * (np.where(have, pred, 0.0)[None, :] - mean_p[:, None]) ** 2).sum(1) / np.where(nv > 0, nv, 1), 0.0)
        mean_g = (W @ gold) / n
        var_g = (W * (gold[None, :] - mean_g[:, None]) ** 2).sum(1) / n
        std_p, std_g = np.sqrt(var_p), np.sqrt(var_g)
        a = np.where(std_p == 0, 0.0, std_g / np.where(std_p == 0, 1, std_p))
        b = np.where(std_p == 0, mean_g, mean_g - a * mean_p)
        filled = np.where(have[None, :], pred[None, :], mean_p[:, None])
        norm = a[:, None] * filled + b[:, None]
        ss_res = (W * (norm - gold[None, :]) ** 2).sum(1)
        ss_tot = (W * (gold[None, :] - mean_g[:, None]) ** 2).sum(1)
        return 1 - ss_res / ss_tot


def cal_r2_plain(pred, gold):
    """cal_r2 itself, in numpy (the repository uses torchmetrics' R2Score: 1 - SSres / SStot)."""
    pred = [float(x) for x in pred]
    gold = np.asarray(gold, dtype=float)
    valid = [x for x in pred if x != -0.5]
    mean = np.mean(valid) if valid else 0.0
    std = np.std(valid) if valid else 0.0
    if std == 0:
        norm = np.full(len(pred), float(np.mean(gold)))
    else:
        a = np.std(gold) / std
        b = np.mean(gold) - a * mean
        norm = np.array([a * (mean if x == -0.5 else x) + b for x in pred])
    return float(1 - np.sum((norm - gold) ** 2) / np.sum((gold - gold.mean()) ** 2))


def spearman_weighted(x, y, W):
    from scipy.stats import spearmanr
    out = np.full(len(W), np.nan)
    for b, w in enumerate(W):
        c = w.astype(int)
        if c.sum() < 3:
            continue
        xs, ys = np.repeat(x, c), np.repeat(y, c)
        if np.ptp(xs) == 0 or np.ptp(ys) == 0:
            continue
        out[b] = spearmanr(xs, ys)[0]
    return out


def metric(task, name, cell, W, rows=None):
    """One metric of a cell for each draw (W: draws x units) on the given test rows (all by default)."""
    idx = cell["idx"] if rows is None else rows
    w = W[:, cell["unit"][idx]]
    if name == "r2":
        return r2_weighted(cell["pred"][idx], cell["gold"][idx], w)
    if name == "spearman":
        p = cell["pred"][idx]
        mean_valid = p[p != -0.5].mean() if (p != -0.5).any() else 0.0
        filled = np.where(p == -0.5, mean_valid, p)
        return spearman_weighted(filled, cell["gold"][idx], w)
    v = cell[name][idx]
    with np.errstate(invalid="ignore", divide="ignore"):
        return (w @ v) / w.sum(1)


# ---------------------------------------------------------------- loading
def load(cells_cfg, validity_run, text, task_files, allow_partial):
    tests = {t: test_rows(ROOT / task_files.get(t, f)) for t, f in TASKS.items()}
    units = {}
    for t, rows in tests.items():
        keys = sorted({unit_key(t, r["audio_path"][0]) for r in rows})
        pos = {k: i for i, k in enumerate(keys)}
        units[t] = (len(keys), np.array([pos[unit_key(t, r["audio_path"][0])] for r in rows]))
    examples = {}
    for line in open(ROOT / "configs/exp-003-prompt-ablation/p1_examples.jsonl", encoding="utf-8"):
        e = json.loads(line)
        examples[(e["task"], e["audio_path"], float(e["audio_start"]), float(e["audio_end"]))] = e["examples"]
    cells, report = {}, defaultdict(dict)
    for src in cells_cfg:
        am, arm, vm = src["ablation_model"], src["arm"], src["model"]
        for task, path, recs in files_of(src):
            if task not in TASKS:
                continue
            tr = tests[task]
            rep = Counter(records=len(recs))
            if text == "raw_text":
                for r in recs:
                    if r.get("raw_text") is None:
                        rep["no_raw_text"] += 1
                    else:
                        r["response"] = r["raw_text"]
                if rep["no_raw_text"] and not allow_partial:
                    # the sensitivity analysis would silently repeat the main one on these rows
                    raise RuntimeError(f"{am}/{arm}/{task}: {rep['no_raw_text']} of {len(recs)} records have no raw_text")
            by_row = {}
            for r in recs:
                i = r["row"]
                if not 0 <= i < len(tr) or r.get("audioid") != tr[i]["audio_path"][0]:
                    rep["unmatched"] += 1
                    continue
                if str(r.get("correct_answer")).strip() != str(tr[i]["output"]).strip():
                    rep["gold_differs"] += 1
                if arm == "p1" and "examples" in r:
                    key = (task, tr[i]["audio_path"][0], float(tr[i]["audio_start"]), float(tr[i]["audio_end"]))
                    if key in examples and [str(x) for x in r["examples"]] != [str(x) for x in examples[key]]:
                        rep["examples_differ"] += 1
                by_row[i] = r
            vfile = Path(validity_run) / vm / f"{task}.jsonl"
            vrows = {}
            if vfile.exists():
                for line in open(vfile, encoding="utf-8"):
                    v = json.loads(line)
                    vrows[v["row"]] = v
            else:
                rep["no_validity_file"] += 1
            cells[(am, arm, task)] = {"recs": by_row, "validity": vrows, "src": vm, "path": str(path)}
            report[f"{am}/{arm}"][task] = dict(rep)
    # rows per (model, task): all test rows, or those every arm has
    for (am, task) in sorted({(a, t) for a, _, t in cells}):
        arms = [a for a in ARMS if (am, a, task) in cells]
        common = set(range(len(tests[task])))
        for a in arms:
            got = set(cells[(am, a, task)]["recs"])
            if got != set(range(len(tests[task]))) and not allow_partial:
                raise ValueError(f"{am}/{a}/{task}: {len(got)} of {len(tests[task])} test rows")
            common &= got
        for a in arms:
            fill(cells[(am, a, task)], task, sorted(common), tests[task], units[task][1], examples)
    return cells, tests, units, dict(report)


def fill(cell, task, rows, tr, unit_of, examples):
    """Per-row arrays of a cell, indexed by test row (rows not kept are NaN / None)."""
    n = len(tr)
    cell["idx"] = np.array(rows, dtype=int)
    cell["unit"] = unit_of
    recs = [cell["recs"][i] for i in rows]
    view = sp.scorer_view(task, [dict(r) for r in recs])
    cell["parsed"] = np.full(n, np.nan)
    cell["valid"] = np.full(n, np.nan)
    cell["trunc"] = np.full(n, np.nan)
    cell["primary"] = [None] * n
    cell["answer"] = [None] * n
    cell["examples"] = [None] * n
    cell["flags"] = [set() for _ in range(n)]
    for name in ("accuracy", "key_weighted", "key_exact", "beat_f", "cmlt", "amlt", "pred", "gold", "interval"):
        cell[name] = np.full(n, np.nan)
    for i, r, v in zip(rows, recs, view):
        cell["parsed"][i] = float(bool(v["parsed"]))
        cell["trunc"][i] = float(r.get("finish_reason") == "length")
        vr = cell["validity"].get(i)
        if vr is not None:
            cell["primary"][i] = vr["primary"]
            cell["answer"][i] = vr.get("answer")
            cell["valid"][i] = float(vr["primary"] in VALID)
            cell["flags"][i] = set(vr.get("flags") or [])
        cell["examples"][i] = examples.get((task, tr[i]["audio_path"][0], float(tr[i]["audio_start"]), float(tr[i]["audio_end"])))
        if task == "GTZAN":
            cell["accuracy"][i] = v["score"]
        elif task == "GS_key":
            cell["key_weighted"][i] = v["score"]
            cell["key_exact"][i] = float(v["score"] == 1)
        elif task == "EMO_arousal":
            cell["pred"][i] = v["scorer_answer"]
            cell["gold"][i] = float(r["correct_answer"])
        elif task == "gtzan_beat":
            cell["beat_f"][i] = v["score"]
            ref = sp.get_beat(r["correct_answer"])
            est = np.array(v["scorer_answer"], dtype=float)
            try:
                _, cmlt, _, amlt = ev.mir_eval.beat.continuity(ref, est)
            except Exception:  # noqa: BLE001  (beat_tracking scores 0 when mir_eval raises)
                cmlt = amlt = 0.0
            cell["cmlt"][i], cell["amlt"][i] = cmlt, amlt
            # beat interval for the anchoring analysis: the format view's times (tempo numbers and times outside [0, D + 1]
            # already removed), de-duplicated and sorted; at least 3 distinct times; echoed examples are dropped later
            times = vr.get("answer") if (vr is not None and vr["primary"] in VALID) else None
            if isinstance(times, list):
                u = np.unique(np.array([float(x) for x in times], dtype=float))
                cell["interval"][i] = float(np.median(np.diff(u))) if len(u) >= 3 else np.nan


# ---------------------------------------------------------------- main
def label(p_holm, beyond_holm, tost_holm, d_hat, alpha=0.05):
    """Plan 3.1 labels from the three Holm-adjusted families (point null, no-substantial-difference null, TOST)."""
    sig = lambda p: np.isfinite(p) and p <= alpha  # noqa: E731
    if sig(beyond_holm):
        return "提升" if d_hat > 0 else "下降"
    if sig(p_holm) and sig(tost_holm):
        return "有差异，在等效界内"
    if sig(p_holm):
        return "有差异，未达实质阈值"
    if sig(tost_holm):
        return "等效"
    return "证据不足"


def write(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def wmean(W, unit_of, rows, v):
    w = W[:, unit_of[rows]]
    with np.errstate(invalid="ignore", divide="ignore"):
        return (w @ v) / w.sum(1)


def wratio(W, unit_of, rows, num, den):
    w = W[:, unit_of[rows]]
    with np.errstate(invalid="ignore", divide="ignore"):
        return (w @ num) / (w @ den)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cells", required=True)
    ap.add_argument("--validity-run", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--B", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=20261210)
    ap.add_argument("--text", choices=["response", "raw_text"], default="response")
    ap.add_argument("--task-file", action="append", default=[], help="TASK=PATH: another task file (tests on smoke subsets)")
    ap.add_argument("--allow-partial", action="store_true")
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    task_files = dict(x.split("=", 1) for x in args.task_file)
    cfg = json.load(open(args.cells, encoding="utf-8"))
    cells, tests, units, load_report = load(cfg, args.validity_run, args.text, task_files, args.allow_partial)
    models = sorted({m for m, _, _ in cells})

    def arms_of(m, t):
        return [a for a in ARMS if (m, a, t) in cells]

    def contrasts(m, t):
        have = arms_of(m, t)
        return [(a, "p0") for a in ("p1", "p2", "p2a") if a in have and "p0" in have]

    def pairs_of(m, t):
        return contrasts(m, t) + ([("p2", "p2a")] if {"p2", "p2a"} <= set(arms_of(m, t)) else [])

    # ---- row subsets, fixed before resampling
    common_rows = {}
    anch = {}        # (m, t) -> dict of 0/1 arrays over the rows whose gold is not an example
    emo_rows, beat_rows, beat_counts = {}, {}, {}
    for t in TASKS:
        for m in models:
            for a, b in pairs_of(m, t):
                ca, cb = cells[(m, a, t)], cells[(m, b, t)]
                idx = ca["idx"]
                common_rows[(m, t, a, b)] = idx[(ca["valid"][idx] == 1) & (cb["valid"][idx] == 1)]
            if not {"p0", "p1"} <= set(arms_of(m, t)):
                continue
            c1, c0 = cells[(m, "p1", t)], cells[(m, "p0", t)]
            idx = c1["idx"]
            if t in K_LABELS:
                norm = ev._label_key if t == "GTZAN" else sp.key_text
                rows, cat = [], {a: defaultdict(list) for a in ("p0", "p1")}
                for i in idx:
                    ex = c1["examples"][i]
                    if ex is None:
                        continue
                    E = {norm(str(x)) for x in ex}
                    if norm(ev._answer_str(c1["recs"][i]["correct_answer"])) in E:
                        continue
                    rows.append(i)
                    for a, c in (("p0", c0), ("p1", c1)):
                        pr = c["primary"][i]
                        in_e = pr == "VALID_WRONG" and norm(str(c["answer"][i])) in E
                        cat[a]["in_e"].append(float(in_e))
                        cat[a]["correct"].append(float(pr == "VALID_CORRECT"))
                        cat[a]["other_wrong"].append(float(pr == "VALID_WRONG" and not in_e))
                        cat[a]["invalid"].append(float(pr not in VALID))
                anch[(m, t)] = {"rows": np.array(rows, dtype=int),
                                **{f"{a}_{k}": np.array(v) for a in cat for k, v in cat[a].items()}}
            if t == "EMO_arousal":
                keep = [i for i in idx if c1["primary"][i] == "VALID" and c0["primary"][i] == "VALID" and c1["examples"][i] is not None]
                y = np.array([float(c1["answer"][i]) - float(c0["answer"][i]) for i in keep])
                x_mean = np.array([float(np.mean(c1["examples"][i])) - 5 for i in keep])
                x_last = np.array([float(c1["examples"][i][-1]) for i in keep])
                emo_rows[m] = (np.array(keep, dtype=int), x_mean, x_last, y)
            if t == "gtzan_beat":
                echo = {i for i in idx if "ECHO_EXAMPLES" in c1["flags"][i] or "ECHO_EXAMPLES" in c0["flags"][i]}
                keep = [i for i in idx if i not in echo and np.isfinite(c1["interval"][i]) and np.isfinite(c0["interval"][i])
                        and c1["examples"][i] is not None]
                x = np.array([float(np.mean(c1["examples"][i])) for i in keep])
                y = np.array([c1["interval"][i] - c0["interval"][i] for i in keep])
                beat_rows[m] = (np.array(keep, dtype=int), x, y)
                beat_counts[m] = {"rows_with_echo_examples": len(echo),
                                  "p1_rows_without_interval": int(np.isnan(c1["interval"][idx]).sum()),
                                  "p0_rows_without_interval": int(np.isnan(c0["interval"][idx]).sum())}

    # ---- one pass of draws per task: every cell metric, contrast and subset statistic
    acc = defaultdict(list)
    point = {}
    for t in TASKS:
        ms = [m for m in models if arms_of(m, t)]
        if not ms:
            continue
        n_u, unit_of = units[t]
        names = [METRIC[t]] + SECONDARY[t]
        ones = np.ones((1, n_u))
        for m in ms:
            for a in arms_of(m, t):
                c = cells[(m, a, t)]
                for nm in names + ["valid", "trunc", "parsed"]:
                    point[(m, a, t, nm)] = float(metric(t, nm, c, ones)[0])
        for W in draws(n_u, args.B, args.seed, f"e003:{t}"):
            for m in ms:
                vals = {}
                for a in arms_of(m, t):
                    c = cells[(m, a, t)]
                    for nm in names + ["valid"]:
                        vals[(a, nm)] = metric(t, nm, c, W)
                        acc[("cell", m, a, t, nm)].append(vals[(a, nm)])
                for a, b in pairs_of(m, t):
                    for nm in names + ["valid"]:
                        acc[("diff", m, t, a, b, nm)].append(vals[(a, nm)] - vals[(b, nm)])
                    rows = common_rows[(m, t, a, b)]
                    if len(rows):
                        nm = METRIC[t]
                        acc[("common", m, t, a, b)].append(metric(t, nm, cells[(m, a, t)], W, rows)
                                                           - metric(t, nm, cells[(m, b, t)], W, rows))
                if (m, t) in anch and len(anch[(m, t)]["rows"]):
                    z = anch[(m, t)]
                    rows = z["rows"]
                    for k in ("in_e", "correct", "other_wrong", "invalid"):
                        acc[("anch", m, t, k)].append(wmean(W, unit_of, rows, z[f"p1_{k}"]) - wmean(W, unit_of, rows, z[f"p0_{k}"]))
                    acc[("anch_p1_in_e", m, t)].append(wmean(W, unit_of, rows, z["p1_in_e"]))
                    # descriptive: (a) among rows valid in both arms; (b) each arm among its own valid wrong answers;
                    # (c) among rows wrong and valid in both arms (the v2 definition)
                    both_valid = (1 - z["p1_invalid"]) * (1 - z["p0_invalid"])
                    acc[("anch_a", m, t)].append(wratio(W, unit_of, rows, z["p1_in_e"] * both_valid, both_valid)
                                                 - wratio(W, unit_of, rows, z["p0_in_e"] * both_valid, both_valid))
                    r1 = wratio(W, unit_of, rows, z["p1_in_e"], z["p1_in_e"] + z["p1_other_wrong"])
                    r0 = wratio(W, unit_of, rows, z["p0_in_e"], z["p0_in_e"] + z["p0_other_wrong"])
                    acc[("anch_b", m, t)].append(r1 - r0)
                    acc[("anch_b1", m, t)].append(r1)
                    both_wrong = (z["p1_in_e"] + z["p1_other_wrong"]) * (z["p0_in_e"] + z["p0_other_wrong"])
                    acc[("anch_c", m, t)].append(wratio(W, unit_of, rows, z["p1_in_e"] * both_wrong, both_wrong)
                                                 - wratio(W, unit_of, rows, z["p0_in_e"] * both_wrong, both_wrong))
                if t == "EMO_arousal" and m in emo_rows and len(emo_rows[m][0]) >= 3:
                    rows, x_mean, x_last, y = emo_rows[m]
                    w = W[:, unit_of[rows]]
                    with np.errstate(invalid="ignore", divide="ignore"):
                        sw = w.sum(1)
                        mx, my = (w @ x_mean) / sw, (w @ y) / sw
                        cov = (w * (x_mean[None, :] - mx[:, None]) * (y[None, :] - my[:, None])).sum(1)
                        var = (w * (x_mean[None, :] - mx[:, None]) ** 2).sum(1)
                        acc[("emo_slope", m)].append(cov / var)
                    acc[("emo_last", m)].append(spearman_weighted(x_last, y, w))
                if t == "gtzan_beat" and m in beat_rows and len(beat_rows[m][0]) >= 3:
                    rows, x, y = beat_rows[m]
                    acc[("beat", m)].append(spearman_weighted(x, y, W[:, unit_of[rows]]))

    def cat(key):
        return np.concatenate(acc[key]) if acc.get(key) else np.array([])

    # ---- cells
    cell_rows = []
    for (m, a, t), c in sorted(cells.items(), key=lambda kv: (kv[0][0], kv[0][2], ARMS.index(kv[0][1]))):
        nm = METRIC[t]
        idx = c["idx"]
        v = c["valid"][idx]
        lo, hi = pct(cat(("cell", m, a, t, nm)))
        vl, vh = pct(cat(("cell", m, a, t, "valid")))
        valid_rows = idx[v == 1]
        cond = float(metric(t, nm, c, np.ones((1, units[t][0])), valid_rows)[0]) if len(valid_rows) else math.nan
        row = {"model": m, "arm": a, "task": t, "rows": len(idx), "metric": nm, "value": point[(m, a, t, nm)], "lo": lo, "hi": hi}
        for s in SECONDARY[t]:
            row[s] = point[(m, a, t, s)]
        row.update({"validity": point[(m, a, t, "valid")], "validity_lo": vl, "validity_hi": vh,
                    "rows_without_class": int(np.isnan(v).sum()), "conditional_on_valid": cond,
                    "conditional_interpretable": bool(point[(m, a, t, "valid")] >= 0.5),
                    "truncated_share": point[(m, a, t, "trunc")], "scorer_parsed_share": point[(m, a, t, "parsed")],
                    "classes": json.dumps(dict(Counter(c["primary"][i] for i in idx)), ensure_ascii=False)})
        cell_rows.append(row)
    write(out / "cells.csv", cell_rows)

    # ---- primary and validity families, secondary metrics, common-valid rows, P2 - P2a
    prim, val, sec, com, p2p2a = [], [], [], [], []
    for m in models:
        for t in TASKS:
            for a, b in contrasts(m, t):
                nm = METRIC[t]
                d_hat = point[(m, a, t, nm)] - point[(m, b, t, nm)]
                d = cat(("diff", m, t, a, b, nm))
                lo, hi = pct(d)
                lo90, hi90 = pct(d, 5, 95)
                row = {"model": m, "task": t, "contrast": f"{a}-{b}", "metric": nm, "difference": d_hat, "lo95": lo, "hi95": hi,
                       "lo90": lo90, "hi90": hi90, "delta": DELTA[t], "p": p_point(d, d_hat),
                       "p_beyond_delta": p_beyond(d, d_hat, DELTA[t]), "p_tost": p_tost(d, d_hat, DELTA[t])}
                if t == "GTZAN":
                    ca, cb = cells[(m, a, t)], cells[(m, b, t)]
                    idx = ca["idx"]
                    bb = int(((cb["accuracy"][idx] == 1) & (ca["accuracy"][idx] == 0)).sum())
                    cc = int(((cb["accuracy"][idx] == 0) & (ca["accuracy"][idx] == 1)).sum())
                    row.update({"mcnemar_b": bb, "mcnemar_c": cc, "mcnemar_p": mcnemar_exact(bb, cc)})
                prim.append(row)
                dv_hat = point[(m, a, t, "valid")] - point[(m, b, t, "valid")]
                dv = cat(("diff", m, t, a, b, "valid"))
                lo, hi = pct(dv)
                val.append({"model": m, "task": t, "contrast": f"{a}-{b}", "difference": dv_hat, "lo95": lo, "hi95": hi,
                            "p": p_point(dv, dv_hat)})
                for s in SECONDARY[t]:
                    ds = cat(("diff", m, t, a, b, s))
                    lo, hi = pct(ds)
                    sec.append({"model": m, "task": t, "contrast": f"{a}-{b}", "metric": s,
                                "difference": point[(m, a, t, s)] - point[(m, b, t, s)], "lo95": lo, "hi95": hi})
            for a, b in pairs_of(m, t):
                rows = common_rows.get((m, t, a, b), np.array([], dtype=int))
                if len(rows):
                    ca, cb = cells[(m, a, t)], cells[(m, b, t)]
                    nm = METRIC[t]
                    ones = np.ones((1, units[t][0]))
                    d_hat = float(metric(t, nm, ca, ones, rows)[0] - metric(t, nm, cb, ones, rows)[0])
                    lo, hi = pct(cat(("common", m, t, a, b)))
                    com.append({"model": m, "task": t, "contrast": f"{a}-{b}", "metric": nm, "common_valid_rows": len(rows),
                                "difference": d_hat, "lo95": lo, "hi95": hi,
                                "interpretable": bool(point[(m, a, t, "valid")] >= 0.5 and point[(m, b, t, "valid")] >= 0.5)})
            if {"p2", "p2a"} <= set(arms_of(m, t)):
                for nm in (METRIC[t], "valid"):
                    d = cat(("diff", m, t, "p2", "p2a", nm))
                    lo, hi = pct(d)
                    p2p2a.append({"model": m, "task": t, "metric": nm, "difference": point[(m, "p2", t, nm)] - point[(m, "p2a", t, nm)],
                                  "lo95": lo, "hi95": hi})
    for key, fam in (("p", prim), ("p", val), ("p_beyond_delta", prim), ("p_tost", prim)):
        for r, h in zip(fam, holm([r[key] for r in fam])):
            r[f"{key}_holm"] = h
    for r in prim:
        r["label"] = label(r["p_holm"], r["p_beyond_delta_holm"], r["p_tost_holm"], r["difference"])
    write(out / "primary.csv", prim)
    write(out / "validity.csv", val)
    write(out / "secondary.csv", sec)
    write(out / "common_valid.csv", com)
    write(out / "p2_vs_p2a.csv", p2p2a)

    # ---- anchoring family (Holm) and its descriptive companions
    fam, desc, emo = [], [], []
    for (m, t), z in sorted(anch.items()):
        rows = z["rows"]
        n = len(rows)
        d_hat = float(z["p1_in_e"].mean() - z["p0_in_e"].mean()) if n else math.nan
        d = cat(("anch", m, t, "in_e"))
        lo, hi = pct(d)
        fam.append({"model": m, "task": t, "statistic": "share of rows answered validly with an example label, P1 - P0",
                    "rows_gold_not_in_examples": n, "value": d_hat, "lo95": lo, "hi95": hi, "p": p_point(d, d_hat)})
        base = 3 / (K_LABELS[t] - 1)
        drow = {"model": m, "task": t, "rows_gold_not_in_examples": n}
        for k in ("in_e", "correct", "other_wrong", "invalid"):
            dk = cat(("anch", m, t, k))
            lo, hi = pct(dk)
            drow.update({f"p0_{k}": float(z[f"p0_{k}"].mean()) if n else math.nan, f"p1_{k}": float(z[f"p1_{k}"].mean()) if n else math.nan,
                         f"diff_{k}": float(z[f"p1_{k}"].mean() - z[f"p0_{k}"].mean()) if n else math.nan,
                         f"diff_{k}_lo95": lo, f"diff_{k}_hi95": hi})
        for tag, key in (("a_both_valid", "anch_a"), ("b_own_valid_wrong", "anch_b"), ("c_both_valid_wrong", "anch_c")):
            dk = cat((key, m, t))
            lo, hi = pct(dk)
            drow.update({f"{tag}_lo95": lo, f"{tag}_hi95": hi})
        bv = (1 - z["p1_invalid"]) * (1 - z["p0_invalid"])
        bw = (z["p1_in_e"] + z["p1_other_wrong"]) * (z["p0_in_e"] + z["p0_other_wrong"])
        with np.errstate(invalid="ignore", divide="ignore"):
            drow["a_both_valid"] = float((z["p1_in_e"] * bv).sum() / bv.sum() - (z["p0_in_e"] * bv).sum() / bv.sum())
            r1 = z["p1_in_e"].sum() / (z["p1_in_e"] + z["p1_other_wrong"]).sum()
            r0 = z["p0_in_e"].sum() / (z["p0_in_e"] + z["p0_other_wrong"]).sum()
            drow.update({"b_own_valid_wrong": float(r1 - r0), "b_p1_share_of_wrong_in_examples": float(r1),
                         "b_p0_share_of_wrong_in_examples": float(r0), "uniform_baseline": base})
            lo1, hi1 = pct(cat(("anch_b1", m, t)) - base)
            drow.update({"b_p1_minus_uniform": float(r1 - base), "b_p1_minus_uniform_lo95": lo1, "b_p1_minus_uniform_hi95": hi1,
                         "rows_both_valid": int(bv.sum()), "rows_both_valid_wrong": int(bw.sum()),
                         "c_both_valid_wrong": float((z["p1_in_e"] * bw).sum() / bw.sum() - (z["p0_in_e"] * bw).sum() / bw.sum())})
        desc.append(drow)
    from scipy.stats import spearmanr
    for m, (rows, x, y) in sorted(beat_rows.items()):
        rho = float(spearmanr(x, y)[0]) if len(rows) >= 3 and np.ptp(x) > 0 and np.ptp(y) > 0 else math.nan
        d = cat(("beat", m))
        lo, hi = pct(d)
        fam.append({"model": m, "task": "gtzan_beat", "statistic": "Spearman(P1 interval - P0 interval, example interval)",
                    "rows_gold_not_in_examples": math.nan, "rows_with_both_intervals": len(rows), "value": rho, "lo95": lo, "hi95": hi,
                    "p": p_point(d, rho), "undefined_draws": int(np.isnan(d).sum()) if len(d) else math.nan, **beat_counts[m]})
    for r, h in zip(fam, holm([r["p"] for r in fam])):
        r["p_holm"] = h
    write(out / "anchoring.csv", fam)
    write(out / "anchoring_outcomes.csv", desc)
    for m, (rows, x_mean, x_last, y) in sorted(emo_rows.items()):
        ok = len(rows) >= 3
        slope = float(np.polyfit(x_mean, y, 1)[0]) if ok and np.ptp(x_mean) > 0 else math.nan
        rho_last = float(spearmanr(x_last, y)[0]) if ok and np.ptp(x_last) > 0 and np.ptp(y) > 0 else math.nan
        lo, hi = pct(cat(("emo_slope", m)))
        lo2, hi2 = pct(cat(("emo_last", m)))
        emo.append({"model": m, "rows_valid_in_both": len(rows), "slope_on_example_mean": slope, "lo95": lo, "hi95": hi,
                    "spearman_with_last_example": rho_last, "last_lo95": lo2, "last_hi95": hi2})
    write(out / "anchoring_emo.csv", emo)

    # ---- GS_key: several keys including an example key, or an example key as the only key
    echo = []
    for m in models:
        if (m, "p1", "GS_key") not in cells:
            continue
        c1 = cells[(m, "p1", "GS_key")]
        for a in ("p0", "p1"):
            if (m, a, "GS_key") not in cells:
                continue
            c = cells[(m, a, "GS_key")]
            n_echo = n_sole = n_sole_wrong = n = 0
            for i in c["idx"]:
                ex = c1["examples"][i]
                if ex is None:
                    continue
                n += 1
                E = {sp.key_text(str(x)) for x in ex}
                ans = c["answer"][i]
                if c["primary"][i] == "MULTI_ANSWER" and isinstance(ans, list) and any(sp.key_text(str(k)) in E for k in ans):
                    n_echo += 1
                elif c["primary"][i] in VALID and ans is not None and sp.key_text(str(ans)) in E:
                    n_sole += 1
                    n_sole_wrong += c["primary"][i] == "VALID_WRONG"
            echo.append({"model": m, "arm": a, "rows": n, "several_keys_with_an_example": n_echo,
                         "only_key_is_an_example": n_sole, "only_key_is_an_example_and_wrong": n_sole_wrong})
    write(out / "gs_key_examples.csv", echo)

    report = {"cells": args.cells, "validity_run": args.validity_run, "text": args.text, "B": args.B, "seed": args.seed,
              "task_files": {t: task_files.get(t, f) for t, f in TASKS.items()}, "allow_partial": args.allow_partial,
              "units": {t: units[t][0] for t in TASKS}, "rows": {f"{m}/{a}/{t}": len(c["idx"]) for (m, a, t), c in cells.items()},
              "load": load_report, "families": {"primary": len(prim), "validity": len(val), "anchoring": len(fam)}}
    json.dump(report, open(out / "report.json", "w"), indent=1, ensure_ascii=False)
    print(f"{len(cell_rows)} cells, {len(prim)} primary contrasts, {len(fam)} anchoring tests -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
