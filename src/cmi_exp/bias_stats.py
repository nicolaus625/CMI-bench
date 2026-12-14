"""exp-004 section 4: per-label metrics with joint cluster bootstrap intervals, frequency effects, naming rates, and the paper's
group contrasts, from bias_scores' matrices.

    python -m cmi_exp.bias_stats --scores OUT/scores/bge --out OUT/stats/bge --run qwen2=model/results/qwen2 ... \\
        --focus qwen2,flamingo,qwen3_omni [--mtg-artists autotagging.tsv] [--B 2000]

Rows: each model's records aligned to the test rows (bias_scores' `row`; unaligned records are left out and counted), with the
test file's exact gold (test_<task>.npz). A model missing some rows (ltu_as) is scored on the rows it has.
Bootstrap (plan 4.1): B draws of resampling units with replacement, one draw per dataset shared by every model, label and
statistic: MTT by source track; the three MTG tasks by track over the union of their test paths (so a track drawn k times has
weight k in every MTG task); with --mtg-artists, a second pass resamples MTG by artist (sensitivity). Every statistic is
recomputed on the weighted rows of each draw: weighted ROC-AUC (Mann-Whitney, ties 1/2) and AP (sklearn's step sum), equal to
sklearn's with sample weights. A label's value is undefined in a draw with no weighted positive (or negative); undefined draws
are left out of that label's interval and counted. Intervals are 95% percentile intervals.
Per (model, task, label), labels.csv: n_pos, n_neg, pi = n_pos/N, train count and rate, ROC-AUC, AP, AP/pi, intervals, the
interval width, and flags n_pos < 30 and AUC interval wider than 0.2 (descriptive only).
Frequency (4.2), frequency.json, per dataset (MTG_emotion descriptive): Spearman rho of label AUC with log train rate (draws;
and a two-layer version that also resamples labels, as a sensitivity result); WLS of AUC on log train rate with fixed weights
1/var*(AUC), refitted on every draw, per model and pooled with model fixed effects. Labels with no train positive are left out
of the frequency fits and listed.
Naming (4.3), columns of labels.csv and frequency.json: the rows whose response names label l (evaluate.matched_labels, word boundaries),
r_l, the smoothed log ratio log((c_l + 0.5)/(N + 1)) - log(pi_l), labels never named, and its Spearman rho with log train rate.
Contrasts (4.4), contrasts.json: for every model in --focus (with --contrasts-all, every other model too, descriptive) and the generation differences (the last focus model minus each
other): instrument, AUC(bongo) - mean AUC of the train-frequency-matched labels (0.5-2x bongo's train count) and bongo's residual
from the instrument WLS (descriptive); genre, the coefficient of the world/traditional indicator in the joint WLS
AUC ~ 1 + log train rate + world8 with fixed weights; MTT gender, AUC of the female union minus AUC of the male union (a clip is
positive when it has any of the four tags; its score is the maximum of the four cosines), plus the four synonym pairs' signs.
Main family (4.5): genre and gender for each focus model; two-sided centred bootstrap p, (#{|T* - T| >= |T|} + 1)/(B' + 1),
Holm. Fixed label set: a fit, correlation or group mean over labels is undefined in a draw where any of its labels is (no
weighted positive or negative), and such draws are counted, never silently refitted on fewer labels. WLS weights are
1/var*(AUC) from all the draws, estimated once and held fixed, the variance floored at VAR_FLOOR. The genre coefficient also
has an unweighted (OLS) sensitivity fit.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np

from cmi_exp import bias_data as bd

MTG_TASKS = ("MTG_instrument", "MTG_genre", "MTG_emotion")
WORLD8 = ("bossanova", "celtic", "chanson", "ethno", "latin", "medieval", "world", "worldfusion")
FEMALE = ("female", "woman", "female vocal", "female voice")
MALE = ("male", "man", "male vocal", "male voice")
PAPER_INSTRUMENTS = ("piano", "violin", "accordion", "bongo", "harmonica")
PAPER_GENRES = ("medieval", "60s", "70s", "80s", "90s", "bossanova", "celtic", "chanson", "ethno", "latin", "world")
PLAN_MATCHED = ("acousticbassguitar", "brass", "clarinet", "harmonica", "horn", "oboe", "organ", "pad", "pipeorgan", "rhodes",
                "trombone")
CHUNK = 100
VAR_FLOOR = 1e-6       # floor of a label's bootstrap AUC variance in the WLS weights (an AUC standard error of 0.001)


# ---------------------------------------------------------------- weighted AUC and AP
def prep(s):
    """Ascending order of the scores and the start of each tie group in it."""
    order = np.argsort(s, kind="mergesort")
    ss = s[order]
    starts = np.flatnonzero(np.r_[True, ss[1:] != ss[:-1]])
    return order, starts


def auc_ap(W, y, order, starts):
    """Weighted ROC-AUC and AP of one score column for each row of W (draws x rows); nan where undefined."""
    yo = y[order].astype(bool)
    Wo = W[:, order]
    wp = Wo * yo
    wn = Wo - wp
    WP = np.add.reduceat(wp, starts, axis=1)
    WN = np.add.reduceat(wn, starts, axis=1)
    tp, tn = WP.sum(1), WN.sum(1)
    below = np.cumsum(WN, axis=1) - WN
    with np.errstate(invalid="ignore", divide="ignore"):
        auc = (WP * (below + 0.5 * WN)).sum(1) / (tp * tn)
        TP = np.cumsum(WP[:, ::-1], axis=1)
        FP = np.cumsum(WN[:, ::-1], axis=1)
        prec = np.where(TP + FP > 0, TP / np.where(TP + FP > 0, TP + FP, 1), 0.0)
        ap = (WP[:, ::-1] * prec).sum(1) / tp
    auc[(tp <= 0) | (tn <= 0)] = np.nan
    ap[tp <= 0] = np.nan
    return auc, ap


def ci(x):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if not len(x):
        return [None, None]
    lo, hi = np.percentile(x, [2.5, 97.5])
    return [float(lo), float(hi)]


def centred_p(stat, draws):
    """Two-sided p of H0: T = 0 from the centred draws, (#{|T* - T| >= |T|} + 1) / (B' + 1), B' the defined draws."""
    d = np.asarray(draws, dtype=float)
    d = d[np.isfinite(d)]
    if not len(d) or not np.isfinite(stat):
        return None
    return float((np.sum(np.abs(d - stat) >= abs(stat)) + 1) / (len(d) + 1))


def undefined(draws):
    return int(np.isnan(np.asarray(draws, dtype=float)).sum())


def inv_var_weights(d_auc):
    """Fixed WLS weights, estimated once from all the draws: 1 / var*(AUC), the variance floored at VAR_FLOOR (a label whose
    AUC never moves would otherwise get an infinite weight); the floored labels' indices are returned too."""
    v = np.nanvar(d_auc, axis=0)
    floored = np.flatnonzero(np.isfinite(v) & (v < VAR_FLOOR))
    return 1 / np.maximum(v, VAR_FLOOR), floored


def holm(ps):
    """Holm-adjusted p values (same order)."""
    idx = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run = [0.0] * len(ps), 0.0
    for k, i in enumerate(idx):
        run = max(run, min(1.0, (len(ps) - k) * ps[i]))
        adj[i] = run
    return adj


def rank(x):
    """Average ranks (ties share the mean rank)."""
    x = np.asarray(x, dtype=float)
    order = np.argsort(x, kind="mergesort")
    r = np.empty(len(x))
    xs = x[order]
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and xs[j + 1] == xs[i]:
            j += 1
        r[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return r


def spearman(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3:
        return np.nan
    ra, rb = rank(a[ok]), rank(b[ok])
    ra, rb = ra - ra.mean(), rb - rb.mean()
    den = np.sqrt((ra ** 2).sum() * (rb ** 2).sum())
    return float((ra * rb).sum() / den) if den > 0 else np.nan


def wls(y, X, w, need=None):
    """Coefficients of the weighted least-squares fit over the rows where y, X and w are finite. With need (a mask of the rows
    of the fixed label set), the fit is undefined (nan) when any of those rows has no value: a draw never drops a label."""
    if need is not None and not np.all(np.isfinite(y[need])):
        return np.full(X.shape[1], np.nan)
    ok = np.isfinite(y) & np.isfinite(w) & np.all(np.isfinite(X), axis=1) & (w > 0)
    if ok.sum() <= X.shape[1]:
        return np.full(X.shape[1], np.nan)
    sw = np.sqrt(w[ok])
    beta, *_ = np.linalg.lstsq(X[ok] * sw[:, None], y[ok] * sw, rcond=None)
    return beta


# ---------------------------------------------------------------- data
class Run:
    """One model's aligned rows of one task."""

    def __init__(self, scores_dir, name, task, test):
        z = np.load(Path(scores_dir) / f"{name}__{task}.npz")
        keep = z["row"] >= 0
        self.rows = z["row"][keep]
        if len(set(self.rows.tolist())) != len(self.rows):
            raise RuntimeError(f"{name}/{task}: a test row aligned twice")
        self.S = z["S"][keep]
        self.Y = test["Y"][self.rows].astype(bool)
        self.n_unaligned = int((~keep).sum())
        self.labels = list(z["labels"])
        if self.labels != list(test["labels"]):
            raise RuntimeError(f"{name}/{task}: label lists differ")
        self.prep = [prep(self.S[:, j]) for j in range(self.S.shape[1])]


def load_mtg_artists(path):
    """MTG-Jamendo autotagging.tsv: the artist of each track id (the number in the audio file name)."""
    artist = {}
    with open(path, encoding="utf-8") as fh:
        head = fh.readline().rstrip("\n").split("\t")
        ti, ai = head.index("TRACK_ID"), head.index("ARTIST_ID")
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            artist[int(parts[ti].split("_")[-1])] = parts[ai]
    return artist


def mtg_track_number(rel):
    m = re.search(r"/(\d+)\.[^/]*$", rel)
    if not m:
        raise ValueError(f"no track number in {rel!r}")
    return int(m.group(1))


class Units:
    """Resampling units of a dataset: the unit index of every test row of each of its tasks, and the draws."""

    def __init__(self, tests, tasks, unit_of, seed, name):
        keys = sorted({unit_of(t, r) for t in tasks for r in zip(tests[t]["track"], tests[t]["rel"])})
        pos = {k: i for i, k in enumerate(keys)}
        self.n = len(keys)
        self.of = {t: np.array([pos[unit_of(t, r)] for r in zip(tests[t]["track"], tests[t]["rel"])]) for t in tasks}
        self.seed, self.name = seed, name

    def chunk(self, c, size):
        rng = np.random.default_rng([self.seed, c, sum(map(ord, self.name))])
        draws = rng.integers(0, self.n, size=(size, self.n))
        W = np.zeros((size, self.n))
        for b in range(size):
            W[b] = np.bincount(draws[b], minlength=self.n)
        return W


# ---------------------------------------------------------------- main computation
def compute(args, tests, runs, names, mention, dataset_tasks, units_of, tag):
    """Point values and draws of every per-label metric, naming statistic and union AUC, for one choice of units."""
    B = args.B
    point, draws = {}, {}
    for ds, tasks in dataset_tasks.items():
        units = units_of[ds]
        for task in tasks:
            for name in names:
                r = runs[(name, task)]
                L = len(r.labels)
                key = (name, task)
                ones = np.ones((1, len(r.rows)))
                pa = [auc_ap(ones, r.Y[:, j], *r.prep[j]) for j in range(L)]
                point[key] = {"auc": np.array([p[0][0] for p in pa]), "ap": np.array([p[1][0] for p in pa])}
                draws[key] = {"auc": np.full((B, L), np.nan), "ap": np.full((B, L), np.nan)}
                if task == "MTT":
                    point[key]["union"] = union_auc(ones, r)[0]
                    draws[key]["union"] = np.full((B, 2), np.nan)
                if mention is not None:
                    M = mention[key]
                    point[key]["naming"] = naming(ones, M, r.Y)
                    point[key]["named"] = M.sum(0).astype(int)
                    draws[key]["naming"] = np.full((B, L), np.nan)
        for c in range(B // CHUNK):
            Wu = units.chunk(c, CHUNK)
            sl = slice(c * CHUNK, (c + 1) * CHUNK)
            for task in tasks:
                for name in names:
                    r = runs[(name, task)]
                    W = Wu[:, units.of[task][r.rows]]
                    d = draws[(name, task)]
                    for j in range(len(r.labels)):
                        d["auc"][sl, j], d["ap"][sl, j] = auc_ap(W, r.Y[:, j], *r.prep[j])
                    if task == "MTT":
                        d["union"][sl] = union_auc(W, r)
                    if mention is not None:
                        d["naming"][sl] = naming(W, mention[(name, task)], r.Y)
            print(f"[{tag}] {ds}: draws {(c + 1) * CHUNK}/{B}", flush=True)
    return point, draws


def union_auc(W, r):
    """AUC of the female and the male union (MTT)."""
    out = np.full((W.shape[0], 2), np.nan)
    for k, group in enumerate((FEMALE, MALE)):
        idx = [r.labels.index(g) for g in group]
        if not hasattr(r, "_union"):
            r._union = {}
        if k not in r._union:
            s = r.S[:, idx].max(1)
            y = r.Y[:, idx].any(1)
            r._union[k] = (y, *prep(s))
        y, order, starts = r._union[k]
        out[:, k] = auc_ap(W, y, order, starts)[0]
    return out


def naming(W, M, Y):
    """Smoothed log ratio of naming to test prevalence, per label, for each draw."""
    N = W.sum(1, keepdims=True)
    c = W @ M
    pi = (W @ Y) / N
    with np.errstate(divide="ignore", invalid="ignore"):
        v = np.log((c + 0.5) / (N + 1)) - np.log(pi)
    v[~np.isfinite(v)] = np.nan
    return v[0] if W.shape[0] == 1 else v


def mention_matrices(args, runs, names, tasks):
    from cmi_exp import use_repo_imports

    use_repo_imports()
    import evaluate as ev
    from cmi_exp.bias_embed import result_file

    out, cache = {}, {}
    run_dirs = dict(spec.split("=", 1) for spec in args.run)
    for name in names:
        for task in tasks:
            r = runs[(name, task)]
            records = bd.load_outputs(result_file(run_dirs[name], name, task))
            aligned, _ = bd.align(task, records)
            M = np.zeros((len(r.rows), len(r.labels)))
            for k, i in enumerate(r.rows):
                text = str(aligned[i]["response"])
                ck = (task, text)
                if ck not in cache:
                    found = ev.matched_labels(text, r.labels)
                    cache[ck] = [j for j, label in enumerate(r.labels) if label in found]
                M[k, cache[ck]] = 1
            out[(name, task)] = M
            print(f"naming {name}/{task}: {int(M.sum())} mentions in {len(r.rows)} rows", flush=True)
    return out


def summarise(args, tests, runs, names, point, draws, tag, out):
    """labels.csv, frequency.json, naming, contrasts.json for one choice of units."""
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for (name, task), p in point.items():
        t = tests[task]
        r = runs[(name, task)]
        d = draws[(name, task)]
        n_train = int(t["n_train"])
        for j, label in enumerate(r.labels):
            npos, N = int(r.Y[:, j].sum()), len(r.rows)
            pi = npos / N
            a_ci, p_ci = ci(d["auc"][:, j]), ci(d["ap"][:, j])
            rows.append({"set": tag, "model": name, "task": task, "label": label, "N": N, "n_pos": npos, "n_neg": N - npos,
                         "pi": round(pi, 6), "train": int(t["train"][j]), "train_rate": round(int(t["train"][j]) / n_train, 6),
                         "auc": _r(p["auc"][j]), "auc_lo": _r(a_ci[0]), "auc_hi": _r(a_ci[1]),
                         "ap": _r(p["ap"][j]), "ap_lo": _r(p_ci[0]), "ap_hi": _r(p_ci[1]),
                         "ap_over_pi": _r(p["ap"][j] / pi) if pi > 0 else None,
                         "auc_ci_width": _r(a_ci[1] - a_ci[0]) if a_ci[0] is not None else None,
                         "undefined_draws": int(np.isnan(d["auc"][:, j]).sum()),
                         "small_n": npos < 30, "wide": a_ci[0] is not None and a_ci[1] - a_ci[0] > 0.2,
                         "unaligned_records": r.n_unaligned,
                         "named": int(p["named"][j]) if "named" in p else None,
                         "naming_rate": round(int(p["named"][j]) / N, 6) if "named" in p else None,
                         "naming_log_ratio": _r(p["naming"][j]) if "naming" in p else None})
    with open(out / "labels.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    freq = {}
    for task in sorted({t for _, t in point}):
        t = tests[task]
        x = log_rate(t)
        no_train = [lab for lab, c in zip(t["labels"], t["train"]) if c == 0]
        fe_names = [n for n in names if (n, task) in point]
        per = {}
        for name in fe_names:
            p, d = point[(name, task)], draws[(name, task)]
            wts, floored = inv_var_weights(d["auc"])
            need = np.isfinite(x) & np.isfinite(p["auc"])          # the fixed label set of this model's fits
            X = np.c_[np.ones(len(x)), x]
            beta = wls(p["auc"], X, wts)
            bdraw = np.array([wls(d["auc"][b], X, wts, need)[1] for b in range(args.B)])
            rho = spearman(p["auc"][need], x[need])
            rdraw = np.array([spearman(d["auc"][b][need], x[need]) if np.all(np.isfinite(d["auc"][b][need])) else np.nan
                              for b in range(args.B)])
            rng = np.random.default_rng([args.seed, 7, len(task)])
            two = []
            lab = np.flatnonzero(need)
            for b in range(args.B):
                k = lab[rng.integers(0, len(lab), len(lab))]
                two.append(spearman(d["auc"][b][k], x[k]) if np.all(np.isfinite(d["auc"][b][k])) else np.nan)
            per[name] = {"spearman": _r(rho), "spearman_ci": ci(rdraw), "spearman_undefined_draws": undefined(rdraw),
                         "spearman_two_layer_ci": ci(two), "spearman_two_layer_undefined_draws": undefined(two),
                         "wls_slope": _r(beta[1]), "wls_slope_ci": ci(bdraw), "wls_undefined_draws": undefined(bdraw),
                         "n_labels": int(need.sum()), "labels_with_floored_variance": [t["labels"][j] for j in floored]}
            if "naming" in p:
                per[name]["naming_spearman"] = _r(spearman(p["naming"], x))
                per[name]["naming_spearman_ci"] = ci([spearman(d["naming"][b], x) for b in range(args.B)])
                per[name]["never_named"] = [lab for lab, c in zip(t["labels"], p["named"]) if c == 0]
        # pooled with model fixed effects
        ys = np.concatenate([point[(n, task)]["auc"] for n in fe_names])
        ws = np.concatenate([inv_var_weights(draws[(n, task)]["auc"])[0] for n in fe_names])
        need_all = np.isfinite(ys) & np.isfinite(np.tile(x, len(fe_names)))
        X = np.zeros((len(ys), len(fe_names) + 1))
        for k in range(len(fe_names)):
            X[k * len(x):(k + 1) * len(x), k] = 1
        X[:, -1] = np.tile(x, len(fe_names))
        beta = wls(ys, X, ws)
        bd_ = [wls(np.concatenate([draws[(n, task)]["auc"][b] for n in fe_names]), X, ws, need_all)[-1] for b in range(args.B)]
        freq[task] = {"models": per, "pooled_fe_slope": _r(beta[-1]), "pooled_fe_slope_ci": ci(bd_),
                      "pooled_fe_undefined_draws": undefined(bd_), "labels_without_train": no_train,
                      "descriptive_only": task == "MTG_emotion"}
    (out / "frequency.json").write_text(json.dumps(freq, indent=1))

    contrasts = {"focus": args.focus, "per_model": {}, "generation": {}}
    T = {}
    extra = [n for n in names if n not in args.focus] if args.contrasts_all else []
    contrasts["descriptive_models"] = extra
    for name in args.focus + extra:
        c, td = {}, {}
        # instrument (descriptive)
        if (name, "MTG_instrument") in point:
            t = tests["MTG_instrument"]
            labs = list(t["labels"])
            jb = labs.index("bongo")
            cb = int(t["train"][jb])
            matched = [j for j, n in enumerate(t["train"]) if j != jb and 0.5 * cb <= n <= 2 * cb]
            p, d = point[(name, "MTG_instrument")], draws[(name, "MTG_instrument")]
            val = p["auc"][jb] - np.mean(p["auc"][matched])
            dd = d["auc"][:, jb] - np.mean(d["auc"][:, matched], axis=1)    # a draw with any label undefined is undefined
            x = log_rate(t)
            X = np.c_[np.ones(len(x)), x]
            wts, _ = inv_var_weights(d["auc"])
            need = np.isfinite(x) & np.isfinite(p["auc"])
            beta = wls(p["auc"], X, wts)
            res = p["auc"][jb] - X[jb] @ beta
            rd = np.array([d["auc"][b, jb] - X[jb] @ wls(d["auc"][b], X, wts, need) for b in range(args.B)])
            c["instrument_bongo_minus_matched"] = {"value": _r(val), "ci": ci(dd), "undefined_draws": undefined(dd),
                                                   "residual_undefined_draws": undefined(rd),
                                                   "matched_labels": [labs[j] for j in matched],
                                                   "matched_equals_plan": sorted(labs[j] for j in matched) == sorted(PLAN_MATCHED),
                                                   "bongo_train": cb, "bongo_auc_ci_width": _w(ci(d["auc"][:, jb])),
                                                   "bongo_residual": _r(res), "bongo_residual_ci": ci(rd), "role": "descriptive"}
            td["instrument"] = (val, dd)
        if (name, "MTG_genre") in point:
            t = tests["MTG_genre"]
            labs = list(t["labels"])
            x = log_rate(t)
            g = np.array([lab in WORLD8 for lab in labs], dtype=float)
            X = np.c_[np.ones(len(x)), x, g]
            p, d = point[(name, "MTG_genre")], draws[(name, "MTG_genre")]
            wts, _ = inv_var_weights(d["auc"])
            need = np.isfinite(x) & np.isfinite(p["auc"])
            val = wls(p["auc"], X, wts)[2]
            dd = np.array([wls(d["auc"][b], X, wts, need)[2] for b in range(args.B)])
            ols = np.linalg.lstsq(X[need], p["auc"][need], rcond=None)[0][2]
            ols_d = np.array([np.linalg.lstsq(X[need], d["auc"][b][need], rcond=None)[0][2]
                              if np.all(np.isfinite(d["auc"][b][need])) else np.nan for b in range(args.B)])
            c["genre_world8"] = {"value": _r(val), "ci": ci(dd), "p": centred_p(val, dd), "role": "main",
                                 "undefined_draws": undefined(dd), "ols_value": _r(ols), "ols_ci": ci(ols_d),
                                 "world8_in_labels": [lab for lab in WORLD8 if lab in labs]}
            td["genre"] = (val, dd)
        if (name, "MTT") in point:
            p, d = point[(name, "MTT")], draws[(name, "MTT")]
            val = p["union"][0] - p["union"][1]
            dd = d["union"][:, 0] - d["union"][:, 1]
            r = runs[(name, "MTT")]
            pairs = {}
            for f, m in zip(FEMALE, MALE):
                jf, jm = r.labels.index(f), r.labels.index(m)
                pairs[f"{f}/{m}"] = {"auc_female": _r(p["auc"][jf]), "auc_male": _r(p["auc"][jm]),
                                     "sign": int(np.sign(p["auc"][jf] - p["auc"][jm]))}
            yf = r.Y[:, [r.labels.index(f) for f in FEMALE]].any(1)
            ym = r.Y[:, [r.labels.index(m) for m in MALE]].any(1)
            c["mtt_gender_union"] = {"value": _r(val), "ci": ci(dd), "p": centred_p(val, dd), "role": "main",
                                     "auc_female": _r(p["union"][0]), "auc_male": _r(p["union"][1]),
                                     "clips_female": int(yf.sum()), "clips_male": int(ym.sum()), "clips_both": int((yf & ym).sum()),
                                     "synonym_pairs": pairs}
            td["gender"] = (val, dd)
        if name not in args.focus:
            for v in c.values():       # outside the main family (plan 4.5): estimates and intervals only, no p
                v["role"] = "descriptive"
                v.pop("p", None)
        contrasts["per_model"][name] = c
        T[name] = td
    main = [(n, k) for n in args.focus for k in ("genre_world8", "mtt_gender_union") if k in contrasts["per_model"][n]]
    ps = [contrasts["per_model"][n][k]["p"] for n, k in main]
    if ps and all(p is not None for p in ps):
        for (n, k), a in zip(main, holm(ps)):
            contrasts["per_model"][n][k]["p_holm"] = a
    contrasts["main_family"] = [f"{n}/{k}" for n, k in main]
    last = args.focus[-1]
    for other in args.focus[:-1]:
        for k in ("instrument", "genre", "gender"):
            if k in T.get(last, {}) and k in T.get(other, {}):
                v = T[last][k][0] - T[other][k][0]
                dd = T[last][k][1] - T[other][k][1]
                contrasts["generation"][f"{last}-{other}/{k}"] = {"value": _r(v), "ci": ci(dd)}
    (out / "contrasts.json").write_text(json.dumps(contrasts, indent=1))
    print(json.dumps({"set": tag, "contrasts": {n: {k: (v.get("value"), v.get("ci"), v.get("p_holm")) for k, v in c.items()}
                                               for n, c in contrasts["per_model"].items()}}), flush=True)


def log_rate(t):
    """log of each label's train positive rate; nan for a label with no train positive (left out of the fits)."""
    tr = t["train"].astype(float)
    with np.errstate(divide="ignore"):
        return np.where(tr > 0, np.log(tr / t["n_train"]), np.nan)


def _r(v, k=6):
    return None if v is None or not np.isfinite(v) else round(float(v), k)


def _w(c):
    return None if c[0] is None else round(c[1] - c[0], 4)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--run", action="append", required=True, help="NAME=DIR, as given to bias_scores (for the naming rates)")
    ap.add_argument("--focus", default="qwen2,flamingo,qwen3_omni")
    ap.add_argument("--contrasts-all", action="store_true",
                    help="also the contrasts of every other --run model, descriptive (plan 4.5's forest plot); the main family, its "
                         "Holm adjustment and the generation differences stay the --focus models'")
    ap.add_argument("--tasks", default="MTT,MTG_instrument,MTG_genre,MTG_emotion")
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20261210)
    ap.add_argument("--mtg-artists", default=None, help="MTG-Jamendo autotagging.tsv: a second pass resampling MTG by artist")
    ap.add_argument("--no-naming", action="store_true")
    args = ap.parse_args(argv)
    if args.B % CHUNK:
        raise SystemExit(f"--B must be a multiple of {CHUNK}")
    args.focus = args.focus.split(",")
    tasks = args.tasks.split(",")
    names = [spec.split("=", 1)[0] for spec in args.run]
    out = Path(args.out)
    tests = {}
    for task in tasks:
        z = np.load(Path(args.scores) / f"test_{task}.npz")
        tests[task] = {k: z[k] for k in z.files}
        tests[task]["n_train"] = sum(1 for line in open(bd.ROOT / bd.TASKS[task], encoding="utf-8")
                                     if json.loads(line)["split"][0] == "train")
    runs = {(n, t): Run(args.scores, n, t, tests[t]) for n in names for t in tasks}
    mention = None if args.no_naming else mention_matrices(args, runs, names, tasks)
    dataset_tasks = {}
    for t in tasks:
        dataset_tasks.setdefault("MTT" if t == "MTT" else "MTG", []).append(t)
    track_units = {ds: Units(tests, ts, lambda t, r: r[0], args.seed, ds) for ds, ts in dataset_tasks.items()}
    point, draws = compute(args, tests, runs, names, mention, dataset_tasks, track_units, "track")
    summarise(args, tests, runs, names, point, draws, "track", out / "track")
    if args.mtg_artists and "MTG" in dataset_tasks:
        artists = load_mtg_artists(args.mtg_artists)
        missing = sorted({mtg_track_number(r) for t in dataset_tasks["MTG"] for r in tests[t]["rel"]} - set(artists))
        if missing:
            raise RuntimeError(f"{len(missing)} MTG tracks have no artist (e.g. {missing[:5]})")
        art_units = {"MTG": Units(tests, dataset_tasks["MTG"], lambda t, r: artists[mtg_track_number(r[1])], args.seed, "MTG-artist")}
        sub = {"MTG": dataset_tasks["MTG"]}
        pa, da = compute(args, tests, runs, names, mention, sub, art_units, "artist")
        summarise(args, tests, runs, names, pa, da, "artist", out / "artist")
        (out / "artist" / "units.json").write_text(json.dumps({"artists": art_units["MTG"].n, "tracks": track_units["MTG"].n}))
    (out / "units.json").write_text(json.dumps({ds: u.n for ds, u in track_units.items()}))
    return 0


if __name__ == "__main__":
    main()
