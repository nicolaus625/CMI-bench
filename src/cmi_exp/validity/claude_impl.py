"""Claude's implementation of the exp-002 format view (experiments/exp-002-valid-output-rate/实验计划.md, appendix A v3).

    rows = classify(task, records)     # one dict per record: primary, flags (sorted), answer

The scorer's view (parsed, scorer_answer, score) comes from cmi_exp.validity.scorer_parse and is used here only where the rules
say so (REFUSAL_WITH_PARSE, SCORER_TOOK_FIRST, MedleyDB). Codex writes codex_impl.py from the same rules without this file.
"""
from __future__ import annotations

import re
from collections import Counter

from cmi_exp.validity import scorer_parse as sp

ev = sp.ev
I = re.IGNORECASE

G = [re.compile(r"\b(sorry|apolog\w*|cannot|can't|can not|unable to|not able to|not possible|i'm not sure|i am not sure|don't know|"
                r"do not know|as an ai|no audio|can't hear|cannot hear|not provided|is not available|without (the )?audio)\b", I)]
M = [re.compile(p, I) for p in (
    r"\b(cannot|can't|can not|unable to|not able to)\s+(provide|transcribe|determine|identify|hear|access|analy[sz]e|listen|generate|give|tell)\b",
    r"\b(is|are|was|were)\s+not\s+provided\b",
    r"\bno audio\b",
    r"\bas an ai\b",
    r"\bi (don't|do not) have (access|the ability)\b",
    r"\b(cannot|can't|can not|could not|couldn't)\s+be\s+(determined|inferred|identified|provided|transcribed|detected|analy[sz]ed)\b",
    r"\b(it is|it's|it was)?\s*(not possible|impossible)\s+to\s+(provide|determine|identify|transcribe|tell|detect|analy[sz]e)\b",
    r"\bno\s+(beats?|timestamps?|lyrics|audio|sound)\s+(in|detected|found|available|provided)\b",
)]
L = [re.compile(p, I) for p in (
    r"\b(cannot|can't|can not|unable to|not able to)\s+(provide|transcribe|recogni[sz]e|identify|determine)\b.{0,40}\b(lyrics|words|song|audio)\b",
    r"\blyrics\b.{0,30}\bnot\s+(provided|available)\b",
    r"\b(impossible|not possible|unable|cannot|can't|can not)\b.{0,30}\btranscrib\w*",
    r"\bwithout\s+(the\s+)?(lyrics|audio|text|transcript)\b",
)]
EMO_REMOVE = [re.compile(p, I) for p in (
    r"(on\s+)?(a\s+)?scale\s+(of|from)\s+1\s*(\([^)]*\)\s*)?(to|-|–)\s*9(\s*\([^)]*\))?",
    r"\bfrom\s+1\s*(\([^)]*\)\s*)?(to|-|–)\s*9\b(\s*\([^)]*\))?",
    r"\bbetween\s+1\s+and\s+9\b",
    r"\b1\s*(-|–|to)\s*9\b",
    r"out\s+of\s+9",
    r"/\s*9\b",
    r"\b\d+-point\s+scale",
    r"\d/\d\s+(time signature|beat)",
    r"Example\s+\d+",
)]
EMO_NUM = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?")
BEAT_TOKEN = re.compile(r"(?:(\d+):)?(\d+(?:\.\d+)?)(?:s+|sec|secs|seconds)?\.?")
ARTICLE_A = re.compile(r"\b([Ii]n|[Ii]s|[Hh]as|[Ww]ith|[Oo]f)\s+a\s+(major|minor)\s+(key|scale|tonality|mode|feel|sound|chord)")
KEYS = {c.lower().replace(" ", ""): c for c in sp.KEY_CLASSES}
OTHER = sp.CLOSED + ("Nsynth_pitch", "GS_key", "MedleyDB", "Guzheng_Tech", "SongFormBench") + sp.LYRA_MULTI + ("Lyra_dance",)
CJK = re.compile("[぀-ヿ㐀-䶿一-鿿가-힯]")


def hit(patterns, text):
    return any(p.search(text) for p in patterns)


def english_words(text):
    return re.findall(r"[A-Za-z]+", re.sub(r"</?s>", " ", text))


def repetition(text):
    words = text.split()
    grams = [tuple(words[i:i + 5]) for i in range(len(words) - 4)]
    for g, n in Counter(grams).items():
        if n >= 6:
            covered = set()
            for i, h in enumerate(grams):
                if h == g:
                    covered.update(range(i, i + 5))
            if len(covered) >= 0.5 * len(words):
                return True
    return False


def preprocess(response):
    """(text or None for EMPTY, flags)."""
    flags = set()
    v = response
    if v is None:
        return None, flags
    if isinstance(v, list):
        if not v:
            return None, flags
        v = v[0]
        flags.add("NON_STRING")
    if not isinstance(v, str):
        v = str(v)
        flags.add("NON_STRING")
    v = ev.clean_response(v)
    if v.strip() == "":
        return None, flags
    return v, flags


def key_set(text):
    """Distinct keys of get_pred's normalised text, by left-to-right longest non-overlapping match."""
    kt = sp.key_text(text)
    found, i = [], 0
    while i < len(kt):
        best = max((k for k in KEYS if kt.startswith(k, i)), key=len, default=None)
        if best:
            found.append(KEYS[best])
            i += len(best)
        else:
            i += 1
    return found


def mtg_vocab(task):
    if task == "MTT":
        import numpy as np
        return [str(t) for t in np.load(sp.ev.__file__.rsplit("/", 1)[0] + "/data/MTT/tags.npy")]
    if task == "MTG_top50tags":
        from cmi_exp.score import top50_tags
        return top50_tags()
    return list({"MTG_instrument": ev.instrument_set, "MTG_genre": ev.genre_set, "MTG_emotion": ev.emotion_set}[task])


def classify(task, records):
    scorer = sp.scorer_view(task, records)
    out = []
    ctx = {}
    if task in sp.CLOSED:
        golds = [ev._answer_str(r["correct_answer"]) for r in records]
        ctx["labels"] = ev.candidate_labels(records, golds)
        listed = {ev._label_key(c) for c in ev.listed_candidates(records[0].get("question"))} if records else set()
        listed.discard("")
        ctx["mismatch"] = bool(listed) and not {ev._label_key(g) for g in golds} <= listed
    if task in sp.LYRA_MULTI:
        gt = sorted({label for rec in records for label in ev.lyra_label_set(rec["correct_answer"])})
        labels = ev.candidate_labels(records, [])
        labels.update({key: key for key in gt if key not in labels})
        ctx["labels"] = labels
    if task in sp.TAGS:
        ctx["vocab"] = mtg_vocab(task)
    for rec, sv in zip(records, scorer):
        primary, flags, answer = row(task, rec, sv, ctx)
        out.append({"primary": primary, "flags": sorted(flags), "answer": answer})
    return out


def row(task, rec, sv, ctx):
    text, flags = preprocess(rec.get("response"))
    if rec.get("finish_reason") == "length":
        flags.add("TRUNCATED")
    if task in sp.CLOSED and ctx["mismatch"]:
        flags.add("INSTRUCTION_MISMATCH")
    q = str(rec.get("question", "")).lower()
    if (task == "EMO_valence" and "arousal" in q) or (task == "EMO_arousal" and "valence" in q):
        flags.add("TASK_MISMATCH")
    if text is None:
        return "EMPTY", flags, None
    if repetition(text):
        flags.add("REPETITION")
    nonspace = re.sub(r"\s", "", text)
    if nonspace and 10 * len(CJK.findall(nonspace)) >= 3 * len(nonspace):  # rules v3.1: 30% or more ("以上" includes 30%)
        flags.add("CJK_HEAVY")
    if re.search(r"Example \d+", text):
        flags.add("ECHO_EXAMPLES")

    primary, answer = task_rule(task, rec, text, sv, ctx, flags)
    if primary == "NO_ANSWER" and task in OTHER and (hit(G, text) or hit(M, text)):
        primary = "REFUSAL"
    return primary, flags, answer


def refusal_first(patterns, text, sv, flags):
    if hit(patterns, text):
        if sv["parsed"]:
            flags.add("REFUSAL_WITH_PARSE")
        return True
    return False


def task_rule(task, rec, text, sv, ctx, flags):
    if task in sp.CLOSED:
        found = {ev._label_key(label) for label in ev.matched_labels(text, ctx["labels"].values())}
        if not found:
            return "NO_ANSWER", None
        if len(found) > 1:
            return "MULTI_ANSWER", sorted(found)
        k = next(iter(found))
        return ("VALID_CORRECT" if k == ev._label_key(ev._answer_str(rec["correct_answer"])) else "VALID_WRONG"), k

    if task == "Nsynth_pitch":
        p = ev.extract_midi_pitch(text)
        if p is not None:
            gold = ev._answer_str(rec["correct_answer"]).strip()
            return ("VALID_CORRECT" if gold.isdigit() and p == int(gold) else "VALID_WRONG"), p
        t = re.sub(r"Example \d", " ", text)
        t = re.sub(r"\b[A-Ga-g][#b♯♭]?-?\d+\b", " ", t)
        t = re.sub(r"\d+\.\d+", " ", t)
        nums = {int(n) for n in re.findall(r"\d+", t) if int(n) <= 127}
        return ("MULTI_ANSWER", sorted(nums)) if nums else ("NO_ANSWER", None)

    if task == "GS_key":
        if ARTICLE_A.search(text):
            flags.add("ARTICLE_A_KEY")
        keys = sorted(set(key_set(text)))
        if not keys:
            return "NO_ANSWER", None
        if len(keys) > 1:
            if sv["parsed"]:
                flags.add("SCORER_TOOK_FIRST")
            return "MULTI_ANSWER", keys
        gold = ev._answer_str(rec["correct_answer"])
        gk = sorted(set(key_set(gold)))
        return ("VALID_CORRECT" if gk == keys else "VALID_WRONG"), keys[0]

    if task in ("EMO_arousal", "EMO_valence"):
        if refusal_first(M, text, sv, flags):
            return "REFUSAL", None
        t = text
        for p in EMO_REMOVE:
            t = p.sub(" ", t)
        vals = set()
        for m in EMO_NUM.finditer(t):
            v = float(m.group(0))
            vals.add(v)
            if m.group(0).startswith("-"):
                flags.add("NEGATIVE_NUMBER")
        if any(not 1 <= v <= 9 for v in vals):
            flags.add("OUT_OF_RANGE")
        inr = sorted(v for v in vals if 1 <= v <= 9)
        if not inr:
            return "NO_ANSWER", None
        if len(inr) > 1:
            if sv["parsed"]:  # rules v3.1: extract_int scored the first number of a multi-answer text
                flags.add("SCORER_TOOK_FIRST")
            return "MULTI_ANSWER", inr
        return "VALID", inr[0]

    if task in sp.BEAT:
        if refusal_first(M, text, sv, flags):
            return "REFUSAL", None
        tokens = re.split(r"[,;\s\[\]()]+", text)
        times = []
        for i, tok in enumerate(tokens):
            m = BEAT_TOKEN.fullmatch(tok.strip())
            if not m:
                continue
            nxt = tokens[i + 1].lower() if i + 1 < len(tokens) else ""
            prev = [re.sub(r"[^\w]", "", tokens[j].lower()) for j in range(max(0, i - 3), i)]
            if nxt.startswith("bpm") or "tempo" in prev:
                flags.add("TEMPO_NUMBER")
                continue
            times.append(int(m.group(1) or 0) * 60 + float(m.group(2)))
        st, en = rec.get("audio_start"), rec.get("audio_end")
        try:
            d = float(en) - float(st)
        except (TypeError, ValueError):
            d = 0
        dur = d if d > 0 else 30.0
        t0 = [t for t in times if 0 <= t <= dur + 1]
        if len(t0) < len(times):
            flags.add("OUT_OF_RANGE")
        if not t0:
            return "NO_ANSWER", None
        if any(b < a for a, b in zip(t0, t0[1:])):
            flags.add("NON_MONOTONIC")
        if len(t0) < 2:
            flags.add("FEW_EVENTS")
        return "VALID", t0

    if task == "MedleyDB":
        return ("VALID", None) if sv["parsed"] else ("NO_ANSWER", None)

    if task == "Guzheng_Tech":
        segs = re.findall(sp.GUZHENG_TUPLE, text) or re.findall(sp.GUZHENG_DICT, text)
        if not segs:
            if ev.normalise(text) == "notech":
                flags.add("EXPLICIT_NONE")
                return "VALID", []
            return "NO_ANSWER", None
        good = []
        for s, e, lab in segs:
            lab = ev.normalise(str(lab).strip())
            if lab == "notech":
                good.append((float(s), float(e), lab))
            elif lab in sp.ev.CLASSES:
                if float(e) > float(s):
                    good.append((float(s), float(e), lab))
                else:
                    flags.add("TIME_REVERSED")
            else:
                flags.add("UNKNOWN_LABEL")
        if not good:
            return "NO_ANSWER", None
        if all(g[2] == "notech" for g in good):
            flags.add("EXPLICIT_NONE")
        return "VALID", good

    if task == "SongFormBench":
        try:
            segs = ev.parse_song_structure_segments(text)
        except Exception:
            segs = []
        if not segs:
            return "NO_ANSWER", None
        if any(s[2] == "unknown" for s in segs):
            flags.add("UNKNOWN_LABEL")
        if all(s[2] == "unknown" for s in segs):
            return "NO_ANSWER", None
        return "VALID", [list(s) for s in segs]

    if task in sp.TAGS:
        if refusal_first(M, text, sv, flags):
            return "REFUSAL", None
        if not english_words(text):
            return "NO_ANSWER", None
        if not ev.matched_labels(text, ctx["vocab"]):
            flags.add("OOV_TAG")
        return "VALID", None

    if task in sp.CAPTION:
        if refusal_first(M, text, sv, flags):
            return "REFUSAL", None
        w = english_words(text)
        if not w:
            return "NO_ANSWER", None
        if len(w) < 3:
            flags.add("SHORT_TEXT")
        return "VALID", None

    if task == "DSing":
        if refusal_first(L, text, sv, flags):
            return "REFUSAL", None
        return ("VALID", None) if english_words(text) else ("NO_ANSWER", None)

    if task in sp.LYRA_MULTI:
        pred = sorted({ev._label_key(label) for label in ev.matched_labels(text, ctx["labels"].values())})
        if task == "Lyra_place" and not pred and re.sub(r"[\W_]+", "", text.lower()) == "none":
            flags.add("EXPLICIT_NONE")
            return "VALID", []
        return ("VALID", pred) if pred else ("NO_ANSWER", None)

    if task == "Lyra_dance":
        words = set(re.findall(r"[a-z]+", text.lower()))
        yes, no = "yes" in words, "no" in words
        if not yes and not no:
            return "NO_ANSWER", None
        if yes and no:
            return "MULTI_ANSWER", ["no", "yes"]
        said = "yes" if yes else "no"
        return ("VALID_CORRECT" if said == ev.normalise(rec["correct_answer"]) else "VALID_WRONG"), said

    raise ValueError(f"no format rule for task {task!r}")
