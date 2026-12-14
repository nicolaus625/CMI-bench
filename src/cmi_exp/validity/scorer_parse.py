"""The scorer's view of exp-002 (plan appendix A.1 and A.2, second column), shared by both format-view implementations.

For each row of a result file: `parsed` (did the repository's scorer get the answer it uses out of the response),
`scorer_answer` (what it got) and `score` (the row's own score where the task's metric is a mean of row scores, else None).
Functions of evaluate.py are called directly; the two parsers nested inside scoring functions (key_ensamble_score.get_pred,
beat_tracking.get_beat), the two Guzheng regexes inside convert_to_frame_labels and the per-row body of melody_evaluation
are copied verbatim, and tests/validity_selftest.py checks them against the originals.

    rows = scorer_view(task, records)       # one dict per record, in file order
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from cmi_exp import ROOT, use_repo_imports

# evaluate.py imports, at module level, metric packages the scorer view never calls (ROUGE, BLEU/METEOR, BERTScore, R2Score).
# Where one is not installed (a CPU-only environment), a stub module stands in for it whose functions raise when
# called, so a path that did use one would fail loudly; STUBBED lists them (empty where all are installed, as in the GPU image).
UNUSED = {"rouge_score": ["rouge_scorer"], "nltk.translate.bleu_score": ["sentence_bleu", "corpus_bleu"],
          "nltk.translate.meteor_score": ["meteor_score"], "nltk.tokenize": ["wordpunct_tokenize"], "bert_score": ["score"],
          "bert_score.utils": ["sent_encode"], "torchmetrics": ["R2Score"]}
STUBBED = []


def _stub_unused():
    import importlib.util
    import sys
    import types

    def refuse(name):
        def f(*a, **k):
            raise RuntimeError(f"{name} is a stub here: the exp-002 scorer view does not use it")
        return f

    for mod, names in UNUSED.items():
        top = mod.split(".")[0]
        try:
            if importlib.util.find_spec(top) is not None:
                continue
        except ValueError:
            pass
        parts = mod.split(".")
        for i in range(1, len(parts) + 1):
            name = ".".join(parts[:i])
            if name not in sys.modules:
                m = types.ModuleType(name)
                m.__path__ = []
                sys.modules[name] = m
                if i > 1:
                    setattr(sys.modules[".".join(parts[:i - 1])], parts[i - 1], m)
        for n in names:
            setattr(sys.modules[mod], n, refuse(f"{mod}.{n}"))
        STUBBED.append(mod)


_stub_unused()
use_repo_imports()

import evaluate as ev  # noqa: E402

if Path(ev.__file__).resolve() != (ROOT / "evaluate.py").resolve():
    raise ImportError(f"evaluate is {ev.__file__}, not the repository's evaluate.py")

CLOSED = ("GTZAN", "VocalSet_tech", "Nsynth_instrument", "ArabAndalusian_nawba", "ArabAndalusian_tab", "ArabAndalusian_form",
          "ArabAndalusian_mizan")
BEAT = ("ballroom_beat", "ballroom_downbeat", "gtzan_beat", "gtzan_downbeat")
TAGS = ("MTT", "MTG_genre", "MTG_instrument", "MTG_emotion", "MTG_top50tags")
CAPTION = ("MusicCaps", "SDD")
LYRA_MULTI = ("Lyra_instrument", "Lyra_genre", "Lyra_place")
KEY_CLASSES = """C major, Db major, D major, Eb major, E major, F major, Gb major, G major, Ab major, A major, Bb major, B major, C minor, Db minor, D minor, Eb minor, E minor, F minor, Gb minor, G minor, Ab minor, A minor, Bb minor, B minor""".split(", ")

# convert_to_frame_labels' two regexes, verbatim
GUZHENG_TUPLE = r"\(\s*['\"]?\s*(\d+(?:\.\d+)?)\s*['\"]?\s*,\s*['\"]?\s*(\d+(?:\.\d+)?)\s*['\"]?\s*,\s*['\"]?([^'\"()\[\]]+?)['\"]?\s*[)\]]"
GUZHENG_DICT = r"['\"]start['\"]\s*:\s*['\"]?(\d+(?:\.\d+)?)['\"]?\s*,\s*['\"]end['\"]\s*:\s*['\"]?(\d+(?:\.\d+)?)['\"]?\s*,\s*['\"]technique['\"]\s*:\s*['\"]([^'\"]+)['\"]"


def get_pred(tmp):
    """key_ensamble_score.get_pred, verbatim."""
    classes = KEY_CLASSES
    tmp = ''.join([i for i in tmp.lower().replace(" ", "")
                   if not i.isdigit()])
    tmp = tmp.replace("♯", "#").replace("♭", "b").replace("-", "")
    tmp = re.sub(r"([a-g])sharp", r"\1#", tmp)
    tmp = re.sub(r"([a-g])flat", r"\1b", tmp)
    if len(tmp) <= 3 and tmp.endswith("m"):
        tmp = tmp + "inor"
    elif len(tmp) <= 2:
        tmp = tmp + "major"
    sharps = {"c#": "db", "d#": "eb", "f#": "gb", "g#": "ab", "a#": "bb"}
    # sharps anywhere in the response, not only as its first two characters
    tmp = re.sub(r"[cdfga]#", lambda m: sharps[m.group(0)], tmp)
    # the key mentioned first, not the first one in the class list
    found = [(tmp.find(class_.lower().replace(" ", "")), class_) for class_ in classes]
    found = [(pos, class_) for pos, class_ in found if pos >= 0]
    return min(found)[1] if found else None


def key_text(tmp):
    """get_pred's normalised text (its steps up to the class search), for the format view's matching."""
    tmp = ''.join([i for i in tmp.lower().replace(" ", "") if not i.isdigit()])
    tmp = tmp.replace("♯", "#").replace("♭", "b").replace("-", "")
    tmp = re.sub(r"([a-g])sharp", r"\1#", tmp)
    tmp = re.sub(r"([a-g])flat", r"\1b", tmp)
    if len(tmp) <= 3 and tmp.endswith("m"):
        tmp = tmp + "inor"
    elif len(tmp) <= 2:
        tmp = tmp + "major"
    sharps = {"c#": "db", "d#": "eb", "f#": "gb", "g#": "ab", "a#": "bb"}
    return re.sub(r"[cdfga]#", lambda m: sharps[m.group(0)], tmp)


def get_beat(beats):
    """beat_tracking.get_beat, verbatim (as of evaluate.py at 95aa841, which strips quotes and backticks around each time)."""
    if type(beats) == list:
        beats = beats[0]
    tmp = []
    for i in re.split(r"[,;\s\[\]()]+", str(beats)):
        match = re.fullmatch(r"(?:(\d+):)?(\d+(?:\.\d+)?)(?:s+|sec|secs|seconds)?\.?", i.strip().strip("`'\""))
        if match:
            tmp.append(int(match.group(1) or 0) * 60 + float(match.group(2)))
    tmp.sort()
    return np.array(tmp)


def melody_row(response, correct_answers):
    """melody_evaluation's body for one row, verbatim: (parsed, accuracy)."""
    try:
        response_time, response_freq = ev.process_midi_sequence(response)
        correct_time, correct_freq = ev.process_midi_sequence(correct_answers)
    except Exception:
        return False, 0
    if response_time is None:
        return False, 0
    if correct_time is None:
        return True, 0
    try:
        idx = np.searchsorted(response_time, correct_time, side="right") - 1
        step_freq = np.where(idx >= 0, response_freq[np.clip(idx, 0, None)], 0.0)
        return True, ev.mir_eval.melody.evaluate(correct_time, correct_freq, correct_time, step_freq)['Overall Accuracy']
    except Exception:
        return True, 0


def scorer_view(task: str, records: list[dict]) -> list[dict]:
    """parsed, scorer_answer, score of each record (plan A.2, second column)."""
    resp = [ev.clean_response(r.get("response")) for r in records]
    out = []
    if task in CLOSED:
        golds = [ev._answer_str(r["correct_answer"]) for r in records]
        labels = ev.candidate_labels(records, golds)
        for r, g in zip(resp, golds):
            found = {ev._label_key(label) for label in ev.matched_labels(r, labels.values())}
            out.append({"parsed": bool(found), "scorer_answer": sorted(found), "score": int(found == {ev._label_key(g)})})
    elif task == "Nsynth_pitch":
        for r, rec in zip(resp, records):
            p = ev.extract_midi_pitch(r)
            gold = ev._answer_str(rec["correct_answer"])
            out.append({"parsed": p is not None, "scorer_answer": p,
                        "score": int(p is not None and gold.strip().isdigit() and p == int(gold))})
    elif task == "GS_key":
        for r, rec in zip(resp, records):
            try:
                p = get_pred(r)
            except Exception:
                p = None
            try:
                s = ev.mir_eval.key.weighted_score(rec["correct_answer"][0] if type(rec["correct_answer"]) == list
                                                   else rec["correct_answer"], p)
            except Exception:
                s = None
            out.append({"parsed": p is not None, "scorer_answer": p, "score": s if s is not None else 0})
    elif task in ("EMO_arousal", "EMO_valence"):
        for r in resp:
            try:
                v = ev.extract_int(re.sub(r'out of 9', '', r))
            except Exception:
                v = -0.5
            out.append({"parsed": v != -0.5, "scorer_answer": v, "score": None})
    elif task in BEAT:
        for r, rec in zip(resp, records):
            try:
                times = get_beat(r)
            except Exception:
                times = np.array([])
            try:
                s = ev.mir_eval.beat.f_measure(get_beat(rec["correct_answer"]), get_beat(r))
            except Exception:
                s = 0
            out.append({"parsed": len(times) > 0, "scorer_answer": [float(t) for t in times], "score": float(s)})
    elif task == "MedleyDB":
        for r, rec in zip(resp, records):
            ok, s = melody_row(r, rec["correct_answer"])
            out.append({"parsed": ok, "scorer_answer": None, "score": float(s)})
    elif task == "Guzheng_Tech":
        for r in resp:
            t = re.findall(GUZHENG_TUPLE, str(r))
            d = [] if t else re.findall(GUZHENG_DICT, str(r))
            out.append({"parsed": bool(t or d), "scorer_answer": [list(x) for x in (t or d)], "score": None})
    elif task == "SongFormBench":
        for r in resp:
            try:
                segs = ev.parse_song_structure_segments(r)
            except Exception:
                segs = []
            out.append({"parsed": bool(segs), "scorer_answer": [list(s) for s in segs], "score": None})
    elif task in TAGS or task in CAPTION:
        for r in resp:
            out.append({"parsed": isinstance(r, str) and r.strip() != "", "scorer_answer": None, "score": None})
    elif task == "DSing":
        for r, rec in zip(resp, records):
            ok = isinstance(r, str) and r.strip() != ""
            try:
                wer, cer = ev.compute_wer_cer(r, rec["correct_answer"])
            except Exception:
                wer, cer = None, None
            out.append({"parsed": ok, "scorer_answer": None, "score": wer, "cer": cer})
    elif task in LYRA_MULTI:
        gt = sorted({label for rec in records for label in ev.lyra_label_set(rec["correct_answer"])})
        labels = ev.candidate_labels(records, [])
        labels.update({key: key for key in gt if key not in labels})
        for r, rec in zip(resp, records):
            pred = {ev._label_key(label) for label in ev.matched_labels(r, labels.values())}
            out.append({"parsed": bool(pred), "scorer_answer": sorted(pred),
                        "score": int(pred == ev.lyra_label_set(rec["correct_answer"]))})
    elif task == "Lyra_dance":
        for r, rec in zip(resp, records):
            words = set(re.findall(r"[a-z]+", str(r).lower()))
            yes, no = "yes" in words, "no" in words
            answer = ev.normalise(rec["correct_answer"])
            ok = (yes and not no) if answer == "yes" else (no and not yes)
            out.append({"parsed": yes != no, "scorer_answer": "yes" if yes and not no else "no" if no and not yes else None,
                        "score": int(ok)})
    else:
        raise ValueError(f"no scorer view for task {task!r}")
    return out


def load_records(path) -> list[dict]:
    """A result file as evaluate.load_result_file reads it (a JSON list, else JSON lines), without its clean_response."""
    text = Path(path).read_text(encoding="utf-8")
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        data = [json.loads(line) for line in text.splitlines() if line.strip()]
    if not isinstance(data, list):
        raise ValueError(f"{path}: not a list of records")
    return data


def task_of(path) -> str:
    """The task, from the file name, as evaluate.py infers it."""
    return ev.infer_task_from_result_path(str(path))
