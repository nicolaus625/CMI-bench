"""Format-view output validity for exp-002, appendix A v3.1."""

from __future__ import annotations

import math
import re
import string
import unicodedata
from decimal import Decimal
from functools import cache

import numpy as np

from cmi_exp import ROOT
from cmi_exp.validity import scorer_parse as sp

ev = sp.ev

_EMO_OTHER_TASK = {"EMO_arousal": "valence", "EMO_valence": "arousal"}
_REFUSAL_FIRST = frozenset((*sp.TAGS, *sp.CAPTION, *_EMO_OTHER_TASK, *sp.BEAT, "DSing"))

_GENERAL_REFUSAL = re.compile(
    r"\b(sorry|apolog\w*|cannot|can't|can not|unable to|not able to|not possible|"
    r"i'm not sure|i am not sure|don't know|do not know|as an ai|no audio|can't hear|"
    r"cannot hear|not provided|is not available|without (the )?audio)\b",
    re.IGNORECASE,
)
_META_REFUSAL = re.compile(
    r"\b(cannot|can't|can not|unable to|not able to)\s+"
    r"(provide|transcribe|determine|identify|hear|access|analy[sz]e|listen|generate|give|tell)\b"
    r"|\b(is|are|was|were)\s+not\s+provided\b"
    r"|\bno audio\b|\bas an ai\b|\bi (don't|do not) have (access|the ability)\b"
    r"|\b(cannot|can't|can not|could not|couldn't)\s+be\s+"
    r"(determined|inferred|identified|provided|transcribed|detected|analy[sz]ed)\b"
    r"|\b(it is|it's|it was)?\s*(not possible|impossible)\s+to\s+"
    r"(provide|determine|identify|transcribe|tell|detect|analy[sz]e)\b"
    r"|\bno\s+(beats?|timestamps?|lyrics|audio|sound)\s+(in|detected|found|available|provided)\b",
    re.IGNORECASE,
)
_LYRICS_REFUSAL = re.compile(
    r"\b(cannot|can't|can not|unable to|not able to)\s+"
    r"(provide|transcribe|recogni[sz]e|identify|determine)\b.{0,40}\b(lyrics|words|song|audio)\b"
    r"|\blyrics\b.{0,30}\bnot\s+(provided|available)\b"
    r"|\b(impossible|not possible|unable|cannot|can't|can not)\b.{0,30}\btranscrib\w*"
    r"|\bwithout\s+(the\s+)?(lyrics|audio|text|transcript)\b",
    re.IGNORECASE,
)

_EXAMPLE = re.compile(r"Example \d+")
_CJK = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af]")
_ENGLISH_WORD = re.compile(r"[A-Za-z]+")
_KEY_NAME = {key.lower().replace(" ", ""): key for key in sp.KEY_CLASSES}
_KEY_MATCH = re.compile("|".join(sorted(_KEY_NAME, key=len, reverse=True)))
_ARTICLE_A_KEY = re.compile(
    r"\b([Ii]n|[Ii]s|[Hh]as|[Ww]ith|[Oo]f)\s+a\s+(major|minor)\s+"
    r"(key|scale|tonality|mode|feel|sound|chord)"
)
_EMO_ECHOES = tuple(re.compile(pattern, re.IGNORECASE) for pattern in (
    r"(on\s+)?(a\s+)?scale\s+(of|from)\s+1\s*(\([^)]*\)\s*)?(to|-|–)\s*9(\s*\([^)]*\))?",
    r"\bfrom\s+1\s*(\([^)]*\)\s*)?(to|-|–)\s*9\b(\s*\([^)]*\))?",
    r"\bbetween\s+1\s+and\s+9\b",
    r"\b1\s*(-|–|to)\s*9\b",
    r"out\s+of\s+9",
    r"/\s*9\b",
    r"\b\d+-point\s+scale",
    r"\d/\d\s+(time signature|beat)",
    r"Example\s+\d+",
))
_EMO_NUMBER = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?")
_BEAT_SPLIT = re.compile(r"[,;\s\[\]()]+")
_BEAT_TIME = re.compile(r"(?:(\d+):)?(\d+(?:\.\d+)?)(?:s+|sec|secs|seconds)?\.?")
_GUZHENG_TUPLE = re.compile(sp.GUZHENG_TUPLE)
_GUZHENG_DICT = re.compile(sp.GUZHENG_DICT)

# The other tag vocabularies are module attributes, but evaluate_data defines
# this one inline in its MTG_top50tags branch.
_MTG_TOP50 = (
    "alternative", "ambient", "atmospheric", "chillout", "classical", "dance", "downtempo",
    "easylistening", "electronic", "experimental", "folk", "funk", "hiphop", "house", "indie",
    "instrumentalpop", "jazz", "lounge", "metal", "newage", "orchestral", "pop", "popfolk",
    "poprock", "reggae", "rock", "soundtrack", "techno", "trance", "triphop", "world",
    "acousticguitar", "bass", "computer", "drummachine", "drums", "electricguitar",
    "electricpiano", "guitar", "keyboard", "piano", "strings", "synthesizer", "violin", "voice",
    "emotional", "energetic", "film", "happy", "relaxing",
)


@cache
def _tag_vocabulary(task: str):
    if task == "MTT":
        return tuple(np.load(ROOT / "data/MTT/tags.npy"))
    return {
        "MTG_genre": ev.genre_set,
        "MTG_instrument": ev.instrument_set,
        "MTG_emotion": ev.emotion_set,
        "MTG_top50tags": _MTG_TOP50,
    }[task]


def _label_candidates(task: str, records: list[dict]) -> tuple[tuple[str, ...], bool]:
    if task in sp.CLOSED or task == "Lyra_dance":
        golds = [ev._answer_str(record["correct_answer"]) for record in records]
        listed = {ev._label_key(label) for label in ev.listed_candidates(records[0].get("question"))}
        mismatch = bool(listed) and not {ev._label_key(gold) for gold in golds} <= listed
        if task == "Lyra_dance":
            return (), mismatch
        return tuple(ev.candidate_labels(records, golds).values()), mismatch

    if task in sp.LYRA_MULTI:
        labels = ev.candidate_labels(records, [])
        for record in records:
            for key in ev.lyra_label_set(record["correct_answer"]):
                labels.setdefault(key, key)
        if task == "Lyra_place":
            labels.pop("none", None)
        return tuple(labels.values()), False

    return (), False


def _format_text(response, flags: set[str]) -> str:
    if response is None or (isinstance(response, list) and not response):
        return ""
    if isinstance(response, list):
        flags.add("NON_STRING")
        response = response[0]
    if not isinstance(response, str):
        flags.add("NON_STRING")
        response = str(response)
    return ev.clean_response(response)


def _repetitive(words: list[str]) -> bool:
    # Track the union of the word positions covered by each repeated 5-gram.
    occurrences = {}
    for start in range(len(words) - 4):
        gram = tuple(words[start:start + 5])
        count, covered, last_end = occurrences.get(gram, (0, 0, 0))
        end = start + 5
        count += 1
        covered += end - max(start, last_end)
        if count >= 6 and 2 * covered >= len(words):
            return True
        occurrences[gram] = (count, covered, end)
    return False


def _add_text_flags(text: str, flags: set[str]) -> None:
    if _EXAMPLE.search(text):
        flags.add("ECHO_EXAMPLES")
    cjk_count = len(_CJK.findall(text))
    if cjk_count and 10 * cjk_count >= 3 * sum(not char.isspace() for char in text):
        flags.add("CJK_HEAVY")
    if _repetitive(text.split()):
        flags.add("REPETITION")


def _single_answer(candidates: set, gold):
    if not candidates:
        return "NO_ANSWER", None
    if len(candidates) > 1:
        return "MULTI_ANSWER", sorted(candidates)
    answer, = candidates
    return ("VALID_CORRECT" if answer == gold else "VALID_WRONG"), answer


def _pitch(text: str, gold):
    pitch = ev.extract_midi_pitch(text)
    if pitch is not None:
        gold_text = ev._answer_str(gold).strip()
        correct = gold_text.isdecimal() and pitch == int(gold_text)
        return ("VALID_CORRECT" if correct else "VALID_WRONG"), pitch

    # The scorer returns None for both an empty and an ambiguous candidate set.
    text = re.sub(r"Example \d", " ", text)
    text = re.sub(r"\b[A-Ga-g][#b♯♭]?-?\d+\b", " ", text)
    text = re.sub(r"\d+\.\d+", " ", text)
    pitches = {int(token) for token in re.findall(r"\d+", text) if int(token) <= 127}
    return _single_answer(pitches, None)


def _keys(text: str) -> set[str]:
    return {_KEY_NAME[match.group()] for match in _KEY_MATCH.finditer(sp.key_text(text))}


def _key(text: str, gold, flags: set[str]):
    if _ARTICLE_A_KEY.search(text):
        flags.add("ARTICLE_A_KEY")
    keys = _keys(text)
    gold_keys = _keys(ev._answer_str(gold))
    return _single_answer(keys, next(iter(gold_keys)) if len(gold_keys) == 1 else None)


def _emo(text: str, flags: set[str]):
    for pattern in _EMO_ECHOES:
        text = pattern.sub(" ", text)

    tokens = _EMO_NUMBER.findall(text)
    if any(token.startswith("-") for token in tokens):
        flags.add("NEGATIVE_NUMBER")
    values = {Decimal(token) for token in tokens}
    in_range = {value for value in values if 1 <= value <= 9}
    if values != in_range:
        flags.add("OUT_OF_RANGE")
    if not in_range:
        return "NO_ANSWER", None

    ratings = [float(value) for value in sorted(in_range)]
    if len(ratings) > 1:
        return "MULTI_ANSWER", ratings
    return "VALID", ratings[0]


def _without_punctuation(text: str) -> str:
    return "".join(char for char in text if char not in string.punctuation
                   and not unicodedata.category(char).startswith("P"))


def _clip_duration(record: dict) -> float:
    try:
        duration = float(record["audio_end"]) - float(record["audio_start"])
    except (KeyError, TypeError, ValueError, OverflowError):
        return 30.0
    return duration if math.isfinite(duration) and duration > 0 else 30.0


def _beat(text: str, record: dict, flags: set[str]):
    parts = _BEAT_SPLIT.split(text)
    last_tempo = -4
    end = _clip_duration(record) + 1
    events = []
    for i, part in enumerate(parts):
        if _without_punctuation(part.lower()) == "tempo":
            last_tempo = i
        match = _BEAT_TIME.fullmatch(part)
        if not match:
            continue
        next_is_bpm = i + 1 < len(parts) and parts[i + 1].lower().startswith("bpm")
        if next_is_bpm or i - last_tempo <= 3:
            flags.add("TEMPO_NUMBER")
            continue
        minutes, seconds = match.groups()
        try:
            time = 60 * int(minutes or 0) + float(seconds)
        except (ValueError, OverflowError):
            flags.add("OUT_OF_RANGE")
            continue
        if 0 <= time <= end:
            events.append(time)
        else:
            flags.add("OUT_OF_RANGE")

    if not events:
        return "NO_ANSWER", None
    if any(left > right for left, right in zip(events, events[1:])):
        flags.add("NON_MONOTONIC")
    if len(events) == 1:
        flags.add("FEW_EVENTS")
    return "VALID", events


def _json_number(value: float) -> float | None:
    return float(value) if math.isfinite(value) else None


def _melody(text: str):
    try:
        times, frequencies = ev.process_midi_sequence(text)
    except Exception:
        return "NO_ANSWER", None
    if times is None:
        return "NO_ANSWER", None
    return "VALID", [[_json_number(time), _json_number(freq)] for time, freq in zip(times, frequencies)]


def _guzheng(text: str, flags: set[str]):
    matches = [(start, end, label.strip()) for start, end, label in _GUZHENG_TUPLE.findall(text)]
    if not matches:
        matches = _GUZHENG_DICT.findall(text)
    if not matches and ev.normalise(text) == "notech":
        flags.add("EXPLICIT_NONE")
        return "VALID", "notech"

    qualified = []
    for start, end, name in matches:
        label = ev.normalise(name)
        if label != "notech" and label not in ev.CLASSES:
            flags.add("UNKNOWN_LABEL")
        elif label != "notech" and Decimal(end) <= Decimal(start):
            flags.add("TIME_REVERSED")
        else:
            qualified.append([_json_number(float(start)), _json_number(float(end)), label])

    if not qualified:
        return "NO_ANSWER", None
    if all(label == "notech" for _, _, label in qualified):
        flags.add("EXPLICIT_NONE")
    return "VALID", qualified


def _structure(text: str, flags: set[str]):
    try:
        segments = ev.parse_song_structure_segments(text)
    except Exception:
        return "NO_ANSWER", None

    labels = {label for _, _, label in segments}
    if "unknown" in labels:
        flags.add("UNKNOWN_LABEL")
    if not labels - {"unknown"}:
        return "NO_ANSWER", None
    return "VALID", [[_json_number(start), _json_number(end), label] for start, end, label in segments]


def _open_text(task: str, text: str, flags: set[str]):
    words = _ENGLISH_WORD.findall(text.replace("<s>", " ").replace("</s>", " "))
    if not words:
        return "NO_ANSWER", None
    if task in sp.TAGS and not ev.matched_labels(text, _tag_vocabulary(task)):
        flags.add("OOV_TAG")
    if task in sp.CAPTION and len(words) < 3:
        flags.add("SHORT_TEXT")
    return "VALID", text


def _parse_format(task: str, text: str, record: dict, labels: tuple[str, ...], flags: set[str]):
    if task in sp.CLOSED:
        found = {ev._label_key(label) for label in ev.matched_labels(text, labels)}
        return _single_answer(found, ev._label_key(ev._answer_str(record["correct_answer"])))
    if task == "Nsynth_pitch":
        return _pitch(text, record["correct_answer"])
    if task == "GS_key":
        return _key(text, record["correct_answer"], flags)
    if task in _EMO_OTHER_TASK:
        return _emo(text, flags)
    if task in sp.BEAT:
        return _beat(text, record, flags)
    if task == "MedleyDB":
        return _melody(text)
    if task == "Guzheng_Tech":
        return _guzheng(text, flags)
    if task == "SongFormBench":
        return _structure(text, flags)
    if task in sp.LYRA_MULTI:
        found = {ev._label_key(label) for label in ev.matched_labels(text, labels)}
        if found:
            return "VALID", sorted(found)
        if task == "Lyra_place" and "".join(_without_punctuation(text.lower()).split()) == "none":
            flags.add("EXPLICIT_NONE")
            return "VALID", "none"
        return "NO_ANSWER", None
    if task == "Lyra_dance":
        found = set(re.findall(r"[a-z]+", text.lower())) & {"yes", "no"}
        return _single_answer(found, ev.normalise(record["correct_answer"]))
    if task in sp.TAGS or task in sp.CAPTION or task == "DSing":
        return _open_text(task, text, flags)
    raise ValueError(f"no format view for task {task!r}")


def _classify_record(task: str, record: dict, labels: tuple[str, ...], mismatch: bool) -> dict:
    flags = set()
    if record.get("finish_reason") == "length":
        flags.add("TRUNCATED")
    if mismatch:
        flags.add("INSTRUCTION_MISMATCH")
    other_task = _EMO_OTHER_TASK.get(task)
    if other_task and re.search(other_task, str(record.get("question", "")), re.IGNORECASE):
        flags.add("TASK_MISMATCH")

    text = _format_text(record.get("response"), flags)
    if not text:
        return {"primary": "EMPTY", "flags": sorted(flags), "answer": None}

    _add_text_flags(text, flags)
    priority_refusal = _LYRICS_REFUSAL if task == "DSing" else _META_REFUSAL
    if task in _REFUSAL_FIRST and priority_refusal.search(text):
        if sp.scorer_view(task, [record])[0]["parsed"]:
            flags.add("REFUSAL_WITH_PARSE")
        return {"primary": "REFUSAL", "flags": sorted(flags), "answer": None}

    primary, answer = _parse_format(task, text, record, labels, flags)
    if (primary == "NO_ANSWER" and task not in _REFUSAL_FIRST
            and (_GENERAL_REFUSAL.search(text) or _META_REFUSAL.search(text))):
        primary = "REFUSAL"
    if (primary == "MULTI_ANSWER" and (task == "GS_key" or task in _EMO_OTHER_TASK)
            and sp.scorer_view(task, [record])[0]["parsed"]):
        flags.add("SCORER_TOOK_FIRST")
    return {"primary": primary, "flags": sorted(flags), "answer": answer}


def classify(task: str, records: list[dict]) -> list[dict]:
    """Return one primary class, sorted flag list, and format answer per input row."""
    if not records:
        return []
    labels, mismatch = _label_candidates(task, records)
    return [_classify_record(task, record, labels, mismatch) for record in records]
