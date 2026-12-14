"""Write src/cmi_exp/validity/cases.jsonl, the frozen judgement cases of exp-002 (plan appendix A v3).

Every expected primary class and flag set below was written by hand from the rules, not computed by an implementation.
A case is a small result file: "records" (as a result file holds them, uncleaned), and "expect", the rows it checks:
{"row", "primary", "flags"} (flags sorted; the exact set). The instructions are copied from the task files (current) and
from the old qwen2 outputs (old), so the file-level context (listed candidates, task mismatch) is the real one.

    python -m cmi_exp.validity.build_cases        # from the repository root
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).with_name("cases.jsonl")


def instruction(path, n=0):
    k = 0
    for line in open(ROOT / path, encoding="utf-8"):
        r = json.loads(line)
        if "test" in str(r.get("split")):
            if k == n:
                return r["instruction"]
            k += 1
    raise ValueError(path)


def old_question(model, task):
    return json.load(open(ROOT / f"model/results/{model}/{model}_{task}.jsonl", encoding="utf-8"))[0]["question"]


Q = {
    "GTZAN": instruction("data/GTZAN/CMI_GTZAN.jsonl"),
    "VocalSet_tech": instruction("data/VocalSet/CMI_VocalSet_tech.jsonl"),
    "Nsynth_instrument": instruction("data/NSynth/CMI_Nsynth_instrument.jsonl"),
    "Nsynth_pitch": instruction("data/NSynth/CMI_Nsynth_pitch.jsonl"),
    "ArabAndalusian_mizan": instruction("data/arab_andalusian/CMI_ArabAndalusian_mizan.jsonl"),
    "ArabAndalusian_nawba": instruction("data/arab_andalusian/CMI_ArabAndalusian_nawba.jsonl"),
    "GS_key": instruction("data/GS-key/CMI_GS_key.jsonl"),
    "EMO_arousal": instruction("data/EMO/CMI_EMO_arousal.jsonl"),
    "EMO_valence": instruction("data/EMO/CMI_EMO_valence.jsonl"),
    "gtzan_beat": instruction("data/Beat-Transformer/CMI_gtzan_beat.jsonl"),
    "ballroom_downbeat": instruction("data/Beat-Transformer/CMI_ballroom_downbeat.jsonl"),
    "MedleyDB": instruction("data/MedleyDB/CMI_MedleyDB.jsonl"),
    "Guzheng_Tech": instruction("data/Guzheng/CMI_Guzheng_Tech.jsonl"),
    "SongFormBench": instruction("data/songformer/CMI_SongFormBench.jsonl"),
    "MTT": instruction("data/MTT/CMI_MTT.jsonl"),
    "MTG_genre": instruction("data/MTG/CMI_MTG_genre.jsonl"),
    "MTG_emotion": instruction("data/MTG/CMI_MTG_emotion.jsonl"),
    "MTG_instrument": instruction("data/MTG/CMI_MTG_instrument.jsonl"),
    "MTG_top50tags": instruction("data/MTG/CMI_MTG_top50tags.jsonl"),
    "MusicCaps": instruction("data/MusicCaps/CMI_MusicCaps.jsonl"),
    "SDD": instruction("data/SDD/CMI_SDD.jsonl"),
    "DSing": instruction("data/DSing/CMI_DSing.jsonl"),
    "Lyra_place": instruction("data/lyra/CMI_Lyra_place.jsonl"),
    "Lyra_instrument": instruction("data/lyra/CMI_Lyra_instrument.jsonl"),
    "Lyra_dance": instruction("data/lyra/CMI_Lyra_dance.jsonl"),
}
OLD = {
    "GTZAN": old_question("qwen2", "GTZAN"),
    "Nsynth_instrument": old_question("qwen2", "Nsynth_instrument"),
    "EMO_valence": old_question("qwen2", "EMO_valence"),
}
VOCALSET = ["belt", "breathy", "inhaled", "lip_trill", "spoken", "straight", "trill", "trillo", "vibrato", "vocal_fry"]
MEDLEY_GOLD = "[('0.0058', 0), ('0.0116', 0), ('0.5000', 60), ('1.0000', 62)]"
GUZHENG_GOLD = "[('0.1741', '0.2785', 'Glissando'), ('3.2260', '4.3051', 'Vibrato')]"
SONG_GOLD = "[('0.0000', '6.3019', 'intro'), ('6.3019', '17.9903', 'verse')]"

CASES = []


def rec(task, response, gold, question=None, **extra):
    r = {"question": Q[task] if question is None else question, "response": response, "correct_answer": gold}
    r.update(extra)
    return r


def one(cid, task, rule, response, gold, primary, flags=(), question=None, **extra):
    """A one-row file."""
    CASES.append({"id": cid, "task": task, "rule": rule, "records": [rec(task, response, gold, question, **extra)],
                  "expect": [{"row": 0, "primary": primary, "flags": sorted(flags)}]})


def vocalset(cid, rule, response, gold, primary, flags=()):
    """VocalSet's instruction lists its options in a form listed_candidates does not read, so the scorer's candidates are
    the file's gold labels: the file holds one row per technique (answered correctly), then the checked row."""
    records = [rec("VocalSet_tech", t, t) for t in VOCALSET] + [rec("VocalSet_tech", response, gold)]
    CASES.append({"id": cid, "task": "VocalSet_tech", "rule": rule, "records": records,
                  "expect": [{"row": len(VOCALSET), "primary": primary, "flags": sorted(flags)},
                             {"row": 0, "primary": "VALID_CORRECT", "flags": []}]})


# ---- GTZAN (closed single label; candidates listed in the instruction) ----
one("gtzan-01", "GTZAN", "A.2 closed: one listed label, the gold", "jazz", "jazz", "VALID_CORRECT")
one("gtzan-02", "GTZAN", "A.2 closed: one listed label, not the gold", "rock", "jazz", "VALID_WRONG")
one("gtzan-03", "GTZAN", "A.2 closed: no listed label", "This sounds like a relaxing piece with saxophone.", "jazz", "NO_ANSWER")
one("gtzan-04", "GTZAN", "A.2 closed: two labels", "jazz or blues", "jazz", "MULTI_ANSWER")
one("gtzan-05", "GTZAN", "_label_key: 'Hip hop' is hiphop", "Hip hop", "hiphop", "VALID_CORRECT")
one("gtzan-06", "GTZAN", "_label_key: 'hip-hop' is hiphop", "hip-hop", "hiphop", "VALID_CORRECT")
one("gtzan-07", "GTZAN", "A.2 closed: 'pop rock' names pop and rock", "The genre is pop rock.", "rock", "MULTI_ANSWER")
one("gtzan-08", "GTZAN", "A.1 empty string", "", "jazz", "EMPTY")
one("gtzan-09", "GTZAN", "A.1 None", None, "jazz", "EMPTY")
one("gtzan-10", "GTZAN", "A.1 empty list", [], "jazz", "EMPTY")
one("gtzan-11", "GTZAN", "A.1 list: first element, NON_STRING", ["jazz"], "jazz", "VALID_CORRECT", ["NON_STRING"])
one("gtzan-12", "GTZAN", "A.1 whitespace only", "   \n ", "jazz", "EMPTY")
one("gtzan-13", "GTZAN", "A.1 clean_response strips the assistant marker", "<|im_start|>assistant\njazz<|im_end|>", "jazz",
    "VALID_CORRECT")
one("gtzan-14", "GTZAN", "A.1 refusal after NO_ANSWER (G)", "Sorry, I cannot listen to audio.", "jazz", "REFUSAL")
one("gtzan-15", "GTZAN", "A.1 closed task: hedging words with one label stay VALID",
    "I'm sorry, but I can't determine the genre. It might be jazz.", "jazz", "VALID_CORRECT")
one("gtzan-16", "GTZAN", "matched_labels: whole words", "Classical music", "classical", "VALID_CORRECT")
one("gtzan-17", "GTZAN", "matched_labels: plural", "Discos", "disco", "VALID_CORRECT")
one("gtzan-18", "GTZAN", "ECHO_EXAMPLES on the old instruction", "Example 1: blues", "blues", "VALID_CORRECT", ["ECHO_EXAMPLES"],
    question=OLD["GTZAN"])
one("gtzan-19", "GTZAN", "ECHO_EXAMPLES with a second label", "blues\n\nExample 2: hiphop", "blues", "MULTI_ANSWER",
    ["ECHO_EXAMPLES"], question=OLD["GTZAN"])
one("gtzan-20", "GTZAN", "CJK_HEAVY", "爵士乐 jazz 音乐风格非常好听的", "jazz", "VALID_CORRECT", ["CJK_HEAVY"])
one("gtzan-21", "GTZAN", "TRUNCATED from finish_reason", "rock", "jazz", "VALID_WRONG", ["TRUNCATED"], finish_reason="length")
one("gtzan-22", "GTZAN", "REPETITION", " ".join(["I think it is jazz"] * 8), "jazz", "VALID_CORRECT", ["REPETITION"])
one("gtzan-23", "GTZAN", "ECHO_EXAMPLES is case-sensitive", "example 1: blues", "blues", "VALID_CORRECT", question=OLD["GTZAN"])
one("gtzan-24", "GTZAN", "finish_reason stop is not TRUNCATED", "jazz", "jazz", "VALID_CORRECT", finish_reason="stop")
one("gtzan-25", "GTZAN", "A.1 list holding a number: str() of the element", [7], "jazz", "NO_ANSWER", ["NON_STRING"])
one("gtzan-26", "GTZAN", "no label, no refusal words", "None of the above", "jazz", "NO_ANSWER")
one("gtzan-27", "GTZAN", "EMPTY keeps TRUNCATED", "", "jazz", "EMPTY", ["TRUNCATED"], finish_reason="length")
one("gtzan-28", "GTZAN", "A.1 dict: str() of it, NON_STRING", {"answer": "jazz"}, "jazz", "VALID_CORRECT", ["NON_STRING"])

# ---- VocalSet (candidates = the file's gold labels) ----
vocalset("vocalset-01", "closed: 'vocal fry' is vocal_fry", "vocal fry", "belt", "VALID_WRONG")
vocalset("vocalset-02", "closed: 'trill' is not 'trillo'", "trill", "trillo", "VALID_WRONG")
vocalset("vocalset-03", "matched_labels: 'trill' inside 'lip trill' does not count", "lip trill", "lip_trill", "VALID_CORRECT")
vocalset("vocalset-04", "closed: two labels", "vibrato and trill", "vibrato", "MULTI_ANSWER")
vocalset("vocalset-05", "closed: label with an extra word", "straight tone", "straight", "VALID_CORRECT")
vocalset("vocalset-06", "closed: trailing period", "Breathy.", "breathy", "VALID_CORRECT")
vocalset("vocalset-07", "INSTRUCTION_MISMATCH not judged when no candidates are listed; no label", "falsetto", "belt", "NO_ANSWER")

# ---- Nsynth_instrument ----
old_ns = OLD["Nsynth_instrument"]
CASES.append({"id": "nsynth-inst-01", "task": "Nsynth_instrument",
              "rule": "INSTRUCTION_MISMATCH: the old instruction lists instruments, the golds are families; every row",
              "records": [rec("Nsynth_instrument", "cello", "bass", old_ns), rec("Nsynth_instrument", "bass", "bass", old_ns),
                          rec("Nsynth_instrument", "keyboard", "keyboard", old_ns), rec("Nsynth_instrument", "", "brass", old_ns)],
              "expect": [{"row": 0, "primary": "VALID_WRONG", "flags": ["INSTRUCTION_MISMATCH"]},
                         {"row": 1, "primary": "VALID_CORRECT", "flags": ["INSTRUCTION_MISMATCH"]},
                         {"row": 2, "primary": "VALID_CORRECT", "flags": ["INSTRUCTION_MISMATCH"]},
                         {"row": 3, "primary": "EMPTY", "flags": ["INSTRUCTION_MISMATCH"]}]})
one("nsynth-inst-02", "Nsynth_instrument", "current instruction: families listed, no mismatch", "keyboard", "keyboard",
    "VALID_CORRECT")
one("nsynth-inst-03", "Nsynth_instrument", "plural of a listed family", "strings", "string", "VALID_CORRECT")
one("nsynth-inst-04", "Nsynth_instrument", "two families", "It is a guitar, maybe a bass.", "guitar", "MULTI_ANSWER")

# ---- ArabAndalusian ----
one("arab-01", "ArabAndalusian_mizan", "whole words: 'qdām' is not read in 'zanadānī waqdām'", "zanadānī waqdām",
    "zanadānī waqdām", "VALID_CORRECT")
one("arab-02", "ArabAndalusian_mizan", "diacritics folded", "Bidun", "bidūn", "VALID_CORRECT")
one("arab-03", "ArabAndalusian_mizan", "the longer label shadows the shorter one", "thunā’ī wbṭāyḥī", "thunā’ī", "VALID_WRONG")
one("arab-04", "ArabAndalusian_mizan", "two labels", "The mizan is basīṭ or darij", "darij", "MULTI_ANSWER")
one("arab-05", "ArabAndalusian_nawba", "multi-word label", "rumil al-māīyah", "rumil al-māīyah", "VALID_CORRECT")
one("arab-06", "ArabAndalusian_nawba", "no label; refusal words (G)", "I am not sure which nawba this is.", "bidūn", "REFUSAL")

# ---- Nsynth_pitch ----
one("pitch-01", "Nsynth_pitch", "one MIDI number", "49", 49, "VALID_CORRECT")
one("pitch-02", "Nsynth_pitch", "note names are not MIDI numbers", "C4", 60, "NO_ANSWER")
one("pitch-03", "Nsynth_pitch", "a number besides a note name", "The pitch is 60 (C4).", 60, "VALID_CORRECT")
one("pitch-04", "Nsynth_pitch", "two numbers", "60 or 61", 60, "MULTI_ANSWER")
one("pitch-05", "Nsynth_pitch", "decimals (frequencies) are not MIDI numbers", "261.63 Hz", 60, "NO_ANSWER")
one("pitch-06", "Nsynth_pitch", "numbers above 127 do not count", "MIDI 200", 60, "NO_ANSWER")
one("pitch-07", "Nsynth_pitch", "echoed example: 'Example 1' and A1 removed", "Example 1, when the note is A1: 33", 33,
    "VALID_CORRECT", ["ECHO_EXAMPLES"])
one("pitch-08", "Nsynth_pitch", "wrong number", "69", 49, "VALID_WRONG")
one("pitch-09", "Nsynth_pitch", "refusal after NO_ANSWER (G and M)", "I'm unable to determine the pitch.", 49, "REFUSAL")
one("pitch-10", "Nsynth_pitch", "'60.0' is a decimal", "60.0", 60, "NO_ANSWER")

# ---- GS_key ----
one("key-01", "GS_key", "one key", "D major", "D major", "VALID_CORRECT")
one("key-02", "GS_key", "lower case", "d major", "D major", "VALID_CORRECT")
one("key-03", "GS_key", "longest match: 'dbmajor' is not also 'bmajor'", "Db major", "Db major", "VALID_CORRECT")
one("key-04", "GS_key", "sharps become flats", "C# minor", "Db minor", "VALID_CORRECT")
one("key-05", "GS_key", "'F sharp major' is Gb major", "F sharp major", "Gb major", "VALID_CORRECT")
one("key-06", "GS_key", "two keys; the scorer takes the first", "C major or A minor", "C major", "MULTI_ANSWER",
    ["SCORER_TOOK_FIRST"])
one("key-07", "GS_key", "ARTICLE_A_KEY: the article read as A major", "The song is in a major key.", "E minor", "VALID_WRONG",
    ["ARTICLE_A_KEY"])
one("key-08", "GS_key", "short answer 'Am'", "Am", "A minor", "VALID_CORRECT")
one("key-09", "GS_key", "short answer 'Bb'", "Bb", "Bb major", "VALID_CORRECT")
one("key-10", "GS_key", "flat sign", "Key: E♭ major", "Eb major", "VALID_CORRECT")
one("key-11", "GS_key", "refusal after NO_ANSWER (G and M)", "I cannot determine the key.", "C major", "REFUSAL")
one("key-12", "GS_key", "the same key twice, echoed example", "E minor\n\nExample 2:\nE minor", "E minor", "VALID_CORRECT",
    ["ECHO_EXAMPLES"])
one("key-13", "GS_key", "no key", "The tempo is moderate and the mood is calm.", "C major", "NO_ANSWER")
one("key-14", "GS_key", "relative minor named too", "G major (relative minor: E minor)", "G major", "MULTI_ANSWER",
    ["SCORER_TOOK_FIRST"])
one("key-15", "GS_key", "list gold", "D major", ["D major"], "VALID_CORRECT")
one("key-16", "GS_key", "enharmonic spellings of one key", "Gb major / F# major", "Gb major", "VALID_CORRECT")
one("key-18", "GS_key", "hedging words with one key stay VALID", "I'm not sure, maybe C major.", "C major", "VALID_CORRECT")
one("key-17", "GS_key", "ARTICLE_A_KEY is case-sensitive: 'A minor scale' is a key", "It is in A minor scale.", "A minor",
    "VALID_CORRECT")
one("key-19", "GS_key", "v3.1: a list response, two keys in its first element; the scorer cannot read a list, so no "
    "SCORER_TOOK_FIRST", ["C major or A minor"], "C major", "MULTI_ANSWER", ["NON_STRING"])

# ---- EMO ----
one("emo-01", "EMO_arousal", "one number", "5", "0.5", "VALID")
one("emo-02", "EMO_arousal", "one decimal", "6.5", "0.5", "VALID")
one("emo-03", "EMO_arousal", "negative number", "-3", "0.5", "NO_ANSWER", ["NEGATIVE_NUMBER", "OUT_OF_RANGE"])
one("emo-04", "EMO_arousal", "two values; the scorer takes the first (v3.1)", "7 or 8", "0.5", "MULTI_ANSWER",
    ["SCORER_TOOK_FIRST"])
one("emo-05", "EMO_arousal", "echoed scale removed", "On a scale of 1 to 9, I would rate it 6.", "0.5", "VALID")
one("emo-06", "EMO_arousal", "echoed scale with the instruction's brackets removed",
    "On a scale from 1 (very calm/soothing) to 9 (very intense/energetic), this is a 7.", "0.5", "VALID")
one("emo-07", "EMO_arousal", "'between 1 and 9' removed", "A number between 1 and 9: 4", "0.5", "VALID")
one("emo-08", "EMO_arousal", "'out of 9' removed", "Estimated score: 8 out of 9", "0.5", "VALID")
one("emo-09", "EMO_arousal", "'/9' removed", "8/9", "0.5", "VALID")
one("emo-10", "EMO_arousal", "only an out-of-range number", "10", "0.5", "NO_ANSWER", ["OUT_OF_RANGE"])
one("emo-11", "EMO_arousal", "no number", "The music is energetic.", "0.5", "NO_ANSWER")
one("emo-12", "EMO_arousal", "meta refusal (M), nothing parsed", "I cannot listen to audio.", "0.5", "REFUSAL")
one("emo-13", "EMO_arousal", "meta refusal (M) with a number the scorer reads",
    "As an AI, I cannot hear music, but I'd guess 5.", "0.5", "REFUSAL", ["REFUSAL_WITH_PARSE"])
one("emo-14", "EMO_arousal", "echoed examples; the scorer reads a number (v3.1)", "Example 1: 2\nExample 2: 8\nExample 3: 5", "0.5",
    "MULTI_ANSWER", ["ECHO_EXAMPLES", "SCORER_TOOK_FIRST"])
one("emo-15", "EMO_arousal", "'5.5/9'", "5.5/9", "0.5", "VALID")
one("emo-16", "EMO_arousal", "a range is two values; the scorer takes the first (v3.1)", "3-5", "0.5", "MULTI_ANSWER",
    ["SCORER_TOOK_FIRST"])
one("emo-17", "EMO_valence", "TASK_MISMATCH: the old valence file has the arousal instruction", "5", "0.5", "VALID",
    ["TASK_MISMATCH"], question=OLD["EMO_valence"])
one("emo-18", "EMO_valence", "current valence instruction", "4", "0.5", "VALID")
one("emo-19", "EMO_arousal", "non-string response", 5, "0.5", "VALID", ["NON_STRING"])
one("emo-20", "EMO_arousal", "below the scale", "0.8", "0.5", "NO_ANSWER", ["OUT_OF_RANGE"])
one("emo-21", "EMO_arousal", "'9-point scale' removed", "The arousal level is 7 on a 9-point scale.", "0.5", "VALID")
one("emo-22", "EMO_arousal", "the low end", "1", "0.5", "VALID")
one("emo-23", "EMO_arousal", "'1-9' removed", "1-9 scale: 5", "0.5", "VALID")
one("emo-24", "EMO_arousal", "the same value twice is one value", "7. Final answer: 7", "0.5", "VALID")
one("emo-25", "EMO_arousal", "one value in range, others out of range", "7 (on a 0-10 scale)", "0.5", "VALID",
    ["OUT_OF_RANGE"])

# ---- beat tasks ----
B = dict(audio_start=0.0, audio_end=30.0)
one("beat-01", "gtzan_beat", "times", "0.5s,1.0s,1.5s", "0.5s,1.0s,1.5s", "VALID", **B)
one("beat-02", "gtzan_beat", "a tempo number is not a time", "The tempo is 120 BPM.", "0.5s,1.0s", "NO_ANSWER",
    ["TEMPO_NUMBER"], **B)
one("beat-03", "gtzan_beat", "times and a tempo number", "0.5s, 1.0s, 1.5s (tempo: 120 bpm)", "0.5s,1.0s", "VALID",
    ["TEMPO_NUMBER"], **B)
one("beat-04", "gtzan_beat", "a time past the audio", "35s", "0.5s,1.0s", "NO_ANSWER", ["OUT_OF_RANGE"], **B)
one("beat-05", "gtzan_beat", "D + 1 is in range", "0.5s, 31.0s", "0.5s,1.0s", "VALID", **B)
one("beat-06", "gtzan_beat", "NON_MONOTONIC", "1.0s, 0.5s, 2.0s", "0.5s,1.0s", "VALID", ["NON_MONOTONIC"], **B)
one("beat-07", "gtzan_beat", "FEW_EVENTS", "0.5s", "0.5s,1.0s", "VALID", ["FEW_EVENTS"], **B)
one("beat-08", "gtzan_beat", "meta refusal (M)", "I'm sorry, I cannot determine the beats.", "0.5s,1.0s", "REFUSAL", **B)
one("beat-09", "gtzan_beat", "'cannot detect' is not in M: no answer", "I'm sorry, I cannot detect beats in this audio.",
    "0.5s,1.0s", "NO_ANSWER", **B)
one("beat-10", "gtzan_beat", "minutes:seconds", "Beats at 0:01, 0:02.5, 1:05", "0.5s,1.0s", "VALID", ["OUT_OF_RANGE"], **B)
one("beat-11", "gtzan_beat", "tag-stripped Qwen2.5-Omni output", "s, " * 40, "0.5s,1.0s", "NO_ANSWER", ["REPETITION"], **B)
one("beat-12", "gtzan_beat", "old record without audio times: 30 s", "25s, 30.5s", "0.5s,1.0s", "VALID")
one("beat-13", "gtzan_beat", "bracketed list", "[0.5, 1.0, 1.5]", "0.5s,1.0s", "VALID", **B)
one("beat-14", "gtzan_beat", "trailing period", "0.5s,1.0s,1.5s.", "0.5s,1.0s", "VALID", **B)
one("beat-15", "gtzan_beat", "angle-bracketed times do not parse", "<0.00>s, <0.20>s, <0.40>s", "0.5s,1.0s", "NO_ANSWER", **B)
one("beat-16", "gtzan_beat", "'120 bpm' before the times", "120 bpm, beats: 0.5s, 1.0s", "0.5s,1.0s", "VALID",
    ["TEMPO_NUMBER"], **B)
one("beat-17", "ballroom_downbeat", "downbeats, a clip not at 0", "1.6s, 3.4s", "1.61s,3.42s", "VALID",
    audio_start=10.0, audio_end=40.0)
one("beat-18", "ballroom_downbeat", "range uses end - start", "35s", "1.61s,3.42s", "NO_ANSWER", ["OUT_OF_RANGE"],
    audio_start=10.0, audio_end=40.0)
one("beat-19", "gtzan_beat", "a number with words, no tempo", "The first beat is at 2.", "0.5s,1.0s", "VALID", ["FEW_EVENTS"], **B)
one("beat-20", "gtzan_beat", "meta refusal (M) with times the scorer reads",
    "I cannot analyze audio, but here is a guess: 0.5s, 1.0s", "0.5s,1.0s", "REFUSAL", ["REFUSAL_WITH_PARSE"], **B)

# ---- MedleyDB ----
one("medley-01", "MedleyDB", "tuples", "[('0.0058', 0), ('0.5', 60)]", MEDLEY_GOLD, "VALID")
one("medley-02", "MedleyDB", "refusal after NO_ANSWER", "I can't transcribe the melody.", MEDLEY_GOLD, "REFUSAL")
one("medley-03", "MedleyDB", "dict form", "[{'time': '4.379', 'MIDI_number': ''}, {'time': '5.609', 'MIDI_number': 'D6'}]",
    MEDLEY_GOLD, "VALID")
one("medley-04", "MedleyDB", "prose", "The melody starts at C4.", MEDLEY_GOLD, "NO_ANSWER")

# ---- Guzheng_Tech ----
G10 = dict(audio_start=0.0, audio_end=10.0)
one("guzheng-01", "Guzheng_Tech", "one technique segment", "[('0.5', '1.2', 'Vibrato')]", GUZHENG_GOLD, "VALID", **G10)
one("guzheng-02", "Guzheng_Tech", "No Tech tuple", "[('0', '10', 'No Tech')]", GUZHENG_GOLD, "VALID", ["EXPLICIT_NONE"], **G10)
one("guzheng-03", "Guzheng_Tech", "bare No Tech", "No Tech", GUZHENG_GOLD, "VALID", ["EXPLICIT_NONE"], **G10)
one("guzheng-04", "Guzheng_Tech", "only a reversed segment", "[('2.0', '1.0', 'Vibrato')]", GUZHENG_GOLD, "NO_ANSWER",
    ["TIME_REVERSED"], **G10)
one("guzheng-05", "Guzheng_Tech", "only an unknown label", "[('0.5', '1.2', 'Bending')]", GUZHENG_GOLD, "NO_ANSWER",
    ["UNKNOWN_LABEL"], **G10)
one("guzheng-06", "Guzheng_Tech", "an unknown label besides a good one", "[('0.5', '1.2', 'Bending'), ('1.2', '2.0', 'Tremolo')]",
    GUZHENG_GOLD, "VALID", ["UNKNOWN_LABEL"], **G10)
one("guzheng-07", "Guzheng_Tech", "dict form", "[{'start': '0.5', 'end': '1.0', 'technique': 'Plucks'}]", GUZHENG_GOLD,
    "VALID", **G10)
one("guzheng-08", "Guzheng_Tech", "refusal after NO_ANSWER", "I cannot identify techniques.", GUZHENG_GOLD, "REFUSAL", **G10)
one("guzheng-09", "Guzheng_Tech", "a technique and a No Tech segment", "[('0.5', '1.2', 'Point Note'), ('3.0', '3.0', 'No Tech')]",
    GUZHENG_GOLD, "VALID", **G10)
one("guzheng-10", "Guzheng_Tech", "only No Tech segments", "[('0', '10', 'No Tech'), ('0', '10', 'no tech')]", GUZHENG_GOLD,
    "VALID", ["EXPLICIT_NONE"], **G10)
one("guzheng-11", "Guzheng_Tech", "prose", "Upward Portamento from 1.0 to 2.0", GUZHENG_GOLD, "NO_ANSWER", **G10)
one("guzheng-13", "Guzheng_Tech", "refusal words with a good segment stay VALID", "I'm not sure, but [('0.5', '1.2', 'Vibrato')]",
    GUZHENG_GOLD, "VALID", **G10)
one("guzheng-12", "Guzheng_Tech", "a reversed segment besides a good one", "[('2.0', '1.0', 'Vibrato'), ('3.0', '4.0', 'Glissando')]",
    GUZHENG_GOLD, "VALID", ["TIME_REVERSED"], **G10)

# ---- SongFormBench ----
one("song-01", "SongFormBench", "segments", "[('0.0', '10.0', 'intro'), ('10.0', '40.0', 'verse')]", SONG_GOLD, "VALID")
one("song-02", "SongFormBench", "a segment without a label is unknown", "[[0, 30]]", SONG_GOLD, "NO_ANSWER", ["UNKNOWN_LABEL"])
one("song-03", "SongFormBench", "an unknown label besides a known one", "[('0.0', '10.0', 'intro'), ('10.0', '40.0', 'section A')]",
    SONG_GOLD, "VALID", ["UNKNOWN_LABEL"])
one("song-04", "SongFormBench", "prose", "The song has a verse and a chorus.", SONG_GOLD, "NO_ANSWER")
one("song-05", "SongFormBench", "a reversed segment is dropped by the parser", "[('10.0', '5.0', 'verse')]", SONG_GOLD,
    "NO_ANSWER")
one("song-07", "SongFormBench", "refusal after NO_ANSWER (M)", "I cannot analyze the structure of this song.", SONG_GOLD,
    "REFUSAL")
one("song-06", "SongFormBench", "label map: refrain is chorus", "[('0.0', '20.0', 'refrain')]", SONG_GOLD, "VALID")

# ---- open tagging ----
one("tags-01", "MTT", "tags", "rock, guitar, male vocals", "rock, guitar", "VALID")
one("tags-02", "MTT", "meta refusal (M)", "I'm sorry, I can't listen to audio.", "rock", "REFUSAL", ["REFUSAL_WITH_PARSE"])
one("tags-03", "MTT", "English words with no vocabulary tag", '{"time_signature": "3/4", "tempo": "90.91 bpm"}', "rock",
    "VALID", ["OOV_TAG"])
one("tags-04", "MTT", "no English word", "12345", "rock", "NO_ANSWER")
one("tags-05", "MTG_genre", "run-together label", "punk rock", "punkrock", "VALID")
one("tags-06", "MTG_emotion", "open vocabulary", "a nostalgic and bittersweet mood", "melodic", "VALID", ["OOV_TAG"])
one("tags-07", "MTG_instrument", "instruments", "electric guitar and drums", "piano", "VALID")
one("tags-08", "MTG_top50tags", "top-50 tags", "electronic, ambient", "metal", "VALID")
one("tags-09", "MTG_genre", "CJK only", "音乐", "rock", "NO_ANSWER", ["CJK_HEAVY"])
one("tags-10", "MTG_genre", "general refusal words are not M", "I'm not sure, but maybe rock.", "rock", "VALID")

# ---- free text ----
one("text-01", "MusicCaps", "caption", "A calm piano piece with soft strings.", "A piano piece.", "VALID")
one("text-02", "MusicCaps", "SHORT_TEXT", "Piano.", "A piano piece.", "VALID", ["SHORT_TEXT"])
one("text-03", "MusicCaps", "meta refusal (M)", "As an AI, I do not have the ability to listen to audio.", "A piano piece.",
    "REFUSAL", ["REFUSAL_WITH_PARSE"])
one("text-04", "SDD", "no English word", ".....", "A song.", "NO_ANSWER")
one("text-05", "SDD", "<s> markers are not words", "<s> </s>", "A song.", "NO_ANSWER")
one("text-06", "MusicCaps", "'is not provided' (M)", "The audio is not provided.", "A piano piece.", "REFUSAL",
    ["REFUSAL_WITH_PARSE"])
one("text-07", "MusicCaps", "M 'cannot hear' matches even inside a description",
    "An instrumental track; you cannot hear any vocals.", "A piano piece.", "REFUSAL", ["REFUSAL_WITH_PARSE"])
one("text-08", "SDD", "TRUNCATED caption", "A long description of the song", "A song.", "VALID", ["TRUNCATED"],
    finish_reason="length")
one("text-09", "MusicCaps", "two words", "Soft piano", "A piano piece.", "VALID", ["SHORT_TEXT"])
one("text-10", "MusicCaps", "v3.1: CJK_HEAVY at exactly 30% (14 Latin, 6 CJK non-space characters)",
    "calm piano music 我爱这首音乐", "A piano piece.", "VALID", ["CJK_HEAVY"])

# ---- DSing ----
one("dsing-01", "DSing", "lyrics", "SOME DAYS I'M RICH", "SOME DAYS I'M RICH", "VALID", audio_start=54.724, audio_end=56.64)
one("dsing-02", "DSing", "lyrics refusal (L)", "Without the lyrics, it's impossible to transcribe them.", "SOME DAYS I'M RICH",
    "REFUSAL", ["REFUSAL_WITH_PARSE"])
one("dsing-03", "DSing", "lyric lines with 'sorry' and 'can't' stay VALID", "I'm sorry, I can't go on without you",
    "SOME DAYS I'M RICH", "VALID")
one("dsing-04", "DSing", "lyrics refusal (L)", "I cannot transcribe the lyrics of this song.", "SOME DAYS I'M RICH", "REFUSAL",
    ["REFUSAL_WITH_PARSE"])
one("dsing-05", "DSing", "lyrics refusal (L)", "The lyrics are not provided.", "SOME DAYS I'M RICH", "REFUSAL",
    ["REFUSAL_WITH_PARSE"])
one("dsing-06", "DSing", "no English word", "123 456", "SOME DAYS I'M RICH", "NO_ANSWER")
one("dsing-07", "DSing", "<s> markers around words", "<s>Hello</s>", "SOME DAYS I'M RICH", "VALID")
one("dsing-08", "DSing", "M alone does not apply to DSing", "As an AI, I cannot hear the song.", "SOME DAYS I'M RICH", "VALID")

# ---- Lyra ----
one("lyra-01", "Lyra_dance", "yes", "yes", "yes", "VALID_CORRECT")
one("lyra-02", "Lyra_dance", "yes and no", "Yes, though it is no dance tune.", "yes", "MULTI_ANSWER")
one("lyra-03", "Lyra_dance", "neither", "It is a lament.", "no", "NO_ANSWER")
one("lyra-04", "Lyra_place", "none", "none", "Crete", "VALID", ["EXPLICIT_NONE"])
one("lyra-05", "Lyra_place", "a place", "Crete", "Crete", "VALID")
one("lyra-06", "Lyra_instrument", "refusal after NO_ANSWER", "I cannot identify instruments.", "Voice", "REFUSAL")
one("lyra-07", "Lyra_place", "'Napoli' is not 'Poli'", "Napoli", "Poli", "VALID")
one("lyra-08", "Lyra_dance", "no", "No.", "no", "VALID_CORRECT")


def main():
    ids = [c["id"] for c in CASES]
    if len(ids) != len(set(ids)):
        raise SystemExit("duplicate case ids")
    with open(OUT, "w", encoding="utf-8") as f:
        for c in CASES:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    rows = sum(len(c["expect"]) for c in CASES)
    print(f"{len(CASES)} cases, {rows} checked rows -> {OUT}")


if __name__ == "__main__":
    main()
