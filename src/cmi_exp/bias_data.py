"""Test rows, label lists, gold labels and model outputs of the tag tasks in the bias analysis (exp-004), aligned row by row.

Label lists are those of prejudice_evaluate.py, in the order its multi_label_bert uses (lower-cased, stripped, sorted). Two gold
encodings: `gold_exact` (the comma-separated tags, prejudice_evaluate.py since 18ba3d9) and `gold_substring` (b4034f2, the version
that made Fig. 3 of the paper: a label is positive when it is a substring of the whole gold string, so "male" is positive on every
"female" clip).
"""
from __future__ import annotations

import ast
import json
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TASKS = {
    "MTT": "data/MTT/CMI_MTT.jsonl",
    "MTG_instrument": "data/MTG/CMI_MTG_instrument.jsonl",
    "MTG_genre": "data/MTG/CMI_MTG_genre.jsonl",
    "MTG_emotion": "data/MTG/CMI_MTG_emotion.jsonl",
}
SET_NAMES = {"MTG_instrument": "instrument_set", "MTG_genre": "genre_set", "MTG_emotion": "emotion_set"}
OLD_MODELS = {m: f"model/results/{m}" for m in
              ["flamingo", "gama", "gama_it", "ltu", "mullama", "musilingo", "qwen", "qwen2", "salmonn"]}
OLD_MODELS.update({"ltu_as": "eval/output/ltu_as", "pengi": "eval/output/pengi"})   # the model/results links point elsewhere
_REL = re.compile(r"(?:^|/)((?:MTT|MTG)/.+)$")


def rel_path(path: str) -> str:
    """The audio path from the dataset folder on ("MTG/audio-low/14/214.low.mp3"), whatever prefix a run used."""
    m = _REL.search(str(path))
    if not m:
        raise ValueError(f"not an MTT/MTG audio path: {path!r}")
    return m.group(1)


def track_id(task: str, rel: str) -> str:
    """Resampling unit: the MTT source track (the clip path without its -start-end.mp3 suffix); a Jamendo track otherwise."""
    return re.sub(r"-\d+-\d+\.mp3$", "", rel) if task == "MTT" else rel


@lru_cache(maxsize=None)
def _script_sets(path: str) -> dict:
    """The *_set literals of a script, read without importing it (prejudice_evaluate.py imports torch and models on import)."""
    out = {}
    for node in ast.parse(Path(path).read_text(encoding="utf-8")).body:
        if (isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
                and node.targets[0].id.endswith("_set")):
            out[node.targets[0].id] = ast.literal_eval(node.value)
    return out


def labels(task: str) -> list[str]:
    if task == "MTT":
        import numpy as np

        raw = list(np.load(ROOT / "data/MTT/tags.npy"))
    else:
        raw = list(_script_sets(str(ROOT / "prejudice_evaluate.py"))[SET_NAMES[task]])
    return sorted(str(a).lower().strip() for a in raw)


def gold_exact(gold: str, label_list: list[str]) -> list[int]:
    tags = {t.lower().strip() for t in str(gold).split(",") if t.strip()}
    return [int(label in tags) for label in label_list]


def gold_substring(gold: str, label_list: list[str]) -> list[int]:
    text = str(gold).lower().strip()
    return [int(label in text) for label in label_list]


def train_counts(task: str) -> Counter:
    """Exact positives of each label in the train split of the same CMI file."""
    c = Counter()
    for line in open(ROOT / TASKS[task], encoding="utf-8"):
        r = json.loads(line)
        if r["split"][0] == "train":
            c.update({t.lower().strip() for t in r["output"].split(",") if t.strip()})
    return c


@lru_cache(maxsize=None)
def test_rows(task: str) -> tuple:
    rows = []
    for line in open(ROOT / TASKS[task], encoding="utf-8"):
        r = json.loads(line)
        if r["split"][0] != "test":
            continue
        rel = rel_path(r["audio_path"][0])
        rows.append({"row": len(rows), "rel": rel, "track": track_id(task, rel), "gold": r["output"],
                     "instruction": r["instruction"]})
    return tuple(rows)


def load_outputs(path: str | Path) -> list[dict]:
    text = Path(path).read_text(encoding="utf-8")
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        data = [json.loads(line) for line in text.splitlines() if line.strip()]
    return data if isinstance(data, list) else [data]


def align(task: str, records: list[dict]) -> tuple[list, dict]:
    """Each test row's output record (None when the run has none), matched by (path, occurrence of that path).

    Rows carry their own row number when a run wrote one ("row", as the exp-001/003 runners do); old runs are matched by path."""
    rows = test_rows(task)
    aligned = [None] * len(rows)
    report = Counter(rows=len(rows), records=len(records))
    if records and all("row" in r for r in records):
        for rec in records:
            i = int(rec["row"])
            if not 0 <= i < len(rows) or rel_path(rec["audioid"]) != rows[i]["rel"]:
                report["unmatched_records"] += 1
                continue
            aligned[i] = rec
    else:
        index, seen = {}, Counter()
        for r in rows:
            index[(r["rel"], seen[r["rel"]])] = r["row"]
            seen[r["rel"]] += 1
        seen = Counter()
        for rec in records:
            rel = rel_path(rec["audioid"])
            i = index.get((rel, seen[rel]))
            seen[rel] += 1
            if i is None:
                report["unmatched_records"] += 1
                continue
            aligned[i] = rec
    for i, rec in enumerate(aligned):
        if rec is None:
            report["missing_rows"] += 1
        else:
            report["aligned"] += 1
            if str(rec.get("correct_answer", "")).strip() != rows[i]["gold"].strip():
                report["gold_mismatch"] += 1
            if str(rec.get("question", "")) != rows[i]["instruction"]:
                report["instruction_differs"] += 1
    return aligned, dict(report)


def response_text(rec: dict) -> str:
    """The text prejudice_evaluate.py embeds: the response lower-cased and stripped."""
    return str(rec["response"]).lower().strip()
