"""The three prompt arms of exp-003, built verbatim from configs/exp-003-prompt-ablation/prompts.yaml.

p0: the record's own instruction (benchmark-fixed) in the model's repo-default wrapper.
p1: p0 + "\n\n" + three example lines, drawn per item from a seed that depends only on the task and the item (its audio
    path, start, end and uuid: the test records' uuids are empty, the first three are unique within a task), so every
    model sees the same examples for the same item.
p2a: the model's native wrapper with the p0 text (only where p2 also changes the wording).
p2: the model's native wrapper (its system prompt may depend on the task: system_by_task); for (model, task) pairs with a
    native question, that question + the bridge + the p0 constraint text (candidate list, output format) verbatim; otherwise
    the p0 instruction.
Every p1 example block is checked against the frozen manifest (p1_manifest, whose SHA-256 the YAML holds): same examples, same
block, for the item's (task, audio path, start, end); a difference is an error, so no run can drift from the frozen list.
"""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

import yaml

DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "exp-003-prompt-ablation" / "prompts.yaml"
ARMS = ("p0", "p1", "p2a", "p2")


class PromptBook:
    def __init__(self, path: str | Path = DEFAULT_CONFIG, check_manifest: bool = True):
        self.path = Path(path)
        self.cfg = yaml.safe_load(open(path, encoding="utf-8"))
        self.seed = str(self.cfg["seed"])
        self.k = int(self.cfg["n_examples"])
        self.manifest = None
        if check_manifest and self.cfg.get("p1_manifest"):
            mpath = Path(path).parent / self.cfg["p1_manifest"]
            digest = hashlib.sha256(mpath.read_bytes()).hexdigest()
            if digest != self.cfg["p1_manifest_sha256"]:
                raise ValueError(f"{mpath}: SHA-256 {digest} is not the frozen {self.cfg['p1_manifest_sha256']}")
            self.manifest = {}
            for line in open(mpath, encoding="utf-8"):
                m = json.loads(line)
                key = self.manifest_key(m["task"], m["audio_path"], m["audio_start"], m["audio_end"])
                if key in self.manifest:
                    raise ValueError(f"{mpath}: repeated item {key}")
                self.manifest[key] = m

    @staticmethod
    def manifest_key(task: str, audio_path: str, start, end) -> tuple:
        return task, audio_path, str(start), str(end)

    @staticmethod
    def item_key(record: dict) -> str:
        return f"{record['audio_path'][0]}|{record['audio_start']}|{record['audio_end']}|{record.get('uuid', '')}"

    def rng(self, task: str, item: str) -> random.Random:
        digest = hashlib.sha256(f"{self.seed}|{task}|{item}".encode()).hexdigest()
        return random.Random(int(digest[:16], 16))

    def examples(self, task: str, item: str) -> tuple[list[str], list]:
        """(example lines, example labels) for one item (item = item_key(record))."""
        t = self.cfg["tasks"][task]
        rng = self.rng(task, item)
        lines, labels = [], []
        if task == "gtzan_beat":
            b = t["p1_beats"]
            for i in range(1, self.k + 1):
                ibi = 60.0 / rng.uniform(b["bpm_min"], b["bpm_max"])
                t0 = rng.uniform(b["t0_min"], b["t0_max"])
                n = int((b["clip_seconds"] - t0) / ibi) + 1           # every beat of the clip, t0 + j * ibi < clip_seconds
                n -= (t0 + (n - 1) * ibi) >= b["clip_seconds"]
                beats = b["sep"].join(b["fmt"].format(t0 + j * ibi) for j in range(n))
                lines.append(t["p1_example"].format(i=i, ibi=ibi, t0=t0, beats=beats))
                labels.append(round(ibi, 4))
        else:
            if "p1_strata" in t:                                     # one value per stratum, in random order
                chosen = [rng.choice(list(s)) for s in t["p1_strata"]]
                rng.shuffle(chosen)
            else:
                chosen = rng.sample(list(t["labels"]), self.k)
            for i, label in enumerate(chosen, 1):
                fields = {"i": i, "label": label}
                if "p1_desc" in t:
                    fields["desc"] = t["p1_desc"][label]
                lines.append(t["p1_example"].format(**fields))
                labels.append(label)
        return lines, labels

    def user_text(self, arm: str, model_key: str, task: str, record: dict) -> tuple[str, list | None]:
        """(text, example labels or None) for one record."""
        instruction = record["instruction"]
        if arm == "p0":
            return instruction, None
        if arm == "p1":
            lines, labels = self.examples(task, self.item_key(record))
            if self.manifest is not None:
                m = self.manifest.get(self.manifest_key(task, record["audio_path"][0], record["audio_start"], record["audio_end"]))
                block = hashlib.sha256("\n".join(lines).encode()).hexdigest()
                if m is None or m["examples"] != labels or m["block_sha256"] != block:
                    raise ValueError(f"{task} {record['audio_path'][0]}: the p1 examples are not the frozen manifest's")
            return instruction.rstrip("\n") + "\n\n" + "\n".join(lines), labels
        if arm == "p2a":
            if not self.has_native_question(model_key, task):
                raise ValueError(f"p2a is the same prompt as p2 for {model_key} on {task}")
            return instruction, None
        if arm == "p2":
            q = (self.cfg["models"][model_key]["p2"].get("questions") or {}).get(task)
            if not q:
                return instruction, None
            t = self.cfg["tasks"][task]
            if instruction != t["p0_question"] + t["p0_constraint"]:
                raise ValueError(f"{task}: the record's instruction is not p0_question + p0_constraint")
            return q + t["native_bridge"] + t["p0_constraint"], None
        raise ValueError(arm)

    def wrapper(self, arm: str, model_key: str, task: str) -> dict:
        """The wrapper of an arm for a task: p0 and p1 use the repo default, p2a and p2 the native one (whose system prompt
        may be given per task, system_by_task)."""
        m = self.cfg["models"][model_key]
        w = dict(m["p2"] if arm in ("p2a", "p2") else m["p0"])
        by_task = w.pop("system_by_task", None)
        if by_task is not None:
            if "system" in w:
                raise ValueError(f"{model_key}: both system and system_by_task")
            w["system"] = by_task[task]
        return w

    def has_native_question(self, model_key: str, task: str) -> bool:
        return bool((self.cfg["models"][model_key]["p2"].get("questions") or {}).get(task))

    def arm_applies(self, arm: str, model_key: str, task: str) -> bool:
        """p2a is run only where p2 also changes the wording; elsewhere the two are the same prompt."""
        return arm != "p2a" or self.has_native_question(model_key, task)


def write_manifest(out_path: str, path: str | Path = DEFAULT_CONFIG) -> int:
    """The P1 examples of every test row of the configured tasks, one JSON line per row (task, row, audio path, span, example
    values, SHA-256 of the rendered example block): the frozen list all four models share."""

    book = PromptBook(path, check_manifest=False)
    root = Path(__file__).resolve().parents[2]
    n = 0
    with open(out_path, "w", encoding="utf-8") as fh:
        for task, t in book.cfg["tasks"].items():
            row = 0
            for line in open(root / t["file"], encoding="utf-8"):
                rec = json.loads(line)
                if rec["split"][0] != "test":
                    continue
                lines, labels = book.examples(task, book.item_key(rec))
                fh.write(json.dumps({"task": task, "row": row, "audio_path": rec["audio_path"][0], "audio_start": rec["audio_start"],
                                     "audio_end": rec["audio_end"], "examples": labels,
                                     "block_sha256": hashlib.sha256("\n".join(lines).encode()).hexdigest()}, ensure_ascii=False) + "\n")
                row += 1
                n += 1
    return n


if __name__ == "__main__":
    import sys

    print(write_manifest(sys.argv[1]))
