"""Shared helpers of the inference runners (exp-001, exp-003): the identity a rerun must match to resume, append-only JSONL
read back with its torn last line repaired, and greedy generation whose output facts are kept per call."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def check_identity(path, identity: dict) -> None:
    """Outputs next to <path> may be resumed only by the run that wrote them: the first run writes its identity (data file
    hashes, model, prompts, decoding, sharding) to <path>; a later run with another identity stops with an error instead of
    mixing its rows with the old ones."""
    path = Path(path)
    canon = json.loads(json.dumps(identity, sort_keys=True))
    if path.exists():
        old = json.load(open(path, encoding="utf-8"))
        if old != canon:
            diff = sorted(k for k in set(old) | set(canon) if old.get(k) != canon.get(k))
            raise RuntimeError(f"{path}: the outputs here belong to another run (it differs in {diff}); use a fresh directory")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(canon, fh, indent=1, sort_keys=True)
    os.replace(tmp, path)


def read_jsonl(path) -> list[dict]:
    """The complete lines of an append-only JSONL file. A last line without its newline (a crash during an append) is cut
    off the file, so that the next append starts on a line of its own; any other unreadable line is an error."""
    path = Path(path)
    if not path.exists():
        return []
    data = path.read_bytes()
    end = data.rfind(b"\n") + 1
    if end < len(data):
        with open(path, "r+b") as fh:
            fh.truncate(end)
        print(f"{path}: cut a torn last line of {len(data) - end} bytes", flush=True)
    out = []
    for n, line in enumerate(data[:end].split(b"\n"), 1):
        if not line.strip():
            continue
        try:
            out.append(json.loads(line.decode("utf-8")))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"{path}: line {n} is not JSON ({exc}); the file is damaged") from exc
    return out


def append_jsonl(path, rows: list[dict]) -> None:
    with open(path, "a", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


class GreedyCapture:
    """Wraps <owner>.generate: every call gets the forced keyword arguments (greedy decoding), and the facts of the call's
    output are kept in .last: the new token ids, their count, the prompt length, and the finish reason, "stop" when the
    last new token is one of the EOS ids, "length" when the call produced its cap of new tokens, else "other".
    The owner's batch must hold one sequence, passed as input_ids=..., as every adapter here does."""

    def __init__(self, owner, forced: dict, cap: int, eos_ids):
        self.owner, self.forced, self.cap, self.eos = owner, dict(forced), int(cap), {int(e) for e in eos_ids}
        self.orig = owner.generate
        self.last = None
        self.calls = 0
        owner.generate = self._generate          # an instance attribute shadows the class's method

    def _generate(self, *args, **kwargs):
        for k, v in self.forced.items():
            if k in kwargs and kwargs[k] != v:
                raise ValueError(f"generate({k}={kwargs[k]!r}) conflicts with the forced {k}={v!r}")
            kwargs[k] = v
        self.last = None
        out = self.orig(*args, **kwargs)
        seq = out[0] if isinstance(out, tuple) else out
        seq = getattr(seq, "sequences", seq)
        if seq.shape[0] != 1:
            raise ValueError(f"expected one sequence, got {seq.shape[0]}")
        n_in = kwargs["input_ids"].shape[1]
        new = seq[0, n_in:].tolist()
        last = new[-1] if new else None
        reason = "stop" if last in self.eos else ("length" if len(new) >= self.cap else "other")
        self.last = {"n_prompt_tokens": int(n_in), "n_output_tokens": len(new), "finish_reason": reason, "token_ids": new}
        self.calls += 1
        return out

    def take(self) -> dict:
        """The last call's facts, once (an error if the last predict() made no generate call)."""
        if self.last is None:
            raise RuntimeError("no generate() call was observed")
        last, self.last = self.last, None
        return last


def generation_settings(model) -> dict:
    """The decoding-relevant fields of a model's generation config, for the run log."""
    gc = getattr(model, "generation_config", None)
    if gc is None:
        return {}
    keys = ("do_sample", "num_beams", "temperature", "top_p", "top_k", "repetition_penalty", "max_new_tokens", "max_length",
            "eos_token_id", "pad_token_id", "bos_token_id")
    return {k: getattr(gc, k, None) for k in keys}
