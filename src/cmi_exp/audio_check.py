"""Decode every record's audio of the given task files as the runners do, and report per task and file type:
- torchaudio.load on the file itself (torchaudio 2.9+ reads through torchcodec; the repo falls back to soundfile);
- the repo's load_audio at 16 kHz with the record's start and end (Qwen3OmniAdapter, vllm_infer);
- clipped_audio_file's temporary WAV (torchaudio.save) read back (the Qwen2.5-Omni, AF3 and MF adapters), with the largest
  sample difference from the direct load;
- `uncropped`: the record hits data_loader.load_audio's boundary case (start > 0 and the file's length in samples equal to
  start + span exactly), where neither crop branch runs and the whole file is returned instead of [start, end]; the length
  is read the way load_audio reads it (torchaudio.load, else soundfile).
- `length_diff_samples` (temporary WAV read back minus the direct load) and `nonfinite` (NaN or inf samples in the direct load).
--census: only the boundary case, for the full run's census (exp-001 plan, step 3): rows with audio_start > 0, each file decoded
once (as load_audio reads it), no load_audio or temporary WAV.
Writes <out>/records.jsonl and <out>/summary.json; exit 1 if any record fails the repo path.

Usage: python -m cmi_exp.audio_check --out /work/out/audio_check data/.../CMI_x.jsonl ...
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
from cmi_exp import use_repo_imports  # noqa: E402

use_repo_imports()

from adapters.common import clipped_audio_file, load_audio, load_test_records, resolve_audio_path  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("task_files", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--sr", type=int, default=16000)
    ap.add_argument("--census", action="store_true", help="boundary census only: rows with audio_start > 0, one decode per file")
    args = ap.parse_args(argv)
    import torchaudio

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    lengths = {}                                   # path -> (samples, rate), --census only

    def file_length(path):
        if path not in lengths:
            try:
                w, sr = torchaudio.load(path)
            except Exception:
                import soundfile as sf
                w_np, sr = sf.read(path, always_2d=True)
                w = w_np.T
            lengths[path] = (w.shape[-1], sr)
        return lengths[path]

    for f in args.task_files:
        for i, rec in enumerate(load_test_records(f)):
            rel = rec["audio_path"][0]
            if args.census:
                if not rec["audio_start"] > 0:
                    continue
                row = {"task": Path(f).stem, "row": i, "audio": rel, "start": rec["audio_start"], "end": rec["audio_end"]}
                try:
                    n, sr = file_length(resolve_audio_path(rel))
                    st, en = rec["audio_start"], rec["audio_end"]
                    span = n - st * sr if en == -1 else int((en - st) * sr)
                    row.update(ok=True, file_samples=n, rate=sr, uncropped=int(st * sr) > 0 and n == int(st * sr) + span,
                               end_past_file=(en != -1 and int(st * sr) + span > n))
                except Exception as exc:
                    row.update(ok=False, error=f"{type(exc).__name__}: {str(exc)[:300]}")
                rows.append(row)
                continue
            row = {"task": Path(f).stem, "audio": rel, "ext": Path(rel).suffix.lower(), "start": rec["audio_start"], "end": rec["audio_end"]}
            t0 = time.time()
            try:
                path = resolve_audio_path(rel)
                try:
                    w, sr = torchaudio.load(path)
                    row["torchaudio_load"] = f"ok {list(w.shape)} {sr}"
                except Exception as exc:
                    row["torchaudio_load"] = f"{type(exc).__name__}: {str(exc)[:200]}"
                    import soundfile as sf
                    w_np, sr = sf.read(path, always_2d=True)
                    w = w_np.T
                n = w.shape[-1]
                st, en = rec["audio_start"], rec["audio_end"]
                span = n - st * sr if en == -1 else int((en - st) * sr)
                row["uncropped"] = int(st * sr) > 0 and n == int(st * sr) + span
                row["file_seconds"] = round(n / sr, 3)
                x = load_audio(path, target_sr=args.sr, start=rec["audio_start"], end=rec["audio_end"])
                row["seconds"] = round(x.shape[-1] / args.sr, 3)
                with clipped_audio_file(path, args.sr, rec["audio_start"], rec["audio_end"], "chk_") as tmp:
                    info = torchaudio.info(tmp) if hasattr(torchaudio, "info") else None
                    row["clip_format"] = str(info) if info is not None else ""
                    y = load_audio(tmp, target_sr=args.sr, start=0, end=-1)
                    n = min(x.shape[-1], y.shape[-1])
                    row["clip_seconds"] = round(y.shape[-1] / args.sr, 3)
                    row["clip_maxdiff"] = float((y[..., :n] - x[..., :n]).abs().max()) if n else None
                    row["length_diff_samples"] = int(y.shape[-1] - x.shape[-1])
                    row["nonfinite"] = int((~x.isfinite()).sum())
                row["ok"] = True
            except Exception as exc:
                row["ok"] = False
                row["error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
            row["ms"] = round(1000 * (time.time() - t0))
            rows.append(row)
            print(json.dumps(row), flush=True)
    with open(out / "records.jsonl", "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    summary = defaultdict(lambda: {"n": 0, "ok": 0, "torchaudio_ok": 0, "uncropped": 0, "end_past_file": 0, "length_diff": 0, "nonfinite": 0})
    for r in rows:
        s = summary[r["task"] if args.census else f"{r['task']} {r['ext']}"]
        s["n"] += 1
        s["ok"] += r["ok"]
        s["torchaudio_ok"] += str(r.get("torchaudio_load", "")).startswith("ok")
        s["uncropped"] += bool(r.get("uncropped"))
        s["end_past_file"] += bool(r.get("end_past_file"))
        s["length_diff"] += bool(r.get("length_diff_samples"))
        s["nonfinite"] += bool(r.get("nonfinite"))
    json.dump(summary, open(out / "summary.json", "w"), indent=1)
    bad = sum(1 for r in rows if not r["ok"])
    print(f"AUDIO_CHECK records={len(rows)} failed={bad}", flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
