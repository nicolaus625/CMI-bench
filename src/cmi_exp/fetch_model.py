"""Download a pinned model snapshot from the Hugging Face Hub and check every file against the GPFS-kept list
(configs/models/<key>.json: size, LFS SHA-256 or git blob id per file, read from the Hub API at planning time).

Usage: python -m cmi_exp.fetch_model qwen3_omni /work/models/qwen3_omni [--exclude 'onnx/*' ...]
       python -m cmi_exp.fetch_model roberta_large --cache-alias roberta-large
  The second form downloads the canonical repository (meta["repo"], e.g. FacebookAI/roberta-large) into the Hugging Face cache
  (HF_HUB_CACHE) at the pinned revision, checks it, and makes the name that library code asks for (bert_score loads
  "roberta-large") resolve to that same snapshot: models--<alias>/snapshots/<revision> links to the checked snapshot and
  models--<alias>/refs/main names the revision, so that with HF_HUB_OFFLINE=1 the library loads exactly the pinned, checked files.
  (Downloading through the legacy alias itself fails: the Hub's xet token endpoint answers 404 for "roberta-large" at a revision.)
"""
from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

CONFIGS = Path(__file__).resolve().parents[2] / "configs" / "models"


def file_ok(path: Path, f: dict) -> bool:
    if not path.is_file() or path.stat().st_size != f["size"]:
        return False
    if f.get("sha256"):
        h = hashlib.sha256()
    else:   # git blob id: sha1 of "blob <size>\0<content>"
        h = hashlib.sha1(f"blob {f['size']}\0".encode())
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest() == (f.get("sha256") or f["git_oid"])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("key")
    ap.add_argument("dest", nargs="?")
    ap.add_argument("--cache-alias", default=None)
    ap.add_argument("--exclude", action="append", default=[])
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args(argv)
    from huggingface_hub import snapshot_download

    meta = json.load(open(CONFIGS / f"{args.key}.json"))
    wanted = [f for f in meta["files"] if not any(fnmatch.fnmatch(f["path"], p) for p in args.exclude)]
    if bool(args.dest) == bool(args.cache_alias):
        ap.error("give either a destination folder or --cache-alias")
    t0 = time.time()
    for attempt in range(4):
        try:
            if args.cache_alias:
                dest = snapshot_download(meta["repo"], revision=meta["revision"], max_workers=args.workers,
                                         allow_patterns=[f["path"] for f in wanted])
            else:
                dest = snapshot_download(meta["repo"], revision=meta["revision"], local_dir=args.dest, max_workers=args.workers,
                                         allow_patterns=[f["path"] for f in wanted])
            break
        except Exception as exc:
            if attempt == 3:
                raise
            print(f"retry snapshot_download ({type(exc).__name__}: {exc})", flush=True)
            time.sleep(30)
    with ThreadPoolExecutor(args.workers) as pool:
        ok = list(pool.map(lambda f: file_ok(Path(dest) / f["path"], f), wanted))
    if args.cache_alias and all(ok):
        snap = Path(dest)
        if snap.name != meta["revision"] or snap.parent.name != "snapshots":
            raise RuntimeError(f"unexpected cache layout {snap}")
        alias = snap.parent.parent.parent / ("models--" + args.cache_alias.replace("/", "--"))
        link = alias / "snapshots" / meta["revision"]
        link.parent.mkdir(parents=True, exist_ok=True)
        if link.is_symlink() or link.exists():
            if link.resolve() != snap.resolve():
                raise RuntimeError(f"{link} exists and is not {snap}")
        else:
            link.symlink_to(snap.resolve(), target_is_directory=True)
        (alias / "refs").mkdir(exist_ok=True)
        (alias / "refs" / "main").write_text(meta["revision"])
        # what the library will read: the same files through the alias name
        ok = [file_ok(link / f["path"], f) for f in wanted]
        dest = link
    bad = [f["path"] for f, good in zip(wanted, ok) if not good]
    gb = sum(f["size"] for f in wanted) / 1e9
    print(json.dumps({"model": args.key, "repo": meta["repo"], "revision": meta["revision"], "path": str(dest), "files": len(wanted), "GB": round(gb, 2),
                      "bad": bad, "seconds": round(time.time() - t0, 1)}), flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
