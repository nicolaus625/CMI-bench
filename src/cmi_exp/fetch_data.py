"""Fetch the test audio that a set of CMI task files needs, into the CMI_BENCH_DATA_ROOT layout that
model/adapters/common.resolve_audio_path reads:

- the 13 original datasets: entries testdata/<...> of the HF split zip nicolaus625/CMI-bench (only the needed ones);
- SongFormBench: <root>/data/songformer/data/audios/... from HF ASLP-lab/SongFormBench;
- Arab-Andalusian: <root>/data/arab_andalusian/documents/<mbid>/<mbid>.mp3, streamed out of the Zenodo tar.gz.

Every source is pinned and checked against lists kept on GPFS (configs/data/): part SHA-256 and per-file CRC-32 for the
zip, per-file SHA-256 for SongFormBench, the archive MD5 for Zenodo. Lyra is not public: its records are reported as missing.

Usage: python -m cmi_exp.fetch_data --dest /work/data_root --cache /work/zipcache data/GTZAN/CMI_GTZAN.jsonl ...
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tarfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import hfzip

CONFIGS = Path(__file__).resolve().parents[2] / "configs" / "data"


def log(msg: str):
    print(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {msg}", flush=True)


def needed_paths(task_files: list[str], limit: int | None = None) -> list[str]:
    """Audio of the test records (the first `limit` of each file when given, as model/infer.py --limit takes them)."""
    paths = set()
    for f in task_files:
        n = 0
        for line in open(f, encoding="utf-8"):
            r = json.loads(line)
            if r["split"][0] != "test":
                continue
            n += 1
            if limit is not None and n > limit:
                break
            if len(r["audio_path"]) == 1:
                paths.add(r["audio_path"][0])
    return sorted(paths)


def _download(url: str, dest: Path, size: int, sha256: str, tries: int = 6):
    tmp = dest.with_name(dest.name + ".partial")
    dest.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(tries):
        try:
            h, n = hashlib.sha256(), 0
            with urllib.request.urlopen(url, timeout=120) as r, open(tmp, "wb") as f:
                while True:
                    b = r.read(hfzip.CHUNK)
                    if not b:
                        break
                    h.update(b); f.write(b); n += len(b)
            if n != size or h.hexdigest() != sha256:
                raise IOError(f"{url}: size {n}/{size} or sha256 mismatch")
            os.replace(tmp, dest)
            return
        except Exception as exc:
            if attempt == tries - 1:
                raise
            log(f"retry {url} ({type(exc).__name__}: {exc})")
            time.sleep(min(60, 2 ** attempt))


def fetch_songformbench(wanted: list[str], root: Path, workers: int) -> list[dict]:
    meta = json.load(open(CONFIGS / "songformbench_files.json"))
    by = {meta["local_prefix"] + f["path"]: f for f in meta["files"]}
    missing = [p for p in wanted if p not in by]
    if missing:
        raise KeyError(f"not in songformbench_files.json: {missing[:3]}")
    base = f"https://huggingface.co/datasets/{meta['repo']}/resolve/{meta['revision']}/"
    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(lambda p: _download(base + by[p]["path"], root / p, by[p]["size"], by[p]["sha256"]), wanted))
    return [{"name": p, "size": by[p]["size"], "sha256": by[p]["sha256"]} for p in wanted]


class _HashingReader:
    def __init__(self, raw, h):
        self.raw, self.h, self.n = raw, h, 0

    def read(self, size=-1):
        b = self.raw.read(size)
        self.h.update(b); self.n += len(b)
        return b


def fetch_arab_andalusian(wanted: list[str], root: Path, tries: int = 3) -> list[dict]:
    meta = json.load(open(CONFIGS / "arab_andalusian_source.json"))
    prefix = meta["local_prefix"]
    suffixes = {p[len(prefix):]: p for p in wanted}
    for attempt in range(tries):
        try:
            got, receipts, h = set(), [], hashlib.md5()
            with urllib.request.urlopen(meta["url"], timeout=300) as r:
                src = _HashingReader(r, h)
                with tarfile.open(fileobj=src, mode="r|gz") as tar:
                    for m in tar:
                        if not m.isfile():
                            continue
                        key = next((s for s in suffixes if m.name == s or m.name.endswith("/" + s)), None)
                        if key is None or key in got:
                            continue
                        out = root / suffixes[key]
                        out.parent.mkdir(parents=True, exist_ok=True)
                        sh = hashlib.sha256()
                        with tar.extractfile(m) as fin, open(out.with_name(out.name + ".partial"), "wb") as fout:
                            while True:
                                b = fin.read(hfzip.CHUNK)
                                if not b:
                                    break
                                sh.update(b); fout.write(b)
                        os.replace(out.with_name(out.name + ".partial"), out)
                        got.add(key)
                        receipts.append({"name": suffixes[key], "size": m.size, "sha256": sh.hexdigest(), "member": m.name})
                while src.read(hfzip.CHUNK):      # the rest of the stream, so the MD5 covers the whole archive
                    pass
            if src.n != meta["size"] or h.hexdigest() != meta["md5"]:
                raise IOError(f"archive size {src.n}/{meta['size']} or md5 mismatch")
            if len(got) != len(suffixes):
                raise IOError(f"{len(suffixes) - len(got)} wanted files not in the archive, e.g. {sorted(set(suffixes) - got)[:2]}")
            return receipts
        except Exception as exc:
            if attempt == tries - 1:
                raise
            log(f"retry Zenodo archive ({type(exc).__name__}: {exc})")
            time.sleep(30)
    raise IOError("unreachable")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("task_files", nargs="+")
    ap.add_argument("--dest", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--window", type=int, default=16)
    ap.add_argument("--receipts", default=None)
    ap.add_argument("--limit", type=int, default=None, help="only the first N test records of each task file")
    args = ap.parse_args(argv)
    root = Path(args.dest)
    paths = needed_paths(args.task_files, args.limit)
    groups = {"zip": [], "songformer": [], "arab": [], "unavailable": []}
    for p in paths:
        if p.startswith("data/songformer/"):
            groups["songformer"].append(p)
        elif p.startswith("data/arab_andalusian/"):
            groups["arab"].append(p)
        elif p.startswith("data/lyra/"):
            groups["unavailable"].append(p)
        else:
            groups["zip"].append(p)
    log("needed files: " + ", ".join(f"{k} {len(v)}" for k, v in groups.items()))
    receipts = {}
    if groups["zip"]:
        src = hfzip.SplitZipSource(str(CONFIGS / "cmi_testdata_parts.json"))
        names = {p.replace("data/", "testdata/", 1) for p in groups["zip"]}
        ents = [e for e in src.entries() if e.name in names]
        missing = names - {e.name for e in ents}
        if missing:
            raise KeyError(f"{len(missing)} files not in the archive, e.g. {sorted(missing)[:2]}")
        receipts["zip"] = hfzip.extract(src, ents, str(root), args.cache, workers=args.workers, window=args.window, log=log)
    if groups["songformer"]:
        receipts["songformer"] = fetch_songformbench(groups["songformer"], root, args.workers)
    if groups["arab"]:
        receipts["arab"] = fetch_arab_andalusian(groups["arab"], root)
    receipts["unavailable"] = groups["unavailable"]
    if args.receipts:
        json.dump(receipts, open(args.receipts, "w"), indent=0)
    log("done: " + ", ".join(f"{k} {len(v)}" for k, v in receipts.items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
