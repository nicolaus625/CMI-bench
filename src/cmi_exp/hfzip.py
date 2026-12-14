"""Selective extraction from a split zip archive (name.z01 ... name.zNN + name.zip) hosted on the Hugging Face Hub.

The central directory sits in the last part; an entry's local header lies at offset `local_off` of part `disk`, so its absolute
position in the concatenation of all parts is cumsize[disk] + local_off. Only the parts that hold wanted entries are downloaded,
in order, at most `window` at a time on local disk; each part is checked against its LFS SHA-256 (from the GPFS-kept part list),
every extracted file against its CRC-32 and size, and a part is deleted as soon as no remaining wanted entry needs it.
"""
from __future__ import annotations

import hashlib
import json
import os
import struct
import threading
import time
import urllib.request
import zlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

CHUNK = 8 << 20


@dataclass(frozen=True)
class Entry:
    name: str
    method: int
    flags: int
    crc: int
    csize: int
    usize: int
    disk: int
    local_off: int


def parse_central_directory(blob: bytes) -> list[Entry]:
    """Entries of a central directory (the bytes from its first header to its end)."""
    entries, i = [], 0
    while i + 46 <= len(blob) and blob[i:i + 4] == b"PK\x01\x02":
        (_, _, _, flags, method, _, _, crc, csize, usize, nlen, xlen, clen, disk, _, _, off) = struct.unpack(
            "<IHHHHHHIIIHHHHHII", blob[i:i + 46])
        name = blob[i + 46:i + 46 + nlen].decode("utf-8" if flags & 0x800 else "cp437")
        extra = blob[i + 46 + nlen:i + 46 + nlen + xlen]
        j = 0
        while j + 4 <= len(extra):   # zip64: only the fields saturated in the fixed header, in this order
            hid, hlen = struct.unpack("<HH", extra[j:j + 4])
            if hid == 1:
                k = j + 4
                if usize == 0xFFFFFFFF:
                    usize = struct.unpack("<Q", extra[k:k + 8])[0]; k += 8
                if csize == 0xFFFFFFFF:
                    csize = struct.unpack("<Q", extra[k:k + 8])[0]; k += 8
                if off == 0xFFFFFFFF:
                    off = struct.unpack("<Q", extra[k:k + 8])[0]; k += 8
                if disk == 0xFFFF:
                    disk = struct.unpack("<I", extra[k:k + 4])[0]; k += 4
            j += 4 + hlen
        entries.append(Entry(name, method, flags, crc, csize, usize, disk, off))
        i += 46 + nlen + xlen + clen
    return entries


def locate_central_directory(tail: bytes) -> tuple[int, int, int, int]:
    """(entries, cd disk, cd offset in that disk, cd size) from the end of the last part (zip64 records when present)."""
    i = tail.rfind(b"PK\x05\x06")
    if i < 0:
        raise ValueError("no end-of-central-directory record")
    _, _, cd_disk, _, n, cd_size, cd_off, _ = struct.unpack("<IHHHHIIH", tail[i:i + 22])
    k = tail.rfind(b"PK\x06\x06", 0, i)
    if k >= 0:
        _, _, _, _, _, cd_disk64, _, n64, cd_size64, cd_off64 = struct.unpack("<IQHHIIQQQQ", tail[k:k + 56])
        return n64, cd_disk64, cd_off64, cd_size64
    return n, cd_disk, cd_off, cd_size


class SplitZipSource:
    """The parts of one archive at one Hub revision; `part_list` is the GPFS-kept JSON (path, size, sha256 per part)."""

    def __init__(self, part_list: str, endpoint: str = "https://huggingface.co"):
        meta = json.load(open(part_list))
        self.parts = meta["parts"]
        kind = "datasets/" if meta.get("repo_type") == "dataset" else ""
        self.base = f"{endpoint}/{kind}{meta['repo']}/resolve/{meta['revision']}/"
        self.starts = [0]
        for p in self.parts:
            self.starts.append(self.starts[-1] + p["size"])

    def url(self, idx: int) -> str:
        return self.base + self.parts[idx]["path"]

    def get_range(self, idx: int, start: int, end: int) -> bytes:
        req = urllib.request.Request(self.url(idx), headers={"Range": f"bytes={start}-{end - 1}"})
        for attempt in range(6):
            try:
                with urllib.request.urlopen(req, timeout=120) as r:
                    data = r.read()
                if len(data) == end - start:
                    return data
            except Exception:
                if attempt == 5:
                    raise
            time.sleep(2 ** attempt)
        raise IOError(f"range {start}-{end} of part {idx}")

    def entries(self) -> list[Entry]:
        last = len(self.parts) - 1
        size = self.parts[last]["size"]
        tail = self.get_range(last, max(0, size - (1 << 20)), size)
        n, cd_disk, cd_off, cd_size = locate_central_directory(tail)
        if cd_disk != last:
            raise ValueError(f"central directory on part {cd_disk}, expected the last part {last}")
        ents = parse_central_directory(self.get_range(last, cd_off, cd_off + cd_size))
        if len(ents) != n:
            raise ValueError(f"{len(ents)} entries parsed, {n} expected")
        return ents

    def abs_span(self, e: Entry, header_slack: int = 1024 + 64 * 1024) -> tuple[int, int]:
        """Absolute [start, end) covering the local header (name and extra field at most `header_slack`) and the data."""
        a = self.starts[e.disk] + e.local_off
        return a, a + 30 + e.csize + header_slack

    def part_of(self, pos: int) -> int:
        lo, hi = 0, len(self.parts)   # largest idx with starts[idx] <= pos
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if self.starts[mid] <= pos:
                lo = mid
            else:
                hi = mid
        return lo


class PartCache:
    """Downloads the needed parts in order into `cache_dir`, at most `window` present at once; deleted on release."""

    def __init__(self, src: SplitZipSource, needed: list[int], cache_dir: str, workers: int = 8, window: int = 16, log=print):
        self.src, self.needed, self.dir = src, needed, Path(cache_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.sem = threading.Semaphore(window)
        self.futures: dict[int, object] = {}
        self.ready = threading.Condition()
        self.pool = ThreadPoolExecutor(max_workers=workers)
        self.log = log
        self.released: set[int] = set()
        self.bytes_done = 0
        self.t0 = time.time()
        threading.Thread(target=self._produce, daemon=True).start()

    def _produce(self):
        for idx in self.needed:
            self.sem.acquire()
            fut = self.pool.submit(self._download, idx)
            with self.ready:
                self.futures[idx] = fut
                self.ready.notify_all()

    def _download(self, idx: int) -> str:
        p = self.src.parts[idx]
        dest = self.dir / p["path"]
        tmp = dest.with_suffix(dest.suffix + ".partial")
        for attempt in range(8):
            try:
                h = hashlib.sha256()
                n = 0
                with urllib.request.urlopen(self.src.url(idx), timeout=120) as r, open(tmp, "wb") as f:
                    while True:
                        b = r.read(CHUNK)
                        if not b:
                            break
                        h.update(b); f.write(b); n += len(b)
                if n != p["size"] or h.hexdigest() != p["sha256"]:
                    raise IOError(f"{p['path']}: size {n}/{p['size']} or sha256 mismatch")
                os.replace(tmp, dest)
                self.bytes_done += n
                return str(dest)
            except Exception as exc:
                if attempt == 7:
                    raise
                self.log(f"retry {p['path']} ({type(exc).__name__}: {exc})")
                time.sleep(min(60, 2 ** attempt))
        raise IOError(p["path"])

    def path(self, idx: int) -> str:
        with self.ready:
            while idx not in self.futures:
                self.ready.wait()
            fut = self.futures[idx]
        return fut.result()

    def release_below(self, idx: int, strict: bool = True):
        with self.ready:
            todo = [(j, f) for j, f in self.futures.items() if j < idx and j not in self.released]
        for j, fut in todo:
            try:
                os.remove(fut.result())
            except Exception:
                if strict:
                    raise
            self.released.add(j)
            self.sem.release()

    def close(self):
        self.release_below(1 << 60, strict=False)
        self.pool.shutdown(wait=True, cancel_futures=True)


def _read(cache: PartCache, src: SplitZipSource, start: int, length: int):
    """Yield the bytes [start, start + length) of the concatenated parts in pieces."""
    pos, end = start, start + length
    while pos < end:
        idx = src.part_of(pos)
        off = pos - src.starts[idx]
        n = min(end, src.starts[idx + 1]) - pos
        with open(cache.path(idx), "rb") as f:
            f.seek(off)
            while n > 0:
                b = f.read(min(CHUNK, n))
                if not b:
                    raise IOError(f"short read in part {idx}")
                yield b
                pos += len(b); n -= len(b)


def extract(src: SplitZipSource, wanted: list[Entry], dest_root: str, cache_dir: str, workers: int = 8, window: int = 16, log=print) -> list[dict]:
    """Extract `wanted` (no directories) under dest_root, checking CRC-32 and size; returns one receipt per file."""
    wanted = sorted(wanted, key=lambda e: src.starts[e.disk] + e.local_off)
    spans = [src.abs_span(e) for e in wanted]
    needed = sorted({j for a, b in spans for j in range(src.part_of(a), src.part_of(min(b, src.starts[-1]) - 1) + 1)})
    log(f"{len(wanted)} files, {len(needed)}/{len(src.parts)} parts ({sum(src.parts[j]['size'] for j in needed) / 1e9:.1f} GB)")
    cache = PartCache(src, needed, cache_dir, workers=workers, window=window, log=log)
    receipts, root, t0 = [], Path(dest_root).resolve(), time.time()
    try:
        for k, e in enumerate(wanted):
            if e.flags & 1 or e.method not in (0, 8):
                raise ValueError(f"{e.name}: encrypted or unsupported method {e.method}")
            out = (root / e.name).resolve()
            if root not in out.parents:
                raise ValueError(f"unsafe name {e.name!r}")
            a = src.starts[e.disk] + e.local_off
            head = b"".join(_read(cache, src, a, 30))
            sig, _, _, _, _, _, _, _, _, nlen, xlen = struct.unpack("<IHHHHHIIIHH", head)
            if sig != 0x04034B50:
                raise ValueError(f"{e.name}: no local header at {a}")
            out.parent.mkdir(parents=True, exist_ok=True)
            tmp = out.with_name(out.name + ".partial")
            crc, n = 0, 0
            dec = zlib.decompressobj(-15) if e.method == 8 else None
            with open(tmp, "wb") as f:
                for b in _read(cache, src, a + 30 + nlen + xlen, e.csize):
                    if dec is not None:
                        b = dec.decompress(b)
                    crc = zlib.crc32(b, crc); n += len(b); f.write(b)
                if dec is not None:
                    b = dec.flush()
                    crc = zlib.crc32(b, crc); n += len(b); f.write(b)
            if n != e.usize or (crc & 0xFFFFFFFF) != e.crc:
                raise IOError(f"{e.name}: size {n}/{e.usize} or CRC mismatch")
            os.replace(tmp, out)
            receipts.append({"name": e.name, "size": n, "crc32": f"{e.crc:08x}"})
            if k + 1 < len(wanted):
                cache.release_below(src.part_of(spans[k + 1][0]))
            if (k + 1) % 2000 == 0:
                log(f"{k + 1}/{len(wanted)} files, {cache.bytes_done / 1e9:.1f} GB downloaded, {time.time() - t0:.0f}s")
    finally:
        cache.close()
    return receipts
