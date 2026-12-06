"""Gap-byte prime store.

Format (one file per chunk ``chunk_XXXXX.npg``)::

    magic   8 bytes  b"NPRIME01"
    lo      u64      chunk covers primes p with lo <= p < hi
    hi      u64
    first   u64      first odd prime in chunk (0 if none)
    count   u64      number of odd primes in chunk
    payload count-1 bytes: (p[i+1] - p[i]) // 2

The prime 2 is implicit. All prime gaps below ~1.3e12... are < 512, so one
byte of half-gap is enough for every stored tier (asserted on write).
A ``manifest.json`` holds per-chunk SHA-256 digests and pi(hi) so any
regenerated store can be compared with the reference bit for bit.
"""
from __future__ import annotations

import hashlib
import json
import os
import struct
import numpy as np

from .sieve import primes_between
from .known import PI_POW10

MAGIC = b"NPRIME01"
HDR = struct.Struct("<8sQQQQ")


def write_store(path: str, limit: int, chunk: int = 10**8, log=print) -> dict:
    os.makedirs(path, exist_ok=True)
    manifest = {"format": "NPRIME01", "limit": int(limit), "chunk": int(chunk), "chunks": []}
    running = 1  # count the prime 2
    lo = 0
    i = 0
    while lo < limit:
        hi = min(lo + chunk, limit)
        p = primes_between(max(lo, 3), hi)
        if p.size:
            g = np.diff(p) // 2
            assert g.size == 0 or g.max() < 256, "half-gap overflow"
            payload = g.astype(np.uint8).tobytes()
            first = int(p[0])
        else:
            payload, first = b"", 0
        hdr = HDR.pack(MAGIC, lo, hi, first, int(p.size))
        fn = f"chunk_{i:05d}.npg"
        with open(os.path.join(path, fn), "wb") as f:
            f.write(hdr)
            f.write(payload)
        running += int(p.size)
        manifest["chunks"].append({"file": fn, "lo": lo, "hi": hi, "count": int(p.size),
                                   "pi_hi_minus_1": running,
                                   "sha256": hashlib.sha256(hdr + payload).hexdigest()})
        log(f"  chunk {i}: [{lo:,}, {hi:,})  {p.size:,} primes  pi={running:,}")
        lo = hi
        i += 1
    with open(os.path.join(path, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1)
    return manifest


def read_chunk(fn: str) -> np.ndarray:
    with open(fn, "rb") as f:
        magic, lo, hi, first, count = HDR.unpack(f.read(HDR.size))
        assert magic == MAGIC
        g = np.frombuffer(f.read(), dtype=np.uint8)
    if count == 0:
        return np.zeros(0, np.int64)
    out = np.empty(count, np.int64)
    out[0] = first
    np.cumsum(g.astype(np.int64) * 2, out=out[1:])
    out[1:] += first
    return out


def load_primes(path: str, upto: int | None = None) -> np.ndarray:
    m = json.load(open(os.path.join(path, "manifest.json")))
    parts = [np.array([2], np.int64)]
    for c in m["chunks"]:
        if upto is not None and c["lo"] >= upto:
            break
        parts.append(read_chunk(os.path.join(path, c["file"])))
    p = np.concatenate(parts)
    return p if upto is None else p[p < upto]


def verify_store(path: str, log=print) -> bool:
    """Check digests and every pi(10^k) boundary against published values."""
    m = json.load(open(os.path.join(path, "manifest.json")))
    ok = True
    for c in m["chunks"]:
        data = open(os.path.join(path, c["file"]), "rb").read()
        if hashlib.sha256(data).hexdigest() != c["sha256"]:
            log(f"  DIGEST MISMATCH {c['file']}")
            ok = False
        hi = c["hi"]
        k = round(np.log10(hi)) if hi > 0 else 0
        if 10**k == hi and k in PI_POW10:
            good = PI_POW10[k] == c["pi_hi_minus_1"]
            ok &= good
            log(f"  pi(10^{k}) = {c['pi_hi_minus_1']:,}  published {PI_POW10[k]:,}  {'OK' if good else 'FAIL'}")
    return ok
