"""Grimm (Erdos #375) extension past 2.675e12 in resumable chunks of 2.5e10 (run: python -m nprime.erdos.grimm_extend)."""
import json, os, sys

from .grimm import verify
out = 'docs/results/erdos_grimm_ext_chunks.jsonl'
done = set()
if os.path.exists(out):
    done = {json.loads(l)['lo'] for l in open(out)}
C = 25_000_000_000
lo = 2_675_000_000_000
while lo < 5_000_000_000_000:
    if lo not in done:
        r = verify(lo, lo + C)
        with open(out, 'a') as f: f.write(json.dumps(r) + '\n')
        
    lo += C
