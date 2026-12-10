import shutil

import numpy as np
import pytest

from nprime.sieve import simple_sieve


@pytest.mark.skipif(shutil.which("cc") is None, reason="needs a C compiler")
def test_gaphist_matches_sieve():
    from nprime.primeclock_big import build, chunk
    exe = build()
    p = simple_sieve(3_000_100)
    for a, b in ((0, 1_000_000), (1_000_003, 3_000_001)):
        q = p[(p >= max(a, 7)) & (p < b)]
        r = chunk(exe, a, b)
        assert r["count"] == q.size and r["first"] == q[0] and r["last"] == q[-1]
        g, n = np.unique(np.diff(q), return_counts=True)
        assert r["hist"] == dict(zip(g.tolist(), n.tolist()))


def test_window_scan_joins_exactly():
    from nprime.forecasts_big import window_scan
    H = 10 ** 12
    a = window_scan(H, 2 * 10 ** 6, blk=10 ** 6, chunk=1 << 20)
    b = window_scan(H, 10 ** 6, blk=10 ** 6, chunk=1 << 20)
    c = window_scan(H + 10 ** 6, 10 ** 6, blk=10 ** 6, chunk=1 << 20)
    assert (a["hist"] == b["hist"] + c["hist"]).all()
    assert a["gmax"].tolist() == b["gmax"].tolist() + c["gmax"].tolist()
