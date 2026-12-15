"""Study AI1: do abilities in AI models switch on at one nat?

Collective information of an answer made of L parts (digits, bits, copied
tokens): C = KL(P(K) || P_perp(K)), K = number of correct parts, P_perp =
law of K when every part is correct independently with its own accuracy
(Poisson-binomial). Debiased by the mean over column-shuffled copies.
Pre-registration: docs/research/AI_ONSET_PREREG.md.

Run:  python -m nprime.ai_onset train --family add|grok|ind --out DIR
      python -m nprime.ai_onset bigbench --tar arithmetic.tar --out DIR
      python -m nprime.ai_onset pythia --root pythia/evals/pythia-v1 --out DIR
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time

import numpy as np

# ---------------------------------------------------------------- measure


def poisson_binomial(q):
    p = np.zeros(len(q) + 1)
    p[0] = 1.0
    for qi in q:
        p[1:] = p[1:] * (1 - qi) + p[:-1] * qi
        p[0] *= (1 - qi)
    return p


def _kl(p, r):
    m = p > 0
    rr = np.maximum(r[m], 1e-300)
    return float(np.sum(p[m] * np.log(p[m] / rr)))


def c_raw(z):
    """Plug-in collective information of K = row sums of a 0/1 matrix z."""
    z = np.asarray(z, dtype=np.int8)
    n, L = z.shape
    K = z.sum(1)
    pk = np.bincount(K, minlength=L + 1) / n
    q = z.mean(0)
    return _kl(pk, poisson_binomial(q))


def c_strat_raw(z, strata):
    """Same, with the independent-parts null built within each stratum."""
    z = np.asarray(z, dtype=np.int8)
    n, L = z.shape
    K = z.sum(1)
    pk = np.bincount(K, minlength=L + 1) / n
    pn = np.zeros(L + 1)
    for s in np.unique(strata):
        m = strata == s
        pn += m.sum() / n * poisson_binomial(z[m].mean(0))
    return _kl(pk, pn)


def tc_raw(z):
    z = np.asarray(z, dtype=np.int64)
    n, L = z.shape
    codes = z @ (1 << np.arange(L))
    cnt = np.bincount(codes, minlength=1 << L) / n
    h = -np.sum(cnt[cnt > 0] * np.log(cnt[cnt > 0]))
    q = z.mean(0)
    hm = 0.0
    for qi in q:
        for x in (qi, 1 - qi):
            if x > 0:
                hm -= x * math.log(x)
    return hm - h


def _shuffle_cols(z, rng, strata=None):
    zs = z.copy()
    for j in range(z.shape[1]):
        if strata is None:
            zs[:, j] = z[rng.permutation(len(z)), j]
        else:
            for s in np.unique(strata):
                idx = np.where(strata == s)[0]
                zs[idx, j] = z[rng.permutation(idx), j]
    return zs


def measure(z, strata=None, nshuf=20, seed=0):
    """All pre-registered quantities for one item x part correctness matrix."""
    z = np.asarray(z, dtype=np.int8)
    rng = np.random.default_rng(seed)
    q = z.mean(0)
    em = float(np.mean(z.all(1)))
    raw = c_raw(z)
    fl = [c_raw(_shuffle_cols(z, rng)) for _ in range(nshuf)]
    tr = tc_raw(z)
    tfl = [tc_raw(_shuffle_cols(z, rng)) for _ in range(min(nshuf, 10))]
    out = dict(em=em, q=[float(x) for x in q], prod=float(np.prod(q)),
               gap=float(em - np.prod(q)), C_raw=raw, C_floor=float(np.mean(fl)),
               C_floor_sd=float(np.std(fl)), C=raw - float(np.mean(fl)),
               TC=tr - float(np.mean(tfl)))
    if strata is not None:
        sr = c_strat_raw(z, strata)
        sfl = [c_strat_raw(_shuffle_cols(z, rng, strata), strata) for _ in range(nshuf)]
        out.update(C_strat=sr - float(np.mean(sfl)))
    return out


def all_or_none_C(L, a):
    """C of a perfectly coupled ability: (L-1) H(a)."""
    if a <= 0 or a >= 1:
        return 0.0
    return (L - 1) * (-a * math.log(a) - (1 - a) * math.log(1 - a))


# ---------------------------------------------------------------- models


def _torch():
    import torch
    torch.set_num_threads(int(os.environ.get("AI_THREADS", "1")))
    return torch


def make_model(vocab, d, layers, heads, seqlen, out_dim=None, attn_only=False):
    torch = _torch()
    nn = torch.nn

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.ln1 = nn.LayerNorm(d)
            self.att = nn.MultiheadAttention(d, heads, batch_first=True)
            if not attn_only:
                self.ln2 = nn.LayerNorm(d)
                self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

        def forward(self, x, mask):
            h = self.ln1(x)
            x = x + self.att(h, h, h, attn_mask=mask, need_weights=False)[0]
            if not attn_only:
                x = x + self.mlp(self.ln2(x))
            return x

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.tok = nn.Embedding(vocab, d)
            self.pos = nn.Embedding(seqlen, d)
            self.blocks = nn.ModuleList([Block() for _ in range(layers)])
            self.ln = nn.LayerNorm(d)
            self.head = nn.Linear(d, out_dim or vocab)
            m = torch.triu(torch.ones(seqlen, seqlen, dtype=torch.bool), 1)
            self.register_buffer("mask", m)

        def forward(self, idx):
            T = idx.shape[1]
            x = self.tok(idx) + self.pos(torch.arange(T))[None]
            for b in self.blocks:
                x = b(x, self.mask[:T, :T])
            return self.head(self.ln(x))

    return Net()


# --- ADD: a+b, a,b in 0..999, answer 4 digits least significant first.
# tokens 0-9 digits, 10 '+', 11 '='. sequence: a(3, msd first) + b(3) = s0 s1 s2 s3


def add_data(pairs):
    a, b = pairs[:, 0], pairs[:, 1]
    s = a + b
    def dig(x, n, rev):
        d = np.stack([(x // 10 ** k) % 10 for k in range(n)], 1)
        return d if rev else d[:, ::-1]
    seq = np.concatenate([dig(a, 3, False), np.full((len(a), 1), 10), dig(b, 3, False),
                          np.full((len(a), 1), 11), dig(s, 4, True)], 1)
    carries = np.zeros(len(a), dtype=int)
    c = np.zeros(len(a), dtype=int)
    for k in range(3):
        t = (a // 10 ** k) % 10 + (b // 10 ** k) % 10 + c
        c = (t >= 10).astype(int)
        carries += c
    return seq.astype(np.int64), carries


def train_add(d, seed, steps=4000, every=40, log=print):
    torch = _torch()
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    allp = np.stack(np.meshgrid(np.arange(1000), np.arange(1000), indexing="ij"), -1).reshape(-1, 2)
    perm = rng.permutation(len(allp))
    train = allp[perm[: len(allp) // 2]]
    test = allp[perm[len(allp) // 2:][:2000]]
    Xte, car = add_data(test)
    Xte_t = torch.tensor(Xte)
    model = make_model(12, d, 2, 4, 12)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.1)
    hist = []
    for step in range(steps + 1):
        if step % every == 0:
            model.eval()
            with torch.no_grad():
                lg = model(Xte_t[:, :-1])
                pred = lg[:, 7:11].argmax(-1).numpy()
                z = (pred == Xte[:, 8:12]).astype(np.int8)
                # autoregressive greedy
                seq = Xte_t[:, :8].clone()
                for k in range(4):
                    nxt = model(seq)[:, -1].argmax(-1, keepdim=True)
                    seq = torch.cat([seq, nxt], 1)
                zar = (seq[:, 8:].numpy() == Xte[:, 8:12]).astype(np.int8)
            m = measure(z, strata=car, seed=step)
            mar = measure(zar, nshuf=10, seed=step)
            half = measure(z[:1000], nshuf=10, seed=step)
            hist.append(dict(step=step, tf=m, ar=dict(em=mar["em"], C=mar["C"], gap=mar["gap"]),
                             half_C=half["C"], loss=float(loss.item()) if step else None))
            if step % (every * 10) == 0:
                log(f"add d={d} s={seed} step={step} em={m['em']:.3f} C={m['C']:.3f} Cs={m['C_strat']:.3f}")
            model.train()
        if step == steps:
            break
        idx = rng.integers(0, len(train), 256)
        X = torch.tensor(add_data(train[idx])[0])
        lg = model(X[:, :-1])
        loss = torch.nn.functional.cross_entropy(lg[:, 7:11].reshape(-1, 12), X[:, 8:12].reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
    return dict(family="add", d=d, seed=seed, L=4, hist=hist)


# --- GROK: (a+b) mod 97, 7 sigmoid bit heads. tokens 0..96, 97 '='


def train_grok(seed, d=128, steps=15000, every=50, P=97, frac=0.3, log=print):
    torch = _torch()
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    allp = np.stack(np.meshgrid(np.arange(P), np.arange(P), indexing="ij"), -1).reshape(-1, 2)
    perm = rng.permutation(len(allp))
    ntr = int(frac * len(allp))
    tr, te = allp[perm[:ntr]], allp[perm[ntr:]]
    def mk(p):
        X = np.concatenate([p, np.full((len(p), 1), P)], 1)
        y = (p[:, 0] + p[:, 1]) % P
        bits = ((y[:, None] >> np.arange(7)) & 1)
        return torch.tensor(X), torch.tensor(bits, dtype=torch.float32), bits
    Xtr, Ytr, btr = mk(tr)
    Xte, Yte, bte = mk(te)
    model = make_model(P + 1, d, 1, 4, 3, out_dim=7)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1.0, betas=(0.9, 0.98))
    hist = []
    for step in range(steps + 1):
        if step % every == 0:
            model.eval()
            with torch.no_grad():
                zte = ((model(Xte)[:, -1] > 0).numpy() == bte).astype(np.int8)
                ztr = ((model(Xtr)[:, -1] > 0).numpy() == btr).astype(np.int8)
            m = measure(zte, seed=step)
            mt = measure(ztr, nshuf=10, seed=step)
            hist.append(dict(step=step, tf=m, train=dict(em=mt["em"], C=mt["C"])))
            if step % (every * 20) == 0:
                log(f"grok s={seed} step={step} tr={mt['em']:.3f} te={m['em']:.3f} C={m['C']:.3f}")
            model.train()
            if step >= 3000 and m["em"] > 0.995 and len(hist) > 40 and hist[-40]["tf"]["em"] > 0.995:
                break
        if step == steps:
            break
        lg = model(Xtr)[:, -1]
        loss = torch.nn.functional.binary_cross_entropy_with_logits(lg, Ytr)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return dict(family="grok", d=d, seed=seed, L=7, hist=hist)


# --- IND: 8 random tokens (vocab 64) then repeat; parts = repeat positions 2..8


def train_ind(seed, d=64, steps=3000, every=20, V=64, T=8, log=print):
    torch = _torch()
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    def batch(n, r):
        a = r.integers(0, V, (n, T))
        return torch.tensor(np.concatenate([a, a], 1))
    test = batch(2000, np.random.default_rng(10_000 + seed))
    tnp = test.numpy()
    model = make_model(V, d, 2, 2, 2 * T, attn_only=True)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.0)
    hist = []
    # repeated token j (1..T-1) of the second half is at position T+j, predicted at T+j-1
    pos_in = np.arange(T, 2 * T - 1)
    for step in range(steps + 1):
        if step % every == 0:
            model.eval()
            with torch.no_grad():
                pred = model(test[:, :-1])[:, pos_in].argmax(-1).numpy()
            z = (pred == tnp[:, pos_in + 1]).astype(np.int8)
            m = measure(z, seed=step)
            hist.append(dict(step=step, tf=m))
            if step % (every * 10) == 0:
                log(f"ind s={seed} step={step} em={m['em']:.3f} C={m['C']:.3f}")
            model.train()
        if step == steps:
            break
        X = batch(128, rng)
        lg = model(X[:, :-1])
        loss = torch.nn.functional.cross_entropy(lg.reshape(-1, V), X[:, 1:].reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
    return dict(family="ind", d=d, seed=seed, L=T - 1, hist=hist)


# --- SEL (positive control, amendment B): 6 bits, A(5), B(5), '=' -> A if parity 0 else B
# tokens 0-9 digits, 10/11 bits 0/1, 12 '='


def sel_batch(n, r):
    bits = r.integers(0, 2, (n, 6))
    A = r.integers(0, 10, (n, 5))
    B = r.integers(0, 10, (n, 5))
    par = bits.sum(1) % 2
    out = np.where(par[:, None] == 0, A, B)
    seq = np.concatenate([bits + 10, A, B, np.full((n, 1), 12), out], 1)
    return seq.astype(np.int64), par


def train_sel(seed, d=64, steps=3000, every=30, log=print):
    torch = _torch()
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    Xte, par = sel_batch(2000, np.random.default_rng(20_000 + seed))
    Xt = torch.tensor(Xte)
    model = make_model(13, d, 2, 4, 22)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.1)
    hist = []
    for step in range(steps + 1):
        if step % every == 0:
            model.eval()
            with torch.no_grad():
                pred = model(Xt[:, :-1])[:, 16:21].argmax(-1).numpy()
                seq = Xt[:, :17].clone()
                for k in range(5):
                    seq = torch.cat([seq, model(seq)[:, -1].argmax(-1, keepdim=True)], 1)
                par_out = seq[:, 17:].numpy()
            z = (pred == Xte[:, 17:22]).astype(np.int8)
            zar = (par_out == Xte[:, 17:22]).astype(np.int8)
            pickA = float(np.mean((par_out == Xte[:, 6:11]).all(1)))
            pickB = float(np.mean((par_out == Xte[:, 11:16]).all(1)))
            m = measure(z, seed=step)
            mar = measure(zar, seed=step)
            hist.append(dict(step=step, tf=m, ar=mar, pickA=pickA, pickB=pickB))
            if step % (every * 10) == 0:
                log(f"sel s={seed} step={step} em={m['em']:.3f} C={m['C']:.3f} ar_em={mar['em']:.3f} ar_C={mar['C']:.3f} A={pickA:.2f} B={pickB:.2f}")
            model.train()
        if step == steps:
            break
        X = torch.tensor(sel_batch(256, rng)[0])
        lg = model(X[:, :-1])
        loss = torch.nn.functional.cross_entropy(lg[:, 16:21].reshape(-1, 13), X[:, 17:22].reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
    return dict(family="sel", d=d, seed=seed, L=5, hist=hist)


def _job(args):
    fam, d, seed, out = args
    t0 = time.time()
    if fam == "add":
        r = train_add(d, seed)
    elif fam == "grok":
        r = train_grok(seed)
    elif fam == "sel":
        r = train_sel(seed)
    else:
        r = train_ind(seed)
    r["seconds"] = time.time() - t0
    fn = os.path.join(out, f"{fam}_d{d}_s{seed}.json")
    with open(fn, "w") as f:
        json.dump(r, f)
    print("done", fn, round(r["seconds"]), flush=True)
    return fn


def run_train(families, out, procs=4):
    from multiprocessing import Pool
    os.makedirs(out, exist_ok=True)
    jobs = []
    for fam in families:
        if fam == "add":
            jobs += [("add", d, s, out) for d in (32, 64, 128) for s in (0, 1, 2)]
        elif fam == "grok":
            jobs += [("grok", 128, s, out) for s in (0, 1, 2)]
        elif fam == "ind":
            jobs += [("ind", 64, s, out) for s in (0, 1, 2)]
        elif fam == "sel":
            jobs += [("sel", 64, s, out) for s in (0, 1, 2)]
    jobs = [j for j in jobs if not os.path.exists(os.path.join(out, f"{j[0]}_d{j[1]}_s{j[2]}.json"))]
    with Pool(procs) as p:
        list(p.imap_unordered(_job, jobs))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("--family", nargs="+", default=["add", "grok", "ind"])
    ap.add_argument("--out", default="ai_onset_runs")
    ap.add_argument("--procs", type=int, default=4)
    a = ap.parse_args()
    if a.cmd == "train":
        run_train(a.family, a.out, a.procs)


# ---------------------------------------------------------------- BIG-bench

BIGG_SIZES = ["2m", "16m", "53m", "125m", "244m", "422m", "1b", "2b", "4b", "8b", "27b", "128b"]
BIGG_PARAMS = {"2m": 2e6, "16m": 16e6, "53m": 53e6, "125m": 125e6, "244m": 244e6, "422m": 422e6,
               "1b": 1e9, "2b": 2e9, "4b": 4e9, "8b": 8e9, "27b": 27e9, "128b": 128e9}


def bb_parts(out, tgt, L):
    """Characters aligned from the right; a position both strings lack counts correct."""
    o, t = out.strip()[::-1], tgt.strip()[::-1]
    return [int((o[j] if j < len(o) else None) == (t[j] if j < len(t) else None)) for j in range(L)]


def bigbench(logdir, out, temp="0", nshuf=20):
    res = {}
    for size in BIGG_SIZES:
        fn = os.path.join(logdir, f"full-log_BIG-G_{size}_T={temp}.json")
        d = json.load(open(fn))
        for q in d["queries"]:
            if q["function"] != "generate_text":
                continue
            sub = q.get("task") or ""
            shots = q.get("shots")
            items = [(s["output"], list(s["targets"].keys())[0]) for s in q["samples"]]
            res.setdefault((sub, shots), {})[size] = items
    table = []
    for (sub, shots), bysize in sorted(res.items(), key=lambda x: (str(x[0][0]), str(x[0][1]))):
        L = max(len(t.strip()) for items in bysize.values() for _, t in items)
        rows = []
        for size in BIGG_SIZES:
            if size not in bysize:
                continue
            items = bysize[size]
            z = np.array([bb_parts(o, t, L) for o, t in items], dtype=np.int8)
            m = measure(z, nshuf=nshuf, seed=len(rows))
            em_str = float(np.mean([o.strip() == t.strip() for o, t in items]))
            rows.append(dict(size=size, params=BIGG_PARAMS[size], n=len(items), em_str=em_str, **m))
        table.append(dict(subtask=sub, shots=shots, L=L, rows=rows))
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, f"bigbench_T{temp}.json"), "w") as f:
        json.dump(table, f)
    return table


# ---------------------------------------------------------------- Pythia

PYTHIA_PARAMS = {"70m": 70426624, "160m": 162322944, "410m": 405334016, "1b": 1011781632,
                 "1.4b": 1414647808, "2.8b": 2775208960, "6.9b": 6857302016, "12b": 11846072320}
PYTHIA_TASKS = ["lambada_openai", "piqa", "winogrande", "wsc", "arc_easy", "arc_challenge",
                "sciq", "logiqa", "mmlu"]
TOKENS_PER_STEP = 2097152


def _logistic(x, lo, hi, x0, w):
    return lo + (hi - lo) / (1 + np.exp(-(x - x0) / w))


def _fit_logistic(x, y):
    from scipy.optimize import curve_fit
    best = None
    for x0 in np.linspace(x.min(), x.max(), 9):
        for w in (0.1, 0.3, 1.0):
            try:
                p, _ = curve_fit(_logistic, x, y, p0=[y.min(), y.max(), x0, w], maxfev=20000)
            except Exception:
                continue
            r = np.sum((y - _logistic(x, *p)) ** 2)
            if best is None or r < best[1]:
                best = (p, r)
    return best[0]


def pythia(root, out):
    import glob
    import re
    rows = []
    for size in PYTHIA_PARAMS:
        for var in ("", "-deduped"):
            for fn in glob.glob(os.path.join(root, f"pythia-{size}{var}", "zero-shot", "*.json")):
                st = int(re.search(r"step(\d+)", fn).group(1))
                r = json.load(open(fn))["results"]
                rec = dict(size=size, dedup=bool(var), step=st, params=PYTHIA_PARAMS[size],
                           compute=6.0 * PYTHIA_PARAMS[size] * st * TOKENS_PER_STEP)
                for t in PYTHIA_TASKS[:-1]:
                    if t in r:
                        rec[t] = r[t]["acc"]
                        rec[t + "_se"] = r[t]["acc_stderr"]
                mm = [v for k, v in r.items() if k.startswith("hendrycksTest-")]
                if len(mm) >= 50:
                    rec["mmlu"] = float(np.mean([v["acc"] for v in mm]))
                    rec["mmlu_se"] = float(np.sqrt(np.sum([v["acc_stderr"] ** 2 for v in mm])) / len(mm))
                if "lambada_openai" in r:
                    rec["lambada_ppl"] = r["lambada_openai"]["ppl"]
                rows.append(rec)
    res = dict(n_files=len(rows))
    # H7a
    L = [r for r in rows if r["step"] >= 1000 and "lambada_ppl" in r]
    x = np.log(np.array([r["lambada_ppl"] for r in L]))
    y = np.array([r["lambada_openai"] for r in L])
    p = _fit_logistic(x, y)
    r2 = 1 - np.sum((y - _logistic(x, *p)) ** 2) / np.sum((y - y.mean()) ** 2)
    res["H7a"] = dict(n=len(L), params=[float(v) for v in p], R2=float(r2), passed=bool(r2 >= 0.95),
                      points=[[float(a), float(b)] for a, b in zip(x, y)])
    # H7b
    tasks = {}
    for t in PYTHIA_TASKS:
        T = [r for r in rows if r["step"] > 0 and t in r]
        x = np.log10(np.array([r["compute"] for r in T]))
        y = np.array([r[t] for r in T])
        se = np.maximum(np.array([r[t + "_se"] for r in T]), 1e-4)
        p = _fit_logistic(x, y)
        z = (y - _logistic(x, *p)) / se
        r2 = 1 - np.sum((y - _logistic(x, *p)) ** 2) / np.sum((y - y.mean()) ** 2)
        tasks[t] = dict(n=len(T), params=[float(v) for v in p], R2=float(r2), max_abs_z=float(np.max(np.abs(z))),
                        n_over4=int(np.sum(np.abs(z) > 4)), smooth=bool(np.max(np.abs(z)) <= 4),
                        width_decades=float(4.39 * abs(p[3])),
                        points=[[float(a), float(b)] for a, b in zip(x, y)])
    nsm = sum(v["smooth"] for v in tasks.values())
    res["H7b"] = dict(tasks=tasks, n_smooth=nsm, passed=bool(nsm >= 0.8 * len(tasks)))
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "pythia.json"), "w") as f:
        json.dump(res, f)
    return res


# ---------------------------------------------------------------- verdicts


def run_verdict(r):
    """H1/H2/H3/H5 (+H4 for add) for one own-model run."""
    h = r["hist"]
    em = np.array([x["tf"]["em"] for x in h])
    C = np.array([x["tf"]["C"] for x in h])
    steps = np.array([x["step"] for x in h])
    out = dict(family=r["family"], d=r["d"], seed=r["seed"], L=r["L"],
               max_em=float(em.max()), crossed=bool(em.max() >= 0.5))
    win = (em >= 0.1) & (em <= 0.9)
    out["n_window"] = int(win.sum())
    out["maxC"] = float(C.max())
    out["maxC_window"] = float(C[win].max()) if win.any() else None
    out["H1"] = bool(win.any() and C[win].max() >= 1.0)
    out["H2_critique_holds"] = bool(out["crossed"] and C.max() < 1.0)
    i = int(np.argmax(C))
    out["step_maxC"] = int(steps[i])
    out["em_at_maxC"] = float(em[i])
    j = np.where(em >= 0.98)[0]
    out["C_at_em98"] = float(C[j[0]]) if len(j) else None
    out["H3"] = bool(out["H1"] and 0.2 <= em[i] <= 0.8 and (not len(j) or C[j[0]] < 1.0))
    k1 = np.where(C >= 1.0)[0]
    k2 = np.where(em >= 0.5)[0]
    out["step_C1"] = int(steps[k1[0]]) if len(k1) else None
    out["step_em50"] = int(steps[k2[0]]) if len(k2) else None
    out["H5"] = bool(len(k1) and len(k2) and steps[k1[0]] < steps[k2[0]])
    if "C_strat" in h[0]["tf"]:
        Cs = np.array([x["tf"]["C_strat"] for x in h])
        out["maxCs_window"] = float(Cs[win].max()) if win.any() else None
        out["H4"] = bool(win.any() and Cs[win].max() >= 1.0)
    if r["family"] == "add":
        ar_em = np.array([x["ar"]["em"] for x in h])
        ar_C = np.array([x["ar"]["C"] for x in h])
        out["ar_maxC"] = float(ar_C.max())
        out["ar_max_em"] = float(ar_em.max())
        hc = np.array([x["half_C"] for x in h])
        out["half_C_at_peak"] = float(hc[i])
        out["C_at_peak"] = float(C[i])
    if r["family"] == "grok":
        tr = np.array([x["train"]["em"] for x in h])
        k = np.where(tr >= 0.99)[0]
        out["step_train99"] = int(steps[k[0]]) if len(k) else None
        out["train_maxC"] = float(max(x["train"]["C"] for x in h))
    out["gap_max_abs"] = float(max(abs(x["tf"]["gap"]) for x in h))
    return out


def family_verdicts(runs):
    fam = {}
    for f in ("add", "grok", "ind", "sel"):
        rv = [run_verdict(r) for r in runs if r["family"] == f]
        if not rv:
            continue
        cr = [v for v in rv if v["crossed"]]
        h1 = [v for v in cr if v["H1"]]
        def frac(xs, key):
            return sum(bool(x[key]) for x in xs), len(xs)
        e = dict(runs=rv, n=len(rv), n_crossed=len(cr))
        e["H1"] = dict(zip(("k", "n"), frac(cr, "H1")))
        e["H1"]["passed"] = bool(cr and e["H1"]["k"] >= 2 / 3 * len(cr))
        e["H2"] = dict(zip(("k", "n"), frac(cr, "H2_critique_holds")))
        e["H2"]["critique_holds"] = bool(cr and e["H2"]["k"] >= 2 / 3 * len(cr))
        for H in ("H3", "H5") + (("H4",) if f == "add" else ()):
            k, n = frac(h1, H)
            e[H] = dict(k=k, n=n, passed=bool(n and k >= 2 / 3 * n))
        fam[f] = e
    return fam


def h6(table, shots=3):
    rows_out = []
    for e in table:
        if e["shots"] != shots:
            continue
        r = e["rows"]
        em = [x["em"] for x in r]
        for i in range(1, len(r)):
            if em[i - 1] < 0.5 <= em[i]:
                ok = r[i - 1]["C"] >= 1 or r[i]["C"] >= 1
                rows_out.append(dict(subtask=e["subtask"], below=r[i - 1]["size"], above=r[i]["size"],
                                     C_below=r[i - 1]["C"], C_above=r[i]["C"], ok=bool(ok)))
                break
    k = sum(x["ok"] for x in rows_out)
    return dict(crossings=rows_out, k=k, n=len(rows_out), passed=bool(rows_out and k >= len(rows_out) / 2))


def bb_copy_share(logdir, temp="0", shots=3):
    """Exploratory: how often the generated answer is the FIRST listed choice."""
    import re
    out = {}
    for size in BIGG_SIZES:
        d = json.load(open(os.path.join(logdir, f"full-log_BIG-G_{size}_T={temp}.json")))
        first = anyc = tot = right_first = right_notfirst = n_notfirst = 0
        for q in d["queries"]:
            if q["function"] != "generate_text" or q.get("shots") != shots:
                continue
            for s in q["samples"]:
                ch = re.findall(r"choice: (.*)", s["input"].split("Q:")[-1])
                o = s["output"].strip()
                t = list(s["targets"].keys())[0].strip()
                tot += 1
                first += bool(ch and o == ch[0].strip())
                anyc += o in [c.strip() for c in ch]
                if ch and ch[0].strip() == t:
                    right_first += o == t
                else:
                    n_notfirst += 1
                    right_notfirst += o == t
        out[size] = dict(n=tot, first_choice=first / tot, any_choice=anyc / tot,
                         em_when_target_not_first=right_notfirst / max(n_notfirst, 1))
    return out


def pythia_jumps(root):
    """Exploratory: largest jump between consecutive checkpoints of each model, in combined SE."""
    import glob
    import re
    out = []
    for size in PYTHIA_PARAMS:
        for var in ("", "-deduped"):
            fs = glob.glob(os.path.join(root, f"pythia-{size}{var}", "zero-shot", "*.json"))
            rec = sorted((int(re.search(r"step(\d+)", f).group(1)), json.load(open(f))["results"]) for f in fs)
            for t in PYTHIA_TASKS[:-1]:
                pts = [(s, r[t]["acc"], r[t]["acc_stderr"]) for s, r in rec if t in r]
                best = (0.0, None)
                for (s1, a1, e1), (s2, a2, e2) in zip(pts, pts[1:]):
                    z = (a2 - a1) / max(math.hypot(e1, e2), 1e-3)
                    if abs(z) > abs(best[0]):
                        best = (z, [s1, s2, a1, a2])
                out.append(dict(model=size + var, task=t, z=best[0], where=best[1]))
    big = [o for o in out if abs(o["z"]) > 4]
    at13 = [o for o in big if o["where"][:2] == [1000, 3000]]
    return dict(n_curves=len(out), n_jump4=len(big), n_jump4_1000_3000=len(at13),
                tasks_with_jumps=sorted(set(o["task"] for o in big)), curves=out)
