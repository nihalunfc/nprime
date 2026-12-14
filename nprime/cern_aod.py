"""Reader for ALICE Run 2 Pb-Pb AO2D files from CERN Open Data (study CE1).

Turns one AO2D.root (LHC15o, Pb-Pb 5.02 TeV, converted Run 2 data) into a compact per-event
summary: centrality, vertex, multiplicities, the selected charged tracks (phi, eta, pT, charge),
K0S / Lambda candidates from the ESD V0 list and Xi / Omega candidates from the cascade list.
Nothing here is committed as data: files are streamed from opendata.cern.ch, summarised and
deleted. Track selection follows the usual ALICE "global track" cuts as far as the AO2D content
allows (TPC+ITS refit, >= 70 crossed rows, chi2/cluster < 4, an SPD hit, DCA cuts).

V0 and cascade vertices are re-found here by intersecting the daughter helices in the
transverse plane (the AO2D V0 table carries only the daughter indices). The field sign of a run
is chosen as the one that gives the narrower K0S peak, and is reported.
"""
from __future__ import annotations

import numpy as np

M_PI, M_K, M_P = 0.13957039, 0.493677, 0.93827209
M_K0, M_LAM, M_XI, M_OM = 0.497611, 1.115683, 1.32171, 1.67245
BZ_T = 0.5
CM_PER_GEV = 100.0 / (0.299792458 * BZ_T)   # helix radius in cm for pT in GeV


def _globals(t):
    a = t["fAlpha"].astype(np.float64)
    x = t["fX"].astype(np.float64); y = t["fY"].astype(np.float64)
    ca, sa = np.cos(a), np.sin(a)
    gx = x * ca - y * sa; gy = x * sa + y * ca
    snp = np.clip(t["fSnp"].astype(np.float64), -0.999, 0.999)
    phi = np.arcsin(snp) + a
    inv = t["fSigned1Pt"].astype(np.float64)
    pt = 1.0 / np.maximum(np.abs(inv), 1e-6)
    q = np.sign(inv)
    tgl = t["fTgl"].astype(np.float64)
    eta = -np.log(np.tan(0.5 * (np.pi / 2 - np.arctan(tgl))))
    return gx, gy, t["fZ"].astype(np.float64), np.mod(phi, 2 * np.pi), pt, q, tgl, eta


def _helix_meet(x1, y1, f1, R1, s1, x2, y2, f2, R2, s2):
    """Closest transverse point of two circles (helix projections). s = +-1 is the turning sign.
    Returns the meeting point (x, y), the transverse distance, and the momentum angles there."""
    cx1 = x1 + s1 * R1 * np.sin(f1); cy1 = y1 - s1 * R1 * np.cos(f1)
    cx2 = x2 + s2 * R2 * np.sin(f2); cy2 = y2 - s2 * R2 * np.cos(f2)
    dx, dy = cx2 - cx1, cy2 - cy1
    d = np.hypot(dx, dy) + 1e-12
    ux, uy = dx / d, dy / d
    inter = (d <= R1 + R2) & (d >= np.abs(R1 - R2))
    a = (d * d + R1 * R1 - R2 * R2) / (2 * d)
    h = np.sqrt(np.clip(R1 * R1 - a * a, 0, None))
    # two candidates when circles cross
    px_a = cx1 + a * ux - h * uy; py_a = cy1 + a * uy + h * ux
    px_b = cx1 + a * ux + h * uy; py_b = cy1 + a * uy - h * ux
    # disjoint or nested: the point on the centre line between the two circles
    pxd = cx1 + np.where(d > R1 + R2, R1 + 0.5 * (d - R1 - R2), np.where(R1 >= R2, R1 - 0.5 * (R1 - R2 - d), -R1 + 0.5 * (R2 - R1 - d) * 0 - 0)) * ux
    pyd = cy1 + np.where(d > R1 + R2, R1 + 0.5 * (d - R1 - R2), np.where(R1 >= R2, R1 - 0.5 * (R1 - R2 - d), -R1)) * uy
    dist = np.where(inter, 0.0, np.where(d > R1 + R2, d - R1 - R2, np.abs(np.abs(R1 - R2) - d)))
    # choose the crossing nearer to the first track's start (decays happen within ~ a metre)
    ra = np.hypot(px_a - x1, py_a - y1) + np.hypot(px_a - x2, py_a - y2)
    rb = np.hypot(px_b - x1, py_b - y1) + np.hypot(px_b - x2, py_b - y2)
    use_a = ra <= rb
    px = np.where(inter, np.where(use_a, px_a, px_b), pxd)
    py = np.where(inter, np.where(use_a, py_a, py_b), pyd)
    # momentum angle on circle at the point: tangent, oriented by the turning sign
    g1 = np.arctan2(py - cy1, px - cx1) - s1 * np.pi / 2
    g2 = np.arctan2(py - cy2, px - cx2) - s2 * np.pi / 2
    return px, py, dist, g1, g2


def _arc(x0, y0, f0, R, s, px, py):
    """Signed transverse path length from (x0, y0) to (px, py) along the circle (forward > 0)."""
    cx = x0 + s * R * np.sin(f0); cy = y0 - s * R * np.cos(f0)
    a0 = np.arctan2(y0 - cy, x0 - cx); a1 = np.arctan2(py - cy, px - cx)
    da = np.mod((a1 - a0) * (-s) + np.pi, 2 * np.pi) - np.pi
    return da * R


def _mass(p1, p2, m1, m2):
    e = np.sqrt((p1 ** 2).sum(0) + m1 * m1) + np.sqrt((p2 ** 2).sum(0) + m2 * m2)
    p = p1 + p2
    return np.sqrt(np.clip(e * e - (p ** 2).sum(0), 0, None))


def v0_candidates(ip, ineg, T, pv, bsign):
    """Kinematics of V0 candidates for one field sign. T is the dict of per-track globals."""
    gx, gy, gz, phi, pt, q, tgl = (T[k] for k in ("gx", "gy", "gz", "phi", "pt", "q", "tgl"))
    R1 = pt[ip] * CM_PER_GEV; R2 = pt[ineg] * CM_PER_GEV
    s1 = q[ip] * bsign; s2 = q[ineg] * bsign
    px, py, dxy, g1, g2 = _helix_meet(gx[ip], gy[ip], phi[ip], R1, s1, gx[ineg], gy[ineg], phi[ineg], R2, s2)
    l1 = _arc(gx[ip], gy[ip], phi[ip], R1, s1, px, py); l2 = _arc(gx[ineg], gy[ineg], phi[ineg], R2, s2, px, py)
    z1 = gz[ip] + tgl[ip] * l1; z2 = gz[ineg] + tgl[ineg] * l2
    dca = np.hypot(dxy, z1 - z2)
    vz = 0.5 * (z1 + z2)
    P1 = np.stack([pt[ip] * np.cos(g1), pt[ip] * np.sin(g1), pt[ip] * tgl[ip]])
    P2 = np.stack([pt[ineg] * np.cos(g2), pt[ineg] * np.sin(g2), pt[ineg] * tgl[ineg]])
    P = P1 + P2
    rv = np.stack([px - pv[0], py - pv[1], vz - pv[2]])
    L = np.sqrt((rv ** 2).sum(0)) + 1e-9
    Pm = np.sqrt((P ** 2).sum(0)) + 1e-9
    cpa = (rv * P).sum(0) / (L * Pm)
    out = dict(mK0=_mass(P1, P2, M_PI, M_PI), mL=_mass(P1, P2, M_P, M_PI), mLb=_mass(P1, P2, M_PI, M_P),
               dca=dca, r=np.hypot(px, py), cpa=cpa, L=L, pt=np.hypot(P[0], P[1]),
               eta=np.arcsinh(P[2] / (np.hypot(P[0], P[1]) + 1e-9)), vx=px, vy=py, vz=vz, P=P,
               l1=l1, l2=l2)
    return out


def summarise(path, bsign=None, cascades=False):
    """Read one AO2D.root and return a dict of numpy arrays (per event, per track, per candidate)."""
    import uproot
    f = uproot.open(path)
    evs, trs, v0s, cas = [], [], [], []
    ev_off = 0
    for dname in [k for k in f.keys(recursive=False) if k.startswith("DF_")]:
        D = f[dname]
        col = D["O2collision_001"].arrays(["fPosX", "fPosY", "fPosZ", "fNumContrib", "fIndexBCs"], library="np")
        nc = len(col["fPosZ"])
        if nc == 0:
            continue
        cent = D["O2centrun2v0m"].arrays(library="np")["fCentRun2V0M"]
        bcinfo = D["O2run2bcinfo_001"].arrays(["fEventCuts"], library="np")["fEventCuts"]
        evcut = bcinfo[col["fIndexBCs"]]
        t = D["O2track"].arrays(library="np")
        e = D["O2trackextra_002"].arrays(["fFlags", "fTPCNClsFindable", "fTPCNClsFindableMinusCrossedRows",
                                          "fITSClusterSizes", "fTPCChi2NCl", "fTPCNClsFindableMinusFound"], library="np")
        ic = t["fIndexCollisions"].astype(np.int64)
        typ = t["fTrackType"]
        # tracklets (type 255): alpha = phi, tgl = eta
        tl = (typ == 255) & (ic >= 0)
        tl_eta = t["fTgl"][tl]; tl_ev = ic[tl]
        ntl05 = np.bincount(tl_ev[np.abs(tl_eta) < 0.5], minlength=nc)
        ntl10 = np.bincount(tl_ev[np.abs(tl_eta) < 1.0], minlength=nc)
        gl = (typ == 254)
        gx, gy, gz, phi, pt, q, tgl, eta = _globals(t)
        T = dict(gx=gx, gy=gy, gz=gz, phi=phi, pt=pt, q=q, tgl=tgl)
        icc = np.clip(ic, 0, nc - 1)
        dcaxy = np.hypot(gx - col["fPosX"][icc], gy - col["fPosY"][icc])
        dcaz = gz - col["fPosZ"][icc]
        fl = e["fFlags"].astype(np.int64)
        crossed = e["fTPCNClsFindable"].astype(int) - e["fTPCNClsFindableMinusCrossedRows"].astype(int)
        found = e["fTPCNClsFindable"].astype(int) - e["fTPCNClsFindableMinusFound"].astype(int)
        cs = e["fITSClusterSizes"].astype(np.int64)
        spd = ((cs & 0xF) > 0) | (((cs >> 4) & 0xF) > 0)
        good_tpc = gl & ((fl & 2) > 0) & (crossed >= 70) & (e["fTPCChi2NCl"] < 4) & (found >= 50) & (ic >= 0)
        sel = good_tpc & ((fl & 1) > 0) & spd & (dcaxy < 0.0105 + 0.035 / np.maximum(pt, 0.05) ** 1.1) & \
            (np.abs(dcaz) < 2.0) & (np.abs(eta) < 0.8) & (pt > 0.2) & (pt < 5.0)
        ntrk = np.bincount(ic[sel], minlength=nc)
        # TPC-only reference multiplicity (no ITS requirement), |eta|<0.8, used as a cross-check
        nref = np.bincount(ic[good_tpc & (np.abs(eta) < 0.8) & (pt > 0.2) & (dcaxy < 2.4) & (np.abs(dcaz) < 3.2)],
                           minlength=nc)
        evs.append(dict(cent=cent.astype(np.float32), vz=col["fPosZ"].astype(np.float32),
                        ncontrib=col["fNumContrib"].astype(np.int32), evcut=evcut.astype(np.int64),
                        ntl05=ntl05.astype(np.int32), ntl10=ntl10.astype(np.int32),
                        ntrk=ntrk.astype(np.int32), nref=nref.astype(np.int32)))
        trs.append(dict(ev=(ic[sel] + ev_off).astype(np.int32), phi=phi[sel].astype(np.float32),
                        eta=eta[sel].astype(np.float16), pt=pt[sel].astype(np.float16), q=q[sel].astype(np.int8)))
        # V0s: daughters must be good TPC tracks
        v = D["O2v0_002"].arrays(["fIndexCollisions", "fIndexTracks_Pos", "fIndexTracks_Neg"], library="np")
        vi = v["fIndexCollisions"].astype(np.int64); ip = v["fIndexTracks_Pos"].astype(np.int64); ineg = v["fIndexTracks_Neg"].astype(np.int64)
        ok = (vi >= 0) & (ip >= 0) & (ineg >= 0)
        vi, ip, ineg = vi[ok], ip[ok], ineg[ok]
        ok = good_tpc[ip] & good_tpc[ineg] & (np.abs(eta[ip]) < 0.8) & (np.abs(eta[ineg]) < 0.8)
        vi, ip, ineg = vi[ok], ip[ok], ineg[ok]
        pv = np.stack([col["fPosX"][vi], col["fPosY"][vi], col["fPosZ"][vi]])
        nsig = {}
        for sp, br in (("pi", "O2pidtpcpi"), ("pr", "O2pidtpcpr"), ("ka", "O2pidtpcka")):
            nsig[sp] = 0.1 * D[br].arrays(library="np")[[k for k in D[br].keys()][0]].astype(np.float32)  # O2 int8 store, 0.1 sigma bins
        res = {}
        for b in ((bsign,) if bsign else (1, -1)):
            res[b] = v0_candidates(ip, ineg, T, pv, b)
        if bsign is None:   # pick the field sign that gives the narrower K0S peak
            def width(r):
                m = r["mK0"][(r["dca"] < 0.5) & (r["cpa"] > 0.995) & (r["r"] > 0.5)]
                m = m[np.abs(m - M_K0) < 0.05]
                return np.sum(np.abs(m - M_K0) < 0.01) / max(len(m), 1)
            bsign = max(res, key=lambda b: width(res[b]))
        r = res[bsign]
        keep = (r["dca"] < 1.0) & (r["cpa"] > 0.98) & (r["r"] > 0.5) & (r["r"] < 100) & (np.abs(r["eta"]) < 0.8)
        v0s.append(dict(ev=(vi[keep] + ev_off).astype(np.int32), mK0=r["mK0"][keep].astype(np.float32),
                        mL=r["mL"][keep].astype(np.float32), mLb=r["mLb"][keep].astype(np.float32),
                        pt=r["pt"][keep].astype(np.float16), dca=r["dca"][keep].astype(np.float16),
                        cpa=r["cpa"][keep].astype(np.float32), r=r["r"][keep].astype(np.float16),
                        L=r["L"][keep].astype(np.float16),
                        pid_pos_pi=nsig["pi"][ip[keep]].astype(np.float16), pid_neg_pi=nsig["pi"][ineg[keep]].astype(np.float16),
                        pid_pos_pr=nsig["pr"][ip[keep]].astype(np.float16), pid_neg_pr=nsig["pr"][ineg[keep]].astype(np.float16)))
        # cascades: (V0 index, bachelor). Lambda from the V0 list; bachelor is a helix, Lambda a line.
        try:
            if not cascades:
                raise KeyError("cascades off")
            c = D["O2cascade_001"].arrays(library="np")
            civ = c["fIndexV0s"].astype(np.int64); cib = c["fIndexTracks"].astype(np.int64); cic = c["fIndexCollisions"].astype(np.int64)
            vall = D["O2v0_002"].arrays(["fIndexTracks_Pos", "fIndexTracks_Neg", "fIndexCollisions"], library="np")
            ok = (civ >= 0) & (cib >= 0) & (cic >= 0)
            civ, cib, cic = civ[ok], cib[ok], cic[ok]
            cp = vall["fIndexTracks_Pos"][civ].astype(np.int64); cn = vall["fIndexTracks_Neg"][civ].astype(np.int64)
            ok = (cp >= 0) & (cn >= 0) & good_tpc[cp] & good_tpc[cn] & good_tpc[cib] & (np.abs(eta[cib]) < 0.8)
            civ, cib, cic, cp, cn = civ[ok], cib[ok], cic[ok], cp[ok], cn[ok]
            pv = np.stack([col["fPosX"][cic], col["fPosY"][cic], col["fPosZ"][cic]])
            rv = v0_candidates(cp, cn, T, pv, bsign)
            # Lambda (or anti-Lambda) mass window, chosen by the bachelor charge (Xi- -> Lambda pi-)
            qb = q[cib]
            mlam = np.where(qb < 0, rv["mL"], rv["mLb"])
            okl = (np.abs(mlam - M_LAM) < 0.008) & (rv["dca"] < 1.0) & (rv["r"] > 1.0)
            # bachelor: momentum at its point of closest transverse approach to the V0 line
            Vp = np.stack([rv["vx"], rv["vy"], rv["vz"]]); Pv = rv["P"]
            Rb = pt[cib] * CM_PER_GEV; sb = qb * bsign
            # sample the bachelor helix around its start, find closest approach to the V0 line (coarse + fine)
            best_d = np.full(len(cib), np.inf); best_s = np.zeros(len(cib))
            for grid in (np.linspace(-5, 60, 66), None):
                if grid is None:
                    grid_s = best_s[:, None] + np.linspace(-1, 1, 41)[None, :]
                else:
                    grid_s = np.broadcast_to(grid, (len(cib), len(grid)))
                ang = phi[cib][:, None] - sb[:, None] * grid_s / Rb[:, None]
                cx = gx[cib] + sb * Rb * np.sin(phi[cib]); cy = gy[cib] - sb * Rb * np.cos(phi[cib])
                bx = cx[:, None] - sb[:, None] * Rb[:, None] * np.sin(ang)
                by = cy[:, None] + sb[:, None] * Rb[:, None] * np.cos(ang)
                bz = gz[cib][:, None] + tgl[cib][:, None] * grid_s
                u = Pv / (np.sqrt((Pv ** 2).sum(0)) + 1e-9)
                wx = bx - Vp[0][:, None]; wy = by - Vp[1][:, None]; wz = bz - Vp[2][:, None]
                tt = wx * u[0][:, None] + wy * u[1][:, None] + wz * u[2][:, None]
                dd = np.sqrt((wx - tt * u[0][:, None]) ** 2 + (wy - tt * u[1][:, None]) ** 2 + (wz - tt * u[2][:, None]) ** 2)
                j = np.argmin(dd, axis=1)
                best_d = dd[np.arange(len(cib)), j]; best_s = grid_s[np.arange(len(cib)), j]
            angb = phi[cib] - sb * best_s / Rb
            Pb = np.stack([pt[cib] * np.cos(angb), pt[cib] * np.sin(angb), pt[cib] * tgl[cib]])
            # Lambda four-momentum with the PDG mass
            mXi = _mass(Pv, Pb, M_LAM, M_PI); mOm = _mass(Pv, Pb, M_LAM, M_K)
            keep = okl & (best_d < 1.0)
            Ptot = Pv + Pb
            cas.append(dict(ev=(cic[keep] + ev_off).astype(np.int32), mXi=mXi[keep].astype(np.float32),
                            mOm=mOm[keep].astype(np.float32), q=qb[keep].astype(np.int8),
                            pt=np.hypot(Ptot[0], Ptot[1])[keep].astype(np.float16),
                            dca=best_d[keep].astype(np.float16),
                            pid_b_ka=nsig["ka"][cib[keep]].astype(np.float16),
                            pid_b_pi=nsig["pi"][cib[keep]].astype(np.float16)))
        except KeyError:
            pass
        ev_off += nc
    cat = lambda L: {k: np.concatenate([d[k] for d in L]) for k in L[0]} if L else {}
    return dict(ev=cat(evs), trk=cat(trs), v0=cat(v0s), cas=cat(cas), bsign=bsign)
