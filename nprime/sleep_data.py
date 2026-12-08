"""Fetch units + scored sleep states from DANDI:000061 and DANDI:001695 into small .npz files."""
import json
import os
import urllib.request

import numpy as np

S3 = "https://dandiarchive.s3.amazonaws.com/"
SETS = ("000061", "001695")


def assets(ds):
    with urllib.request.urlopen(f"{S3}dandisets/{ds}/draft/assets.jsonld") as r:
        a = json.load(r)
    return {x["path"].split("/")[-1].replace(".nwb", ""): [u for u in x["contentUrl"] if "s3" in u][0] for x in a}


def extract(ds, url, out):
    import h5py
    import remfile
    f = h5py.File(remfile.File(url, verbose=False), "r")
    dec = lambda x: x.decode() if isinstance(x, bytes) else str(x)
    if "units" not in f:
        return False
    u = f["units"]
    if ds == "000061":
        # Rat11 files: units/location + processing/behavior/states; Rat08-10 files: units/region +
        # processing/behavior/sleep_states_buzcode (the lab's standard scoring)
        col = "location" if "location" in u else "region"
        area = np.array([dec(x) for x in u[col][:]])
        b = f["processing/behavior"]
        g = b["states"] if "states" in b else b["sleep_states_buzcode"]
        lab = np.array([dec(x) for x in g["label"][:]])
        lab = np.array([{"Awake": "wake", "Non-REM": "nrem", "REM": "rem", "WAKEstate": "wake",
                         "NREMstate": "nrem", "REMstate": "rem"}.get(x, x) for x in lab])
        st0, st1 = g["start_time"][:].astype(float), g["stop_time"][:].astype(float)
    else:
        area = np.array([dec(x) for x in u["cell_area"][:]])
        g = f["intervals/SleepStates"]
        lab = np.array([dec(x).lower() for x in g["state"][:]])
        st0, st1 = g["start_time"][:].astype(float), g["stop_time"][:].astype(float)
        keep = np.isin(lab, ["wake", "nrem", "rem"])
        lab, st0, st1 = lab[keep], st0[keep], st1[keep]
    si = u["spike_times_index"][:]
    starts = np.r_[0, si[:-1]]
    allst = u["spike_times"][:]
    np.savez_compressed(out, area=area, **{f"s_{i}": allst[starts[i]:si[i]] for i in range(len(si))},
                        n_units=len(si), st_label=lab, st_start=st0, st_stop=st1)
    return True


def fetch(cache, log=print):
    os.makedirs(cache, exist_ok=True)
    paths = []
    for ds in SETS:
        for name, url in sorted(assets(ds).items()):
            p = os.path.join(cache, f"{ds}_{name}.npz")
            if os.path.exists(p + ".none"):
                continue
            if not os.path.exists(p):
                try:
                    if not extract(ds, url, p):
                        open(p + ".none", "w").close()
                        continue
                    log(f"[G5] {ds} {name}")
                except Exception as ex:
                    log(f"[G5] {ds} {name}: failed ({ex!r})")
                    continue
            paths.append(p)
    return paths


if __name__ == "__main__":
    import sys
    print(len(fetch(sys.argv[1])))
