"""Study SE1 data: fetch units + scored sleep states (DANDI:000056, 000041) and channel-level
spike detections of developing cortical cultures (DANDI:002020) into small .npz files.

Pre-registration: docs/research/SLEEP_EMERGENCE_PREREG.md.
"""
import json
import os
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np

S3 = "https://dandiarchive.s3.amazonaws.com/"
VERSIONS = {"000056": "0.261106.1949", "000041": "0.261104.0300", "002020": "0.261004.1410"}
STATE_MAP = {"WAKEstate": "wake", "NREMstate": "nrem", "REMstate": "rem",
             "Awake": "wake", "Non-REM": "nrem", "REM": "rem"}


def assets(ds):
    with urllib.request.urlopen(f"{S3}dandisets/{ds}/{VERSIONS[ds]}/assets.jsonld") as r:
        a = json.load(r)
    return {x["path"].split("/")[-1].replace(".nwb", ""): [u for u in x["contentUrl"] if "s3" in u][0] for x in a}


def _dec(x):
    return x.decode() if isinstance(x, bytes) else str(x)


def extract_sleep(ds, url, out):
    import h5py
    import remfile
    f = h5py.File(remfile.File(url, verbose=False), "r")
    if "units" not in f:
        return False
    u = f["units"]
    if ds == "000056":
        area = np.array([_dec(x) for x in u["region"][:]])
        key = "sleep_states_buzcode"
    else:
        area = np.array([f"shank{int(x)}" for x in u["shank"][:]])
        key = "sleep_states"
    b = f["processing/behavior"]
    if key not in b:
        return False
    g = b[key]
    lab = np.array([STATE_MAP.get(_dec(x), _dec(x)) for x in g["label"][:]])
    st0, st1 = g["start_time"][:].astype(float), g["stop_time"][:].astype(float)
    si = u["spike_times_index"][:]
    starts = np.r_[0, si[:-1]]
    allst = u["spike_times"][:]
    np.savez_compressed(out, area=area, **{f"s_{i}": allst[starts[i]:si[i]] for i in range(len(si))},
                        n_units=len(si), st_label=lab, st_start=st0, st_stop=st1)
    return True


def extract_culture(url, out):
    import h5py
    import remfile
    f = h5py.File(remfile.File(url, verbose=False), "r")
    d = f["processing/ecephys/detected_spikes"]
    ch = d["source_channel"][:]
    t = d["time_from_first_spike_seconds"][:]
    m = f["processing/ecephys/source_mapping"]
    mch, mx, my = m["source_channel"][:], m["source_x"][:], m["source_y"][:]
    np.savez_compressed(out, ch=ch.astype(np.int32), t=t.astype(np.float64), map_ch=mch, map_x=mx, map_y=my,
                        session=_dec(f["session_id"][()]) if "session_id" in f else "")
    return True


def fetch(cache, sets=("000056", "000041", "002020"), log=print, workers=8):
    os.makedirs(cache, exist_ok=True)
    jobs = []
    for ds in sets:
        for name, url in sorted(assets(ds).items()):
            jobs.append((ds, name, url, os.path.join(cache, f"{ds}_{name}.npz")))

    def one(job):
        ds, name, url, p = job
        if os.path.exists(p + ".none"):
            return None
        if not os.path.exists(p):
            try:
                ok = extract_culture(url, p + ".tmp.npz") if ds == "002020" else extract_sleep(ds, url, p + ".tmp.npz")
                if not ok:
                    open(p + ".none", "w").close()
                    return None
                os.replace(p + ".tmp.npz", p)
                log(f"[SE1] {ds} {name}")
            except Exception as ex:
                log(f"[SE1] {ds} {name}: failed ({ex!r})")
                return None
        return p

    with ThreadPoolExecutor(workers) as ex:
        return [p for p in ex.map(one, jobs) if p]


if __name__ == "__main__":
    import sys
    print(len(fetch(sys.argv[1], tuple(sys.argv[2:]) or ("000056", "000041", "002020"))))
