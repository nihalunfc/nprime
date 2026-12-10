"""Fetch the K2 archive files from NOAA/NCEI (run in CI; the sandbox cannot reach NOAA)."""
import json, os, sys, urllib.request, tarfile, io, base64, gzip
OUT = sys.argv[1]
os.makedirs(OUT, exist_ok=True)
P = "https://www.ncei.noaa.gov/pub/data/paleo/"
FILES = ["icecore/greenland/summit/ngrip/gicc05-60ka-20yr.txt",
         "icecore/greenland/summit/ngrip/gicc05-20yr.txt",
         "icecore/greenland/summit/ngrip/gicc05-holocene-20yr.txt",
         "icecore/greenland/summit/ngrip/gicc05-match-points.txt",
         "icecore/greenland/summit/ngrip/gicc05adolphi2016.txt",
         "icecore/greenland/summit/ngrip/vinther2006-gicc05-holocene-dye-20yr-noaa.txt",
         "icecore/greenland/summit/ngrip/vinther2006-gicc05-holocene-grip-20yr-noaa.txt",
         "icecore/greenland/summit/ngrip/vinther2006-gicc05-holocene-ngrip-20yr-noaa.txt",
         "icecore/greenland/adolphi2018gicc05-u-th.txt",
         "icecore/antarctica/wais-wd2014agemodel.txt",
         "icecore/antarctica/sp19tiepoints.txt",
         "icecore/antarctica/sp19age.txt"]
STUDIES = [24530, 17835, 20246, 21092, 25631, 15536, 27690]
def get(u, n=30):
    with urllib.request.urlopen(u, timeout=n) as r:
        return r.read()
def study_files(sid):
    j = json.loads(get(f"https://www.ncei.noaa.gov/access/paleo-search/study/search.json?NOAAStudyId={sid}"))
    out = []
    for s in j.get("study", []):
        for site in s.get("site", []):
            for pd in site.get("paleoData", []):
                for f in pd.get("dataFile", []):
                    u = f.get("fileUrl", "")
                    if u.endswith(".txt"):
                        out.append(u)
    return out
listing = {}
for d in ["icecore/antarctica/synchronization/", "icecore/greenland/summit/gisp2/"]:
    try:
        listing[d] = get(P + d).decode(errors="replace")
    except Exception as e:
        listing[d] = str(e)
urls = [P + f for f in FILES]
for sid in STUDIES:
    try:
        urls += study_files(sid)
    except Exception as e:
        print("study", sid, e)
# varve studies (fixed rule: every hit of NOAA search 'varve' and 'varved')
vs = set()
for q in ["varve", "varved"]:
    j = json.loads(get(f"https://www.ncei.noaa.gov/access/paleo-search/study/search.json?searchText={q}&limit=200"))
    for s in j.get("study", []):
        if s.get("NOAAStudyId"):
            vs.add(int(s["NOAAStudyId"]))
print("varve studies", len(vs))
vurls = []
for sid in sorted(vs):
    try:
        vurls += [(sid, u) for u in study_files(sid)]
    except Exception as e:
        print("vstudy", sid, e)
json.dump({"listing": listing, "varve": vurls}, open(os.path.join(OUT, "index.json"), "w"))
seen = set()
for u in urls + [u for _, u in vurls]:
    if u in seen: continue
    seen.add(u)
    name = u.split("/")[-1]
    try:
        b = get(u, 60)
        if len(b) > 3_000_000:
            print("skip big", u, len(b)); continue
        open(os.path.join(OUT, name), "wb").write(b)
        print("ok", len(b), u)
    except Exception as e:
        print("fail", u, e)
