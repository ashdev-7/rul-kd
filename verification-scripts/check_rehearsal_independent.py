"""Independent check of the section 19 rehearsal: reads raw run JSONs only (no teacher_search / teacher_report
functions) and re-derives the tuning choice, the confirmation set and the 19.5 decision from the protocol text."""
import glob
import json
import os
import statistics as st
import sys

OUT = sys.argv[1]
BUDGET = tuple(int(x) for x in sys.argv[2:4]) if len(sys.argv) > 2 else (1, 1)
runs = []
for p in glob.glob(os.path.join(OUT, "*.json")):
    b = os.path.basename(p)
    if not b.startswith("FD00"):
        continue
    with open(p) as f:
        r = json.load(f)
    r["name"] = b[:-5]
    runs.append(r)
s19 = [r for r in runs if (r["cfg"]["max_epochs"], r["cfg"]["patience"]) == BUDGET]
print("section 19 runs found by budget:", len(s19))
assert all(r["cfg"]["arm"] == "alone" and r["cfg"]["alpha"] == 0 and r["cfg"]["beta"] == 0 for r in s19)
assert all(r["cfg"]["noise"] is None or r["cfg"]["noise"] in (0.05, 0.1, 0.2) for r in s19)

with open(os.path.join(OUT, "configs_frozen_teacher.json")) as f:
    frozen = json.load(f)["settings"]


def key(r):
    c = r["cfg"]
    return (round(r["val_rmse"], 6), c["lr"], c["dropout"], c["wd"], c["noise"] or 0.0)


bad = 0
for ds in ("FD001", "FD002"):
    for m in ("T", "D", "A", "B", "C"):
        t = [r for r in s19 if r["cfg"]["dataset"] == ds and r["cfg"]["model"] == m and r["cfg"]["seed"] == 0]
        # step 1: 3 lr x 3 dropout at wd 1e-2, no noise
        s1 = [r for r in t if r["cfg"]["wd"] == 1e-2 and r["cfg"]["noise"] is None]
        assert sorted((r["cfg"]["lr"], r["cfg"]["dropout"]) for r in s1) == sorted(
            (lr, p) for lr in (1e-3, 3e-4, 1e-4) for p in (0.1, 0.3, 0.5)), (ds, m)
        b1 = min(s1, key=key)
        same = lambda r, b: r["cfg"]["lr"] == b["cfg"]["lr"] and r["cfg"]["dropout"] == b["cfg"]["dropout"]
        s2 = [r for r in t if r["cfg"]["wd"] in (1e-1, 1.0) and r["cfg"]["noise"] is None and same(r, b1)]
        assert len(s2) == 2, (ds, m)
        b2 = min([b1] + s2, key=key)
        s3 = [r for r in t if r["cfg"]["noise"] is not None and r["cfg"]["wd"] == b2["cfg"]["wd"] and same(r, b2)]
        assert sorted(r["cfg"]["noise"] for r in s3) == [0.05, 0.1, 0.2], (ds, m)
        assert len(t) == 14, (ds, m, len(t))
        b3 = min([b2] + s3, key=key)
        mine = {k: b3["cfg"][k] for k in ("lr", "dropout", "wd", "noise")}
        if mine != frozen[ds][m]:
            bad += 1
            print("MISMATCH", ds, m, mine, frozen[ds][m])
print("tuning choices re-derived; mismatches:", bad)

# confirmation: seeds 1-5 at the frozen settings, 50 runs
conf = [r for r in s19 if r["cfg"]["seed"] != 0]
assert len(conf) == 50 and len(s19) == 190
for r in conf:
    c = r["cfg"]
    assert {k: c[k] for k in ("lr", "dropout", "wd", "noise")} == frozen[c["dataset"]][c["model"]], r["name"]
print("confirmation runs: 50, all at frozen settings, seeds",
      sorted({r["cfg"]["seed"] for r in conf}))

# 19.5 decision from raw values
for ds in ("FD001", "FD002"):
    v = {m: {r["cfg"]["seed"]: r["val_rmse"] for r in conf if r["cfg"]["dataset"] == ds and r["cfg"]["model"] == m}
         for m in ("T", "D", "A", "B", "C")}
    mean = {m: st.mean(v[m].values()) for m in v}
    s_star = min("DABC", key=lambda m: (round(mean[m], 6), "TDABC".index(m)))
    sd = st.stdev(v[s_star].values())
    margin = max(0.3, sd)
    lead = mean[s_star] - mean["T"]
    wins = sum(v["T"][s] < v[s_star][s] for s in (1, 2, 3, 4, 5))
    print(ds, "T %.3f  S*=%s %.3f sd %.3f  margin %.3f  lead %.3f  wins %d  -> %s" % (
        mean["T"], s_star, mean[s_star], sd, margin, lead, wins,
        "established" if lead >= margin and wins >= 4 else "not established"))
