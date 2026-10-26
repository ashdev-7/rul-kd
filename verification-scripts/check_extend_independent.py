"""Independent check of section 20: reads raw run JSONs and the two frozen files only (no rulkd imports) and
re-derives the extension (section 20.3-20.4), the confirmation set and the 19.5 decision on seeds 6-10.
    python check_extend_independent.py OUT MAX_EPOCHS PATIENCE"""
import glob
import json
import os
import statistics as st
import sys

OUT, BUDGET = sys.argv[1], (int(sys.argv[2]), int(sys.argv[3]))
# section 20.3 table, typed from the protocol text
LAD = {"noise": [None, 0.05, 0.1, 0.2, 0.3, 0.5, 0.8], "wd": [0.001, 0.01, 0.1, 1.0, 3.0, 10.0],
       "lr": [3e-05, 0.0001, 0.0003, 0.001, 0.002, 0.003, 0.005], "dropout": [0.0, 0.1, 0.3, 0.5, 0.7]}
LO = {"noise": None, "wd": 0.01, "lr": 0.0001, "dropout": 0.1}      # section 19 ranges (20.3 last column)
HI = {"noise": 0.2, "wd": 1.0, "lr": 0.001, "dropout": 0.5}
ORDER = ["noise", "wd", "lr", "dropout"]

runs = {}
for p in glob.glob(os.path.join(OUT, "FD00*.json")):
    r = json.load(open(p))
    c = r["cfg"]
    if (c["max_epochs"], c["patience"]) != BUDGET or c["arm"] != "alone" or c.get("teacher"):
        continue
    k = (c["dataset"], c["model"], c["seed"], c["lr"], c["dropout"], c["wd"], c.get("noise"))
    assert k not in runs, k
    runs[k] = r["val_rmse"]
start = json.load(open(os.path.join(OUT, "configs_frozen_teacher.json")))["settings"]
ext = json.load(open(os.path.join(OUT, "configs_frozen_extend.json")))


def val(ds, m, s, hp):
    return runs[(ds, m, s, hp["lr"], hp["dropout"], hp["wd"], hp["noise"])]


def score(ds, m, hp):
    return st.mean(val(ds, m, s, hp) for s in (0, 1, 2))


used, mism, steps_all = set(), 0, []
for ds in ("FD001", "FD002"):
    for m in ("T", "D", "A", "B", "C"):
        hp = dict(start[ds][m])
        best = score(ds, m, hp)
        for k in ORDER:
            d = 1 if hp[k] == HI[k] else (-1 if hp[k] == LO[k] and hp[k] is not None else 0)
            while d:
                i = LAD[k].index(hp[k]) + d
                if not 0 <= i < len(LAD[k]):
                    break
                cand = dict(hp, **{k: LAD[k][i]})
                s = score(ds, m, cand)
                for sd in (0, 1, 2):
                    used.add((ds, m, sd, cand["lr"], cand["dropout"], cand["wd"], cand["noise"]))
                ok = round(s, 6) < round(best, 6)
                steps_all.append((ds, m, k, LAD[k][i], ok))
                if not ok:
                    break
                hp, best = cand, s
        if hp != ext["settings"][ds][m]:
            mism += 1
            print("MISMATCH", ds, m, hp, ext["settings"][ds][m])
frozen_steps = [(t["dataset"], t["model"], t["setting"], t["value"], t["accepted"]) for t in ext["trials"]]
print("extension re-derived: setting mismatches", mism, "| ladder steps", len(steps_all),
      "equal to frozen list:", steps_all == frozen_steps)
conf = []
for ds in ("FD001", "FD002"):
    for m in ("T", "D", "A", "B", "C"):
        for hp in [ext["settings"][ds][m]] + ([start[ds][m]] if ext["settings"][ds][m] != start[ds][m] else []):
            conf += [(ds, m, s, hp["lr"], hp["dropout"], hp["wd"], hp["noise"]) for s in (6, 7, 8, 9, 10)]
missing = [k for k in conf if k not in runs]
extra = {k for k in runs if k[2] in (6, 7, 8, 9, 10)} - set(conf)
print("confirmation runs planned", len(conf), "missing", len(missing), "unplanned seed 6-10 runs", len(extra))
# seeds 1-2 runs may only be section 19 confirmation runs (start settings) or ladder steps
s19conf = {(ds, m, s, hp["lr"], hp["dropout"], hp["wd"], hp["noise"]) for ds in start for m, hp in start[ds].items()
           for s in (1, 2)}
print("seed 1-2 runs that are neither section 19 confirmation nor a ladder step:",
      len({k for k in runs if k[2] in (1, 2)} - s19conf - used))
for ds in ("FD001", "FD002"):
    v = {m: {s: val(ds, m, s, ext["settings"][ds][m]) for s in (6, 7, 8, 9, 10)} for m in "TDABC"}
    mean = {m: st.mean(v[m].values()) for m in v}
    s_star = min("DABC", key=lambda m: (round(mean[m], 6), "TDABC".index(m)))
    sd = st.stdev(v[s_star].values())
    margin, lead = max(0.3, sd), mean[s_star] - mean["T"]
    wins = sum(v["T"][s] < v[s_star][s] for s in v["T"])
    print(ds, "T %.3f  S*=%s %.3f sd %.3f  margin %.3f  lead %.3f  wins %d  -> %s" % (
        mean["T"], s_star, mean[s_star], sd, margin, lead, wins,
        "established" if lead >= margin and wins >= 4 else "not established"))
