"""Independent check of section 21: reads raw run JSONs and the section 20 frozen file only (no rulkd imports) and
re-derives the plan and the section 21.4 rule.
    python check_age_independent.py OUT MAX_EPOCHS PATIENCE"""
import glob, json, os, statistics as st, sys

OUT, BUDGET = sys.argv[1], (int(sys.argv[2]), int(sys.argv[3]))
STU, SEEDS = ["D", "A", "B", "C"], [6, 7, 8, 9, 10]
runs = {}
for p in glob.glob(os.path.join(OUT, "FD00*.json")):
    r = json.load(open(p))
    c = r["cfg"]
    if (c["max_epochs"], c["patience"]) != BUDGET or c["arm"] != "alone" or c["seed"] not in SEEDS:
        continue
    k = (c["dataset"], c["model"], c["seed"], c["lr"], c["dropout"], c["wd"], c.get("noise"), bool(c.get("age")))
    assert k not in runs, k
    runs[k] = r
ext = json.load(open(os.path.join(OUT, "configs_frozen_extend.json")))["settings"]
age_runs = [k for k in runs if k[7]]
plan = [(ds, m, s, hp["lr"], hp["dropout"], hp["wd"], hp["noise"], True) for ds in ("FD001", "FD002") for m in STU
        for hp in [ext[ds][m]] for s in SEEDS]
print("age runs on disk", len(age_runs), "planned", len(plan), "missing", len(set(plan) - set(age_runs)),
      "unplanned", len(set(age_runs) - set(plan)))
d_by_model = {"D": 8, "A": 32, "B": 16, "C": 16}
bad = [k for k in age_runs if runs[k]["params"] != runs[k[:7] + (False,)]["params"] + d_by_model[k[1]]]
print("param count = without-age + d:", not bad, "| device:", {runs[k]["device"] for k in age_runs})
for ds in ("FD001", "FD002"):
    res = {}
    for m in STU:
        hp = ext[ds][m]
        w = [runs[(ds, m, s, hp["lr"], hp["dropout"], hp["wd"], hp["noise"], False)]["val_rmse"] for s in SEEDS]
        a = [runs[(ds, m, s, hp["lr"], hp["dropout"], hp["wd"], hp["noise"], True)]["val_rmse"] for s in SEEDS]
        sd = st.stdev(w)
        delta, wins = st.mean(w) - st.mean(a), sum(x < y for x, y in zip(a, w))
        res[m] = (st.mean(w), st.mean(a), delta, max(0.3, sd), wins, delta >= max(0.3, sd) and wins >= 4)
        print(ds, m, "without %.3f with %.3f delta %.3f margin %.3f wins %d material %s" % res[m])
    s_star = min(STU, key=lambda m: (round(res[m][0], 6), STU.index(m)))
    print(ds, "S* =", s_star, "-> outcome", "E1" if res[s_star][5] else "E2")
