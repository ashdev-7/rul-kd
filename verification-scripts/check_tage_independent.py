"""Independent check of section 22: raw run JSONs and the section 20 frozen file only (no rulkd imports);
re-derives the plan and the section 22.4 rule (section 19.5 on the age arm).
    python check_tage_independent.py OUT MAX_EPOCHS PATIENCE"""
import glob, json, os, statistics as st, sys

OUT, BUDGET = sys.argv[1], (int(sys.argv[2]), int(sys.argv[3]))
MODELS, STU, SEEDS = ["T", "D", "A", "B", "C"], ["D", "A", "B", "C"], [6, 7, 8, 9, 10]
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
key = lambda ds, m, s, a: (ds, m, s, ext[ds][m]["lr"], ext[ds][m]["dropout"], ext[ds][m]["wd"], ext[ds][m]["noise"], a)
t_age = [k for k in runs if k[1] == "T" and k[7]]
plan = [key(ds, "T", s, True) for ds in ("FD001", "FD002") for s in SEEDS]
print("T age runs on disk", len(t_age), "planned", len(plan), "missing", len(set(plan) - set(t_age)),
      "unplanned", len(set(t_age) - set(plan)))
print("T params with age:", {runs[k]["params"] for k in t_age}, "| device:", {runs[k]["device"] for k in t_age},
      "| at cap:", sum(runs[k]["epochs_run"] >= BUDGET[0] for k in t_age))
for ds in ("FD001", "FD002"):
    v = {m: [runs[key(ds, m, s, True)]["val_rmse"] for s in SEEDS] for m in MODELS}
    mean = {m: st.mean(x) for m, x in v.items()}
    s_star = min(STU, key=lambda m: (round(mean[m], 6), STU.index(m)))
    margin = max(0.3, st.stdev(v[s_star]))
    lead = mean[s_star] - mean["T"]
    wins = sum(t < s for t, s in zip(v["T"], v[s_star]))
    est = lead >= margin and wins >= 4
    print(ds, "T with age %.3f | S* = %s %.3f | lead %.3f margin %.3f wins %d ->" % (mean["T"], s_star, mean[s_star],
          lead, margin, wins), "F1 established" if est else "F2 not established")
    for m in STU:
        print("   lead over %s %.3f (wins %d)" % (m, mean[m] - mean["T"], sum(t < s for t, s in zip(v["T"], v[m]))))
    w = [runs[key(ds, "T", s, False)]["val_rmse"] for s in SEEDS]
    d = st.mean(w) - mean["T"]
    print("   T gain from age %.3f (without %.3f), margin %.3f, wins %d" % (d, st.mean(w), max(0.3, st.stdev(w)),
          sum(a < b for a, b in zip(v["T"], w))))
