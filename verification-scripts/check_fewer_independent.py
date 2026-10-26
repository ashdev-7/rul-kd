"""Independent check of section 25 (no rulkd import). From the raw run JSONs and the frozen files, re-derive every
seed-0 choice (search at f, full-data comparison, alpha, beta), the plan, and every section 25.5 verdict, and compare
with configs_frozen_fewer_<ds>.json and fewer_effects / fewer_controls / fewer_summary.
    python check_fewer_independent.py OUT TAG MAX_EPOCHS PATIENCE FRACTIONS STUDENTS DATASETS BASE...
FRACTIONS, STUDENTS, DATASETS comma-separated; BASE: folders whose runs existed before section 25."""
import csv, glob, hashlib, json, os, statistics as st, sys

OUT, TAG, BUDGET = sys.argv[1], sys.argv[2], (int(sys.argv[3]), int(sys.argv[4]))
FR = [float(x) for x in sys.argv[5].split(",")]
STU = sys.argv[6].split(",")
DSS = sys.argv[7].split(",")
BASE = sys.argv[8:]
SEEDS, LRS, DROPS, NOISES, WDS2 = [6, 7, 8, 9, 10], [1e-3, 3e-4, 1e-4], [0.1, 0.3, 0.5], [0.05, 0.1, 0.2], [0.1, 1.0]
ALPHAS, BETAS, TEACHERS = [0.25, 0.5, 0.75, 1.0], [0.1, 0.3, 1.0, 3.0], ["T_full", "T_f", "S_full"]
ARMS = ["kd_out_T_full", "kd_attn_T_full", "kd_out_T_f", "kd_attn_T_f", "kd_out_S_full", "kd_attn_S_full"]


def key(c):
    return (c["dataset"], c["model"], c["arm"], c["seed"], c.get("frac"), c["lr"], c["dropout"], c["wd"],
            c.get("noise"), c["alpha"], c["beta"], c["teacher"], (c["max_epochs"], c["patience"]), bool(c.get("age")),
            c.get("init"), c.get("window"))


runs, by_name = {}, {}
for p in glob.glob(os.path.join(OUT, "FD00*.json")):
    if not os.path.basename(p).startswith("FD00"):
        continue                      # Windows globs ignore case: skip e.g. fd003_kaggle_log.json
    r = json.load(open(p))
    k = key(r["cfg"])
    assert k not in runs, k
    runs[k], by_name[r["name"]] = r, r
if BASE and BASE[0] == "--new-from":
    # section 25 runs: in the given download folders, with a fraction and this budget (no rulkd involved)
    new = set()
    for b in BASE[1:]:
        for p in glob.glob(os.path.join(b, "FD00*.json")):
            if not os.path.basename(p).startswith("FD00"):
                continue
            c = json.load(open(p))["cfg"]
            if c.get("frac") is not None and (c["max_epochs"], c["patience"]) == BUDGET:
                new.add(os.path.basename(p)[:-5])
else:
    base = {os.path.basename(p)[:-5] for b in BASE for p in glob.glob(os.path.join(b, "FD00*.json"))}
    new = {n for n in by_name if n not in base}
used = set()


def frozen(path):
    assert open(path + ".sha256").read().strip() == hashlib.sha256(open(path, "rb").read()).hexdigest(), path
    return json.load(open(path))


def get(ds, m, arm, seed, f, hp, alpha=0.0, beta=0.0, teacher=None, budget=BUDGET):
    k = (ds, m, arm, seed, f, hp["lr"], hp["dropout"], hp["wd"], hp.get("noise"), alpha, beta, teacher, budget, False,
         None, None)
    r = runs[k]
    if r["name"] in new:
        used.add(r["name"])
    return r


def full_run(ds, m, hp, s):
    """A reused full-data run: section 19/20 budget 200/20 in a real run (the rehearsal base has 1/1)."""
    return get(ds, m, "alone", s, None, hp)


def pick(rs, tie):
    return min(rs, key=lambda r: (round(r["val_rmse"], 6),) + tuple(tie(r["cfg"])))


def hp_of(c):
    return {"lr": c["lr"], "dropout": c["dropout"], "wd": c["wd"], "noise": c.get("noise")}


tie19 = lambda c: (c["lr"], c["dropout"], c["wd"], c.get("noise") or 0.0)
problems, all_eff, all_ctl = [], [], []
ext = frozen(os.path.join(OUT, "configs_frozen_extend.json"))["settings"]
ext["FD003"] = frozen(os.path.join(OUT, "configs_frozen_fd003_extend.json"))["settings"]["FD003"]
for ds in DSS:
    meta = frozen(os.path.join(OUT, "configs_frozen_fewer_%s.json" % ds))
    full = ext[ds]
    assert meta["full"] == full
    vals = {}
    for f in FR:
        k = "%g" % f
        chosen = {}
        for m in ["T"] + STU:
            g = lambda hp: get(ds, m, "alone", 0, f, hp)
            b1 = pick([g(dict(lr=lr, dropout=p, wd=1e-2, noise=None)) for lr in LRS for p in DROPS], tie19)
            h1 = hp_of(b1["cfg"])
            b2 = pick([b1] + [g(dict(h1, wd=w)) for w in WDS2], tie19)
            h2 = hp_of(b2["cfg"])
            b3 = pick([b2] + [g(dict(h2, noise=s)) for s in NOISES], tie19)
            fr = g(full[m])
            use_full = round(fr["val_rmse"], 6) <= round(b3["val_rmse"], 6)
            chosen[m] = dict(full[m]) if use_full else hp_of(b3["cfg"])
            rec = meta["search"][k][m]
            if (rec["step1"], rec["step2"], rec["step3"], rec["use_full"], meta["settings"][k][m]) != \
                    (h1, h2, hp_of(b3["cfg"]), use_full, chosen[m]):
                problems.append(("search", ds, k, m))
        tname = {s: {"T_full": full_run(ds, "T", full["T"], s)["name"],
                     "T_f": get(ds, "T", "alone", s, f, chosen["T"])["name"]} for s in [0] + SEEDS}
        for m in STU:
            for t in TEACHERS:
                tn = tname[0][t] if t != "S_full" else full_run(ds, m, full[m], 0)["name"]
                ra = [get(ds, m, "kd_out", 0, f, chosen[m], a, 0.0, tn) for a in ALPHAS]
                a = pick(ra, lambda c: (c["alpha"],))["cfg"]["alpha"]
                rb = [get(ds, m, "kd_attn", 0, f, chosen[m], a, b, tn) for b in BETAS]
                b = pick(rb, lambda c: (c["beta"],))["cfg"]["beta"]
                if meta["kd"][k][m][t] != {"alpha": a, "beta": b}:
                    problems.append(("kd", ds, k, m, t))
                for s in SEEDS:
                    tn_s = tname[s][t] if t != "S_full" else full_run(ds, m, full[m], s)["name"]
                    assert ("_s%d_" % s) in tn_s
                    vals[(f, m, "kd_out_" + t, s)] = get(ds, m, "kd_out", s, f, chosen[m], a, 0.0, tn_s)["val_rmse"]
                    vals[(f, m, "kd_attn_" + t, s)] = get(ds, m, "kd_attn", s, f, chosen[m], a, b, tn_s)["val_rmse"]
            for s in SEEDS:
                vals[(f, m, "alone", s)] = get(ds, m, "alone", s, f, chosen[m])["val_rmse"]
                vals[(1.0, m, "alone", s)] = full_run(ds, m, full[m], s)["val_rmse"]
    # section 25.5
    for f in FR:
        for m in STU:
            base_v = [vals[(f, m, "alone", s)] for s in SEEDS]
            ref = [vals[(1.0, m, "alone", s)] for s in SEEDS]
            margin = max(0.3, st.stdev(base_v))
            gap = st.mean(base_v) - st.mean(ref)
            for arm in ARMS:
                v = [vals[(f, m, arm, s)] for s in SEEDS]
                d = st.mean(base_v) - st.mean(v)
                bet, wor = sum(x < y for x, y in zip(v, base_v)), sum(x > y for x, y in zip(v, base_v))
                verdict = "helps" if d >= margin and bet >= 4 else "hurts" if -d >= margin and wor >= 4 else \
                    "no detectable difference"
                all_eff.append((ds, f, m, arm, d, margin, bet, wor, verdict, (d / gap) if gap >= margin else None))
            for a in ("kd_out", "kd_attn"):
                main = [vals[(f, m, a + "_T_full", s)] for s in SEEDS]
                for t, q in (("T_f", "Q2"), ("S_full", "Q3")):
                    oth = [vals[(f, m, "%s_%s" % (a, t), s)] for s in SEEDS]
                    d, mg = st.mean(oth) - st.mean(main), max(0.3, st.stdev(main))
                    mb, ob = sum(x < y for x, y in zip(main, oth)), sum(x > y for x, y in zip(main, oth))
                    all_ctl.append((ds, f, m, a, q, d, mg, mb, ob, "main better" if d >= mg and mb >= 4 else
                                    "other better" if -d >= mg and ob >= 4 else "no detectable difference"))
bad_budget = [n for n in new if (by_name[n]["cfg"]["max_epochs"], by_name[n]["cfg"]["patience"]) != BUDGET]
print("problems", problems, "| budget problems", len(bad_budget))
print("new runs", len(new), "| used by the re-derivation", len(used), "| unused new runs", len(new - used),
      sorted(new - used)[:5], "| at the cap", sum(by_name[n]["epochs_run"] >= BUDGET[0] for n in new))
rep = list(csv.DictReader(open(os.path.join(OUT, "fewer_effects_%s.csv" % TAG))))
mism = 0
for (ds, f, m, arm, d, mg, bet, wor, v, rec), r in zip(all_eff, rep):
    same = (r["dataset"], float(r["frac"]), r["model"], r["arm"], r["verdict"], int(r["better"]), int(r["worse"])) == \
        (ds, f, m, arm, v, bet, wor) and abs(float(r["delta"]) - d) < 1e-9 and abs(float(r["margin"]) - mg) < 1e-9 \
        and ((rec is None and r["recovered"] == "") or (rec is not None and abs(float(r["recovered"]) - rec) < 1e-9))
    mism += not same
print("effects", len(all_eff), "| report rows", len(rep), "| mismatches", mism)
rep = list(csv.DictReader(open(os.path.join(OUT, "fewer_controls_%s.csv" % TAG))))
mism = sum(not ((r["dataset"], float(r["frac"]), r["model"], r["kd"], r["question"], r["verdict"],
                 int(r["main_better_seeds"]), int(r["other_better_seeds"])) == (ds, f, m, a, q, v, mb, ob)
                and abs(float(r["delta"]) - d) < 1e-9 and abs(float(r["margin"]) - mg) < 1e-9)
           for (ds, f, m, a, q, d, mg, mb, ob, v), r in zip(all_ctl, rep))
print("controls", len(all_ctl), "| report rows", len(rep), "| mismatches", mism)
from collections import Counter
cnt = Counter((f, arm, v) for (ds, f, m, arm, d, mg, bet, wor, v, rec) in all_eff)
for f in FR:
    for arm in ARMS:
        print("   f=%g %-15s helps %2d hurts %2d" % (f, arm, cnt[(f, arm, "helps")], cnt[(f, arm, "hurts")]))
