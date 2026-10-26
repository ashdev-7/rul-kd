"""Independent check of section 23 (no rulkd import): from the raw run JSONs, the two frozen files and the raw
FD003 training file, re-derive the search choice (section 19.3), the extension (section 20.4), the plan, every
section 23.4 decision and the constant-predictor check, and compare them with fd003_decisions.csv.
    python check_fd003_independent.py OUT MAX_EPOCHS PATIENCE DATA_DIR"""
import csv, glob, hashlib, json, math, os, statistics as st, sys

import numpy as np

OUT, BUDGET, DATA = sys.argv[1], (int(sys.argv[2]), int(sys.argv[3])), sys.argv[4]
DS, MODELS, STU = "FD003", ["T", "D", "A", "B", "C"], ["D", "A", "B", "C"]
LRS, DROPS, WD1, WDS2, NOISES = [1e-3, 3e-4, 1e-4], [0.1, 0.3, 0.5], 1e-2, [1e-1, 1.0], [0.05, 0.1, 0.2]
TRIED = {"noise": [None, 0.05, 0.1, 0.2], "wd": [1e-2, 1e-1, 1.0], "lr": [1e-4, 3e-4, 1e-3], "dropout": [0.1, 0.3, 0.5]}
LAD = {"noise": [None, 0.05, 0.1, 0.2, 0.3, 0.5, 0.8], "wd": [1e-3, 1e-2, 1e-1, 1.0, 3.0, 10.0],
       "lr": [3e-5, 1e-4, 3e-4, 1e-3, 2e-3, 3e-3, 5e-3], "dropout": [0.0, 0.1, 0.3, 0.5, 0.7]}
ORDER = ["noise", "wd", "lr", "dropout"]

runs, problems = {}, []
for p in glob.glob(os.path.join(OUT, "FD003_*.json")):
    r = json.load(open(p))
    c = r["cfg"]
    if (c["max_epochs"], c["patience"]) != BUDGET:
        problems.append(("budget", r["name"]))
    if c["arm"] != "alone" or c["teacher"] is not None or c.get("frac") or c.get("window") or c.get("init") is not None:
        problems.append(("cfg", r["name"]))
    k = (c["model"], c["seed"], c["lr"], c["dropout"], c["wd"], c.get("noise"), bool(c.get("age")))
    assert k not in runs, k
    runs[k] = r


def val(m, s, hp, age=False):
    return runs[(m, s, hp["lr"], hp["dropout"], hp["wd"], hp["noise"], age)]["val_rmse"]


def frozen(name):
    path = os.path.join(OUT, name)
    h = hashlib.sha256(open(path, "rb").read()).hexdigest()
    assert open(path + ".sha256").read().strip() == h, name
    return json.load(open(path))


def pick(cands):
    return min(cands, key=lambda hp: (round(val(hp["m"], 0, hp), 6), hp["lr"], hp["dropout"], hp["wd"], hp["noise"] or 0.0))


search, ext = frozen("configs_frozen_fd003_search.json"), frozen("configs_frozen_fd003_extend.json")
used = set()
step1 = {}
for m in MODELS:
    c1 = [dict(m=m, lr=lr, dropout=p, wd=WD1, noise=None) for lr in LRS for p in DROPS]
    b = pick(c1)
    c2 = [dict(b, wd=w) for w in WDS2]          # step 2 starts from the step-1 choice (noise None)
    b = pick([b] + c2)
    c3 = [dict(b, noise=s) for s in NOISES]     # step 3 starts from the step-2 choice
    b = pick([b] + c3)
    step1[m] = {k: b[k] for k in ("lr", "dropout", "wd", "noise")}
    for hp in c1 + c2 + c3:
        used.add((m, 0, hp["lr"], hp["dropout"], hp["wd"], hp["noise"], False))
print("search choice = frozen step 1:", step1 == search["settings"][DS], step1)


def score(m, hp):
    for s in (0, 1, 2):
        used.add((m, s, hp["lr"], hp["dropout"], hp["wd"], hp["noise"], False))
    return st.mean(val(m, s, hp) for s in (0, 1, 2))


step2, trials = {}, []
for m in MODELS:
    hp = dict(step1[m])
    best = score(m, hp)
    for k in ORDER:
        d = 1 if hp[k] == TRIED[k][-1] else (-1 if hp[k] == TRIED[k][0] and hp[k] is not None else 0)
        while d:
            i = LAD[k].index(hp[k]) + d
            if not 0 <= i < len(LAD[k]):
                break
            cand = dict(hp, **{k: LAD[k][i]})
            s = score(m, cand)
            acc = round(s, 6) < round(best, 6)
            trials.append((m, k, LAD[k][i], round(s, 9), acc))
            if not acc:
                break
            hp, best = cand, s
    step2[m] = hp
fz_trials = [(t["model"], t["setting"], t["value"], round(t["score"], 9), t["accepted"]) for t in ext["trials"]]
print("extension = frozen step 2:", step2 == ext["settings"][DS], "| trials equal:", trials == fz_trials, "|",
      len(trials), "ladder steps")
for m in MODELS:
    print("  ", m, "step 1", step1[m], "-> step 2", step2[m])

for m in MODELS:
    for s in (1, 2, 3, 4, 5):
        used.add((m, s, step1[m]["lr"], step1[m]["dropout"], step1[m]["wd"], step1[m]["noise"], False))
    for s in range(6, 11):
        for hp, age in ((step2[m], False), (step2[m], True)) + (((step1[m], False),) if step1[m] != step2[m] else ()):
            used.add((m, s, hp["lr"], hp["dropout"], hp["wd"], hp["noise"], age))
print("runs on disk", len(runs), "| planned", len(used), "| missing", len(used - set(runs)), "| unplanned",
      len(set(runs) - used), "| problems", problems)
print("at the epoch cap:", sum(r["epochs_run"] >= BUDGET[0] for r in runs.values()), "| devices",
      {r["device"] for r in runs.values()})


def rule(table, seeds):
    mean = {m: st.mean(table[m]) for m in MODELS}
    s_star = min(STU, key=lambda m: (round(mean[m], 6), STU.index(m)))
    margin = max(0.3, st.stdev(table[s_star]))
    lead = mean[s_star] - mean["T"]
    wins = sum(t < s for t, s in zip(table["T"], table[s_star]))
    return {"teacher_mean": mean["T"], "best_student": s_star, "best_student_mean": mean[s_star], "margin": margin,
            "teacher_lead": lead, "teacher_wins": wins,
            "verdict": "teacher established" if lead >= margin and wins >= 4 else "teacher not established"}


S610 = list(range(6, 11))
mine = [rule({m: [val(m, s, step1[m]) for s in (1, 2, 3, 4, 5)] for m in MODELS}, None),
        rule({m: [val(m, s, step2[m]) for s in S610] for m in MODELS}, None),
        rule({m: [val(m, s, step2[m], True) for s in S610] for m in MODELS}, None)]
mine[1]["outcome"] = "G1" if mine[1]["verdict"] == "teacher established" else "G2"
mine[2]["outcome"] = "H1" if mine[2]["verdict"] == "teacher established" else "H2"
rep = list(csv.DictReader(open(os.path.join(OUT, "fd003_decisions.csv"))))
for lab, a, b in zip(("seeds 1-5 step 1", "primary (G)", "with age (H)"), mine, rep):
    eq = all((a[k] == b[k]) if isinstance(a[k], str) else (abs(a[k] - float(b[k])) < 1e-9) for k in a)
    print(lab, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in a.items()}, "| equals report:", eq)

print("section 21.4 on the students:")
res = {}
for m in STU:
    w = [val(m, s, step2[m]) for s in S610]
    a = [val(m, s, step2[m], True) for s in S610]
    delta, sd = st.mean(w) - st.mean(a), st.stdev(w)
    res[m] = (st.mean(w), delta, max(0.3, sd), sum(x < y for x, y in zip(a, w)))
    print("  ", m, "without %.3f delta %.3f margin %.3f wins %d material %s" % (res[m] + (res[m][1] >= res[m][2] and res[m][3] >= 4,)))
s_star = min(STU, key=lambda m: (round(res[m][0], 6), STU.index(m)))
print("   S* =", s_star, "outcome", "E1" if res[s_star][1] >= res[s_star][2] and res[s_star][3] >= 4 else "E2")
w = [val("T", s, step2["T"]) for s in S610]
a = [val("T", s, step2["T"], True) for s in S610]
print("T gain from age %.3f margin %.3f wins %d" % (st.mean(w) - st.mean(a), max(0.3, st.stdev(w)),
                                                    sum(x < y for x, y in zip(a, w))))

# constant predictor, from the raw training file
rows = [l.split() for l in open(os.path.join(DATA, "train_FD003.txt")) if l.strip()]
unit = np.array([int(r[0]) for r in rows])
units = np.sort(np.unique(unit))
n_of = {u: int((unit == u).sum()) for u in units}
for s in S610:
    perm = np.random.default_rng(1000 + s).permutation(units)
    tr, va = perm[:int(0.8 * len(units))], perm[int(0.8 * len(units)):]
    lab = lambda us: np.array([min(n_of[u] - t, 125) for u in us for t in range(20, n_of[u] + 1)], float)
    ytr, yva = lab(tr), lab(va)
    const = math.sqrt(np.mean((yva - ytr.mean()) ** 2))
    worst = max([val(m, s, step2[m], age) for m in MODELS for age in (False, True)])
    print("seed", s, "constant %.3f worst step-2/age run %.3f below half: %s" % (const, worst, worst < 0.5 * const))
