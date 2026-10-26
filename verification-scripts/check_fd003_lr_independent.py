"""Independent check of section 24 (no rulkd import): from the raw run JSONs and the frozen files, re-derive the
scope, every ladder step, the chosen settings, the plan and the section 24.3 decision, and compare them with
configs_frozen_fd003_lr.json and fd003_lr_decisions.csv.
    python check_fd003_lr_independent.py OUT REF23 MAX_EPOCHS PATIENCE
REF23 is a folder holding the section 23 runs only (to tell new runs from reused ones)."""
import csv, glob, hashlib, json, os, statistics as st, sys

OUT, REF, BUDGET = sys.argv[1], sys.argv[2], (int(sys.argv[3]), int(sys.argv[4]))
MODELS, STU, TOP, UP = ["T", "D", "A", "B", "C"], ["D", "A", "B", "C"], 5e-3, [1e-2, 2e-2, 3e-2, 5e-2]


def frozen(name):
    path = os.path.join(OUT, name)
    assert open(path + ".sha256").read().strip() == hashlib.sha256(open(path, "rb").read()).hexdigest(), name
    return json.load(open(path))


def key(c):
    return (c["model"], c["seed"], c["lr"], c["dropout"], c["wd"], c.get("noise"), bool(c.get("age")))


runs = {}
for p in glob.glob(os.path.join(OUT, "FD003_*.json")):
    r = json.load(open(p))
    assert key(r["cfg"]) not in runs
    runs[key(r["cfg"])] = r
ref = {os.path.basename(p) for p in glob.glob(os.path.join(REF, "FD003_*.json"))}
new = {key(json.load(open(p))["cfg"]) for p in glob.glob(os.path.join(OUT, "FD003_*.json")) if os.path.basename(p) not in ref}
ext, lr = frozen("configs_frozen_fd003_extend.json")["settings"]["FD003"], frozen("configs_frozen_fd003_lr.json")


def hpk(m, hp, s):
    return (m, s, hp["lr"], hp["dropout"], hp["wd"], hp["noise"], True)


scope = [m for m in STU if ext[m]["lr"] == TOP]
print("scope", scope, "| frozen start = section 23 settings of scope:", lr["start"] == {m: ext[m] for m in scope})
planned, steps, chosen = set(), [], {}
for m in scope:
    def score(hp):
        for s in (0, 1, 2):
            planned.add(hpk(m, hp, s))
        return st.mean(runs[hpk(m, hp, s)]["val_rmse"] for s in (0, 1, 2))
    hp = dict(ext[m]); best = score(hp)
    for v in UP:
        cand = dict(hp, lr=v); s = score(cand)
        acc = round(s, 6) < round(best, 6)
        steps.append((m, v, round(s, 9), acc))
        if not acc:
            break
        hp, best = cand, s
    chosen[m] = hp
    if hp != ext[m]:
        for s in range(6, 11):
            planned.add(hpk(m, hp, s))
fz = [(t["model"], t["value"], round(t["score"], 9), t["accepted"]) for t in lr["trials"]]
print("chosen = frozen:", chosen == lr["settings"], "| steps equal:", sorted(steps) == sorted(fz), "|", len(steps), "steps |",
      {m: chosen[m]["lr"] for m in scope})
bad = [k for k in new if (runs[k]["cfg"]["max_epochs"], runs[k]["cfg"]["patience"]) != BUDGET or runs[k]["cfg"]["arm"] != "alone"]
print("new runs", len(new), "| planned", len(planned), "| missing", len(planned - set(runs)), "| unplanned", len(new - planned),
      "| planned but reused from section 23", len(planned - new), "| budget/arm problems", len(bad),
      "| at the cap", sum(runs[k]["epochs_run"] >= BUDGET[0] for k in new))
final = {m: chosen.get(m, ext[m]) for m in MODELS}
tab = {m: [runs[hpk(m, final[m], s)]["val_rmse"] for s in range(6, 11)] for m in MODELS}
mean = {m: st.mean(v) for m, v in tab.items()}
s_star = min(STU, key=lambda m: (round(mean[m], 6), STU.index(m)))
margin, lead = max(0.3, st.stdev(tab[s_star])), mean[s_star] - mean["T"]
wins = sum(t < s for t, s in zip(tab["T"], tab[s_star]))
mine = {"teacher_mean": mean["T"], "best_student": s_star, "best_student_mean": mean[s_star], "margin": margin,
        "teacher_lead": lead, "teacher_wins": wins, "outcome": "I1" if lead >= margin and wins >= 4 else "I2"}
rep = next(csv.DictReader(open(os.path.join(OUT, "fd003_lr_decisions.csv"))))
eq = all((mine[k] == rep[k]) if isinstance(mine[k], str) else abs(mine[k] - float(rep[k])) < 1e-9 for k in mine)
print("decision", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in mine.items()}, "| equals report:", eq)
for m in MODELS:
    print("  ", m, "lr", final[m]["lr"], "mean %.3f sd %.3f lead of T %.3f wins %d" % (
        mean[m], st.stdev(tab[m]), mean[m] - mean["T"], sum(t < s for t, s in zip(tab["T"], tab[m]))))
for m in scope:
    if chosen[m] != ext[m]:
        old = st.mean(runs[hpk(m, ext[m], s)]["val_rmse"] for s in range(6, 11))
        print("  ", m, "seeds 6-10 with age: section 23 %.3f -> section 24 %.3f" % (old, mean[m]))
