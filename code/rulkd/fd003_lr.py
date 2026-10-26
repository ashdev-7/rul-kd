"""Amendment H (training-protocol.md, section 24): continue the learning-rate ladder for the FD003 students whose
section 23 learning rate ended at the top of the section 20 ladder, judged with the cycle number.

Validation only; never opens a test file. Starts from the frozen section 23 settings (hash checked); the students
in scope are read from them (section 24.2 item 1); each is stepped up LR_UP on the mean of seeds 0-2 with the cycle
number (the section 20.4 rule); the result is frozen and hashed, then seeds 6-10 with the cycle number are run for
every student that changed. Every run is skipped if its result file exists; --max-hours stops before a new run.
Then the section 24.3 rule.

    python -m rulkd.fd003_lr --out results --max-hours 11

Writes fd003_lr_runs.csv, fd003_lr_decisions.csv and fd003_lr_report.txt.
"""
import argparse
import os
import statistics
import time

import pandas as pd

from . import fd003, grid, teacher_extend as te, teacher_report, teacher_search as ts

DS = fd003.DS
FROZEN = "configs_frozen_fd003_lr.json"
TOP = te.LADDERS["lr"][-1]                          # 5e-3, the top of the section 20 learning-rate ladder
LR_UP = [1e-2, 2e-2, 3e-2, 5e-2]                    # section 24.2 item 2
STUDENTS = [m for m in ts.MODELS if m != "T"]


def scope(settings):
    """Section 24.2 item 1: every student whose step-2 learning rate is the top of the section 20 ladder."""
    return [m for m in STUDENTS if settings[m]["lr"] == TOP]


def age_cfgs(m, hp, seeds):
    return [dict(c, age=True) for c in te.cfgs(DS, m, hp, seeds)]


def climb(hp, score):
    """Section 24.2 item 3: step the learning rate up LR_UP while the score falls (the section 20.4 rule).
    score(hp) is the mean seeds 0-2 validation RMSE with the cycle number."""
    hp, best = dict(hp), score(hp)
    steps = []
    for v in LR_UP:
        cand = dict(hp, lr=v)
        s = score(cand)
        accepted = round(s, 6) < round(best, 6)
        steps.append({"setting": "lr", "value": v, "score": s, "best_before": best, "accepted": accepted})
        if not accepted:
            break
        hp, best = cand, s
    return hp, best, steps


def load_lr(out, extend):
    meta = fd003._load_frozen(os.path.join(out, FROZEN))
    start = {m: extend["settings"][DS][m] for m in scope(extend["settings"][DS])}
    assert meta["start"] == start, "frozen file does not start from the section 23 settings"
    assert (meta["ladder"], meta["select_seeds"], meta["seeds"], meta["max_epochs"], meta["patience"]) == \
        (LR_UP, te.SELECT_SEEDS, te.SEEDS, ts.MAX_EPOCHS, ts.PATIENCE), "frozen file does not match section 24.2"
    assert set(meta["settings"]) == set(start)          # the frozen file's keys are sorted
    return meta


def trial_names(meta):
    """Every ladder-step run recorded in a frozen file, by replaying its steps from the start settings."""
    names = []
    for m, hp in meta["start"].items():
        hp = dict(hp)
        for t in meta["trials"]:
            if t["model"] != m:
                continue
            cand = dict(hp, lr=t["value"])
            names += [ts._name(**c) for c in age_cfgs(m, cand, te.SELECT_SEEDS)]
            if t["accepted"]:
                hp = cand
        assert hp == meta["settings"][m], "frozen steps do not lead to the frozen setting"
    return names


def confirm_cfgs(meta):
    """Section 24.2 item 5: seeds 6-10 with the cycle number for every in-scope student that changed."""
    return [c for m in meta["settings"] if meta["settings"][m] != meta["start"][m]
            for c in age_cfgs(m, meta["settings"][m], te.SEEDS)]


def final_settings(extend, meta):
    """The age-arm setting of every model for section 24.3: section 24 for the students in scope, else section 23."""
    return {m: meta["settings"].get(m, extend["settings"][DS][m]) for m in ts.MODELS}


def plan_names(meta):
    """Every new run name of section 24 for a given frozen file."""
    names = {ts._name(**c) for m, hp in meta["start"].items() for c in age_cfgs(m, hp, te.SELECT_SEEDS)}
    names |= set(trial_names(meta))
    names |= {ts._name(**c) for c in confirm_cfgs(meta)}
    return names


def stage(g, out, extend):
    path = os.path.join(out, FROZEN)
    if not os.path.exists(path):
        start = {m: extend["settings"][DS][m] for m in scope(extend["settings"][DS])}
        settings, trials = {}, []
        for m, hp0 in start.items():
            print("== learning-rate ladder %s %s from %s, with the cycle number" % (DS, m, hp0), flush=True)
            score = lambda hp, m=m: statistics.mean(g.run(**c)["val_rmse"] for c in age_cfgs(m, hp, te.SELECT_SEEDS))
            hp, best, steps = climb(hp0, score)
            settings[m] = hp
            trials += [dict(model=m, **s) for s in steps]
            print("   chosen %s (seeds 0-2 mean with age %.3f)" % (hp, best), flush=True)
        fd003._freeze(path, {"settings": settings, "start": start, "trials": trials, "ladder": LR_UP,
                             "select_seeds": te.SELECT_SEEDS, "seeds": te.SEEDS, "max_epochs": ts.MAX_EPOCHS,
                             "patience": ts.PATIENCE})
        print("settings frozen:", path, flush=True)
    meta = load_lr(out, extend)
    print("== confirmation with the cycle number, seeds %s" % te.SEEDS, flush=True)
    for c in confirm_cfgs(meta):
        g.run(**c)
    return meta


def runs(out, extend, meta):
    """One row per (model, seed 6-10) with the cycle number: stage 'final' (the section 24.3 settings) and, for every
    in-scope student that changed, 'section23' (its section 23 age runs)."""
    rows = []

    def add(stage_, c):
        r = fd003._load(out, c)
        rows.append({"stage": stage_, "dataset": DS, "model": c["model"], "seed": c["seed"], "lr": c["lr"],
                     "val_rmse": r["val_rmse"], "train_rmse_eval": r["train_rmse_eval"], "best_epoch": r["best_epoch"],
                     "epochs_run": r["epochs_run"], "params": r["params"], "name": r["name"]})
    fin = final_settings(extend, meta)
    for m in ts.MODELS:
        for c in age_cfgs(m, fin[m], te.SEEDS):
            add("final", c)
        if fin[m] != extend["settings"][DS][m]:
            for c in age_cfgs(m, extend["settings"][DS][m], te.SEEDS):
                add("section23", c)
    return pd.DataFrame(rows)


def decisions(df):
    """Section 24.3: the section 19.5 rule on the final age arm (I1 or I2)."""
    d, s = teacher_report.decide(df[df.stage == "final"], DS)
    d["rule"] = "24.3 primary: 19.5 on the age arm, in-scope students at their section 24 settings"
    d["outcome"] = "I1" if d["verdict"] == "teacher established" else "I2"
    return pd.DataFrame([d]), pd.DataFrame(s)


def report(out):
    extend = fd003.load_extend(out)
    meta = load_lr(out, extend)
    df = runs(out, extend, meta)
    dec, leads = decisions(df)
    in_scope = [m for m in STUDENTS if m in meta["start"]]
    steps = pd.DataFrame(meta["trials"], columns=["model", "setting", "value", "score", "best_before", "accepted"])
    chosen = pd.DataFrame([{"model": m, "start_lr": meta["start"][m]["lr"], "chosen_lr": meta["settings"][m]["lr"],
                            "changed": meta["settings"][m] != meta["start"][m],
                            "at_end_of_continuation": meta["settings"][m]["lr"] == LR_UP[-1]} for m in in_scope],
                          columns=["model", "start_lr", "chosen_lr", "changed", "at_end_of_continuation"])
    detail = df.groupby(["stage", "model"], sort=False).agg(
        lr=("lr", "first"), params=("params", "first"), val=("val_rmse", "mean"), val_sd=("val_rmse", "std"),
        train=("train_rmse_eval", "mean"), best_epochs=("best_epoch", lambda x: " ".join(str(v) for v in x)),
        epochs_run=("epochs_run", lambda x: " ".join(str(v) for v in x)),
        hit_cap=("epochs_run", lambda x: int((x >= ts.MAX_EPOCHS).sum()))).reset_index()
    df.to_csv(os.path.join(out, "fd003_lr_runs.csv"), index=False)
    dec.to_csv(os.path.join(out, "fd003_lr_decisions.csv"), index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.max_rows", 500):
        text = ("Section 24 (FD003, validation only, every model with the cycle number, seeds %s)\n\n"
                "Students in scope (step-2 learning rate %g): %s\n\nDecision (section 24.3)\n%s\n\n"
                "Teacher lead over each student\n%s\n\nChosen learning rates\n%s\n\n"
                "Ladder steps (scored on seeds 0-2 with the cycle number)\n%s\n\nRuns\n%s\n") % (
            te.SEEDS, TOP, " ".join(in_scope) or "none", dec.round(3).to_string(index=False),
            leads.round(3).to_string(index=False), chosen.to_string(index=False),
            steps.round(3).to_string(index=False), detail.round(3).to_string(index=False))
    with open(os.path.join(out, "fd003_lr_report.txt"), "w") as f:
        f.write(text)
    print(text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    ap.add_argument("--data", default=None)
    ap.add_argument("--max-hours", type=float, default=None)
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    deadline = t0 + 3600 * args.max_hours if args.max_hours else None
    g = ts._Grid(args.out, args.data, [], ts.MAX_EPOCHS, verbose=args.verbose, deadline=deadline)
    extend = fd003.load_extend(args.out)                 # section 23's frozen files, hash checked
    # the section 23 age runs must already exist (section 24.3 reuses them)
    for c in fd003.age_cfgs(extend):
        assert os.path.exists(os.path.join(args.out, ts._name(**c) + ".json")), ts._name(**c)
    finished = False
    try:
        stage(g, args.out, extend)
        finished = True
    except grid.TimeUp:
        print("time guard: stopped after %.2f h; restart with these results attached" % args.max_hours, flush=True)
    print("done: %d new runs in %.1f min" % (g.n_new, (time.time() - t0) / 60), flush=True)
    if finished:
        report(args.out)


if __name__ == "__main__":
    main()
