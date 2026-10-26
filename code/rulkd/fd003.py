"""Amendment G (training-protocol.md, section 23): the section 19-22 chain on FD003.

Validation only; never opens a test file. In order (section 23.3): (1) the section 19 search on seed 0, settings
frozen and hashed, seeds 1-5; (2) the section 20 extension judged on seeds 0-2, frozen and hashed, seeds 6-10;
(3) every model at its step-2 setting with the cycle number, seeds 6-10. Every run is skipped if its result file
exists; --max-hours stops before a new run. Then the section 23.4 rules.

    python -m rulkd.fd003 --out results --max-hours 11

Writes fd003_runs.csv (every seeds 1-10 run), fd003_trials.csv (every seed-0 trial and ladder step),
fd003_decisions.csv and fd003_report.txt.
"""
import argparse
import json
import os
import statistics
import time

import numpy as np
import pandas as pd

from . import (age_control as ac, data, grid, teacher_age as ta, teacher_extend as te, teacher_report,
               teacher_search as ts)

DS = "FD003"
DATASETS = [DS]
SEARCH_FROZEN = "configs_frozen_fd003_search.json"
EXTEND_FROZEN = "configs_frozen_fd003_extend.json"


def _freeze(path, meta):
    with open(path, "w") as f:
        json.dump(meta, f, indent=1, sort_keys=True)
    with open(path + ".sha256", "w") as f:
        f.write(grid.file_hash(path))


def _load_frozen(path):
    with open(path + ".sha256") as f:
        assert f.read().strip() == grid.file_hash(path), "frozen settings were modified"
    with open(path) as f:
        return json.load(f)


def load_search(out):
    meta = _load_frozen(os.path.join(out, SEARCH_FROZEN))
    assert (meta["models"], meta["datasets"], meta["seeds"], meta["max_epochs"], meta["patience"]) == \
        (ts.MODELS, DATASETS, ts.SEEDS, ts.MAX_EPOCHS, ts.PATIENCE), "frozen file does not match section 23.3 step 1"
    return meta


def load_extend(out):
    meta = _load_frozen(os.path.join(out, EXTEND_FROZEN))
    assert meta["start"] == load_search(out)["settings"], "frozen file does not start from the FD003 search"
    assert (meta["order"], meta["ladders"], meta["select_seeds"], meta["seeds"], meta["max_epochs"],
            meta["patience"]) == (te.ORDER, te.LADDERS, te.SELECT_SEEDS, te.SEEDS, ts.MAX_EPOCHS, ts.PATIENCE), \
        "frozen file does not match section 23.3 step 2"
    assert list(meta["settings"]) == DATASETS
    return meta


def search_cfgs(frozen):
    """Step 1 confirmation: seeds 1-5 of each chosen setting."""
    return ts.confirm_cfgs(frozen, datasets=DATASETS)


def age_cfgs(meta):
    """Step 3: every model at its step-2 setting, seeds 6-10, with the cycle number."""
    return [dict(c, age=True) for m in ts.MODELS for c in te.cfgs(DS, m, meta["settings"][DS][m], te.SEEDS)]


def plan_names(search, extend):
    """Every run name of section 23 for given frozen files."""
    names = ts.plan_names(search["settings"], datasets=DATASETS)
    names |= {ts._name(**c) for m in ts.MODELS for c in te.cfgs(DS, m, search["settings"][DS][m], te.SELECT_SEEDS)}
    names |= set(te.trial_names(extend, datasets=DATASETS))
    names |= {ts._name(**c) for c in te.confirm_cfgs(extend, datasets=DATASETS) + age_cfgs(extend)}
    return names


def stage_search(g, out):
    path = os.path.join(out, SEARCH_FROZEN)
    if not os.path.exists(path):
        frozen = {DS: {}}
        for m in ts.MODELS:
            print("== tune %s %s" % (DS, m), flush=True)
            frozen[DS][m] = ts.tune(g, DS, m)
        _freeze(path, {"settings": frozen, "models": ts.MODELS, "datasets": DATASETS, "seeds": ts.SEEDS,
                       "max_epochs": ts.MAX_EPOCHS, "patience": ts.PATIENCE})
        print("settings frozen:", path, flush=True)
    meta = load_search(out)
    print("== step 1 confirmation, seeds %s" % ts.SEEDS, flush=True)
    for c in search_cfgs(meta["settings"]):
        g.run(**c)
    return meta


def stage_extend(g, out, start):
    path = os.path.join(out, EXTEND_FROZEN)
    if not os.path.exists(path):
        settings, trials = {DS: {}}, []
        for m in ts.MODELS:
            print("== extend %s %s from %s" % (DS, m, start[DS][m]), flush=True)
            score = lambda hp, m=m: statistics.mean(g.run(**c)["val_rmse"] for c in te.cfgs(DS, m, hp, te.SELECT_SEEDS))
            hp, best, steps = te.extend(start[DS][m], score)
            settings[DS][m] = hp
            trials += [dict(dataset=DS, model=m, **s) for s in steps]
            print("   chosen %s (seeds 0-2 mean %.3f)" % (hp, best), flush=True)
        _freeze(path, {"settings": settings, "start": start, "trials": trials, "order": te.ORDER,
                       "ladders": te.LADDERS, "select_seeds": te.SELECT_SEEDS, "seeds": te.SEEDS,
                       "max_epochs": ts.MAX_EPOCHS, "patience": ts.PATIENCE})
        print("settings frozen:", path, flush=True)
    meta = load_extend(out)
    print("== step 2 confirmation, seeds %s" % te.SEEDS, flush=True)
    for c in te.confirm_cfgs(meta, datasets=DATASETS):
        g.run(**c)
    return meta


def _load(out, cfg):
    with open(os.path.join(out, ts._name(**cfg) + ".json")) as f:
        return json.load(f)


def runs(out, search, extend):
    """One row per seeds 1-10 run: stage 'step1' (seeds 1-5, step-1 setting), 'step2' (seeds 6-10, step-2
    setting), 'step1_late' (seeds 6-10, step-1 setting of a model that changed) and 'age' (seeds 6-10)."""
    rows = []

    def add(stage, c):
        r = _load(out, c)
        rows.append({"stage": stage, "dataset": DS, "model": c["model"], "seed": c["seed"],
                     "val_rmse": r["val_rmse"], "train_rmse_eval": r["train_rmse_eval"],
                     "best_epoch": r["best_epoch"], "epochs_run": r["epochs_run"], "params": r["params"],
                     "name": r["name"]})
    for c in search_cfgs(search["settings"]):
        add("step1", c)
    for m in ts.MODELS:
        new, old = extend["settings"][DS][m], extend["start"][DS][m]
        for c in te.cfgs(DS, m, new, te.SEEDS):
            add("step2", c)
        if new != old:
            for c in te.cfgs(DS, m, old, te.SEEDS):
                add("step1_late", c)
    for c in age_cfgs(extend):
        add("age", c)
    return pd.DataFrame(rows)


def trial_rows(out, search, extend):
    """Every seed-0 search trial and every ladder step, with its result."""
    rows = []
    for m in ts.MODELS:
        hp = search["settings"][DS][m]
        for step in (1, 2, 3):
            for c in ts.trials(DS, m, step, None if step == 1 else hp):
                rows.append({"stage": "search", "model": m, "step": step, "lr": c["lr"], "dropout": c["dropout"],
                             "wd": c["wd"], "noise": c.get("noise"), "score": _load(out, c)["val_rmse"],
                             "accepted": None})
    for t in extend["trials"]:
        rows.append({"stage": "extend", "model": t["model"], "step": t["setting"], "lr": None, "dropout": None,
                     "wd": None, "noise": None, "value": t["value"], "score": t["score"],
                     "best_before": t["best_before"], "accepted": t["accepted"]})
    return pd.DataFrame(rows)


def constant_check(df, data_dir):
    """Sanity check (section 23.4): the constant predictor on validation per seed 6-10, and whether every step-2
    and age run is below half of it."""
    rows = []
    for s in te.SEEDS:
        d = data.prepare(data_dir, DS, s)
        const = float(np.sqrt(np.mean((d["y_val"] - d["y_train"].mean()) ** 2)) * data.CAP)
        g = df[(df.seed == s) & df.stage.isin(["step2", "age"])]
        rows.append({"seed": s, "constant": const, "worst_run": float(g.val_rmse.max()),
                     "all_below_half": bool((g.val_rmse < 0.5 * const).all())})
    return pd.DataFrame(rows)


def decisions(df):
    """Section 23.4: the primary rule (G), the rule with age (H), and the information rows."""
    step1 = df[df.stage == "step1"]
    d1, s1 = teacher_report.decide(step1, DS)
    step2 = df[df.stage == "step2"]
    d2, s2 = teacher_report.decide(step2, DS)
    age = df[df.stage == "age"]
    d3, s3 = teacher_report.decide(age, DS)
    both = pd.concat([step2.assign(arm="without"), age.assign(arm="with")])
    e, e_rows = ac.decide(both[both.model != "T"], DS)
    t = age.set_index("seed")[["model", "val_rmse"]]
    t = t[t.model == "T"].join(step2[step2.model == "T"].set_index("seed").val_rmse.rename("val_rmse_without"))
    gain = ta.teacher_gain(t.reset_index().assign(dataset=DS), DS)
    rows = [dict(d1, rule="19.5 on seeds 1-5, step-1 settings (information)", outcome=""),
            dict(d2, rule="23.4 primary: 19.5 on seeds 6-10, step-2 settings",
                 outcome="G1" if d2["verdict"] == "teacher established" else "G2"),
            dict(d3, rule="23.4 with age on both sides: 19.5 on the age arm",
                 outcome="H1" if d3["verdict"] == "teacher established" else "H2")]
    leads = pd.concat([pd.DataFrame(s).assign(arm=a) for s, a in ((s1, "step1 seeds 1-5"), (s2, "step2 seeds 6-10"),
                                                                  (s3, "age seeds 6-10"))])
    return pd.DataFrame(rows), leads, e, pd.DataFrame(e_rows), gain


def report(out, data_dir=None):
    search, extend = load_search(out), load_extend(out)
    data_dir = data_dir or data.default_data_dir()
    df = runs(out, search, extend)
    dec, leads, e, e_rows, gain = decisions(df)
    trials = trial_rows(out, search, extend)
    settings = pd.DataFrame([{"model": m, "step1": json.dumps(extend["start"][DS][m], sort_keys=True),
                              "step2": json.dumps(extend["settings"][DS][m], sort_keys=True),
                              "changed": extend["settings"][DS][m] != extend["start"][DS][m],
                              "at_ladder_end": ",".join(te.at_ladder_end(extend["start"][DS][m],
                                                                         extend["settings"][DS][m]))}
                             for m in ts.MODELS])
    detail = df.groupby(["stage", "model"], sort=False).agg(
        params=("params", "first"), val=("val_rmse", "mean"), val_sd=("val_rmse", "std"),
        train=("train_rmse_eval", "mean"), best_epochs=("best_epoch", lambda x: " ".join(str(v) for v in x)),
        epochs_run=("epochs_run", lambda x: " ".join(str(v) for v in x)),
        hit_cap=("epochs_run", lambda x: int((x >= ts.MAX_EPOCHS).sum()))).reset_index()
    const = constant_check(df, data_dir)
    df.to_csv(os.path.join(out, "fd003_runs.csv"), index=False)
    trials.to_csv(os.path.join(out, "fd003_trials.csv"), index=False)
    dec.to_csv(os.path.join(out, "fd003_decisions.csv"), index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.max_rows", 500,
                           "display.max_colwidth", 80):
        text = ("Section 23 (FD003, validation only)\n\nDecisions (section 23.4)\n%s\n\n"
                "Teacher lead over each student\n%s\n\nSettings: step 1 (search) and step 2 (extension)\n%s\n\n"
                "Runs\n%s\n\nFor information: section 21.4 on the students (outcome read on S* without age)\n%s\n%s\n\n"
                "For information: T's gain from the cycle number\n%s\n\nSanity check: constant predictor\n%s\n\n"
                "Trials (seed 0 search; ladder steps scored on seeds 0-2)\n%s\n") % (
            dec.round(3).to_string(index=False), leads.round(3).to_string(index=False),
            settings.to_string(index=False), detail.round(3).to_string(index=False),
            pd.DataFrame([e]).round(3).to_string(index=False), e_rows.round(3).to_string(index=False),
            pd.DataFrame([gain]).round(3).to_string(index=False), const.round(3).to_string(index=False),
            trials.round(3).to_string(index=False))
    with open(os.path.join(out, "fd003_report.txt"), "w") as f:
        f.write(text)
    print(text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    ap.add_argument("--data", default=None)
    ap.add_argument("--max-hours", type=float, default=None)
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()
    deadline = t0 + 3600 * args.max_hours if args.max_hours else None
    g = ts._Grid(args.out, args.data, [], ts.MAX_EPOCHS, verbose=args.verbose, deadline=deadline)
    finished = False
    try:
        search = stage_search(g, args.out)
        extend = stage_extend(g, args.out, search["settings"])
        print("== step 3: every model with the cycle number, seeds %s" % te.SEEDS, flush=True)
        for c in age_cfgs(extend):
            g.run(**c)
        finished = True
    except grid.TimeUp:
        print("time guard: stopped after %.2f h; restart with these results attached" % args.max_hours, flush=True)
    print("done: %d new runs in %.1f min" % (g.n_new, (time.time() - t0) / 60), flush=True)
    if finished:
        report(args.out, args.data)


if __name__ == "__main__":
    main()
