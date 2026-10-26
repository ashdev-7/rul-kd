"""Amendment I (training-protocol.md, section 25): distillation for students trained on fewer engines.

Validation only; never opens a test file (the single test read is rulkd.fewer_test). Per subset (section 25.3):
seed-0 selection - the section 19.3 search at each fraction for every student and for the fraction teacher T_f,
compared with the model's full-data setting; then alpha and beta for every (student, teacher) by the section 7
procedure - frozen and hashed; then seeds 6-10 of every arm (section 25.2). The full-data teacher T_full and the
same-size full-data teacher S_full are the section 20 / 23 runs, reused. Every run is skipped if its result file
exists; --max-hours stops before a new run. Then the section 25.5 rules.

    python -m rulkd.fewer --out results --datasets FD001 --max-hours 11

Writes fewer_runs_<subsets>.csv, fewer_effects_<subsets>.csv, fewer_controls_<subsets>.csv,
fewer_summary_<subsets>.csv, fewer_selection_<subsets>.csv and fewer_report_<subsets>.txt.
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import torch

from . import data, fd003, grid, report as rp, teacher_extend as te, teacher_search as ts, train

DATASETS = ["FD001", "FD002", "FD003"]
FRACTIONS = [0.1, 0.25, 0.5]
STUDENTS = ["D", "A", "B", "C"]
SELECT_SEED = 0
SEEDS = te.SEEDS                                     # 6-10
ALPHAS = [0.25, 0.5, 0.75, 1.0]                      # section 7 step 2
BETAS = [0.1, 0.3, 1.0, 3.0]                         # section 7 step 3
TEACHERS = ["T_full", "T_f", "S_full"]
KD_ARMS = ["kd_out", "kd_attn"]
PARTS = {"%s_%s" % (a, t): (a, t) for t in TEACHERS for a in KD_ARMS}     # arm label -> (loss, teacher)
ARMS = ["alone"] + list(PARTS)
FROZEN = "configs_frozen_fewer_%s.json"
MARGIN = rp.MARGIN                                   # 0.3


def fkey(f):
    return "%g" % f


def full_settings(out):
    """Step-2 settings of every model on the full training split: section 20 (FD001, FD002), section 23 (FD003)."""
    s = dict(te.load_frozen(out)["settings"])
    s["FD003"] = fd003.load_extend(out)["settings"]["FD003"]
    return {ds: s[ds] for ds in DATASETS}


def _hp(hp):
    return {k: v for k, v in hp.items() if v is not None}


def alone_cfg(ds, m, hp, seed, f):
    return dict(dataset=ds, model=m, arm="alone", seed=seed, frac=f, **_hp(hp))


def full_name(ds, m, hp, seed):
    """A reused full-data run (T_full, S_full and the full-data student reference)."""
    return ts._name(**te.cfgs(ds, m, hp, [seed])[0])


def teacher_name(full, ds, m, f, teacher, seed, tf_hp=None):
    if teacher == "T_full":
        return full_name(ds, "T", full[ds]["T"], seed)
    if teacher == "S_full":
        return full_name(ds, m, full[ds][m], seed)
    assert teacher == "T_f" and tf_hp is not None
    return ts._name(**alone_cfg(ds, "T", tf_hp, seed, f))


def kd_cfg(ds, m, hp, seed, f, arm, teacher, alpha, beta=None):
    c = dict(dataset=ds, model=m, arm=arm, seed=seed, frac=f, teacher=teacher, alpha=alpha, **_hp(hp))
    if arm == "kd_attn":
        c["beta"] = beta
    return c


def search_trials(ds, m, f, step, best=None):
    """Section 19.3 trials at fraction f (seed 0)."""
    return [dict(c, frac=f) for c in ts.trials(ds, m, step, best)]


def search(g, ds, m, f, full_hp):
    """Section 25.3 item 1: the section 19.3 search at f, then the full-data setting at f; the lower wins, a tie
    keeps the full-data setting. Returns the chosen setting and the step results."""
    b1 = ts.pick([g.run(**c) for c in search_trials(ds, m, f, 1)])
    b2 = ts.pick([b1] + [g.run(**c) for c in search_trials(ds, m, f, 2, b1["cfg"])])
    b3 = ts.pick([b2] + [g.run(**c) for c in search_trials(ds, m, f, 3, b2["cfg"])])
    full = g.run(**alone_cfg(ds, m, full_hp, SELECT_SEED, f))
    use_full = round(full["val_rmse"], 6) <= round(b3["val_rmse"], 6)
    rec = {"step1": ts.settings_of(b1["cfg"]), "step2": ts.settings_of(b2["cfg"]), "step3": ts.settings_of(b3["cfg"]),
           "full": dict(full_hp), "grid_val": b3["val_rmse"], "full_val": full["val_rmse"], "use_full": use_full}
    return dict(full_hp) if use_full else ts.settings_of(b3["cfg"]), rec


def search_names(ds, m, f, rec):
    """Every seed-0 run name of one search, replayed from its record."""
    names = {ts._name(**c) for c in search_trials(ds, m, f, 1)}
    names |= {ts._name(**c) for c in search_trials(ds, m, f, 2, rec["step1"])}
    names |= {ts._name(**c) for c in search_trials(ds, m, f, 3, rec["step2"])}
    return names | {ts._name(**alone_cfg(ds, m, rec["full"], SELECT_SEED, f))}


def kd_trials(ds, m, hp, f, teacher, alpha=None):
    """Section 7 steps 2 (alpha, kd_out) and 3 (beta, kd_attn, with alpha*) at seed 0."""
    if alpha is None:
        return [kd_cfg(ds, m, hp, SELECT_SEED, f, "kd_out", teacher, a) for a in ALPHAS]
    return [kd_cfg(ds, m, hp, SELECT_SEED, f, "kd_attn", teacher, alpha, b) for b in BETAS]


def tune_kd(g, ds, m, hp, f, teacher):
    a = grid.pick([g.run(**c) for c in kd_trials(ds, m, hp, f, teacher)])["cfg"]["alpha"]
    b = grid.pick([g.run(**c) for c in kd_trials(ds, m, hp, f, teacher, a)])["cfg"]["beta"]
    return {"alpha": a, "beta": b}


def reused_names(full, ds):
    """Section 25.2: T_full and S_full runs (seeds 0 and 6-10) that must exist before any section 25 run."""
    return [full_name(ds, m, full[ds][m], s) for m in ["T"] + STUDENTS for s in [SELECT_SEED] + SEEDS]


def select(g, ds, full):
    """Section 25.3 for one subset; returns the frozen record."""
    settings, searches, kd = {}, {}, {}
    for f in FRACTIONS:
        k = fkey(f)
        settings[k], searches[k], kd[k] = {}, {}, {}
        for m in ["T"] + STUDENTS:
            print("== search %s f=%s %s" % (ds, k, m), flush=True)
            settings[k][m], searches[k][m] = search(g, ds, m, f, full[ds][m])
            print("   chosen %s (%s)" % (settings[k][m], "full-data setting" if searches[k][m]["use_full"] else "grid"),
                  flush=True)
        for m in STUDENTS:
            kd[k][m] = {}
            for t in TEACHERS:
                tn = teacher_name(full, ds, m, f, t, SELECT_SEED, settings[k]["T"])
                print("== alpha, beta %s f=%s %s from %s" % (ds, k, m, t), flush=True)
                kd[k][m][t] = tune_kd(g, ds, m, settings[k][m], f, tn)
                print("   chosen %s" % kd[k][m][t], flush=True)
    return {"dataset": ds, "fractions": FRACTIONS, "students": STUDENTS, "teachers": TEACHERS, "settings": settings,
            "search": searches, "kd": kd, "full": full[ds], "alphas": ALPHAS, "betas": BETAS,
            "select_seed": SELECT_SEED, "seeds": SEEDS, "max_epochs": ts.MAX_EPOCHS, "patience": ts.PATIENCE}


def load_frozen(out, ds, full):
    meta = fd003._load_frozen(os.path.join(out, FROZEN % ds))
    assert meta["dataset"] == ds and meta["full"] == full[ds], "frozen file does not match the full-data settings"
    assert (meta["fractions"], meta["students"], meta["teachers"], meta["alphas"], meta["betas"], meta["select_seed"],
            meta["seeds"], meta["max_epochs"], meta["patience"]) == \
        (FRACTIONS, STUDENTS, TEACHERS, ALPHAS, BETAS, SELECT_SEED, SEEDS, ts.MAX_EPOCHS, ts.PATIENCE), \
        "frozen file does not match section 25"
    for k in map(fkey, FRACTIONS):
        for m in ["T"] + STUDENTS:
            r = meta["search"][k][m]
            assert meta["settings"][k][m] == (r["full"] if r["use_full"] else r["step3"])
    return meta


def arm_cfg(full, meta, ds, f, m, arm, seed):
    """The run configuration of one section 25.2 arm."""
    k = fkey(f)
    hp = meta["settings"][k][m]
    if arm == "alone":
        return alone_cfg(ds, m, hp, seed, f)
    a, t = PARTS[arm]
    tn = teacher_name(full, ds, m, f, t, seed, meta["settings"][k]["T"])
    w = meta["kd"][k][m][t]
    return kd_cfg(ds, m, hp, seed, f, a, tn, w["alpha"], w["beta"])


def confirm_cfgs(full, meta, ds):
    """Seeds 6-10: T_f first (it teaches), then every arm of every student."""
    out = []
    for f in FRACTIONS:
        out += [alone_cfg(ds, "T", meta["settings"][fkey(f)]["T"], s, f) for s in SEEDS]
        out += [arm_cfg(full, meta, ds, f, m, arm, s) for m in STUDENTS for arm in ARMS for s in SEEDS]
    return out


def plan_names(full, meta, ds):
    """Every new run name of section 25 for one subset."""
    names = set()
    for f in FRACTIONS:
        k = fkey(f)
        for m in ["T"] + STUDENTS:
            names |= search_names(ds, m, f, meta["search"][k][m])
        for m in STUDENTS:
            for t in TEACHERS:
                tn = teacher_name(full, ds, m, f, t, SELECT_SEED, meta["settings"][k]["T"])
                trials = kd_trials(ds, m, meta["settings"][k][m], f, tn)
                trials += kd_trials(ds, m, meta["settings"][k][m], f, tn, meta["kd"][k][m][t]["alpha"])
                names |= {ts._name(**c) for c in trials}
    return names | {ts._name(**c) for c in confirm_cfgs(full, meta, ds)}


def stage(g, out, ds, full):
    for n in reused_names(full, ds):
        assert os.path.exists(os.path.join(out, n + ".json")), "reused run missing: " + n
    path = os.path.join(out, FROZEN % ds)
    if not os.path.exists(path):
        fd003._freeze(path, select(g, ds, full))
        print("settings frozen:", path, flush=True)
    meta = load_frozen(out, ds, full)
    print("== confirmation %s, seeds %s" % (ds, SEEDS), flush=True)
    for c in confirm_cfgs(full, meta, ds):
        g.run(**c)
    return meta


# ---- section 25.5 rules ----
def effect(base, arm):
    """Q1 rule: base and arm are per-seed values (paired). Positive delta: the arm is better."""
    base, arm = np.asarray(base, float), np.asarray(arm, float)
    assert len(base) == len(arm) == len(SEEDS)
    delta = float(base.mean() - arm.mean())
    margin = max(MARGIN, float(base.std(ddof=1)))
    better, worse = int((arm < base).sum()), int((arm > base).sum())
    verdict = ("helps" if delta >= margin and better >= 4 else
               "hurts" if -delta >= margin and worse >= 4 else "no detectable difference")
    lo, hi = rp.bootstrap_ci(base - arm)
    return {"delta": delta, "margin": margin, "better": better, "worse": worse, "verdict": verdict,
            "ci_lo": lo, "ci_hi": hi}


def control(main, other):
    """Q2 / Q3 rule: main = the arm from T_full, other = the same loss from T_f or S_full (paired per seed).
    Positive delta: main better; margin max(0.3, sd of the main arm)."""
    main, other = np.asarray(main, float), np.asarray(other, float)
    assert len(main) == len(other) == len(SEEDS)
    d = float(other.mean() - main.mean())
    margin = max(MARGIN, float(main.std(ddof=1)))
    mb, ob = int((main < other).sum()), int((main > other).sum())
    verdict = ("main better" if d >= margin and mb >= 4 else
               "other better" if -d >= margin and ob >= 4 else "no detectable difference")
    return {"delta": d, "margin": margin, "main_better_seeds": mb, "other_better_seeds": ob, "verdict": verdict}


def runs(out, full, metas):
    rows = []

    def add(ds, f, m, arm, name):
        with open(os.path.join(out, name + ".json")) as fh:
            r = json.load(fh)
        rows.append({"dataset": ds, "frac": f, "model": m, "arm": arm, "seed": r["cfg"]["seed"],
                     "val_rmse": r["val_rmse"], "best_epoch": r["best_epoch"], "epochs_run": r["epochs_run"],
                     "params": r["params"], "alpha": r["cfg"]["alpha"], "beta": r["cfg"]["beta"], "name": name})
    for ds, meta in metas.items():
        for s in SEEDS:
            add(ds, 1.0, "T", "T_full", full_name(ds, "T", full[ds]["T"], s))
            for m in STUDENTS:
                add(ds, 1.0, m, "alone", full_name(ds, m, full[ds][m], s))
        for f in FRACTIONS:
            for s in SEEDS:
                add(ds, f, "T", "T_f", ts._name(**alone_cfg(ds, "T", meta["settings"][fkey(f)]["T"], s, f)))
                for m in STUDENTS:
                    for arm in ARMS:
                        add(ds, f, m, arm, ts._name(**arm_cfg(full, meta, ds, f, m, arm, s)))
    return pd.DataFrame(rows)


def _vals(df, ds, f, m, arm):
    v = df[(df.dataset == ds) & (df.frac == f) & (df.model == m) & (df.arm == arm)].sort_values("seed")
    assert list(v.seed) == SEEDS, (ds, f, m, arm)
    return v.val_rmse.to_numpy()


def decisions(df, value="val_rmse"):
    """Section 25.5 on a runs table (value: 'val_rmse', or a test column for section 25.6)."""
    d = df.assign(val_rmse=df[value])
    effects, controls = [], []
    for ds in d.dataset.unique():
        for f in FRACTIONS:
            for m in STUDENTS:
                base = _vals(d, ds, f, m, "alone")
                ref = _vals(d, ds, 1.0, m, "alone")
                gap = float(base.mean() - ref.mean())
                for arm in ARMS[1:]:
                    v = _vals(d, ds, f, m, arm)
                    e = effect(base, v)
                    effects.append(dict(dataset=ds, frac=f, model=m, arm=arm, alone=float(base.mean()),
                                        arm_mean=float(v.mean()), full_data=float(ref.mean()), gap=gap,
                                        recovered=(e["delta"] / gap) if gap >= e["margin"] else np.nan, **e))
                for a in KD_ARMS:
                    main = _vals(d, ds, f, m, a + "_T_full")
                    for t, q in (("T_f", "Q2"), ("S_full", "Q3")):
                        controls.append(dict(dataset=ds, frac=f, model=m, kd=a, question=q, other=t,
                                             **control(main, _vals(d, ds, f, m, "%s_%s" % (a, t)))))
    eff, ctl = pd.DataFrame(effects), pd.DataFrame(controls)
    summary = []
    for f in FRACTIONS:
        for arm in ARMS[1:]:
            e = eff[(eff.frac == f) & (eff.arm == arm)]
            n_help, n_hurt = int((e.verdict == "helps").sum()), int((e.verdict == "hurts").sum())
            primary = arm.endswith("_T_full")
            summary.append({"frac": f, "arm": arm, "cells": len(e), "helps": n_help, "hurts": n_hurt,
                            "no_difference": len(e) - n_help - n_hurt,
                            "statement": ("distillation helps students with fewer engines"
                                          if primary and len(e) == 12 and n_help >= 7 and n_hurt == 0 else "")})
    return eff, ctl, pd.DataFrame(summary)


def end_cycles(data_dir, ds, seed):
    """End cycle of every validation window, in data.make_windows order."""
    df = data.load_train(data_dir, ds)
    _, val_units = data.split_engines(df.unit.to_numpy(), seed)
    n = df.groupby("unit").cycle.max()
    return np.concatenate([np.arange(data.T_MIN, n[u] + 1) for u in val_units])


def padding_check(out, df, data_dir):
    """F-018: validation RMSE on windows ending at cycle >= data.WINDOW (no padding), per run; also checks that
    re-scoring the saved weights on all windows reproduces the stored val_rmse."""
    rows, cache = [], {}
    for r in df.itertuples():
        key = (r.dataset, r.seed)
        if key not in cache:
            d = data.prepare(data_dir, r.dataset, r.seed)
            t = end_cycles(data_dir, r.dataset, r.seed)
            assert len(t) == len(d["y_val"])
            cache[key] = (d["x_val"], d["y_val"], t)
        x, y, t = cache[key]
        net, _ = train.load_run(out, r.name)
        with torch.no_grad():
            p = np.concatenate([(net(torch.from_numpy(x[i:i + 4096])) * data.CAP).clamp(0, data.CAP).numpy()
                                for i in range(0, len(x), 4096)])
        err = (p - y * data.CAP) ** 2
        rows.append({"name": r.name, "val_rmse_rescored": float(np.sqrt(err.mean())),
                     "val_rmse_unpadded": float(np.sqrt(err[t >= data.WINDOW].mean()))})
    return pd.DataFrame(rows)


def report(out, datasets, data_dir=None, padding=True):
    full = full_settings(out)
    metas = {ds: load_frozen(out, ds, full) for ds in datasets}
    data_dir = data_dir or data.default_data_dir()
    df = runs(out, full, metas)
    if padding == "reuse":
        # the per-subset reports' re-scores (combined report built locally after the per-subset ones)
        pad = pd.concat([pd.read_csv(os.path.join(out, "fewer_runs_%s.csv" % ds))[
            ["name", "val_rmse_rescored", "val_rmse_unpadded"]] for ds in datasets]).drop_duplicates("name")
        assert set(pad.name) == set(df.name)
    elif padding:
        pad = padding_check(out, df, data_dir)
    if padding:
        df = df.merge(pad, on="name")
        assert (abs(df.val_rmse_rescored - df.val_rmse) < 1e-3).all(), "re-scored weights do not reproduce val_rmse"
    eff, ctl, summary = decisions(df)
    if padding:
        eff_u, ctl_u, summary_u = decisions(df, "val_rmse_unpadded")
        eff = eff.merge(eff_u[["dataset", "frac", "model", "arm", "delta", "verdict"]].rename(
            columns={"delta": "delta_unpadded", "verdict": "verdict_unpadded"}), on=["dataset", "frac", "model", "arm"])
    sel = []
    for ds, meta in metas.items():
        for k in meta["settings"]:
            for m in ["T"] + STUDENTS:
                r = meta["search"][k][m]
                sel.append({"dataset": ds, "frac": float(k), "model": m, "chosen": json.dumps(meta["settings"][k][m],
                                                                                            sort_keys=True),
                            "use_full": r["use_full"], "grid_val": r["grid_val"], "full_val": r["full_val"],
                            **({"kd": json.dumps(meta["kd"][k][m], sort_keys=True)} if m != "T" else {})})
    sel = pd.DataFrame(sel)
    lead = df[df.arm.isin(["alone", "T_full", "T_f"])].groupby(["dataset", "frac", "model", "arm"]).val_rmse.mean()
    tag = "-".join(datasets)
    df.to_csv(os.path.join(out, "fewer_runs_%s.csv" % tag), index=False)
    eff.to_csv(os.path.join(out, "fewer_effects_%s.csv" % tag), index=False)
    ctl.to_csv(os.path.join(out, "fewer_controls_%s.csv" % tag), index=False)
    summary.to_csv(os.path.join(out, "fewer_summary_%s.csv" % tag), index=False)
    sel.to_csv(os.path.join(out, "fewer_selection_%s.csv" % tag), index=False)
    detail = df.groupby(["dataset", "frac", "model", "arm"], sort=False).agg(
        val=("val_rmse", "mean"), val_sd=("val_rmse", "std"),
        best_epochs=("best_epoch", lambda x: " ".join(str(v) for v in x)),
        hit_cap=("epochs_run", lambda x: int((x >= ts.MAX_EPOCHS).sum()))).reset_index()
    with pd.option_context("display.width", 250, "display.max_columns", 40, "display.max_rows", 2000,
                           "display.max_colwidth", 120):
        text = ("Section 25 (validation only, seeds %s), subsets %s\n\nSummary (section 25.5)\n%s\n\n"
                "Effects of every distillation arm against the student alone at f\n%s\n\n"
                "Controls: Q2 (T_f) and Q3 (S_full) against T_full\n%s\n\nMean validation RMSE: alone, T_full, T_f\n%s\n\n"
                "Selection (seed 0)\n%s\n\nRuns\n%s\n") % (
            SEEDS, " ".join(datasets), summary.to_string(index=False), eff.round(3).to_string(index=False),
            ctl.round(3).to_string(index=False), lead.round(3).to_string(), sel.round(3).to_string(index=False),
            detail.round(3).to_string(index=False))
    with open(os.path.join(out, "fewer_report_%s.txt" % tag), "w") as f:
        f.write(text)
    print(text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    ap.add_argument("--data", default=None)
    ap.add_argument("--datasets", nargs="+", default=DATASETS, choices=DATASETS)
    ap.add_argument("--max-hours", type=float, default=None)
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    deadline = t0 + 3600 * args.max_hours if args.max_hours else None
    g = ts._Grid(args.out, args.data, [], ts.MAX_EPOCHS, verbose=args.verbose, deadline=deadline)
    full = full_settings(args.out)
    finished = False
    try:
        for ds in args.datasets:
            stage(g, args.out, ds, full)
        finished = True
    except grid.TimeUp:
        print("time guard: stopped after %.2f h; restart with these results attached" % args.max_hours, flush=True)
    print("done: %d new runs in %.1f min" % (g.n_new, (time.time() - t0) / 60), flush=True)
    if finished:
        report(args.out, args.datasets, args.data)


if __name__ == "__main__":
    main()
