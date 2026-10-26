"""Section 20.5: the section 19.5 decision rule on seeds 6-10 of the section 20 settings. Validation only.

    python -m rulkd.teacher_extend_report --out results

Written before any section 20 result existed. Writes teacher_extend_table.csv (every model and subset: start and
chosen settings, seeds 0-2 scores, seeds 6-10 for both settings), teacher_extend_trials.csv (every ladder step)
and teacher_extend_report.txt.
"""
import argparse
import json
import os
import statistics

import pandas as pd

from . import teacher_extend as te, teacher_report, teacher_search as ts


def _val(out, cfg):
    with open(os.path.join(out, ts._name(**cfg) + ".json")) as f:
        return json.load(f)


def runs(out, meta):
    """One row per (dataset, model, seed 6-10): the section 20 setting and the section 19 setting."""
    rows = []
    for ds in ts.DATASETS:
        for m in ts.MODELS:
            new, old = meta["settings"][ds][m], meta["start"][ds][m]
            for cn, co in zip(te.cfgs(ds, m, new, te.SEEDS), te.cfgs(ds, m, old, te.SEEDS)):
                rn, ro = _val(out, cn), _val(out, co)
                rows.append({"dataset": ds, "model": m, "seed": cn["seed"], "val_rmse": rn["val_rmse"],
                             "train_rmse_eval": rn["train_rmse_eval"], "best_epoch": rn["best_epoch"],
                             "epochs_run": rn["epochs_run"], "val_rmse_s19": ro["val_rmse"]})
    return pd.DataFrame(rows)


def table(out, meta, df):
    rows = []
    for ds in ts.DATASETS:
        for m in ts.MODELS:
            new, old = meta["settings"][ds][m], meta["start"][ds][m]
            g = df[(df.dataset == ds) & (df.model == m)]
            sel = {k: statistics.mean(_val(out, c)["val_rmse"] for c in te.cfgs(ds, m, hp, te.SELECT_SEEDS))
                   for k, hp in (("start", old), ("chosen", new))}
            rows.append({"dataset": ds, "model": m, "start": json.dumps(old, sort_keys=True),
                         "chosen": json.dumps(new, sort_keys=True), "changed": new != old,
                         "at_ladder_end": ",".join(te.at_ladder_end(old, new)),
                         "sel_start": sel["start"], "sel_chosen": sel["chosen"],
                         "val": g.val_rmse.mean(), "val_sd": g.val_rmse.std(), "train": g.train_rmse_eval.mean(),
                         "val_s19": g.val_rmse_s19.mean(), "val_s19_sd": g.val_rmse_s19.std(),
                         "gain_vs_s19": g.val_rmse.mean() - g.val_rmse_s19.mean(),
                         "best_epochs": " ".join(str(e) for e in g.best_epoch),
                         "hit_cap": int((g.epochs_run >= ts.MAX_EPOCHS).sum())})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    meta = te.load_frozen(args.out)
    df = runs(args.out, meta)
    decisions, students = [], []
    for ds in ts.DATASETS:
        d, s = teacher_report.decide(df, ds)
        decisions.append(d)
        students += s
    tab = table(args.out, meta, df)
    tab.to_csv(os.path.join(args.out, "teacher_extend_table.csv"), index=False)
    trials = pd.DataFrame(meta["trials"])
    trials.to_csv(os.path.join(args.out, "teacher_extend_trials.csv"), index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.max_rows", 500,
                           "display.max_colwidth", 80):
        text = ("Section 20 (validation only)\n\nSettings: start (section 19) and chosen\n%s\n\nSeeds %s\n%s\n\n"
                "Decision (section 19.5 rule on seeds %s)\n%s\n\nTeacher lead over each student\n%s\n\n"
                "Ladder steps (seeds 0-2 means)\n%s\n") % (
            tab[["dataset", "model", "start", "chosen", "at_ladder_end", "sel_start", "sel_chosen"]].round(3)
            .to_string(index=False), te.SEEDS,
            tab.drop(columns=["start", "chosen"]).round(3).to_string(index=False), te.SEEDS,
            pd.DataFrame(decisions).round(3).to_string(index=False),
            pd.DataFrame(students).round(3).to_string(index=False),
            trials.round(3).to_string(index=False) if len(trials) else "(none)")
    with open(os.path.join(args.out, "teacher_extend_report.txt"), "w") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    main()
