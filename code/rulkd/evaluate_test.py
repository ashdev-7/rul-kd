"""Test-set evaluation (training-protocol.md, sections 9 and 17.3). Runs once; refuses a second time.

    python -m rulkd.evaluate_test --out results --seeds 0 1 2 3 4 5 6 7 8 9

Covers the main grid and Amendment A in one pass, and starts only when every run of both exists.
"""
import argparse
import csv
import json
import os

import numpy as np
import torch

from . import amend, data, grid, train


def nasa_score(pred, truth):
    e = pred - truth
    return float(np.sum(np.where(e < 0, np.exp(-e / 13.0) - 1.0, np.exp(e / 10.0) - 1.0)))


def all_rows(meta, seeds):
    """(condition, dataset, model, arm, seed, run) for every row of the results tables."""
    rows = [("main",) + r for r in grid.expected_final_runs(meta["settings"], meta["datasets"], seeds,
                                                               meta["students"], meta["with_self"],
                                                               meta["max_epochs"])]
    rows += amend.expected_rows(meta["settings"], meta["datasets"], seeds, meta["students"], meta["max_epochs"])
    return rows


def missing_runs(out, rows):
    return [m for r in rows for m in r[5].split(train.ENSEMBLE_SEP)
            if not (os.path.exists(os.path.join(out, m + ".json")) and os.path.exists(os.path.join(out, m + ".pt")))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    ap.add_argument("--data", default=None)
    ap.add_argument("--seeds", nargs="+", type=int, default=list(range(10)))
    args = ap.parse_args()
    data_dir = args.data or data.default_data_dir()

    done = os.path.join(args.out, "test_metrics.csv")
    if os.path.exists(done):
        raise SystemExit("test set already evaluated: %s exists" % done)
    meta = amend.load_frozen(args.out)
    rows = all_rows(meta, args.seeds)
    missing = missing_runs(args.out, rows)
    if missing:
        raise SystemExit("%d runs missing, e.g. %s" % (len(missing), missing[:3]))

    out_rows, cache, val_cache = [], {}, {}
    for cond, ds, name, arm, seed, run in rows:
        if (ds, seed) not in cache:
            cache[(ds, seed)] = data.prepare_test(data_dir, ds, seed)
        x, truth = cache[(ds, seed)]
        net, results = train.load_teacher(args.out, run)
        with torch.no_grad():
            pred = (net(torch.from_numpy(x)) * data.CAP).clamp(0, data.CAP).numpy()
        if len(results) == 1:
            val_rmse, best_epoch = results[0]["val_rmse"], results[0]["best_epoch"]
        else:  # an ensemble scored directly: its validation RMSE is computed here
            if (ds, seed) not in val_cache:
                d = data.prepare(data_dir, ds, seed)
                val_cache[(ds, seed)] = (torch.from_numpy(d["x_val"]), torch.from_numpy(d["y_val"]))
            val_rmse, best_epoch = train.rmse_cycles(net, *val_cache[(ds, seed)]), ""
        out_rows.append({"condition": cond, "dataset": ds, "model": name, "arm": arm, "seed": seed, "run": run,
                         "val_rmse": val_rmse, "best_epoch": best_epoch,
                         "rmse": float(np.sqrt(np.mean((pred - truth) ** 2))),
                         "score": nasa_score(pred, truth)})
    tmp = done + ".tmp"
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0]))
        w.writeheader()
        w.writerows(out_rows)
    os.replace(tmp, done)
    print("wrote", done, len(out_rows), "rows")


if __name__ == "__main__":
    main()
