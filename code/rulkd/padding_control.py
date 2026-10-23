"""Section 18.4 item 6(a): window 60 against 30 on validation windows ending at cycle >= 60 (no padding at
either length). Validation data only; never opens a test file.

    python -m rulkd.padding_control --out results

Writes families_padding_validation.csv: per dataset, configuration, window and seed, the validation RMSE on all
windows and on the windows ending at cycle >= 60.
"""
import argparse
import csv
import json
import os

import numpy as np
import torch

from . import data, families, grid, reference, train

PAIRS = ("A", "D", "SA", "SD", "LM", "LS", "MLP", "GBT")  # section 18.4 C2
UNPADDED_FROM = 60


def end_cycles(data_dir, ds, seed):
    """End cycle t of every validation window, in the order data.prepare builds them."""
    df = data.load_train(data_dir, ds)
    _, val_units = data.split_engines(df.unit.to_numpy(), seed)
    n = df.groupby("unit").cycle.max()
    return np.concatenate([np.arange(data.T_MIN, n[u] + 1) for u in val_units])


def rmse(pred_scaled, y):
    return float(np.sqrt(np.mean((np.clip(pred_scaled, 0, 1) * data.CAP - y * data.CAP) ** 2)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    ap.add_argument("--data", default=None)
    ap.add_argument("--seeds", nargs="+", type=int, default=list(range(10)))
    args = ap.parse_args()
    data_dir = args.data or data.default_data_dir()
    torch.set_num_threads(4)

    fam = families.load_frozen(args.out)
    with open(os.path.join(args.out, grid.FROZEN)) as f:
        main_meta = json.load(f)
    with open(os.path.join(args.out, reference.OUT_SUB, "frozen.json")) as f:
        ref30 = json.load(f)
    ref60_dir = os.path.join(args.out, "%s_w60" % reference.OUT_SUB)
    stored30 = {}
    with open(os.path.join(args.out, "test_metrics_reference.csv")) as f:
        for r in csv.DictReader(f):
            stored30[(r["dataset"], r["model"], int(r["seed"]))] = float(r["val_rmse"])

    rows = []
    for ds in families.DATASETS:
        for seed in args.seeds:
            t_end = end_cycles(data_dir, ds, seed)
            keep = t_end >= UNPADDED_FROM
            d = {w: data.prepare(data_dir, ds, seed, window=w) for w in (30, 60)}
            assert len(t_end) == len(d[30]["y_val"]) == len(d[60]["y_val"])
            assert np.array_equal(d[30]["y_val"], d[60]["y_val"])
            for m in PAIRS:
                for w in (30, 60):
                    x, y = d[w]["x_val"], d[w]["y_val"]
                    if m in ("MLP", "GBT"):
                        if w == 30:  # not saved in the reference run: refit, deterministic, checked below
                            model_, res = reference.fit(m, d[30], seed, ref30["%s %s" % (ds, m)])
                            assert abs(res["val_rmse"] - stored30[(ds, m, seed)]) < 1e-6, (ds, m, seed)
                            if m == "GBT":
                                p = reference.predict_gbt(model_, res["best_iter"], x)
                            else:
                                with torch.no_grad():
                                    p = model_.eval()(torch.from_numpy(x)).numpy()
                        else:
                            predict, _ = reference.load_model(ref60_dir, ds, m, seed, 60)
                            p = predict(x)
                    else:
                        window = None if w == 30 else 60
                        if m in ("A", "D") and w == 30:  # main-grid run
                            hp = main_meta["settings"][ds][m]
                            cfg = dict(dataset=ds, model=m, arm="alone", seed=seed,
                                       **{k: hp[k] for k in ("lr", "dropout", "wd")})
                            name = train.run_name({**train.DEFAULTS, **cfg, "max_epochs": main_meta["max_epochs"]})
                        else:
                            hp = fam["settings"][ds][families.config_key(m, window)]
                            name = train.run_name({**train.DEFAULTS, "dataset": ds, "model": m, "arm": "alone",
                                                   "seed": seed, "window": window, **hp,
                                                   "max_epochs": fam["max_epochs"]})
                        net, res = train.load_run(args.out, name)
                        with torch.no_grad():
                            p = net(torch.from_numpy(x)).numpy()
                        assert abs(rmse(p, y) - res["val_rmse"]) < 1e-3, (name, rmse(p, y), res["val_rmse"])
                    rows.append({"dataset": ds, "model": m, "window": w, "seed": seed,
                                 "val_rmse_all": rmse(p, y), "val_rmse_t60": rmse(p[keep], y[keep]),
                                 "n_all": len(y), "n_t60": int(keep.sum())})
                    print("%s s%d %s@%d all %.3f t>=60 %.3f" % (ds, seed, m, w, rows[-1]["val_rmse_all"],
                                                                 rows[-1]["val_rmse_t60"]), flush=True)
    path = os.path.join(args.out, "families_padding_validation.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("wrote", path, len(rows), "rows")


if __name__ == "__main__":
    main()
