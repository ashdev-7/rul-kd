"""Reference rows from plan-of-action v1.3 (Stage 6, item 0): a gradient-boosted tree and an MLP.

Added after the main test evaluation (decision log D-039): they do not enter any distillation comparison;
they show where the Transformers stand against simple models under the same pipeline.

    python -m rulkd.reference --out results --seeds 0 1 2 3 4 5 6 7 8 9

Same data, splits, scaling, windows, labels and seeds as the main study. Tuning on seed 0's validation split
only, 12 trials per model and dataset, mirroring section 6: a 3 x 3 grid, then a 4-value regulariser sweep at
the best cell. The test set is read once, after all final runs exist, into test_metrics_reference.csv.
"""
import argparse
import csv
import itertools
import json
import os
import pickle
import time

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingRegressor

from . import data, evaluate_test, model, train

OUT_SUB = "reference"
GBT_GRID = {"learning_rate": [0.03, 0.1, 0.3], "max_leaf_nodes": [15, 31, 63]}
GBT_REG = [0.0, 0.1, 1.0, 10.0]  # l2_regularization; 0.0 is the grid's own value
GBT_MAX_ITER = 500
MLP_GRID = {"lr": [1e-3, 3e-4, 1e-4], "dropout": [0.0, 0.1, 0.3]}
MLP_REG = [0.0, 1e-4, 1e-3, 1e-2]  # weight decay; 1e-4 is the grid's own value
MLP_HIDDEN = 64


def features(x):
    """Per-sensor last value, mean, standard deviation and least-squares slope over the window: 56 features."""
    t = np.arange(x.shape[1], dtype=np.float32)
    t = (t - t.mean()) / ((t - t.mean()) ** 2).sum()
    slope = np.einsum("nts,t->ns", x, t)
    return np.concatenate([x[:, -1], x.mean(1), x.std(1), slope], axis=1).astype(np.float32)


def rmse(pred, y):
    """RMSE in cycles; both in units of the cap, prediction clipped to [0, CAP]."""
    return float(np.sqrt(np.mean((np.clip(pred, 0, 1) * data.CAP - y * data.CAP) ** 2)))


def fit_gbt(d, seed, learning_rate, max_leaf_nodes, l2):
    """Boosting rounds chosen on the validation split (the analogue of early stopping)."""
    m = HistGradientBoostingRegressor(learning_rate=learning_rate, max_leaf_nodes=max_leaf_nodes,
                                      l2_regularization=l2, max_iter=GBT_MAX_ITER, early_stopping=False,
                                      random_state=seed)
    m.fit(features(d["x_train"]), d["y_train"])
    curve = [rmse(p, d["y_val"]) for p in m.staged_predict(features(d["x_val"]))]
    best = int(np.argmin(curve))
    return m, {"val_rmse": curve[best], "best_iter": best + 1, "train_rmse_eval": None}


def predict_gbt(m, best_iter, x):
    for i, p in enumerate(m.staged_predict(features(x))):
        if i + 1 == best_iter:
            return p
    raise ValueError(best_iter)


class MLP(torch.nn.Module):
    def __init__(self, dropout, window=data.WINDOW):
        super().__init__()
        n_in = window * model.N_SENSORS
        self.net = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(n_in, MLP_HIDDEN), torch.nn.ReLU(),
                                       torch.nn.Dropout(dropout), torch.nn.Linear(MLP_HIDDEN, MLP_HIDDEN),
                                       torch.nn.ReLU(), torch.nn.Dropout(dropout), torch.nn.Linear(MLP_HIDDEN, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def fit_mlp(d, seed, lr, dropout, wd):
    """Same optimiser, batch, warm-up, clipping, epochs and early stopping as train.run."""
    train.set_seed(seed)
    net = MLP(dropout, d["x_train"].shape[1])
    x_tr, y_tr = torch.from_numpy(d["x_train"]), torch.from_numpy(d["y_train"])
    x_va, y_va = torch.from_numpy(d["x_val"]), torch.from_numpy(d["y_val"])
    opt = torch.optim.AdamW(net.parameters(), lr=lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=wd)
    n = len(x_tr)
    warmup_steps = train.WARMUP_EPOCHS * ((n + train.BATCH - 1) // train.BATCH)
    gen = torch.Generator().manual_seed(seed)
    best_val, best_epoch, best_state, step = float("inf"), -1, None, 0
    for epoch in range(train.DEFAULTS["max_epochs"]):
        net.train()
        perm = torch.randperm(n, generator=gen)
        for i in range(0, n, train.BATCH):
            idx = perm[i:i + train.BATCH]
            step += 1
            for g in opt.param_groups:
                g["lr"] = lr * min(1.0, step / warmup_steps)
            loss = torch.nn.functional.mse_loss(net(x_tr[idx]), y_tr[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), train.CLIP)
            opt.step()
        val = train.rmse_cycles(net, x_va, y_va)
        if val < best_val:
            best_val, best_epoch = val, epoch + 1
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        elif epoch + 1 - best_epoch >= train.DEFAULTS["patience"]:
            break
    net.load_state_dict(best_state)
    net.eval()
    return net, {"val_rmse": best_val, "best_epoch": best_epoch, "epochs_run": epoch + 1,
                 "train_rmse_eval": train.rmse_cycles(net, x_tr, y_tr)}


def fit(kind, d, seed, hp):
    if kind == "GBT":
        return fit_gbt(d, seed, hp["learning_rate"], hp["max_leaf_nodes"], hp["l2"])
    return fit_mlp(d, seed, hp["lr"], hp["dropout"], hp["wd"])


def trials(kind):
    """The 12 settings of section 6's shape: 3 x 3 grid at the default regulariser, then the regulariser sweep."""
    if kind == "GBT":
        grid = [{"learning_rate": a, "max_leaf_nodes": b, "l2": 0.0} for a, b in
                itertools.product(GBT_GRID["learning_rate"], GBT_GRID["max_leaf_nodes"])]
        return grid, "l2", GBT_REG
    grid = [{"lr": a, "dropout": b, "wd": 1e-4} for a, b in itertools.product(MLP_GRID["lr"], MLP_GRID["dropout"])]
    return grid, "wd", MLP_REG


def tune(kind, d):
    grid, reg_key, reg_values = trials(kind)
    log = []
    for hp in grid:
        log.append((hp, fit(kind, d, 0, hp)[1]["val_rmse"]))
    best = min(log, key=lambda r: r[1])[0]
    for v in reg_values:
        if v != best[reg_key]:
            hp = {**best, reg_key: v}
            log.append((hp, fit(kind, d, 0, hp)[1]["val_rmse"]))
    best = min(log, key=lambda r: r[1])[0]
    return best, [{"hp": h, "val_rmse": v} for h, v in log]


def model_stem(ds, kind, seed, window):
    return "%s_%s_w%d_s%d" % (ds, kind, window, seed)


def save_model(out, ds, kind, seed, window, hp, m, res):
    """Section 18: one file of weights (MLP state dict, or the pickled GBT) and one JSON per final run."""
    stem = os.path.join(out, model_stem(ds, kind, seed, window))
    if kind == "GBT":
        with open(stem + ".pkl", "wb") as f:
            pickle.dump(m, f)
    else:
        torch.save(m.state_dict(), stem + ".pt")
    info = {"dataset": ds, "model": kind, "seed": seed, "window": window, "hp": hp, **res,
            "params": (int(sum(len(p_.nodes) for it in m._predictors[:res["best_iter"]] for p_ in it))
                       if kind == "GBT" else sum(q.numel() for q in m.parameters()))}
    with open(stem + ".json", "w") as f:
        json.dump(info, f, indent=1)


def load_model(out, ds, kind, seed, window):
    """Returns (predict function on a window array -> scaled RUL, info)."""
    stem = os.path.join(out, model_stem(ds, kind, seed, window))
    with open(stem + ".json") as f:
        info = json.load(f)
    if kind == "GBT":
        with open(stem + ".pkl", "rb") as f:
            m = pickle.load(f)
        return (lambda x: predict_gbt(m, info["best_iter"], x)), info
    net = MLP(info["hp"]["dropout"], window)
    net.load_state_dict(torch.load(stem + ".pt", map_location="cpu"))
    net.eval()

    def predict(x):
        with torch.no_grad():
            return net(torch.from_numpy(x)).numpy()
    return predict, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    ap.add_argument("--data", default=None)
    ap.add_argument("--seeds", nargs="+", type=int, default=list(range(10)))
    ap.add_argument("--window", type=int, default=data.WINDOW)
    ap.add_argument("--save-models", action="store_true",
                    help="section 18: save the final models and stop before the test set "
                         "(read once by rulkd.evaluate_families)")
    args = ap.parse_args()
    data_dir = args.data or data.default_data_dir()
    torch.set_num_threads(4)
    if args.window != data.WINDOW and not args.save_models:
        raise SystemExit("window %d belongs to section 18: use --save-models" % args.window)
    out = os.path.join(args.out, OUT_SUB if args.window == data.WINDOW else "%s_w%d" % (OUT_SUB, args.window))
    os.makedirs(out, exist_ok=True)
    done = os.path.join(args.out, "test_metrics_reference.csv")
    if os.path.exists(done) and not args.save_models:
        raise SystemExit("reference test set already evaluated: %s exists" % done)

    datasets = ["FD001", "FD002"]
    frozen, rows = {}, []
    for ds in datasets:
        d0 = data.prepare(data_dir, ds, 0, window=args.window)
        for kind in ("GBT", "MLP"):
            path = os.path.join(out, "tuning_%s_%s.json" % (ds, kind))
            if os.path.exists(path):  # tuning is deterministic (seed 0, CPU), so a finished file is reused
                with open(path) as f:
                    saved = json.load(f)
                best, log = saved["best"], saved["trials"]
                frozen[(ds, kind)] = best
                print("%s %s reused: %s  (best val %.3f, %d trials)" % (
                    ds, kind, best, min(r["val_rmse"] for r in log), len(log)), flush=True)
                continue
            t0 = time.time()
            best, log = tune(kind, d0)
            frozen[(ds, kind)] = best
            with open(path, "w") as f:
                json.dump({"best": best, "trials": log, "seconds": time.time() - t0}, f, indent=1)
            print("%s %s tuned: %s  (best val %.3f, %d trials)" % (
                ds, kind, best, min(r["val_rmse"] for r in log), len(log)), flush=True)
    with open(os.path.join(out, "frozen.json"), "w") as f:
        json.dump({"%s %s" % k: v for k, v in frozen.items()}, f, indent=1)

    # final runs on every seed with the frozen setting; models kept in memory, test read once at the end
    models = {}
    for ds in datasets:
        for seed in args.seeds:
            d = data.prepare(data_dir, ds, seed, window=args.window)
            for kind in ("GBT", "MLP"):
                m, res = fit(kind, d, seed, frozen[(ds, kind)])
                models[(ds, kind, seed)] = (m, res)
                print("%s %s s%d val %.3f" % (ds, kind, seed, res["val_rmse"]), flush=True)
                if args.save_models:
                    save_model(out, ds, kind, seed, args.window, frozen[(ds, kind)], m, res)
    if args.save_models:
        print("models saved in", out, "- test set not read", flush=True)
        return
    for ds in datasets:
        for seed in args.seeds:
            x, truth = data.prepare_test(data_dir, ds, seed)
            for kind in ("GBT", "MLP"):
                m, res = models[(ds, kind, seed)]
                if kind == "GBT":
                    p = predict_gbt(m, res["best_iter"], x)
                    params = int(sum(len(p_.nodes) for it in m._predictors[:res["best_iter"]] for p_ in it))  # tree nodes
                else:
                    with torch.no_grad():
                        p = m(torch.from_numpy(x)).numpy()
                    params = sum(q.numel() for q in m.parameters())
                pred = np.clip(p, 0, 1) * data.CAP
                rows.append({"condition": "reference", "dataset": ds, "model": kind, "arm": "alone", "seed": seed,
                             "val_rmse": res["val_rmse"], "best_epoch": res.get("best_epoch", res.get("best_iter")),
                             "rmse": float(np.sqrt(np.mean((pred - truth) ** 2))),
                             "score": evaluate_test.nasa_score(pred, truth), "params": params})
    tmp = done + ".tmp"
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, done)
    print("wrote", done, len(rows), "rows")


if __name__ == "__main__":
    main()
