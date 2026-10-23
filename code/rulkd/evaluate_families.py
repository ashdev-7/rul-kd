"""Test-set evaluation for Amendment B (training-protocol.md, section 18). Runs once; refuses a second time.

    python -m rulkd.evaluate_families --out results --seeds 0 1 2 3 4 5 6 7 8 9

Covers every new configuration of section 18: the GPU runs of rulkd.families and the window-60 MLP and GBT
saved by rulkd.reference --window 60 --save-models. Starts only when every one of them exists.
"""
import argparse
import csv
import os

import numpy as np
import torch

from . import data, evaluate_test, families, reference, train

CPU_WINDOW = 60  # section 18.3: MLP and GBT are new only at window 60


def cpu_rows(seeds, datasets):
    return [("B", ds, kind, CPU_WINDOW, seed) for ds in datasets for kind in ("GBT", "MLP") for seed in seeds]


def missing(out, gpu_rows, seeds, datasets):
    miss = [r[5] for r in gpu_rows if not (os.path.exists(os.path.join(out, r[5] + ".json"))
                                           and os.path.exists(os.path.join(out, r[5] + ".pt")))]
    ref_dir = os.path.join(out, "%s_w%d" % (reference.OUT_SUB, CPU_WINDOW))
    for _, ds, kind, w, seed in cpu_rows(seeds, datasets):
        stem = os.path.join(ref_dir, reference.model_stem(ds, kind, seed, w))
        if not (os.path.exists(stem + ".json") and os.path.exists(stem + (".pkl" if kind == "GBT" else ".pt"))):
            miss.append(stem)
    return miss


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    ap.add_argument("--data", default=None)
    ap.add_argument("--seeds", nargs="+", type=int, default=list(range(10)))
    args = ap.parse_args()
    data_dir = args.data or data.default_data_dir()

    done = os.path.join(args.out, "test_metrics_families.csv")
    if os.path.exists(done):
        raise SystemExit("section 18 test set already evaluated: %s exists" % done)
    meta = families.load_frozen(args.out)
    configs, datasets = families.plan_of(meta)
    gpu_rows = families.expected_rows(meta["settings"], args.seeds, meta["max_epochs"], configs, datasets)
    miss = missing(args.out, gpu_rows, args.seeds, datasets)
    if miss:
        raise SystemExit("%d runs missing, e.g. %s" % (len(miss), miss[:3]))

    cache, out_rows, engine_rows, lengths = {}, [], [], {}

    def test_windows(ds, seed, window):
        if (ds, seed, window) not in cache:
            cache[(ds, seed, window)] = data.prepare_test(data_dir, ds, seed, window)
        if ds not in lengths:  # cycles recorded per test engine, in prepare_test's engine order (sorted ids)
            test_df, _ = data.load_test(data_dir, ds)
            lengths[ds] = test_df.groupby("unit").cycle.max().sort_index()
        return cache[(ds, seed, window)]

    def row(cond, ds, name, window, seed, run, pred_scaled, val_rmse, best_epoch, params, truth):
        pred = np.clip(pred_scaled, 0, 1) * data.CAP
        # section 18.4 item 6(b): per-engine predictions, kept from this single read
        assert len(lengths[ds]) == len(truth) == len(pred)
        for unit, n, t_, p_ in zip(lengths[ds].index, lengths[ds].values, truth, pred):
            engine_rows.append({"dataset": ds, "model": name, "window": window, "seed": seed, "unit": int(unit),
                                "cycles": int(n), "truth": float(t_), "pred": float(p_)})
        return {"condition": cond, "dataset": ds, "model": name, "window": window, "seed": seed, "run": run,
                "val_rmse": val_rmse, "best_epoch": best_epoch, "params": params,
                "rmse": float(np.sqrt(np.mean((pred - truth) ** 2))), "score": evaluate_test.nasa_score(pred, truth)}

    for cond, ds, name, window, seed, run in gpu_rows:
        x, truth = test_windows(ds, seed, window)
        net, results = train.load_teacher(args.out, run)
        with torch.no_grad():
            p = net(torch.from_numpy(x)).numpy()
        r = results[0]
        out_rows.append(row(cond, ds, name, window, seed, run, p, r["val_rmse"], r["best_epoch"], r["params"], truth))

    ref_dir = os.path.join(args.out, "%s_w%d" % (reference.OUT_SUB, CPU_WINDOW))
    for cond, ds, kind, window, seed in cpu_rows(args.seeds, datasets):
        x, truth = test_windows(ds, seed, window)
        predict, info = reference.load_model(ref_dir, ds, kind, seed, window)
        out_rows.append(row(cond, ds, kind, window, seed, reference.model_stem(ds, kind, seed, window), predict(x),
                            info["val_rmse"], info.get("best_epoch", info.get("best_iter")), info["params"], truth))

    tmp = done + ".tmp"
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0]))
        w.writeheader()
        w.writerows(out_rows)
    eng = os.path.join(args.out, "test_predictions_families.csv")
    with open(eng + ".tmp", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(engine_rows[0]))
        w.writeheader()
        w.writerows(engine_rows)
    os.replace(eng + ".tmp", eng)
    os.replace(tmp, done)  # written last: its existence marks the single read as complete
    print("wrote", done, len(out_rows), "rows and", eng, len(engine_rows), "engine rows")


if __name__ == "__main__":
    main()
