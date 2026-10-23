"""Amendment B (training-protocol.md, section 18): model families and window length, 'alone' only.

Tunes every new configuration first (section 7 step 1, seed 0), freezes and hashes the settings, then runs
seeds 0-9. Every run is skipped if its result file exists; --max-hours stops before a new run.

    python -m rulkd.families --out results --seeds 0 1 2 3 4 5 6 7 8 9 --max-hours 11

The window-60 MLP and GBT run on CPU in rulkd.reference (--window 60 --save-models).
"""
import argparse
import json
import os
import time

from . import grid, train

FROZEN = "configs_frozen_families.json"
DATASETS = ["FD001", "FD002"]
# (model, window) in the run order of section 18.6; window None = 30. Later entries are cut first.
CONFIGS = [("LL", None), ("LM", None), ("LS", None),
           ("SA", None), ("SD", None), ("ST", None),
           ("A", 60), ("D", 60),
           ("LM", 60), ("LS", 60),
           ("SA", 60), ("SD", 60)]


def _name(max_epochs, **cfg):
    return train.run_name({**train.DEFAULTS, **cfg, "max_epochs": max_epochs})


def config_key(m, window):
    return "%s_w%d" % (m, 30 if window is None else window)


def tuning_trials(ds, m, window, stage_one_best=None):
    """Section 7 step 1: 9 trials (lr x dropout at wd 1e-4), then the wd sweep at the best cell (3 new)."""
    base = dict(dataset=ds, model=m, arm="alone", seed=0, window=window)
    if stage_one_best is None:
        return [dict(base, lr=lr, dropout=p, wd=1e-4) for lr in grid.LRS for p in grid.DROPOUTS]
    return [dict(base, lr=stage_one_best["lr"], dropout=stage_one_best["dropout"], wd=wd) for wd in grid.WDS]


def tune(g, ds, m, window):
    first = [g.run(**c) for c in tuning_trials(ds, m, window)]
    b = grid.pick(first)["cfg"]
    second = [g.run(**c) for c in tuning_trials(ds, m, window, b)]
    b = grid.pick(second)["cfg"]
    return {"lr": b["lr"], "dropout": b["dropout"], "wd": b["wd"]}


def plan_of(meta):
    """Configurations and datasets as recorded in the frozen file: the single source for finals and evaluation."""
    return [(m, w) for m, w in meta["configs"]], list(meta["datasets"])


def final_cfgs(frozen, seeds, configs, datasets):
    out = []
    for m, window in configs:
        for ds in datasets:
            hp = frozen[ds][config_key(m, window)]
            for seed in seeds:
                out.append(dict(dataset=ds, model=m, arm="alone", seed=seed, window=window, **hp))
    return out


def expected_rows(frozen, seeds, max_epochs, configs, datasets):
    """(condition, dataset, model, window, seed, run) for every section 18 GPU row."""
    return [("B", c["dataset"], c["model"], 30 if c["window"] is None else c["window"], c["seed"],
             _name(max_epochs, **c)) for c in final_cfgs(frozen, seeds, configs, datasets)]


def load_frozen(out):
    path = os.path.join(out, FROZEN)
    with open(path + ".sha256") as f:
        assert f.read().strip() == grid.file_hash(path), "frozen settings were modified"
    with open(path) as f:
        return json.load(f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    ap.add_argument("--data", default=None)
    ap.add_argument("--seeds", nargs="+", type=int, default=list(range(10)))
    ap.add_argument("--max-epochs", type=int, default=60)
    ap.add_argument("--max-hours", type=float, default=None)
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()
    deadline = t0 + 3600 * args.max_hours if args.max_hours else None
    g = grid.Grid(args.out, args.data, [], args.max_epochs, verbose=args.verbose, deadline=deadline)
    path = os.path.join(args.out, FROZEN)
    try:
        if not os.path.exists(path):
            frozen = {ds: {} for ds in DATASETS}
            for m, window in CONFIGS:
                for ds in DATASETS:
                    print("== tune %s %s" % (ds, config_key(m, window)), flush=True)
                    frozen[ds][config_key(m, window)] = tune(g, ds, m, window)
            meta = {"settings": frozen, "configs": [[m, w] for m, w in CONFIGS], "datasets": DATASETS,
                    "max_epochs": args.max_epochs}
            with open(path, "w") as f:
                json.dump(meta, f, indent=1, sort_keys=True)
            with open(path + ".sha256", "w") as f:
                f.write(grid.file_hash(path))
            print("settings frozen:", path, flush=True)
        meta = load_frozen(args.out)
        configs, datasets = plan_of(meta)
        assert configs == CONFIGS and datasets == DATASETS and meta["max_epochs"] == args.max_epochs,             "frozen file does not match this code's section 18 plan"
        g.max_epochs = meta["max_epochs"]
        for c in final_cfgs(meta["settings"], args.seeds, configs, datasets):
            g.run(**c)
    except grid.TimeUp:
        print("time guard: stopped after %.2f h; restart with these results attached" % args.max_hours, flush=True)
    print("done: %d new runs in %.1f min" % (g.n_new, (time.time() - t0) / 60), flush=True)


if __name__ == "__main__":
    main()
