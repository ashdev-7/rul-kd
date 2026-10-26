"""Amendment C (training-protocol.md, section 19): a wider, equal search for the teacher and the students, alone.

Validation only; never opens a test file. Seed 0 tunes in three steps (section 19.3), the chosen settings are
frozen and hashed, then each model runs on seeds 1-5 (section 19.4). Every run is skipped if its result file
exists; --max-hours stops before a new run.

    python -m rulkd.teacher_search --out results --max-hours 11
"""
import argparse
import json
import os
import time

from . import grid, train

FROZEN = "configs_frozen_teacher.json"
DATASETS = ["FD001", "FD002"]
MODELS = ["T", "D", "A", "B", "C"]  # run order: the teacher and the best student of section 7 first
MAX_EPOCHS = 200
PATIENCE = 20
LRS = [1e-3, 3e-4, 1e-4]
DROPOUTS = [0.1, 0.3, 0.5]
WD_STEP1 = 1e-2
WDS_STEP2 = [1e-1, 1.0]
NOISES = [0.05, 0.1, 0.2]
SEEDS = [1, 2, 3, 4, 5]


def _cfg(**cfg):
    return {**train.DEFAULTS, **cfg, "max_epochs": MAX_EPOCHS, "patience": PATIENCE}


def _name(**cfg):
    return train.run_name(_cfg(**cfg))


def pick(results):
    """Lowest validation RMSE; ties towards lower lr, dropout, wd, then smaller noise (section 19.3)."""
    def key(r):
        c = r["cfg"]
        return (round(r["val_rmse"], 6), c["lr"], c["dropout"], c["wd"], c.get("noise") or 0.0)
    return min(results, key=key)


def trials(ds, m, step, best=None):
    """The new trials of one step. Steps 2 and 3 are judged together with the previous step's best run,
    which is their reference point (weight decay 1e-2; no noise)."""
    base = dict(dataset=ds, model=m, arm="alone", seed=0)
    if step == 1:
        return [dict(base, lr=lr, dropout=p, wd=WD_STEP1) for lr in LRS for p in DROPOUTS]
    hp = dict(lr=best["lr"], dropout=best["dropout"])
    if step == 2:
        return [dict(base, wd=wd, **hp) for wd in WDS_STEP2]
    return [dict(base, wd=best["wd"], noise=s, **hp) for s in NOISES]


def settings_of(cfg):
    return {"lr": cfg["lr"], "dropout": cfg["dropout"], "wd": cfg["wd"], "noise": cfg.get("noise")}


def tune(g, ds, m):
    best = pick([g.run(**c) for c in trials(ds, m, 1)])
    best = pick([best] + [g.run(**c) for c in trials(ds, m, 2, best["cfg"])])
    best = pick([best] + [g.run(**c) for c in trials(ds, m, 3, best["cfg"])])
    return settings_of(best["cfg"])


def confirm_cfgs(frozen, seeds=SEEDS, datasets=None):
    """datasets (section 23: FD003 alone) defaults to DATASETS."""
    return [dict(dataset=ds, model=m, arm="alone", seed=s, **{k: v for k, v in frozen[ds][m].items()
                                                              if v is not None})
            for ds in datasets or DATASETS for m in MODELS for s in seeds]


def plan_names(frozen, datasets=None):
    """Every run name of section 19 for given frozen settings: tuning trials and confirmation runs."""
    names = set()
    for ds in datasets or DATASETS:
        for m in MODELS:
            hp = frozen[ds][m]
            names |= {_name(**c) for c in trials(ds, m, 1)}
            names |= {_name(**c) for c in trials(ds, m, 2, hp)}
            names |= {_name(**c) for c in trials(ds, m, 3, hp)}
    return names | {_name(**c) for c in confirm_cfgs(frozen, datasets=datasets)}


def load_frozen(out):
    path = os.path.join(out, FROZEN)
    with open(path + ".sha256") as f:
        assert f.read().strip() == grid.file_hash(path), "frozen settings were modified"
    with open(path) as f:
        return json.load(f)


class _Grid(grid.Grid):
    """grid.Grid with section 19's epoch budget and patience on every run."""

    def run(self, **cfg):
        cfg["patience"] = PATIENCE
        return super().run(**cfg)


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
    g = _Grid(args.out, args.data, [], MAX_EPOCHS, verbose=args.verbose, deadline=deadline)
    path = os.path.join(args.out, FROZEN)
    try:
        if not os.path.exists(path):
            frozen = {ds: {} for ds in DATASETS}
            for ds in DATASETS:
                for m in MODELS:
                    print("== tune %s %s" % (ds, m), flush=True)
                    frozen[ds][m] = tune(g, ds, m)
            meta = {"settings": frozen, "models": MODELS, "datasets": DATASETS, "seeds": SEEDS,
                    "max_epochs": MAX_EPOCHS, "patience": PATIENCE}
            with open(path, "w") as f:
                json.dump(meta, f, indent=1, sort_keys=True)
            with open(path + ".sha256", "w") as f:
                f.write(grid.file_hash(path))
            print("settings frozen:", path, flush=True)
        meta = load_frozen(args.out)
        assert (meta["models"], meta["datasets"], meta["seeds"], meta["max_epochs"], meta["patience"]) == \
            (MODELS, DATASETS, SEEDS, MAX_EPOCHS, PATIENCE), "frozen file does not match this code's section 19 plan"
        print("== confirmation, seeds %s" % SEEDS, flush=True)
        for c in confirm_cfgs(meta["settings"]):
            g.run(**c)
    except grid.TimeUp:
        print("time guard: stopped after %.2f h; restart with these results attached" % args.max_hours, flush=True)
    print("done: %d new runs in %.1f min" % (g.n_new, (time.time() - t0) / 60), flush=True)


if __name__ == "__main__":
    main()
