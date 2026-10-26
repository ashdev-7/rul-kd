"""Amendment D (training-protocol.md, section 20): extend the section 19 search past its edges.

Validation only; never opens a test file. Starts from the frozen section 19 settings, extends each setting that
sits at an edge of the section 19 range along a fixed ladder, one pass in a fixed order, judged on the mean of
seeds 0-2 (section 20.4); freezes and hashes the result, then runs seeds 6-10 (section 20.5). Every run is
skipped if its result file exists; --max-hours stops before a new run.

    python -m rulkd.teacher_extend --out results --max-hours 11
"""
import argparse
import json
import os
import statistics
import time

from . import grid, teacher_search as ts

FROZEN = "configs_frozen_extend.json"
SELECT_SEEDS = [0, 1, 2]
SEEDS = [6, 7, 8, 9, 10]
ORDER = ["noise", "wd", "lr", "dropout"]
LADDERS = {"noise": [None, 0.05, 0.1, 0.2, 0.3, 0.5, 0.8],
           "wd": [1e-3, 1e-2, 1e-1, 1.0, 3.0, 10.0],
           "lr": [3e-5, 1e-4, 3e-4, 1e-3, 2e-3, 3e-3, 5e-3],
           "dropout": [0.0, 0.1, 0.3, 0.5, 0.7]}
# the values section 19 tried, from its own constants, so the edges cannot drift from what was run
TRIED = {"noise": [None] + ts.NOISES, "wd": [ts.WD_STEP1] + ts.WDS_STEP2, "lr": sorted(ts.LRS),
         "dropout": sorted(ts.DROPOUTS)}


def direction(k, v):
    """+1 if v is the largest value of setting k tried in section 19, -1 if the smallest (never below no
    noise), 0 otherwise (section 20.4 item 1)."""
    tried = TRIED[k]
    if v == tried[-1]:
        return 1
    if v == tried[0] and v is not None:
        return -1
    return 0


def cfgs(ds, m, hp, seeds):
    return [dict(dataset=ds, model=m, arm="alone", seed=s, **{k: v for k, v in hp.items() if v is not None})
            for s in seeds]


def extend(hp, score):
    """Section 20.4: one pass over ORDER; returns the chosen setting and every ladder step taken.
    score(hp) is the mean seeds 0-2 validation RMSE of a setting."""
    hp, best = dict(hp), score(hp)
    steps = []
    for k in ORDER:
        d = direction(k, hp[k])
        lad = LADDERS[k]
        while d:
            i = lad.index(hp[k]) + d
            if not 0 <= i < len(lad):
                break
            cand = dict(hp, **{k: lad[i]})
            s = score(cand)
            accepted = round(s, 6) < round(best, 6)
            steps.append({"setting": k, "value": lad[i], "score": s, "best_before": best, "accepted": accepted})
            if not accepted:
                break
            hp, best = cand, s
    return hp, best, steps


def at_ladder_end(start_hp, hp):
    """Settings that were extended all the way to the end of their ladder (reported, section 20.4)."""
    return [k for k in ORDER if (direction(k, start_hp[k]) == 1 and hp[k] == LADDERS[k][-1])
            or (direction(k, start_hp[k]) == -1 and hp[k] == LADDERS[k][0])]


def max_steps(start_hp):
    """Ladder values beyond the section 19 edges of one start setting: the most steps extend() can take (each
    step moves one value along one ladder and never revisits it), so at most 3 runs each (section 20.4)."""
    n = 0
    for k in ORDER:
        d, lad = direction(k, start_hp[k]), LADDERS[k]
        if d:
            i = lad.index(start_hp[k])
            n += len(lad) - 1 - i if d == 1 else i
    return n


def trial_names(meta, datasets=None):
    """Names of every ladder-step run recorded in a frozen file, by replaying its steps from the start settings.
    datasets (section 23: FD003 alone) defaults to ts.DATASETS."""
    names = []
    for ds in datasets or ts.DATASETS:
        for m in ts.MODELS:
            hp = dict(meta["start"][ds][m])
            for t in meta["trials"]:
                if (t["dataset"], t["model"]) != (ds, m):
                    continue
                cand = dict(hp, **{t["setting"]: t["value"]})
                names += [ts._name(**c) for c in cfgs(ds, m, cand, SELECT_SEEDS)]
                if t["accepted"]:
                    hp = cand
            assert hp == meta["settings"][ds][m], "frozen steps do not lead to the frozen setting"
    return names


def confirm_cfgs(meta, datasets=None):
    """Seeds 6-10 for every chosen setting, and for the section 19 setting of every model that changed."""
    out = []
    for ds in datasets or ts.DATASETS:
        for m in ts.MODELS:
            new, old = meta["settings"][ds][m], meta["start"][ds][m]
            out += cfgs(ds, m, new, SEEDS)
            if new != old:
                out += cfgs(ds, m, old, SEEDS)
    return out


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
    ap.add_argument("--max-hours", type=float, default=None)
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    deadline = t0 + 3600 * args.max_hours if args.max_hours else None
    g = ts._Grid(args.out, args.data, [], ts.MAX_EPOCHS, verbose=args.verbose, deadline=deadline)
    start = ts.load_frozen(args.out)["settings"]          # section 19's frozen settings, hash checked
    path = os.path.join(args.out, FROZEN)

    def score_of(ds, m):
        return lambda hp: statistics.mean(g.run(**c)["val_rmse"] for c in cfgs(ds, m, hp, SELECT_SEEDS))

    try:
        if not os.path.exists(path):
            settings = {ds: {} for ds in ts.DATASETS}
            trials = []
            for ds in ts.DATASETS:
                for m in ts.MODELS:
                    print("== extend %s %s from %s" % (ds, m, start[ds][m]), flush=True)
                    hp, best, steps = extend(start[ds][m], score_of(ds, m))
                    settings[ds][m] = hp
                    trials += [dict(dataset=ds, model=m, **s) for s in steps]
                    print("   chosen %s (seeds 0-2 mean %.3f)" % (hp, best), flush=True)
            meta = {"settings": settings, "start": start, "trials": trials, "order": ORDER, "ladders": LADDERS,
                    "select_seeds": SELECT_SEEDS, "seeds": SEEDS, "max_epochs": ts.MAX_EPOCHS,
                    "patience": ts.PATIENCE}
            with open(path, "w") as f:
                json.dump(meta, f, indent=1, sort_keys=True)
            with open(path + ".sha256", "w") as f:
                f.write(grid.file_hash(path))
            print("settings frozen:", path, flush=True)
        meta = load_frozen(args.out)
        assert meta["start"] == start, "frozen file does not start from this section 19 result"
        assert (meta["order"], meta["ladders"], meta["select_seeds"], meta["seeds"], meta["max_epochs"],
                meta["patience"]) == (ORDER, LADDERS, SELECT_SEEDS, SEEDS, ts.MAX_EPOCHS, ts.PATIENCE), \
            "frozen file does not match this code's section 20 plan"
        print("== confirmation, seeds %s" % SEEDS, flush=True)
        for c in confirm_cfgs(meta):
            g.run(**c)
    except grid.TimeUp:
        print("time guard: stopped after %.2f h; restart with these results attached" % args.max_hours, flush=True)
    print("done: %d new runs in %.1f min" % (g.n_new, (time.time() - t0) / 60), flush=True)


if __name__ == "__main__":
    main()
