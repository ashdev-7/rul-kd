"""Amendment A (training-protocol.md, section 17): ensemble teachers and fewer-engine students.

Uses the frozen settings of the main grid; tunes nothing. Every run is skipped if its result file
exists, and --max-hours stops before a new run so a session ends with its results saved.

    python -m rulkd.amend --out results --seeds 0 1 2 3 4 5 6 7 8 9 --max-hours 11
"""
import argparse
import json
import os
import time

from . import grid, train

N_MEMBERS = 5
FRACTIONS = [0.25, 0.5]


def init_seed(k, seed):
    """Initialisation seed of ensemble member k >= 1 (member 0 is the main-grid run, init = seed)."""
    return 1000 * k + seed


def _hp(frozen, ds, m):
    return {k: frozen[ds][m][k] for k in ("lr", "dropout", "wd")}


def _name(max_epochs, **cfg):
    return train.run_name({**train.DEFAULTS, **cfg, "max_epochs": max_epochs})


def members(frozen, ds, m, seed, max_epochs):
    """Run configurations of the five members of an ensemble of model m (T for ET, a student for ES)."""
    out = [dict(dataset=ds, model=m, arm="alone", seed=seed, **_hp(frozen, ds, m))]
    out += [dict(dataset=ds, model=m, arm="alone", seed=seed, init=init_seed(k, seed), **_hp(frozen, ds, m))
            for k in range(1, N_MEMBERS)]
    return out


def ensemble_name(frozen, ds, m, seed, max_epochs):
    return train.ENSEMBLE_SEP.join(_name(max_epochs, **c) for c in members(frozen, ds, m, seed, max_epochs))


def plan(frozen, datasets, seeds, students, max_epochs, fractions=FRACTIONS):
    """Every amendment run in the order of section 17.3, as (stage, cfg) pairs."""
    runs = []
    for ds in datasets:
        for seed in seeds:
            runs += [("A1 members", c) for c in members(frozen, ds, "T", seed, max_epochs)]
            for m in students:
                runs += [("A1 members", c) for c in members(frozen, ds, m, seed, max_epochs)]
    for ds in datasets:
        for seed in seeds:
            et = ensemble_name(frozen, ds, "T", seed, max_epochs)
            for m in students:
                es = ensemble_name(frozen, ds, m, seed, max_epochs)
                hp, s = _hp(frozen, ds, m), frozen[ds][m]
                for teacher in (et, es):
                    runs.append(("A1 distil", dict(dataset=ds, model=m, arm="kd_out", seed=seed, teacher=teacher,
                                                   alpha=s["alpha"], **hp)))
                    runs.append(("A1 distil", dict(dataset=ds, model=m, arm="kd_attn", seed=seed, teacher=teacher,
                                                   alpha=s["alpha"], beta=s["beta"], **hp)))
    for f in fractions:
        for ds in datasets:
            for seed in seeds:
                t = _name(max_epochs, **members(frozen, ds, "T", seed, max_epochs)[0])
                for m in students:
                    hp, s = _hp(frozen, ds, m), frozen[ds][m]
                    runs.append(("A2 f=%g" % f, dict(dataset=ds, model=m, arm="alone", seed=seed, frac=f, **hp)))
                    runs.append(("A2 f=%g" % f, dict(dataset=ds, model=m, arm="kd_out", seed=seed, frac=f, teacher=t,
                                                     alpha=s["alpha"], **hp)))
                    runs.append(("A2 f=%g" % f, dict(dataset=ds, model=m, arm="kd_attn", seed=seed, frac=f, teacher=t,
                                                     alpha=s["alpha"], beta=s["beta"], **hp)))
    return runs


def expected_rows(frozen, datasets, seeds, students, max_epochs, fractions=FRACTIONS):
    """(condition, dataset, model, arm, seed, run) for every amendment row of the results tables.

    Ensembles scored directly have arm 'ensemble' and a run field of member names joined by '+'."""
    rows = []
    for ds in datasets:
        for seed in seeds:
            et = ensemble_name(frozen, ds, "T", seed, max_epochs)
            rows.append(("A1", ds, "ET", "ensemble", seed, et))
            for m in students:
                es = ensemble_name(frozen, ds, m, seed, max_epochs)
                rows.append(("A1", ds, "ES_" + m, "ensemble", seed, es))
                hp, s = _hp(frozen, ds, m), frozen[ds][m]
                for tag, teacher in (("ET", et), ("ES", es)):
                    rows.append(("A1", ds, m, "kd_out_" + tag, seed,
                                 _name(max_epochs, dataset=ds, model=m, arm="kd_out", seed=seed, teacher=teacher,
                                       alpha=s["alpha"], **hp)))
                    rows.append(("A1", ds, m, "kd_attn_" + tag, seed,
                                 _name(max_epochs, dataset=ds, model=m, arm="kd_attn", seed=seed, teacher=teacher,
                                       alpha=s["alpha"], beta=s["beta"], **hp)))
    for f in fractions:
        cond = "A2_f%g" % f
        for ds in datasets:
            for seed in seeds:
                t = _name(max_epochs, **members(frozen, ds, "T", seed, max_epochs)[0])
                for m in students:
                    hp, s = _hp(frozen, ds, m), frozen[ds][m]
                    rows.append((cond, ds, m, "alone", seed,
                                 _name(max_epochs, dataset=ds, model=m, arm="alone", seed=seed, frac=f, **hp)))
                    rows.append((cond, ds, m, "kd_out", seed,
                                 _name(max_epochs, dataset=ds, model=m, arm="kd_out", seed=seed, frac=f, teacher=t,
                                       alpha=s["alpha"], **hp)))
                    rows.append((cond, ds, m, "kd_attn", seed,
                                 _name(max_epochs, dataset=ds, model=m, arm="kd_attn", seed=seed, frac=f, teacher=t,
                                       alpha=s["alpha"], beta=s["beta"], **hp)))
    return rows


def load_frozen(out):
    path = os.path.join(out, grid.FROZEN)
    with open(path + ".sha256") as f:
        assert f.read().strip() == grid.file_hash(path), "frozen settings were modified"
    with open(path) as f:
        return json.load(f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    ap.add_argument("--data", default=None)
    ap.add_argument("--seeds", nargs="+", type=int, default=list(range(10)))
    ap.add_argument("--max-hours", type=float, default=None)
    ap.add_argument("--dry-run", action="store_true", help="count runs only")
    args = ap.parse_args()

    meta = load_frozen(args.out)
    runs = plan(meta["settings"], meta["datasets"], args.seeds, meta["students"], meta["max_epochs"])
    todo = [(st, c) for st, c in runs
            if not os.path.exists(os.path.join(args.out, _name(meta["max_epochs"], **c) + ".json"))]
    print("amendment A: %d runs planned, %d already done, %d to run" % (len(runs), len(runs) - len(todo), len(todo)),
          flush=True)
    if args.dry_run:
        return
    t0 = time.time()
    deadline = t0 + 3600 * args.max_hours if args.max_hours else None
    g = grid.Grid(args.out, args.data, meta["students"], meta["max_epochs"], deadline=deadline)
    try:
        stage = None
        for st, c in runs:
            if st != stage:
                print("== %s" % st, flush=True)
                stage = st
            g.run(**c)
    except grid.TimeUp:
        print("time guard: stopped after %.2f h; restart with these results attached" % args.max_hours, flush=True)
    print("done: %d new runs in %.1f min" % (g.n_new, (time.time() - t0) / 60), flush=True)


if __name__ == "__main__":
    main()
