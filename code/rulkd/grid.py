"""Runs the whole experiment in the order of training-protocol.md section 11.

Every run is skipped if its result file exists, so this script can be restarted at any point.

    python -m rulkd.grid --out results --datasets FD001 FD002 --seeds 0 1 2 3 4
"""
import argparse
import hashlib
import json
import os
import time

import numpy as np

from . import data, train

STUDENTS = ["A", "B", "C", "D"]
LRS = [1e-3, 3e-4, 1e-4]
DROPOUTS = [0.0, 0.1, 0.3]
WDS = [0.0, 1e-4, 1e-3, 1e-2]
ALPHAS = [0.25, 0.5, 0.75, 1.0]
BETAS = [0.1, 0.3, 1.0, 3.0]
GATE = {"FD001": 18.0, "FD002": 22.0}
FROZEN = "configs_frozen.json"


def pick(results):
    """Lowest validation RMSE; ties towards lower lr, dropout, wd, alpha, beta."""
    def key(r):
        c = r["cfg"]
        return (round(r["val_rmse"], 6), c["lr"], c["dropout"], c["wd"], c["alpha"], c["beta"])
    return min(results, key=key)


class TimeUp(Exception):
    """Raised before a new run would start after the session's time budget."""


class Grid:
    def __init__(self, out, data_dir, students, max_epochs, fixed_beta=None, verbose=False, deadline=None):
        self.out, self.data_dir = out, data_dir
        self.students, self.max_epochs = students, max_epochs
        self.fixed_beta, self.verbose = fixed_beta, verbose
        self.deadline = deadline
        self.n_new = 0

    def run(self, **cfg):
        cfg["max_epochs"] = self.max_epochs
        existed = os.path.exists(os.path.join(self.out, train.run_name({**train.DEFAULTS, **cfg}) + ".json"))
        if not existed and self.deadline is not None and time.time() > self.deadline:
            raise TimeUp()
        res = train.run(cfg, self.out, self.data_dir, verbose=self.verbose)
        if not existed:
            self.n_new += 1
            c = res["cfg"]
            extra = "".join(" %s %g" % (k, c[k]) for k in train.OPTIONAL_KEYS if c.get(k) is not None)
            if c.get("teacher") and train.ENSEMBLE_SEP in c["teacher"]:
                extra += " teacher x%d" % len(c["teacher"].split(train.ENSEMBLE_SEP))
            print("%-34s lr %g p %g wd %g a %g b %g%s | train %.2f val %.3f | best epoch %2d/%2d %4.0fs" % (
                res["name"], c["lr"], c["dropout"], c["wd"], c["alpha"], c["beta"], extra, res["train_rmse_eval"],
                res["val_rmse"], res["best_epoch"], res["epochs_run"], res["wall_seconds"]), flush=True)
        return res

    # ---- tuning, seed 0 only (section 7) ----
    def tune_alone(self, dataset, name):
        """Step 1: lr x dropout at wd 1e-4, then the weight-decay sweep. Twelve trials."""
        base = dict(dataset=dataset, model=name, arm="alone", seed=0)
        first = [self.run(**base, lr=lr, dropout=p, wd=1e-4) for lr in LRS for p in DROPOUTS]
        b = pick(first)["cfg"]
        second = [self.run(**base, lr=b["lr"], dropout=b["dropout"], wd=wd) for wd in WDS]
        b = pick(second)["cfg"]
        return {"lr": b["lr"], "dropout": b["dropout"], "wd": b["wd"]}

    def tune_student(self, dataset, name, teacher_name):
        hp = self.tune_alone(dataset, name)
        base = dict(dataset=dataset, model=name, seed=0, teacher=teacher_name, **hp)
        outs = [self.run(**base, arm="kd_out", alpha=a) for a in ALPHAS]
        alpha = pick(outs)["cfg"]["alpha"]
        if self.fixed_beta is not None:
            beta = self.fixed_beta
        else:
            attns = [self.run(**base, arm="kd_attn", alpha=alpha, beta=b) for b in BETAS]
            beta = pick(attns)["cfg"]["beta"]
        return {**hp, "alpha": alpha, "beta": beta}

    def sanity_gate(self, dataset, teacher_res):
        d = data.prepare(self.data_dir, dataset, 0)
        const = float(np.sqrt(np.mean((d["y_val"] - d["y_train"].mean()) ** 2)) * data.CAP)
        val = teacher_res["val_rmse"]
        print("sanity gate %s: teacher val %.2f, constant predictor %.2f, limit %.1f" % (
            dataset, val, const, GATE[dataset]), flush=True)
        if dataset == "FD002" and val > 28:
            raise SystemExit("FD002 teacher above 28: per-regime scaling is probably wrong")
        if val > GATE[dataset] or val > 0.5 * const:
            raise SystemExit("sanity gate failed for %s" % dataset)

    def tune(self, datasets):
        frozen = {}
        for ds in datasets:
            t_hp = self.tune_alone(ds, "T")
            t_res = self.run(dataset=ds, model="T", arm="alone", seed=0, **t_hp)
            self.sanity_gate(ds, t_res)
            frozen[ds] = {"T": t_hp}
            for s in self.students:
                frozen[ds][s] = self.tune_student(ds, s, t_res["name"])
        return frozen

    # ---- timing (section 11, step 2) ----
    def timing(self, datasets, seeds):
        """One run of T and of D per dataset (the first step-1a trial, so it is reused by tuning),
        then the projected GPU-hours of section 13."""
        n_seeds = len(seeds)
        total_typ = total_max = 0.0
        for ds in datasets:
            per = {}
            for m in ("T", "D"):
                r = self.run(dataset=ds, model=m, arm="alone", seed=0, lr=LRS[0], dropout=DROPOUTS[0], wd=1e-4)
                per[m] = (r["wall_seconds"], r["wall_seconds"] / r["epochs_run"])
                print("timing %s %s: %.0f s for %d epochs (%.2f s/epoch)" % (
                    ds, m, r["wall_seconds"], r["epochs_run"], per[m][1]), flush=True)
            # run counts per dataset (seed-0 finals reuse tuning runs)
            n_t = 12 + (n_seeds - 1)
            n_s = len(self.students) * (20 + 3 * (n_seeds - 1)) + n_seeds
            # a student run is costed as the mean of T and D: KD arms also run the teacher forward
            run_typ = {"T": per["T"][0], "S": (per["T"][0] + per["D"][0]) / 2}
            run_max = {"T": per["T"][1] * self.max_epochs, "S": (per["T"][1] + per["D"][1]) / 2 * self.max_epochs}
            typ = n_t * run_typ["T"] + n_s * run_typ["S"]
            mx = n_t * run_max["T"] + n_s * run_max["S"]
            print("projection %s: %d runs, about %.1f h (every run to %d epochs: %.1f h)" % (
                ds, n_t + n_s, typ / 3600, self.max_epochs, mx / 3600), flush=True)
            total_typ, total_max = total_typ + typ, total_max + mx
        print("projection total for %d seeds: about %.1f h, at most %.1f h" % (
            n_seeds, total_typ / 3600, total_max / 3600), flush=True)

    # ---- final runs (section 8) ----
    def final(self, frozen, datasets, seeds, with_self=True):
        for ds in datasets:
            for seed in seeds:
                t = self.run(dataset=ds, model="T", arm="alone", seed=seed, **frozen[ds]["T"])
                alone = {}
                for s in self.students:
                    hp = frozen[ds][s]
                    base = {k: hp[k] for k in ("lr", "dropout", "wd")}
                    alone[s] = self.run(dataset=ds, model=s, arm="alone", seed=seed, **base)
                for s in self.students:
                    hp = frozen[ds][s]
                    base = {k: hp[k] for k in ("lr", "dropout", "wd")}
                    self.run(dataset=ds, model=s, arm="kd_out", seed=seed, teacher=t["name"],
                             alpha=hp["alpha"], **base)
                for s in self.students:
                    hp = frozen[ds][s]
                    base = {k: hp[k] for k in ("lr", "dropout", "wd")}
                    self.run(dataset=ds, model=s, arm="kd_attn", seed=seed, teacher=t["name"],
                             alpha=hp["alpha"], beta=hp["beta"], **base)
                if with_self and "B" in self.students:
                    hp = frozen[ds]["B"]
                    base = {k: hp[k] for k in ("lr", "dropout", "wd")}
                    self.run(dataset=ds, model="B", arm="self", seed=seed, teacher=alone["B"]["name"],
                             alpha=hp["alpha"], **base)


def expected_final_runs(frozen, datasets, seeds, students, with_self=True, max_epochs=60):
    """(dataset, model, arm, seed, run name) for every final run; used by the test evaluation."""
    rows = []

    def name(**cfg):
        return train.run_name({**train.DEFAULTS, **cfg, "max_epochs": max_epochs})

    for ds in datasets:
        for seed in seeds:
            t = name(dataset=ds, model="T", arm="alone", seed=seed, **frozen[ds]["T"])
            rows.append((ds, "T", "alone", seed, t))
            for s in students:
                hp = frozen[ds][s]
                base = {k: hp[k] for k in ("lr", "dropout", "wd")}
                a = name(dataset=ds, model=s, arm="alone", seed=seed, **base)
                rows.append((ds, s, "alone", seed, a))
                rows.append((ds, s, "kd_out", seed, name(dataset=ds, model=s, arm="kd_out", seed=seed,
                                                          teacher=t, alpha=hp["alpha"], **base)))
                rows.append((ds, s, "kd_attn", seed, name(dataset=ds, model=s, arm="kd_attn", seed=seed,
                                                           teacher=t, alpha=hp["alpha"], beta=hp["beta"], **base)))
                if with_self and s == "B":
                    rows.append((ds, s, "self", seed, name(dataset=ds, model=s, arm="self", seed=seed,
                                                            teacher=a, alpha=hp["alpha"], **base)))
    return rows


def file_hash(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    ap.add_argument("--data", default=None)
    ap.add_argument("--datasets", nargs="+", default=["FD001", "FD002"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--students", nargs="+", default=STUDENTS)
    ap.add_argument("--max-epochs", type=int, default=60)
    ap.add_argument("--fixed-beta", type=float, default=None, help="budget cut 2: skip the beta sweep")
    ap.add_argument("--no-self", action="store_true", help="budget cut 3: drop the self arm")
    ap.add_argument("--stage", choices=["timing", "tune", "final", "all"], default="all")
    ap.add_argument("--max-hours", type=float, default=None,
                    help="start no new run after this many hours, so the session ends with its results saved")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    data_dir = args.data or data.default_data_dir()
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()
    deadline = t0 + 3600 * args.max_hours if args.max_hours else None
    g = Grid(args.out, data_dir, args.students, args.max_epochs, args.fixed_beta, args.verbose, deadline)
    frozen_path = os.path.join(args.out, FROZEN)
    try:
        stages(g, args, frozen_path)
    except TimeUp:
        print("time guard: stopped after %.2f h; restart with these results attached" % (args.max_hours,),
              flush=True)
    print("done: %d new runs in %.1f min" % (g.n_new, (time.time() - t0) / 60), flush=True)


def stages(g, args, frozen_path):
    if args.stage == "timing":
        g.timing(args.datasets, args.seeds)
        return

    if args.stage in ("tune", "all") and not os.path.exists(frozen_path):
        frozen = g.tune(args.datasets)
        meta = {"settings": frozen, "datasets": args.datasets, "students": args.students,
                "max_epochs": args.max_epochs, "with_self": not args.no_self}
        with open(frozen_path, "w") as f:
            json.dump(meta, f, indent=1, sort_keys=True)
        with open(frozen_path + ".sha256", "w") as f:
            f.write(file_hash(frozen_path))
        print("settings frozen:", frozen_path, flush=True)

    if args.stage in ("final", "all"):
        with open(frozen_path + ".sha256") as f:
            assert f.read().strip() == file_hash(frozen_path), "frozen settings were modified"
        with open(frozen_path) as f:
            meta = json.load(f)
        g.max_epochs, g.students = meta["max_epochs"], meta["students"]
        g.final(meta["settings"], meta["datasets"], args.seeds, meta["with_self"])


if __name__ == "__main__":
    main()
