"""Live demo for the project video: the real trained models, run on the real C-MAPSS test engines.

    set RULKD_DATA=<folder with train_FD001.txt, test_FD001.txt, RUL_FD001.txt>
    python demo/demo.py                    (from the repository root)
    python demo/demo.py --pause 25,17,22   (wait that many seconds after steps 1, 2 and 3, e.g. for a narrated video)

Uses only stored runs listed in results/fewer_test_runs.csv (seed 6, FD001) and the project's own code
(rulkd.data, rulkd.train), so every number it prints is reproduced from the saved weights, not typed in.
Step 1: teacher T vs student D on one test engine and on all 100 test engines.
Step 2: size and live CPU time of one prediction (1 thread, batch 1).
Step 3: student D trained on 25% of the engines, alone vs with attention distillation from the full-data teacher.
"""
import argparse
import csv
import os
import statistics
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "code"))
from rulkd import data, model, train  # noqa: E402

RES = os.path.join(ROOT, "results")
DS, SEED, ENGINE = "FD001", 6, 31        # test engine 31 of FD001 (any engine 1-100 works)


def run_name(frac, mdl, arm, seed=SEED):
    for r in csv.DictReader(open(os.path.join(RES, "fewer_test_runs.csv"))):
        if (r["dataset"], r["frac"], r["model"], r["arm"], r["seed"]) == (DS, frac, mdl, arm, str(seed)):
            return r["name"], float(r["test_rmse"])
    raise KeyError((frac, mdl, arm, seed))


def predict(net, x):
    with torch.no_grad():
        return (net(x) * data.CAP).clamp(0, data.CAP).numpy()


def rmse(p, y):
    return float(np.sqrt(np.mean((p - y) ** 2)))


def line(t=""):
    print(t, flush=True)


ap = argparse.ArgumentParser()
ap.add_argument("--pause", default="", help="seconds to wait after steps 1, 2, 3 (comma-separated)")
PAUSE = [float(v) for v in ap.parse_args().pause.split(",") if v] + [0.0, 0.0, 0.0]

torch.set_num_threads(1)
x_np, y = data.prepare_test(data.default_data_dir(), DS, SEED)
x = torch.from_numpy(x_np)
line("=" * 64)
line(f"NASA C-MAPSS {DS}: {len(y)} test engines, last 30-cycle window of 14 sensors each (seed {SEED})")
line("=" * 64)

# ---- step 1: teacher vs student ----
models = {}
for label, frac, mdl, arm in [("Teacher T", "1.0", "T", "T_full"), ("Student D", "1.0", "D", "alone")]:
    name, stored = run_name(frac, mdl, arm)
    net, _ = train.load_run(RES, name)
    models[label] = (net, stored)
line(f"\n[1] Test engine {ENGINE}: true remaining useful life = {y[ENGINE - 1]:.0f} cycles (capped at 125)")
for label, (net, stored) in models.items():
    p = predict(net, x)
    line(f"    {label}: predicts {p[ENGINE - 1]:6.1f} cycles | all {len(y)} engines: RMSE {rmse(p, y):.2f} "
         f"(stored result {stored:.2f})")
time.sleep(PAUSE[0])

# ---- step 2: size and live CPU time ----
line("\n[2] Size and CPU time of one prediction (1 thread, batch of 1 window, median of 1,000 calls)")
one = x[:1]
for label, (net, _) in models.items():
    with torch.inference_mode():
        for _ in range(100):
            net(one)
        ts = []
        for _ in range(1000):
            t0 = time.perf_counter()
            net(one)
            ts.append((time.perf_counter() - t0) * 1000)
    line(f"    {label}: {model.count_params(net):>7,} weights | {statistics.median(ts):.2f} ms on this CPU")
time.sleep(PAUSE[1])

# ---- step 3: fewer engines ----
line("\n[3] Student D trained on only 25% of the training engines (20 engines)")
for label, arm in [("alone", "alone"), ("+ attention KD from the full-data teacher", "kd_attn_T_full")]:
    name, stored = run_name("0.25", "D", arm)
    net, _ = train.load_run(RES, name)
    p = predict(net, x)
    line(f"    {label:43s}: RMSE {rmse(p, y):.2f} (stored result {stored:.2f})")
time.sleep(PAUSE[2])
line("\nLower RMSE is better. Every number above is computed live from the saved models.")
