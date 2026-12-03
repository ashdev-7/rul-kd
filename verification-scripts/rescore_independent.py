"""Independent re-score of every section-25 test run from its saved weights.

Data handling is re-implemented here from training-protocol.md (sections 2-3, 9) without importing rulkd.data:
seeded engine split, per-regime z-scaling from the seed's training engines, last window of each test engine with
left padding by the first row, truth min(RUL, 125), prediction x125 clipped to [0, 125]. Only the network class is
taken from rulkd.model (the architecture under test).

usage: python rescore_independent.py <repo> <data_dir>
"""
import csv
import json
import os
import sys

import numpy as np
import torch

repo, data_dir = sys.argv[1], sys.argv[2]
sys.path.insert(0, os.path.join(repo, "code"))
from rulkd import model  # noqa: E402

SENS = [2, 3, 4, 7, 8, 9, 11, 12, 13, 14, 15, 17, 20, 21]


def read(path):
    a = np.loadtxt(path)
    unit, cycle = a[:, 0].astype(int), a[:, 1].astype(int)
    reg = [tuple(r) for r in np.stack([np.round(a[:, 2]), np.round(100 * a[:, 3]), np.round(a[:, 4])], 1).astype(int)]
    x = a[:, [4 + s for s in SENS]]          # columns: unit, cycle, op1-3, s1..s21 -> s_k at index 4 + k
    return unit, cycle, reg, x


cache = {}


def test_set(ds, seed):
    key = (ds, seed)
    if key in cache:
        return cache[key]
    tu, _, treg, tx = read(os.path.join(data_dir, "train_%s.txt" % ds))
    units = np.sort(np.unique(tu))
    perm = np.random.default_rng(1000 + seed).permutation(units)
    train = set(perm[:int(0.8 * len(units))].tolist())
    mask = np.array([u in train for u in tu])
    stats = {}
    for k in set(treg):
        rows = mask & np.array([r == k for r in treg])
        stats[k] = (tx[rows].mean(0), tx[rows].std(0))
    su, scyc, sreg, sx = read(os.path.join(data_dir, "test_%s.txt" % ds))
    z = np.zeros_like(sx)
    for i, k in enumerate(sreg):
        m, s = stats[k]
        safe = np.where(s < 1e-8, 1.0, s)
        z[i] = np.where(s < 1e-8, 0.0, (sx[i] - m) / safe)
    xs = []
    for u in np.sort(np.unique(su)):
        arr = z[su == u]
        assert np.all(np.diff(scyc[su == u]) == 1)
        w = arr[-30:] if len(arr) >= 30 else np.concatenate([np.repeat(arr[:1], 30 - len(arr), 0), arr])
        xs.append(w)
    truth = np.minimum(np.loadtxt(os.path.join(data_dir, "RUL_%s.txt" % ds)), 125)
    cache[key] = (torch.tensor(np.stack(xs), dtype=torch.float32), truth)
    return cache[key]


rows = list(csv.DictReader(open(os.path.join(repo, "results", "fewer_test_runs.csv"))))
worst, out = 0.0, []
for r in rows:
    cfg = json.load(open(os.path.join(repo, "results", r["name"] + ".json")))["cfg"]
    assert cfg["dataset"] == r["dataset"] and cfg["seed"] == int(r["seed"]) and cfg["model"] == r["model"]
    assert cfg.get("window") is None and cfg.get("age") is None
    net = model.build(cfg["model"], cfg["dropout"])
    net.load_state_dict(torch.load(os.path.join(repo, "results", r["name"] + ".pt"), map_location="cpu"))
    net.eval()
    x, y = test_set(r["dataset"], int(r["seed"]))
    with torch.no_grad():
        p = (net(x) * 125).clamp(0, 125).numpy().astype(np.float64)
    rmse = float(np.sqrt(np.mean((p - y) ** 2)))
    diff = abs(rmse - float(r["test_rmse"]))
    worst = max(worst, diff)
    out.append(diff)
print("runs re-scored:", len(out))
print("max |independent - stored| test RMSE:", worst)
print("runs differing by > 1e-3:", sum(d > 1e-3 for d in out))
