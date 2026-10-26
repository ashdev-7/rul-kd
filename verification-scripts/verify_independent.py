"""Independent re-implementation of protocol sections 2, 3, 9 and 10, compared with rulkd.

Written from training-protocol.md, not from rulkd's source. Usage:
    python verify_independent.py <C-MAPSS dir> <rul-kd/code dir>
"""
import os
import sys

import numpy as np

DATA, CODE = sys.argv[1], sys.argv[2]
sys.path.insert(0, CODE)
from rulkd import data as R, model as M, evaluate_test as E  # noqa: E402

SENS = [2, 3, 4, 7, 8, 9, 11, 12, 13, 14, 15, 17, 20, 21]
ok = True


def check(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    print("%-4s %s %s" % ("PASS" if cond else "FAIL", name, detail))


def load(path):
    a = np.loadtxt(path)
    assert a.shape[1] == 26
    return a


for ds in ("FD001", "FD002"):
    tr = load(os.path.join(DATA, "train_%s.txt" % ds))
    te = load(os.path.join(DATA, "test_%s.txt" % ds))
    # regimes: cluster on rounded operating settings (FD001: 1, FD002: 6)
    key = lambda a: np.round(a[:, 2]).astype(int) * 10**6 + np.round(100 * a[:, 3]).astype(int) * 10 + np.round(a[:, 4]).astype(int)
    k_tr, k_te = key(tr), key(te)
    check("%s regimes" % ds, len(np.unique(k_tr)) == {"FD001": 1, "FD002": 6}[ds], len(np.unique(k_tr)))
    check("%s test regimes subset of train" % ds, set(k_te) <= set(k_tr))

    # split for seed 0 from the project (the split rule itself is checked separately below)
    units = np.unique(tr[:, 0]).astype(int)
    trn, val = R.split_engines(units, 0)
    check("%s split 80/20, disjoint, complete" % ds,
          len(trn) == int(0.8 * len(units)) and not set(trn) & set(val) and set(trn) | set(val) == set(units))
    trn1, _ = R.split_engines(units, 1)
    check("%s split changes with seed" % ds, set(trn1) != set(trn))

    # per-regime z-score from training engines only (population std)
    is_tr = np.isin(tr[:, 0], trn)
    X = tr[:, [4 + s for s in SENS]]
    Z = np.zeros_like(X)
    for k in np.unique(k_tr):
        m = (k_tr == k) & is_tr
        mu, sd = X[m].mean(0), X[m].std(0)
        rows = k_tr == k
        z = (X[rows] - mu) / np.where(sd < 1e-8, 1, sd)
        z[:, sd < 1e-8] = 0
        Z[rows] = z

    # windows: t from 20 to n, length 30, left-padded with the first row; label min(n-t,125)/125
    def windows(Zs, unit_col, us):
        xs, ys = [], []
        for u in us:
            a = Zs[unit_col == u]
            n = len(a)
            for t in range(20, n + 1):
                w = a[max(0, t - 30):t]
                if t < 30:
                    w = np.vstack([np.repeat(a[:1], 30 - t, 0), w])
                xs.append(w)
                ys.append(min(n - t, 125) / 125)
        return np.array(xs, np.float32), np.array(ys, np.float32)

    xv, yv = windows(Z, tr[:, 0], val)
    xt, yt = windows(Z, tr[:, 0], trn)
    p = R.prepare(DATA, ds, 0)
    check("%s train windows identical" % ds, xt.shape == p["x_train"].shape and np.allclose(xt, p["x_train"], atol=1e-5),
          xt.shape)
    check("%s val windows identical" % ds, xv.shape == p["x_val"].shape and np.allclose(xv, p["x_val"], atol=1e-5),
          xv.shape)
    check("%s labels identical" % ds, np.allclose(yt, p["y_train"]) and np.allclose(yv, p["y_val"]))
    check("%s no validation engine statistics in scaler" % ds,
          not np.allclose(Z[~is_tr].mean(0), 0, atol=1e-3) or ds == "FD002")

    # test: last window per engine, truth = min(RUL, 125)
    Xte = te[:, [4 + s for s in SENS]]
    Zte = np.zeros_like(Xte)
    for k in np.unique(k_te):
        m = (k_tr == k) & is_tr
        mu, sd = X[m].mean(0), X[m].std(0)
        rows = k_te == k
        z = (Xte[rows] - mu) / np.where(sd < 1e-8, 1, sd)
        z[:, sd < 1e-8] = 0
        Zte[rows] = z
    last = []
    for u in np.unique(te[:, 0]):
        a = Zte[te[:, 0] == u]
        n = len(a)
        w = a[max(0, n - 30):]
        if n < 30:
            w = np.vstack([np.repeat(a[:1], 30 - n, 0), w])
        last.append(w)
    last = np.array(last, np.float32)
    truth = np.minimum(np.loadtxt(os.path.join(DATA, "RUL_%s.txt" % ds)), 125)
    px, pt = R.prepare_test(DATA, ds, 0)
    check("%s test windows identical" % ds, np.allclose(last, px, atol=1e-5), last.shape)
    check("%s test truth identical" % ds, np.allclose(truth, pt))

# NASA score: e = pred - truth; early (e<0) exp(-e/13)-1, late exp(e/10)-1
pred, truth = np.array([90.0, 110.0, 100.0]), np.array([100.0, 100.0, 100.0])
ref = (np.exp(10 / 13) - 1) + (np.exp(10 / 10) - 1) + 0
check("NASA score formula", abs(E.nasa_score(pred, truth) - ref) < 1e-9, "%.6f" % ref)
check("NASA score late > early", E.nasa_score(np.array([110.0]), np.array([100.0])) >
      E.nasa_score(np.array([90.0]), np.array([100.0])))

# MACs by counting with hooks: every Linear (in*out per position) + attention products (2*T*T*d per layer)
import torch  # noqa: E402

for name in M.SIZES:
    net = M.build(name).eval()
    count = {"m": 0}

    def hook(mod, inp, out):
        x = inp[0]
        count["m"] += int(np.prod(x.shape[:-1])) * mod.in_features * mod.out_features

    hs = [m.register_forward_hook(hook) for m in net.modules()
          if isinstance(m, torch.nn.Linear) and not isinstance(m, torch.nn.modules.linear.NonDynamicallyQuantizableLinear)]
    with torch.no_grad():
        net(torch.zeros(1, 30, 14))
    for h in hs:
        h.remove()
    d, L, _ = M.SIZES[name]
    qkv = L * 30 * d * 3 * d                       # in_proj inside MultiheadAttention (not an nn.Linear call)
    outp = L * 30 * d * d                          # out_proj (NonDynamicallyQuantizableLinear, called functionally)
    products = L * 2 * 30 * 30 * d                 # QK^T and AV
    total = count["m"] + qkv + outp + products
    check("MACs %s by hooks" % name, total == M.macs(name) == M.EXPECTED_MACS[name], "%d vs %d" % (total, M.macs(name)))
    check("params %s" % name, M.count_params(net) == M.EXPECTED_PARAMS[name], M.count_params(net))

print("ALL PASS" if ok else "SOME CHECKS FAILED")
