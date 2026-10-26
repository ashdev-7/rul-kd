"""C-MAPSS loading, splitting, scaling and windowing (training-protocol.md, sections 2 and 3)."""
import os

import numpy as np
import pandas as pd

SENSORS = ["s2", "s3", "s4", "s7", "s8", "s9", "s11", "s12", "s13", "s14", "s15", "s17", "s20", "s21"]
COLUMNS = ["unit", "cycle", "op1", "op2", "op3"] + ["s%d" % i for i in range(1, 22)]
CAP = 125
WINDOW = 30
T_MIN = 20
EXPECTED = {
    "FD001": {"train": (20631, 100), "test": (13096, 100), "regimes": 1},
    "FD002": {"train": (53759, 260), "test": (33991, 259), "regimes": 6},
    "FD003": {"train": (24720, 100), "test": (16596, 100), "regimes": 1},     # section 23.2
}


def default_data_dir():
    return os.environ.get("RULKD_DATA", os.path.join(os.path.dirname(__file__), "..", "data"))


def _read(path):
    df = pd.read_csv(path, sep=r"\s+", header=None, names=COLUMNS)
    df["regime"] = list(zip(df.op1.round().astype(int), (100 * df.op2).round().astype(int), df.op3.round().astype(int)))
    return df


def load_train(data_dir, subset):
    df = _read(os.path.join(data_dir, "train_%s.txt" % subset))
    rows, engines = EXPECTED[subset]["train"]
    assert (len(df), df.unit.nunique()) == (rows, engines), (subset, len(df), df.unit.nunique())
    assert df.regime.nunique() == EXPECTED[subset]["regimes"], df.regime.nunique()
    return df


def load_test(data_dir, subset):
    df = _read(os.path.join(data_dir, "test_%s.txt" % subset))
    rows, engines = EXPECTED[subset]["test"]
    assert (len(df), df.unit.nunique()) == (rows, engines), (subset, len(df), df.unit.nunique())
    rul = np.loadtxt(os.path.join(data_dir, "RUL_%s.txt" % subset))
    assert len(rul) == engines
    assert df.groupby("unit").cycle.max().min() >= T_MIN, "test engine shorter than T_MIN"
    return df, rul


def split_engines(units, seed):
    units = np.sort(np.unique(units))
    perm = np.random.default_rng(1000 + seed).permutation(units)
    n_train = int(0.8 * len(units))
    train, val = np.sort(perm[:n_train]), np.sort(perm[n_train:])
    assert not set(train) & set(val)
    return train, val


def fit_scaler(df):
    """Per-regime mean and std of each sensor, from the rows given."""
    stats = {}
    for key, g in df.groupby("regime"):
        x = g[SENSORS].to_numpy(dtype=np.float64)
        stats[key] = (x.mean(axis=0), x.std(axis=0))
    return stats


def apply_scaler(df, stats):
    x = df[SENSORS].to_numpy(dtype=np.float64)
    out = np.zeros_like(x)
    regimes = df.regime.to_numpy()
    seen = set(regimes)
    assert seen <= set(stats), "regime not present in the training split: %s" % (seen - set(stats))
    for key in seen:
        mean, std = stats[key]
        rows = np.fromiter((r == key for r in regimes), dtype=bool, count=len(regimes))
        safe = np.where(std < 1e-8, 1.0, std)
        z = (x[rows] - mean) / safe
        z[:, std < 1e-8] = 0.0
        out[rows] = z
    return out.astype(np.float32)


def add_age(df, x_scaled, train_units):
    """Section 21.2: append the cycle number, z-scored with the mean and std of `cycle` over all rows of the
    training engines, as a 15th column."""
    c = df.cycle.to_numpy(dtype=np.float64)
    c_tr = c[df.unit.isin(train_units).to_numpy()]
    z = (c - c_tr.mean()) / c_tr.std()
    return np.concatenate([x_scaled, z[:, None].astype(np.float32)], axis=1)


def window_at(arr, t, window=WINDOW):
    """Window ending at cycle t (1-based), left-padded with the first row if t < window."""
    if t >= window:
        return arr[t - window:t]
    return np.concatenate([np.repeat(arr[:1], window - t, axis=0), arr[:t]], axis=0)


def make_windows(df, x_scaled, units, window=WINDOW):
    """All windows with t >= T_MIN for the given engines. Labels are scaled to [0, 1]."""
    xs, ys, us = [], [], []
    unit_col = df.unit.to_numpy()
    for u in units:
        arr = x_scaled[unit_col == u]
        n = len(arr)
        for t in range(T_MIN, n + 1):
            xs.append(window_at(arr, t, window))
            ys.append(min(n - t, CAP) / CAP)
            us.append(u)
    return np.stack(xs).astype(np.float32), np.asarray(ys, dtype=np.float32), np.asarray(us)


def engine_fraction(train_units, seed, frac):
    """First ceil(frac * n) engines of a seeded permutation of the training engines (section 17.2)."""
    perm = np.random.default_rng(2000 + seed).permutation(np.sort(train_units))
    return np.sort(perm[:int(np.ceil(frac * len(train_units)))])


def prepare(data_dir, subset, seed, frac=None, window=WINDOW, age=False):
    """Training and validation windows for one seed. Never touches the test files.

    With frac, the model trains on a fraction of the training engines; scaling statistics and the
    validation engines stay those of the full split, so teacher and student see identical inputs.
    window (section 18) changes only how far back each window reaches; end cycles and labels are unchanged.
    age (section 21) appends the scaled cycle number as a last input column."""
    df = load_train(data_dir, subset)
    train_units, val_units = split_engines(df.unit.to_numpy(), seed)
    stats = fit_scaler(df[df.unit.isin(train_units)])
    x_scaled = apply_scaler(df, stats)
    if age:
        x_scaled = add_age(df, x_scaled, train_units)
    fit_units = train_units if frac is None else engine_fraction(train_units, seed, frac)
    x_tr, y_tr, _ = make_windows(df, x_scaled, fit_units, window)
    x_va, y_va, _ = make_windows(df, x_scaled, val_units, window)
    return {"x_train": x_tr, "y_train": y_tr, "x_val": x_va, "y_val": y_va,
            "train_units": fit_units, "val_units": val_units, "stats": stats}


def prepare_test(data_dir, subset, seed, window=WINDOW):
    """Last window of every test engine, scaled with the statistics of this seed's training split."""
    df = load_train(data_dir, subset)
    train_units, _ = split_engines(df.unit.to_numpy(), seed)
    stats = fit_scaler(df[df.unit.isin(train_units)])
    test_df, rul = load_test(data_dir, subset)
    x_scaled = apply_scaler(test_df, stats)
    unit_col = test_df.unit.to_numpy()
    xs = []
    for u in np.sort(np.unique(unit_col)):
        arr = x_scaled[unit_col == u]
        xs.append(window_at(arr, len(arr), window))
    return np.stack(xs).astype(np.float32), np.minimum(rul, CAP).astype(np.float32)
