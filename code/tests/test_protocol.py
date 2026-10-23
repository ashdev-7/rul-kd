"""Unit tests of training-protocol.md section 12. Run from the code folder: pytest -q

Needs the C-MAPSS files; set RULKD_DATA to their folder.
"""
import inspect
import os

import numpy as np
import pytest
import torch

from rulkd import data, grid, model, train

DATA = data.default_data_dir()
needs_data = pytest.mark.skipif(not os.path.exists(os.path.join(DATA, "train_FD001.txt")),
                                reason="C-MAPSS files not found")


@needs_data
@pytest.mark.parametrize("subset", ["FD001", "FD002"])
def test_01_file_counts(subset):
    data.load_train(DATA, subset)   # asserts rows, engines and regime count
    data.load_test(DATA, subset)


@needs_data
def test_02_no_engine_in_two_splits():
    df = data.load_train(DATA, "FD002")
    for seed in range(5):
        tr, va = data.split_engines(df.unit.to_numpy(), seed)
        assert not set(tr) & set(va)
        assert (len(tr), len(va)) == (208, 52)
    a, _ = data.split_engines(df.unit.to_numpy(), 0)
    b, _ = data.split_engines(df.unit.to_numpy(), 1)
    assert set(a) != set(b)


@needs_data
def test_03_scaler_depends_only_on_training_split():
    df = data.load_train(DATA, "FD002")
    tr0, _ = data.split_engines(df.unit.to_numpy(), 0)
    tr1, _ = data.split_engines(df.unit.to_numpy(), 1)
    s0 = data.fit_scaler(df[df.unit.isin(tr0)])
    s0b = data.fit_scaler(df[df.unit.isin(tr0)])
    s1 = data.fit_scaler(df[df.unit.isin(tr1)])
    key = next(iter(s0))
    assert np.array_equal(s0[key][0], s0b[key][0])
    assert not np.array_equal(s0[key][0], s1[key][0])
    x = data.apply_scaler(df[df.unit.isin(tr0)], s0)
    assert abs(x.mean()) < 1e-3 and abs(x.std() - 1) < 0.05


@needs_data
def test_04_labels():
    df = data.load_train(DATA, "FD001")
    x = np.zeros((len(df), 14), dtype=np.float32)
    n = int((df.unit == 1).sum())
    _, y, _ = data.make_windows(df, x, [1])
    assert len(y) == n - data.T_MIN + 1
    assert y[-1] == 0.0                       # last window: failure
    assert y[-1 - 125] == 1.0                 # exactly at the cap
    assert y[-1 - 60] == pytest.approx(60 / 125)
    assert y[0] == 1.0                        # early life is capped


def test_05_padding():
    arr = np.arange(40 * 14, dtype=np.float32).reshape(40, 14)
    w = data.window_at(arr, 20)
    assert w.shape == (30, 14)
    assert np.array_equal(w[:10], np.repeat(arr[:1], 10, axis=0))
    assert np.array_equal(w[10:], arr[:20])
    assert np.array_equal(data.window_at(arr, 35), arr[5:35])


@pytest.mark.parametrize("name", list(model.SIZES))
def test_06_params_and_macs(name):
    assert model.count_params(model.build(name)) == model.EXPECTED_PARAMS[name]
    assert model.macs(name) == model.EXPECTED_MACS[name]


def test_07_attention_rows_and_kl():
    torch.manual_seed(0)
    net = model.build("B").eval()
    x = torch.randn(4, 30, 14)
    y, a = net(x, return_attn=True)
    assert y.shape == (4,) and a.shape == (4, 30, 30)
    assert torch.allclose(a.sum(-1), torch.ones(4, 30), atol=1e-5)
    assert train.attn_kl(a, a).abs().item() < 1e-7
    assert torch.allclose(y, net(x), atol=1e-6)   # same output with and without attention returned


def test_08_alpha_zero_equals_alone():
    y_s, y, y_t = torch.randn(8), torch.randn(8), torch.randn(8)
    alone, _ = train.loss_fn("alone", 0.0, 0.0, y_s, y)
    kd, _ = train.loss_fn("kd_out", 0.0, 0.0, y_s, y, y_t)
    assert torch.equal(alone, kd)


@needs_data
def test_09_same_seed_same_result(tmp_path):
    cfg = dict(dataset="FD001", model="D", arm="alone", seed=0, max_epochs=2)
    a = train.run(cfg, str(tmp_path / "a"), DATA, device="cpu")
    b = train.run(cfg, str(tmp_path / "b"), DATA, device="cpu")
    assert [h["val_rmse"] for h in a["history"]] == [h["val_rmse"] for h in b["history"]]


def test_10_training_code_cannot_open_test_files():
    for module in (train, grid):
        src = inspect.getsource(module)
        assert "prepare_test" not in src and "load_test" not in src and "RUL_" not in src
    assert "test_" not in inspect.getsource(data.prepare)


@needs_data
def test_11_distilled_arms_run(tmp_path):
    out = str(tmp_path)
    t = train.run(dict(dataset="FD001", model="B", arm="alone", seed=0, max_epochs=1), out, DATA, device="cpu")
    for arm, extra in (("kd_out", {}), ("kd_attn", {"beta": 1.0}), ("self", {})):
        r = train.run(dict(dataset="FD001", model="D", arm=arm, seed=0, max_epochs=1, alpha=0.5,
                           teacher=t["name"], **extra), out, DATA, device="cpu")
        assert np.isfinite(r["val_rmse"])


# ---- Amendment A (training-protocol.md section 17) ----
from rulkd import amend  # noqa: E402


def test_12_main_grid_names_unchanged():
    # name of a run trained on Kaggle before the amendment (FD001, student D, seed 0)
    cfg = {**train.DEFAULTS, "dataset": "FD001", "model": "D", "arm": "alone", "seed": 0,
           "lr": 1e-3, "dropout": 0.0, "wd": 1e-4}
    assert train.run_name(cfg) == "FD001_D_alone_s0_0ef253d5"
    assert train.run_name({**cfg, "init": 1000}) != train.run_name(cfg)
    assert train.run_name({**cfg, "frac": 0.25}) != train.run_name(cfg)


@needs_data
def test_13_engine_fraction():
    full = data.prepare(DATA, "FD001", 3)
    for f, n in ((0.25, 20), (0.5, 40)):
        sub = data.prepare(DATA, "FD001", 3, frac=f)
        assert len(sub["train_units"]) == n
        assert set(sub["train_units"]) <= set(full["train_units"])
        assert np.array_equal(sub["x_val"], full["x_val"]) and np.array_equal(sub["y_val"], full["y_val"])
        for k in full["stats"]:
            assert np.array_equal(full["stats"][k][0], sub["stats"][k][0])
        again = data.prepare(DATA, "FD001", 3, frac=f)
        assert np.array_equal(again["train_units"], sub["train_units"])
    assert set(data.prepare(DATA, "FD001", 3, frac=0.25)["train_units"]) <= \
        set(data.prepare(DATA, "FD001", 3, frac=0.5)["train_units"])


def test_14_ensemble_teacher():
    torch.manual_seed(0)
    m = model.build("B").eval()
    x = torch.randn(4, 30, 14)
    e = train.Ensemble([m, m]).eval()
    y, a = e(x, return_attn=True)
    y1, a1 = m(x, return_attn=True)
    assert torch.allclose(y, y1, atol=1e-6) and torch.allclose(a, a1, atol=1e-6)
    m2 = model.build("B").eval()
    _, a2 = train.Ensemble([m, m2])(x, return_attn=True)
    assert torch.allclose(a2.sum(-1), torch.ones(4, 30), atol=1e-5)


@needs_data
def test_15_amendment_runs(tmp_path):
    out = str(tmp_path)
    base = dict(dataset="FD001", seed=0, max_epochs=1)
    t0 = train.run(dict(model="B", arm="alone", **base), out, DATA, device="cpu")
    t1 = train.run(dict(model="B", arm="alone", init=1000, **base), out, DATA, device="cpu")
    assert t0["name"] != t1["name"] and t0["val_rmse"] != t1["val_rmse"]
    assert t0["n_val_windows"] == t1["n_val_windows"]
    ens = train.ENSEMBLE_SEP.join([t0["name"], t1["name"]])
    for arm, extra in (("kd_out", {}), ("kd_attn", {"beta": 1.0})):
        r = train.run(dict(model="D", arm=arm, alpha=0.5, teacher=ens, **base, **extra), out, DATA, device="cpu")
        assert np.isfinite(r["val_rmse"])
    r = train.run(dict(model="D", arm="kd_out", alpha=0.5, teacher=t0["name"], frac=0.25, **base), out, DATA,
                  device="cpu")
    assert r["n_train_windows"] < t0["n_train_windows"] and r["n_val_windows"] == t0["n_val_windows"]


def test_16_amendment_plan_matches_rows():
    hp = {"lr": 1e-3, "dropout": 0.1, "wd": 1e-2, "alpha": 0.25, "beta": 0.1}
    frozen = {ds: {m: dict(hp) for m in model.SIZES} for ds in ("FD001", "FD002")}
    seeds, students = list(range(10)), ["A", "B", "C", "D"]
    runs = amend.plan(frozen, ["FD001", "FD002"], seeds, students, 60)
    assert len(runs) == 2 * 10 * 25 + 2 * 10 * 4 * 4 + 2 * 2 * 10 * 4 * 3 == 1300
    names = {train.run_name({**train.DEFAULTS, **c, "max_epochs": 60}) for _, c in runs}
    assert len(names) == len(runs)
    rows = amend.expected_rows(frozen, ["FD001", "FD002"], seeds, students, 60)
    for cond, ds, m, arm, seed, run in rows:
        for member in run.split(train.ENSEMBLE_SEP):
            assert member in names
    # members of an ensemble share the split and differ only in initialisation
    et = amend.ensemble_name(frozen, "FD002", "T", 7, 60).split(train.ENSEMBLE_SEP)
    assert len(et) == 5 and all("_T_alone_s7_" in n for n in et) and len(set(et)) == 5


# ---- Amendment B (training-protocol.md section 18) ----
from torch.utils.flop_counter import FlopCounterMode  # noqa: E402

from rulkd import families, reference  # noqa: E402


def test_17_names_unchanged_and_window_key():
    cfg = {**train.DEFAULTS, "dataset": "FD001", "model": "D", "arm": "alone", "seed": 0,
           "lr": 1e-3, "dropout": 0.0, "wd": 1e-4}
    assert train.run_name(cfg) == "FD001_D_alone_s0_0ef253d5"          # window None: name of the Kaggle run
    assert train.run_name({**cfg, "window": 60}) != train.run_name(cfg)
    with pytest.raises(AssertionError):                                  # 30 must be written as None
        train.run({**cfg, "window": 30}, "unused-dir")


@pytest.mark.parametrize("key", sorted(model.EXPECTED_PARAMS_B))
def test_18_params_new_models(key):
    name, window = key
    assert model.count_params(model.build(name, window=window)) == model.EXPECTED_PARAMS_B[key]


def test_18b_mlp_params():
    assert model.count_params(reference.MLP(0.0, 30)) == 31169
    assert model.count_params(reference.MLP(0.0, 60)) == 58049


@pytest.mark.parametrize("name,window", [(n, w) for n in ("T", "A", "D", "ST", "SA", "SD") for w in (30, 60)])
def test_19_transformer_macs(name, window):
    # FlopCounterMode does not see the attention products of the fused attention kernel; it counts everything else.
    # So: counted == 2 * (analytic MACs - attention products), and the attention products are 2 n^2 d per layer.
    d, n_layers, _ = model.SIZES[model.SENSOR_SIZES.get(name, name)]
    n_tokens = model.N_SENSORS if name in model.SENSOR_SIZES else window
    net = model.build(name, window=window).eval()
    with FlopCounterMode(display=False) as fc:
        net(torch.randn(1, window, 14))
    assert fc.get_total_flops() == 2 * (model.macs(name, window) - n_layers * 2 * n_tokens * n_tokens * d)


def _manual_lstm(net, x):
    """The LSTM written out with matrix products only (PyTorch gate order i, f, g, o)."""
    h_seq = x
    for layer in range(net.lstm.num_layers):
        w_ih, w_hh = getattr(net.lstm, "weight_ih_l%d" % layer), getattr(net.lstm, "weight_hh_l%d" % layer)
        b = getattr(net.lstm, "bias_ih_l%d" % layer) + getattr(net.lstm, "bias_hh_l%d" % layer)
        hid = w_hh.shape[1]
        h = torch.zeros(x.shape[0], hid)
        c = torch.zeros(x.shape[0], hid)
        outs = []
        for t in range(h_seq.shape[1]):
            g = torch.nn.functional.linear(h_seq[:, t], w_ih) + torch.nn.functional.linear(h, w_hh) + b
            i, f, gg, o = g.chunk(4, dim=1)
            c = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(gg)
            h = torch.sigmoid(o) * torch.tanh(c)
            outs.append(h)
        h_seq = torch.stack(outs, 1)
    return torch.nn.functional.linear(h_seq[:, -1], net.head.weight, net.head.bias).squeeze(-1)


@pytest.mark.parametrize("name,window", [(n, w) for n in model.LSTM_SIZES for w in (30, 60)])
def test_20_lstm_output_and_macs(name, window):
    torch.manual_seed(0)
    net = model.build(name, window=window).eval()
    x = torch.randn(3, window, 14)
    with torch.no_grad():
        assert torch.allclose(net(x), _manual_lstm(net, x), atol=1e-5)
        with FlopCounterMode(display=False) as fc:
            _manual_lstm(net, x[:1])
    assert fc.get_total_flops() == 2 * model.macs(name, window)
    with pytest.raises(AssertionError):
        net(x, return_attn=True)


def test_21_sensor_attention_shape():
    torch.manual_seed(0)
    net = model.build("SA", window=60).eval()
    x = torch.randn(4, 60, 14)
    y, a = net(x, return_attn=True)
    assert y.shape == (4,) and a.shape == (4, 14, 14)
    assert torch.allclose(a.sum(-1), torch.ones(4, 14), atol=1e-5)
    assert torch.allclose(y, net(x), atol=1e-6)
    # reversing time changes the output: the time order lives in each token's features
    assert not torch.allclose(net(x.flip(1)), y, atol=1e-4)


@needs_data
@pytest.mark.parametrize("subset", ["FD001", "FD002"])
def test_22_window_60_same_targets(subset):
    w30 = data.prepare(DATA, subset, 4)
    w60 = data.prepare(DATA, subset, 4, window=60)
    for part in ("train", "val"):
        assert np.array_equal(w30["y_" + part], w60["y_" + part])          # same end cycles, same labels
        assert w60["x_" + part].shape[1:] == (60, 14)
        assert np.array_equal(w60["x_" + part][:, -30:], w30["x_" + part])  # the last 30 rows are the 30-window
    arr = np.arange(80 * 14, dtype=np.float32).reshape(80, 14)
    w = data.window_at(arr, 21, 60)
    assert np.array_equal(w[:39], np.repeat(arr[:1], 39, axis=0)) and np.array_equal(w[39:], arr[:21])


@needs_data
@pytest.mark.parametrize("name,window", [("LS", None), ("SD", None), ("D", 60), ("LS", 60)])
def test_23_new_runs_deterministic_cpu(tmp_path, name, window):
    cfg = dict(dataset="FD001", model=name, arm="alone", seed=0, max_epochs=2, window=window)
    a = train.run(cfg, str(tmp_path / "a"), DATA, device="cpu")
    b = train.run(cfg, str(tmp_path / "b"), DATA, device="cpu")
    assert [h["val_rmse"] for h in a["history"]] == [h["val_rmse"] for h in b["history"]]
    net, res = train.load_run(str(tmp_path / "a"), a["name"])   # reload rebuilds the right model and window
    assert res["params"] == model.count_params(net)


@needs_data
@pytest.mark.skipif(not torch.cuda.is_available(), reason="no GPU")
@pytest.mark.parametrize("name", ["LM", "LL", "SA"])
def test_24_new_runs_deterministic_gpu(tmp_path, name):
    cfg = dict(dataset="FD001", model=name, arm="alone", seed=0, max_epochs=2)
    a = train.run(cfg, str(tmp_path / "a"), DATA, device="cuda")
    b = train.run(cfg, str(tmp_path / "b"), DATA, device="cuda")
    assert [h["val_rmse"] for h in a["history"]] == [h["val_rmse"] for h in b["history"]]


def test_25_distillation_refused_outside_time_transformers():
    for m in ("LS", "SD"):
        with pytest.raises(AssertionError):
            train.run(dict(dataset="FD001", model=m, arm="kd_out", seed=0, teacher="x", alpha=0.5), "unused-dir")


def test_26_families_plan():
    hp = {"lr": 3e-4, "dropout": 0.1, "wd": 1e-3}
    frozen = {ds: {families.config_key(m, w): dict(hp) for m, w in families.CONFIGS} for ds in families.DATASETS}
    names = set()
    for m, w in families.CONFIGS:
        for ds in families.DATASETS:
            first = families.tuning_trials(ds, m, w)
            second = families.tuning_trials(ds, m, w, {"lr": 3e-4, "dropout": 0.1})
            assert len(first) == 9 and len(second) == 4
            names |= {families._name(60, **c) for c in first + second}
    finals = families.final_cfgs(frozen, list(range(10)), families.CONFIGS, families.DATASETS)
    names |= {families._name(60, **c) for c in finals}
    assert len(families.CONFIGS) == 12 and len(names) == 504          # section 18.3
    rows = families.expected_rows(frozen, list(range(10)), 60, families.CONFIGS, families.DATASETS)
    assert len(rows) == 240 and all(r[5] in names for r in rows)


def test_27_training_code_cannot_open_test_files_b():
    src = inspect.getsource(families)
    assert "prepare_test" not in src and "load_test" not in src and "RUL_" not in src


def test_28_reference_model_round_trip(tmp_path):
    rng = np.random.default_rng(0)
    d = {"x_train": rng.normal(size=(600, 60, 14)).astype(np.float32),
         "y_train": rng.uniform(size=600).astype(np.float32),
         "x_val": rng.normal(size=(200, 60, 14)).astype(np.float32),
         "y_val": rng.uniform(size=200).astype(np.float32)}
    x = rng.normal(size=(5, 60, 14)).astype(np.float32)
    for kind, hp in (("GBT", {"learning_rate": 0.1, "max_leaf_nodes": 15, "l2": 0.0}),
                     ("MLP", {"lr": 1e-3, "dropout": 0.0, "wd": 1e-4})):
        m, res = reference.fit(kind, d, 0, hp)
        reference.save_model(str(tmp_path), "FD001", kind, 0, 60, hp, m, res)
        predict, info = reference.load_model(str(tmp_path), "FD001", kind, 0, 60)
        if kind == "GBT":
            direct = reference.predict_gbt(m, res["best_iter"], x)
        else:
            m.eval()
            with torch.no_grad():
                direct = m(torch.from_numpy(x)).numpy()
        assert np.array_equal(predict(x), direct) and info["val_rmse"] == res["val_rmse"]

import pandas as pd  # noqa: E402


def _synthetic_results(tmp_path, offsets, val_offsets):
    """Ten seeds per configuration; test RMSE = 15 + offset + per-seed noise shared by all configurations."""
    from rulkd import report_families as rf
    rng = np.random.default_rng(1)
    noise = rng.normal(0, 0.5, size=10)
    rows = []
    for ds in ("FD001", "FD002"):
        for (m, w), off in offsets.items():
            for s in range(10):
                rows.append(dict(dataset=ds, model=m, window=w, seed=s, val_rmse=14 + val_offsets[(m, w)],
                                 rmse=15 + off + noise[s] + rng.normal(0, 0.05), score=500.0))
    df = pd.DataFrame(rows)
    main = df[(df.window == 30) & df.model.isin(list("TABCD"))].assign(condition="main", arm="alone")
    ref = df[(df.window == 30) & df.model.isin(["MLP", "GBT"])].assign(params=1000)
    fam = df[~df.index.isin(main.index) & ~df.index.isin(ref.index)].assign(params=1000)
    main.to_csv(tmp_path / "test_metrics.csv", index=False)
    ref.to_csv(tmp_path / "test_metrics_reference.csv", index=False)
    fam.to_csv(tmp_path / "test_metrics_families.csv", index=False)
    return rf


ALL_B = [(m, 30) for m in ("T", "A", "B", "C", "D", "ST", "SA", "SD", "LL", "LM", "LS", "MLP", "GBT")] + \
        [(m, 60) for m in ("A", "D", "SA", "SD", "LM", "LS", "MLP", "GBT")]


def test_29_report_families_verdicts(tmp_path):
    offsets = {c: 0.0 for c in ALL_B}
    val = {c: 1.0 for c in ALL_B}
    offsets[("GBT", 30)], val[("GBT", 30)] = -2.0, 0.0      # GBT best on validation and 2 better on test
    offsets[("SD", 60)], val[("SD", 60)] = -0.5, 0.5        # best Transformer on validation
    offsets[("SA", 30)] = -1.0                                # sensor beats time at A, window 30
    rf = _synthetic_results(tmp_path, offsets, val)
    df = rf.load(str(tmp_path))
    t = rf.configuration_table(df, rf.params_of(str(tmp_path)), {})
    tt = rf.tests(df, t).set_index(["test", "dataset", "comparison"])
    prim = tt.loc[("primary", "FD001", "SD@60 - GBT@30")]
    assert abs(prim["mean"] - 1.5) < 0.1 and prim.verdict == "a non-Transformer model is the more accurate choice"
    c1 = tt.loc[("C1", "FD002", "SA@30 - A@30")]
    assert c1.verdict == "sensor attention is more accurate"
    assert tt.loc[("C1", "FD002", "SD@30 - D@30")].verdict == "no detectable difference"
    # -0.5 with seed noise shared across configurations: narrow interval below zero, beyond the margin
    assert tt.loc[("C2", "FD001", "SD@60 - SD@30")].verdict == "window 60 is more accurate"
    # a 0.0 effect is 'no detectable difference'
    assert tt.loc[("C2", "FD001", "LM@60 - LM@30")].verdict == "no detectable difference"
    # representatives chosen on validation, not on test
    assert "gbt: GBT@30" in "".join(tt.loc["representative"].index.get_level_values(1))


def test_30_report_families_rejects_duplicates(tmp_path):
    offsets = {c: 0.0 for c in ALL_B}
    rf = _synthetic_results(tmp_path, offsets, {c: 1.0 for c in ALL_B})
    fam = pd.read_csv(tmp_path / "test_metrics_families.csv")
    extra = pd.read_csv(tmp_path / "test_metrics_reference.csv").head(1)
    pd.concat([fam, extra]).to_csv(tmp_path / "test_metrics_families.csv", index=False)
    with pytest.raises(AssertionError):
        rf.load(str(tmp_path))


def test_31_padding_tests(tmp_path):
    from rulkd import report_families as rf
    rng = np.random.default_rng(2)
    v, e = [], []
    for ds in ("FD001", "FD002"):
        for m in ("A", "D", "SA", "SD", "LM", "LS", "MLP", "GBT"):
            for s in range(10):
                base = 14 + rng.normal(0, 0.5)
                for w in (30, 60):
                    gain = -1.0 if (m == "SA" and w == 60) else 0.0     # SA gains 1.0 from window 60 when unpadded
                    v.append(dict(dataset=ds, model=m, window=w, seed=s, val_rmse_all=base, val_rmse_t60=base + gain,
                                  n_all=100, n_t60=80))
        for m in ("SA", "SD", "LM", "LS"):
            for s in range(10):
                for unit in range(1, 41):
                    cycles = 30 + 3 * unit                                # engines of 33..150 cycles
                    truth = 60.0
                    for w in (30, 60):
                        err = 10.0 if not (m == "LS" and w == 60 and cycles >= 60) else 5.0
                        e.append(dict(dataset=ds, model=m, window=w, seed=s, unit=unit, cycles=cycles, truth=truth,
                                      pred=truth + err + rng.normal(0, 0.1)))
    pd.DataFrame(v).to_csv(tmp_path / "families_padding_validation.csv", index=False)
    pd.DataFrame(e).to_csv(tmp_path / "test_predictions_families.csv", index=False)
    pt = rf.padding_tests(str(tmp_path)).set_index(["test", "dataset", "comparison"])
    assert pt.loc[("C2-pad-val", "FD001", "SA@60 - SA@30 (validation, t >= 60)")].verdict == "window 60 is more accurate"
    assert pt.loc[("C2-pad-val", "FD001", "SD@60 - SD@30 (validation, t >= 60)")].verdict == "no detectable difference"
    ls = pt.loc[("C2-pad-test", "FD002", "LS@60 - LS@30 (test engines >= 60 cycles, n=31)")]
    assert abs(ls["mean"] + 5.0) < 0.1 and ls.verdict == "window 60 is more accurate"
    assert len(pt) == 2 * 8 + 2 * 4
