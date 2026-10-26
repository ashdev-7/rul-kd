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


# ---- Amendment C (section 19) ----
from rulkd import teacher_report, teacher_search  # noqa: E402


def test_32_noise_key_leaves_names_unchanged():
    cfg = {**train.DEFAULTS, "dataset": "FD001", "model": "D", "arm": "alone", "seed": 0,
           "lr": 1e-3, "dropout": 0.0, "wd": 1e-4}
    assert train.run_name(cfg) == "FD001_D_alone_s0_0ef253d5"          # noise None: name of the Kaggle run
    assert train.run_name({**cfg, "noise": 0.1}) != train.run_name(cfg)
    with pytest.raises(AssertionError):                                  # no noise must be written as None
        train.run({**cfg, "noise": 0.0}, "unused-dir")


@needs_data
def test_33_noise_only_in_training_and_deterministic(tmp_path):
    cfg = dict(dataset="FD001", model="D", arm="alone", seed=0, max_epochs=2, noise=0.2)
    a = train.run(cfg, str(tmp_path / "a"), DATA, device="cpu")
    b = train.run(cfg, str(tmp_path / "b"), DATA, device="cpu")
    assert [h["val_rmse"] for h in a["history"]] == [h["val_rmse"] for h in b["history"]]
    clean = train.run({**cfg, "noise": None}, str(tmp_path / "c"), DATA, device="cpu")
    assert a["history"] != clean["history"]                              # the noise changes training
    # the stored validation RMSE is that of the saved model on clean validation windows
    net, _ = train.load_run(str(tmp_path / "a"), a["name"])
    d = data.prepare(DATA, "FD001", 0)
    val = train.rmse_cycles(net, torch.from_numpy(d["x_val"]), torch.from_numpy(d["y_val"]))
    assert abs(val - a["val_rmse"]) < 1e-4


@needs_data
@pytest.mark.skipif(not torch.cuda.is_available(), reason="no GPU")
def test_34_noise_deterministic_gpu(tmp_path):
    cfg = dict(dataset="FD001", model="T", arm="alone", seed=0, max_epochs=2, noise=0.1)
    a = train.run(cfg, str(tmp_path / "a"), DATA, device="cuda")
    b = train.run(cfg, str(tmp_path / "b"), DATA, device="cuda")
    assert [h["val_rmse"] for h in a["history"]] == [h["val_rmse"] for h in b["history"]]


def test_35_teacher_search_plan():
    hp = {"lr": 3e-4, "dropout": 0.3, "wd": 1e-1, "noise": 0.1}
    frozen = {ds: {m: dict(hp) for m in teacher_search.MODELS} for ds in teacher_search.DATASETS}
    for ds in teacher_search.DATASETS:
        for m in teacher_search.MODELS:
            s1 = teacher_search.trials(ds, m, 1)
            s2 = teacher_search.trials(ds, m, 2, hp)
            s3 = teacher_search.trials(ds, m, 3, hp)
            assert (len(s1), len(s2), len(s3)) == (9, 2, 3)              # section 19.3: 14 trials
            assert all(c["seed"] == 0 for c in s1 + s2 + s3)
            assert all(c["lr"] == 3e-4 and c["dropout"] == 0.3 for c in s2 + s3)
            assert all(c["wd"] == 1e-1 for c in s3) and {c["noise"] for c in s3} == {0.05, 0.1, 0.2}
    conf = teacher_search.confirm_cfgs(frozen)
    assert len(conf) == 50 and {c["seed"] for c in conf} == {1, 2, 3, 4, 5}   # section 19.4
    assert len(teacher_search.plan_names(frozen)) == 190
    full = teacher_search._cfg(**conf[0])
    assert full["max_epochs"] == 200 and full["patience"] == 20


def test_36_teacher_search_pick_ties():
    def r(val, **c):
        return {"val_rmse": val, "cfg": {"lr": 1e-3, "dropout": 0.1, "wd": 1e-2, "noise": None, **c}}
    assert teacher_search.pick([r(14.0, noise=0.1), r(14.0)])["cfg"]["noise"] is None   # tie: no noise
    assert teacher_search.pick([r(14.0, lr=1e-3), r(14.0, lr=1e-4)])["cfg"]["lr"] == 1e-4
    assert teacher_search.pick([r(13.9, noise=0.2), r(14.0)])["cfg"]["noise"] == 0.2


def test_37_teacher_code_cannot_open_test_files():
    for module in (teacher_search, teacher_report):
        src = inspect.getsource(module)
        assert "prepare_test" not in src and "load_test" not in src and "RUL_" not in src


def _decision_frame(teacher_offsets, student_means):
    rows = []
    for i, s in enumerate(teacher_search.SEEDS):
        noise = [0.1, -0.1, 0.05, -0.05, 0.0][i]
        for m, mu in student_means.items():
            rows.append({"dataset": "FD001", "model": m, "seed": s, "val_rmse": mu + noise})
        rows.append({"dataset": "FD001", "model": "T", "seed": s,
                     "val_rmse": student_means["D"] + teacher_offsets[i]})
    return pd.DataFrame(rows)


def test_38_teacher_decision_rule():
    students = {"A": 15.0, "B": 15.2, "C": 14.8, "D": 14.0}
    # teacher 1.0 better than the best student (D) in every seed: established
    d, per = teacher_report.decide(_decision_frame([-1.0] * 5, students), "FD001")
    assert d["best_student"] == "D" and d["verdict"] == "teacher established" and d["teacher_wins"] == 5
    assert abs(d["teacher_lead"] - 1.0) < 1e-9 and not any(p["nothing_to_distil"] for p in per)
    # lead of 0.2 (< the 0.3 floor): not established
    d, _ = teacher_report.decide(_decision_frame([-0.2] * 5, students), "FD001")
    assert d["verdict"] == "teacher not established"
    # large mean lead but better in only 3 of 5 seeds: not established
    d, _ = teacher_report.decide(_decision_frame([-3.0, -3.0, -3.0, 0.5, 0.5], students), "FD001")
    assert d["teacher_lead"] > 0.3 and d["teacher_wins"] == 3 and d["verdict"] == "teacher not established"
    # teacher worse than D: D's row is labelled nothing to distil
    d, per = teacher_report.decide(_decision_frame([0.5] * 5, students), "FD001")
    assert d["verdict"] == "teacher not established"
    assert [p["nothing_to_distil"] for p in per if p["student"] == "D"] == [True]


from rulkd import teacher_extend, teacher_extend_report  # noqa: E402

# the section 19 settings frozen in results/configs_frozen_teacher.json (F-021), written out so the tests do not
# depend on a results folder
S19 = {"FD001": {"A": {"dropout": 0.1, "lr": 0.001, "noise": 0.2, "wd": 1.0},
                 "B": {"dropout": 0.3, "lr": 0.0001, "noise": 0.1, "wd": 1.0},
                 "C": {"dropout": 0.1, "lr": 0.001, "noise": 0.05, "wd": 1.0},
                 "D": {"dropout": 0.5, "lr": 0.0003, "noise": 0.1, "wd": 0.1},
                 "T": {"dropout": 0.1, "lr": 0.001, "noise": 0.2, "wd": 1.0}},
       "FD002": {"A": {"dropout": 0.1, "lr": 0.0003, "noise": 0.2, "wd": 1.0},
                 "B": {"dropout": 0.1, "lr": 0.001, "noise": 0.2, "wd": 0.1},
                 "C": {"dropout": 0.3, "lr": 0.001, "noise": None, "wd": 0.1},
                 "D": {"dropout": 0.1, "lr": 0.001, "noise": 0.2, "wd": 0.01},
                 "T": {"dropout": 0.3, "lr": 0.001, "noise": 0.2, "wd": 1.0}}}


def test_39_extend_edges_and_ladders():
    te = teacher_extend
    # the values section 19 actually ran are the TRIED lists, and every ladder contains them in order
    s1 = teacher_search.trials("FD001", "T", 1)
    assert sorted({c["lr"] for c in s1}) == te.TRIED["lr"] and sorted({c["dropout"] for c in s1}) == te.TRIED["dropout"]
    for k, lad in te.LADDERS.items():
        assert [v for v in lad if v in te.TRIED[k]] == te.TRIED[k]
        nums = [0.0 if v is None else v for v in lad]
        assert nums == sorted(nums) and len(set(nums)) == len(nums)
    d = te.direction
    assert (d("noise", 0.2), d("wd", 1.0), d("lr", 1e-3), d("dropout", 0.1)) == (1, 1, 1, -1)
    assert (d("noise", None), d("noise", 0.05), d("noise", 0.1)) == (0, 0, 0)       # never below no noise
    assert (d("wd", 1e-2), d("wd", 1e-1), d("lr", 1e-4), d("lr", 3e-4), d("dropout", 0.5)) == (-1, 0, -1, 0, 1)


def test_40_extend_rule():
    te = teacher_extend
    start = {"lr": 1e-3, "dropout": 0.1, "wd": 1.0, "noise": 0.2}
    effect = {"noise": {0.2: 0, 0.3: -0.2, 0.5: -0.3, 0.8: 0.1}, "wd": {1.0: 0, 3.0: 0.5},
              "lr": {1e-3: 0, 2e-3: 0}, "dropout": {0.1: 0, 0.0: -0.1}}
    calls = []

    def score(hp):
        calls.append(dict(hp))
        return 14.0 + sum(effect[k][hp[k]] for k in te.ORDER)
    hp, best, steps = te.extend(start, score)
    # noise: 0.3 and 0.5 accepted, 0.8 worse; wd 3 worse; lr 2e-3 a tie (kept 1e-3); dropout 0 accepted, ladder end
    assert hp == {"lr": 1e-3, "dropout": 0.0, "wd": 1.0, "noise": 0.5} and abs(best - 13.6) < 1e-9
    assert [(s["setting"], s["value"], s["accepted"]) for s in steps] == [
        ("noise", 0.3, True), ("noise", 0.5, True), ("noise", 0.8, False), ("wd", 3.0, False),
        ("lr", 2e-3, False), ("dropout", 0.0, True)]
    assert calls[4]["noise"] == 0.5                       # later settings start from the accepted values
    assert len(calls) == 1 + len(steps)                   # the start is scored once, then one call per step
    assert te.at_ladder_end(start, hp) == ["dropout"]
    # a setting not at an edge is never touched
    hp2, _, steps2 = te.extend({"lr": 3e-4, "dropout": 0.3, "wd": 1e-1, "noise": 0.1}, lambda h: 14.0)
    assert steps2 == [] and hp2 == {"lr": 3e-4, "dropout": 0.3, "wd": 1e-1, "noise": 0.1}


def test_41_extend_plan_bound():
    te = teacher_extend
    steps = {(ds, m): te.max_steps(S19[ds][m]) for ds in S19 for m in S19[ds]}
    assert steps == {("FD001", "T"): 9, ("FD001", "A"): 9, ("FD001", "B"): 3, ("FD001", "C"): 6, ("FD001", "D"): 1,
                     ("FD002", "T"): 8, ("FD002", "A"): 6, ("FD002", "B"): 7, ("FD002", "C"): 3, ("FD002", "D"): 8}
    assert sum(steps.values()) == 60                      # section 20.4: at most 60 steps x 3 seeds = 180 runs
    # replaying every possible step, each accepted (the longest path), stays within the bound, reaches the ladder
    # ends, and never reuses a section 19 name
    trials, final = [], {}
    for ds in S19:
        final[ds] = {}
        for m, hp in S19[ds].items():
            hp = dict(hp)
            for k in te.ORDER:
                d, lad = te.direction(k, hp[k]), te.LADDERS[k]
                while d and 0 <= lad.index(hp[k]) + d < len(lad):
                    hp[k] = lad[lad.index(hp[k]) + d]
                    trials.append({"dataset": ds, "model": m, "setting": k, "value": hp[k], "accepted": True})
            final[ds][m] = hp
    names = te.trial_names({"start": S19, "settings": final, "trials": trials})
    assert len(names) == len(set(names)) == 180
    assert not set(names) & teacher_search.plan_names(S19)
    assert te.at_ladder_end(S19["FD001"]["T"], final["FD001"]["T"]) == ["noise", "wd", "lr", "dropout"]
    same = {"settings": S19, "start": S19}
    assert len(te.confirm_cfgs(same)) == 50
    moved = {ds: {m: dict(hp, dropout=0.7) for m, hp in S19[ds].items()} for ds in S19}
    conf = te.confirm_cfgs({"settings": moved, "start": S19})
    assert len(conf) == 100 and {c["seed"] for c in conf} == set(te.SEEDS) == {6, 7, 8, 9, 10}
    full = teacher_search._cfg(**conf[0])
    assert full["max_epochs"] == 200 and full["patience"] == 20


def test_42_extend_start_reuses_section19_runs():
    te = teacher_extend
    s19_trials = {teacher_search._name(**c) for ds in S19 for m in S19[ds] for step in (1, 2, 3)
                  for c in teacher_search.trials(ds, m, step, None if step == 1 else S19[ds][m])}
    s19_conf = {teacher_search._name(**c) for c in teacher_search.confirm_cfgs(S19)}
    for ds in S19:
        for m, hp in S19[ds].items():
            n0, n1, n2 = (teacher_search._name(**c) for c in te.cfgs(ds, m, hp, te.SELECT_SEEDS))
            assert n0 in s19_trials and n1 in s19_conf and n2 in s19_conf


def test_43_extend_frozen_round_trip():
    import json
    te = teacher_extend
    back = json.loads(json.dumps({"ladders": te.LADDERS, "start": S19}, sort_keys=True))
    assert back["ladders"] == te.LADDERS and back["start"] == S19
    for ds in S19:                                        # names survive the JSON round trip (float repr)
        for m in S19[ds]:
            for k, lad in te.LADDERS.items():
                for v in lad:
                    a = te.cfgs(ds, m, dict(S19[ds][m], **{k: v}), [0])[0]
                    b = te.cfgs(ds, m, dict(back["start"][ds][m], **{k: back["ladders"][k][lad.index(v)]}), [0])[0]
                    assert teacher_search._name(**a) == teacher_search._name(**b)


def test_44_extend_code_cannot_open_test_files():
    for module in (teacher_extend, teacher_extend_report):
        src = inspect.getsource(module)
        assert "prepare_test" not in src and "load_test" not in src and "RUL_" not in src


# ---- Amendment E (section 21) ----
from rulkd import age_control  # noqa: E402

# the section 20 settings frozen in results/configs_frozen_extend.json (F-022), written out as S19 above
S20 = {"FD001": {"A": {"dropout": 0.0, "lr": 0.001, "noise": 0.3, "wd": 1.0},
                 "B": {"dropout": 0.3, "lr": 0.0001, "noise": 0.1, "wd": 3.0},
                 "C": {"dropout": 0.1, "lr": 0.002, "noise": 0.05, "wd": 1.0},
                 "D": {"dropout": 0.5, "lr": 0.0003, "noise": 0.1, "wd": 0.1},
                 "T": {"dropout": 0.1, "lr": 0.003, "noise": 0.5, "wd": 1.0}},
       "FD002": {"A": {"dropout": 0.1, "lr": 0.0003, "noise": 0.2, "wd": 1.0},
                 "B": {"dropout": 0.0, "lr": 0.005, "noise": 0.5, "wd": 0.1},
                 "C": {"dropout": 0.3, "lr": 0.001, "noise": None, "wd": 0.1},
                 "D": {"dropout": 0.1, "lr": 0.001, "noise": 0.2, "wd": 0.01},
                 "T": {"dropout": 0.3, "lr": 0.002, "noise": 0.3, "wd": 1.0}}}


@needs_data
@pytest.mark.parametrize("subset", ["FD001", "FD002"])
def test_45_age_channel(subset):
    seed = 6
    a = data.prepare(DATA, subset, seed)
    b = data.prepare(DATA, subset, seed, age=True)
    assert b["x_train"].shape[2] == b["x_val"].shape[2] == model.N_SENSORS + 1
    for k in ("x_train", "x_val"):                       # the 14 sensors and the labels are unchanged
        assert np.array_equal(a[k], b[k][..., :model.N_SENSORS])
    assert np.array_equal(a["y_train"], b["y_train"]) and np.array_equal(a["y_val"], b["y_val"])
    # z-scored with the training engines' rows only
    df = data.load_train(DATA, subset)
    tr, va = data.split_engines(df.unit.to_numpy(), seed)
    c_tr = df[df.unit.isin(tr)].cycle.to_numpy(dtype=np.float64)
    # the windows of the first validation engine end at t = T_MIN..n; padded rows repeat cycle 1
    n = int(df[df.unit == va[0]].cycle.max())
    w = b["x_val"][:n - data.T_MIN + 1, :, -1]
    for i, t in enumerate(range(data.T_MIN, n + 1)):
        cycles = np.arange(t - data.WINDOW + 1, t + 1).clip(min=1)
        assert np.allclose(w[i], (cycles - c_tr.mean()) / c_tr.std(), atol=1e-5), t
    full = data.add_age(df, np.zeros((len(df), model.N_SENSORS), np.float32), tr)[:, -1]
    rows = df.unit.isin(tr).to_numpy()
    assert abs(full[rows].mean()) < 1e-5 and abs(full[rows].std() - 1) < 1e-5
    assert abs(full[~rows].mean()) > 1e-6                # validation rows do not set the statistics


@pytest.mark.parametrize("name", ["T", "A", "B", "C", "D"])
def test_46_age_model_params(name):
    net = model.build(name, n_inputs=model.N_SENSORS + 1)
    assert model.count_params(net) == model.EXPECTED_PARAMS[name] + model.SIZES[name][0]    # + d weights
    assert net(torch.zeros(3, model.WINDOW, model.N_SENSORS + 1)).shape == (3,)
    assert model.count_params(model.build(name)) == model.EXPECTED_PARAMS[name]
    for other in ("SA", "LM"):
        with pytest.raises(AssertionError):
            model.build(other, n_inputs=model.N_SENSORS + 1)


def test_47_age_noise_not_on_cycle_number():
    xb = torch.randn(64, model.WINDOW, model.N_SENSORS + 1)
    torch.manual_seed(1)
    y = train.add_noise(xb, 0.5, True)
    assert torch.equal(y[..., -1], xb[..., -1]) and not torch.equal(y[..., :-1], xb[..., :-1])
    # without age the noise is exactly the section 19.3 expression
    x14 = xb[..., :model.N_SENSORS].contiguous()
    torch.manual_seed(1)
    y1 = train.add_noise(x14, 0.5, None)
    torch.manual_seed(1)
    y2 = x14 + 0.5 * torch.randn(x14.shape)
    assert torch.equal(y1, y2)


def test_48_age_key_names_and_guards():
    cfg = {**train.DEFAULTS, "dataset": "FD001", "model": "D", "arm": "alone", "seed": 0,
           "lr": 1e-3, "dropout": 0.0, "wd": 1e-4}
    assert train.run_name(cfg) == "FD001_D_alone_s0_0ef253d5"          # age None: name unchanged
    assert train.run_name({**cfg, "age": True}) != train.run_name(cfg)
    with pytest.raises(AssertionError):
        train.run({**cfg, "age": False}, "unused-dir")                     # no age must be written as None
    with pytest.raises(AssertionError):
        train.run({**cfg, "model": "LM", "age": True}, "unused-dir")
    with pytest.raises(AssertionError):
        train.run({**cfg, "arm": "kd_out", "teacher": "x", "alpha": 0.5, "age": True}, "unused-dir")


@needs_data
def test_49_age_run_deterministic_and_reloads(tmp_path):
    cfg = dict(dataset="FD001", model="D", arm="alone", seed=6, max_epochs=2, noise=0.2, age=True)
    a = train.run(cfg, str(tmp_path / "a"), DATA, device="cpu")
    b = train.run(cfg, str(tmp_path / "b"), DATA, device="cpu")
    assert [h["val_rmse"] for h in a["history"]] == [h["val_rmse"] for h in b["history"]]
    assert a["params"] == model.EXPECTED_PARAMS["D"] + 8
    net, _ = train.load_run(str(tmp_path / "a"), a["name"])
    d = data.prepare(DATA, "FD001", 6, age=True)
    val = train.rmse_cycles(net, torch.from_numpy(d["x_val"]), torch.from_numpy(d["y_val"]))
    assert abs(val - a["val_rmse"]) < 1e-4


def test_50_age_plan():
    meta = {"settings": S20}
    without = [teacher_search._name(**c) for c in age_control.cfgs(meta, False)]
    with_age = [teacher_search._name(**c) for c in age_control.cfgs(meta, True)]
    assert len(without) == len(set(without)) == 40 and len(with_age) == len(set(with_age)) == 40
    assert not set(without) & set(with_age)
    # the without-age arm is exactly the section 20 confirmation of the students; the 10 names left are the teacher's
    conf = {teacher_search._name(**c) for c in teacher_extend.confirm_cfgs({"settings": S20, "start": S20})}
    assert set(without) <= conf and len(conf - set(without)) == 10
    cs = age_control.cfgs(meta, True)
    assert {c["seed"] for c in cs} == {6, 7, 8, 9, 10} and {c["model"] for c in cs} == {"D", "A", "B", "C"}
    full = teacher_search._cfg(**cs[0])
    assert full["max_epochs"] == 200 and full["patience"] == 20 and full["age"] is True


def _age_frame(delta, sd_noise, deltas=None):
    rows = []
    base = {"D": 14.0, "A": 13.5, "B": 15.0, "C": 14.5}
    for i, s in enumerate(age_control.SEEDS):
        e = [1, -1, 0.5, -0.5, 0][i] * sd_noise
        for m, mu in base.items():
            d = delta if deltas is None else deltas[i]
            rows.append({"dataset": "FD001", "model": m, "seed": s, "arm": "without", "val_rmse": mu + e})
            rows.append({"dataset": "FD001", "model": m, "seed": s, "arm": "with", "val_rmse": mu + e - d})
    return pd.DataFrame(rows)


def test_51_age_decision_rule():
    d, rows = age_control.decide(_age_frame(1.0, 0.2), "FD001")
    assert d["s_star"] == "A" and d["outcome"] == "E1" and d["wins_with"] == 5 and abs(d["delta"] - 1.0) < 1e-9
    assert all(r["materially_helps"] for r in rows)
    d, _ = age_control.decide(_age_frame(0.2, 0.1), "FD001")                    # below the 0.3 floor
    assert d["outcome"] == "E2"
    d, _ = age_control.decide(_age_frame(0.5, 0.8), "FD001")                    # below sd(without), about 0.79
    assert abs(d["margin"] - float(np.std([0.8, -0.8, 0.4, -0.4, 0], ddof=1))) < 1e-9 and d["outcome"] == "E2"
    d, _ = age_control.decide(_age_frame(None, 0.2, [3, 3, 3, -0.5, -0.5]), "FD001")   # mean 1.6, 3 wins
    assert d["delta"] > 0.3 and d["wins_with"] == 3 and d["outcome"] == "E2"
    d, _ = age_control.decide(_age_frame(-1.0, 0.2), "FD001")                   # the cycle number hurts
    assert d["delta"] < 0 and d["outcome"] == "E2"


def test_52_age_code_cannot_open_test_files():
    src = inspect.getsource(age_control)
    assert "prepare_test" not in src and "load_test" not in src and "RUL_" not in src


# ---- Amendment F (section 22) ----
import json  # noqa: E402

from rulkd import teacher_age  # noqa: E402


def test_53_teacher_age_plan():
    meta = {"settings": S20, "start": S20}
    names = [teacher_search._name(**c) for c in teacher_age.t_cfgs(meta)]
    assert len(names) == len(set(names)) == 10
    cs = teacher_age.t_cfgs(meta)
    assert {c["model"] for c in cs} == {"T"} and {c["seed"] for c in cs} == {6, 7, 8, 9, 10}
    assert all(c["age"] is True for c in cs)
    earlier = {teacher_search._name(**c) for c in teacher_extend.confirm_cfgs(meta)}
    earlier |= {teacher_search._name(**c) for a in (False, True) for c in age_control.cfgs(meta, a)}
    assert not set(names) & earlier                                   # 10 new names
    # T with age is the section 20 T setting plus age, nothing else
    for ds in teacher_search.DATASETS:
        t20 = teacher_extend.cfgs(ds, "T", S20[ds]["T"], teacher_age.SEEDS)
        assert [dict(c, age=True) for c in t20] == [c for c in cs if c["dataset"] == ds]
    full = teacher_search._cfg(**cs[0])
    assert full["max_epochs"] == 200 and full["patience"] == 20


def test_54_teacher_age_report_uses_section21_students(tmp_path):
    # fake result files for every name the report reads: it must read exactly the section 20 runs, the section 21
    # age-arm students and the 10 new T runs
    meta = {"settings": S20, "start": S20}
    want = {teacher_search._name(**c) for c in teacher_age.t_cfgs(meta) + age_control.cfgs(meta, True)}
    want |= {teacher_search._name(**c) for ds in teacher_search.DATASETS for m in teacher_search.MODELS
             for c in teacher_extend.cfgs(ds, m, S20[ds][m], teacher_age.SEEDS)}
    for n in want:
        (tmp_path / (n + ".json")).write_text(json.dumps(
            {"name": n, "val_rmse": 10.0 + len(n) % 7, "train_rmse_eval": 1.0, "best_epoch": 5, "epochs_run": 25,
             "params": 1}))
    df = teacher_age.runs(str(tmp_path), meta)
    assert len(df) == 2 * 5 * 5 and set(df.name) <= want
    with_age = {teacher_search._name(**c) for c in teacher_age.t_cfgs(meta) + age_control.cfgs(meta, True)}
    assert set(df.name) == with_age


def _t_age_frame(t_with, students_with, sd_noise=0.2, t_without=13.4):
    rows = []
    for i, s in enumerate(teacher_age.SEEDS):
        e = [1, -1, 0.5, -0.5, 0][i] * sd_noise
        for m, mu in {"T": t_with, **students_with}.items():
            tw = t_without if m == "T" else mu + 1.0
            rows.append({"dataset": "FD001", "model": m, "seed": s, "val_rmse": mu + e, "val_rmse_without": tw + e})
    return pd.DataFrame(rows)


def test_55_teacher_age_decision_rule():
    # S* is chosen among the age-given students; here B is lowest with age
    st = {"D": 14.0, "A": 12.4, "B": 12.3, "C": 13.0}
    d, _ = teacher_report.decide(_t_age_frame(11.5, st), "FD001")
    assert d["best_student"] == "B" and d["verdict"] == "teacher established"     # lead 0.8 >= 0.3 floor, 5 wins
    d, _ = teacher_report.decide(_t_age_frame(12.1, st), "FD001")
    assert d["verdict"] == "teacher not established"                             # lead 0.2 < 0.3
    d, _ = teacher_report.decide(_t_age_frame(11.5, st, sd_noise=1.2), "FD001")
    assert abs(d["margin"] - 1.2 * float(np.std([1, -1, 0.5, -0.5, 0], ddof=1))) < 1e-9     # about 0.95
    assert d["teacher_wins"] == 5 and d["verdict"] == "teacher not established"   # lead 0.8 < sd(S*)
    tie = {"D": 12.3, "A": 12.4, "B": 12.3, "C": 13.0}
    d, _ = teacher_report.decide(_t_age_frame(11.5, tie), "FD001")
    assert d["best_student"] == "D"                                                # ties toward D, A, B, C
    df = _t_age_frame(11.5, st)
    df.loc[(df.model == "T") & (df.seed.isin([6, 7])), "val_rmse"] += 3.0          # 3 of 5 wins
    d, _ = teacher_report.decide(df, "FD001")
    assert d["teacher_wins"] == 3 and d["verdict"] == "teacher not established"
    g = teacher_age.teacher_gain(_t_age_frame(11.5, st), "FD001")                  # T: 13.4 -> 11.5
    assert abs(g["delta"] - 1.9) < 1e-9 and g["wins_with"] == 5 and g["materially_helps"]


def test_56_teacher_age_code_cannot_open_test_files():
    src = inspect.getsource(teacher_age)
    assert "prepare_test" not in src and "load_test" not in src and "RUL_" not in src


# ---- Amendment G (section 23) ----
from rulkd import fd003  # noqa: E402

# a stand-in FD003 frozen search result for the plan tests: the FD001 section 19 settings
F3 = {"FD003": S19["FD001"]}


@needs_data
def test_57_fd003_data():
    df = data.load_train(DATA, "FD003")
    assert (len(df), df.unit.nunique(), df.regime.nunique()) == (24720, 100, 1)
    test_df, rul = data.load_test(DATA, "FD003")                  # counts and shortest length only
    assert (len(test_df), test_df.unit.nunique(), len(rul)) == (16596, 100, 100)
    d = data.prepare(DATA, "FD003", 0)
    assert (len(d["x_train"]), len(d["x_val"])) == (18471, 4349)
    assert d["x_train"].shape[1:] == (data.WINDOW, model.N_SENSORS)
    assert len(d["train_units"]) == 80 and len(d["val_units"]) == 20


def test_58_default_subsets_unchanged():
    both = ["FD001", "FD002"]
    assert teacher_search.confirm_cfgs(S19) == teacher_search.confirm_cfgs(S19, datasets=both)
    assert teacher_search.plan_names(S19) == teacher_search.plan_names(S19, datasets=both)
    meta = {"settings": S20, "start": S19, "trials": []}
    assert teacher_extend.confirm_cfgs(meta) == teacher_extend.confirm_cfgs(meta, datasets=both)
    assert {c["dataset"] for c in teacher_search.confirm_cfgs(F3, datasets=["FD003"])} == {"FD003"}


def test_59_fd003_plan():
    ext = {"settings": F3, "start": F3, "trials": []}
    search = teacher_search.plan_names(F3, datasets=fd003.DATASETS)
    assert len(search) == 5 * 14 + 5 * 5 == 95
    age = [teacher_search._name(**c) for c in fd003.age_cfgs(ext)]
    assert len(age) == len(set(age)) == 25 and all(c["age"] is True for c in fd003.age_cfgs(ext))
    assert {c["model"] for c in fd003.age_cfgs(ext)} == set(teacher_search.MODELS)
    allnames = fd003.plan_names({"settings": F3}, ext)
    assert all(n.startswith("FD003_") for n in allnames)
    # with nothing changed: 95 search + seeds 6-10 of 5 models + 25 age (seeds 0-2 of the start settings are
    # search runs: seed 0 a trial, seeds 1-2 confirmation)
    assert len(allnames) == 95 + 25 + 25
    sel = {teacher_search._name(**c) for m in teacher_search.MODELS
           for c in teacher_extend.cfgs("FD003", m, F3["FD003"][m], teacher_extend.SELECT_SEEDS)}
    assert sel <= search
    # the same settings on FD001 give the FD001 names: FD003 names are new
    fd1 = teacher_search.plan_names({"FD001": F3["FD003"]}, datasets=["FD001"])
    assert not fd1 & allnames and len(fd1) == 95
    # extension bound (section 20.4): at most max_steps ladder steps, 3 runs each, per model
    bound = sum(3 * teacher_extend.max_steps(F3["FD003"][m]) for m in teacher_search.MODELS)
    assert bound > 0


def test_60_fd003_frozen_files(tmp_path):
    out = str(tmp_path)
    smeta = {"settings": F3, "models": teacher_search.MODELS, "datasets": ["FD003"], "seeds": teacher_search.SEEDS,
             "max_epochs": teacher_search.MAX_EPOCHS, "patience": teacher_search.PATIENCE}
    fd003._freeze(os.path.join(out, fd003.SEARCH_FROZEN), smeta)
    assert fd003.load_search(out)["settings"] == F3
    emeta = {"settings": F3, "start": F3, "trials": [], "order": teacher_extend.ORDER,
             "ladders": teacher_extend.LADDERS, "select_seeds": teacher_extend.SELECT_SEEDS,
             "seeds": teacher_extend.SEEDS, "max_epochs": teacher_search.MAX_EPOCHS,
             "patience": teacher_search.PATIENCE}
    fd003._freeze(os.path.join(out, fd003.EXTEND_FROZEN), emeta)
    assert fd003.load_extend(out)["settings"] == F3
    p = os.path.join(out, fd003.EXTEND_FROZEN)                    # tampering is refused
    s = open(p).read()
    open(p, "w").write(s.replace('"wd": 1.0', '"wd": 3.0', 1))
    with pytest.raises(AssertionError):
        fd003.load_extend(out)
    fd003._freeze(p, dict(emeta, start={"FD003": S19["FD002"]}))  # an extension not started from this search
    with pytest.raises(AssertionError):
        fd003.load_extend(out)
    fd003._freeze(os.path.join(out, fd003.SEARCH_FROZEN), dict(smeta, seeds=[1, 2, 3]))
    with pytest.raises(AssertionError):
        fd003.load_search(out)


def _fd003_frame(t_without, t_with, st_without, st_with, noise=0.2):
    rows = []
    for i, s in enumerate(teacher_extend.SEEDS):
        e = [1, -1, 0.5, -0.5, 0][i] * noise
        for stage, t, st in (("step2", t_without, st_without), ("age", t_with, st_with)):
            for m, mu in {"T": t, **st}.items():
                rows.append({"stage": stage, "dataset": "FD003", "model": m, "seed": s, "val_rmse": mu + e})
        for m, mu in {"T": t_without, **st_without}.items():                 # seeds 1-5 of step 1
            rows.append({"stage": "step1", "dataset": "FD003", "model": m, "seed": s - 5, "val_rmse": mu + e})
    return pd.DataFrame(rows)


def test_61_fd003_decisions():
    st = {"D": 14.0, "A": 13.0, "B": 13.5, "C": 14.5}
    st_age = {m: v - 1.0 for m, v in st.items()}
    dec, leads, e, e_rows, gain = fd003.decisions(_fd003_frame(13.2, 12.6, st, st_age))
    assert list(dec.outcome) == ["", "G2", "H2"]
    assert e["outcome"] == "E1" and e["s_star"] == "A" and abs(gain["delta"] - 0.6) < 1e-9
    dec, *_ = fd003.decisions(_fd003_frame(12.0, 12.6, st, st_age))          # lead 1.0 without age
    assert list(dec.outcome) == ["", "G1", "H2"]
    dec, *_ = fd003.decisions(_fd003_frame(13.2, 11.2, st, st_age))          # lead 0.8 with age
    assert list(dec.outcome) == ["", "G2", "H1"]
    assert set(leads.arm) == {"step1 seeds 1-5", "step2 seeds 6-10", "age seeds 6-10"} and len(leads) == 12


def test_62_fd003_code_cannot_open_test_files():
    src = inspect.getsource(fd003)
    assert "prepare_test" not in src and "load_test" not in src and "RUL_" not in src


# ---- Amendment H (section 24) ----
from rulkd import fd003_lr  # noqa: E402

# a stand-in section 23 step-2 result: the FD001 section 19 settings with D and B at the top learning rate
S23 = {"FD003": {m: dict(hp, lr=5e-3 if m in ("D", "B") else 2e-3) for m, hp in S19["FD001"].items()}}
EXT23 = {"settings": S23, "start": S23, "trials": []}


def test_63_fd003_lr_scope():
    assert fd003_lr.TOP == teacher_extend.LADDERS["lr"][-1] == 5e-3
    assert fd003_lr.scope(S23["FD003"]) == ["D", "B"]
    every = {m: dict(hp, lr=5e-3) for m, hp in S23["FD003"].items()}
    assert fd003_lr.scope(every) == ["D", "A", "B", "C"]                   # never T
    assert fd003_lr.scope({m: dict(hp, lr=3e-3) for m, hp in every.items()}) == []
    assert fd003_lr.LR_UP == sorted(fd003_lr.LR_UP) and fd003_lr.LR_UP[0] > fd003_lr.TOP


def test_64_fd003_lr_climb_rule():
    hp0 = dict(S23["FD003"]["D"])

    def run(table):
        return fd003_lr.climb(hp0, lambda hp: table[hp["lr"]])
    # accept while falling, stop at the first rise
    hp, best, steps = run({5e-3: 11.0, 1e-2: 10.8, 2e-2: 10.7, 3e-2: 10.9, 5e-2: 1.0})
    assert hp["lr"] == 2e-2 and best == 10.7 and [s["accepted"] for s in steps] == [True, True, False]
    assert {k: v for k, v in hp.items() if k != "lr"} == {k: v for k, v in hp0.items() if k != "lr"}
    # to the end of the continuation
    hp, _, steps = run({5e-3: 11.0, 1e-2: 10.9, 2e-2: 10.8, 3e-2: 10.7, 5e-2: 10.6})
    assert hp["lr"] == 5e-2 and len(steps) == 4
    # a tie at 6 decimals is not accepted
    hp, _, steps = run({5e-3: 11.0, 1e-2: 11.0000004, 2e-2: 1.0, 3e-2: 1.0, 5e-2: 1.0})
    assert hp["lr"] == 5e-3 and len(steps) == 1
    # a diverged run (validation never finite: RMSE infinity) is not accepted
    hp, _, steps = run({5e-3: 11.0, 1e-2: float("inf"), 2e-2: 1.0, 3e-2: 1.0, 5e-2: 1.0})
    assert hp["lr"] == 5e-3 and len(steps) == 1


def _lr_meta(steps_d, steps_b):
    """A frozen section 24 result from per-model lists of (value, accepted)."""
    start = {m: S23["FD003"][m] for m in ("D", "B")}
    trials, settings = [], {}
    for m, st in (("D", steps_d), ("B", steps_b)):
        hp = dict(start[m])
        for v, a in st:
            trials.append({"model": m, "setting": "lr", "value": v, "score": 1.0, "best_before": 1.0, "accepted": a})
            if a:
                hp = dict(hp, lr=v)
        settings[m] = hp
    return {"settings": settings, "start": start, "trials": trials, "ladder": fd003_lr.LR_UP,
            "select_seeds": teacher_extend.SELECT_SEEDS, "seeds": teacher_extend.SEEDS,
            "max_epochs": teacher_search.MAX_EPOCHS, "patience": teacher_search.PATIENCE}


def test_65_fd003_lr_plan():
    most = _lr_meta([(v, True) for v in fd003_lr.LR_UP], [(v, True) for v in fd003_lr.LR_UP])
    names = fd003_lr.plan_names(most)
    assert len(names) == 2 * (3 + 4 * 3 + 5) == 40                        # section 24.2: at most 40 runs
    cfgs = [c for m, hp in most["start"].items() for c in fd003_lr.age_cfgs(m, hp, [0])] + fd003_lr.confirm_cfgs(most)
    assert all(c["age"] is True and c["dataset"] == "FD003" and c["model"] in ("D", "B") for c in cfgs)
    none = _lr_meta([(1e-2, False)], [(1e-2, False)])
    assert len(fd003_lr.plan_names(none)) == 2 * (3 + 3) and fd003_lr.confirm_cfgs(none) == []
    mixed = _lr_meta([(1e-2, True), (2e-2, False)], [(1e-2, False)])
    assert len(fd003_lr.plan_names(mixed)) == (3 + 6 + 5) + (3 + 3)
    assert {c["model"] for c in fd003_lr.confirm_cfgs(mixed)} == {"D"}
    # new names only: disjoint from every section 23 name
    s23 = fd003.plan_names({"settings": F3}, EXT23)
    assert not names & s23 and not fd003_lr.plan_names(mixed) & s23
    with pytest.raises(AssertionError):                                   # steps must lead to the frozen setting
        fd003_lr.trial_names(dict(mixed, settings={"D": S23["FD003"]["D"], "B": S23["FD003"]["B"]}))


def test_66_fd003_lr_frozen_file(tmp_path):
    out = str(tmp_path)
    meta = _lr_meta([(1e-2, True), (2e-2, False)], [(1e-2, False)])
    p = os.path.join(out, fd003_lr.FROZEN)
    fd003._freeze(p, meta)
    assert fd003_lr.load_lr(out, EXT23)["settings"]["D"]["lr"] == 1e-2
    open(p, "w").write(open(p).read().replace('"value": 0.02', '"value": 0.03', 1))   # tampering is refused
    with pytest.raises(AssertionError):
        fd003_lr.load_lr(out, EXT23)
    fd003._freeze(p, dict(meta, start={"D": S23["FD003"]["D"]}))          # not started from section 23's scope
    with pytest.raises(AssertionError):
        fd003_lr.load_lr(out, EXT23)
    fd003._freeze(p, dict(meta, ladder=[1e-2, 2e-2]))
    with pytest.raises(AssertionError):
        fd003_lr.load_lr(out, EXT23)


def test_67_fd003_lr_decision_uses_new_settings(tmp_path):
    out = str(tmp_path)
    meta = _lr_meta([(1e-2, True), (2e-2, False)], [(1e-2, False)])      # D changes, B does not
    noise = [0.2, -0.2, 0.1, -0.1, 0.0]

    def write(c, v):
        name = teacher_search._name(**c)
        json.dump({"val_rmse": v, "train_rmse_eval": v, "best_epoch": 10, "epochs_run": 30, "params": 1,
                   "name": name}, open(os.path.join(out, name + ".json"), "w"))

    def fill(d_new):
        means = {"T": 9.5, "D": 10.3, "A": 10.4, "B": 11.0, "C": 11.9}
        for m in teacher_search.MODELS:
            for i, c in enumerate(fd003_lr.age_cfgs(m, S23["FD003"][m], teacher_extend.SEEDS)):
                write(c, means[m] + noise[i])
        for i, c in enumerate(fd003_lr.age_cfgs("D", meta["settings"]["D"], teacher_extend.SEEDS)):
            write(c, d_new + noise[i])
    fill(9.75)                                                            # D at its new setting: lead 0.25 < 0.3
    df = fd003_lr.runs(out, EXT23, meta)
    fin = df[df.stage == "final"]
    assert len(fin) == 25 and set(fin[fin.model == "D"].lr) == {1e-2} and set(fin[fin.model == "B"].lr) == {5e-3}
    assert set(df[df.stage == "section23"].model) == {"D"}
    dec, leads = fd003_lr.decisions(df)
    assert dec.outcome[0] == "I2" and dec.best_student[0] == "D" and abs(dec.teacher_lead[0] - 0.25) < 1e-9
    assert dec.teacher_wins[0] == 5 and len(leads) == 4
    fill(10.6)                                                            # D worse at its new setting: S* = A
    dec, _ = fd003_lr.decisions(fd003_lr.runs(out, EXT23, meta))
    assert dec.outcome[0] == "I1" and dec.best_student[0] == "A" and abs(dec.teacher_lead[0] - 0.9) < 1e-9


def test_68_fd003_lr_code_cannot_open_test_files():
    src = inspect.getsource(fd003_lr)
    assert "prepare_test" not in src and "load_test" not in src and "RUL_" not in src


# ---- Amendment I (section 25) ----
from rulkd import fewer, fewer_test  # noqa: E402
import sys  # noqa: E402

FULL25 = {"FD001": S20["FD001"], "FD002": S20["FD002"], "FD003": S20["FD001"]}


def _fewer_meta(ds, use_full=True):
    settings, search, kd = {}, {}, {}
    grid_hp = {"lr": 1e-3, "dropout": 0.1, "wd": 1.0, "noise": 0.1}
    for f in fewer.FRACTIONS:
        k = fewer.fkey(f)
        settings[k], search[k], kd[k] = {}, {}, {}
        for m in ["T"] + fewer.STUDENTS:
            search[k][m] = {"step1": {"lr": 1e-3, "dropout": 0.1, "wd": 1e-2, "noise": None},
                            "step2": {"lr": 1e-3, "dropout": 0.1, "wd": 1.0, "noise": None}, "step3": grid_hp,
                            "full": dict(FULL25[ds][m]), "grid_val": 1.0, "full_val": 1.0, "use_full": use_full}
            settings[k][m] = dict(FULL25[ds][m]) if use_full else dict(grid_hp)
        for m in fewer.STUDENTS:
            kd[k][m] = {t: {"alpha": 0.5, "beta": 1.0} for t in fewer.TEACHERS}
    return {"dataset": ds, "fractions": fewer.FRACTIONS, "students": fewer.STUDENTS, "teachers": fewer.TEACHERS,
            "settings": settings, "search": search, "kd": kd, "full": FULL25[ds], "alphas": fewer.ALPHAS,
            "betas": fewer.BETAS, "select_seed": 0, "seeds": fewer.SEEDS, "max_epochs": teacher_search.MAX_EPOCHS,
            "patience": teacher_search.PATIENCE}


def test_69_fewer_constants():
    assert fewer.FRACTIONS == [0.1, 0.25, 0.5] and fewer.STUDENTS == ["D", "A", "B", "C"]
    assert fewer.SEEDS == [6, 7, 8, 9, 10] and fewer.SELECT_SEED == 0
    assert fewer.ARMS == ["alone", "kd_out_T_full", "kd_attn_T_full", "kd_out_T_f", "kd_attn_T_f",
                          "kd_out_S_full", "kd_attn_S_full"]
    assert fewer.ALPHAS == [0.25, 0.5, 0.75, 1.0] and fewer.BETAS == [0.1, 0.3, 1.0, 3.0]
    assert [fewer.fkey(f) for f in fewer.FRACTIONS] == ["0.1", "0.25", "0.5"]


@needs_data
def test_70_fewer_fraction_engines_and_end_cycles():
    for ds, n, want in (("FD001", 100, [8, 20, 40]), ("FD002", 260, [21, 52, 104]), ("FD003", 100, [8, 20, 40])):
        tr, _ = data.split_engines(np.arange(1, n + 1), 6)
        got = [data.engine_fraction(tr, 6, f) for f in fewer.FRACTIONS]
        assert [len(g) for g in got] == want
        assert all(set(g) <= set(tr) for g in got)
    d = data.prepare(DATA, "FD001", 6, 0.1)
    assert len(d["train_units"]) == 8
    full = data.prepare(DATA, "FD001", 6)
    assert np.array_equal(d["x_val"], full["x_val"]) and np.array_equal(d["y_val"], full["y_val"])   # same validation
    t = fewer.end_cycles(DATA, "FD001", 6)
    assert len(t) == len(full["y_val"]) and t.min() == data.T_MIN
    # the label of a window is min(n - t, CAP): re-derive it from t and the engine lengths
    df = data.load_train(DATA, "FD001")
    n_of = df.groupby("unit").cycle.max()
    lab = np.concatenate([np.minimum(n_of[u] - np.arange(data.T_MIN, n_of[u] + 1), data.CAP)
                          for u in full["val_units"]])
    assert np.allclose(lab / data.CAP, full["y_val"])


def test_71_fewer_search_and_kd_trials():
    tr = [c for s in (1, 2, 3)
          for c in fewer.search_trials("FD001", "D", 0.1, s, {"lr": 1e-3, "dropout": 0.1, "wd": 1.0})]
    assert len(tr) == 9 + 2 + 3 and all(c["frac"] == 0.1 and c["seed"] == 0 and c["arm"] == "alone" for c in tr)
    rec = _fewer_meta("FD001")["search"]["0.1"]["D"]
    names = fewer.search_names("FD001", "D", 0.1, rec)
    assert len(names) == 15 and teacher_search._name(**fewer.alone_cfg("FD001", "D", rec["full"], 0, 0.1)) in names
    hp = FULL25["FD001"]["D"]
    a = fewer.kd_trials("FD001", "D", hp, 0.25, "TEACHER")
    assert [c["alpha"] for c in a] == fewer.ALPHAS and all(c["arm"] == "kd_out" and "beta" not in c for c in a)
    b = fewer.kd_trials("FD001", "D", hp, 0.25, "TEACHER", 0.75)
    assert [c["beta"] for c in b] == fewer.BETAS and all(c["arm"] == "kd_attn" and c["alpha"] == 0.75 for c in b)
    assert all(c["teacher"] == "TEACHER" and c["frac"] == 0.25 and c["seed"] == 0 for c in a + b)
    assert all(c["noise"] == hp["noise"] and c["lr"] == hp["lr"] for c in a + b)


def test_72_fewer_teacher_names():
    tf = {"lr": 1e-3, "dropout": 0.1, "wd": 1.0, "noise": None}
    t_full = fewer.teacher_name(FULL25, "FD002", "B", 0.1, "T_full", 7)
    s_full = fewer.teacher_name(FULL25, "FD002", "B", 0.1, "S_full", 7)
    t_f = fewer.teacher_name(FULL25, "FD002", "B", 0.1, "T_f", 7, tf)
    assert t_full == teacher_search._name(**teacher_extend.cfgs("FD002", "T", S20["FD002"]["T"], [7])[0])
    assert s_full == teacher_search._name(**teacher_extend.cfgs("FD002", "B", S20["FD002"]["B"], [7])[0])
    assert t_f == teacher_search._name(dataset="FD002", model="T", arm="alone", seed=7, frac=0.1, lr=1e-3,
                                       dropout=0.1, wd=1.0)
    assert t_full.startswith("FD002_T_alone_s7_") and s_full.startswith("FD002_B_alone_s7_")
    assert len({t_full, s_full, t_f}) == 3
    full = fewer.full_name("FD001", "D", S20["FD001"]["D"], 0)
    assert full in fewer.reused_names(FULL25, "FD001") and len(fewer.reused_names(FULL25, "FD001")) == 30
    with pytest.raises(AssertionError):
        fewer.teacher_name(FULL25, "FD002", "B", 0.1, "T_f", 7)              # T_f needs its setting


def test_73_fewer_plan():
    for ds in fewer.DATASETS:
        meta = _fewer_meta(ds)
        conf = fewer.confirm_cfgs(FULL25, meta, ds)
        assert len(conf) == 3 * (5 + 4 * 7 * 5) == 435
        names = fewer.plan_names(FULL25, meta, ds)
        assert len(names) == 3 * (5 * 15 + 4 * 3 * 8 + 5 + 4 * 7 * 5) == 948        # section 25.4 per subset
        assert all(n.startswith(ds + "_") for n in names)
        reused = set(fewer.reused_names(FULL25, ds))
        assert not names & reused
        # every distillation run points at a reused or planned teacher of its own seed
        for c in conf:
            if c["arm"] != "alone":
                assert c["teacher"] in names | reused
                assert ("_s%d_" % c["seed"]) in c["teacher"]
        # T_f runs of seeds 6-10 come before any run that uses them
        pos = {teacher_search._name(**c): i for i, c in enumerate(conf)}
        for i, c in enumerate(conf):
            if c["arm"] != "alone" and c["teacher"] in pos:
                assert pos[c["teacher"]] < i
    s23 = fd003.plan_names({"settings": F3}, {"settings": F3, "start": F3, "trials": []})
    assert not fewer.plan_names(FULL25, _fewer_meta("FD003"), "FD003") & s23
    # the grid choice changes every arm's setting
    a, b = _fewer_meta("FD001", True), _fewer_meta("FD001", False)
    assert fewer.arm_cfg(FULL25, a, "FD001", 0.1, "D", "alone", 6) != \
        fewer.arm_cfg(FULL25, b, "FD001", 0.1, "D", "alone", 6)
    c = fewer.arm_cfg(FULL25, b, "FD001", 0.1, "D", "kd_attn_T_f", 6)
    assert c["arm"] == "kd_attn" and c["beta"] == 1.0 and c["alpha"] == 0.5 and c["lr"] == 1e-3
    assert c["teacher"] == fewer.teacher_name(FULL25, "FD001", "D", 0.1, "T_f", 6, b["settings"]["0.1"]["T"])
    c = fewer.arm_cfg(FULL25, b, "FD001", 0.1, "D", "kd_out_S_full", 6)
    assert c["arm"] == "kd_out" and "beta" not in c and c["teacher"] == fewer.full_name("FD001", "D",
                                                                                     FULL25["FD001"]["D"], 6)


def test_74_fewer_frozen_file(tmp_path):
    out = str(tmp_path)
    meta = _fewer_meta("FD002", False)
    p = os.path.join(out, fewer.FROZEN % "FD002")
    fd003._freeze(p, meta)
    assert fewer.load_frozen(out, "FD002", FULL25)["settings"]["0.5"]["B"] == meta["settings"]["0.5"]["B"]
    open(p, "w").write(open(p).read().replace('"alpha": 0.5', '"alpha": 0.25', 1))      # tampering is refused
    with pytest.raises(AssertionError):
        fewer.load_frozen(out, "FD002", FULL25)
    fd003._freeze(p, meta)
    with pytest.raises(AssertionError):                                   # other full-data settings
        fewer.load_frozen(out, "FD002", dict(FULL25, FD002=S20["FD001"]))
    bad = json.loads(json.dumps(meta))
    bad["settings"]["0.1"]["D"] = dict(bad["settings"]["0.1"]["D"], lr=0.005)              # not what the search chose
    fd003._freeze(p, bad)
    with pytest.raises(AssertionError):
        fewer.load_frozen(out, "FD002", FULL25)
    fd003._freeze(p, dict(meta, seeds=[1, 2, 3, 4, 5]))
    with pytest.raises(AssertionError):
        fewer.load_frozen(out, "FD002", FULL25)


def _fewer_frame(vals):
    """Synthetic runs table: vals maps arm -> mean (fraction runs); full-data alone 12.0."""
    e = np.array([1, -1, 0.5, -0.5, 0]) * 0.2
    rows = []
    for ds in fewer.DATASETS:
        for m in fewer.STUDENTS:
            rows += [dict(dataset=ds, frac=1.0, model=m, arm="alone", seed=s, val_rmse=12.0 + e[i])
                     for i, s in enumerate(fewer.SEEDS)]
            for f in fewer.FRACTIONS:
                for arm, mu in vals.items():
                    rows += [dict(dataset=ds, frac=f, model=m, arm=arm, seed=s, val_rmse=mu + e[i])
                             for i, s in enumerate(fewer.SEEDS)]
    return pd.DataFrame(rows)


def test_75_fewer_decisions():
    vals = {"alone": 15.0, "kd_out_T_full": 14.0, "kd_attn_T_full": 14.8, "kd_out_T_f": 15.2, "kd_attn_T_f": 14.8,
            "kd_out_S_full": 14.0, "kd_attn_S_full": 16.0}
    eff, ctl, summary = fewer.decisions(_fewer_frame(vals))
    assert len(eff) == 3 * 3 * 4 * 6 and len(ctl) == 3 * 3 * 4 * 2 * 2
    v = eff.set_index(["dataset", "frac", "model", "arm"]).verdict
    assert v["FD001", 0.1, "D", "kd_out_T_full"] == "helps"
    assert v["FD001", 0.1, "D", "kd_attn_T_full"] == "no detectable difference"       # delta 0.2 < 0.3
    assert v["FD002", 0.5, "C", "kd_attn_S_full"] == "hurts"
    r = eff[(eff.arm == "kd_out_T_full")]
    assert np.allclose(r.recovered, 1.0 / 3.0) and np.allclose(r.gap, 3.0)
    c = ctl.set_index(["dataset", "frac", "model", "kd", "question"]).verdict
    assert c["FD003", 0.25, "A", "kd_out", "Q2"] == "main better"                     # T_f 15.2 vs T_full 14.0
    assert c["FD003", 0.25, "A", "kd_out", "Q3"] == "no detectable difference"        # S_full = T_full
    assert c["FD003", 0.25, "A", "kd_attn", "Q3"] == "main better"
    assert c["FD003", 0.25, "A", "kd_attn", "Q2"] == "no detectable difference"
    s = summary.set_index(["frac", "arm"])
    assert s.loc[(0.1, "kd_out_T_full"), "helps"] == 12
    assert s.loc[(0.1, "kd_out_T_full"), "statement"] == "distillation helps students with fewer engines"
    assert s.loc[(0.1, "kd_out_S_full"), "statement"] == ""                          # only T_full arms are primary
    assert s.loc[(0.1, "kd_attn_T_full"), "statement"] == ""
    # a subset alone (4 cells per fraction) never makes the summary statement
    _, _, one = fewer.decisions(_fewer_frame(vals)[lambda d: d.dataset == "FD001"])
    assert (one.statement == "").all()
    # one hurt cell blocks the statement although 11 of 12 help
    fr = _fewer_frame(vals)
    sel = (fr.dataset == "FD002") & (fr.frac == 0.1) & (fr.model == "B") & (fr.arm == "kd_out_T_full")
    fr.loc[sel, "val_rmse"] += 2.0
    _, _, s2 = fewer.decisions(fr)
    s2 = s2.set_index(["frac", "arm"])
    assert s2.loc[(0.1, "kd_out_T_full"), "hurts"] == 1 and s2.loc[(0.1, "kd_out_T_full"), "statement"] == ""


def test_76_fewer_rule_boundaries():
    base = np.array([15.0, 15.0, 15.0, 15.0, 15.0])
    assert fewer.effect(base, base - 0.31)["verdict"] == "helps"
    assert fewer.effect(base, base - 0.29)["verdict"] == "no detectable difference"
    three = base - np.array([1.0, 1.0, 1.0, 0.0, 0.0]) * 0.8                     # mean 0.48 better, 3 of 5 seeds
    assert fewer.effect(base, three)["verdict"] == "no detectable difference"
    noisy = np.array([14.0, 16.0, 15.0, 15.0, 15.0])                             # sd 0.707 sets the margin
    e = fewer.effect(noisy, noisy - 0.6)
    assert abs(e["margin"] - np.std(noisy, ddof=1)) < 1e-12 and e["verdict"] == "no detectable difference"
    assert fewer.effect(noisy, noisy - 0.75)["verdict"] == "helps"
    assert fewer.effect(base, base + 0.5)["verdict"] == "hurts"
    assert fewer.control(base - 1.0, base)["verdict"] == "main better"
    assert fewer.control(base, base - 1.0)["verdict"] == "other better"
    assert fewer.control(base, base - 0.2)["verdict"] == "no detectable difference"
    with pytest.raises(AssertionError):
        fewer.effect(base[:4], base[:4])


def test_77_fewer_test_read_is_separate_and_once(tmp_path, monkeypatch):
    src = inspect.getsource(fewer)
    assert "prepare_test" not in src and "load_test" not in src and "RUL_" not in src
    assert "prepare_test" in inspect.getsource(fewer_test)
    open(os.path.join(str(tmp_path), "fewer_test_runs.csv"), "w").write("x\n")
    monkeypatch.setattr(sys, "argv", ["fewer_test", "--out", str(tmp_path), "--confirm-validation-recorded"])
    with pytest.raises(AssertionError):
        fewer_test.main()
    monkeypatch.setattr(sys, "argv", ["fewer_test", "--out", str(tmp_path)])
    with pytest.raises(SystemExit):                                       # the confirmation flag is required
        fewer_test.main()
