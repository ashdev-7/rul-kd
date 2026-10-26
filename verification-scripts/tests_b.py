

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
    finals = families.final_cfgs(frozen, list(range(10)))
    names |= {families._name(60, **c) for c in finals}
    assert len(families.CONFIGS) == 12 and len(names) == 504          # section 18.3
    rows = families.expected_rows(frozen, list(range(10)), 60)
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
