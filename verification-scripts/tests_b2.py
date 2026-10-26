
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
