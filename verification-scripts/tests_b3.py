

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
