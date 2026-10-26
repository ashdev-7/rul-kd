

# ---- Amendment I (section 25) ----
from rulkd import fewer, fewer_test  # noqa: E402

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
