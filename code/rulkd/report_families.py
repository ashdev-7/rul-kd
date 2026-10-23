"""Analysis of Amendment B (training-protocol.md, section 18.4), built only from result files.

    python -m rulkd.report_families --out results

Written before any section 18 result existed. Inputs: test_metrics.csv (window-30 time-attention Transformers,
'main' condition, 'alone'), test_metrics_reference.csv (window-30 MLP and GBT), test_metrics_families.csv (every
new configuration), and costs_families.json if present. Outputs: families_table.csv (every configuration),
families_tests.csv (primary comparison and conditions C1, C2), families_report.txt.
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

from .report import MARGIN, bootstrap_ci

FAMILY = {"T": "time_transformer", "A": "time_transformer", "B": "time_transformer", "C": "time_transformer",
          "D": "time_transformer", "ST": "sensor_transformer", "SA": "sensor_transformer", "SD": "sensor_transformer",
          "LL": "lstm", "LM": "lstm", "LS": "lstm", "MLP": "mlp", "GBT": "gbt"}
TRANSFORMERS = ("time_transformer", "sensor_transformer")
MATCHED_LSTM = {"A": "LM", "D": "LS", "SA": "LM", "SD": "LS"}  # section 18.2: matched parameter counts


def load(out):
    main = pd.read_csv(os.path.join(out, "test_metrics.csv"))
    main = main[(main.condition == "main") & (main.arm == "alone")].assign(window=30)
    ref = pd.read_csv(os.path.join(out, "test_metrics_reference.csv")).assign(window=30)
    fam = pd.read_csv(os.path.join(out, "test_metrics_families.csv"))
    cols = ["dataset", "model", "window", "seed", "val_rmse", "rmse", "score"]
    df = pd.concat([main[cols], ref[cols], fam[cols]], ignore_index=True)
    df["family"] = df.model.map(FAMILY)
    assert df.family.notna().all()
    assert not df.duplicated(["dataset", "model", "window", "seed"]).any(), "a configuration appears twice"
    return df


def params_of(out):
    """Parameter counts per (model, window) from the result files themselves."""
    p = {}
    fam = pd.read_csv(os.path.join(out, "test_metrics_families.csv"))
    for (m, w), g in fam.groupby(["model", "window"]):
        p[(m, int(w))] = float(g.params.median())
    ref = pd.read_csv(os.path.join(out, "test_metrics_reference.csv"))
    for m, g in ref.groupby("model"):
        p[(m, 30)] = float(g.params.median())
    for m, n in {"T": 103489, "A": 18625, "B": 5217, "C": 2993, "D": 985}.items():  # protocol section 4.2
        p[(m, 30)] = n
    return p


def configuration_table(df, params, costs):
    t = df.groupby(["dataset", "family", "model", "window"]).agg(
        val_rmse=("val_rmse", "mean"), val_sd=("val_rmse", "std"), rmse=("rmse", "mean"), rmse_sd=("rmse", "std"),
        score=("score", "mean"), score_sd=("score", "std"), n_seeds=("seed", "nunique")).reset_index()
    t["params"] = [params.get((m, int(w))) for m, w in zip(t.model, t.window)]
    def key(ds, m, w):  # GBT timings are per subset (the trained trees differ); networks are not
        return "GBT_%s_w%d" % (ds, w) if m == "GBT" else "%s_w%d" % (m, w)
    for col in ("flops", "inference_ms", "inference_ms_q1", "inference_ms_q3"):
        t[col] = [costs.get(key(ds, m, w), {}).get(col) for ds, m, w in zip(t.dataset, t.model, t.window)]
    return t.sort_values(["dataset", "family", "val_rmse"])


def representative(t, ds, fams):
    """Lowest mean validation RMSE among the given families; ties to the smaller model (section 18.4, item 1)."""
    g = t[(t.dataset == ds) & t.family.isin(fams)].copy()
    g["_v"] = g.val_rmse.round(6)
    return g.sort_values(["_v", "params"]).iloc[0]


def paired(df, ds, a, b):
    """Per-seed test RMSE of configuration a minus b; a and b are (model, window)."""
    def s(c):
        g = df[(df.dataset == ds) & (df.model == c[0]) & (df.window == c[1])].set_index("seed").rmse
        assert len(g) == 10, (ds, c, len(g))
        return g
    d = (s(a) - s(b)).dropna()
    assert len(d) == 10
    return d.values


def wording(mean, lo, hi, better_if_negative, worse_if_positive):
    if mean <= -MARGIN and hi < 0:
        return better_if_negative
    if mean >= MARGIN and lo > 0:
        return worse_if_positive
    return "no detectable difference"


def test_row(kind, ds, label, d, words):
    lo, hi = bootstrap_ci(d)
    return {"test": kind, "dataset": ds, "comparison": label, "mean": float(d.mean()), "ci_lo": lo, "ci_hi": hi,
            "seeds_negative": int((d < 0).sum()), "n": len(d), "verdict": wording(d.mean(), lo, hi, *words)}


def tests(df, t):
    rows = []
    for ds in sorted(df.dataset.unique()):
        # primary (item 2): best Transformer vs best non-Transformer, each chosen on validation
        tr = representative(t, ds, TRANSFORMERS)
        nt = representative(t, ds, ("lstm", "mlp", "gbt"))
        a, b = (tr.model, int(tr.window)), (nt.model, int(nt.window))
        rows.append(test_row("primary", ds, "%s@%d - %s@%d" % (a + b), paired(df, ds, a, b),
                             ("a Transformer is the more accurate choice",
                              "a non-Transformer model is the more accurate choice")))
        # family representatives, reported for every family
        for fam in ("time_transformer", "sensor_transformer", "lstm", "mlp", "gbt"):
            r = representative(t, ds, (fam,))
            rows.append({"test": "representative", "dataset": ds, "comparison": "%s: %s@%d" % (fam, r.model, r.window),
                         "mean": r.rmse, "ci_lo": None, "ci_hi": None, "seeds_negative": None, "n": r.n_seeds,
                         "verdict": "val %.3f" % r.val_rmse})
        # C1: sensor vs time attention, same size and window
        for s, m, w in (("ST", "T", 30), ("SA", "A", 30), ("SD", "D", 30), ("SA", "A", 60), ("SD", "D", 60)):
            rows.append(test_row("C1", ds, "%s@%d - %s@%d" % (s, w, m, w), paired(df, ds, (s, w), (m, w)),
                                 ("sensor attention is more accurate", "time attention is more accurate")))
        # C2: window 60 minus 30, per configuration
        for m in ("A", "D", "SA", "SD", "LM", "LS", "MLP", "GBT"):
            rows.append(test_row("C2", ds, "%s@60 - %s@30" % (m, m), paired(df, ds, (m, 60), (m, 30)),
                                 ("window 60 is more accurate", "window 30 is more accurate")))
        # C2, difference of differences: does a Transformer gain more from 60 than its matched LSTM?
        for m, lstm in MATCHED_LSTM.items():
            d = paired(df, ds, (m, 60), (m, 30)) - paired(df, ds, (lstm, 60), (lstm, 30))
            rows.append(test_row("C2-dd", ds, "(%s@60-%s@30) - (%s@60-%s@30)" % (m, m, lstm, lstm), d,
                                 ("the Transformer gains more from window 60", "the LSTM gains more from window 60")))
    return pd.DataFrame(rows)


C2_WORDS = ("window 60 is more accurate", "window 30 is more accurate")


def padding_tests(out):
    """Section 18.4 item 6: C2 on (a) validation windows ending at cycle >= 60 and (b) test engines with >= 60
    cycles (only configurations whose both windows are new). Returns an empty frame for a missing input."""
    rows = []
    vpath = os.path.join(out, "families_padding_validation.csv")
    if os.path.exists(vpath):
        v = pd.read_csv(vpath)
        for ds in sorted(v.dataset.unique()):
            for m in sorted(v.model.unique()):
                g = v[(v.dataset == ds) & (v.model == m)].pivot(index="seed", columns="window", values="val_rmse_t60")
                assert len(g) == 10 and g.notna().all().all()
                rows.append(test_row("C2-pad-val", ds, "%s@60 - %s@30 (validation, t >= 60)" % (m, m),
                                     (g[60] - g[30]).values, C2_WORDS))
    tpath = os.path.join(out, "test_predictions_families.csv")
    if os.path.exists(tpath):
        e = pd.read_csv(tpath)
        e = e[e.cycles >= 60]
        for ds in sorted(e.dataset.unique()):
            for m in ("SA", "SD", "LM", "LS"):
                g = e[(e.dataset == ds) & (e.model == m)]
                r = np.sqrt(((g.pred - g.truth) ** 2).groupby([g.seed, g.window]).mean()).unstack("window")
                assert len(r) == 10 and r.notna().all().all()
                n_eng = g.unit.nunique()
                rows.append(test_row("C2-pad-test", ds, "%s@60 - %s@30 (test engines >= 60 cycles, n=%d)" % (
                    m, m, n_eng), (r[60] - r[30]).values, C2_WORDS))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    df = load(args.out)
    costs = {}
    cpath = os.path.join(args.out, "costs_families.json")
    if os.path.exists(cpath):
        with open(cpath) as f:
            costs = json.load(f)["models"]
    t = configuration_table(df, params_of(args.out), costs)
    tt = pd.concat([tests(df, t), padding_tests(args.out)], ignore_index=True)
    t.to_csv(os.path.join(args.out, "families_table.csv"), index=False)
    tt.to_csv(os.path.join(args.out, "families_tests.csv"), index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.max_rows", 500):
        text = "Section 18 configurations (sorted by validation RMSE within family)\n%s\n\nTests\n%s\n" % (
            t.round(3).to_string(index=False), tt.round(3).to_string(index=False))
    with open(os.path.join(args.out, "families_report.txt"), "w") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    main()
