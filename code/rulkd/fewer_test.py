"""Section 25.6: the single test read of Amendment I. Run once, after the validation report is recorded in the
decision log; never part of a training run.

    python -m rulkd.fewer_test --out results --confirm-validation-recorded

Scores every run of fewer_runs_FD001-FD002-FD003.csv on the last window of every test engine (data.prepare_test
of the run's seed, as section 9), applies the section 25.5 rules to test RMSE, and writes fewer_test_runs.csv,
fewer_test_effects.csv, fewer_test_controls.csv, fewer_test_summary.csv and fewer_test_report.txt.
"""
import argparse
import os

import numpy as np
import pandas as pd
import torch

from . import data, fewer, train

TAG = "-".join(fewer.DATASETS)


def score(out, runs, data_dir):
    cache, rmse = {}, []
    for r in runs.itertuples():
        key = (r.dataset, r.seed)
        if key not in cache:
            cache[key] = data.prepare_test(data_dir, r.dataset, r.seed)
        x, y = cache[key]
        net, res = train.load_run(out, r.name)
        assert res["cfg"]["dataset"] == r.dataset and res["cfg"]["seed"] == r.seed
        with torch.no_grad():
            p = (net(torch.from_numpy(x)) * data.CAP).clamp(0, data.CAP).numpy()
        rmse.append(float(np.sqrt(np.mean((p - y) ** 2))))
    return runs.assign(test_rmse=rmse)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    ap.add_argument("--data", default=None)
    ap.add_argument("--confirm-validation-recorded", action="store_true", required=True,
                    help="section 25.6: the validation report is recorded in the decision log")
    args = ap.parse_args()
    out_csv = os.path.join(args.out, "fewer_test_runs.csv")
    assert not os.path.exists(out_csv), "section 25.6: the test set is read once; %s exists" % out_csv
    runs = pd.read_csv(os.path.join(args.out, "fewer_runs_%s.csv" % TAG))
    runs = score(args.out, runs, args.data or data.default_data_dir())
    eff, ctl, summary = fewer.decisions(runs, "test_rmse")
    runs.to_csv(out_csv, index=False)
    eff.to_csv(os.path.join(args.out, "fewer_test_effects.csv"), index=False)
    ctl.to_csv(os.path.join(args.out, "fewer_test_controls.csv"), index=False)
    summary.to_csv(os.path.join(args.out, "fewer_test_summary.csv"), index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 40, "display.max_rows", 2000):
        text = ("Section 25.6 (test, read once), seeds %s\n\nSummary\n%s\n\nEffects\n%s\n\nControls\n%s\n\n"
                "Mean test RMSE\n%s\n") % (
            fewer.SEEDS, summary.to_string(index=False), eff.round(3).to_string(index=False),
            ctl.round(3).to_string(index=False),
            runs.groupby(["dataset", "frac", "model", "arm"], sort=False).test_rmse.agg(["mean", "std"]).round(3)
            .to_string())
    with open(os.path.join(args.out, "fewer_test_report.txt"), "w") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    main()
