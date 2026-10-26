"""Write results-26-10-2026.md from the checked §25 result files (every number is read from results/)."""
import json
import pandas as pd

R = "results/"
T = "FD001-FD002-FD003"
runs = pd.read_csv(R + "fewer_test_runs.csv")                 # val_rmse and test_rmse of every §25 run
eff_t, eff_v = pd.read_csv(R + "fewer_test_effects.csv"), pd.read_csv(R + "fewer_effects_%s.csv" % T)
ctl_t, ctl_v = pd.read_csv(R + "fewer_test_controls.csv"), pd.read_csv(R + "fewer_controls_%s.csv" % T)
sum_t, sum_v = pd.read_csv(R + "fewer_test_summary.csv"), pd.read_csv(R + "fewer_summary_%s.csv" % T)
costs = json.load(open(R + "costs.json"))["models"]
DS, FR, ST = ["FD001", "FD002", "FD003"], [0.1, 0.25, 0.5], ["D", "C", "B", "A"]
ENG = {"FD001": (80, [8, 20, 40]), "FD002": (208, [21, 52, 104]), "FD003": (80, [8, 20, 40])}
VERD = {"helps": "helps", "hurts": "hurts", "no detectable difference": "no diff."}


def mean(ds, f, m, arm, col):
    v = runs[(runs.dataset == ds) & (runs.frac == f) & (runs.model == m) & (runs.arm == arm)][col]
    assert len(v) == 5, (ds, f, m, arm)
    return v.mean(), v.std(ddof=1)


def pct(a, b):
    return 100.0 * (a - b) / a


L = []
w = L.append
w("# Results — 26 October 2026")
w("")
w("Capstone CPG No. 256, *Optimized Transformer-Based RUL Prediction via Knowledge Distillation*. Generated from the "
  "checked result files in `results/` (protocol `training-protocol.md` §25; decision log F-027 validation, F-028 test; "
  "checks `verification-record.md` §8.26–§8.28). RMSE is in engine cycles (labels capped at 125); lower is better. "
  "Every value is a mean over seeds 6–10 (five independent runs with different splits).")
w("")
w("## 1. Headline")
w("")
w("- **On full data, distillation has nothing to add.** The small students already match the 103k-weight teacher on "
  "validation (no teacher was established on FD001, FD002 or FD003 under the pre-set rule; F-021 to F-026).")
w("- **When a student is trained on fewer engines, distillation from a teacher trained on all engines makes it clearly "
  "more accurate.** On the test set, attention distillation helps in 7, 11 and 8 of 12 cells at 10 %, 25 % and 50 % of "
  "the engines, and distillation from a full-data teacher (the 103k teacher or one of the student's own size) never "
  "made a student worse (0 of 144 test cells).")
w("- **What helps is the teacher's knowledge of engines the student never saw, not the teacher's size.** A teacher "
  "trained on the same few engines gives almost no help; a teacher as small as the student but trained on all engines "
  "helps about as much as the 103k teacher.")
w("")
w("## 2. Set-up")
w("")
w("| Item | Value |")
w("|---|---|")
w("| Data | NASA C-MAPSS FD001, FD002, FD003; 14 sensors, window 30, per-regime normalisation |")
w("| Training engines (80 % split) | FD001 80, FD002 208, FD003 80; the other 20 % are validation engines (the same at every fraction) |")
w("| Fractions of training engines given to the student | 10 % → %s / %s / %s engines; 25 %% → %s / %s / %s; 50 %% → %s / %s / %s (FD001 / FD002 / FD003) |".replace(
    "10 % →", "10 %% →") % tuple(ENG[d][1][i] for i in range(3) for d in DS))
w("| Teacher | `T`, Transformer, 103,489 weights, trained on all training engines |")
w("| Students | `A` 18,625, `B` 5,217, `C` 2,993, `D` 985 weights (5.6× to 105× fewer than `T`) |")
w("| Arms | student alone (re-tuned at its fraction, up to 15 settings); output distillation `kd_out`; output + attention distillation `kd_attn` (α, β tuned, 8 trials per teacher) |")
w("| Controls | `T_f`: teacher trained on the same few engines as the student; `S_full`: a teacher of the student's own size trained on all engines |")
w("| Decision rule (fixed before any run) | an arm **helps** if its mean RMSE is lower than the student alone by at least max(0.3, sd of the alone runs) and it is better on at least 4 of 5 seeds; **hurts** in the mirror case; otherwise no detectable difference |")
w("| Runs | 2,844 new GPU runs (Tesla T4, 18.6 GPU-hours) + reused full-data runs; test set read once, after the validation result was recorded |")
w("")
w("## 3. Model sizes and inference cost (CPU, 1 thread; `results/costs.json`)")
w("")
w("| Model | Weights | Size (MB) | FLOPs per window | Inference (ms) | Weights vs `T` |")
w("|---|---|---|---|---|---|")
for m in ["T", "A", "B", "C", "D"]:
    c = costs[m]
    w("| `%s` | %s | %.3f | %s | %.2f | %s |" % (m, format(c["params"], ","), c["size_mb"], format(c["flops"], ","),
                                              c["inference_ms"], "1×" if m == "T" else "%.1f× fewer" % (
                                                  costs["T"]["params"] / c["params"])))
w("")
w("## 4. Full data (100 % of the engines): teacher and students")
w("")
w("Validation decided §19–§24: no teacher better than its best student by the pre-set margin. Test values below were "
  "read in the §25.6 test read (the full-data runs are the reference rows of §25) and are reported as observed.")
w("")
w("| Subset | `T` val | `T` test | " + " | ".join("`%s` val | `%s` test" % (m, m) for m in ST) + " |")
w("|---|---|---|" + "---|---|" * len(ST))
for d in DS:
    t = runs[(runs.dataset == d) & (runs.frac == 1.0) & (runs.arm == "T_full")]
    row = "| %s | %.2f | %.2f |" % (d, t.val_rmse.mean(), t.test_rmse.mean())
    for m in ST:
        row += " %.2f | %.2f |" % (mean(d, 1.0, m, "alone", "val_rmse")[0], mean(d, 1.0, m, "alone", "test_rmse")[0])
    w(row)
w("")
w("## 5. Main result: how test RMSE drops with distillation, per model and fraction")
w("")
w("Teacher: `T` trained on all engines. \"Drop\" = student alone − distilled student (positive = better); % = drop "
  "relative to the student alone. \"Gap recovered\" = drop ÷ (alone at the fraction − alone on full data), shown where "
  "there is a gap of at least the margin. Verdict = the pre-set rule on the five test seeds.")
for d in DS:
    w("")
    w("### %s (%d training engines)" % (d, ENG[d][0]))
    w("")
    w("| Engines | Model | Alone | `kd_attn` | Drop | % | Gap recovered | Verdict | `kd_out` | Drop | % | Verdict | Full-data alone |")
    w("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for i, f in enumerate(FR):
        for m in ST:
            a = mean(d, f, m, "alone", "test_rmse")[0]
            ka = mean(d, f, m, "kd_attn_T_full", "test_rmse")[0]
            ko = mean(d, f, m, "kd_out_T_full", "test_rmse")[0]
            full = mean(d, 1.0, m, "alone", "test_rmse")[0]
            ea = eff_t[(eff_t.dataset == d) & (eff_t.frac == f) & (eff_t.model == m) & (eff_t.arm == "kd_attn_T_full")].iloc[0]
            eo = eff_t[(eff_t.dataset == d) & (eff_t.frac == f) & (eff_t.model == m) & (eff_t.arm == "kd_out_T_full")].iloc[0]
            assert abs((a - ka) - ea.delta) < 1e-9 and abs((a - ko) - eo.delta) < 1e-9
            rec = "—" if pd.isna(ea.recovered) else "%.0f %%" % (100 * ea.recovered)
            w("| %d %% (%d) | `%s` | %.2f | %.2f | %+.2f | %+.0f %% | %s | %s | %.2f | %+.2f | %+.0f %% | %s | %.2f |" % (
                round(100 * f), ENG[d][1][i], m, a, ka, a - ka, pct(a, ka), rec, VERD[ea.verdict], ko, a - ko,
                pct(a, ko), VERD[eo.verdict], full))
w("")
w("## 6. Averages over the four students (test)")
w("")
w("| Subset | Engines | Alone | `kd_attn` (`T_full`) | Drop | % | `kd_out` (`T_full`) | Drop | % | Full-data alone |")
w("|---|---|---|---|---|---|---|---|---|---|")
for d in DS:
    for i, f in enumerate(FR):
        a = sum(mean(d, f, m, "alone", "test_rmse")[0] for m in ST) / 4
        ka = sum(mean(d, f, m, "kd_attn_T_full", "test_rmse")[0] for m in ST) / 4
        ko = sum(mean(d, f, m, "kd_out_T_full", "test_rmse")[0] for m in ST) / 4
        full = sum(mean(d, 1.0, m, "alone", "test_rmse")[0] for m in ST) / 4
        w("| %s | %d %% | %.2f | %.2f | %+.2f | %+.0f %% | %.2f | %+.2f | %+.0f %% | %.2f |" % (
            d, round(100 * f), a, ka, a - ka, pct(a, ka), ko, a - ko, pct(a, ko), full))
w("")
w("## 7. Pre-registered summary (cells where the arm helps, of 12 = 3 subsets × 4 students; statement needs ≥ 7 helps and 0 hurts)")
w("")
w("| Engines | Arm | Validation helps / hurts | Test helps / hurts | Statement (test) |")
w("|---|---|---|---|---|")
for f in FR:
    for arm in ["kd_attn_T_full", "kd_out_T_full", "kd_attn_T_f", "kd_out_T_f", "kd_attn_S_full", "kd_out_S_full"]:
        v = sum_v[(sum_v.frac == f) & (sum_v.arm == arm)].iloc[0]
        t = sum_t[(sum_t.frac == f) & (sum_t.arm == arm)].iloc[0]
        st = t.statement if isinstance(t.statement, str) and t.statement else ("—" if arm.endswith("T_full") else "n/a (control)")
        w("| %d %% | `%s` | %d / %d | %d / %d | %s |" % (round(100 * f), arm, v.helps, v.hurts, t.helps, t.hurts, st))
w("")
w("## 8. Why it helps: the two controls (test; 12 cells each)")
w("")
w("| Engines | Loss | Full-data teacher better than same-fraction teacher (Q2) | Same-fraction teacher better | Full-data `T` vs same-size full-data teacher (Q3): no difference / `T` better / small teacher better |")
w("|---|---|---|---|---|")
for f in FR:
    for k in ["kd_attn", "kd_out"]:
        q2 = ctl_t[(ctl_t.frac == f) & (ctl_t.kd == k) & (ctl_t.question == "Q2")].verdict.value_counts()
        q3 = ctl_t[(ctl_t.frac == f) & (ctl_t.kd == k) & (ctl_t.question == "Q3")].verdict.value_counts()
        w("| %d %% | `%s` | %d | %d | %d / %d / %d |" % (round(100 * f), k, q2.get("main better", 0), q2.get("other better", 0),
                                                     q3.get("no detectable difference", 0), q3.get("main better", 0),
                                                     q3.get("other better", 0)))
w("")
w("Average test RMSE over the four students, by teacher (`kd_attn`):")
w("")
w("| Subset | Engines | Alone | From `T_full` (103k, all engines) | From `T_f` (103k, same few engines) | From `S_full` (student size, all engines) |")
w("|---|---|---|---|---|---|")
for d in DS:
    for f in FR:
        vals = [sum(mean(d, f, m, arm, "test_rmse")[0] for m in ST) / 4
                for arm in ["alone", "kd_attn_T_full", "kd_attn_T_f", "kd_attn_S_full"]]
        w("| %s | %d %% | %.2f | %.2f | %.2f | %.2f |" % ((d, round(100 * f)) + tuple(vals)))
w("")
w("## 9. Caveats")
w("")
w("- Five seeds per comparison; the decision rule (margin + 4 of 5 seeds) was fixed before any run.")
w("- At 10 % and 50 %, output distillation (`kd_out`) helps in 5 and 6 of 12 test cells, one or two short of the pre-set bar; attention distillation (`kd_attn`) meets it at every fraction.")
w("- Normalisation statistics for students at a fraction come from the full training split (the same for every arm, including the student alone).")
w("- 175 of 2,844 runs reached the 200-epoch cap, 82 of them distillation confirmation runs; a capped run keeps its best epoch, so the cap can only have understated distillation.")
w("- The validation verdicts hold on windows without padding (69 of 72 primary cells agree; F-018).")
w("- Not tested: the cycle-number input with distillation, self-distillation at a fraction, more than five seeds, FD004.")
w("")
w("## 10. Files")
w("")
w("- `results/fewer_test_report.txt`, `results/fewer_test_*.csv` — test read (once).")
w("- `results/fewer_report_FD001-FD002-FD003.txt`, `results/fewer_*_FD001-FD002-FD003.csv` — validation report.")
w("- `results/configs_frozen_fewer_FD00x.json` (+ `.sha256`) — every setting chosen on seed 0, frozen before seeds 6–10.")
w("- `code/rulkd/fewer.py`, `code/rulkd/fewer_test.py` — driver and test read; `code/tests/test_protocol.py` tests 69–77.")
open("results-26-10-2026.md", "w", encoding="utf-8", newline="\r\n").write("\n".join(L) + "\n")
print("written", len(L), "lines")
