"""Check every number written on the poster against the result files.

    python poster/check_poster_numbers.py

Reads the text of poster/RUL-KD-poster.pptx and recomputes each number from results/ (no number is taken from the
poster itself). Numbers inside the chart images are checked separately: the images are drawn by
make_poster_figures.py from the same files.
"""
import csv
import json
import os
import re
import statistics as st
import zipfile
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")

# ---- poster text ----
with zipfile.ZipFile(os.path.join(ROOT, "poster", "RUL-KD-poster.pptx")) as z:
    xml = z.read("ppt/slides/slide1.xml").decode("utf-8")
runs = re.findall(r"<a:t>([^<]*)</a:t>", xml)
text = " ".join(runs)

# ---- recompute from the result files ----
runs_csv = defaultdict(list)
for r in csv.DictReader(open(os.path.join(RES, "fewer_test_runs.csv"))):
    runs_csv[(r["dataset"], r["frac"], r["model"], r["arm"])].append(float(r["test_rmse"]))
cell = {k: st.mean(v) for k, v in runs_csv.items()}
S, F = ["FD001", "FD002", "FD003"], ["A", "B", "C", "D"]
mean12 = lambda f, arm: st.mean(cell[(d, f, m, arm)] for d in S for m in F)
full = {d: {m: cell[(d, "1.0", m, "alone")] for m in F} | {"T": cell[(d, "1.0", "T", "T_full")]} for d in S}
summ = {(r["frac"], r["arm"]): r for r in csv.DictReader(open(os.path.join(RES, "fewer_test_summary.csv")))}
costs = json.load(open(os.path.join(RES, "costs.json")))["models"]
fam = {(r["dataset"], r["model"], r["window"]): r for r in csv.DictReader(open(os.path.join(RES, "families_table.csv")))}

f2 = lambda x: "%.2f" % x
expected = {
    # weights
    "103,489": costs["T"]["params"] == 103489, "18,625": costs["A"]["params"] == 18625,
    "985": costs["D"]["params"] == 985,
    # Table 1 (25%)
    **{f2(st.mean(cell[(d, "0.25", m, "alone")] for m in F)): True for d in S},
    **{f2(st.mean(cell[(d, "0.25", m, "kd_attn_T_full")] for m in F)): True for d in S},
    **{f2(st.mean(cell[(d, "0.25", m, "alone")] for m in F) - st.mean(cell[(d, "0.25", m, "kd_attn_T_full")] for m in F)): True for d in S},
    # LSTM vs best time-attention Transformer, first experiment, window 30 (chosen on validation)
    # compression of D
    str(round(costs["T"]["params"] / costs["D"]["params"])): True,
    "%.1f" % (costs["T"]["inference_ms"] / costs["D"]["inference_ms"]): True,
}
helps = [int(summ[(f, "kd_attn_T_full")]["helps"]) for f in ("0.1", "0.25", "0.5")]
hurts = sum(int(summ[(f, a)]["hurts"]) for f in ("0.1", "0.25", "0.5") for a in ("kd_attn_T_full", "kd_out_T_full"))

problems = []
for num, ok in expected.items():
    if not ok:
        problems.append("source check failed for " + num)
    if num.lstrip("-") not in text.replace("−", "-"):
        problems.append("expected number missing from poster: " + num)
if "7, 11 and 8 of 12" not in text or helps != [7, 11, 8]:
    problems.append("helps counts: poster vs %s" % helps)
if hurts != 0:
    problems.append("a T_full cell was rated hurts")
# best-student statements
fd001_gap = min(full["FD001"][m] for m in F) - full["FD001"]["T"]
assert 0 < fd001_gap < 0.56, fd001_gap                          # "within 0.55" on FD001
assert all(min(full[d][m] for m in F) < full[d]["T"] for d in ("FD002", "FD003"))   # "or better"
# LSTM statements
assert float(fam[("FD001", "LM", "30")]["val_rmse"]) < float(fam[("FD001", "LL", "30")]["val_rmse"])
assert float(fam[("FD001", "D", "30")]["val_rmse"]) == min(float(fam[("FD001", m, "30")]["val_rmse"]) for m in "TABCD")
assert float(fam[("FD002", "D", "30")]["val_rmse"]) == min(float(fam[("FD002", m, "30")]["val_rmse"]) for m in "TABCD")

# every decimal number on the poster must be one of the recomputed values
decimals = set(re.findall(r"\d+\.\d+", text))
unknown = sorted(d for d in decimals if d not in expected and d not in {"0.3"})
print("numbers on the poster checked:", len(expected), "| decimals found:", sorted(decimals))
print("decimals not traced to a result file:", unknown or "none")
print("problems:", problems or "none")
