"""Rehearsal of section 19 end to end with throwaway budgets (1 epoch, patience 1) on CPU.

Checks: tune -> freeze -> confirmation -> restart runs nothing new -> report applies the rule. Uses copies of the
section 7 seed 1-5 runs (JSON only) so teacher_report can read them. Never touches results/.
"""
import io
import json
import os
import shutil
import sys
from contextlib import redirect_stdout

sys.path.insert(0, r"C:\Users\YASH\OneDrive\Desktop\rul-kd\code")
from rulkd import grid, teacher_report, teacher_search as ts, train  # noqa: E402

OUT = sys.argv[1]
RESULTS = r"C:\Users\YASH\OneDrive\Desktop\rul-kd\results"
os.makedirs(OUT, exist_ok=True)                         # resume: finished runs are skipped by name
ts.MAX_EPOCHS, ts.PATIENCE = 1, 1                       # throwaway budget for the rehearsal only

# section 7 runs that the report compares against (seeds 1-5, every model), copied as JSON
with open(os.path.join(RESULTS, grid.FROZEN)) as f:
    main_meta = json.load(f)
shutil.copy(os.path.join(RESULTS, grid.FROZEN), OUT)
for ds in ts.DATASETS:
    for m in ts.MODELS:
        for s in ts.SEEDS:
            n = teacher_report.section7_name(main_meta, ds, m, s)
            shutil.copy(os.path.join(RESULTS, n + ".json"), OUT)

sys.argv = ["teacher_search", "--out", OUT]
ts.main()
meta = ts.load_frozen(OUT)
names = ts.plan_names(meta["settings"])
on_disk = {f[:-5] for f in os.listdir(OUT) if f.endswith(".json") and "_alone_s" in f}
section7 = {teacher_report.section7_name(main_meta, ds, m, s) for ds in ts.DATASETS for m in ts.MODELS
            for s in ts.SEEDS}
print("planned", len(names), "| new on disk", len(on_disk - section7), "| missing", len(names - on_disk),
      "| unplanned", len((on_disk - section7) - names))
for n in sorted(on_disk - section7)[:3]:
    with open(os.path.join(OUT, n + ".json")) as f:
        c = json.load(f)["cfg"]
    print(n, {k: c[k] for k in ("max_epochs", "patience", "lr", "dropout", "wd", "noise")})

buf = io.StringIO()
with redirect_stdout(buf):
    ts.main()                                           # restart: every run exists
print("restart:", buf.getvalue().strip().splitlines()[-1])

sys.argv = ["teacher_report", "--out", OUT]
with redirect_stdout(io.StringIO()):
    teacher_report.main()
with open(os.path.join(OUT, "teacher_search_report.txt")) as f:
    txt = f.read()
print(txt[txt.index("Decision"):txt.index("Teacher lead")])
