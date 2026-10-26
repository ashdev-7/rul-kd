"""Rehearsal of section 20 end to end with the 1-epoch budget of the section 19 rehearsal, on CPU.

Starts from a copy of the section 19 rehearsal folder (its frozen file and 1-epoch runs). Checks: extend -> freeze
-> confirmation -> restart runs nothing new -> report. Resumes if interrupted. Never touches results/.
"""
import glob
import io
import json
import os
import shutil
import sys
from contextlib import redirect_stdout

sys.path.insert(0, r"C:\Users\YASH\OneDrive\Desktop\rul-kd\code")
from rulkd import teacher_extend as te, teacher_extend_report as ter, teacher_search as ts  # noqa: E402

SRC, OUT = sys.argv[1], sys.argv[2]
if not os.path.exists(OUT):
    shutil.copytree(SRC, OUT, ignore=shutil.ignore_patterns("teacher_search_*"))
ts.MAX_EPOCHS, ts.PATIENCE = 1, 1                        # the section 19 rehearsal's budget
before = {os.path.basename(p) for p in glob.glob(os.path.join(SRC, "FD00*.json"))}

sys.argv = ["teacher_extend", "--out", OUT]
te.main()
meta = te.load_frozen(OUT)
start = ts.load_frozen(OUT)["settings"]
new = {os.path.basename(p) for p in glob.glob(os.path.join(OUT, "FD00*.json"))} - before
new = {n[:-5] for n in new}
steps = te.trial_names(meta)
conf = {ts._name(**c) for c in te.confirm_cfgs(meta)}
bound = 3 * sum(te.max_steps(start[d][m]) for d in ts.DATASETS for m in ts.MODELS)
print("new runs", len(new), "| new = ladder-step runs + confirmation:", new == set(steps) | conf,
      "| confirmation planned", len(conf), "missing", len(conf - new - before))
print("ladder steps", len(meta["trials"]), "| step runs", len(steps), "distinct", len(set(steps)),
      "| bound", bound, "| within bound:", len(steps) <= bound)
changed = sum(meta["settings"][d][m] != meta["start"][d][m] for d in ts.DATASETS for m in ts.MODELS)
print("models changed", changed, "| confirmation = 50 + 5 x changed:", len(conf) == 50 + 5 * changed)

buf = io.StringIO()
with redirect_stdout(buf):
    te.main()
print("restart:", buf.getvalue().strip().splitlines()[-1])

sys.argv = ["teacher_extend_report", "--out", OUT]
with redirect_stdout(io.StringIO()):
    ter.main()
with open(os.path.join(OUT, "teacher_extend_report.txt")) as f:
    txt = f.read()
print(txt[txt.index("Decision"):txt.index("Teacher lead")])
