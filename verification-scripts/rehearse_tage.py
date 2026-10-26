"""Rehearsal of section 22 on CPU with the 1-epoch budget, from a copy of the section 21 rehearsal folder;
run -> restart runs nothing new -> report. Never touches results/."""
import glob, io, os, shutil, sys
from contextlib import redirect_stdout
sys.path.insert(0, r"C:\Users\YASH\OneDrive\Desktop\rul-kd\code")
from rulkd import teacher_age as ta, teacher_search as ts  # noqa: E402

SRC, OUT = sys.argv[1], sys.argv[2]
if not os.path.exists(OUT):
    shutil.copytree(SRC, OUT, ignore=shutil.ignore_patterns("teacher_*", "age_control_*"))
ts.MAX_EPOCHS, ts.PATIENCE = 1, 1
before = {os.path.basename(p)[:-5] for p in glob.glob(os.path.join(SRC, "FD00*.json"))}
sys.argv = ["teacher_age", "--out", OUT]
ta.main()
meta = ta.ac.load_frozen(OUT)
now = {os.path.basename(p)[:-5] for p in glob.glob(os.path.join(OUT, "FD00*.json"))}
planned = {ts._name(**c) for c in ta.t_cfgs(meta)}
print("new runs", len(now - before), "| new == planned T age runs:", now - before == planned)
buf = io.StringIO()
with redirect_stdout(buf):
    ta.main()
print("restart:", [l for l in buf.getvalue().splitlines() if l.startswith("done:")])
