"""Rehearsal of section 21 with the 1-epoch budget of the section 20 rehearsal, on CPU. Starts from a copy of that
folder; checks run -> restart runs nothing new -> report. Resumes if interrupted. Never touches results/."""
import glob, io, os, shutil, sys
from contextlib import redirect_stdout
sys.path.insert(0, r"C:\Users\YASH\OneDrive\Desktop\rul-kd\code")
from rulkd import age_control as ac, teacher_search as ts  # noqa: E402

SRC, OUT = sys.argv[1], sys.argv[2]
if not os.path.exists(OUT):
    shutil.copytree(SRC, OUT, ignore=shutil.ignore_patterns("teacher_*", "age_control_*"))
ts.MAX_EPOCHS, ts.PATIENCE = 1, 1
before = {os.path.basename(p)[:-5] for p in glob.glob(os.path.join(SRC, "FD00*.json"))}
sys.argv = ["age_control", "--out", OUT]
ac.main()
meta = ac.load_frozen(OUT)
now = {os.path.basename(p)[:-5] for p in glob.glob(os.path.join(OUT, "FD00*.json"))}
planned = {ts._name(**c) for c in ac.cfgs(meta, True)}
print("new runs", len(now - before), "| new == planned age runs:", now - before == planned)
buf = io.StringIO()
with redirect_stdout(buf):
    ac.main()
print("restart:", [l for l in buf.getvalue().splitlines() if l.startswith("done:")])
