"""Rehearsal of section 23 on CPU with a 1-epoch budget, in an empty folder; run -> plan check -> restart runs
nothing new -> report. Resumes if interrupted. Never touches results/."""
import glob, io, os, sys
from contextlib import redirect_stdout
sys.path.insert(0, r"C:\Users\YASH\OneDrive\Desktop\rul-kd\code")
from rulkd import fd003, teacher_search as ts  # noqa: E402

OUT = sys.argv[1]
ts.MAX_EPOCHS, ts.PATIENCE = 1, 1
sys.argv = ["fd003", "--out", OUT]
fd003.main()
now = {os.path.basename(p)[:-5] for p in glob.glob(os.path.join(OUT, "FD00*.json"))}
plan = fd003.plan_names(fd003.load_search(OUT), fd003.load_extend(OUT))
print("runs on disk", len(now), "| planned", len(plan), "| equal:", now == plan)
buf = io.StringIO()
with redirect_stdout(buf):
    fd003.main()
print("restart:", [l for l in buf.getvalue().splitlines() if l.startswith("done:")])
