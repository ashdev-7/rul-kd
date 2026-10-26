"""Rehearsal of section 24 on CPU with a 1-epoch budget, on a copy of the 1-epoch section 23 rehearsal; run ->
plan check -> restart runs nothing new -> report. Resumes if interrupted. Never touches results/."""
import glob, io, os, sys
from contextlib import redirect_stdout
sys.path.insert(0, r"C:\Users\YASH\OneDrive\Desktop\rul-kd\code")
from rulkd import fd003, fd003_lr, teacher_search as ts  # noqa: E402

OUT = sys.argv[1]
ts.MAX_EPOCHS, ts.PATIENCE = 1, 1
before = {os.path.basename(p)[:-5] for p in glob.glob(os.path.join("rehearsal_fd003", "FD00*.json"))}
sys.argv = ["fd003_lr", "--out", OUT]
fd003_lr.main()
now = {os.path.basename(p)[:-5] for p in glob.glob(os.path.join(OUT, "FD00*.json"))}
plan = fd003_lr.plan_names(fd003_lr.load_lr(OUT, fd003.load_extend(OUT)))
print("new runs", len(now - before), "| planned", len(plan), "| equal:", now - before == plan, "| overlap with section 23:",
      len(plan & before))
buf = io.StringIO()
with redirect_stdout(buf):
    fd003_lr.main()
print("restart:", [l for l in buf.getvalue().splitlines() if l.startswith("done:")])
