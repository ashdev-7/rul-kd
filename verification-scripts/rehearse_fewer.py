"""Rehearsal of section 25 on CPU, 1 epoch, reduced plan (fractions 0.1 0.25, students D B), on a merge of the
1-epoch section 20 and 23 rehearsal folders; one call per subset, then a combined report, plan check, restart."""
import glob, io, os, sys
from contextlib import redirect_stdout
sys.path.insert(0, r"C:\Users\YASH\OneDrive\Desktop\rul-kd\code")
from rulkd import fewer, teacher_search as ts  # noqa: E402

OUT, BASE = sys.argv[1], sys.argv[2:]
ts.MAX_EPOCHS, ts.PATIENCE = 1, 1
fewer.FRACTIONS, fewer.STUDENTS = [0.1, 0.25], ["D", "B"]
base = {os.path.basename(p)[:-5] for b in BASE for p in glob.glob(os.path.join(b, "FD00*.json"))}
for ds in ("FD001", "FD003"):
    sys.argv = ["fewer", "--out", OUT, "--datasets", ds]
    fewer.main()
fewer.report(OUT, ["FD001", "FD003"])
full = fewer.full_settings(OUT)
plan = set().union(*[fewer.plan_names(full, fewer.load_frozen(OUT, ds, full), ds) for ds in ("FD001", "FD003")])
now = {os.path.basename(p)[:-5] for p in glob.glob(os.path.join(OUT, "FD00*.json"))}
print("new runs", len(now - base), "| planned", len(plan), "| equal:", now - base == plan)
buf = io.StringIO()
with redirect_stdout(buf):
    sys.argv = ["fewer", "--out", OUT, "--datasets", "FD001", "FD003"]
    fewer.main()
print("restart:", [l for l in buf.getvalue().splitlines() if l.startswith("done:")])
