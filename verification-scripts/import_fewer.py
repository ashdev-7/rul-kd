"""Import one checked section 25 download into results/ (never overwrites), then rebuild that subset's report
locally and compare it with Kaggle's.
    python -P import_fewer.py DL LOCAL DATASET SCRATCH"""
import os, shutil, sys
DL, LOCAL, DS, SCRATCH = sys.argv[1:5]
sys.path.insert(0, os.path.join(os.path.dirname(LOCAL), "code"))
R = os.path.join(DL, "results")
files = sorted(os.listdir(R))
new = [f for f in files if not os.path.exists(os.path.join(LOCAL, f))]
clash = [f for f in files if f not in new and open(os.path.join(R, f), "rb").read() !=
         open(os.path.join(LOCAL, f), "rb").read()]
print("files", len(files), "| new", len(new), "| differing existing (kept local):", clash)
keep = os.path.join(SCRATCH, "kaggle_fewer_%s" % DS)
os.makedirs(keep, exist_ok=True)
for f in new:
    if f.startswith("fewer_"):
        shutil.copy2(os.path.join(R, f), keep)          # Kaggle's own report, for the comparison below
    shutil.copy2(os.path.join(R, f), os.path.join(LOCAL, f))
log = [f for f in os.listdir(DL) if f.endswith(".log")]
assert len(log) == 1
shutil.copy2(os.path.join(DL, log[0]), os.path.join(LOCAL, "fewer_%s_kaggle_log.json" % DS))
print("copied", len(new), "+ log")
from rulkd import fewer  # noqa: E402
import contextlib, io  # noqa: E402
with contextlib.redirect_stdout(io.StringIO()):
    fewer.report(LOCAL, [DS])
for f in sorted(os.listdir(keep)):
    a = open(os.path.join(LOCAL, f), "rb").read().replace(b"\r\n", b"\n")
    b = open(os.path.join(keep, f), "rb").read().replace(b"\r\n", b"\n")
    print(f, "local rebuild equals Kaggle" if a == b else "DIFFERENT")
