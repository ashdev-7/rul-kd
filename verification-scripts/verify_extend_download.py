"""Checks of the section 20 Kaggle download against the local code (rulkd imported from the LOCAL code dir)."""
import collections, glob, json, os, sys
DL, CODE = sys.argv[1], sys.argv[2]
sys.path.insert(0, CODE)
from rulkd import teacher_extend as te, teacher_search as ts, train  # noqa
# sources
for p in sorted(glob.glob(os.path.join(DL, "rulkd", "*.py"))) + [os.path.join(DL, "tests", "test_protocol.py")]:
    rel = os.path.relpath(p, DL)
    a, b = open(p, "rb").read(), open(os.path.join(CODE, rel), "rb").read()
    st = "identical" if a == b else ("line endings only" if a.replace(b"\r\n", b"\n") == b.replace(b"\r\n", b"\n") else "DIFFERENT")
    print("source", rel, st)
R = os.path.join(DL, "results")
meta = te.load_frozen(R)
print("frozen sha ok; max_epochs", meta["max_epochs"], "patience", meta["patience"], "seeds", meta["seeds"])
print("start == section 19 frozen:", meta["start"] == ts.load_frozen(R)["settings"])
steps = te.trial_names(meta); conf = [ts._name(**c) for c in te.confirm_cfgs(meta)]
bound = 3 * sum(te.max_steps(meta["start"][d][m]) for d in ts.DATASETS for m in ts.MODELS)
print("ladder steps", len(meta["trials"]), "step runs", len(steps), "distinct", len(set(steps)), "bound", bound)
planned = set(steps) | set(conf)
local = {os.path.basename(p)[:-5] for p in glob.glob(os.path.join(sys.argv[3], "FD00*.json"))}
new = {os.path.basename(p)[:-5] for p in glob.glob(os.path.join(R, "FD00*.json"))} - local
print("confirmation", len(conf), "distinct", len(set(conf)), "| planned new", len(planned - local),
      "on disk new", len(new), "equal:", new == planned - local, "| planned already existing (section 19 seeds 0-2):", len(planned & local))
pts = {os.path.basename(p)[:-3] for p in glob.glob(os.path.join(R, "FD00*.pt"))}
print("new json without pt:", len(new - pts))
bad = collections.Counter()
params = collections.defaultdict(set)
for n in new:
    r = json.load(open(os.path.join(R, n + ".json")))
    c = r["cfg"]
    if train.run_name(c) != n: bad["name"] += 1
    if r.get("device") != "cuda": bad["device"] += 1
    if (c["max_epochs"], c["patience"]) != (200, 20): bad["budget"] += 1
    params[c["model"]].add(r.get("params"))
print("problems", dict(bad), "| params", {m: sorted(v) for m, v in params.items()})
