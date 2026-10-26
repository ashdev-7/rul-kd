"""Checks of one downloaded section 25 kernel: sources, frozen file, plan, every new run's cfg, restored files.
    python -P verify_fewer_download.py DL CODE LOCAL DATASET
Prints the confirmation-run .pt pattern for the second download."""
import collections, glob, json, os, sys
DL, CODE, LOCAL, DS = sys.argv[1:5]
sys.path.insert(0, CODE)
from rulkd import fewer, teacher_search as ts, train  # noqa: E402
srcs = sorted(glob.glob(os.path.join(DL, "rulkd", "*.py"))) + [os.path.join(DL, "tests", "test_protocol.py")]
for p in srcs:
    rel = os.path.relpath(p, DL)
    a, b = open(p, "rb").read(), open(os.path.join(CODE, rel), "rb").read()
    st = "identical" if a == b else ("line endings only" if a.replace(b"\r\n", b"\n") == b.replace(b"\r\n", b"\n") else "DIFFERENT")
    if st != "identical":
        print("source", rel, st)
print("sources checked:", len(srcs))
R = os.path.join(DL, "results")
full = fewer.full_settings(R)
assert full == fewer.full_settings(LOCAL)
meta = fewer.load_frozen(R, DS, full)
print("frozen file loads (hash, constants, search records):", meta["max_epochs"], meta["patience"])
planned = fewer.plan_names(full, meta, DS)
local = {os.path.basename(p)[:-5] for p in glob.glob(os.path.join(LOCAL, "FD00*.json"))}
got = {os.path.basename(p)[:-5] for p in glob.glob(os.path.join(R, "FD00*.json"))}
new = got - local
print("planned", len(planned), "| new on Kaggle", len(new), "| equal:", new == planned)
bad, dev, cap = collections.Counter(), collections.Counter(), []
for n in sorted(new):
    r = json.load(open(os.path.join(R, n + ".json")))
    c = r["cfg"]
    if train.run_name(c) != n: bad["name"] += 1
    dev[r["device"]] += 1
    if (c["max_epochs"], c["patience"]) != (200, 20): bad["budget"] += 1
    if c["dataset"] != DS or c.get("frac") not in fewer.FRACTIONS or c.get("age"): bad["cfg"] += 1
    if r["epochs_run"] >= 200: cap.append(n)
    if not (r["val_rmse"] < float("inf")): bad["diverged"] += 1
print("problems", dict(bad), "| devices", dict(dev), "| at the cap", len(cap), cap[:10])
same = [f for f in os.listdir(R) if os.path.exists(os.path.join(LOCAL, f))]
diff = [f for f in same if open(os.path.join(R, f), "rb").read() != open(os.path.join(LOCAL, f), "rb").read()]
print("restored files also in results/:", len(same), "| differing:", len(diff), diff[:10])
conf = sorted({ts._name(**c) for c in fewer.confirm_cfgs(full, meta, DS)})
print("confirmation runs", len(conf))
open(os.path.join(DL, "..", "fewer_%s_pt_pattern.txt" % DS), "w").write("^results/(" + "|".join(conf) + r")\.pt$")
