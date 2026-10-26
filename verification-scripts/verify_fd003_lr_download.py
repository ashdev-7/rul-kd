"""Checks of the downloaded section 24 run: sources, frozen files, plan, every new run's cfg, and the restored
section 23 files against results/.
    python -P verify_fd003_lr_download.py DL CODE LOCAL"""
import collections, glob, json, os, sys
DL, CODE, LOCAL = sys.argv[1:4]
sys.path.insert(0, CODE)
from rulkd import fd003, fd003_lr, train  # noqa: E402
srcs = sorted(glob.glob(os.path.join(DL, "rulkd", "*.py"))) + [os.path.join(DL, "tests", "test_protocol.py")]
for p in srcs:
    rel = os.path.relpath(p, DL)
    a, b = open(p, "rb").read(), open(os.path.join(CODE, rel), "rb").read()
    st = "identical" if a == b else ("line endings only" if a.replace(b"\r\n", b"\n") == b.replace(b"\r\n", b"\n") else "DIFFERENT")
    if st != "identical":
        print("source", rel, st)
print("sources checked:", len(srcs))
R = os.path.join(DL, "results")
extend = fd003.load_extend(R)
meta = fd003_lr.load_lr(R, extend)
print("frozen section 24 file loads (hash, start, ladder, budget):", meta["max_epochs"], meta["patience"],
      "| scope", list(meta["start"]))
planned = fd003_lr.plan_names(meta)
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
    if c["dataset"] != "FD003" or c.get("age") is not True or c["model"] not in meta["start"]: bad["cfg"] += 1
    if not os.path.exists(os.path.join(R, n + ".pt")): bad["pt"] += 1
    if r["epochs_run"] >= 200: cap.append(n)
    if r["val_rmse"] == float("inf"): bad["diverged"] += 1
print("problems", dict(bad), "| devices", dict(dev), "| at the cap", len(cap), cap)
same = [f for f in os.listdir(R) if os.path.exists(os.path.join(LOCAL, f))]
diff = [f for f in same if open(os.path.join(R, f), "rb").read() != open(os.path.join(LOCAL, f), "rb").read()]
print("restored files also in results/:", len(same), "| differing:", len(diff), diff[:10])
print("files only on Kaggle:", sorted(f for f in os.listdir(R) if f not in same and not f.startswith("FD003_")))
