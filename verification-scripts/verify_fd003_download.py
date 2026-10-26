"""Checks of the downloaded section 23 run: sources, frozen files, plan, every run's cfg, and overlap with results/.
    python -P verify_fd003_download.py DL CODE LOCAL"""
import collections, glob, json, os, sys
DL, CODE, LOCAL = sys.argv[1:4]
sys.path.insert(0, CODE)
from rulkd import fd003, train  # noqa: E402
srcs = sorted(glob.glob(os.path.join(DL, "rulkd", "*.py"))) + [os.path.join(DL, "tests", "test_protocol.py")]
for p in srcs:
    rel = os.path.relpath(p, DL)
    a, b = open(p, "rb").read(), open(os.path.join(CODE, rel), "rb").read()
    st = "identical" if a == b else ("line endings only" if a.replace(b"\r\n", b"\n") == b.replace(b"\r\n", b"\n") else "DIFFERENT")
    if st != "identical":
        print("source", rel, st, repr(a[:40]) if len(a) < 40 else "")
print("sources checked:", len(srcs))
R = os.path.join(DL, "results")
search, extend = fd003.load_search(R), fd003.load_extend(R)     # hash, models, seeds, budget 200/20 asserted
print("frozen files load with hash and budget", search["max_epochs"], search["patience"], extend["max_epochs"], extend["patience"])
planned = fd003.plan_names(search, extend)
got = {os.path.basename(p)[:-5] for p in glob.glob(os.path.join(R, "FD00*.json"))}
local = {os.path.basename(p)[:-5] for p in glob.glob(os.path.join(LOCAL, "FD00*.json"))}
print("planned", len(planned), "| on disk", len(got), "| equal:", planned == got, "| already in local results:", len(got & local),
      "| local FD003 runs:", len({n for n in local if n.startswith("FD003")}))
bad, params, cap, dev = collections.Counter(), collections.defaultdict(set), [], collections.Counter()
for n in sorted(got):
    r = json.load(open(os.path.join(R, n + ".json")))
    c = r["cfg"]
    if train.run_name(c) != n: bad["name"] += 1
    dev[r["device"]] += 1
    if (c["max_epochs"], c["patience"]) != (200, 20): bad["budget"] += 1
    if c["dataset"] != "FD003": bad["dataset"] += 1
    if not os.path.exists(os.path.join(R, n + ".pt")): bad["pt"] += 1
    if r["epochs_run"] >= 200: cap.append(n)
    params[(c["model"], bool(c.get("age")))].add(r["params"])
print("problems", dict(bad), "| devices", dict(dev), "| at the cap", len(cap), cap)
print("params", {"%s%s" % (m, "+age" if a else ""): sorted(v) for (m, a), v in sorted(params.items())})
other = sorted(set(os.listdir(R)) - {n + e for n in got for e in (".json", ".pt")})
print("other files in results:", other)
