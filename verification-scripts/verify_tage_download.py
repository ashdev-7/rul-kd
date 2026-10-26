import collections, glob, json, os, sys
DL, CODE, LOCAL = sys.argv[1:4]
sys.path.insert(0, CODE)
from rulkd import age_control as ac, teacher_age as ta, teacher_search as ts, train, grid  # noqa
for p in sorted(glob.glob(os.path.join(DL, "rulkd", "*.py"))) + [os.path.join(DL, "tests", "test_protocol.py")]:
    rel = os.path.relpath(p, DL)
    a, b = open(p, "rb").read(), open(os.path.join(CODE, rel), "rb").read()
    st = "identical" if a == b else ("line endings only" if a.replace(b"\r\n", b"\n") == b.replace(b"\r\n", b"\n") else "DIFFERENT")
    if st != "identical": print("source", rel, st)
print("sources checked:", len(glob.glob(os.path.join(DL, "rulkd", "*.py"))) + 1)
R = os.path.join(DL, "results")
for f in ("configs_frozen_extend.json", "configs_frozen_teacher.json"):
    for e in ("", ".sha256"):
        print(f + e, "identical to local:", open(os.path.join(R, f + e), "rb").read() == open(os.path.join(LOCAL, f + e), "rb").read())
meta = ac.load_frozen(R)
planned = {ts._name(**c) for c in ta.t_cfgs(meta)}
got = {os.path.basename(p)[:-5] for p in glob.glob(os.path.join(R, "FD00*.json"))}
print("planned", len(planned), "all present:", planned <= got, "| already in local results:", len(planned & {os.path.basename(p)[:-5] for p in glob.glob(os.path.join(LOCAL, "FD00*.json"))}))
bad = collections.Counter(); params = collections.defaultdict(set)
for n in planned:
    r = json.load(open(os.path.join(R, n + ".json")))
    c = r["cfg"]
    if train.run_name(c) != n: bad["name"] += 1
    if r["device"] != "cuda": bad["device"] += 1
    if (c["max_epochs"], c["patience"]) != (200, 20): bad["budget"] += 1
    if c.get("age") is not True: bad["age"] += 1
    if not os.path.exists(os.path.join(R, n + ".pt")): bad["pt"] += 1
    if r["epochs_run"] >= 200: bad["hit_cap"] += 1
    params[c["model"]].add(r["params"])
print("problems", dict(bad), "| params", {m: sorted(v) for m, v in params.items()})
# the restored section 20 and section 21 runs this report reads must be byte-identical to the local copies
reads = {ts._name(**c) for c in ac.cfgs(meta, True)}
reads |= {ts._name(**c) for ds in ts.DATASETS for m in ts.MODELS for c in __import__("rulkd.teacher_extend", fromlist=["x"]).cfgs(ds, m, meta["settings"][ds][m], ta.SEEDS)}
diff = [n for n in reads if not os.path.exists(os.path.join(R, n + ".json"))
        or open(os.path.join(R, n + ".json"), "rb").read() != open(os.path.join(LOCAL, n + ".json"), "rb").read()]
print("earlier runs read by the report:", len(reads), "| missing or different from local:", len(diff))
