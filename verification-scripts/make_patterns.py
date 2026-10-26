"""Download patterns for one section 25 kernel from its downloaded frozen file: planned run JSONs in chunks of at
most 320 names, and the confirmation .pt in one chunk.
    python -P make_patterns.py DL DATASET SCRATCH CODE"""
import os, sys
DL, DS, S, CODE = sys.argv[1:5]
sys.path.insert(0, CODE)
from rulkd import fewer, teacher_search as ts  # noqa: E402
R = os.path.join(DL, "results")
full = fewer.full_settings(R)
meta = fewer.load_frozen(R, DS, full)
plan = sorted(fewer.plan_names(full, meta, DS))
conf = sorted({ts._name(**c) for c in fewer.confirm_cfgs(full, meta, DS)})
chunks = [("json", plan[i:i + 320]) for i in range(0, len(plan), 320)] + [("pt", conf)]
for f in os.listdir(S):
    if f.startswith("%s_pat_" % DS.lower()):
        os.remove(os.path.join(S, f))
for i, (e, c) in enumerate(chunks):
    open(os.path.join(S, "%s_pat_%d.txt" % (DS.lower(), i)), "w").write("^results/(" + "|".join(c) + r")\." + e + "$")
print(DS, "planned", len(plan), "| confirmation", len(conf), "| chunks", len(chunks))
