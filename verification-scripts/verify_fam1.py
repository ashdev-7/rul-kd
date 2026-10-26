"""Check the downloaded Amendment B runs against the frozen plan. Reads only the download folder."""
import collections
import hashlib
import json
import os
import sys

sys.path.insert(0, r"C:\Users\YASH\OneDrive\Desktop\rul-kd\code")
from rulkd import families, model, train  # noqa: E402

R = sys.argv[1]
meta_path = os.path.join(R, families.FROZEN)
raw = open(meta_path, "rb").read()
stored = open(meta_path + ".sha256").read().split()[0]
print("frozen sha256 matches file:", hashlib.sha256(raw).hexdigest() == stored, stored[:12])
meta = families.load_frozen(R)
configs, datasets = families.plan_of(meta)
print("plan configs:", configs == families.CONFIGS, "datasets:", datasets, "max_epochs:", meta["max_epochs"])

seeds = list(range(10))
rows = families.expected_rows(meta["settings"], seeds, meta["max_epochs"], configs, datasets)
names = {r[5] for r in rows}
print("final rows expected:", len(rows))

jsons = {f[:-5] for f in os.listdir(R) if f.endswith(".json") and f != families.FROZEN}
pts = {f[:-3] for f in os.listdir(R) if f.endswith(".pt")}
print("json", len(jsons), "pt", len(pts), "json without pt", len(jsons - pts), "pt without json", len(pts - jsons))
print("finals missing:", len(names - jsons))

bad, per, dev = [], collections.Counter(), collections.Counter()
import torch
for n in sorted(jsons):
    j = json.load(open(os.path.join(R, n + ".json")))
    cfg = j["cfg"]
    if train.run_name(cfg) != n or j["name"] != n:
        bad.append(("name/hash", n))
    w = train.window_of(cfg) or 30
    exp = model.EXPECTED_PARAMS_B.get((cfg["model"], w))
    if exp is not None and j["params"] != exp:
        bad.append(("params", n, j["params"], exp))
    sd = torch.load(os.path.join(R, n + ".pt"), map_location="cpu", weights_only=True)
    if sum(v.numel() for k, v in sd.items() if "pos" in k or True) < 1:
        bad.append(("empty pt", n))
    dev[(j["device"], j["torch"])] += 1
    if not (j["val_rmse"] == j["val_rmse"]) or j["val_rmse"] <= 0:
        bad.append(("val", n))
    per[(cfg["dataset"], cfg["model"], w, "final" if n in names else "tune")] += 1
print("bad:", bad[:5], len(bad))
print("devices:", dict(dev))
for k in sorted(per, key=str):
    print(k, per[k])
print("total", sum(per.values()))
