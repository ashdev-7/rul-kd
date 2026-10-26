"""Run the same configs with the code before section 21 and the current code; compare results and weights."""
import json, os, sys
CODE, OUT = sys.argv[1], sys.argv[2]
sys.path.insert(0, CODE)
import torch
from rulkd import train
cfgs = [dict(dataset="FD001", model="D", arm="alone", seed=6, max_epochs=3, noise=0.2, lr=3e-4, dropout=0.5, wd=0.1),
        dict(dataset="FD002", model="C", arm="alone", seed=7, max_epochs=2, lr=1e-3, dropout=0.3, wd=0.1)]
out = {}
for c in cfgs:
    r = train.run(c, OUT, device="cpu")
    sd = torch.load(os.path.join(OUT, r["name"] + ".pt"))
    out[r["name"]] = {"val": r["val_rmse"], "hist": r["history"], "params": r["params"],
                      "w": {k: v.numpy().tobytes().hex() for k, v in sd.items()}}
json.dump(out, open(OUT + ".json", "w"))
print("ok", list(out))
