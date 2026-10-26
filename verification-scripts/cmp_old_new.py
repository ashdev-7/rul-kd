import json, os, sys, hashlib, importlib
root, which, out = sys.argv[1], sys.argv[2], sys.argv[3]
sys.path.insert(0, root)
from rulkd import train
res = {}
for m in ("D", "T"):
    for ds in ("FD001", "FD002"):
        r = train.run(dict(dataset=ds, model=m, arm="alone", seed=3, lr=3e-4, dropout=0.1, wd=1e-2, max_epochs=3),
                      out, os.environ["RULKD_DATA"], device="cpu")
        w = hashlib.sha256(open(os.path.join(out, r["name"] + ".pt"), "rb").read()).hexdigest()[:16]
        res[r["name"]] = ([h["val_rmse"] for h in r["history"]], r["train_rmse_eval"])
        print(which, r["name"], ["%.6f" % v for v in res[r["name"]][0]], "%.6f" % r["train_rmse_eval"])
json.dump(res, open(out + ".json", "w"))
