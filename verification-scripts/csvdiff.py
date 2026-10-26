import sys, pandas as pd, numpy as np
K, DS = sys.argv[1], sys.argv[2]
for f in ("fewer_runs_%s.csv" % DS, "fewer_effects_%s.csv" % DS):
    a, b = pd.read_csv("results/" + f), pd.read_csv(K + "/" + f)
    assert list(a.columns) == list(b.columns) and len(a) == len(b)
    for c in a.columns:
        if a[c].dtype.kind in "fi":
            d = np.nanmax(np.abs(a[c].to_numpy(float) - b[c].to_numpy(float)))
            if d > 0: print(DS, f, c, "max abs diff %.2e" % d)
        elif not a[c].equals(b[c]): print(DS, f, c, "DIFFERENT strings", (a[c] != b[c]).sum())
