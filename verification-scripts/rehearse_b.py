"""End-to-end rehearsal of section 18 on throwaway settings. Test labels are replaced by zeros, so no real
test answer is read. Usage: python rehearse_b.py <real data dir> <work dir>"""
import os
import shutil
import subprocess
import sys

import numpy as np

real, work = sys.argv[1], sys.argv[2]
code = os.path.join(os.path.dirname(os.path.abspath(__file__)))
fake = os.path.join(work, "data")
res = os.path.join(work, "results")
if os.path.exists(work):
    shutil.rmtree(work)
os.makedirs(fake)
for ds, n in (("FD001", 100), ("FD002", 259)):
    for kind in ("train", "test"):
        shutil.copy(os.path.join(real, "%s_%s.txt" % (kind, ds)), fake)
    np.savetxt(os.path.join(fake, "RUL_%s.txt" % ds), np.zeros(n), fmt="%d")  # disposable labels

env = dict(os.environ, RULKD_DATA=fake, PYTHONPATH=sys.argv[3])
patch = ("from rulkd import families, grid, reference, train; "
         "families.CONFIGS = [('LS', None), ('SD', 60)]; families.DATASETS = ['FD001']; "
         "grid.LRS = [1e-3]; grid.DROPOUTS = [0.0]; grid.WDS = [0.0, 1e-4]; ")
steps = [
    patch + "import sys; sys.argv = ['x', '--out', r'%s', '--seeds', '0', '1', '--max-epochs', '1']; families.main()" % res,
    patch + "import sys; sys.argv = ['x', '--out', r'%s', '--seeds', '0', '1', '--max-epochs', '1']; families.main()" % res,
    ("from rulkd import reference, train; reference.GBT_GRID = {'learning_rate': [0.1], 'max_leaf_nodes': [15]}; "
     "reference.GBT_REG = [0.0, 1.0]; reference.GBT_MAX_ITER = 20; reference.MLP_GRID = {'lr': [1e-3], 'dropout': [0.0]}; "
     "reference.MLP_REG = [1e-4, 0.0]; train.DEFAULTS['max_epochs'] = 1; import sys; "
     "sys.argv = ['x', '--out', r'%s', '--seeds', '0', '1', '--window', '60', '--save-models']; reference.main()" % res),
    patch + "from rulkd import evaluate_families as e; import sys; "
            "sys.argv = ['x', '--out', r'%s', '--seeds', '0', '1']; e.main()" % res,
    patch + "from rulkd import evaluate_families as e; import sys; "
            "sys.argv = ['x', '--out', r'%s', '--seeds', '0', '1']; e.main()" % res,
]
for i, s in enumerate(steps):
    r = subprocess.run([sys.executable, "-c", s], env=env, capture_output=True, text=True)
    print("---- step %d exit %d" % (i + 1, r.returncode))
    print((r.stdout + r.stderr)[-1500:])
