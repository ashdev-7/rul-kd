"""Before/after check for section 23: run with the code folder as argv[1]; pickles every FD001/FD002 plan and
report frame computed from results/ (read only) to argv[2]."""
import pickle, sys
sys.path.insert(0, sys.argv[1])
from rulkd import (age_control as ac, teacher_age as ta, teacher_extend as te, teacher_extend_report as ter,
                   teacher_report as tr, teacher_search as ts, data)
import rulkd
R = r"C:\Users\YASH\OneDrive\Desktop\rul-kd\results"
assert rulkd.__file__.startswith(sys.argv[1]), rulkd.__file__
fz = ts.load_frozen(R); ex = te.load_frozen(R)
out = {"plan19": sorted(ts.plan_names(fz["settings"])), "conf19": ts.confirm_cfgs(fz["settings"]),
       "trials20": te.trial_names(ex), "conf20": te.confirm_cfgs(ex),
       "ext_runs": ter.runs(R, ex), "ext_table": ter.table(R, ex, ter.runs(R, ex)),
       "age_runs": ac.runs(R, ac.load_frozen(R)), "tage_runs": ta.runs(R, ac.load_frozen(R)),
       "expected": {k: v for k, v in data.EXPECTED.items() if k != "FD003"}}
out["dec20"] = [tr.decide(out["ext_runs"], ds) for ds in ts.DATASETS]
out["dec21"] = [ac.decide(out["age_runs"], ds) for ds in ts.DATASETS]
out["dec22"] = [tr.decide(out["tage_runs"], ds) for ds in ts.DATASETS]
pickle.dump(out, open(sys.argv[2], "wb"))
print(rulkd.__file__, {k: len(v) for k, v in out.items()})
