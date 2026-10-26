"""Pipeline rehearsal on a throwaway folder: 1-epoch runs, FD001, students B and D, seeds 0-1.
Not a result. The sanity gate is disabled because 1-epoch models cannot pass it."""
import sys
sys.path.insert(0, sys.argv[2])
from rulkd import grid, amend, evaluate_test, costs, report  # noqa: E402

out = sys.argv[1]
grid.Grid.sanity_gate = lambda self, ds, res: None
seeds = ["0", "1"]
sys.argv = ["grid", "--out", out, "--datasets", "FD001", "--students", "B", "D", "--max-epochs", "1", "--seeds", *seeds]
grid.main()
sys.argv = ["amend", "--out", out, "--seeds", *seeds]
amend.main()
sys.argv = ["evaluate_test", "--out", out, "--seeds", *seeds]
evaluate_test.main()
try:
    evaluate_test.main()
    print("FAIL: second evaluation was allowed")
except SystemExit as e:
    print("second evaluation refused:", e)
sys.argv = ["costs", "--out", out]
costs.main()
sys.argv = ["report", "--out", out]
report.main()
