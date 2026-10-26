"""Time-guard check of rulkd.fd003 at a 1-epoch budget: stop, then resume by name."""
import glob, os, sys
sys.path.insert(0, r"C:\Users\YASH\OneDrive\Desktop\rul-kd\code")
from rulkd import fd003, teacher_search as ts  # noqa: E402
OUT, HOURS = sys.argv[1], sys.argv[2]
ts.MAX_EPOCHS, ts.PATIENCE = 1, 1
sys.argv = ["fd003", "--out", OUT, "--max-hours", HOURS]
fd003.main()
print("json runs", len(glob.glob(os.path.join(OUT, "FD003_*.json"))), "| pt", len(glob.glob(os.path.join(OUT, "FD003_*.pt"))),
      "| tmp", len(glob.glob(os.path.join(OUT, "*.tmp"))), "| frozen", sorted(glob.glob(os.path.join(OUT, "configs_*"))),
      "| report", os.path.exists(os.path.join(OUT, "fd003_report.txt")))
