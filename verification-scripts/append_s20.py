import sys
root = sys.argv[1]
def app(fn, text):
    with open(root + "/" + fn, "rb") as f: b = f.read()
    sep = b"" if b.endswith(b"\r\n") else b"\r\n"
    with open(root + "/" + fn, "ab") as f: f.write(sep + text.strip("\n").replace("\n", "\r\n").encode() + b"\r\n")

app("decision-log.md", """
### F-022 — Amendment D (§20) result: the teacher is still not established on either subset (validation only)
- **Run:** `ashdev07/rulkd-extend-1` v1 (Tesla T4), "done: 203 new runs in 170.1 min" = 41 ladder steps × 3 seeds (123 runs, bound 180) + 80 confirmation runs on seeds 6–10 (6 of 10 models changed). No run hit the 200-epoch cap. Checks: verification §8.17.
- **Chosen settings (seeds 0–2 mean, start → chosen):** FD001 `T` lr 1e-3→3e-3, noise 0.2→0.5 (13.471→12.367); `A` noise 0.3, dropout 0.0 (12.840→12.161, dropout at ladder end); `B` wd 3 (14.674→14.363); `C` lr 2e-3 (12.982→12.726); `D` unchanged. FD002 `T` lr 2e-3, noise 0.3 (15.407→15.380); `B` lr 5e-3, noise 0.5, dropout 0.0 (15.714→15.053, lr and dropout at ladder ends); `D`, `A`, `C` unchanged.
- **§19.5 on seeds 6–10:**

| Subset | `T` mean (sd) | `S*` | `S*` mean (sd) | Margin | `T` lead | `T` wins | Verdict |
|---|---|---|---|---|---|---|---|
| FD001 | 13.405 (0.458) | `A` | 13.486 (0.622) | 0.622 | +0.081 | 3/5 | not established |
| FD002 | 16.343 (0.646) | `B` | 15.922 (0.381) | 0.381 | −0.420 | 1/5 | not established |

- **Per student, seeds 6–10 (`T` lead, wins):** FD001 `D` +0.613 4/5, `A` +0.081 3/5, `B` +2.535 5/5, `C` +0.656 5/5. FD002 `D` −0.224 2/5, `A` +0.139 4/5, `B` −0.420 1/5, `C` +0.378 5/5.
- **Extension gain measured on seeds 6–10 (new − §19 setting):** FD001 `T` −0.240, `A` −0.142, `B` +1.510 (one seed 19.59, stopped at epoch 40), `C` +0.412; FD002 `T` −0.304, `B` −0.601. On seeds 0–2 the same changes had gained −1.104, −0.679, −0.311, −0.256, −0.027, −0.661. Two of six changes chosen on seeds 0–2 were worse on seeds 6–10. Observation only; no cause tested.
- **Seeds 6–10 vs 0–2:** on FD002 every model's seeds 6–10 mean is 0.4–1.2 higher than its seeds 0–2 mean (splits are redrawn per seed). Observation only.
- **§20.6 expectations:** FD001 uncertain → not established (closest result so far: first positive lead over `S*`, 0.081 against a 0.622 margin); FD002 "uncertain, more likely no" → no; `T`'s noise extension accepted on FD001 (0.3, 0.5) and FD002 (0.3) — as expected.
- **Status:** Recorded. Next step not decided; for Yash (§19.5 outcomes: Route B, or other).
""")

app("notes-for-selff.md", """
### N-081 — §20 run downloaded, checked, result
- **What we did:** kernel COMPLETE at 16:49 IST check; downloaded to `downloads/rulkd-extend-1-v1/`; all checks of verification §8.17 passed; imported 408 files + log into `results/` (byte-identical); ran `teacher_extend_report` and the independent re-derivation — they agree.
- **What we found:** teacher not established on FD001 (lead +0.081, 3/5 wins, margin 0.622) or FD002 (`B` beats `T` by 0.420). `T` now clearly beats `D`, `B`, `C` on FD001 and `C` on FD002, but not the best student. Some seeds 0–2 gains did not hold on seeds 6–10 (FD001 `B`, `C`).
- **Why it matters:** two tuning rounds (§19, §20) on the same rule; on FD001 the student `A` (18,625 params) matches `T` (103,489) within seed noise.
- **Next:** Yash decides the next step (F-022). Nothing committed.
- **When:** 2026-10-24 IST. **Where:** `decision-log.md` F-022; `results/teacher_extend_report.txt`.
""")

app("verification-record.md", """
### 8.17 Kaggle run `ashdev07/rulkd-extend-1` v1 (Amendment D, 203 GPU runs) — download and checks (2026-10-24, validation only)

| Check | Result |
|---|---|
| Kernel status | COMPLETE (checked 16:49 IST); log ends "done: 203 new runs in 170.1 min"; no traceback, no time-guard stop ✓ |
| Unit tests on Kaggle (Tesla T4, torch 2.11.0+cu128) | "86 passed in 69.51s" ✓ |
| Sources the run used vs local code | identical: 16 modules and `tests/test_protocol.py`; line endings only: `grid.py`, `report.py`; builder placeholder: `__init__.py` ✓ |
| Frozen settings | `configs_frozen_extend.json` matches its `.sha256`; start equals the §19 frozen settings; max_epochs 200, patience 20, seeds 6–10 ✓ |
| Run files (`scratchpad/verify_extend_download.py`) | 203 new `.json` + 203 `.pt`, none unpaired; new on disk = ladder-step runs (123, replayed by `trial_names`, ≤ bound 180) + confirmation (80), nothing else; every name equals the hash of its stored config; device `cuda`, budget 200/20 for all 203 ✓ |
| Parameter counts | T 103,489, A 18,625, B 5,217, C 2,993, D 985 ✓ |
| Download files shared with `results/` | all byte-identical ✓ |
| Import into `results/` | no collisions; 408 files copied (4,707 → 5,116 with the log), all byte-identical; log kept as `results/extend_kaggle_log.json` ✓ |
| Report | `python -m rulkd.teacher_extend_report --out ../results`, exit 0; log `results/teacher_extend_report_log.txt` ✓ |
| Independent re-derivation (`scratchpad/check_extend_independent.py`, budget 200/20) | 0 setting mismatches; 41 steps identical to the frozen list; 80 confirmation runs, 0 missing, 0 unplanned; §19.5 numbers equal the report ✓ |
""")

p = root + "/training-protocol.md"
with open(p, "rb") as f: lines = f.read().split(b"\r\n")
i = next(k for k, l in enumerate(lines) if l.startswith(b"| 2026-10-24 | Harness for \xc2\xa720"))
row = "| 2026-10-24 | Record only, after the §20 run; no rule changed. Measured compute: kernel `ashdev07/rulkd-extend-1` v1 (Tesla T4) ran 203 runs in one session, \"done: 203 new runs in 170.1 min\" (2.84 GPU-hours against the 14.7 h upper bound); 0 of 203 runs reached the 200-epoch cap | as the §19 row above |"
lines.insert(i + 1, row.encode())
with open(p, "wb") as f: f.write(b"\r\n".join(lines))
