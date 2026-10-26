F = """### F-027 — Amendment I (§25) validation result: distillation from the full-data teacher helps students trained on fewer engines; the help comes from the teacher's extra engines, not its size (validation only; recorded before the §25.6 test read)
- **Runs:** kernels `ashdev07/rulkd-fewer-fd001` / `-fd002` / `-fd003` v1 (Tesla T4; "124 passed" in each; "restored 1370 result files" in each): "done: 948 new runs in 297.2 / 572.1 / 243.8 min"; 2,844 runs, all on the GPU, budget 200 / 20, none diverged. Checks: verification §8.27.
- **Q1, summary statement (§25.5; 12 cells per fraction = 3 subsets × 4 students; zero "hurts" anywhere in the 216 effect cells):**

| Fraction | `kd_out` from `T_full`: helps | `kd_attn` from `T_full`: helps | Statement |
|---|---|---|---|
| 0.10 | 5 / 12 | **8 / 12** | written for `kd_attn` only |
| 0.25 | **11 / 12** | **11 / 12** | written for both |
| 0.50 | **7 / 12** | **7 / 12** | written for both |

  By subset (primary arms, helps of 8): FD001 2 / 8 / 5; FD002 8 / 8 / 4; FD003 3 / 6 / 5 at 0.10 / 0.25 / 0.50.
- **Size of the effect (primary arms, mean Δ over 12 cells, RMSE cycles):** `kd_attn` 3.39 / 3.29 / 1.19; `kd_out` 2.45 / 3.07 / 1.03 at 0.10 / 0.25 / 0.50 (smallest cell Δ 0.18–1.00).
- **Q4, share of the data gap recovered (median over cells with a gap ≥ m):** `kd_attn` 0.38 / 0.78 / 0.82; `kd_out` 0.14 / 0.86 / 0.71 (12 / 12 / 9 cells with a gap). Mean students-alone RMSE, 0.10 / 0.25 / 0.50 / full data: FD001 23.19 / 17.90 / 15.78 / 14.38; FD002 22.53 / 18.56 / 17.33 / 16.31; FD003 24.70 / 18.41 / 13.66 / 11.89.
- **Q2, data control (`T_full` vs `T_f`, same loss, 12 cells each):** `T_full` better in 4 / 9 / 8 (`kd_attn`) and 4 / 9 / 4 (`kd_out`) cells at 0.10 / 0.25 / 0.50; the fraction teacher better in **0** cells. Distillation from `T_f` helps in 0 / 1–2 / 1 of 12 cells. **The help comes from the teacher having seen more engines.**
- **Q3, size control (`T_full` vs `S_full`, same loss):** no detectable difference in 10–12 of 12 cells at every fraction and type; `T_full` better in at most 1 cell, `S_full` better in at most 2. Distillation from `S_full` helps in 6–9 of 12 cells. **A teacher of the student's own size trained on all engines does about as well as the 103k teacher.**
- **Padding (F-018):** on validation windows ending at cycle ≥ 30, the primary verdicts agree in 69 of 72 cells (46 helps in both); the re-scored weights reproduce every stored validation RMSE within 1e-3 (asserted).
- **Runs at the 200-epoch cap:** 175 (89 seed-0 selection trials at lr 1e-4 / 3e-4; 86 confirmation runs, of which 82 distillation arms and 4 `alone`). A capped run keeps its best epoch, so more epochs could only have lowered its RMSE: the cap can only have understated the distillation arms (and 4 alone runs).
- **Meaning, within what was tested:** on C-MAPSS validation, when a student is trained on 10–50% of the engines, distilling from a teacher trained on all engines makes it more accurate, recovering a large part of the accuracy lost (median 71–86% at 25–50%); a teacher trained on the same few engines gives no such help, and a teacher as small as the student gives about the same help as the large one. What transfers is knowledge of engines the student never saw, not capacity. Not yet: test accuracy (§25.6, next); scaling statistics from the fraction alone, more seeds, the cycle number (§25.9).
"""
V = """### 8.27 Kaggle runs `ashdev07/rulkd-fewer-fd001` / `-fd002` / `-fd003` v1 (Amendment I, 2,844 GPU runs) — downloads and checks (2026-10-26, validation only)

| Check | Result |
|---|---|
| Kernel logs | each: "restored 1370 result files from earlier versions"; Tesla T4; "124 passed"; frozen file written; "done: 948 new runs in 297.2 / 572.1 / 243.8 min"; report printed; no traceback. Concurrency: Kaggle refused a third GPU session ("Maximum batch GPU session count of 2 reached"); FD003 was pushed when FD001 finished ✓ |
| Downloads | foreground, per kernel: code, frozen files, reports and log (`--file-pattern`, `--page-size 200`), then the 948 planned run JSONs in chunks and the 435 confirmation `.pt` (patterns built from the downloaded frozen file). One FD002 chunk ended at the tool time limit; the file written last was deleted and re-downloaded. All 948 + 435 per subset present ✓ |
| Sources (`scratchpad/verify_fewer_download.py`) | 24 files: identical, except `grid.py` and `report.py` (line endings only) and `rulkd/__init__.py` (`# empty module`) ✓ |
| Frozen files and runs | `configs_frozen_fewer_FD00x.json` load through `fewer.load_frozen` (hash, constants, every setting = its search record), full-data settings equal local; planned 948 = new 948 per subset; names re-derived from cfg; all cuda, budget 200 / 20, right subset and fraction, no cycle number, none diverged; restored files present locally byte-identical (100 / 8 / 8) ✓ |
| Import (`scratchpad/import_fewer.py`) | 1,391 files per subset copied into `results/`, none overwritten; logs as `results/fewer_FD00x_kaggle_log.json`; local rebuild of each per-subset report: report text, summary, controls, selection equal Kaggle's; runs and effects CSVs differ only in the padding re-score columns, by at most 3.8e-6 RMSE (CPU vs GPU float arithmetic); every stored value, primary Δ and verdict identical ✓ |
| Combined report | `fewer_*_FD001-FD002-FD003` built locally with `report(..., padding="reuse")` (re-scores taken from the checked per-subset tables; added after the runs, report only, because re-scoring 1,380 checkpoints on CPU exceeds the 10-minute tool limit); every one of its 216 effect, 144 control and 1,380 run rows equals the per-subset rows (re-score columns within 3.6e-15) ✓ |
| Independent re-derivation (`scratchpad/check_fewer_independent.py`, no `rulkd` import; new runs taken from the download folders by cfg: fraction set and budget 200 / 20) | every search step, full-data comparison, α* and β* equals the frozen files; 2,844 new runs, all used by the re-derivation, 0 unused; 216 effect and 144 control rows equal the report (0 mismatches); helps / hurts counts as in F-027. Two checker faults fixed on the way: Windows globs ignore case (`fd003_kaggle_log.json` matched `FD00*.json`), and the new download-folder mode ✓ |
"""
ROW = ("| 2026-10-26 | Record only, after the §25 runs; no rule changed. Measured compute: kernels `ashdev07/rulkd-fewer-fd001` / "
       "`-fd002` / `-fd003` v1 (Tesla T4), 297.2 + 572.1 + 243.8 min = 18.55 GPU-hours against the §25.4 estimate of 10–13 "
       "(the estimate scaled 60-epoch §17 times and was too low); 175 of 2,844 runs reached the 200-epoch cap. Report-only "
       "addition after the runs: `fewer.report(..., padding=\"reuse\")` for the combined three-subset report | as the §19–§24 rows |")
N = """### N-096 — §25 downloaded, checked, validation result recorded (F-027)
- **What we did:** FD002 and FD003 had finished overnight (Yash's quota answer arrived after both were complete; no kernel was stopped). Downloaded all three in the foreground with narrow patterns; checks of verification §8.27 passed; imported; per-subset reports equal Kaggle's; combined report built and cross-checked; independent re-derivation agrees on all 2,844 runs and 360 verdict rows.
- **What we found:** F-027 — distillation from the full-data teacher helps students with fewer engines (statement written at 0.10 for `kd_attn`, at 0.25 and 0.50 for both; zero hurts); the same-fraction teacher does not help; a same-size full-data teacher helps about as much.
- **Next:** the single test read (§25.6), now that the validation result is recorded.
- **When:** 2026-10-26 IST. **Where:** `decision-log.md` F-027; `results/fewer_report_FD001-FD002-FD003.txt`.
"""


def crlf(s):
    return s.replace("\r\n", "\n").replace("\n", "\r\n").encode("utf-8")


p = "training-protocol.md"
b = open(p, "rb").read()
key = "| 2026-10-25 | Harness for §25".encode("utf-8")
assert b.count(key) == 1
j = b.index(b"\r\n", b.index(key)) + 2
open(p, "wb").write(b[:j] + crlf(ROW + "\n") + b[j:])
for p, t in (("decision-log.md", F), ("verification-record.md", V), ("notes-for-selff.md", N)):
    b = open(p, "rb").read()
    assert b.endswith(b"\r\n")
    open(p, "wb").write(b + crlf(t))
for p in ("training-protocol.md", "decision-log.md", "verification-record.md", "notes-for-selff.md"):
    b = open(p, "rb").read()
    print(p, b.count(b"\r\n"), b.count(b"\n"))
