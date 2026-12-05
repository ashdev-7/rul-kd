# rul-kd: Optimized Transformer-Based RUL Prediction via Knowledge Distillation

Capstone project (CPG No. 256, 2026). Remaining-useful-life prediction on NASA C-MAPSS FD001–FD003 with
Transformer encoders, knowledge distillation from a large teacher to small students, a comparison with
LSTM, MLP and gradient-boosted-tree models, and a test of distillation for students trained on fewer engines.

**Status:** experiments complete (protocol §1–§25). The final summary is `results-26-10-2026.md`; the
poster content and figures are in `poster/` (figures generated from `results/` by
`poster/make_poster_figures.py`). `paper/draft.md` predates §19–§25 and is superseded. Every finding is in
`decision-log.md` (F-001 to F-028).

**Main results.**
1. With all training engines, the tuned small students reach the teacher's accuracy. Under the rule fixed
   before the runs, no teacher beat its best student on FD001, FD002 or FD003 (§19–§24, F-021 to F-026).
2. When a student is trained on 10%, 25% or 50% of the engines, attention distillation from a teacher
   trained on all training engines helped in 7, 11 and 8 of 12 cells on the test set. No cell was rated
   "hurts" (§25, F-027, F-028).
3. A teacher trained on the same few engines gave no gain. A teacher of the student's own size, trained
   on all engines, helped about as much as the 103k teacher.

## The study

1. **Distillation (protocol sections 1–16).** A Transformer teacher (103,489 weights) and four students
   (18,625 to 985 weights). Each student is trained alone, with output distillation, with attention
   distillation, and (one size) with self-distillation from a twin of itself. Equal tuning effort for
   every arm, ten paired seeds, test set read once.
2. **Amendment A (section 17).** Ensemble teachers, and students trained on 25% and 50% of the engines.
3. **Amendment B (section 18).** Is a Transformer the right model? Sensor-attention Transformers at the
   same sizes, LSTMs at matched sizes, an MLP and a gradient-boosted tree, at windows 30 and 60, with
   a control for the padding of short engine histories.
4. **Amendments C–H (sections 19–24).** Can the teacher be made better than its students?
   - a wider search, then an extended search;
   - the cycle number as an extra input;
   - FD003;
   - a wider learning-rate range for the FD003 students.
   
   All validation only. Outcome: no teacher beat its best student by the pre-set margin.
5. **Amendment I (section 25).** Students trained on 10%, 25% and 50% of the engines, re-tuned at each
   fraction. Each is distilled from a full-data teacher (`T_full`), a teacher trained on the same few
   engines (`T_f`), and a same-size teacher trained on all engines (`S_full`). FD001–FD003, seeds 6–10,
   test set read once.

## What is in this repository

| Path | What it holds |
|---|---|
| `training-protocol.md` | The protocol, fixed before the runs; every later change is a dated row in section 16 |
| `decision-log.md` | Decisions (D-), findings (F-) and amendments, append-only |
| `notes-for-selff.md` | Working log: what was done, what was found, why, alternatives, when, where |
| `verification-record.md` | Every check made on the data pipeline, code and results |
| `problem-statement.md`, `plan-of-action.md` | Scope and plan |
| `literature-review/`, `literature-*.csv` | Full-text reviews of the sources used (PDFs not included: copyright) |
| `code/rulkd/` | Data, models, training, tuning grid, amendments, test evaluation, costs, reports |
| `code/tests/` | Protocol tests (`pytest code/tests`) and an independent re-implementation check |
| `code/make_kaggle_notebook.py` | Builds the Kaggle notebooks that ran the GPU experiments |
| `results/` | Tables, figures, per-run results and model weights |
| `paper/` | The paper draft |

## Reproducing

Data: NASA C-MAPSS (the Kaggle copy `behrad3d/nasa-cmaps` was used); not redistributed here. Point
`RULKD_DATA` at the folder holding `train_FD001.txt`.

```
pip install torch numpy pandas scikit-learn matplotlib pytest
cd code
python -m pytest -q tests
python -m rulkd.grid      --out ../results --seeds 0 1 2 3 4 5 6 7 8 9   # tuning, freeze, final runs (GPU)
python -m rulkd.amend     --out ../results --seeds 0 1 2 3 4 5 6 7 8 9   # Amendment A (GPU)
python -m rulkd.evaluate_test --out ../results                            # test set, runs once only
python -m rulkd.reference --out ../results                                # MLP and GBT, window 30 (CPU)
python -m rulkd.families  --out ../results --seeds 0 1 2 3 4 5 6 7 8 9   # Amendment B (GPU)
python -m rulkd.reference --out ../results --window 60 --save-models      # MLP and GBT, window 60 (CPU)
python -m rulkd.padding_control   --out ../results                        # validation only
python -m rulkd.evaluate_families --out ../results                        # Amendment B test set, once only
python -m rulkd.costs  --out ../results
python -m rulkd.costs  --out ../results --families --cpu-label "<your CPU>"
python -m rulkd.report --out ../results
python -m rulkd.report_families --out ../results
python -m rulkd.teacher_search --out ../results --max-hours 11                # section 19 (GPU)
python -m rulkd.teacher_report --out ../results
python -m rulkd.teacher_extend --out ../results --max-hours 11                # section 20 (GPU)
python -m rulkd.teacher_extend_report --out ../results
python -m rulkd.age_control --out ../results --max-hours 11                   # section 21 (GPU)
python -m rulkd.teacher_age --out ../results --max-hours 11                   # section 22 (GPU)
python -m rulkd.fd003 --out ../results --max-hours 11                         # section 23 (GPU)
python -m rulkd.fd003_lr --out ../results --max-hours 11                      # section 24 (GPU)
python -m rulkd.fewer --out ../results --datasets FD001 --max-hours 11        # section 25, per subset (GPU)
python -m rulkd.fewer_test --out ../results --confirm-validation-recorded    # section 25 test set, once only
python ../poster/make_poster_figures.py                                       # poster figures from results/
```

GPU runs used a Kaggle Tesla T4 (main grid about 1.5 GPU-hours, Amendment A about 9, Amendment B
3.5, sections 19–24 about 9, section 25 about 18.6). Run names are hashes of their settings, so an interrupted run resumes where it stopped. The
evaluation scripts refuse to read a test set twice.

Files are stored byte-for-byte (`.gitattributes`), so the SHA-256 values recorded in the logs can be
checked on any platform.

## Licence

Code and records: MIT Licence (see `LICENSE`). C-MAPSS is NASA data and is not redistributed here.
