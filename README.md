# rul-kd: Optimized Transformer-Based RUL Prediction via Knowledge Distillation

Capstone project (Yash, 2026). Remaining-useful-life prediction on NASA C-MAPSS FD001 and FD002 with
Transformer encoders, knowledge distillation from a large teacher to small students, and a
pre-registered comparison with LSTM, MLP and gradient-boosted-tree models.

**Status:** experiments complete; paper in progress (`paper/draft.md` is a draft and not yet updated
with the model-family comparison). Every result is in `results/`; every finding is recorded in
`decision-log.md` (entries F-016 to F-020).

## The study

1. **Distillation (protocol sections 1–16).** A Transformer teacher (103,489 weights) and four students
   (18,625 to 985 weights). Each student is trained alone, with output distillation, with attention
   distillation, and (one size) with self-distillation from a twin of itself. Equal tuning effort for
   every arm, ten paired seeds, test set read once.
2. **Amendment A (section 17).** Ensemble teachers, and students trained on 25% and 50% of the engines.
3. **Amendment B (section 18).** Is a Transformer the right model? Sensor-attention Transformers at the
   same sizes, LSTMs at matched sizes, an MLP and a gradient-boosted tree, at windows 30 and 60, with
   a control for the padding of short engine histories.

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
```

GPU runs used a Kaggle Tesla T4 (main grid about 1.5 GPU-hours, Amendment A about 9, Amendment B
3.5). Run names are hashes of their settings, so an interrupted run resumes where it stopped. The
evaluation scripts refuse to read a test set twice.

Files are stored byte-for-byte (`.gitattributes`), so the SHA-256 values recorded in the logs can be
checked on any platform.

## Licence

Not yet chosen. C-MAPSS is NASA data and is not redistributed here.
