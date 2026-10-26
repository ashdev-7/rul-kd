# Training protocol — v1.1

Date: 2026-10-06. Capstone: "Optimized Transformer-Based RUL Prediction via Knowledge Distillation".

This file fixes every choice before any code is run. Nothing in it may be changed after the first tuning run without a dated entry in §16 saying what changed and why. For the one-week capstone it replaces `plan-of-action.md` v1.3, which describes a 17-week study. Reasons that cite "review n.m" refer to `literature-review/`.

**Reported quantities, and nothing else:** `rmse`, `score`, `params`, `size_mb`, `flops`, `inference_ms`.

---

## 1. What is being answered

1. How do accuracy (`rmse`, `score`) and cost (`params`, `size_mb`, `flops`, `inference_ms`) change as a Transformer RUL model is shrunk through four compression levels?
2. At each level, how much of the small model's accuracy comes from knowledge distillation, measured against the same small model trained alone with the same tuning effort?

Question 2 is included because a trade-off table without it cannot say what distillation contributed. Published RUL-distillation papers leave the student-alone baseline untuned (reviews 1.1, 1.2, 1.7).

## 2. Data

### 2.1 Files

NASA C-MAPSS, subsets FD001 and FD002. Six text files: `train_FD00x.txt`, `test_FD00x.txt`, `RUL_FD00x.txt`. Whitespace-separated, no header, 26 columns: `unit`, `cycle`, `op1`, `op2`, `op3`, `s1` … `s21`.

The loader asserts these counts and stops if any differs:

| File | Rows | Engines |
|---|---|---|
| `train_FD001` | 20,631 | 100 |
| `test_FD001` | 13,096 | 100 |
| `train_FD002` | 53,759 | 260 |
| `test_FD002` | 33,991 | 259 |

*Why assert:* several copies of C-MAPSS circulate on Kaggle; a wrong or re-processed copy must fail loudly.

### 2.2 Inputs

Fourteen sensors, in this order: `s2, s3, s4, s7, s8, s9, s11, s12, s13, s14, s15, s17, s20, s21`. Operating settings are not model inputs.

*Why:* the other seven sensors are constant or near-constant on FD001; this list is the one used by the distillation papers we compare with (reviews 1.1–1.4, 1.11). The settings are used only to assign regimes (§2.4); feeding them as inputs after per-regime scaling adds nothing.

### 2.3 Target

For a training engine whose last cycle is `n`, the label at cycle `t` is `min(n − t, 125)`. The network is trained on `label / 125`, so targets lie in [0, 1].

*Why 125:* the common cap; C-MAPSS's maintainers state that fault onset cannot be predicted from the data, only its evolution (review 3.7), so early-life RUL is not learnable. *Why divide:* an unscaled target of order 100 makes the first epochs spend their updates on the output bias.

### 2.4 Operating regimes

Each row gets the key `(round(op1), round(100·op2), round(op3))`. The code asserts 1 distinct key on FD001 and 6 on FD002, and that every key in the validation and test data occurs in the training split.

*Why:* this key separates the six flight conditions exactly (review 3.1) and needs no clustering, so it cannot differ between runs.

### 2.5 Scaling

For each regime and each sensor: `z = (x − mean) / std`, with `mean` and `std` computed **from the training-split engines of that seed only** (not validation, not test). Where `std < 1e-8`, `z` is set to 0.

*Why per regime:* on FD002 this choice alone lowers RMSE by 4.39 in 90 of 90 matched comparisons (review 3.1). *Why training split only:* statistics from validation or test engines leak information into training. *Why the floor:* some sensors are constant inside one regime.

### 2.6 Windows

- Window length 30, stride 1.
- A window ending at cycle `t` contains cycles `t − 29 … t`. If `t < 30`, the window is left-padded by repeating the engine's first row.
- Training and validation windows are made for every `t ≥ 20`.
- A test engine contributes exactly one window: the one ending at its last recorded cycle, padded the same way.
- The code asserts no test engine has fewer than 20 cycles. If the assertion fails, the minimum `t` is lowered to the shortest test length and the change is logged in §16.

*Why 30:* the value used by the papers we compare with. *Why pad from `t = 20`:* FD002 has test engines shorter than 30 cycles; the model must have seen padded windows in training or it meets them first at test time. *Why windows are built after the split (§3):* building windows first and then splitting puts overlapping windows of one engine on both sides (review 3.4).

## 3. Splits and seeds

- A seed `s` is an integer. The first batch uses `s = 0, 1, 2, 3, 4`.
- For seed `s`, the training engines are permuted with `numpy.random.default_rng(1000 + s)`; the first 80% (rounded down) are the training split and the rest the validation split. FD001: 80 / 20 engines. FD002: 208 / 52.
- The code asserts no engine id is in both splits.
- A seed fixes four things: the split, the weight initialisation (`torch.manual_seed(s)`), the order of mini-batches, and dropout masks.
- **The teacher with seed `s` teaches only students with seed `s`.** They share the split, so a teacher has never seen its student's validation engines.
- `torch.backends.cudnn.deterministic = True`, `benchmark = False`. The harness test in §12 checks that the same seed gives the same result twice.

*Why split by engine:* windows of one engine are near-copies of each other. *Why redraw per seed:* with 20 validation engines, which engines are held out is a large part of the run-to-run variation; fixing the split would hide it. *Why repeats at all:* seed-to-seed spread on C-MAPSS is 0.2–0.7 RMSE (reviews 1.6, 4.6, 4.7), as large as most differences between distillation methods.

## 4. Models

### 4.1 Architecture (identical design at every size)

Input: tensor of shape (batch, 30, 14).

1. `Linear(14, d)`.
2. Add a learned positional embedding of shape (30, d), initialised from N(0, 0.02²).
3. `L` encoder blocks, pre-norm. Each block:
   - `x = x + Dropout(MHA(LayerNorm(x)))`, where `MHA` is `torch.nn.MultiheadAttention(d, h, dropout=0.0, batch_first=True)`;
   - `x = x + Dropout(Linear(f, d)(Dropout(GELU(Linear(d, f)(LayerNorm(x))))))`, with `f = 2d`.
4. Final `LayerNorm(d)`.
5. Mean over the 30 positions.
6. `Linear(d, 1)`. No output activation.

All other initialisation is PyTorch's default. The dropout rate `p` is a tuned setting (§6). Dropout inside the attention weights is always 0.

*Why pre-norm:* trains stably without a long warm-up at these depths. *Why `f = 2d`:* keeps the feed-forward part from dominating the parameter count in the smallest models. *Why mean pooling:* no extra parameters and no dependence on one position; the positional embedding lets the model weight recent cycles. *Why no attention dropout:* the attention maps are used as a distillation signal (§5.3) and must be the actual probabilities.

### 4.2 Sizes

`params = 48d + 1 + L·(8d² + 11d)`.

| Name | d | L | h | params | Shrink factor |
|---|---|---|---|---|---|
| Teacher `T` | 64 | 3 | 4 | 103,489 | 1 |
| Student `A` | 32 | 2 | 4 | 18,625 | 5.6 |
| Student `B` | 16 | 2 | 2 | 5,217 | 19.8 |
| Student `C` | 16 | 1 | 2 | 2,993 | 34.6 |
| Student `D` | 8 | 1 | 2 | 985 | 105.1 |

A unit test asserts each count.

*Why these:* one design scaled down, so that size is the only thing that changes between compression levels (review 8.1). The range (about 5× to 100×) brackets the ratios in the RUL-distillation literature (about 5× to 13×) and goes far enough below for accuracy to break. *Why a 100k teacher:* larger Transformers do not score better on C-MAPSS under honest protocols (reviews 3.3, 3.5, 4.6), and training time grows.

## 5. Training arms

### 5.1 `alone`

Loss: `MSE(ŷ, y)` on the scaled target.

### 5.2 `kd_out` — output distillation

Loss: `(1 − α)·MSE(ŷ_S, y) + α·MSE(ŷ_S, ŷ_T)`.

`ŷ_T` is the teacher's raw scaled output on the same window, computed during training with the teacher in `eval()` mode under `torch.no_grad()`.

*Why this form:* it is the standard one for a scalar output. A temperature is omitted because for squared error it cancels exactly (review 1.6).

### 5.3 `kd_attn` — output plus attention distillation

Loss: `(1 − α*)·MSE(ŷ_S, y) + α*·MSE(ŷ_S, ŷ_T) + β·L_attn`, where `α*` is the value chosen for `kd_out` at that size and dataset.

`L_attn`: take the attention weights of the **last** encoder block of each model, averaged over heads. Each is a 30 × 30 matrix whose rows sum to 1. `L_attn` is the KL divergence from the teacher's row to the student's row, `Σ_j p_T(j)·log(p_T(j) / p_S(j))`, averaged over the 30 rows and over the batch. A constant 1e-8 is added inside the logarithms.

*Why attention:* it is the feature-level signal with the largest reported effect in RUL distillation (review 1.2), and the maps are 30 × 30 at every model size, so no adapter layer is needed (adapters add parameters and settings of their own; reviews 5.1, 7.2). *Why the last block:* students `C` and `D` have one block, so "last" is the only layer defined for all pairs. *Why KL:* each row is a probability distribution. *Why head-averaged:* teacher and students have different numbers of heads.

### 5.4 `self` — no-teacher check (student `B` only)

A second student `B` is trained with the `kd_out` loss, its "teacher" being the `alone` student `B` of the same seed. It uses the `α*` chosen for `kd_out` at size `B`, the same split, and initialisation seed `100 + s`.

*Why:* teacher-free procedures in published tables recover much of the gain attributed to large teachers (reviews 1.1, 1.2, 1.11). If `self` matches `kd_out`, the large teacher is not what helps.

## 6. Optimisation (identical for every model and arm)

| Item | Value | Why |
|---|---|---|
| Optimiser | AdamW, β = (0.9, 0.999), ε = 1e-8 | Standard for Transformers; decoupled weight decay makes the regularisation setting meaningful |
| Batch size | 256, shuffled each epoch, last partial batch kept | As in the comparison papers |
| Learning-rate schedule | linear warm-up from 0 over the first 3 epochs, then constant | Attention layers are unstable at full rate from the first step; a decaying schedule would interact with early stopping |
| Gradient clipping | global norm 1.0 | Guards the smallest models against rare large steps |
| Maximum epochs | 60 | |
| Early stopping | validation RMSE checked after every epoch; stop after 10 epochs without improvement; restore the best epoch's weights | One stopping rule for every arm; the best-validation checkpoint is the model |
| Over-fitting record (v1.1) | at each new best epoch, the training RMSE of the kept model is computed with dropout off (`train_rmse_eval`), the same way as validation RMSE | Shows the true gap between training and validation error of the model that is actually used; the archived work never recorded it |
| Precision | 32-bit floats, no mixed precision | Determinism; the models are small |
| Tuned settings | learning rate, dropout, weight decay (§7) | |

Validation RMSE is computed over **all** validation windows, in cycles (prediction × 125, clipped to [0, 125]).

*Why all windows:* with 20 validation engines, one window per engine would be too noisy to select on. The same rule applies to every arm.

## 7. Tuning (validation only, seed 0 only)

Every model and arm receives the same number of trials. The test files are not loaded in tuning mode.

**Step 1 — `alone` (and the teacher), 12 trials.**
- 1a: learning rate ∈ {1e-3, 3e-4, 1e-4} × dropout ∈ {0.0, 0.1, 0.3}, weight decay 1e-4. Pick the best.
- 1b: at that learning rate and dropout, weight decay ∈ {0, 1e-4, 1e-3, 1e-2}. Pick the best. (The 1e-4 trial is the one already run.)

**Step 2 — `kd_out`, 4 trials.** Learning rate, dropout and weight decay as chosen for `alone` at that size. α ∈ {0.25, 0.5, 0.75, 1.0}. Pick the best; call it `α*`.

**Step 3 — `kd_attn`, 4 trials.** As step 2 with `α*` fixed. β ∈ {0.1, 0.3, 1, 3}.

Ties are broken towards the lower learning rate, then the lower dropout, then the smaller weight decay, α or β.

*Why this range (v1.1):* a 100k-weight model memorises 80 engines within a few epochs at learning rate 1e-3 without dropout (§16). A slower rate and stronger dropout are the standard remedies; they are offered to every model alike, and the validation score decides. Dropout stops at 0.3 because higher values hid the gap in the archived work without improving validation error.

*Why the weight-decay sweep for `alone`:* in linear regression, same-data distillation is exactly a change of regularisation and helps only a mis-regularised model (review 5.5). The fair comparator for a distilled student is therefore a student whose regularisation has been searched. *Why the distilled arms inherit the baseline's settings:* it gives distillation the benefit of the baseline's search plus its own; if distillation still does not win, the result cannot be blamed on under-tuning it. *Why seed 0 only:* budget. The chosen settings are then frozen for all seeds.

After step 3 the chosen settings are written to `configs_frozen.json` and its SHA-256 is recorded. Final runs refuse to start if the file's hash has changed.

## 8. Final runs

For each dataset and each seed, in this order:

1. Teacher `T`.
2. `alone` for `A`, `B`, `C`, `D`.
3. `kd_out` for `A`, `B`, `C`, `D`.
4. `kd_attn` for `A`, `B`, `C`, `D`.
5. `self` for `B`.

A seed-0 final run whose settings equal a tuning run is not repeated; its result file is reused.

## 9. Evaluation on the test set

Run by a separate script, once, after all final runs exist.

- Input: the last window of each test engine (§2.6).
- Prediction: network output × 125, clipped to [0, 125].
- Truth: `min(RUL from RUL_FD00x.txt, 125)`.
- `rmse = sqrt(mean((prediction − truth)²))` over test engines.
- `score = Σ (exp(−e/13) − 1)` for `e < 0`, `Σ (exp(e/10) − 1)` for `e ≥ 0`, with `e = prediction − truth`, summed over test engines.

*Why capped truth:* the model is trained never to output more than 125; uncapped truth would charge every arm equally for something none was trained to do. It is also the convention of the papers we compare with. *Why clip predictions:* a prediction outside [0, 125] is known to be wrong before any data are seen. *Why once:* choosing anything after seeing test numbers is how optimistic results are made (reviews 2.6, 3.2, 1.11).

## 10. Cost measurements

Measured once per model size (they do not depend on the arm or the seed).

| Quantity | Exact definition |
|---|---|
| `params` | Number of trainable scalars: `sum(p.numel() for p in model.parameters())` |
| `size_mb` | Size in bytes of the file written by `torch.save(model.state_dict(), path)` in 32-bit floats, divided by 1,048,576 |
| `flops` | 2 × the number of multiply–accumulate operations in one forward pass of one window, counted analytically (formula below) |
| `inference_ms` | Time for one forward pass of one window, as below |

**`flops` formula.** With T = 30: `MACs = 14·T·d + L·(8·T·d² + 2·T²·d) + d`. This counts the input projection, the four d × d attention projections, the two attention matrix products, the two feed-forward layers and the output layer. Normalisation, activations, softmax and bias additions are not counted. A unit test asserts:

| Model | MACs | `flops` |
|---|---|---|
| `T` | 3,321,664 | 6,643,328 |
| `A` | 620,192 | 1,240,384 |
| `B` | 187,216 | 374,432 |
| `C` | 96,976 | 193,952 |
| `D` | 33,128 | 66,256 |

*Why analytic:* profiling libraries disagree with each other and several miscount attention layers. A written formula can be checked by a reader.

**`inference_ms` procedure.** CPU, `torch.set_num_threads(1)`, model in `eval()` mode under `torch.inference_mode()`, input a fixed random tensor of shape (1, 30, 14) in 32-bit floats. 100 warm-up calls, then 1,000 calls timed individually with `time.perf_counter()`; take the median. Repeat this five times; report the median of the five medians. All five models are measured back to back in one session. The processor name and PyTorch version are stored with the result.

*Why batch 1 on one CPU thread:* that is how a monitoring device makes a prediction. On a GPU, models this small measure launch overhead, not computation.

## 11. Order of work and gates

| Step | What | Gate (must pass to continue) |
|---|---|---|
| 1 | Harness and unit tests (§12) | All tests pass |
| 2 | One training run of `T` and one of `D` on each dataset, timed | Seconds per run recorded; projected total computed (§13) |
| 3 | Teacher tuning, both datasets | **Sanity gate**, on validation RMSE of the best teacher: FD001 ≤ 18 and FD002 ≤ 22, and each at most half the RMSE of a constant predictor (the mean training label). An FD002 value above 28 means the scaling is wrong: stop and fix |
| 4 | Teacher final runs, all seeds | — |
| 5 | Tuning steps 1–3 for all students | Settings frozen and hashed |
| 6 | Final runs (§8) | Every expected result file exists |
| 7 | Test evaluation (§9) and cost measurements (§10) | — |
| 8 | Tables and plots (§14) | — |

The sanity gate uses validation data only, so the test set stays untouched.

## 12. Harness rules and unit tests

- Every run writes one JSON file named `{dataset}_{model}_{arm}_s{seed}_{hash}.json` (see §16) containing the full settings, seed, epochs run, best epoch, training and validation RMSE per epoch, device, library versions and wall time. Its best-epoch weights are saved beside it.
- A run whose file exists is skipped, so an interrupted session loses at most one run.
- At the end of every session the results folder is archived to persistent storage.
- No number is typed into a table by hand; tables are built from the JSON files.

Unit tests:
1. Row and engine counts of the six files (§2.1).
2. No engine in two splits.
3. Scaling statistics change if and only if the training split changes.
4. Label of the last training window of an engine is 0; of a window 200 cycles before failure is 1.0 after scaling.
5. Padding: a window with `t = 20` has its first 10 rows equal to the engine's first row.
6. Parameter counts (§4.2) and MACs (§10).
7. Attention rows sum to 1 within 1e-5; `L_attn` of a model with itself is 0.
8. `kd_out` with α = 0 gives a loss equal to `alone`.
9. Two runs with the same seed give identical validation RMSE at every epoch.
10. Tuning mode cannot open a test file.

## 13. Budget and what gets cut

Planned runs (v1.1): teacher 24 tuning + 10 final; students 160 tuning + 120 final; `self` 10. About 325, about 295 after reuse of seed-0 runs.

After step 2 of §11, projected GPU-hours = Σ (runs × measured time). Six hours of the 30 are held in reserve.

- Projected ≤ 12 h: extend to seeds 5–9 (ten repeats).
- Projected 12–24 h: proceed as written.
- Projected > 24 h: cut in this order until it fits — (1) student `C`; (2) β fixed at 1 (no step 3 sweep); (3) the `self` arm; (4) maximum epochs 40.

The number of seeds is never reduced below five, and the `alone` arm is never cut.

*Why this order:* `C` sits between `B` and `D` and the trade-off curve survives without it. The seeds and the baseline are what make any difference believable.

## 14. What is reported

**Table 1 (one per dataset).** One row per model and arm. Columns: `model`, `arm`, `rmse`, `score`, `params`, `size_mb`, `flops`, `inference_ms`. `rmse` and `score` are the mean over seeds, with the sample standard deviation in `rmse_sd` and `score_sd`.

**Table 2 (one per dataset).** For each student size and each distilled arm: the per-seed difference in `rmse` from `alone` (same seed), its mean, a 95% bootstrap interval over seeds (10,000 resamples), and in how many seeds the distilled model was better.

**Plots.** `rmse` against `params` (log scale) with one line per arm and error bars of one standard deviation; `rmse` against `inference_ms`.

**Wording fixed in advance.**
- "Distillation helps at this size" only if the mean difference is ≤ −0.3 RMSE and the interval excludes 0.
- Otherwise: "no detectable effect at this size".
- If the teacher's mean `rmse` is not lower than a student's `alone` mean by more than that student's standard deviation, that size is labelled "nothing to distil".

*Why 0.3:* below that, a difference is smaller than the seed spread reported anywhere in the literature for models of this size.

## 15. Expected results (written before any run)

| Item | Expectation |
|---|---|
| Teacher `rmse` | 12.5–14 on FD001; 14–17 on FD002 |
| `A`, `B` alone | within about 1 of the teacher |
| `D` alone | 1–3 worse than the teacher |
| `kd_out` minus `alone` | within ±0.3 |
| `kd_attn` minus `alone` | 0 to −0.8, mainly for `C` and `D` |
| `self` minus `kd_out` (size `B`) | within ±0.3 |
| `inference_ms` | falls far less than `params` (roughly 1.5–4× from `T` to `D`) |

These are predictions, kept here so that the report can say which ones failed.

## 16. Change log

| Date | Change | Reason |
|---|---|---|
| 2026-10-06 | v1.0 written | — |
| 2026-10-06 | Result files are named `{dataset}_{model}_{arm}_s{seed}_{hash}.json`, without `{stage}` (§12). Made before any tuning run | The hash covers every setting, so a seed-0 final run that equals a tuning run resolves to the same file and is reused automatically (§8), with no separate bookkeeping |
| 2026-10-06 | **v1.1, before any tuning run.** (1) Step 1a grid widened from 2 × 2 to 3 × 3: learning rate 1e-4 and dropout 0.3 added, for every model. (2) `train_rmse_eval` recorded at the best epoch. (3) Planned runs about 325 | A local check run (teacher, FD001, seed 0, learning rate 1e-3, dropout 0, CPU; not part of the results) reached its best validation RMSE of 14.83 at epoch 4 and then over-fitted: training RMSE 4.1, validation 16.9 by epoch 14. The archived work showed the same for a teacher of this size. The original grid's gentlest setting might not have been gentle enough to give the teacher a fair chance |
| 2026-10-06 | Confirmed on the local copy of the data: row and engine counts of §2.1 are correct; 1 regime on FD001 and 6 on FD002; no test engine shorter than 20 cycles. Windows per seed-0 split: FD001 14,820 training / 3,911 validation; FD002 39,021 / 9,798. A constant predictor scores 41.9 (FD001) and 41.8 (FD002) validation RMSE, so the sanity gate's "half the constant predictor" is about 20.9 | Facts the protocol had stated from memory or left to the code |
| 2026-10-21 | Harness only, before any tuning run; no protocol rule changed. (1) `grid.py --stage timing` carries out §11 step 2: one run of `T` and one of `D` per dataset with the first step-1a setting (learning rate 1e-3, dropout 0, weight decay 1e-4), so both runs are reused by tuning, then prints the projected GPU-hours of §13. (2) `--max-hours`: no new run starts after that many hours, so a Kaggle session (12-hour limit) always ends with its results saved; the next session restores them and skips finished runs (§12). (3) The per-epoch training loss is summed on the GPU instead of being copied to the CPU after every batch; this only changes the floating-point summation order of the logged training RMSE, not the loss, the gradients or the validation RMSE used for selection | Kaggle sessions are limited to 12 hours and can lose their output if killed; a copy to the CPU after every batch makes the GPU wait at each step |
| 2026-10-22 | **v1.2: Amendment A (§17), written after the validation results of the main grid and before any amendment run; no test file had been opened.** Two conditions added: A1 ensemble teachers (an average of five large teachers, and as its teacher-free counterpart an average of five students of the student's own size); A2 students trained on a fraction (25%, 50%) of the training engines with the full-data teacher. Nothing in §1–§15 changes; every main-grid run stands | On validation, the tuned teacher is worse than every student on both subsets (decision log F-014), so the main grid can only show "nothing to distil". The literature's answers to a teacher with no advantage are to give the teacher something the student lacks: an ensemble (Hinton et al., review 6.5; reviews 1.7, 1.11, 3.3) or more data than the student (reviews 6.5, 6.7). Each comes with its teacher-free counterpart (reviews 6.2, 6.5). Remedies not adopted, and why, are in decision log D-035 |
| 2026-10-22 | Harness for §17, before any amendment run: optional settings `init` (initialisation seed) and `frac` (engine fraction) enter the run-name hash only when set, so all 438 main-grid names are unchanged (checked on every downloaded result file); a teacher may be several runs joined by `+`, averaged in output and attention; `rulkd/amend.py` runs §17 in its stated order. Unit tests 12–16 added (21 in all, pass) | Implements §17 without touching any main-grid result |
| 2026-10-22 | Reporting for §17, before any amendment run finished: `evaluate_test.py` covers main grid and amendment in one pass, refuses to start while any run or ensemble member is missing, scores ensembles directly (validation RMSE computed for them), writes atomically; `costs.py` measures ensembles as deployed (five members in sequence); `report.py` adds a `condition` column, Table 3 (ensemble gaps) and figures for paired effects and engine fraction. Rehearsed end to end on throwaway 1-epoch runs (verification record §8.6) | Implements §17.3 reporting |
| 2026-10-23 | `inference_ms` procedure (§10) changed from "each model's five rounds back to back" to **interleaved rounds**: 21 rounds; in each, every model (five sizes and five ensembles) is timed once — 100 warm-up calls, 1,000 timed calls, median — in a fresh random order (fixed seed); reported value is the median of the 21 round medians, with the interquartile range of the round medians. CPU model name stored with the result (`--cpu-label`). Decided after two block-wise measurements on the laptop (Intel i5-11400H) disagreed by up to 1.9× for the same model (D 0.32 vs 0.61 ms; ET 5.6 vs 9.8 ms) while background sync was running; both kept as `results/costs_run1.json` / `costs_run2.json`. Accuracy results are untouched | Block-wise timing lets a change of machine speed fall on whichever model is being measured; interleaving spreads it over all models, and more rounds give a usable spread |
| 2026-10-23 | **v1.3: Amendment B (§18) approved by Yash and in force, before any §18 code or run.** The DRAFT marker in §18 is replaced by this row; the section's text is otherwise unchanged from the draft recorded in decision log D-042 | Yash's instruction that the paper give a tested reason for using a Transformer (D-040, D-041) |
| 2026-10-23 | Harness for §18; no protocol rule changed. Written 03:13 IST, one minute after the first §18 kernel (`ashdev07/rulkd-families-1`, version 1) was pushed at 03:12; all code below was final and tested before the push. (1) `data.py`: window length is a parameter (default 30; existing behaviour unchanged). (2) `model.py`: `SensorTransformer` and `RULLSTM` (§18.2), `build(name, dropout, window)`, analytic MACs for both. (3) `train.py`: optional key `window` enters the run-name hash only when set (all earlier names unchanged); distillation refused outside the time-attention Transformers. (4) `families.py`: tunes every §18 configuration (§7 step 1), freezes and hashes the settings in `configs_frozen_families.json`, then runs seeds 0–9; finals and evaluation read the configuration list from the frozen file. (5) `reference.py --window 60 --save-models`: saves MLP/GBT models without reading the test set. (6) `evaluate_families.py`: one test read for all §18 rows into `test_metrics_families.csv`; refuses while any run is missing and refuses a second time. (7) Kaggle notebook: `CUBLAS_WORKSPACE_CONFIG=:4096:8` set before CUDA starts; a failing unit test now stops the notebook before any run. Tests 17–28 added (67 pass locally, 3 GPU-only tests run on Kaggle first). Existing results reproduce under the new code (verification record §8.9) | §18 needs a second window length and two model families; the GPU determinism of LSTMs requires the cuBLAS setting |
| 2026-10-23 | **§18.4 item 6 added (analysis only; no run changes).** Written after the window-60 MLP and GBT seed-0 tuning values on validation were seen (FD001 GBT 9.67, MLP 9.52 against 12.61 / 12.34 at window 30), before any §18 GPU result was read and before any §18 test read. Item 6, padding control for C2: (a) on validation, every C2 pair is also compared on the windows whose end cycle is ≥ 60, where neither length is padded (window-30 MLP and GBT are refitted from their frozen settings for this, which is deterministic and checked against their stored validation RMSE); (b) on test, for the pairs whose both windows are new (`SA`, `SD`, `LM`, `LS`), C2 is also reported on the test engines with at least 60 cycles; for this, `evaluate_families.py` stores per-engine test predictions in the same single read. Same interval method and wording as C2; reported beside C2, not instead of it | Under §2.6 a window ending at cycle t < W is left-padded with W − t copies of the first row; no two consecutive raw rows are identical in either subset (checked: 0 of 20,531 and 0 of 53,499), so the padding tells the model the engine's age t exactly whenever t < W. At W = 60 this holds for 21.4% / 21.3% of training and validation windows (5.3% at W = 30) and for 12 of 100 / 38 of 259 test engines. A window-60 gain therefore mixes a longer view of the trend with knowing the age; (a) and (b) separate the two where the design allows |
| 2026-10-23 | **v1.4: Amendment C (§19) approved by Yash and in force, before any §19 code or run.** The DRAFT marker in §19 is replaced by this row; the section's text is otherwise unchanged from the draft. No test file is opened by §19 | Route A of D-045; Route B (pretrained teacher) not taken because of variables that could only be discovered while running (D-046) |
| 2026-10-23 | Harness for §19, before any §19 run; one clarification. (1) **Clarification of §19.3:** steps 2 and 3 are judged together with the previous step's best run (weight decay 1e-2; no noise), which the section names as their reference point; this is how §7 step 1b treats its already-run 1e-4 trial. Without it a step could only move away from the previous best even when that was worse. (2) `noise` is an optional setting that enters the run name only when set (all earlier names unchanged); noise is drawn from the device's global generator, seeded by the run's seed, after each batch is indexed and before any forward pass. (3) `rulkd/teacher_search.py` (search, freeze with SHA-256, seeds 1–5, time guard, resume by name) and `rulkd/teacher_report.py` (the §19.5 rule, written before any result). (4) Unit tests 32–38. (5) With noise off, the changed `train.py` reproduces the committed version exactly: 4 runs (T and D, FD001 and FD002, 3 epochs, CPU) give identical names, histories and byte-identical weights | §19.7 |
| 2026-10-24 | Record only, after the §19 run; no rule changed. Measured compute replaces the §19.7 estimate: kernel `ashdev07/rulkd-teacher-1` v1 (Tesla T4) ran all 190 runs in one session, "done: 190 new runs in 170.9 min" (2.85 GPU-hours against the 11.5 h upper bound); 7 of 190 runs reached the 200-epoch cap | §19.7 asks for measured times after the first session |
| 2026-10-24 | **v1.5: Amendment D (§20) approved by Yash and in force, before any §20 code or run.** The DRAFT marker in §20 is replaced by this row; the section's text is otherwise unchanged from the draft (one sentence added before approval: seeds 6–9 were run in §7, §17, §18 at other settings) | §19's grid did not bracket the optimum (N-078); Yash: "do anything just get this shit done" (D-049) |
| 2026-10-24 | Harness for §20, before any §20 run; no rule changed. (1) `rulkd/teacher_extend.py`: starts from `configs_frozen_teacher.json` (hash checked), edges taken from `teacher_search`'s own grid constants, ladders and order as §20.3–20.4, selection score = mean of seeds 0–2 through the §19 run names (all 30 start runs exist), settings and every ladder step frozen with SHA-256 in `configs_frozen_extend.json` before confirmation, seeds 6–10, time guard, resume by name. (2) `rulkd/teacher_extend_report.py`: the §19.5 rule through `teacher_report.decide`, unchanged. (3) Unit tests 39–44. No change to `train.py`, `grid.py` or `teacher_search.py` | §20.7 |
| 2026-10-24 | Record only, after the §20 run; no rule changed. Measured compute: kernel `ashdev07/rulkd-extend-1` v1 (Tesla T4) ran 203 runs in one session, "done: 203 new runs in 170.1 min" (2.84 GPU-hours against the 14.7 h upper bound); 0 of 203 runs reached the 200-epoch cap | as the §19 row above |
| 2026-10-24 | **v1.6: Amendment E (§21) approved by Yash and in force, before any §21 code or run.** Control of the engine's age: the four students at their §20 settings, seeds 6–10, with the cycle number as an extra input; decision rule §21.4 | Before Route B, separate "knowing the age" from "learning from the teacher" (review 4.7 item 2, N-082); Yash: "go forward with this" (D-050) |
| 2026-10-24 | Harness for §21, before any §21 run; no rule changed. `data.add_age`/`prepare(age=)`, `model.build(n_inputs=)`, optional run key `age` in `train.py` (names and results unchanged when unset: checked byte for byte against the code before §21), `add_noise` leaves the cycle-number column clean, `rulkd/age_control.py`, unit tests 45–52 | §21.6 |
| 2026-10-24 | Record only, after the §21 run; no rule changed. Measured compute: kernel `ashdev07/rulkd-age-1` v1 (Tesla T4), "done: 40 new runs in 31.3 min" (0.52 GPU-hours against the §21.3 estimate of about 31 minutes); 0 of 40 runs reached the 200-epoch cap | as the §19 and §20 rows |
| 2026-10-24 | **v1.7: Amendment F (§22) approved by Yash and in force, before any §22 code or run.** The teacher at its §20 setting, seeds 6–10, with the cycle number as an extra input, judged against the §21 age-given students by the §19.5 rule | §21 compared age-given students with a teacher without age (§21.7); Yash: "okay continue" in reply to my proposal to give the teacher the age input too (D-051) |
| 2026-10-24 | Harness for §22, before any §22 run; no rule changed. `rulkd/teacher_age.py` (driver + §22.4 report through the unchanged §19.5 code), builder entry, unit tests 53–56; no change to the training code | §22.6 |
| 2026-10-24 | Record only, after the §22 run; no rule changed. Measured compute: kernel `ashdev07/rulkd-tage-1` v1 (Tesla T4), "done: 10 new runs in 10.8 min" (0.18 GPU-hours against the §22.3 estimate of about 10 minutes); 0 of 10 runs reached the 200-epoch cap | as the §19–§21 rows |
| 2026-10-25 | **v1.8: Amendment G (§23) approved by Yash and in force, before any §23 code or run.** The §19–§22 chain (search, extension, age arm) on FD003, same models and 14 sensors, decision rules §23.4 | Whether the FD001/FD002 result is a property of those subsets; Yash: "yes, lets go for fd003 - make sure this has no loose ends at all" (D-052) |
| 2026-10-25 | Harness for §23, before any §23 run; no rule changed. `data.EXPECTED` FD003 row, optional subset argument in the §19/§20 plan functions (defaults unchanged: checked against the code before §23), `rulkd/fd003.py`, builder entries, unit tests 57–62; no change to the training code | §23.7 |
| 2026-10-25 | Record only, after the §23 run; no rule changed. Measured compute: kernel `ashdev07/rulkd-fd003-1` v1 (Tesla T4), "done: 233 new runs in 139.9 min" (2.33 GPU-hours against the §23.6 estimate of about 3); 2 of 233 runs reached the 200-epoch cap (seed-0 search trials, not chosen) | as the §19–§22 rows |
| 2026-10-25 | **v1.9: Amendment H (§24) approved by Yash and in force, before any §24 code or run.** The learning-rate ladder continued (1e-2 … 5e-2) for every FD003 student whose step-2 learning rate is 5e-3, selected with the cycle number on seeds 0–2, confirmed on seeds 6–10; decision rule §24.3 | F-025: `D` and `B` ended at the top of the learning-rate ladder; my recommendation to settle this before any distillation; Yash: "continue" (D-053) |
| 2026-10-25 | Harness for §24, before any §24 run; no rule changed. `rulkd/fd003_lr.py`, builder entry, unit tests 63–68; no change to any earlier module | §24.5 |
| 2026-10-25 | Record only, after the §24 run; no rule changed. Measured compute: kernel `ashdev07/rulkd-fd003lr-1` v1 (Tesla T4), "done: 31 new runs in 13.3 min" (0.22 GPU-hours against the §24.2 estimate of about 30 minutes); 0 of 31 runs reached the 200-epoch cap | as the §19–§23 rows |
| 2026-10-25 | **v2.0: Amendment I (§25) approved by Yash and in force, before any §25 code or run.** Students trained on 10 / 25 / 50% of the engines, re-tuned at each fraction, against distillation from a full-data teacher, a same-fraction teacher and a same-size full-data teacher; FD001–FD003; decision rules §25.5; one test read §25.6 | F-016 A2 was the only distillation gain; Yash: "why dont we double down on this thing then, that student needs less data here", "we can go full" (D-054) |
| 2026-10-25 | Harness for §25, before any §25 run; no rule changed. `rulkd/fewer.py`, `rulkd/fewer_test.py`, builder entry, unit tests 69–77; no change to any earlier module | §25.8 |
| 2026-10-26 | Record only, after the §25 runs; no rule changed. Measured compute: kernels `ashdev07/rulkd-fewer-fd001` / `-fd002` / `-fd003` v1 (Tesla T4), 297.2 + 572.1 + 243.8 min = 18.55 GPU-hours against the §25.4 estimate of 10–13 (the estimate scaled 60-epoch §17 times and was too low); 175 of 2,844 runs reached the 200-epoch cap. Report-only addition after the runs: `fewer.report(..., padding="reuse")` for the combined three-subset report | as the §19–§24 rows |

## 17. Amendment A (v1.2, 2026-10-22) — a teacher that has something to give

Written after the main grid's validation results (F-014) and before any run below; the test set had not been opened. Every rule of §2–§10 applies unless stated here. Settings are the frozen ones of the main grid (`configs_frozen.json`, hash unchanged); nothing below is tuned.

### 17.1 A1 — ensemble teachers

For each dataset and seed s (same split as the main grid):

- **`ET` (ensemble of large teachers):** the mean output of five teachers `T`: the main grid's teacher of seed s and four more trained identically except for the initialisation seed, `1000·k + s` for k = 1…4. Its attention map is the mean of the members' head-averaged last-block maps (rows still sum to 1).
- **`ES_m` (ensemble of students, teacher-free):** for each student size m, the mean of five `alone` students of size m: the main grid's `alone` run of seed s and four more with initialisation seeds `1000·k + s`.
- **Distilled students:** each student m trained with `kd_out` and `kd_attn` (its frozen α, β) from `ET` (arms `kd_out_ET`, `kd_attn_ET`) and from `ES_m` (arms `kd_out_ES`, `kd_attn_ES`).
- **Ensembles scored directly** on validation and test as rows of their own (`ET`, `ES_m`), since an ensemble is also a deployable alternative of 5× the cost.

*Why five members:* the number used for deep ensembles in review 3.6 and within the range of the multi-teacher RUL papers (three to five, review 1.7). *Why the teacher-free ensemble of the student's own size:* if it teaches as well as the ensemble of large teachers, the teachers did not need to be large (reviews 1.7, 6.2, 6.5); it is the matched ingredient of Hinton et al. *Why initialisation seeds 1000·k + s:* distinct from the main grid (s) and the `self` arm (100 + s).

### 17.2 A2 — students with fewer training engines

For each dataset, seed s and fraction f ∈ {0.25, 0.5}: the student's training engines are the first ⌈f · n⌉ engines of a permutation (seed `2000 + s`) of seed s's training engines (n = 80 on FD001, 208 on FD002). Validation engines, scaling statistics and the teacher are those of the full split of seed s. Each student size is trained `alone`, with `kd_out` and with `kd_attn` from the main grid's teacher `T` of seed s, using the frozen settings.

*Why:* this is the condition in which a teacher holds information the student's labels do not, and in which distillation is predicted to help (Hinton et al. with 3% of the data, review 6.5; distillation is a low-data technique, review 6.7). It is also the practical case in prognostics, where few run-to-failure histories exist. *Why the full split's scaling statistics:* teacher and student must see identical inputs; the statistics use sensor readings only, no labels, which a fleet operator would have for every engine. *Why frozen settings:* no budget to re-tune per fraction; applied identically to every arm, so comparisons within a fraction stay fair; stated as a limitation.

### 17.3 Order, budget, reporting

- Order: A1 teachers and student ensembles, then A1 distilled students, then A2 at f = 0.25, then f = 0.5. A session stopped by the time guard resumes in this order. A2 at 0.5 is the first thing cut if time runs short.
- Runs: A1 80 + 320 + 320; A2 480. About 1,200, estimated 6–10 GPU-hours.
- The single test evaluation (§9) waits for every run of the main grid and of this amendment; it covers all rows at once.
- Reporting: Table 1 and Table 2 of §14 for each condition (main; A1 with `ET`; A1 with `ES`; A2 at each fraction). Before interpreting an ensemble teacher, report its gap over a single member and over the student alone (review 3.6); where `ET` is not better than the student alone by more than the student's seed spread, the label "nothing to distil" of §14 applies to it too.

### 17.4 Expected results (written before any amendment run)

| Item | Expectation |
|---|---|
| `ET` minus single `T` (validation) | −0.3 to −1.0 |
| `ET` against `D alone` | still not better on FD002; within ±0.5 on FD001 |
| `ES_m` minus its member | −0.3 to −0.8 |
| `kd_out_ES` / `kd_attn_ES` minus `alone` | −0.1 to −0.5, i.e. at least as large as from `ET` |
| A2, f = 0.25: student `alone` minus full-data `alone` | +1 to +3 (worse) |
| A2, f = 0.25: `T` better than the student alone | yes, on both subsets |
| A2, f = 0.25: `kd_out` / `kd_attn` minus `alone` | −0.3 to −1.0; smaller at f = 0.5; about 0 at f = 1 (main grid) |

## 18. Amendment B (v1.3, 2026-10-23) — is a Transformer the right model for this problem?

**Status: in force from 2026-10-23 (approved by Yash; §16 row of that date).** Decision log D-040, D-041.

Written after the test evaluation of the main grid, Amendment A and the reference rows (F-016, F-017). **What is already known, and so not blind:** the test RMSE of the window-30 time-attention Transformers (`T`, `A`–`D`), the window-30 MLP and the window-30 gradient-boosted tree. Every other configuration below is new; its test results are read once, after all its runs exist. Every rule of §2–§10 applies unless stated here.

### 18.1 Question

Under the pipeline of §2–§9 and the tuning budget of §7, on FD001 and FD002:

1. Is the best Transformer more accurate than the best non-Transformer model?
2. Do the two conditions under which fully read sources measured an advantage for attention models change the answer?
   - **Attention across sensors** instead of across time steps. DAST's ablation (review 4.1; 10 runs, FD002): sensor-attention encoder alone 16.11 ± 0.35 against time-attention encoder alone 16.47 ± 0.39. MDSA (review 4.5; 30 runs per setting): multi-head attention across sensors in front of an LSTM improves the LSTM by 0.99 / 0.74 / 1.21 / 0.04 on FD001–FD004, while attention across time steps adds little and "becomes worse" on FD002/FD004. Our Transformer (§4.1) attends across time only.
   - **Longer windows.** DAST's stated motivation is that recurrent and convolutional models handle long windows poorly (review 4.1, our paraphrase); DAST used 40 (FD001) and 60 (FD002), MDSA found 30 (FD001) and 40 (others) best. Both chose the window on test data (reviews 4.1, 4.5), so these are leads, not evidence. Our runs use 30 (§2.6).

*Why these two and not others:* they are the only conditions in our fully read sources where an attention model was measured, with repeated runs, against a simpler model inside one pipeline. The whole-history foundation-model result (review 4.7, 9.97 on FD001) needs a pretrained model of about 10⁸ weights and inputs our windows do not have; it is outside this amendment and stays a limitation.

### 18.2 Model families

All `alone` (§5.1), identical optimisation (§6) unless stated.

| Family | Code | What it attends over / reads | Sizes |
|---|---|---|---|
| Time-attention Transformer | `T`, `A`–`D` | as §4.1 (tokens = time steps) | existing at window 30 |
| **Sensor-attention Transformer** (new) | `ST`, `SA`, `SD` | as §4.1 with the window transposed: 14 tokens, one per sensor; token = that sensor's W readings; `Linear(W, d)`; learned positional embedding (14, d); mean over the 14 tokens | d, L, h of `T`, `A`, `D` |
| **LSTM** (new) | `LL`, `LM`, `LS` | `torch.nn.LSTM(14, h, num_layers=L, batch_first=True)`; last time step's hidden state → `Dropout(p)` → `Linear(h, 1)`; between-layer dropout p when L = 2 | (h, L) = (88, 2), (60, 1), (10, 1) |
| MLP | `MLP` | as `rulkd/reference.py` (flattened window → 64 → 64 → 1) | one |
| Gradient-boosted tree | `GBT` | as `rulkd/reference.py` (56 window features) | one |

Parameter counts (checked by building the modules, 2026-10-23; a unit test will assert them):

| Model | Window 30 | Window 60 |
|---|---|---|
| `T` / `ST` (d 64, L 3) | 103,489 | 105,409 |
| `A` / `SA` (d 32, L 2) | 18,625 | 19,585 |
| `D` / `SD` (d 8, L 1) | 985 | 1,225 |
| `LL` (h 88, L 2) | 99,353 | 99,353 |
| `LM` (h 60, L 1) | 18,301 | 18,301 |
| `LS` (h 10, L 1) | 1,051 | 1,051 |
| `MLP` | 31,169 | 58,049 |

*Why these LSTM sizes:* each is within 4% of a Transformer size (`T`, `A`, `D`), so families are compared at matched weight counts. *Why the sensor Transformer at the same d, L, h:* at window 30 its parameter count is identical to the time Transformer's, so the only change is what the attention runs over. *Why an LSTM at all:* it is the family the RUL-distillation papers use as teacher (reviews 1.1, 1.2, 1.7) and it leads the Transformer in the equal-budget comparison of review 3.5 (13.23 against 14.54 on FD001, single seed).

### 18.3 Configurations and runs

- **Window 30:** `ST`, `SA`, `SD`, `LL`, `LM`, `LS` (new); `T`, `A`–`D`, `MLP`, `GBT` (existing, reused).
- **Window 60:** `A`, `D`, `SA`, `SD`, `LM`, `LS`, `MLP`, `GBT` (all new). Window 60 follows §2.6 with 60 in place of 30: windows for every t ≥ 20, left-padded with the engine's first row; the test window ends at the last cycle. The validation windows are the same set of end cycles at both lengths, so validation RMSE is comparable across windows.
- *Why not every size at 60:* budget. `D` has the best validation RMSE of the window-30 Transformers on both subsets (decision log F-014: 13.98 and 15.67); `A` is the largest student. The LSTM and sensor-Transformer counterparts of the same two sizes are added so that each window comparison is within a family.
- **Tuning:** §7 step 1 (12 trials, seed 0, validation only) for every new configuration; GBT and MLP as in `reference.py`. Frozen settings hashed as in §7.
- **Final runs:** seeds 0–9.
- **Runs:** 12 new GPU configurations × 21 runs × 2 subsets = 504; CPU: MLP and GBT at window 60, 2 × 22 × 2 = 88.

### 18.4 Analysis, fixed before any run

1. **Family representative:** for each family (time Transformer, sensor Transformer, LSTM, MLP, GBT), the configuration (size × window) with the lowest ten-seed mean **validation** RMSE. Ties to the smaller model.
2. **Primary comparison (question 1), per subset:** best Transformer representative (time or sensor, chosen on validation) minus best non-Transformer representative (LSTM, MLP or GBT, chosen on validation), paired by seed on test RMSE; mean, 95% bootstrap interval (10,000 resamples), seeds won.
   - "A Transformer is the more accurate choice on this subset" only if the mean is ≤ −0.3 and the interval excludes 0.
   - "A non-Transformer model is the more accurate choice" only if the mean is ≥ +0.3 and the interval excludes 0.
   - Otherwise "no detectable difference in accuracy".
3. **Source-derived conditions (question 2), paired, same rule and wording:**
   - C1, sensor vs time attention: `ST`−`T`, `SA`−`A`, `SD`−`D` at window 30; `SA`−`A`, `SD`−`D` at 60.
   - C2, window: (60 − 30) for `A`, `D`, `SA`, `SD`, `LM`, `LS`, `MLP`, `GBT`; and whether the Transformers gain more from 60 than the matched LSTM (difference of differences, same interval method).
4. **Cost:** `params`, `size_mb`, `flops` (analytic, written for each new family before measuring) and `inference_ms` (§10 as changed on 2026-10-23, interleaved with every model in one session) for every configuration; the accuracy–latency front is reported per subset. GBT latency is measured on the same CPU with scikit-learn's `predict` on one row.
5. **Reported in full:** every configuration's validation and test mean ± sd, whichever wins; no configuration is dropped from the tables.
6. **Padding control for C2 (added 2026-10-23, §16):** C2 repeated (a) on validation windows ending at cycle ≥ 60, for every pair; (b) on test engines with ≥ 60 cycles, for `SA`, `SD`, `LM`, `LS`.

### 18.5 Expected results (written before any run)

| Item | Expectation | Basis |
|---|---|---|
| Best LSTM minus best time Transformer (window 30), test | −0.5 to −2 (LSTM better) on both subsets | review 3.5 (single seed): −1.31 FD001, −1.75 FD002 |
| `SA`−`A`, `SD`−`D` (window 30), FD002 | −0.3 to −0.8 | review 4.1 ablation: −0.36 (10 runs) |
| same, FD001 | no source-based expectation | DAST's ablation is FD002 only |
| Window 60 minus 30, Transformers, FD002 | 0 to −1.0 | reviews 4.1, 4.5 chose 60 / 40 on FD002 (on test data) |
| Window 60 minus 30, FD001 | no source-based expectation | sources disagree (40 vs 30), both chosen on test |
| Primary, FD001 | non-Transformer better | partly known already: window-30 GBT 12.47 vs best window-30 Transformer `D` 15.90 (F-017) |
| Primary, FD002 | no source-based expectation for the new configurations | window-30 GBT and `D` tie (F-017) |

### 18.6 Order, budget, cuts

- Order: code and unit tests → local smoke run (one epoch, every new model, both windows) → Kaggle: LSTM window 30 → sensor Transformer window 30 → window-60 configurations → CPU MLP/GBT window 60 (locally) → one test read for all §18 rows into `results/test_metrics_families.csv` (refuses to run twice) → costs → report.
- Estimate: window-30 runs at the measured speed of the main grid; window-60 runs at up to 2× per epoch. To be replaced by measured seconds per run after the first Kaggle session (§11 step 2 analogue), recorded in §16.
- Cuts if time runs short, in this order: (1) `SA`, `SD` at window 60; (2) `LM`, `LS` at window 60; (3) `A`, `D` at window 60; (4) `ST`. The window-30 LSTM and sensor Transformer at `SA`, `SD` are never cut. Every cut is a dated §16 row.

### 18.7 If the amendment cannot be completed

Fallback agreed in D-041: a Transformer-only paper. Its reason for using a Transformer must be argued only from sources read in full and from our own measurements, and must state the tree result (F-017) as a limitation. The candidate arguments and their sources are listed in the decision log before any such text is written.

## 19. Amendment C (v1.4, 2026-10-23) — can the teacher be made better than its students? (Route A)

**Status: in force from 2026-10-23 (approved by Yash; §16 row of that date).** Decision log D-045, D-046.

Written after every test read of §9, §17 and §18 (F-016, F-019). This section opens **no test file**: every number it produces is on validation engines. Every rule of §2–§10 applies unless stated here.

### 19.1 Question

The project's premise is a teacher more accurate than its students (D-045). Under the §7 search, the 103,489-weight teacher `T` is less accurate than every student on validation (F-014) and over-fits after epoch 3–4 (N-074). The question:

**When teacher and students are offered the same, stronger regularisation than §7 offered, is `T` more accurate on validation than the best student trained alone, by enough for distillation to have something to transfer?**

### 19.2 What is fixed, and what changes

- **Fixed:** architecture (§4: time attention, window 30, the five sizes), data and scaling (§2), splits and seeds (§3), loss (`alone`, §5.1), optimiser, batch, warm-up and clipping (§6), validation RMSE over all validation windows (§6).
- **Changed, for every model alike:** maximum epochs 200 and patience 20 (instead of 60 and 10); the tuning grid of §19.3; an input-noise option.
- **Not in this section:** distillation runs; any other architecture; any test read.

*Why longer training:* student `D`'s best epochs reach the 60-epoch cap in some seeds (FD001 34–60, FD002 25–58; N-074), so §7 may have stopped the students early; a smaller learning rate also needs more epochs. 200 epochs with patience 20 is the teacher budget in review 1.4; MDER trains 160 epochs with patience 20 (1.11); DAST is trained for up to 250 epochs (as described in review 3.3).

### 19.3 Search (seed 0, validation only; 14 trials per model and subset)

Models: `T`, `A`, `B`, `C`, `D`, all `alone`, on FD001 and FD002.

| Step | Trials | Setting searched | Held at |
|---|---|---|---|
| 1 | 9 | learning rate {1e-3, 3e-4, 1e-4} × dropout {0.1, 0.3, 0.5} | weight decay 1e-2, no input noise |
| 2 | 2 | weight decay {1e-1, 1} | step 1's best learning rate and dropout |
| 3 | 3 | input noise σ {0.05, 0.1, 0.2} | step 2's best |

The best of each step is the one with the lowest validation RMSE; ties as §7 (lower learning rate, then lower dropout, then smaller weight decay, then smaller σ). Step 1's weight decay 1e-2 is the largest value §7 searched; it is the reference point of step 2.

- *Why dropout 0.5:* used in the networks of A-DDF and CAKD (reviews 1.2, 1.3) and in TBiGNet's 0.4 (2.1). Evidence against: the archived attempt's teacher had dropout 0.4 and still lost to its student (`findings-archived-work.txt`, item 3).
- *Why weight decay up to 1:* with decoupled decay, each step shrinks the weights by the factor (1 − lr·wd). At lr 1e-3 and wd 1e-2 that is 1e-5 per step; FD001 has about 57 steps per epoch (14,559 windows / 256), so by `T`'s best epoch (about 4) the total shrinkage is about 0.2% — consistent with §7 finding no effect of weight decay (F-014). At wd 1e-1 and 1 the same arithmetic gives about 2% and 20%. (Arithmetic, not a measured effect.)
- *Why input noise:* the large network of Hinton et al. was regularised with jittered inputs (review 6.5); TBiGNet adds Gaussian noise to late-life training samples (2.1). Here: independent Gaussian noise of standard deviation σ (in z-score units, i.e. a fraction of a sensor's within-regime spread) added to every training window each time it is drawn, including padded rows; never to validation windows. The σ values are our choice; no source gives values for C-MAPSS.

Runs: 14 × 5 models × 2 subsets = **140**.

### 19.4 Confirmation on fresh seeds

Each model's chosen setting is run on **seeds 1–5** (not seed 0, which chose the settings, so that the selection advantage of seed 0 does not enter the comparison). Runs: 5 × 5 × 2 = **50**. Total **190** GPU runs.

### 19.5 Decision rule (fixed before any run)

Per subset, on the seeds 1–5 validation RMSE of the chosen settings. Let `S*` be the student with the lowest five-seed mean.

- **Teacher established** on that subset if mean(`T`) ≤ mean(`S*`) − max(0.3, sd(`S*`)) **and** `T` is better than `S*` in at least 4 of the 5 paired seeds. (The same margin as §14's "nothing to distil" label, with §14's 0.3 floor.)
- Also reported for every student size: `T`'s lead over it, and whether the §14 label "nothing to distil" would apply.
- Reported in full whatever the outcome: every trial, both seeds sets, training and validation curves of `T` and `D`, and how much each student gained from the wider search compared with its §7 setting (seeds 1–5 of the main grid exist for that comparison).

**What follows from each outcome:**
- Established on both subsets → a new section, written and approved before any run, re-runs the core design (teacher → `kd_out`, `kd_attn` students and the same students alone, ten seeds) with these settings; the students' distillation weights α, β are re-tuned as in §7.
- Established on one subset, or for some student sizes only → reported; the scope of a re-run is Yash's decision.
- Not established → Route A's answer is no, reported as such; the choice of Route B (D-045) is Yash's decision.

### 19.6 Expected results (written before any run)

| Item | Expectation | Basis |
|---|---|---|
| Teacher established, FD002 | no | current validation gap `D` − `T` = −2.61 (F-014); within every Transformer family we ran, the smallest model was the most accurate (F-016, F-019); bigger teachers are not better (6.2); capacity does not limit small models on C-MAPSS (synthesis §1 item 8) |
| Teacher established, FD001 | uncertain; more likely no | current gap −1.69 (F-014); same sources |
| Students gain from the wider search | small (≤ 0.5) for `C`, `D`; uncertain for `A`, `B` | none; our guess, recorded so that it can be checked |

### 19.7 Code and checks needed before any run

- `noise` as an optional setting (`OPTIONAL_KEYS`), so every existing run name is unchanged; noise applied to training batches only.
- A driver for §19.3–19.4 that never loads a test file (same assertion as test 27), with a time guard and resume by run name as `grid.py`.
- Unit tests: existing run names unchanged; noise off reproduces an existing run exactly; noise is absent from validation; plan = 190 runs; same seed twice gives the same result (CPU and GPU, as tests 23–24).
- Compute: the §11-style timing of F-013 gives about 0.7 s per epoch for `T` on FD001 and 1.5 s on FD002 (T4). If every run of every size took `T`'s time per epoch and ran all 200 epochs, 190 runs would take about 11.5 GPU-hours; early stopping makes it much less. To be replaced by measured times after the first session (§16 row).

### 19.8 What this section cannot answer

Whether a teacher of another kind would work (Route B, D-045); anything about test accuracy (no test read here); whether a teacher that is better on validation also teaches better.

## 20. Amendment D (v1.5, 2026-10-24) — extending the §19 search beyond its edges

**Status: in force from 2026-10-24 (approved by Yash; §16 row of that date).** Decision log D-048, D-049; notes N-078, N-079.

Written after the §19 result (F-021) and after the seed-0 trials of §19 were read (N-078). This section opens **no test file**. Every rule of §2–§10 and §19.2 applies unless stated here.

### 20.1 Why

§19 was carried out as written (verification record §8.14–8.15), but its grid did not bracket the optimum (N-078): `T`'s chosen setting sits at the top of the searched range in learning rate (1e-3), weight decay (1) and input noise (0.2) on both subsets, and its seed-0 validation RMSE was still falling steeply at the largest noise (FD001 13.98 → 13.55 → 13.25 → 12.19 for σ = 0, 0.05, 0.1, 0.2). All 10 chosen settings have at least one parameter at an edge of its range. §19 also chose on one seed, whose values differ from the seeds 1–5 means by up to 3.1 (FD001 `B`). The §19 verdict "not established" therefore holds for the searched range only.

**Question:** when every model's search is extended past each edge at which its §19 setting sits, and settings are chosen on three seeds instead of one, is `T` more accurate on validation than the best student, by the §19.5 margin?

### 20.2 Fixed and changed

- **Fixed:** everything §19.2 fixes; 200 epochs, patience 20; the five models, `alone`, FD001 and FD002; the §19.5 decision rule and its outcomes.
- **Changed, for every model alike:** the values each setting may take (20.3); the selection score is the mean validation RMSE over **seeds 0, 1, 2** (all three runs of each §19 setting already exist: seed 0 from the §19 trials, seeds 1–2 from the §19 confirmation); confirmation on **seeds 6–10**.

### 20.3 Ladders

Each setting may take only these values (the §19 values plus extensions):

| Setting | Ladder (values beyond §19's range in bold) | §19 range |
|---|---|---|
| input noise σ | none, 0.05, 0.1, 0.2, **0.3, 0.5, 0.8** | none–0.2 |
| weight decay | **1e-3**, 1e-2, 1e-1, 1, **3, 10** | 1e-2–1 |
| learning rate | **3e-5**, 1e-4, 3e-4, 1e-3, **2e-3, 3e-3, 5e-3** | 1e-4–1e-3 |
| dropout | **0**, 0.1, 0.3, 0.5, **0.7** | 0.1–0.5 |

The extended values are our choice; no source gives values for C-MAPSS. Arithmetic, not a measured effect: at lr 1e-3 a weight decay of 10 shrinks the weights by 1% per step (about 44% per FD001 epoch of 57 steps) before the gradient acts; a learning rate of 5e-3 is 5× the largest §7/§19 value, reached after the same 3-epoch warm-up.

### 20.4 Extension rule (one pass, fixed order)

For each subset and model, start from its §19 setting `H` with score `s(H)` = mean of its seeds 0–2 validation RMSE. Then, for each setting in the order **noise, weight decay, learning rate, dropout**:

1. If `H`'s value is the **largest** value of that setting tried in §19, the direction is up; if it is the **smallest** (and is not "no noise"), the direction is down; otherwise the setting is skipped.
2. Take the next ladder value in that direction, all other settings as in `H`; run seeds 0, 1, 2. If the mean is lower than `s(H)` (compared after rounding to 6 decimals), it becomes the new `H` and step 2 repeats; otherwise, or at the end of the ladder, move to the next setting.

After the fourth setting, `H` is the model's chosen setting; it is frozen and hashed with all others before any confirmation run. The search is one pass; settings already passed are not revisited. If a chosen value is at the end of its ladder, that is reported; the search does not extend further in this section.

Runs: at most 180 (60 new ladder values × 3 seeds; per cell from the §19 settings: FD001 `T` 27, `A` 27, `B` 9, `C` 18, `D` 3; FD002 `T` 24, `A` 18, `B` 21, `C` 9, `D` 24).

### 20.5 Confirmation and decision

- Each model's §20 setting is run on **seeds 6–10** (seeds 0–5 have chosen or confirmed a §19 or §20 setting; seeds 6–9 were run in §7, §17 and §18 at other settings, never in §19; seed 10 has never been run). For every model whose setting changed, its §19 setting is also run on seeds 6–10, so the gain from the extension is measured on seeds that did not choose it. Runs: at most 100 (50 if nothing changed: the names coincide).
- The **§19.5 rule** is applied unchanged to the §20 settings on seeds 6–10: teacher established on a subset if mean(`T`) ≤ mean(`S*`) − max(0.3, sd(`S*`)) and `T` beats `S*` in at least 4 of the 5 paired seeds. The same per-student report and the same outcomes as §19.5 follow.
- Reported in full: every ladder trial, every chosen setting and whether it ended at a ladder end, seeds 6–10 for both settings, curves of `T` and `D`.

### 20.6 Expected results (written before any run)

| Item | Expectation | Basis |
|---|---|---|
| Teacher established, FD001 | uncertain | `T`'s seed-0 error fell most steeply at the noise edge (N-078); `A` also sits at the same three edges; seeds 1–5 gap −0.36 (F-021) |
| Teacher established, FD002 | uncertain, more likely no | gap −0.54 and `T` worse than `D` in 5 of 5 seeds (F-021) |
| `T`'s noise extension accepted at least once | yes on FD001, uncertain on FD002 | the seed-0 slopes of N-078 (one seed) |

### 20.7 Code and checks needed before any run

- A driver for 20.4–20.5 that reuses `teacher_search` names and settings, never loads a test file, freezes the settings with SHA-256, resumes by run name and has a time guard. No change to `train.py` is needed (dropout 0 and noise > 0 are already valid).
- A report that applies §19.5 to seeds 6–10 and lists the ladder trials.
- Unit tests: ladder and edge detection for every §19 setting; the extension rule on synthetic scores (accept, stop, ladder end, ties); the maximum plan equals 180 + 100 names; earlier run names unchanged; no test file opened.
- An end-to-end CPU rehearsal at 1 epoch and an independent re-derivation, as §8.14.
- Compute: from the §19 log (T4), seconds per epoch FD001 `T` 0.75, `A` 0.53, `B` 0.52, `C`/`D` 0.33; FD002 `T` 1.94, `A`/`B` 1.39, `C` 0.92, `D` 0.85. If all 280 runs ran 200 epochs, about 14.7 GPU-hours; §19 used 2.85 of its 11.5 h bound. The 11 h time guard may need a second session (resume by name).

### 20.8 What this section cannot answer

Whether a setting beyond the ladders' ends would do better; interactions between settings beyond one pass; whether starting from a 3-seed choice of the §19 grid would change the start points (§19's start points were chosen on seed 0); any other teacher architecture or kind (Route B); test accuracy.

## 21. Amendment E (v1.6, 2026-10-24) — does the engine's age help the students? (control before Route B)

**Status: in force from 2026-10-24 (approved by Yash; §16 row of that date).** Decision log D-050; notes N-082, N-083.

Written after the §20 result (F-022) and the search for review 4.7's code (N-082), before any §21 code or run. This section opens **no test file**. Every rule of §2–§10, §19.2 and §20.2 applies unless stated here.

### 21.1 Why

Route B's candidate teacher (review 4.7, frozen Chronos-2 with an adapter) reads each engine's whole history, so it knows how many cycles the engine has run; our models see a 30-cycle window and do not (except that windows ending before cycle 30 are left-padded, §3). Review 4.7 item 2 names this as a possible source of its lead, and the one independent FD001 study found a tree model's validation MAE fall from 8.55 (last 50 cycles) to 6.91 (full history) (N-082). If giving our students the cycle number alone improves them by a large margin, then part of what a full-history teacher could pass on is the engine's age, and Route B must be judged against students that are given it.

**Question:** on validation, does adding the cycle number as an input make the tuned students more accurate, by the §19.5 margin?

### 21.2 Fixed and changed

- **Fixed:** the four students `D`, `A`, `B`, `C` (time-attention Transformers), `alone`, FD001 and FD002, each at its §20 setting (`configs_frozen_extend.json`, hash checked), 200 epochs, patience 20; seeds **6–10** (same engine split per seed as the §20 confirmation runs); data, windows, labels, scaling of the 14 sensors, noise on the 14 sensors.
- **Changed (the "age" arm only):** one extra input channel, the cycle number of each row of the window, z-scored with the mean and standard deviation of `cycle` over all rows of the seed's training engines (the rows `fit_scaler` uses). Left-padded rows repeat the first row, cycle number included (as for the sensors). Training noise (§19.3) is **not** added to this channel: the cycle count is known exactly in service. The input projection gains one column, so each student gains `d` weights (`D` +8, `A` +32, `B` +16, `C` +16). Optional run key `age: true`; earlier run names are unchanged.
- **Without-age arm:** the existing §20 confirmation runs of the same setting and seed (no new run). No setting is re-tuned for the age arm (21.6).

### 21.3 Runs

4 students × 2 subsets × 5 seeds = **40 new runs**. From the §20 runs of the same settings (T4), about 31 GPU-minutes; time guard 11 h; resume by run name.

### 21.4 Decision rule (fixed before any run)

For each subset and student `m`, over seeds 6–10: Δ(`m`) = mean(without) − mean(with) (positive: the cycle number helps); wins = number of seeds in which the age run has the lower validation RMSE. The cycle number **materially helps** `m` if Δ(`m`) ≥ max(0.3, sd(without, `m`)) and wins ≥ 4 of 5 — the §19.5 margin and win count.

Outcome per subset, read on **`S*`** (the student with the lowest mean without age on seeds 6–10, the §19.5/§20.5 choice):
- **E1 — materially helps `S*`:** the engine's age is information our windowed students lack. Route B must then compare its teacher with students given the cycle number, and a full-history teacher counts as established only if it beats those students by the §19.5 margin.
- **E2 — does not materially help `S*`:** on this test, the cycle number adds no material information to the best windowed student. Route B's lead, if reproduced, would not be explained by age alone (a full history may still carry other information).

Reported in full for every student: both means and sds, Δ, wins, the material flag, best epochs, epochs run; and, for information only, each age-arm student against the §20 `T` on the same seeds.

### 21.5 Expected results (written before any run)

| Item | Expectation | Basis |
|---|---|---|
| Material help on FD001 `S*` | uncertain | full history helped a tree model by 1.6 MAE (N-082), but a 30-cycle window of degrading sensors may already carry most of the age signal; no measurement of ours |
| Material help on FD002 `S*` | uncertain | same; six operating regimes make the sensor trend noisier, which could make the cycle number more useful — untested |

### 21.6 Code and checks needed before any run

- `data.prepare(..., age=True)`, `model.build(..., n_inputs=15)` for time-attention Transformers only, `train.run` with optional key `age`; with `age` unset, every array, name and result is identical to the code before this section (checked by a before/after run).
- A driver that reads the §20 frozen settings, never loads a test file, resumes by name, has a time guard, and a report applying 21.4.
- Unit tests: age channel values and padding; noise not on the age channel; parameter counts; names unchanged without `age`; plan = 40 names, baselines = §20 confirmation names; decision rule on synthetic numbers; no test file opened.
- CPU rehearsal at 1 epoch and an independent re-derivation of 21.4 from the raw JSONs.

### 21.7 What this section cannot answer

Whether a different encoding of age (raw cycles, or the full history) would help more; whether re-tuning with the age input would change the result; whether age helps `T`; anything about Chronos-2 or test accuracy.

## 22. Amendment F (v1.7, 2026-10-24) — given the cycle number too, is the teacher better than its students?

**Status: in force from 2026-10-24 (approved by Yash; §16 row of that date).** Decision log D-051.

Written after the §21 result (F-023), before any §22 code or run. This section opens **no test file**. Every rule of §2–§10, §19.2, §20.2 and §21.2 applies unless stated here.

### 22.1 Why

§21 gave the cycle number to the students only. With it, the best student is better than the §20 teacher, which did not have it (FD001 `A` 12.440 vs `T` 13.405; FD002 every student) — not a like-for-like comparison (§21.7: "whether age helps `T`" not answered). The premise of the study (D-045) is a teacher better than its students; this section asks it again with both sides given the same input.

**Question:** on validation, when the teacher is also given the cycle number, is it better than the best age-given student by the §19.5 margin?

### 22.2 Fixed and changed

- **Fixed:** everything of §21.2, and `T` at its §20 setting (`configs_frozen_extend.json`, hash checked), not re-tuned; seeds 6–10; 200 epochs, patience 20.
- **Changed:** `T` gets the cycle-number channel exactly as the students in §21.2 (same scaling, padding, no noise on it); `T` gains 64 weights (103,553).
- **Students:** the 40 §21 age-arm runs (no new run).

### 22.3 Runs

`T` × 2 subsets × 5 seeds = **10 new runs**. From the §20 `T` runs of the same settings (T4, 10 runs, 560 s of training in all), about 10 GPU-minutes plus the notebook's setup and tests; time guard 11 h; resume by run name.

### 22.4 Decision rule (fixed before any run)

The **§19.5 rule** applied to the age arm, per subset, on seeds 6–10: `S*` is the age-given student with the lowest mean (ties toward the order `D`, `A`, `B`, `C`); the teacher is **established with age** if mean(`T` with age) ≤ mean(`S*`) − max(0.3, sd(`S*`)) and `T` with age beats `S*` in at least 4 of the 5 paired seeds. The rule is computed by the §19.5 code (`teacher_report.decide`) unchanged.

Outcomes per subset:
- **F1 — established with age:** with the same inputs the teacher is better than its students; the distillation design (§19.5, first outcome) becomes possible with age-given models. Any re-run is a new section approved by Yash.
- **F2 — not established with age:** giving both sides the cycle number does not produce a teacher better than its students; Route A's answer (F-021, F-022) stands with the age input too. The next step is Yash's decision.

Also reported, for information only: `T`'s gain from the cycle number (the §21.4 Δ, wins and "materially helps" for `T`), `T`'s lead over every age-given student, best epochs, epochs run, runs at the epoch cap.

### 22.5 Expected results (written before any run)

| Item | Expectation | Basis |
|---|---|---|
| Teacher established with age, FD001 | uncertain | needs mean(`T` with age) ≤ 12.440 − 0.539 = 11.901, a gain of at least 1.504 over `T` without age (13.405); the largest student gain in §21 was 1.046 (`A`); no measurement of `T` with age |
| Teacher established with age, FD002 | uncertain | `S*` with age is `D` (15.001, sd 0.574); needs mean(`T` with age) ≤ 14.427, a gain of at least 1.916 over 16.343; the largest student gain in §21 was 1.345 (`A`) |

### 22.6 Code and checks needed before any run

- A driver that reads the §20 frozen settings, asserts the 40 §21 age-arm runs exist, runs the 10 `T` runs, never loads a test file, resumes by name, has a time guard, and a report that applies 22.4 through `teacher_report.decide`.
- No change to `data.py`, `model.py`, `train.py` (they already allow `age` for `T`); unit tests: plan = 10 names, disjoint from every §20 and §21 name; the age-arm students in the report are exactly the §21 names; `T`'s parameter count with age; decision rule on synthetic numbers including `S*` chosen among age-given students; no test file opened.
- CPU rehearsal at 1 epoch and an independent re-derivation of 22.4 from the raw JSONs.

### 22.7 What this section cannot answer

Whether re-tuning `T` (or the students) with the age input changes the result; whether another encoding of age or the full history helps more; anything about distillation, Chronos-2 or test accuracy.

## 23. Amendment G (v1.8, 2026-10-25) — does the result hold on FD003? (the §19–§22 chain on a third subset)

**Status: in force from 2026-10-25 (approved by Yash; §16 row of that date).** Decision log D-052.

Written after the §22 result (F-024), before any FD003 code or run. This section opens **no test file of any subset** (the loader's row, engine and shortest-length assertions on `test_FD003.txt` run inside the unit tests only, as for FD001 and FD002; `RUL_FD003.txt` is read only for its length). Every rule of §2–§10 and §19–§22 applies unless stated here.

### 23.1 Why

On FD001 and FD002 the teacher was never established: not after the §19 search (F-021), not after the §20 extension (F-022), not with the cycle number on both sides (F-024). Yash asked whether this is a property of these subsets. FD003 differs from FD001 in one respect stated by the data's readme: **two fault modes** (HPC and fan degradation) instead of one, with the same single operating condition and the same number of training engines. If a larger model has an advantage anywhere in C-MAPSS's single-condition data, a second fault mode is a plausible place for it; whether it does is untested.

**Question:** on FD003 validation, run through the same procedure as FD001 and FD002, is the teacher better than its best student by the §19.5 margin — without the cycle number, and with it on both sides?

### 23.2 Data (checked on the local copy before this section was written)

| Item | FD003 | Check |
|---|---|---|
| `train_FD003.txt` | 24,720 rows, 100 engines, lengths 145–525 cycles (median 220.5) | loader asserts rows and engines |
| `test_FD003.txt` | 16,596 rows, 100 engines, shortest 38 cycles (≥ 20, so §2.6 is unchanged) | loader asserts, unit tests only |
| Operating regimes | 1 key, `(0, 0, 100)`, as FD001 | loader asserts 1 |
| Split per seed (§3) | 80 / 20 engines; seed 0: 18,471 training / 4,349 validation windows | — |
| Kaggle copy (`behrad3d/nasa-cmaps`) | file sizes equal the local copy (4,213,862 / 2,826,651 / 428 bytes) | — |

**Inputs: the same 14 sensors as §2.2.** Measured on FD003 training rows: `s1`, `s5`, `s16`, `s18`, `s19` are constant (sd ≤ 4e-15); `s6` takes 17 values (sd 0.018; correlation with the capped label −0.10); **`s10` takes 4 values (1.29–1.32; sd 0.0035) and correlates −0.50 with the capped label**, while it is constant on FD001. `s10` is **not** added: the question is whether the FD001/FD002 result holds with the same models and inputs, and both the teacher and every student get the same inputs, so the comparison stays like for like. Whether `s10` changes the answer is listed in 23.8.

### 23.3 Procedure — the §19, §20, §21 and §22 rules, applied to FD003 alone

1. **Search (§19.3, unchanged):** seed 0, 14 trials per model (`T`, `D`, `A`, `B`, `C`; same grids, tie rules, 200 epochs, patience 20); chosen settings frozen with SHA-256 in `configs_frozen_fd003_search.json`; then seeds **1–5** of each chosen setting (§19.4). 95 runs.
2. **Extension (§20.3–§20.4, unchanged):** from the frozen step-1 settings, each setting at an edge of the §19 range is extended along the §20 ladders in the §20 order, judged on the mean of seeds **0–2**; settings and every ladder step frozen in `configs_frozen_fd003_extend.json`; then seeds **6–10** of every chosen setting, and of the step-1 setting of every model that changed (§20.5). At most 3 runs per ladder step; on FD001 this stage took 108 new runs.
3. **Age arm (§21.2, §22.2, unchanged):** every model (`T` and the four students) at its step-2 setting, seeds **6–10**, with the cycle number as an extra input. 25 runs.

### 23.4 Decision rules (fixed before any run)

- **Primary — without age (the §20.5 use of §19.5):** on seeds 6–10 of the step-2 settings, `S*` = the student with the lowest mean; the teacher is **established on FD003** if mean(`T`) ≤ mean(`S*`) − max(0.3, sd(`S*`)) and `T` beats `S*` in at least 4 of 5 paired seeds. Outcome **G1** (established) or **G2** (not).
- **With age on both sides (§22.4):** the same rule on the age arm, `S*` chosen among the age-given students. Outcome **H1** or **H2**.
- **Reported in full, for information:** the §19.5 rule on seeds 1–5 of the step-1 settings (as F-021); every trial and ladder step, and which settings ended at a ladder end; the §21.4 quantities for every student and for `T` (E1/E2 read on `S*` without age); `T`'s lead over every student in both arms; best epochs, epochs run, runs at the cap; and a sanity check: the constant predictor (training-label mean of each seed) on validation, and whether every step-2 run is below half of it (§16, v1.1 row).

**What follows:**
- **G1 or H1:** on FD003 a teacher better than its students exists; distillation on FD003 becomes possible. Any distillation run is a new section approved by Yash.
- **G2 and H2:** the FD001/FD002 result holds on FD003 within what was tested; reported as such. The next step is Yash's decision.

### 23.5 Expected results (written before any run)

| Item | Expectation | Basis |
|---|---|---|
| G (teacher established without age) | uncertain | FD001, same engine count and one condition: not established (lead +0.08, margin 0.62); FD003's second fault mode makes the mapping from sensors to RUL less uniform, which might favour a larger model — no measurement |
| H (with age) | uncertain | FD001/FD002: the cycle number helped `T` (0.48 / 1.07) no more than the best students (F-024); no measurement on FD003 |

### 23.6 Compute

From the FD001 runs of the same stages (§19: 95 runs, 60.1 min; §20: 108 new runs, 66.2 min; §21–§22 FD001 share: about 10 min) and FD003's 1.25× more training windows: about **3 GPU-hours** in one session; time guard 11 h; resume by run name in a second session if the guard stops it.

### 23.7 Code and checks needed before any run

- `data.EXPECTED` gains FD003 (24,720 / 100; 16,596 / 100; 1 regime); nothing else in `data.py`, `model.py`, `train.py` changes.
- The FD001/FD002 drivers' plan functions take the subset list as an optional argument whose default is the current one; with the default, every name and every report is unchanged (checked against the stored results).
- A driver `rulkd/fd003.py` running 23.3 in order with its own frozen files (hash checked, plan asserted), time guard, resume by name, never loading a test file; a report applying 23.4 through the unchanged `teacher_report.decide`, `age_control.decide` and `teacher_age.teacher_gain`.
- Unit tests: FD003 loads with the asserted counts and windows; default-argument plans unchanged; FD003 plan sizes and names (95 search names; extension bounded as §20.4; 25 age names; all FD003, disjoint from FD001/FD002); frozen round trip and tamper refusal; no test-file access.
- CPU rehearsal of the whole chain at 1 epoch, and an independent re-derivation of every 23.4 number from the raw JSONs.

### 23.8 What this section cannot answer

FD004 (six conditions and two fault modes); whether adding `s10` (or other FD003-specific inputs) changes the answer; whether re-tuning with the age input changes it; anything about distillation or test accuracy.

## 24. Amendment H (v1.9, 2026-10-25) — does H1 survive a wider learning-rate range for the students that ended at its top?

**Status: in force from 2026-10-25 (approved by Yash; §16 row of that date).** Decision log D-053.

Written after the §23 result (F-025), before any §24 code or run. Opens no test file. Every rule of §2–§10 and §19–§23 applies unless stated here.

### 24.1 Why

F-025 (H1): on FD003, with the cycle number given to every model, `T` 9.530 beats the best student `D` 10.256 by 0.726 (margin 0.515, 5/5). But `D` and `B` ended the §20 extension at learning rate 5e-3, **the top of the §20 learning-rate ladder**, so their learning-rate optimum was never bracketed (F-025, limit 2). A better-tuned `D` or `B` could narrow or remove the lead. The other students' ladder ends are dropout 0.0, which cannot go lower.

**Question:** when every student whose learning rate ended at the top of the §20 ladder gets that ladder continued, judged in the arm H1 is about (with the cycle number), is the teacher still established on FD003?

### 24.2 Procedure

1. **Students in scope:** every student (`D`, `A`, `B`, `C`) whose step-2 setting in `configs_frozen_fd003_extend.json` has learning rate 5e-3. Read from the frozen file at run time (hash checked); from F-025 this is `D` and `B`. The teacher is **not** extended: its learning rate (2e-3) did not end at a ladder end, and extra tuning of the teacher could only help it, so leaving it out makes this check conservative against H1.
2. **Ladder continuation:** learning rate 1e-2, 2e-2, 3e-2, 5e-2 (continuing the §20 ladder's 2e-3, 3e-3, 5e-3 pattern). Every other setting stays at its step-2 value.
3. **Selection (the §20.4 rule, in the age arm):** score = mean validation RMSE of seeds **0–2 with the cycle number**; the start score is the step-2 setting with the cycle number on seeds 0–2 (3 new runs per student); step up the continuation, accept a step if its score is strictly lower (6 decimals), stop at the first step not accepted or at the end. A run that diverges keeps validation RMSE infinite (`train.py`: no epoch improves on infinity) and so can never be accepted.
4. **Freeze** the chosen settings and every step with SHA-256 in `configs_frozen_fd003_lr.json`.
5. **Confirmation:** seeds **6–10 with the cycle number** at the chosen setting of every in-scope student that changed. A student that did not change keeps its §23 age runs.

At most 2 × (3 + 4 × 3) + 2 × 5 = **40 runs** (`D` 985, `B` 5,217 weights; median 32 s and 40 s per FD003 run in §23): about 30 minutes of GPU time.

### 24.3 Decision rule (fixed before any run)

- **Primary:** the §19.5 rule on the age arm, seeds 6–10, with each in-scope student at its §24 setting and `T`, and the students out of scope, at their §23 age runs; `S*` = the age-given student with the lowest mean. **I1** (teacher established: H1 survives) or **I2** (not).
- **Reported for information:** every ladder step and its score; whether a chosen learning rate is 5e-2 (the end of the continuation, so still not bracketed); for each in-scope student, seeds 6–10 with age at the old and new settings; `T`'s lead over every student; runs at the epoch cap.

**What follows:**
- **I1:** H1 stands against the ladder-end objection; the next step (a distillation section for FD003) is Yash's decision.
- **I2:** H1 does not survive the wider learning-rate range; the teacher is not established on FD003 once the students' learning rate is bracketed; reported as such.

### 24.4 Expected result (written before any run)

Uncertain. On seeds 0–2 without age, `D` and `B` improved at each learning-rate step up to 5e-3 (§23 ladder steps), which suggests (does not show) that a higher rate may help them further; whether it does so with the cycle number, and by enough to remove a 0.726 lead, has no measurement.

### 24.5 Code and checks needed before any run

- `rulkd/fd003_lr.py`: reads both §23 frozen files (hash checked, through `fd003.load_extend`), selects the students in scope, runs 24.2 with its own frozen file (hash checked, start and ladder asserted), time guard, resume by name; report through the unchanged `teacher_report.decide`. No change to any earlier module except the notebook builder's module list.
- Unit tests: scope from synthetic frozen settings (learning rate 5e-3 only; `T` never); the selection rule on synthetic scores (accept, stop, end of continuation, ties, an infinite score); plan names (at most 40, all FD003 age runs, disjoint from §23's except the reused §23 age runs); frozen round trip and tamper refusal; decision on synthetic data uses the new settings for in-scope students only; no test-file access.
- CPU rehearsal at 1 epoch on a copy of the 1-epoch §23 rehearsal folder; independent re-derivation from the raw JSONs; notebook with the §23 kernel attached as its source.

### 24.6 What this section cannot answer

Re-tuning every setting of every model with the cycle number (§23.8, F-025 limit 1); other settings of `D` and `B` after the learning-rate change (dropout, weight decay and noise stay at step 2); more seeds; test accuracy; distillation.

## 25. Amendment I (v2.0, 2026-10-25) — does distillation help a student that has fewer engines than its teacher?

**Status: in force from 2026-10-25 (approved by Yash; §16 row of that date).** Decision log D-054.

Written after F-026, before any §25 code or run. Validation decides everything in 25.5; the test set is read once, at the end (25.6). Every rule of §2–§10 and §19–§24 applies unless stated here.

### 25.1 Why

On full data no teacher was established on FD001, FD002 or FD003 (F-021, F-022, F-024, F-026): the students match the teacher, so a distilled student has nothing to gain. The one place distillation helped was Amendment A2 (F-016): students trained on 25% / 50% of the engines with a full-data teacher. That result has three weaknesses: (1) it used the §7 settings (12-trial tuning, 60 epochs), not the §19–§20 settings; (2) the student alone was **not re-tuned at its fraction**, so part of the gain may be regularisation of a mistuned baseline, the pattern found in the published distillation papers (F-004); (3) it cannot say why distillation helped. The theory read in full (F-012 item 6) predicts that a good teacher helps when the student has fewer labelled examples than the teacher learned from, and not otherwise.

**Questions.** On validation, for students trained on a fraction f of the training engines:
- **Q1** Does distillation from the full-data teacher help, against the student alone **re-tuned at f**?
- **Q2 (data control)** Is the help due to the teacher having seen more engines? Distillation from a teacher `T` trained on the **same** f engines.
- **Q3 (size control)** Is the help due to the teacher being larger? Distillation from a teacher **of the student's own size** trained on the full data.
- **Q4** How much of the accuracy lost by having fewer engines does distillation recover?

### 25.2 Design

| Item | Value |
|---|---|
| Subsets | FD001, FD002, FD003 |
| Fractions f | 0.1, 0.25, 0.5 of the 80% training engines (`data.engine_fraction`, unchanged: seeded by the run seed, the same engines for every arm and for the fraction teacher): FD001/FD003 8, 20, 40 engines; FD002 21, 52, 104 |
| Students | `D`, `A`, `B`, `C` (985 to 18,625 weights) |
| Inputs | the 14 sensors, window 30, no cycle number (as §19–§20) |
| Validation engines | the full 20% of each seed, every fraction (unchanged) |
| Scaling | per-regime statistics of the full training split for every arm, as in §17 (so teacher and student see identical inputs). **Stated, not tested:** a student at f thus uses sensor means and sds from engines it does not train on; this is the same for every arm, including the student alone |
| Budget | 200 epochs, patience 20 (§19) |
| Selection seed | 0 (as §7 and §19); confirmation seeds **6–10** (as §20–§24) |

**Teachers (for seed s):**
- `T_full`: `T` at its step-2 setting on the full training split — the §20 runs (FD001, FD002) and §23 runs (FD003), seeds 0 and 6–10; **reused, not re-run**.
- `T_f`: `T` trained on the same f engines, at the setting chosen for `T` at f (25.3); new runs.
- `S_full`: the student's own architecture at its step-2 setting on the full training split — the §20 / §23 runs, seeds 0 and 6–10; **reused**.

**Arms at each (subset, f, student), seeds 6–10:** `alone` (at f); `kd_out` and `kd_attn` from each of `T_full`, `T_f`, `S_full` (losses §5.2–§5.3). Seven arms. Reference: the full-data student alone (`S_full`'s own runs).

### 25.3 Selection on seed 0 (validation), equal for every arm

1. **Students alone at f, and `T_f`:** the §19.3 search at f (step 1: lr {1e-3, 3e-4, 1e-4} × dropout {0.1, 0.3, 0.5} at wd 1e-2; step 2: wd {1e-1, 1}; step 3: noise {0.05, 0.1, 0.2}; §19 tie rules), then the result is compared with the model's full-data step-2 setting run at f; the lower validation RMSE wins (6 decimals; a tie keeps the full-data setting). At most 15 runs per model. The alone arm thus gets more tuning than any distillation arm (15 against 8), which is conservative for Q1.
2. **Distillation weights, per (subset, f, student, teacher):** the §7 procedure with the student's chosen setting at f: `kd_out` α ∈ {0.25, 0.5, 0.75, 1.0} → α*; `kd_attn` β ∈ {0.1, 0.3, 1, 3} with α*; ties towards the smaller α, β. 8 runs per teacher, the same for all three teachers (so Q2 and Q3 compare equally tuned arms).
3. All choices are frozen with SHA-256 before any seed 6–10 run of that subset.

### 25.4 Run count and compute

Per (subset, f): `T_f` ≤ 15 + 5; per student ≤ 15 + 3 × 8 + 7 × 5 = 74. Total ≤ 9 × (20 + 4 × 74) = **2,844 runs**, minus duplicates. Measured §17 times for fraction runs (60 epochs): 2–8 s alone, 3–22 s distilled. Estimate at 200 / 20: **10–13 GPU-hours**, in up to three kernels (one per subset) with time guard and resume by name. Week budget: about 21 GPU-hours left.

### 25.5 Decision rules (validation, seeds 6–10; fixed before any run)

For each (subset, f, student), with `m` = max(0.3, sd of `alone` at f):
- **Q1 / effect of an arm** (Δ = mean `alone` − mean arm): **helps** if Δ ≥ m and the arm is better on ≥ 4 of 5 paired seeds; **hurts** if −Δ ≥ m and worse on ≥ 4 of 5; otherwise **no detectable difference**. Primary arms: `kd_out` and `kd_attn` from `T_full` (72 cells).
- **Q2** for each distillation type: Δ_data = mean(from `T_f`) − mean(from `T_full`); **the teacher's extra engines matter** if Δ_data ≥ max(0.3, sd of the `T_full` arm) and `T_full` is better on ≥ 4 of 5; reversed → **the fraction teacher is better**; otherwise no detectable difference.
- **Q3**: the same with `S_full` in place of `T_f`: **teacher size matters** / **the same-size full-data teacher is better** / no detectable difference.
- **Q4**: gap G = mean `alone` at f − mean full-data student; recovered share R = Δ / G for each primary arm, reported where G ≥ m.
- **Reported for information:** teacher leads (`alone` at f − `T_full`, − `T_f`); every selection trial; chosen settings and α*, β*; best epochs and runs at the cap; Δ recomputed on validation windows ending at cycle ≥ 30 (no padding; F-018); a 95% bootstrap interval of Δ over the 5 seeds (descriptive only, 5 seeds).

**Summary statements (pre-set wording):** Q1 is answered per fraction by the number of cells (of 12 per fraction and type) rated helps / hurts; "distillation helps students with fewer engines" is written only for a fraction where helps ≥ 7 of 12 and hurts = 0 for that type.

### 25.6 Test read (once)

After the validation report is recorded in the decision log, every confirmation run of 25.2 and the full-data students are evaluated once on the test set (last window per test engine, `data.prepare_test` of the run's seed, as §9); the 25.5 rules are applied to test RMSE and reported as the final numbers. No choice is revisited after it.

### 25.7 Expected results (written before any run)

| Item | Expectation | Basis |
|---|---|---|
| Q1 at f = 0.25 | helps in most cells, `kd_attn` more than `kd_out` | F-016 A2 (25%): `kd_attn` helps 7/8, `kd_out` 5/8 — but alone not re-tuned there, so possibly smaller here |
| Q1 at f = 0.1 | helps at least as often as at 0.25 | larger gap to close; no measurement |
| Q1 at f = 0.5 | fewer helps | F-016 A2 (50%): smaller effects, FD002 teacher not ahead |
| Q2 | extra engines matter at 0.1 and 0.25 | F-012 item 6 (theory); no measurement |
| Q3 | no detectable difference in most cells | full-data results: size does not limit accuracy (F-014, F-021–F-026); no measurement of size as a teacher |

### 25.8 Code and checks needed before any run

- A driver `rulkd/fewer.py`: per subset, selection (25.3) → freeze (hash) → confirmation; asserts every reused `T_full` / `S_full` run exists; never loads a test file during training; time guard; resume by name; `--datasets` to split kernels. Report through new functions tested on synthetic data. Test read in a separate function, run once.
- Unit tests: fraction engines and counts; candidate lists and the full-data comparison; α/β trial lists; plan names (counts, disjoint from earlier names except the reused teachers and references); teacher names point at the reused runs; frozen round trip and tamper refusal; every 25.5 rule on synthetic data; no test file in the driver.
- CPU rehearsal at 1 epoch on a reduced plan, independent re-derivation from the raw JSONs, notebook check.

### 25.9 What this section cannot answer

Re-tuning beyond the §19 grid at each fraction (the §20 ladders are not repeated; the full-data setting is the only candidate outside the grid); self-distillation from the student at f; the cycle-number input; scaling statistics computed from the f engines alone; more than five seeds.
