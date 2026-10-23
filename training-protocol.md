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
