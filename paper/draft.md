> **Superseded (2026-12-04).** This draft predates protocol §19–§25 and uses the first-experiment settings. Current results: `results-26-10-2026.md`; poster: `poster/poster-content.md`.

# Does a Larger Transformer Teach a Smaller One to Predict Remaining Useful Life? A Pre-Registered, Ten-Seed Study of Distillation, Ensembles and Data Scarcity on C-MAPSS

*Working draft, 2026-10-23. Capstone: "Optimized Transformer-Based RUL Prediction via Knowledge Distillation". The test set was evaluated once, on 2026-10-23, after every run existed. Every number about other work is taken from our full-text reviews in `literature-review/` (section numbers in brackets, e.g. [r1.6]); every number about our runs is copied from the tables generated in `results/` and was re-checked against them.*

**Yash** — affiliation [to be supplied]. Code, protocol, decision records and per-run results: [GitHub link — pending].

---

## Abstract

Knowledge distillation is the usual proposal for shrinking remaining-useful-life (RUL) models for edge deployment, but published gains on C-MAPSS are single runs measured against student baselines that were not tuned. We scale one Transformer encoder from 103,489 to 985 weights in four steps and, on FD001 and FD002, compare each student trained alone with the same student distilled from the teacher through its output or its attention, under a protocol written before the first run: equal tuning effort for every arm, ten paired seeds, a teacher-free self-distillation control, and a test set opened once. The tuned teacher is less accurate than every student (test RMSE 17.0 and 17.6 against 15.9 and 14.3 for the 985-weight student), so all eighteen main comparisons read "nothing to distil"; output distillation changes no student by more than 0.21 RMSE, while attention distillation moves students by −1.21 to +0.75, improving four cells even though in three of them the teacher's predictions are worse than the student's, and on FD002 self-distillation from a twin of the student does better (−0.61 against −0.37). A pre-registered amendment then gave the teacher what distillation needs. A five-teacher ensemble helps one student; a five-student ensemble of the student's own size teaches about as well (better in 10 of 16 cells, giving "helps" in six) and is the most accurate Transformer model in the study (14.8 and 13.8). When students see only a quarter of the training engines, the full-data teacher leads them by 1.2–8.6 and attention distillation recovers 1.5–4.2 RMSE in every cell. Across all conditions the attention-distillation gain tracks the teacher's lead over the student (r = −0.85, exploratory). Distillation works on C-MAPSS when the teacher has seen more data, not when it is merely larger.

---

## 1. Introduction

Knowledge distillation (KD) — training a small "student" network to reproduce the outputs or internal signals of a larger "teacher" — is one proposed way to obtain small remaining-useful-life (RUL) models without losing accuracy, and on the NASA C-MAPSS turbofan benchmark a line of work reports students that approach their teachers while the same students trained alone fall short [r1.1, r1.2, r1.3, r1.7, r1.11].

That evidence is weaker than it looks.

1. **The student-alone baseline is not tuned and is not stable.** For the same 8,949-weight student, three papers by one group report 15.40, 15.65 and 14.64 RMSE on FD001 and 17.03, 15.88 and 16.15 on FD002 [r1.1, r1.2, r1.7]; the output-distillation gains they report for that pair (0.07–0.82 on FD001) are smaller than the spread of the baseline itself. The first author's thesis shows that the published figures of the newest of these papers are the seed-42 row of a three-seed table; with the other two seeds the method is no longer ahead of its predecessor on three of four subsets [r1.8].
2. **Protocol choices move RMSE more than the claimed gains.** Operating-condition normalisation alone changes RMSE by 4–7 on FD002/FD004, and refitting the final model on the validation engines as well — which changes the normaliser's fit and the amount of training data together — by 0.2–1.1 [r3.1].
3. **The one seed-level comparison with an identical scratch-trained student found nothing** — but its teacher led the student by only 0.37 RMSE and was itself worse than a GRU in the same table [r1.6], so the test had little room to show a gain from the teacher's predictions.
4. **Teacher-free procedures in the papers' own tables recover much of the gain.** Self-distillation from the previous mini-batch reaches 12.51 from 14.37 on FD001, better than every single-teacher method in the same table [r1.11]. In the founding paper, a moving average of the student as its own teacher recovers 40% and 54% of the student–teacher gap on FD001 and FD002, and five self-distilled generations, ensembled, recover 77% and 96% on FD002 and FD004 — neither uses the large teacher [r1.1].
5. **The general literature points the same way.** The original distillation paper calls soft targets a regulariser and in each positive result gave the teacher something the student lacked: an ensemble, stronger regularisation, or more data [r6.5]. Larger teachers do not make better students [r6.2, r6.4]; with matched resources, distillation is a low-data technique [r6.7]; for ridge regression, self-distillation helps only a mis-regularised model [r5.5].

**What this paper does.** We take one Transformer encoder, scale it from 103,489 to 985 weights in four steps (5.6× to 105× compression), and ask at every size how much of the small model's accuracy distillation provides over the same small model trained alone with the same tuning effort. Every choice — data handling, splits, architecture, losses, tuning grids, stopping rule, seeds, cost definitions, the wording of conclusions and our predictions — was written down before the first run [protocol v1.0–v1.1]. Ten paired seeds; the test set is opened once, after everything is frozen.

On validation data the tuned large teacher turned out to be *worse* than every student. Rather than report "nothing to distil" and stop, we pre-registered an amendment before any test number existed [protocol §17]: two conditions taken from Hinton et al.'s positive results [r6.5]: (A1) give the teacher an ensemble, and pair it with a teacher-free ensemble of students of the student's own size; (A2) give the teacher more data than the student, by training students on 25% and 50% of the training engines.

**Contributions.**
- A trade-off table of accuracy (RMSE, NASA score) against measured cost (parameters, file size, analytic FLOPs, single-thread CPU latency) for a Transformer RUL model at five sizes, with every arm tuned alike and ten paired seeds. A 105× smaller student is more accurate than its teacher on both subsets, and buys a 3.2× latency reduction on one CPU thread.
- A direct test, with a pre-set ±0.3 RMSE margin and bootstrap intervals, of whether output and attention distillation improve each student over its tuned twin: output distillation is inert in all eight cells; attention distillation helps four and harms one, including cells where the teacher is the worse model, and on FD002 a teacher-free twin does better.
- A test of the two conditions under which the literature says distillation should work — an ensemble teacher, and a student with less data than its teacher — each with its teacher-free control: an ensemble of students teaches as well as an ensemble of teachers, and a teacher with four times the student's data gives gains of 1.5–4.2 RMSE.
- A fully pre-registered, reproducible protocol: the same validation RMSE to six decimals on CPU and GPU for a checked run (Section 3.8), every run's settings and learning curve stored, code and records public. **[repository link PENDING]**

---

## 2. Related work

**Distillation for RUL on C-MAPSS.** KDnet-RUL distils a 114,753-weight LSTM into an 8,949-weight CNN with adversarial training and generation-wise self-distillation [r1.1]; CAKD adds contrastive and adversarial terms and reports the widest baseline table in the field (FitNet, attention transfer, PKT, RKD) [r1.2]; Reinforced KD selects among many teachers with reinforcement learning [r1.7]; A-DDF combines response and feature distillation from an LSTM to a GRU and includes a Transformer-to-pruned-Transformer experiment shown only in a figure [r1.3]; MDER distils three heterogeneous teachers with dynamic exiting [r1.11]; LiteGKD distils graph relations with seeds and edge measurements [r1.4]. None tunes the student-alone baseline with the same effort as the distilled arms. Two report means of five repeats without any spread [r1.1, r1.2]; one reports figures that its first author's thesis shows to be a single seed [r1.7, r1.8]; one is a single run [r1.5]; three state no run count [r1.3, r1.9, r1.11]; only two report spread over seeds [r1.4, r1.6]. Kurnianingsih et al. are the exception and the closest prior work: five seeds, an identical scratch-trained twin, six distillation variants, and no significant gain on FD001 — with a teacher that leads the student by 0.37 [r1.6]. A systematic review of distillation in predictive maintenance counts nine RUL studies in ten years against thirty-four on fault diagnosis, and calls for "standardized evaluation frameworks that enable fair comparison across diverse RUL scenarios" and "regression-specific distillation mechanisms" [r1.10].

**When distillation works.** Students rarely match their teachers even at equal capacity, and gains from self-distillation are by construction not knowledge transfer [r6.1, Stanton et al.]. Student accuracy rises then falls with teacher size, early-stopped teachers teach better, and five self-distilled generations ensembled lose to five independent models ensembled [r6.2, Cho and Hariharan]. The strongest positive result needs identical teacher and student inputs, aggressive mixup, very long training and a teacher pre-trained on outside data [r6.3, Beyer et al.]. Teacher-assistant chains were reported on best-of-120 test figures and did not survive repeated runs [r6.4, r6.2]. At scale, the teacher matters only through its own loss, and "supervised learning always outperforms distillation given enough student compute or tokens" [r6.7, Busbridge et al.]. The original paper compressed a ten-model ensemble into one of its members and trained a model on 3% of the data with soft targets from a full-data model (44.5% → 57.0% test frame accuracy) [r6.5, Hinton et al.].

**Distillation for regression.** For a scalar output, temperature cancels exactly and matching the teacher with a squared loss equals training on a blended label [r1.6, r6.5]. Theory for linear and ridge regression shows same-data distillation acts as re-regularisation [r5.4, r5.5, r5.6] and that a strong teacher provably helps a weak student only under conditions on the transfer set [r5.7]. Regression-specific losses gate or weight the teacher by its error [r5.1, r5.2, r5.3].

**Protocol on C-MAPSS.** Leakage through window-level splits [r3.4], normalisation choices [r3.1] and best-of-N selection [r3.3] each move results by amounts comparable with published gains; under one tuning budget and an engine-level validation split, a gradient-boosted tree and an MLP lead a Transformer [r3.5].

---

## 3. Method

The full protocol, with the reason for every choice, is `training-protocol.md` (v1.0 written 2026-10-06 before any code ran; v1.1 before any tuning run; v1.2 = Amendment A before any amendment run). This section summarises it.

### 3.1 Data

C-MAPSS FD001 (one operating regime, one fault mode; 100 training and 100 test engines) and FD002 (six regimes, one fault mode; 260 and 259 engines). The loader asserts row and engine counts (20,631 / 13,096 / 53,759 / 33,991 rows) so that a re-processed copy fails loudly. The data were generated with the C-MAPSS simulator and described by Saxena et al. [r3.8]; subset facts are taken from the readme shipped with the data, which names that paper as the reference.

- **Inputs:** 14 sensors (s2, s3, s4, s7, s8, s9, s11, s12, s13, s14, s15, s17, s20, s21); operating settings are used only to assign regimes.
- **Target:** RUL capped at 125 cycles, divided by 125.
- **Splits:** 80/20 by engine, redrawn for every seed; no engine appears in two splits.
- **Scaling:** z-score per operating regime, statistics from the training engines of that seed only.
- **Windows:** length 30, every cycle from 20 onward; windows shorter than 30 are left-padded with the engine's first row (identically in training, validation and test).
- **Test:** last window of each test engine; truth `min(RUL, 125)`; prediction clipped to [0, 125].
- **Metrics:** RMSE in cycles, and the PHM08 score Σ (exp(−e/13) − 1) for early predictions (e = predicted − true < 0) and Σ (exp(e/10) − 1) for late ones (e ≥ 0), which penalises late predictions more. Equation 11 of the source paper prints the two cases with the exponents' signs swapped; its text and Figure 9 define the asymmetry we use [r3.8].

### 3.2 Models

One pre-norm Transformer encoder design at five sizes: linear input projection to width d, learned positional embedding, L encoder blocks (multi-head attention with h heads; GELU feed-forward of width 2d; dropout p on residual branches, none inside attention), final layer norm, mean over the 30 positions, linear output.

| Model | d | L | h | Parameters | Compression | FLOPs (analytic) |
|---|---|---|---|---|---|---|
| Teacher T | 64 | 3 | 4 | 103,489 | 1× | 6,643,328 |
| Student A | 32 | 2 | 4 | 18,625 | 5.6× | 1,240,384 |
| Student B | 16 | 2 | 2 | 5,217 | 19.8× | 374,432 |
| Student C | 16 | 1 | 2 | 2,993 | 34.6× | 193,952 |
| Student D | 8 | 1 | 2 | 985 | 105.1× | 66,256 |

Size is the only thing that changes between compression levels.

### 3.3 Training arms

- `alone`: mean squared error to the label.
- `kd_out`: (1 − α)·MSE(label) + α·MSE(teacher output). No temperature (it cancels for a scalar).
- `kd_attn`: `kd_out` plus β·KL from the teacher's to the student's head-averaged last-block attention rows (30 × 30 at every size, so no adapter layer).
- `self` (student B only): `kd_out` with the same-size `alone` student of the same seed as teacher, initialised from a different seed — the teacher-free control.

### 3.4 Optimisation and tuning

AdamW, batch 256, linear warm-up over three epochs then constant learning rate, gradient clipping at 1.0, up to 60 epochs, early stopping after 10 epochs without validation improvement, best-validation weights kept. Tuning on seed 0's validation split only: 12 trials for the teacher and every student alone (learning rate {1e-3, 3e-4, 1e-4} × dropout {0, 0.1, 0.3}, then weight decay {0, 1e-4, 1e-3, 1e-2}); each distilled arm inherits its student's settings and gets four trials of its own (α ∈ {0.25, 0.5, 0.75, 1}; then β ∈ {0.1, 0.3, 1, 3}). Settings are then frozen and hashed; final runs refuse to start if the hash changes. Inheriting the baseline's settings gives distillation the benefit of the doubt.

### 3.5 Seeds and statistics

Ten seeds (0–9; the pre-set rule extended five to ten after timing showed the budget allowed it). A seed fixes the engine split, the initialisation and the batch order; teacher and students of a seed share the split, so every comparison is paired by seed. For each student size and distilled arm we report the mean paired difference from `alone`, a 95% bootstrap interval over seeds (10,000 resamples), and the number of seeds in which the distilled model was better. Wording fixed in advance: "distillation helps at this size" only if the mean difference is ≤ −0.3 RMSE and the interval excludes zero; "nothing to distil" if the teacher is not better than the student alone by more than the student's seed standard deviation.

### 3.6 Amendment A (pre-registered after the main grid's validation results, before any test evaluation)

- **A1, ensemble teachers.** `ET`: the mean output (and mean attention map) of five teachers T trained on the seed's split with different initialisations. `ES_m`: the mean of five `alone` students of size m — a teacher-free ensemble. Each student is distilled with `kd_out` and `kd_attn` from `ET` and from its `ES_m`, with frozen α and β. Both ensembles are also scored directly.
- **A2, fewer training engines.** Students trained on 25% and 50% of the seed's training engines (20 / 40 engines on FD001; 52 / 104 on FD002), `alone`, `kd_out` and `kd_attn`, from the full-data teacher; validation engines and scaling statistics unchanged.

### 3.7 Cost measures

`params` = trainable scalars; `size_mb` = saved 32-bit state file; `flops` = 2 × an analytic multiply–accumulate count (input projection, attention projections and products, feed-forward, output), verified by forward hooks; `inference_ms` = one window, batch 1, one CPU thread, median of 1,000 timed calls after 100 warm-ups per round; 21 rounds, with all models interleaved in a shuffled order within each round, and the median over rounds reported (interquartile range stored). Interleaving replaced block-wise timing after two block-wise runs on the same laptop disagreed by up to 1.9× (protocol change log, 2026-10-23). Ensembles are measured as deployed (five members in sequence).

### 3.8 Verification

An independent re-implementation of the data pipeline written from the protocol text reproduces the project's training, validation and test inputs and labels exactly (32 checks); the FLOP formula agrees with a hook-based count for all five models; the same run trained on a GPU (Tesla T4) and on a CPU gives identical best epoch and validation RMSE to six decimals (13.631794); the test files can be opened only by the one-time evaluation script, which refuses a second run; the full pipeline was rehearsed end to end on disposable data before the test set was opened (`verification-record.md` §8).

---

## 4. Results

All numbers below are test RMSE in cycles, mean ± seed standard deviation over ten seeds, unless marked as validation. Differences are paired by seed; brackets are 95% bootstrap intervals (10,000 resamples); "k/10" counts the seeds in which the distilled model was better. The test set was evaluated once, for all 1,180 rows at the same time, after every run of the main grid and Amendment A existed (2026-10-23; the file's SHA-256 is recorded in the decision log, F-016).

### 4.1 Validation results of the main grid (known before the amendment; these motivated it)

Ten-seed mean validation RMSE (sd): FD001 — T 15.67 (1.00), A 14.85 (0.67), B 15.01 (1.19), C 14.47 (1.30), D 13.98 (0.86); FD002 — T 18.28 (0.80), A 17.34 (1.01), B 16.45 (0.64), C 16.59 (0.91), D 15.67 (0.77). Paired by seed, the teacher is better than student D in 0 of 10 seeds on both subsets. All twelve teacher tuning trials lie between 14.06 and 15.12 (FD001) and 17.70 and 18.52 (FD002), with best epochs between 3 and 16: no setting in the tuning grid removes the teacher's deficit. Validation numbers are optimistic for every arm alike (checkpoints and α/β are chosen on validation data); conclusions rest on the test set.

### 4.2 Accuracy and cost: the smallest Transformer is more accurate than the largest (Table 1, Figures 1–2)

**Table 1.** Test accuracy and measured cost of each model trained alone, and of the five-member ensembles of Amendment A1. Latency: one window, batch 1, one thread of an Intel Core i5-11400H, median of 21 interleaved rounds.

| Model | Weights | Size (MB) | FLOPs | Latency (ms) | FD001 RMSE | FD001 score | FD002 RMSE | FD002 score |
|---|---|---|---|---|---|---|---|---|
| T | 103,489 | 0.405 | 6.64 M | 1.00 | 17.01 ± 1.15 | 658 ± 188 | 17.55 ± 0.74 | 2,204 ± 538 |
| A | 18,625 | 0.079 | 1.24 M | 0.63 | 16.39 ± 1.10 | 597 ± 228 | 16.32 ± 0.59 | 1,532 ± 275 |
| B | 5,217 | 0.028 | 0.37 M | 0.55 | 17.44 ± 1.13 | 800 ± 293 | 15.98 ± 0.75 | 1,529 ± 499 |
| C | 2,993 | 0.016 | 0.19 M | 0.32 | 16.27 ± 1.07 | 610 ± 204 | 15.57 ± 0.61 | 1,584 ± 247 |
| D | 985 | 0.009 | 0.066 M | 0.32 | 15.90 ± 0.65 | 544 ± 114 | 14.30 ± 0.61 | 1,123 ± 154 |
| ET (5 × T) | 517,445 | 2.03 | 33.2 M | 5.55 | 15.62 ± 0.68 | 463 ± 97 | 16.68 ± 0.29 | 1,952 ± 348 |
| ES_D (5 × D) | 4,925 | 0.045 | 0.33 M | 1.62 | **14.82 ± 0.32** | **437 ± 56** | **13.77 ± 0.34** | **1,016 ± 87** |

The 985-weight student D is more accurate than the 103,489-weight teacher on both subsets (FD001 by 1.11, FD002 by 3.24), and has the smallest seed spread on FD001 (0.65). On FD002, RMSE falls at every step as the model shrinks; on FD001 the order is not monotonic (B, 17.44, is worse than the teacher). The compression is real in weights, file size and FLOPs (105×, 45×, 100×) but not in latency: one window takes 1.00 ms on the teacher and 0.32 ms on D (3.2×), inside the range the protocol predicted (§15: 1.5–4×). We did not measure where the remaining time goes. Ensembling five copies helps every size by 0.5–1.4 RMSE (Section 4.4); five D's (4,925 weights, 1.6 ms) are the most accurate Transformer model on both subsets.

**[Reference rows (tree, MLP): not in the paper until their role is decided — see decision log D-040.]**

### 4.3 Distillation from the tuned teacher (Table 2, Figure 3)

**Table 2.** Main grid: distilled minus alone, test RMSE.

| Subset | Student | Teacher's lead | `kd_out` | `kd_attn` | `self` |
|---|---|---|---|---|---|
| FD001 | A | −0.62 | +0.20 [−0.31, +0.62] 4/10 | +0.75 [−0.24, +1.66] 2/10 | |
| | B | +0.43 | −0.21 [−0.59, +0.19] 8/10 | **−1.21 [−1.67, −0.71] 9/10** | −0.38 [−1.10, +0.32] 6/10 |
| | C | −0.73 | −0.19 [−0.57, +0.14] 4/10 | −0.41 [−1.09, +0.23] 6/10 | |
| | D | −1.11 | +0.02 [−0.29, +0.30] 5/10 | **−0.43 [−0.76, −0.08] 9/10** | |
| FD002 | A | −1.22 | −0.10 [−0.31, +0.07] 5/10 | −0.24 [−0.56, +0.12] 8/10 | |
| | B | −1.57 | −0.01 [−0.17, +0.16] 6/10 | **−0.37 [−0.72, −0.05] 7/10** | **−0.61 [−1.21, −0.07] 7/10** |
| | C | −1.98 | +0.01 [−0.17, +0.17] 3/10 | **−0.39 [−0.73, −0.09] 8/10** | |
| | D | −3.24 | +0.16 [−0.06, +0.41] 4/10 | *+0.37 [+0.06, +0.69] 1/10* | |

Teacher's lead = student alone minus teacher (positive: the teacher is better). Bold: interval below zero; italic: interval above zero.

Under the pre-registered wording all eighteen main-grid cells read **"nothing to distil"**: the teacher leads no student by more than that student's seed standard deviation. The finer picture is consistent with that verdict for output distillation and only partly for attention distillation:

- **Output distillation is inert.** All eight effects lie within ±0.21 and every interval includes zero — the prediction we wrote before any run (§15: within ±0.3) held in every cell. With a scalar output and no temperature, `kd_out` is equivalent to training on a label blended with the teacher's prediction [r1.6], and here that teacher is less accurate than the students.
- **Attention distillation does something else.** It improves four of eight cells (FD001 B by 1.21 in 9 of 10 seeds) and harms one (FD002 D, +0.37), and in seven of eight cells it narrows the seed spread (e.g. FD002 C 0.61 → 0.17). In three of the four improved cells the teacher's predictions are worse than the student's own; what the attention term transfers in those cells was not tested.
- **The teacher-free control matches it on FD002.** Self-distillation of B from a twin of B (same split, different initialisation) gives −0.61 [−1.21, −0.07] on FD002, larger than any distillation from the teacher there, and −0.38 on FD001, where it falls short of attention distillation (−1.21).

### 4.4 Ensemble teachers and the teacher-free ensemble (Table 3)

**Table 3.** Ensembles against single models, test RMSE (negative = ensemble better).

| Comparison | FD001 | FD002 |
|---|---|---|
| ET − T | −1.39 [−1.90, −0.82] 9/10 | −0.86 [−1.34, −0.43] 9/10 |
| ES_A − A alone | −0.96 [−1.46, −0.50] 9/10 | −0.85 [−1.16, −0.58] 10/10 |
| ES_B − B alone | −1.20 [−1.76, −0.52] 8/10 | −1.03 [−1.38, −0.68] 10/10 |
| ES_C − C alone | −1.09 [−1.53, −0.60] 9/10 | −0.90 [−1.27, −0.61] 10/10 |
| ES_D − D alone | −1.09 [−1.42, −0.75] 9/10 | −0.54 [−0.77, −0.32] 9/10 |
| ET − D alone | −0.28 [−0.79, +0.18] 6/10 | +2.38 [+2.01, +2.76] 0/10 |

Averaging five independently initialised models improves every size by 0.5–1.4 RMSE, and the large ensemble `ET` becomes the better teacher it was meant to be on FD001: it now leads students A, B and C (by 0.76, 1.81 and 0.65). On FD002 it still trails every student.

Distilling from `ET` (frozen α, β) gives the pre-registered verdict **"helps" for student B on FD001 only** (`kd_out` −0.46 [−0.83, −0.13]; `kd_attn` −1.10 [−1.66, −0.42]); the other 14 cells are "nothing to distil" by the gap rule, with effects from +0.41 to −0.75. Distilling from the teacher-free ensemble of the student's own size gives "helps" in six cells (FD001 B `kd_attn` −0.99, D `kd_out` −0.34 in 10/10 seeds, D `kd_attn` −0.77; FD002 A `kd_attn` −0.52, B `kd_out` −0.32, B `kd_attn` −0.55). The small ensemble is the better teacher on FD002 (7 of 8 cells); on FD001 the large one is better in 5 of 8. On FD002, five copies of the student are the better teacher; on FD001 the large ensemble is better in 5 of 8 cells.

### 4.5 Students with fewer training engines (Figure 4)

Trained on 25% of the engines (20 on FD001, 52 on FD002), students alone lose 5.3–8.8 RMSE on FD001 and 3.1–4.5 on FD002; at 50%, 1.7–3.1 and 1.1–2.0 (from `results/table1.csv`). Now the full-data teacher has something to give — it leads every 25% student by 1.2 to 8.6 — and distillation works:

- **Attention distillation at 25%:** −3.45, −4.18, −3.70, −2.59 (FD001 A–D) and −1.47, −1.74, −3.02, −2.18 (FD002), 9–10/10 seeds each; verdict "helps" in 7 of 8 cells (the eighth, FD002 D, is "nothing to distil" by the gap rule although its effect is −2.18 [−3.06, −1.37]).
- **Output distillation at 25%:** −2.97 and −0.92 for A and B on FD001, −0.20 and −0.18 for C and D (intervals include zero); −0.52 to −0.96 on FD002. "Helps" in 5 of 8.
- **At 50%:** smaller but every interval but two excludes zero (`kd_attn` −0.68 to −2.23, `kd_out` −0.35 to −0.73). On FD002 at 50% the teacher no longer leads any student by more than its sd, so all eight FD002 verdicts are "nothing to distil" even though all eight intervals exclude zero.
- **The gain shrinks as data grow** in every `kd_attn` cell (8/8) and in 6 of 8 `kd_out` cells, from 25% to 50% to 100%.

Distillation does not replace the missing engines: at 25% the better distilled arm is still 1.5–6.2 RMSE worse than the same student trained alone on all engines. But attention distillation recovers 30–67% of what losing three quarters of the engines cost (FD001 D 30%, FD002 C 67%).

### 4.6 Does the gain follow the teacher's lead? (exploratory; Figure 5)

*Not pre-registered as a test; plan v1.3 named teacher quality as a moderator to examine.* Across all 40 cells per method (main, A1, A2), the paired effect correlates with the teacher's lead over the student alone: r = −0.85 for `kd_attn` and −0.51 for `kd_out` (on full data only, 24 cells: −0.62 and −0.80). The more the teacher knows that the student does not, the more distillation gives — the relation the literature predicts [r6.5, r6.7]. There is also an intercept: in the 14 cells where the teacher is *not* better, `kd_attn` still averages −0.30 (seven intervals below zero), `kd_out` −0.09 (four). Cells are not independent (they share seeds and teachers), so we report the correlations without intervals.

### 4.7 Predictions written before the runs, against outcomes

| Prediction (protocol) | Outcome | |
|---|---|---|
| Teacher 12.5–14 (FD001), 14–17 (FD002) (§15) | 17.01, 17.55 | failed |
| A, B alone within ~1 of the teacher (§15) | FD001 −0.62, +0.43; FD002 −1.22, −1.57 (better) | half |
| D alone 1–3 worse than the teacher (§15) | D better by 1.11, 3.24 | failed, reversed |
| `kd_out` − alone within ±0.3 (§15) | 8 of 8, range −0.21 to +0.20 | held |
| `kd_attn` − alone 0 to −0.8, mainly C and D (§15) | 5 of 8 in range; largest at B | partly |
| `self` − `kd_out` within ±0.3 (§15) | −0.17, −0.60 | half |
| Latency falls 1.5–4× from T to D (§15) | 3.2× | held |
| ET − T −0.3 to −1.0 (§17.4) | −1.39, −0.86 | half (FD001 larger) |
| ET not better than D on FD002; within ±0.5 on FD001 (§17.4) | +2.38; −0.28 | held |
| ES − member −0.3 to −0.8 (§17.4) | 1 of 8; others −0.85 to −1.20 | larger than predicted |
| Distilling from ES at least as good as from ET (§17.4) | 10 of 16 (FD002 7/8, FD001 3/8) | partly |
| 25% students +1 to +3 worse (§17.4) | +3.1 to +8.8 | failed, larger |
| T better than the 25% student (§17.4) | yes, every size, both subsets | held |
| Gains −0.3 to −1.0 at 25%, smaller at 50%, ~0 at 100% (§17.4) | ordering 8/8 (`kd_attn`), 6/8 (`kd_out`); magnitudes up to −4.18 | ordering held, magnitude larger |

Our wrong guesses concern *levels* — the teacher is worse, the small models better and the cost of losing data larger than we expected. Our right guesses concern *mechanism* — output distillation is inert when the teacher has nothing to add, and distillation gains rise as the student's data shrink.

---

## 5. Discussion

**What we observe about the large Transformer.** The label is a capped piecewise-linear function of time, and the simulator's noise is a mixture of process and measurement noise [Saxena et al., r3.8]. The 100k-weight teacher reaches its best validation score within a few epochs: in the final runs its best epoch has median 4.5 (FD001) and 3 (FD002), never above 14, and at that epoch its training RMSE (median 11.2 on FD001) is already 4 below its validation RMSE (15.5). The best epoch rises as the model shrinks (medians on FD001: T 4.5, A 6.5, B 21.5, C 22.5, D 52; on FD002: 3, 9, 12.5, 25.5, 33.5). We have not tested why the larger models stop earlier. Our result agrees with the honest-protocol study [r3.5], in which a tree and an MLP lead a Transformer, and with the N-CMAPSS authors' statement, about how their simulator generates faults, that "the onset of the fault cannot be predicted; only the evolution of the fault can" [r3.7].

**What a teacher must have.** In the main grid the teacher has nothing the student lacks, and output distillation, which can only transmit the teacher's predictions, transmits nothing — in every cell. Give the teacher something real and distillation works: averaging five teachers (A1) makes it better than three of four students on FD001 and produces the only "helps" verdicts that a large teacher earns on full data; letting it see four times more engines than the student (A2) produces "helps" in twelve of sixteen cells at 25%, with effects up to 4.2 RMSE. Across all conditions, the gain tracks the teacher's lead (r = −0.85 for attention, Section 4.6). This is Hinton et al.'s original setting — an ensemble, or more data than the student [r6.5] — and the conclusion of distillation scaling laws that, at matched resources, distillation is a low-data technique [r6.7].

**The large model is not the only source of a useful teacher.** In A1, five copies of the *student* are the better teacher on FD002 (7 of 8 cells) and the worse one on FD001 (3 of 8), and the five-student ensemble is itself the most accurate Transformer model we trained. In the main grid, self-distillation from a twin of the student matches output distillation from the teacher on FD001 and beats both distilled arms on FD002 (attention distillation from the teacher remains ahead on FD001 B: −1.21 against −0.38). On these two subsets, an average of five small models was more accurate than the large model (Table 1). In A2 the teacher had both more data and more weights than the student; no run separates the two, so we cannot say which one the gain comes from.

**Attention distillation behaves differently from output distillation.** It helps where output distillation does not, helps even when the teacher's predictions are worse (−0.30 on average in those cells), and narrows the seed spread in 20 of 24 student cells. Why it does so was not tested. Its one harmful cell (FD002 D, +0.37) is the smallest student facing the weakest teacher relative to itself (lead −3.24).

**For the RUL distillation literature.** The gains reported in prior work (0.07–1.6 RMSE, single runs, untuned baselines [r1.1–r1.11]) are of the same size as our seed standard deviations of the students alone (0.6–1.1) and as the effects of protocol choices [r3.1]. Under a tuned, ten-seed, paired protocol with a teacher-free control, a gain of that size appears only where the teacher has an ensemble's or more data's advantage, and where a teacher-free control was run it matched or beat distillation from the teacher in some cells (self-distillation on FD002; the student ensemble in 10 of 16 A1 cells). We suggest that RUL distillation papers report (i) the teacher's lead over a tuned student alone, (ii) a teacher-free control of the student's own size, and (iii) results over seeds with paired intervals — the three things that decide our verdicts.

## 6. Limitations

- Two subsets (FD001, FD002); no FD003/FD004 or N-CMAPSS.
- One architecture family; the teacher is a scaled-up copy of the students.
- Tuning on seed 0's split only; the winner's-curse effect is visible (seed-0 teacher 14.06 against a ten-seed mean of 15.67 on FD001).
- The weight-decay range searched (≤ 1e-2 with decoupled decay) had no measurable effect at these learning rates and run lengths (≤ 0.01 RMSE), so the students' regularisation was searched through dropout and learning rate only.
- Amendment A uses settings tuned on the full data; for students with 25% of the engines they may not be optimal (applied identically to every arm within a fraction).
- Latency is measured on one laptop CPU (Intel Core i5-11400H), single thread, with background processes running. Block-wise timing did not reproduce on this machine (up to 1.9× between two sessions), so the procedure was changed to 21 interleaved rounds before the reported measurement; both earlier measurements are kept in the repository. The interleaved measurement was run once; in it each ensemble takes about 5× its member. Absolute values will differ on embedded hardware, which we did not have.
- The pre-registered verdict rule ("nothing to distil" when the teacher's lead is within the student's seed sd) is conservative: it labels several clear effects (e.g. FD002, 50% engines, all intervals below zero) as "nothing to distil". We report the rule's verdicts unchanged and the effects beside them.
- The analysis of Section 4.6 was added after the test evaluation of the main study (decision log F-016); it changes no distillation verdict.
- Distillation weights α and β were tuned on the full data and reused at 25% and 50%; whether other values would change the gains at low data was not tested.

## 7. Reproducibility

Code: `code/rulkd/` (data, model, training, grid, amendment, evaluation, costs, report), 21 unit tests, a notebook builder that runs everything on Kaggle. Records: `training-protocol.md` (protocol and dated change log), `decision-log.md`, `verification-record.md`, `notes-for-selff.md`. Every run's settings, seed, per-epoch training and validation RMSE, device, library versions and wall time are stored as JSON; tables and figures are generated from those files only. **[Public repository link PENDING]**

---

## References

Numbers in brackets refer to our review files; every entry below was read in full unless marked.

- [r1.1] Xu, Chen, Wu, Wang, Wu, Li. KDnet-RUL: A Knowledge Distillation Framework to Compress Deep Neural Networks for Machine Remaining Useful Life Prediction. IEEE Trans. Industrial Electronics, 2021. DOI 10.1109/TIE.2021.3057030.
- [r1.2] Xu, Chen, Ragab, Wang, Wu, Li. Contrastive Adversarial Knowledge Distillation for Deep Model Compression in Time-Series Regression Tasks. Neurocomputing, 2021.
- [r1.3] Cheng et al. An adaptive dual distillation framework for efficient remaining useful life prediction. Complex & Intelligent Systems 11:253, 2025.
- [r1.4] Fei, Li, Zhang, Li. A Lightweight Graph Knowledge Distillation Framework for Real-Time Equipment Health Prediction on Edge Devices. Int. J. Computational Intelligence Systems 19:356, 2026. DOI 10.1007/s44196-026-01498-3.
- [r1.5] Molo. Leveraging Knowledge Distillation in Decentralized Learning. PhD thesis, University of Pisa, 2026 (chapters 5–6 read).
- [r1.6] Kurnianingsih et al. Knowledge Distillation and Quantization-Aware Compression for Remaining Useful Life Prediction on Resource-Constrained IoT Devices. Eng. Technol. Appl. Sci. Res. 16(4):37784–37792, 2026.
- [r1.7] Xu, Wu, Wu, Mao, Li, Chen. Reinforced Knowledge Distillation for Time Series Regression. IEEE Trans. Artificial Intelligence 5(6):3184–3194, 2024. DOI 10.1109/TAI.2023.3341854.
- [r1.8] Xu, Q. Deep Model Compression via Knowledge Distillation for Time-Series Data Analytics. PhD thesis, Nanyang Technological University, 2025.
- [r1.9] Qi, Wang, Wang, Wu, Hu, Chen. Knowledge Transfer-Based Heterogeneous Distillation Network for Remaining Useful Life Prediction Under Cross-Working Conditions. Machine Learning and Knowledge Extraction 8(8):249, 2026. DOI 10.3390/make8080249.
- [r1.10] Wang et al. A systematic review of knowledge distillation in industrial predictive maintenance. ICT Express 12:147–167, 2026. DOI 10.1016/j.icte.2025.11.013.
- [r1.11] Ren, Wang, Jia, Li, Han. A Lightweight and Adaptive Knowledge Distillation Framework for Remaining Useful Life Prediction. IEEE Trans. Industrial Informatics 19(8):9060–9070, 2023. DOI 10.1109/TII.2022.3224969.
- [r3.1] Gupta. Auditing Operating-Condition Normalization in C-MAPSS Remaining Useful Life Evaluation. engrXiv, 2026. DOI 10.31224/8145.
- [r3.3] Noot, Martin, Birmelé. LSTM and Transformers based methods for Remaining Useful Life Prediction considering Censored Data. Int. J. PHM 16(2), 2025. DOI 10.36001/IJPHM.2025.v16i2.4260.
- [r3.4] Shamim et al. Leakage-Robust Evaluation and Data-Scale Sensitivity of Attention-Enhanced Multi-Task Learning for Joint Fault Diagnosis and Remaining Useful Life Estimation. arXiv 2607.16493, 2026.
- [r3.7] Arias Chao, Kulkarni, Goebel, Fink. Aircraft Engine Run-to-Failure Dataset under Real Flight Conditions for Prognostics and Diagnostics. Data 6(1):5, 2021. DOI 10.3390/data6010005.
- [r3.8] Saxena, Goebel, Simon, Eklund. Damage Propagation Modeling for Aircraft Engine Run-to-Failure Simulation. Proc. 1st Int. Conf. on Prognostics and Health Management (PHM08), Denver, 2008.
- [r3.5] Hakyemez, Gökhan. Calibrating Prediction Timeliness Through Multi-Objective Hyperparameter Optimization for Remaining Useful Life Prediction. arXiv 2610.01530, 2026.
- [r5.1] Chen, Choi, Yu, Han, Chandraker. Learning Efficient Object Detection Models with Knowledge Distillation. NeurIPS 30, 2017.
- [r5.2] Saputra et al. Distilling Knowledge From a Deep Pose Regressor Network. ICCV 2019.
- [r5.3] Takamoto, Morishita, Imaoka. An Efficient Method of Training Small Models for Regression Problems with Knowledge Distillation. arXiv 2002.12597, 2020.
- [r5.4] Pareek, Du, Oh. Understanding the Gains from Repeated Self-Distillation. NeurIPS 2024.
- [r5.5] Dang, Patil, Rinaldo. Optimal Unconstrained Self-Distillation in Ridge Regression. arXiv 2602.17565, 2026.
- [r5.6] Dang, Patil, Rinaldo. Prediction-Only Distillation in Linear and Logistic Regression. arXiv 2607.15450, 2026.
- [r5.7] Wu, Zhang, Zhang, Fang. What Makes a Strong Model? A Unified Spectral Analysis of Knowledge Transfer over High-dimensional Linear Regression. ICML 2026.
- [r6.1] Stanton, Izmailov, Kirichenko, Alemi, Wilson. Does Knowledge Distillation Really Work? NeurIPS 34, 2021.
- [r6.2] Cho, Hariharan. On the Efficacy of Knowledge Distillation. ICCV 2019.
- [r6.3] Beyer et al. Knowledge distillation: A good teacher is patient and consistent. CVPR 2022.
- [r6.4] Mirzadeh et al. Improved Knowledge Distillation via Teacher Assistant. AAAI 2020.
- [r6.5] Hinton, Vinyals, Dean. Distilling the Knowledge in a Neural Network. NIPS Deep Learning Workshop, 2014. arXiv 1503.02531.
- [r6.7] Busbridge et al. Distillation Scaling Laws. ICML 2025.
- **Not read, flagged:** Cao et al. 2024 (IEEE IoT Journal, DOI 10.1109/JIOT.2024.3404112) and Zheng et al. 2025 — known from abstracts only, stated as unread.
