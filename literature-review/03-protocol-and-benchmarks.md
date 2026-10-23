# Part 3 — Evaluation protocol, benchmarks and datasets

Seven sources on how RUL models are evaluated: audits of C-MAPSS practice, benchmarks with repeated runs, equal-budget tuning, and the N-CMAPSS dataset and its protocols. They supply our protocol and our estimates of noise.

Each review follows the template described at the head of Part 1. PDFs are in `past-papers/`, named by section number.

**Sections.** 3.1 Auditing operating-condition normalisation on C-MAPSS · 3.2 CruiseBench (N-CMAPSS) · 3.3 DAST and LSTM with ordinal regression under censoring · 3.4 Leakage audit of sliding-window splits · 3.5 Five model families under one tuning budget · 3.6 Uncertainty benchmark on N-CMAPSS · 3.7 The N-CMAPSS dataset paper

---

## 3.1 Auditing operating-condition normalisation on C-MAPSS

Gupta. "Auditing Operating-Condition Normalization in C-MAPSS Remaining Useful Life Evaluation." engrXiv preprint, September 2026. DOI 10.31224/8145.

**Read:** whole paper (17 pages), all seven tables and both appendices. **PDF:** `past-papers/3.1_Gupta2026_CMAPSS-normalisation-audit.pdf`. **Code and per-run records:** public (github.com/Aaditya-Gupta24/cmapss-protocol-harness).

### What the paper sets out to do

The opening position: "C-MAPSS is not only a model benchmark. It is also a protocol benchmark." Reported results depend on sensor selection, the RUL cap, window length, normalisation, how operating regimes are handled, how the validation split is made, early stopping, and how the final test preprocessing is fitted. The paper proposes no model. It asks: under a leakage-safe, fully recorded protocol, how large is the effect of normalising per operating condition, compared with the effects of architecture, cap, window length, subset and seed? The author states that the benefit of per-condition normalisation is already known (Pasa et al. 2019); the contribution is to measure it under control and to record every protocol field.

### Design

**Factorial grid ("V3"), 1,080 runs.**

| Factor | Levels |
|---|---|
| Subset | FD001, FD002, FD003, FD004 |
| Architecture | MLP, temporal CNN, LSTM |
| RUL cap (training labels) | 100, 125, 150 |
| Window length | 30, 50 |
| Normalisation | global; per operating condition |
| Seeds | 10 for global cells, 5 for per-condition cells; paired comparisons use seeds 0–4 |

4 × 3 × 3 × 2 = 72 configurations; × (10 + 5) seeds = 1,080.

**Models (deliberately small "diagnostic probes").** MLP: flattened window, hidden widths 96 and 48. Temporal CNN: 48-channel convolutions with kernels 5 and 3, adaptive average pooling, a 48-unit head. LSTM: one layer of 48 units and a 48-unit head. ReLU; dropout 0.15.

**Training.** Mean squared error; AdamW, learning rate 1e-3, weight decay 1e-4, batch 512; **at most 15 epochs, patience 4** on validation RMSE.

**Inputs.** The 14 standard sensors (2, 3, 4, 7, 8, 9, 11, 12, 13, 14, 15, 17, 20, 21). Operating settings are used to assign regimes and are **not** model inputs.

**Regime assignment.** A deterministic key per record: `(round(op1), round(100·op2), round(op3))`. It yields one regime on FD001/FD003 and six on FD002/FD004. Each *cycle* is scaled with the statistics of its own regime before windows are formed, so a window that spans a regime change contains records scaled with different statistics.

**Labels and test rule.** Training labels are capped. **Official test labels are used as provided, not capped.** One prediction per test engine from its last window. Predictions are clipped at zero only. Engines shorter than the window are left-padded by repeating the first observed cycle.

**Leakage policy, in two phases.**
1. *Model selection.* The training engines are split 80/20 **by engine**, using the run's seed. Normalisation statistics are fitted on the training-engine partition only. The validation engines choose one thing: the number of epochs.
2. *Final test.* The chosen epoch count is "treated as a locked hyperparameter". The model is re-initialised and trained from scratch for that many epochs on **all** official training engines, and the normaliser is refitted on all of them. Official test records never touch preprocessing, selection or training.

**What a seed controls.** Both the train/validation engine split and the weight initialisation, "so paired seed comparisons should be read as matched protocol comparisons rather than independent replicates over fixed data splits".

**Follow-up ablation, 720 runs on FD002/FD004.** Final refit on training engines only against final refit on training + validation engines, everything else matched (360 pairs).

**Analysis.** Paired signed differences (per-condition minus global) at matched architecture, cap, window and seed; summaries at the level of 90 matched cells, 18 configuration blocks and 5 seed blocks per subset; percentile bootstrap intervals described as "descriptive … not population-level confidence intervals"; a functional ANOVA of cell means, with shares reported descriptively and without significance claims.

**Verification.** 1,080 of 1,080 runs completed; no engine in two splits; no non-finite metric; on FD001/FD003 the two normalisation paths give identical outputs, used as a unit test; a re-run of six FD002 cells reproduced every prediction exactly.

### Results

**Effect of per-condition normalisation (Table 6).**

| Subset | Mean RMSE change | Cells improved | Range over configuration blocks |
|---|---|---|---|
| FD001 | 0.00 | 0 of 90 (exact ties by construction) | — |
| FD002 | **−4.39** | 90 of 90 | −7.71 to −1.18 |
| FD003 | 0.00 | ties | — |
| FD004 | **−7.40** | 90 of 90 | −13.40 to −3.59 |

Largest single differences: 8.74 (FD002) and 14.29 (FD004).

**Best configuration per subset (Table 5; mean ± sd over seeds 0–4).**

| Subset | Configuration | RMSE | NASA score |
|---|---|---|---|
| FD001 | LSTM, cap 125, window 30 | 15.97 ± 0.45 | 595 ± 96 |
| FD002 | LSTM, cap 150, window 50, per-condition | 22.73 ± 0.28 | 4086 ± 312 |
| FD003 | MLP, cap 125, window 50 | 16.76 ± 0.22 | 534 ± 58 |
| FD004 | LSTM, cap 150, window 50, per-condition | 21.78 ± 0.11 | 2925 ± 166 |

**Where the variation in RMSE comes from (Table 7, share of cell-mean variance).**

| Scope | Largest terms |
|---|---|
| All subsets | subset 60.8%; architecture 8.2%; cap 7.3% |
| FD001 | architecture 75.0%; window 9.5%; cap 6.9% |
| FD003 | architecture 74.8%; architecture × cap 12.1%; cap 11.4% |
| FD002 | **cap 55.9%; normalisation 27.3%**; architecture 11.3% |
| FD004 | **normalisation 46.7%; cap 37.8%**; architecture 7.5% |

**Final-refit ablation (mean RMSE change from adding the validation engines back).** FD002 global −0.594 [−0.787, −0.408]; FD002 per-condition −0.398 [−0.528, −0.267]; FD004 global −1.119 [−1.333, −0.918]; FD004 per-condition −0.206 [−0.333, −0.075].

**NASA score.** Dominated by few engines: on FD002 the largest 5% of engine-level differences account for 89.5% of the total improvement.

**Table 3, the nine reporting fields proposed.** RUL cap; window length and padding; sensor set and whether operating settings are inputs; normalisation policy; normalisation fit scope; regime assignment rule; split unit; test prediction rule; NASA score convention (error direction and the two denominators).

### What the author concludes

On multi-regime subsets, normalisation and the cap move RMSE by more than the choice among three architectures; on single-regime subsets architecture dominates. "C-MAPSS comparisons should not be interpreted from architecture names alone." Three kinds of claim should be kept apart: a modelling claim, a preprocessing claim, and a protocol claim.

### Critical assessment

1. **The absolute numbers are far above the usual range, and the reason is the training budget.** The best FD001 result is 15.97 and the best FD002 result 22.73 *with* per-condition normalisation, against roughly 12–14 and 13–16 in papers that train for 100+ epochs. Fifteen epochs with patience 4 at batch 512 is a few hundred to a couple of thousand gradient steps. The models are under-trained on purpose (to make 1,800 runs affordable), and the author says the results are not state of the art. The consequence for a reader: the *differences* (−4.39, −7.40) are measured in an under-trained regime and may be larger or smaller near convergence. The direction is not in doubt; the magnitude is conditional.
2. **Test labels are uncapped while training labels are capped.** That is a legitimate choice and is stated, but it differs from most of the literature, which caps both. It inflates RMSE on engines whose true RUL exceeds the cap (the model has never seen a target above 100/125/150) and it is why "cap" explains 56% of the FD002 variance: a cap of 150 simply covers more of the uncapped test range. The author flags this. Numbers from this paper cannot be set beside capped-test numbers.
3. **Operating settings are withheld from the model.** A network given the settings as inputs can learn part of the regime structure itself, so the normalisation effect "may be larger than in pipelines that provide the model with operating-condition features directly" (author's words). The −4 to −7 is an upper-side estimate for such pipelines.
4. **The final-refit ablation changes two things at once** — the normaliser's fit scope and the amount of labelled training data — and the author declines to attribute the effect to either.
5. **The variance shares are descriptive and specific to this grid.** With different architectures, a longer schedule or capped test labels the ordering would change; the paper says so repeatedly. They should be quoted as "in this audit", not as properties of C-MAPSS.
6. **One regime rule, record-level scaling.** Scaling each cycle by its own regime means that the six regimes are effectively removed from the input. Alternatives (clustering, engine-level assignment, residualising on the settings) are not tested.
7. **Single author, preprint, compact models only.** No Transformer, no attention model.
8. **Strengths, which are the reason this paper anchors our protocol.**
   - Every source of leakage is named and excluded, and the exclusion is checked by the harness.
   - Selection and reporting are separated: validation picks the epoch count; the reported number comes from a fresh fit.
   - The seed's meaning is stated.
   - Paired, matched comparisons; claims limited to what the grid supports.
   - Exact reproducibility is tested, not assumed.
   - Per-run records are published.

### What it means for our study

- **Adopted directly into our protocol:**
  - the regime key `(round(op1), round(100·op2), round(op3))`, assigned per record, with statistics fitted on training engines only;
  - the engine-level 80/20 split redrawn per seed;
  - the last-window test rule and deterministic left padding (applied identically in training);
  - the nine reporting fields, in every table caption;
  - the harness checks (no engine in two splits; finite metrics; identical outputs for identical seeds).
- **Two of its choices we do differently, and must say so:**
  - *Test labels.* We cap test labels at the same value as training labels in the main tables (the convention of the papers we replicate) and report uncapped-test RMSE as a secondary column, because the two differ by several RMSE.
  - *Training budget.* A long schedule with a best-validation checkpoint; this paper shows what 15 epochs yields.
- **A decision it forces on us: refit or not.** Our plan evaluates the checkpoint selected on validation. This paper's alternative — lock the epoch count and retrain on all training engines — gains 0.2–1.1 RMSE on the multi-condition subsets. For a distillation study the choice interacts with the teacher: a refitted student would need a refitted teacher, doubling cost. We keep the no-refit rule for all arms and state it; since every arm is treated alike the comparison is unaffected, but absolute numbers will be slightly worse than a refit would give.
- **It quantifies the confound behind the largest published distillation gains.** Output-level gains of 0.8–1.6 are reported on FD002/FD004 (reviews 1.3, 1.4), where a normalisation choice is worth 4–7. Papers that do not state their normalisation (CAKD, Ren et al.) or use a single set of statistics (LiteGKD, by its error levels) cannot have their FD002/FD004 gains interpreted.
- **Its variance table tells us where to spend seeds.** On FD001/FD003 architecture carries three quarters of the variation among small models, so size and family sweeps are informative there; on FD002/FD004 protocol dominates, so the protocol must be fixed first and stated loudly.
- **The score.** Since 5% of engines carry most of any score difference, we report the score with intervals and never base a conclusion on it alone (see also reviews 1.8, 2.2).

---

## 3.2 CruiseBench — a fixed cruise-stage protocol for N-CMAPSS

Cheng, Miao. "CruiseBench: A Real-Flight-Aligned N-CMAPSS Benchmark for Engine RUL Prediction." arXiv 2607.19380v1, July 2026.

**Read:** whole paper (20 pages), all tables. **PDF:** `past-papers/3.2_Cheng2026_CruiseBench.pdf`. **Code and mask file:** public (github.com/NostalgiaJohn/CruiseBench).

### What the paper sets out to do

N-CMAPSS stores complete flights at 1 Hz, so each cycle mixes climb, cruise and descent. The authors argue that this "reduces evaluation control": a model can gain from recognising the operating regime as well as from tracking degradation, the data volume forces every study to downsample in its own way, and no two studies use the same subsets, inputs, cap or window. The paper fixes one setting — cruise segments only, native sampling rate — and publishes the mask that selects those segments, so that later work can compare models on identical rows.

### Survey of existing N-CMAPSS protocols (Table 2.1)

The table is the paper's evidence that there is no community default. Fifteen studies are listed.

| Choice | Range found |
|---|---|
| Subsets | DS02 only in seven studies; DS01–DS07 in two; nine subsets in one; "subset not reported" in two |
| Downsampling factor | ×1, ×10, ×20, ×100, ×1000, or not reported |
| Window / stride | 2 to 200 samples; stride mostly 1; often not reported |
| RUL cap | none; 65; 120; "flat or linear option"; not reported in ten of fifteen |
| Inputs | W + Xs; W + Xs + Xv; Xs + Xv + θ (health parameters); Xs only; selected sensors; not reported |

Several studies feed the model virtual sensors or the simulator's health parameters, which a real engine does not provide.

### Method in detail

**Cruise mask ("CPM-N-CMAPSS").** For each flight cycle, from the altitude trace alone:
1. Smooth altitude with a 31-sample centred rolling median.
2. Skip the cycle if the smoothed altitude spans less than 500 ft.
3. Set a floor: the larger of the median altitude and (minimum + 35% of the span). Only levels above the floor are candidates.
4. Bin altitude in 50 ft bins under 50 shifted origins; for each shift take the three most frequent bins above the floor as candidate cruise levels.
5. For each candidate, mark samples within ±50 ft; merge gaps of up to 80 samples.
6. Accept a run only if it is at least **512 samples** long and the raw altitude's standard deviation within it is at most 50 ft.
7. Keep the single longest accepted run of the cycle. Cycles with none are dropped.

The mask stores (split, unit, cycle, start, end) and not the data. Result: 7,053 of 7,473 cycles accepted (94.4%), covering 27.1% of all samples.

**Subsets.** Nine: DS01-005, DS02-006, DS03-012, DS04, DS05, DS06, DS07, DS08a-009, DS08c-008. DS08d is excluded because the file could not be read. The official development/test unit split of each file is kept.

**Inputs.** 18 channels: the four scenario descriptors W (altitude, Mach number, throttle-resolver angle, inlet temperature) and the 14 measured sensors Xs. Virtual sensors, health parameters and all auxiliary fields (unit, cycle, flight class, health state) are excluded.

**Target.** RUL in cycles, capped per subset. The cap is derived from the simulator's abnormal-degradation law `D(t) = exp(a·t^b) − 1` with a = 0.002, b = 1.5: for a subset whose shortest abnormal phase is L cycles, the cap is the number of cycles remaining when normalised damage first reaches a threshold η. Main setting η = 5%; sensitivity settings η = 0% (cap = L) and 10%.

| Subset | L | Cap at η = 0% | at 5% | at 10% |
|---|---|---|---|---|
| DS01 | 46 | 46 | 38 | 34 |
| DS02 | 41 | 41 | 34 | 31 |
| DS03 | 41 | 41 | 34 | 31 |
| DS04 | 52 | 52 | 43 | 38 |
| DS05 | 46 | 46 | 38 | 34 |
| DS06 | 50 | 50 | 41 | 37 |
| DS07 | 47 | 47 | 39 | 35 |
| DS08a | 40 | 40 | 34 | 30 |
| DS08c | 33 | 33 | 28 | 25 |

The health-state flag is used offline to find L; it is never a model input.

**Windows.** 256 consecutive samples at the native rate, stride 10, within a cruise interval. The paper separates two ways of thinning the data: a stride (fewer windows, same time resolution inside each) and sample-rate reduction (same tensor shape, ten times the time span, far fewer windows: a 2,560-sample interval gives 231 windows under stride 10 and one under ×10 downsampling).

**Metrics.** RMSE over **all test windows** against the capped label; the asymmetric score summed over all windows (reported ×10⁴).

### Experimental protocol

| Item | As stated |
|---|---|
| Models | LSTM (2 layers, 32 units), GRU (2 × 32), TCN (2 blocks, 32 channels, kernel 3, dilations 1 and 2), TSMixer (2 blocks, width 36); dropout 0.1; linear head |
| Training | Adam, learning rate 3e-4, no weight decay, no schedule, batch 512, **50 epochs**, MSE |
| Normalisation | not described |
| Validation split | **none** |
| Reported number | "For each run, the **best test RMSE** is recorded"; the score "is measured at the epoch with the best test RMSE" |
| Runs | five seeds; mean ± sd |
| Data volume | 1,101,166 training and 614,293 test windows over the nine subsets |

### Results

**Main setting (η = 5%, window 256, stride 10), RMSE in cycles, mean ± sd over five seeds.**

| Subset | LSTM | GRU | TCN | TSMixer |
|---|---|---|---|---|
| DS01 | 10.30 ± 1.47 | 6.69 ± 1.81 | 2.63 ± 0.25 | 2.25 ± 0.38 |
| DS02 | 6.17 ± 3.45 | 2.02 ± 0.15 | 2.52 ± 0.26 | 2.41 ± 0.03 |
| DS03 | 7.46 ± 4.47 | 2.33 ± 0.11 | 2.50 ± 0.07 | 2.14 ± 0.03 |
| DS04 | 13.97 ± 0.03 | 13.90 ± 0.04 | 6.98 ± 0.52 | 4.72 ± 0.16 |
| DS05 | 11.85 ± 0.94 | 4.44 ± 4.38 | 3.03 ± 0.12 | 2.60 ± 0.31 |
| DS06 | 13.69 ± 0.01 | 7.21 ± 5.51 | 3.05 ± 0.16 | 2.61 ± 0.22 |
| DS07 | 12.17 ± 0.20 | 8.63 ± 1.53 | 4.31 ± 0.27 | 4.30 ± 0.25 |
| DS08a | 10.76 ± 0.89 | 9.26 ± 2.15 | 6.92 ± 0.13 | 7.32 ± 0.42 |
| DS08c | 8.47 ± 0.73 | 5.68 ± 2.37 | 3.12 ± 0.06 | 2.76 ± 0.17 |

Mean over subsets: TSMixer 3.46 ± 1.71; TCN 3.89 ± 1.81. On DS02 the GRU is best (2.02).

**Cap sensitivity (DS02).** GRU 2.83 / 2.02 / 1.86 and TSMixer 3.17 / 2.41 / 2.24 at η = 0 / 5 / 10%. RMSE falls as the cap tightens in almost every cell.

**Flight-stage sensitivity.** Without the mask (all flight phases; 4.31 M training windows) TCN averages 2.95 and TSMixer 3.00 — the ranking reverses, and TSMixer's seed-to-seed standard deviation rises from 0.22 to 0.77 (to 2.95 on DS04), while TCN's stays near 0.2.

**Stride against downsampling (TSMixer, matched window budgets of about 355k/177k).** Mean RMSE 3.69 with native-rate windows and subset-specific strides against 3.85 with ×10 downsampling; better on five subsets, worse on four (DS02: 3.23 against 2.94).

### What the authors conclude

Flight stage, the way data are thinned and the cap all change reported results and model rankings and "should be treated as explicit benchmark settings"; results under different caps "should not be merged into a single comparison".

### Critical assessment

1. **Every number in the results is selected on the test set.** There is no validation split; the reported RMSE is the minimum over 50 epochs of the test RMSE, per run. This is the practice the paper's own framing argues against, and it biases each cell downward by an amount that grows with the noisiness of the training curve — so it favours unstable models. For a benchmark paper this is a serious flaw: later users who select honestly will appear worse than the published baselines.
2. **Several recurrent cells are collapsed models, not results.** LSTM on DS04 (13.97 ± 0.03), DS06 (13.69 ± 0.01), DS01 at η = 0% (14.61 ± 0.00) and GRU on DS04 (13.90 ± 0.04) have almost zero spread across seeds at a high error: the signature of a network that outputs a constant. The GRU's standard deviations of 4–5.5 on DS05/DS06 mean some seeds trained and some did not. With lr 3e-4, no normalisation described and no gradient clipping, these are optimisation failures. The statement that "TSMixer obtains the lowest RMSE" is true of this training recipe; it is not evidence about recurrent models.
3. **Normalisation is never described.** Inputs include altitude (tens of thousands of feet) alongside ratios near 1. Whether and how they are scaled is the single most consequential preprocessing choice (review 3.1) and it is missing from a paper whose subject is protocol.
4. **The metric is window-level, not unit-level.** RMSE is averaged over 614k overlapping windows. Units with long lives and long cruise segments contribute more windows; a large share of windows sit on the capped plateau, where the target is a constant. The low RMSE values (2–4 cycles) partly reflect that.
5. **The tight caps make the task easy and incomparable.** Caps of 28–43 cycles on engines that live 60–100 cycles put most of each trajectory on the plateau. Review 3.7 explains why a cap near the onset of abnormal degradation is physically defensible; but these numbers cannot be set beside any uncapped or 65/120-capped N-CMAPSS result. The derivation also ignores that onset differs per unit: the cap uses the *shortest* abnormal phase in the subset.
6. **The cap uses the health-state flag**, a simulator output unavailable in service. It is used offline and declared, which is acceptable for a benchmark definition.
7. **The mask ablation is confounded, as the authors say:** removing the mask quadruples the training data as well as mixing regimes, and the no-mask models score *better* (2.95 against 3.89 for TCN). So the cruise restriction costs accuracy; the paper presents it as control, which is fair, but "cruise only" is not shown to be the better task.
8. **Stride against downsampling is a tie:** 3.69 ± 2.12 against 3.85 ± 2.43 across subsets, five wins to four, and most of the difference comes from DS04. The text's "supports window stride" overstates it.
9. **Strengths.** A deterministic, published, auditable mask; a clear rule for which channels are legitimate inputs; five seeds with standard deviations; nine subsets, not DS02 alone; and Table 2.1, which documents the protocol disorder on N-CMAPSS better than any other source we have.

### What it means for our study

- **For the optional N-CMAPSS stage, it settles the input rule:** W + Xs (18 channels) only. Virtual sensors, health parameters, unit, cycle, flight class and health state stay out of the feature tensor for teacher and student alike.
- **It tells us what must be stated for any N-CMAPSS number:** subsets, sampling factor, window, stride, cap, inputs, whether the metric is per window or per unit, and the selection rule. We add the last two, which this paper omits.
- **We do not adopt its results as baselines,** because they are test-selected and several cells are collapsed. If we use the cruise mask, we re-run our own baselines with a unit-level validation split.
- **A design choice it informs: stride, not coarse downsampling.** With a weekly GPU quota we cannot train on 1.1 M windows of length 256 for many seeds. Its evidence that the two ways of thinning are roughly equivalent in accuracy means we may choose on cost; whichever we choose is fixed and named.
- **A warning that transfers to distillation:** on N-CMAPSS, recurrent networks can silently collapse to a constant. A collapsed student "improved" by a teacher would show a very large gain. Our baseline check — every student-alone run must beat the constant-prediction RMSE by a stated margin, or the configuration is re-tuned before any distillation arm is run — applies here with most force.
- **Its Table 2.1 can be cited** for the statement that N-CMAPSS results in the literature are not comparable, which is why any N-CMAPSS result of ours is a within-study comparison only.

---

## 3.3 DAST and LSTM with ordinal regression under censoring — a same-pipeline re-run of a published Transformer

Noot, Martin, Birmelé. "LSTM and Transformers based methods for Remaining Useful Life Prediction considering Censored Data." International Journal of Prognostics and Health Management 16(2), 2025. DOI 10.36001/IJPHM.2025.v16i2.4260. Open access.

**Read:** whole paper (13 pages), all nine tables. **PDF:** `past-papers/3.3_Noot2025_DAST-LSTM-censored.pdf`. **Code:** none.

### What the paper sets out to do

In industry most components are replaced before they fail, so most recorded trajectories are right-censored: the true failure time is unknown, only that it lies after the replacement. Ordinary RUL regression must discard such units. The paper adapts a published Transformer (DAST, review 4.1) to use them through ordinal regression, sets it against an improved LSTM with the same target, and adds conformal prediction intervals. For our purposes its value is different: it is one of the few papers that **re-runs a published C-MAPSS model in its own pipeline next to its own models**, with ten trainings each, and reports what it gets.

### Method in detail

**Ordinal-regression target (from Vishnu et al. 2019).** Fix a step L and a count K. At time t the target is a vector of K bits: bit k is 0 if the unit is still healthy after k·L further cycles and 1 if it has failed by then. For a censored unit, the bits beyond the censoring time are unknown and are **masked out of the loss**. Example with L = 10, K = 10: failure in 75 cycles gives (0,0,0,0,0,0,0,1,1,1); replacement at 75 cycles without failure gives (0,0,0,0,0,0,0,–,–,–).

- Output layer: K sigmoids. Loss: binary cross-entropy summed over unmasked bits.
- RUL read-out: `R̂ = R_max · (1 − mean_k ŷ_k)`, with `R_max = K·L`.
- Setting used: **K = 13, L = 10, R_max = 130**.

**Models.**
- *DAST* (regression, as published): input embedding of 64 units; two sensor-encoder blocks and two time-step-encoder blocks, four heads each; one decoder block; 64-unit ReLU layer; linear output. Rectified Adam, learning rate 1e-3, batch 256, dropout 0.2, RMSE loss, up to 250 epochs with early stopping. Windows 40 (FD001/FD003) and 60 (FD002/FD004). Each window is augmented with each sensor's mean and regression slope.
- *DAST-OR*: the same with a 13-sigmoid output and cross-entropy; windows 60 and 80 ("a manual tuning on the window size gave better results"); up to 500 epochs.
- *LSTM-MLP-OR*: the LSTM of Vishnu et al. with one added feed-forward layer before the sigmoids; hyperparameters by "manual tuning … with a few trials on D_valid".

**Selection and ensembling.** Each model is trained **ten times**. Two reported variants:
- *single* — the one run of ten with the best validation loss;
- *ensemble* (suffix E) — the mean prediction of the **six best of the ten** by validation loss.
- *BEST-ORE* — whichever of the two ordinal ensembles has the lower validation RMSE on that subset.

**Conformal intervals.** Split conformal prediction: 70% train, 10% calibration, 20% validation; the interval is the prediction ± the (1−α) quantile of absolute calibration errors.

### Experimental protocol

| Item | As stated |
|---|---|
| Data | C-MAPSS FD001–FD004; N-CMAPSS DS02 |
| Sensors | constant ones removed: 14 on FD001/FD003, **21 on FD002/FD004** |
| Normalisation | z-score (one mean and standard deviation per sensor); **no per-condition normalisation**; operating settings not mentioned as inputs |
| Cap | 130 |
| Split | 20% of training units, chosen at random, form the validation set |
| Censoring | 0, 20, 50, 70, 90% of training units truncated at a random time; at 90% about 45% of the data remains |
| Test | official test set, last time point per engine |
| Runs | ten trainings per model; no standard deviation reported anywhere |
| Published comparators | copied from the source papers; "small variations may therefore not be significant" |

### Results

**Table 4, no censoring (RMSE).**

| Model | FD001 | FD002 | FD003 | FD004 | Mean |
|---|---|---|---|---|---|
| LSTM-MLP-OR (best of 10) | 14.24 | 12.00 | 17.27 | 15.35 | 14.94 |
| LSTM-MLP-ORE (6 of 10) | 13.20 | 12.77 | 13.84 | 14.75 | 13.64 |
| **DAST, re-run (best of 10)** | **12.35** | **16.48** | **13.43** | **19.89** | 15.54 |
| DAST-E, re-run (6 of 10) | 12.22 | 15.44 | 12.89 | 16.14 | 14.17 |
| DAST-OR | 12.16 | 15.62 | 9.64 | 16.20 | 13.41 |
| DAST-ORE | 11.57 | 15.55 | 8.54 | 18.01 | 13.42 |
| BEST-ORE | 11.57 | 12.77 | 8.54 | 14.75 | 11.91 |
| *DAST as published* | *11.43* | *15.25* | *11.32* | *18.36* | *14.09* |
| *MLP+LSTM (Chaoub 2021), published* | *13.26* | *12.49* | *13.11* | *13.97* | *13.21* |
| *F+T (Lai 2022), published* | *11.43* | *13.32* | *11.47* | *14.38* | *12.65* |

**Table 5, with censoring (selected rows).**

| Subset | Censored | LSTM-MLP-ORE | DAST | DAST-E | DAST-ORE |
|---|---|---|---|---|---|
| FD001 | 0% / 50% / 90% | 13.20 / 15.96 / 26.76 | 12.35 / 15.41 / 16.78 | 12.22 / 13.37 / 17.17 | 11.57 / 12.99 / 15.80 |
| FD002 | 0% / 50% / 90% | 12.77 / 13.15 / 13.61 | 16.48 / 15.08 / 15.85 | 15.44 / 14.18 / 15.08 | 15.55 / 16.58 / 17.00 |
| FD003 | 0% / 50% / 90% | 13.84 / 13.46 / 30.66 | 13.43 / 16.04 / 22.34 | 12.89 / 12.57 / 22.88 | 8.54 / 10.14 / 16.09 |
| FD004 | 0% / 50% / 90% | 14.75 / 14.67 / 15.47 | 19.89 / 17.46 / 19.79 | 16.14 / 15.66 / 17.21 | 18.01 / 19.49 / 22.14 |

**Score (Table 7, 0% censoring).** FD001: LSTM-ORE 341, DAST-E 201, DAST-ORE 206. FD004: 1,742 / 2,263 / 2,740.

**Conformal coverage (Table 8, nominal 0.95).** At 0% censoring: 0.91 (FD001), 0.98 (FD002), **0.60 (FD003)**, 0.97 (FD004). At 90% censoring: 0.82, 0.95, 0.73, 0.97. Interval half-width for DAST-ORE on FD001 at 95%: about 28 cycles.

**N-CMAPSS DS02 (Table 9).** DAST-E 6.24, DAST-ORE 7.16, LSTM-ORE 13.82 without censoring; at 50% censoring 11.92 / 14.44 / 17.07; at 66% censoring 6.20 / 8.04 / 17.08.

### What the authors conclude

Ordinal models lose nothing on uncensored data and degrade gently under censoring when the dataset is large; the Transformer wins with one operating condition and the LSTM with six, so both should be trained and the choice made on validation; on DS02, with six units, censoring-aware training does not help.

### Critical assessment

1. **The re-run of DAST does not reach the published DAST.** In the authors' pipeline, with the published hyperparameters and the best of ten runs chosen on validation, DAST gives 12.35 / 16.48 / 13.43 / 19.89 against the published 11.43 / 15.25 / 11.32 / 18.36 — worse by 0.9, 1.2, 2.1 and 1.5. The pipelines are not identical (cap 130 against 125; z-score against the original's scaling; validation hold-out of 20%; 21 sensors on FD002/FD004), so this is not a clean replication failure. It is a measurement of how far a published Transformer number moves when another group runs it with an honest validation split: **1–2 RMSE**. That is larger than most distillation gains in Part 1.
2. **Nothing has a variance, although ten runs exist.** The ten trainings are used only to select. The noise can be read off the tables instead:
   - "single" against "ensemble" for the same model differs by −3.4 to +1.8 (LSTM FD003 17.27 → 13.84; DAST-OR FD004 16.20 → 18.01);
   - error is **non-monotone in censoring**: DAST on FD002 is 16.48 with all data and 14.09 with 20% of units censored; DAST-OR on FD004 is 16.20 / 18.01 / 17.43 / 14.84 at 0 / 20 / 50 / 70%; on DS02 every model is better at 66% censoring than at 50%.
   Removing data cannot systematically help, so differences of about 2 RMSE in these tables are within run-to-run variation. Most of the paper's comparative statements ("significantly better") are about differences of that size, with no test.
3. **Table 4 and Table 5 disagree for one cell:** LSTM-MLP-OR on FD004 with no censoring is 15.35 in Table 4 and 16.23 in Table 5.
4. **Averaging six selected runs does not reliably beat the best single run.** The ensemble is better in 9 of the 12 uncensored model-subset cells and worse in 3. Selecting the best of ten on a 20-engine validation set is itself a noisy procedure; on FD002/FD004 with LSTM it appears to pick a lucky run.
5. **DAST-ORE on FD003 at 8.54 is an outlier relative to the whole literature** (best published values are about 10–11.5) and to this paper's own single model (9.64) and regression version (13.43). The validation set is 20 engines; the conformal coverage on exactly this cell is 0.60 at a nominal 0.95, which says the calibration and test error distributions differ sharply. The number should not be quoted as a state-of-the-art result.
6. **Global z-score with 21 sensors on FD002/FD004, yet the LSTM reaches 12–13 there.** That is far better than global normalisation gives in the controlled audit (review 3.1: about 27 at 15 epochs) and better than the Transformer in the same pipeline by 3–5. Either the operating settings are inputs (not stated), or an LSTM over a 60–80-step window learns the regime structure, or the windowed mean/slope features do the work. The paper does not investigate; the practical lesson is that the architecture ranking on FD002/FD004 depends on how regimes are handled, as review 3.1 argues.
7. **Windows of 60–80 on FD002/FD004** exceed the length of the shortest test engines (21 cycles). How short engines are handled is not stated.
8. **The comparison between DAST and DAST-OR is not matched:** the ordinal version has a longer window and twice the epoch budget.
9. **Conformal intervals are uninformative where they are valid:** ±28 cycles at 95% on a target capped at 130. Coverage fails where units are not exchangeable between calibration and test, which is the normal case for C-MAPSS (training engines run to failure; test engines are truncated).
10. **Strengths.** One pipeline for all seven models; validation-based selection of run, ensemble members and architecture; test set untouched; an explicit caveat about comparing with copied numbers; negative N-CMAPSS result reported.

### What it means for our study

- **A second independent measurement of the reproduction gap** (after the three inconsistent baselines of reviews 1.1–1.2): a published attention model is 1–2 RMSE worse when re-run with validation-based selection. Our teachers will probably not reach their papers' numbers; the plan's gate for teachers should be "within a stated band of the published value, with the band and the cause recorded", not equality.
- **An empirical noise floor for single runs: about 2 RMSE on C-MAPSS with a 20% engine hold-out.** Differences smaller than that between two single runs, or between two "best of N" runs, carry no information. This is the size of the largest output-level distillation gains reported (reviews 1.1–1.4), all from unreported or single runs.
- **"Best of ten on validation" is not an estimate of anything.** We report the mean and interval over all seeds for every arm, and never a selected run.
- **An ensemble average is a natural teacher-free comparator and a natural teacher.** Six averaged DAST runs improve on one by 0.1–3.8. Our design already includes an ensemble-of-students arm and an ensemble teacher; this paper is a C-MAPSS citation for why both are needed: a student distilled from an ensemble may simply be inheriting variance reduction.
- **The ordinal target is a third way of presenting RUL to a network**, beside the scalar (most of Part 1) and the soft histogram over bins (LiteGKD, review 1.4). With 13 sigmoids it gives a teacher a 13-dimensional output that a student can match with cross-entropy — "dark knowledge" in the classification sense, on a regression task. We do not add an arm for it (the binned-response arm covers the idea), but it belongs in the discussion of why scalar regression leaves a teacher little to transmit.
- **Cap 130, not 125, in this paper and in KDnet-RUL's lineage.** Published comparisons across the two caps differ by a few tenths of RMSE for that reason alone.
- **N-CMAPSS DS02 has six training units**; unit-level validation there leaves four or five for training. Any N-CMAPSS result of ours will have few independent units whatever the number of windows.

---

## 3.4 A leakage audit of sliding-window splits, with a multi-task model as the test case

Shamim, Nuruzzaman, Ferdus, Ahmed, Anwar, Tooneer, Khan, Hossen. "Leakage-Robust Evaluation and Data-Scale Sensitivity of Attention-Enhanced Multi-Task Learning for Joint Fault Diagnosis and Remaining Useful Life Estimation." arXiv 2607.16493v1, 17 July 2026.

**Read:** whole paper (42 pages of text), all fourteen tables. **PDF:** `past-papers/3.4_Shamim2026_leakage-audit-multitask.pdf`. **Code:** none stated.

### What the paper sets out to do

Two questions. First, how much of the accuracy reported for windowed predictive-maintenance models is produced by the way windows are divided between training and test sets? Second, does a model that learns fault class and RUL jointly remain stable when the dataset is small? The vehicle is one architecture ("AMTLNet", about 472,000 parameters) run on C-MAPSS FD001, the NASA IMS bearing data and the UCI hydraulic rig.

### Method in detail

**Three ways to split windowed data.**
- *A — split rows at random, then window.* Windows are assembled from rows that are no longer consecutive.
- *B — window with stride 1, then split windows at random.* Neighbouring windows share w − 1 of w rows, so near-copies of each test window sit in the training set.
- *C — chunk-based (proposed).*
  1. Sort rows by unit and time; cut the sequence into contiguous, non-overlapping chunks of `w × m` rows.
  2. Label each chunk with its majority class.
  3. Assign **whole chunks** at random to train / validation / test (70 / 15 / 15), stratified by class.
  4. Build windows only inside a chunk.
  5. Fit the feature scaler (min–max) and the RUL scaler (robust scaling) on training windows only.
  6. Cap the training set by stratified subsampling if needed, then oversample minority classes with SMOTE — training split only.

**Parameters.**

| Dataset | Window | Stride | Chunk multiplier | Chunks | Training windows (after SMOTE) | Validation / test |
|---|---|---|---|---|---|---|
| C-MAPSS FD001 | 30 | 1 | 5 (150 rows) | 137 | 11,400 (19,976) | 2,601 / 2,520 |
| IMS bearing | 30 | 5 | 3 | 44 | 368 (585) | 84 / 84 |
| Hydraulic | 10 | 2 | 5 | 44 | 600 (600) | 140 / 143 |

**Labels.**
- C-MAPSS: RUL capped at 125. Four classes **defined as thresholds on that RUL** (> 80; 40–80; 10–40; ≤ 10). Inputs: 14 sensors and two operating settings.
- Bearing: one run to failure; RUL is `125 × (1 − i/n)`, a straight line over position; three classes are thresholds on position.
- Hydraulic: the class is the measured cooler state; "RUL" is a hand-weighted sum of four condition codes (weights 0.4 / 0.3 / 0.2 / 0.1 "based on domain judgement").

**Model.** Three parallel encoders on the window — a 1-D CNN stack; a two-layer bidirectional LSTM; a bidirectional GRU followed by four-head self-attention — each giving 128 values; concatenated (384), passed through a residual dense block to 128; then a classification head and a regression head. Loss: `2.0 × cross-entropy + 1.5 × Huber`. Adam at 1e-3, batch 256, up to 80 epochs, early stopping on validation RUL error with patience 25.

**Baselines in the same pipeline.** Single-task CNN, LSTM and CNN-LSTM; a plain multi-task LSTM.

**Statistics.** Five seeds (42, 123, 2024, 7, 99) **with the split held fixed**, "so that reported variance reflects training stochasticity … rather than data-split variability"; mean ± sd; 95% t-intervals on the mean; one-way ANOVA with Tukey's HSD; per-seed values printed.

### Results

**Splitting ablation (bearing data, same model).**

| Protocol | Test accuracy |
|---|---|
| A: rows shuffled | 21.7% (one run; chance is 25%) |
| B: windows shuffled, stride 1 | **99.90 ± 0.20%** |
| C, 16 coarse chunks | 13.03 ± 26.06% (some classes absent from the test set) |
| C, 44 chunks | 30.00 ± 15.49% |

**C-MAPSS FD001 under protocol C (five seeds; RUL error in robust-scaled units, not cycles).**

| Model | Accuracy (%) | RMSE | R² |
|---|---|---|---|
| CNN, single task | 78.90 ± 0.42 | 0.29 ± 0.02 | 0.76 ± 0.03 |
| LSTM, single task | 82.05 ± 3.43 | 0.26 ± 0.05 | 0.80 ± 0.07 |
| CNN-LSTM, single task | 84.20 ± 1.33 | 0.21 ± 0.01 | 0.87 ± 0.01 |
| Plain multi-task LSTM | 79.08 ± 2.97 | 0.26 ± 0.05 | 0.79 ± 0.07 |
| AMTLNet | 84.12 ± 0.96 | 0.22 ± 0.01 | 0.86 ± 0.01 |

ANOVA on F1: F = 8.63, p = 3 × 10⁻⁴. Tukey: AMTLNet against CNN-LSTM p = 1.0; against the plain multi-task LSTM p = 0.0745.

**Same encoder, one task or two (three seeds for single-task, 40 epochs).** Classification alone 85.01 ± 0.41%; regression alone RMSE 0.208 ± 0.004, R² 0.874 ± 0.004; joint 84.12 ± 0.96%, 0.220 ± 0.010, 0.861 ± 0.011. The authors: "we are equally careful not to claim MTL provides a performance benefit here, since it clearly does not on this evidence."

**Small datasets.** Hydraulic: accuracy 72.31 ± 0.56%, R² −0.05 ± 0.51 (range −1.06 to +0.36). Bearing: accuracy 26.9 ± 12.8% (range 20.2–52.4), R² −0.09 ± 0.11.

**Branch ablation (three seeds, 40 epochs).** Without attention R² 0.766 ± 0.063; without the BiLSTM 0.787 ± 0.031; without the CNN 0.860 ± 0.020 (the CNN branch is a third of the parameters).

### What the authors conclude

Splitting alone can move reported accuracy by more than 70 points on identical data; a leakage audit should be a reporting requirement; the joint model equals the best single-task model on C-MAPSS and offers a halving of parameters, not an accuracy gain; on small single-run datasets the unstable task is the one whose labels are a derived proxy.

### Critical assessment

1. **On C-MAPSS the proposed split is not an engine-level split, so it does not remove the leakage that matters there.** The 20,631 rows are sorted by unit and time and cut into 137 chunks of 150 rows. FD001 engines last 128–362 cycles, so nearly every engine is cut into two or three chunks that go independently to train, validation or test, and many chunks straddle two engines. A test chunk therefore usually has its own engine's adjacent chunk in the training set: the same unit, the same manufacturing variation, the degradation trajectory continuing from the row where the training chunk stops. The audit guarantees zero shared *rows*; it does not provide independent *units*. The standard for C-MAPSS (reviews 3.1, 3.3) is to hold out whole engines. The R² of 0.86–0.87 here is not comparable with any engine-held-out or official-test result.
2. **The official test set is not used and RMSE is not in cycles.** Errors are in robust-scaled units over all windows of the held-out chunks. Nothing in the paper can be placed beside a C-MAPSS number from another source.
3. **The two "tasks" on C-MAPSS are one label.** The class is a four-level quantisation of the capped RUL. Joint training of a regression and its own discretisation cannot transfer information between tasks; that it neither helps nor hurts (Table 13) is the expected result, and says nothing about multi-task learning in general.
4. **The bearing and hydraulic "RUL" targets are constructions.** One is a straight line in time on a single run; the other a hand-weighted index. A regression R² near zero on them is a statement about the labels. The authors say this plainly.
5. **SMOTE on windows** interpolates between multivariate time-series windows to create synthetic ones; whether such interpolants are physically meaningful is not examined. It is confined to the training split, so it cannot inflate test results.
6. **The ablations are not matched to the full model:** three seeds and 40 epochs against five seeds and 80 epochs. The authors disclose this; the "attention matters most" reading (0.861 → 0.766) is confounded with half the training budget.
7. **Seeds vary initialisation only; the split is fixed.** That is a defensible and clearly stated choice, and the opposite of review 3.1's. Its consequence: the reported standard deviations omit split-to-split variation, which on 137 chunks (or 100 engines) is probably the larger component.
8. **What is solid.**
   - The demonstration that window-level random splitting with stride 1 yields 99.9% on a task where a leakage-controlled split yields about 30% (chance: 33%). This is the cleanest published illustration of the effect on a prognostics dataset.
   - The second failure mode — a leakage-free split that leaves a class out of the test set — is a useful caution: removing leakage can create degenerate evaluation sets on small data.
   - Reporting practice: per-seed tables, intervals on the mean, a post-hoc test, effect size, and explicit refusal to claim what the test does not support (Tukey p = 1.0 reported as "not significantly different").
   - The same-encoder single-task control is exactly the right control for a multi-task claim, and it removes the claim.

### What it means for our study

- **It supplies the citation for a rule we already follow:** windows are created after units are assigned to splits, never before. And it shows by its own gap that on C-MAPSS "no overlapping rows" is not enough; the split unit must be the engine. Our harness asserts that no engine identifier appears in two splits.
- **A check to add for the published distillation papers:** none of KDnet-RUL, CAKD, A-DDF, LiteGKD or Ren et al. states how validation data were separated from training data, or whether any were. If a validation set was drawn by shuffling windows, the model-selection signal was leaked and their early-stopping points were effectively chosen on near-copies of training data. We cannot test this for them; we state our own rule.
- **The "same backbone, with and without the auxiliary signal" control is the direct analogue of our central comparison:** the same student, with and without a teacher, same budget and seeds. In this paper that control turned an architecture claim into "no measurable benefit". Our design makes it the primary comparison for every method.
- **A caution on what the seed should control.** Fixing the split (this paper) isolates optimisation noise; redrawing it (review 3.1) includes data noise. For a claim of the form "distillation helps on this benchmark" the second is the relevant variance. Our plan redraws the validation split per seed; we additionally record both components on the pilot so the tables can say which is which.
- **Statistical template.** Paired comparisons across seeds with multiplicity control, plus the per-seed table in the supplement, is what a reader of this paper is shown; we adopt the same transparency and add a pre-set equivalence margin, since "p = 1.0" on five seeds does not establish equality.
- **Not a source of C-MAPSS accuracy figures**, and not evidence for or against attention; its numbers stay out of every comparison table.

---

## 3.5 Five model families tuned under one budget and one validation protocol

Hakyemez, Gökhan. "Calibrating Prediction Timeliness Through Multi-Objective Hyperparameter Optimization for Remaining Useful Life Prediction." arXiv 2610.01530v1, 1 October 2026.

**Read:** whole paper (13 pages), all five tables including the search-space appendix. **PDF:** `past-papers/3.5_Hakyemez2026_multi-objective-HPO-RUL.pdf`. **Code:** none stated.

### What the paper sets out to do

Hyperparameters for RUL models are normally tuned to one symmetric accuracy measure. The paper asks whether tuning to a different objective — the asymmetric NASA score, or accuracy and score jointly — changes the behaviour of the resulting model, in particular the balance between early and late predictions. Its side product is what matters to us: **five model families, each tuned by the same optimiser with the same number of trials on an engine-level validation split, evaluated on the official C-MAPSS test sets.** This is the only equal-budget cross-family comparison in our collection.

### Method in detail

**Models.** MLP (flattened window or window statistics); stacked LSTM; XGBoost on flattened windows or on statistical aggregates of windows; TCN (dilated causal convolutions); encoder-only Transformer.

**Three tuning objectives.**
- maximise validation R² (TPE sampler);
- minimise validation NASA score (TPE);
- both at once with NSGA-II; one configuration is then taken from the Pareto front by Entropy–CRITIC weighting (weights computed from the spread and correlation of the two objectives over the front, so no preference is supplied by hand).

**Budget.** 30 Optuna trials per model × dataset × objective; the search stops early after 15 trials without improvement (minimum 10 trials). 5 models × 5 datasets × 3 objectives = 75 configurations.

**Search spaces (appendix).**

| Model | Searched |
|---|---|
| MLP (11 parameters) | window {20, 30, 40, 50}; 2–5 layers; first width {128, 256, 512}; shrink factor; dropout 0.1–0.5; L2 1e-5–1e-3; batch norm; activation; flatten or statistics; batch {64, 128, 256}; learning rate 1e-4–1e-2 |
| LSTM (5) | window {30, 50}; first-layer units {64, 128}; bidirectional or not; batch {128, 256}; learning rate 5e-4–5e-3 |
| XGBoost (11) | window {20–50}; flatten or statistics; 100–2,000 trees; depth 3–12; learning rate 0.005–0.3; row and column subsampling; min child weight; gamma; L1; L2 |
| TCN (11) | window; sequence or statistics; filters {32, 64, 128}; kernel 2–5; 2–6 blocks; dropout; L2; batch norm; activation; batch; learning rate |
| Transformer (11) | window; sequence or statistics; heads {2, 4, 8}; width {32–256}; 1–4 layers; feed-forward multiplier; dropout; positional encoding on or off; activation; batch; learning rate |

**Metrics.** R², RMSE, NASA score, the share of predictions within ±20% of the true RUL, and "directional imbalance" = |% early − % late|.

### Experimental protocol

| Item | As stated |
|---|---|
| Data | C-MAPSS FD001–FD004; BackBlaze hard drives (2,444 failed drives, Q1–Q3 2024, cap 60 days) |
| Sensors | 14 |
| Cap | 125 |
| Split | **by engine**: 85 / 15 (FD001, FD003), 221 / 39 (FD002), 212 / 37 (FD004) |
| Test | official test files; the values in the tables are consistent with one prediction per test engine (percentages are multiples of 1/100 averaged over 3 or 5 cells) |
| Normalisation | "fitted exclusively on training data"; whether per operating condition is not stated |
| Selection | validation set only, for hyperparameters and early stopping |
| Seeds | **one (42)** |

### Results

**By model family (mean over the three objectives; Table 4).**

| Subset | XGBoost | MLP | LSTM | Transformer | TCN |
|---|---|---|---|---|---|
| FD001 RMSE | **11.57** | 12.73 | 13.23 | 14.54 | 15.24 |
| FD002 RMSE | **12.80** | 13.09 | 13.13 | 14.88 | 15.80 |
| FD003 RMSE | **11.92** | 12.06 | 12.84 | 13.31 | 14.79 |
| FD004 RMSE | 14.58 | 14.60 | **14.19** | 14.84 | 15.72 |
| FD001 score | 190 | 249 | 251 | 349 | 311 |
| FD002 score | 649 | 747 | 793 | 1,199 | 1,086 |
| FD004 score | 1,006 | 1,117 | 1,032 | 1,563 | 1,393 |

The order is the same on three subsets: **tree ensemble < MLP < LSTM < Transformer < TCN**. On FD004 the LSTM leads by 0.4.

**By objective (mean over the five models; Table 3).**

| Subset | Tuned for R² | Tuned for score | Both |
|---|---|---|---|
| FD001 RMSE / score / imbalance | 13.19 / 256 / 6.20 | 13.32 / 248 / 4.20 | 13.87 / 306 / 4.80 |
| FD002 | 13.34 / 796 / 9.15 | 14.28 / 960 / 13.01 | 14.21 / 928 / 6.76 |
| FD003 | 13.49 / 379 / 13.40 | 12.75 / 329 / 11.80 | 12.71 / 306 / 8.60 |
| FD004 | 14.83 / 1,282 / 7.50 | 14.86 / 1,163 / 7.42 | 14.66 / 1,222 / 4.11 |

**BackBlaze.** R² 0.22–0.34 for every model; score in the tens of thousands.

### What the authors conclude

The tuning objective barely changes accuracy on C-MAPSS but changes the early/late balance (a 33% lower imbalance with joint tuning); "simpler architectures frequently outperform deeper temporal models"; model rankings are "configuration-dependent"; on real drive data everything is poor.

### Critical assessment

1. **One seed.** Every cell is a single training run of the configuration the search returned. Differences between objectives (for instance RMSE 13.19 against 13.32 on FD001) are far below the run-to-run variation documented elsewhere (about 0.3–0.5 for small models, review 3.1; up to 2 between single runs, review 3.3). The paper's headline — a 33% lower imbalance — is a difference of three engines in a hundred, averaged over five single runs, with no interval.
2. **Tuning for the score does not improve the score.** On FD002 the score-tuned models score 960 against 796 for the R²-tuned ones; jointly tuned models are worse than R²-tuned on FD001 (306 against 256). The validation score on 15–39 engines is evidently too noisy to optimise. This is a finding in its own right (the score cannot be tuned on a small validation set) but the paper does not draw it.
3. **The text contradicts its own tables twice.**
   - It says joint tuning "consistently achieves the lowest DI across all C-MAPSS sub-datasets", but on FD001 it is 4.80 against 4.20 for score-tuning; the "23% reduction on FD001 (4.80 vs. 4.20)" is an increase.
   - It says the LSTM "maintains the lowest DI across all C-MAPSS sub-datasets (1.33–5.33)"; on FD001 XGBoost has 1.33 and the LSTM 5.33.
4. **The budgets are equal in trials, not in adequacy.** Thirty trials over an 11-dimensional space (as few as 10 with early stopping) is a thin search; the LSTM has a 5-dimensional space with 16 discrete combinations and so is tuned almost exhaustively, while the Transformer and TCN are barely explored. The authors acknowledge that the fixed budget "may have disadvantaged deeper architectures". The ranking therefore says: *at about 30 trials*, trees and MLPs are ahead. It does not say Transformers cannot do better; published tuned Transformers reach about 11.4 on FD001.
5. **The neural models' training length, the epoch budget, and the early-stopping rule are not given,** and normalisation is not specified beyond "fitted on training data". FD002 and FD004 at 13–15 suggest per-condition scaling or settings as inputs, but it is not said.
6. **"stats" variants hide the feature engineering.** XGBoost and the MLP may be run on per-window statistics (means, slopes and the like); which statistics is not listed, and which variant won is not reported. The best model in the paper is thus partly a feature-engineering result.
7. **Averaging over objectives and over models** (Tables 3 and 4) hides the individual cells; no per-cell table is given.
8. **Strengths.** Engine-level validation; official test set untouched until the end; one optimiser and one trial count for all families; a non-neural baseline included and reported honestly as the winner; search spaces printed in full; a second, real dataset on which the authors report failure.

### What it means for our study

- **A tree ensemble belongs in the comparison.** Under an equal tuning budget and an honest protocol, XGBoost on window features gives 11.57 / 12.80 / 11.92 / 14.58 — better than every "student alone" figure in Part 1 (14.4–16.8 on FD001/FD002) and better than most of the distilled students. If the practical question behind distillation is "what is the best cheap RUL model", this is a competitor that none of the distillation papers runs. Our RQ4 table of alternatives to distillation gains one row for a gradient-boosted tree on window statistics, tuned on the same validation split. (Review 2.4 points the same way, with caveats about leakage through position-encoding features.)
- **An MLP is close behind (12.73 on FD001; 13.09 on FD002).** The simplest possible student, tuned, is within about 1 RMSE of a tuned LSTM and ahead of a lightly tuned Transformer. This raises the bar for the student-alone baseline: the claim that small models "need" a teacher presupposes a weak baseline, and at 30 trials the baseline is not weak.
- **It bounds what the teacher–student gap can be.** With equal tuning, the spread between the best and worst family is 3.0–3.7 RMSE on FD001–FD003 and 1.5 on FD004, and the more complex families are at the *bottom*. A distillation study needs a teacher that is clearly better than the student trained alone; this paper is a warning that a large attention model is not automatically such a teacher. Gate G3 (teacher reproduction) therefore also checks that each teacher beats each student-alone baseline by more than the equivalence margin; where it does not, the pair is reported as a "no-gap" pair (compare Kurnianingsih's 0.37 gap, review 1.6).
- **The tuning budget must be stated and matched across arms.** We give the student-alone baseline at least the number of configurations tried for any distilled arm (the plan's equal-budget rule); this paper shows how much a budget of 30 trials moves the ranking of whole model families.
- **The NASA score is not a usable tuning target on a 15–20-engine validation set**, and not a usable primary metric (see also reviews 2.2, 3.1). We tune and select on validation RMSE only.
- **One seed makes its between-objective conclusions unusable**; we cite the paper for the cross-family ordering (differences of 1–3 RMSE, consistent across three subsets) and not for the timeliness claim.
- **Its engine split sizes (85/15 and 221/39) are close to our 80/20**, which makes its absolute numbers the nearest published reference for what our own baselines should reach: about 12.5–13.5 on FD001 for an MLP or LSTM.

---

## 3.6 A benchmark of uncertainty methods on N-CMAPSS, one backbone, repeated runs

Basora, Viens, Arias Chao, Olive. "A Benchmark on Uncertainty Quantification for Deep Learning Prognostics." arXiv 2302.04730v1, 9 February 2023 (later in Reliability Engineering & System Safety).

**Read:** whole paper (24 pages of text), all eight tables; the sixteen figures were read from their captions and the accompanying text. **PDF:** `past-papers/3.6_Basora2023_UQ-benchmark-N-CMAPSS.pdf`. **Code:** public (github.com/lbasora/bayesrul).

### What the paper sets out to do

A point estimate of RUL is not enough for a maintenance decision; the user needs to know how far to trust it. The paper compares six ways of attaching a predictive distribution to a deep RUL model, all built on one network, tuned with one search procedure, and run several times: how do they differ in accuracy, in the quality of the uncertainty, on hard and out-of-distribution units, and over the life of the engine? For us it is the main source of **repeated-run accuracy figures on N-CMAPSS with a stated protocol**, and of evidence on what an ensemble of identical networks gains over one.

### Method in detail

**Common setting.** Every method outputs a Gaussian: a mean and a variance per window.

| Method | What it is |
|---|---|
| HNN — heteroscedastic network | one deterministic network with two outputs (mean, variance), trained by Gaussian negative log-likelihood; models data noise only |
| MCD — Monte Carlo dropout | dropout kept on at test time; 100 stochastic passes |
| DE — deep ensemble | five independently initialised HNNs; mixture mean and variance |
| LRT, FO, RAD — variational Bayesian networks | a Gaussian distribution over every weight, trained by the evidence lower bound, with three variance-reduction schemes: local reparametrisation, Flipout, and "radial" sampling |

**Backbone.** An Inception-style 1-D convolutional network (parallel convolutions of kernel 1, 3 and 5 plus pooling, concatenated, two modules, fully connected output), the runner-up of the 2021 PHM data challenge; about **187,000 parameters**, doubled for the Bayesian versions. It was chosen after a fully connected and a plain convolutional model "clearly" did worse in preliminary tests.

**Tuning.** Optuna, TPE sampler with median pruning, **60 trials per method**, 20 epochs per trial; about five days on three GTX 1080 Ti cards. Chosen values: HNN learning rate 1.57e-3, batch 250; MCD dropout 0.24, learning rate 7.7e-4, batch 100; Bayesian nets learning rate about 9e-4, batch 100, prior scale 0.09–0.20, five epochs of RMSE pre-training.

**Final training.** Adam, up to 500 epochs, early stopping on validation loss (patience 50 for HNN and MCD, 20 for the Bayesian nets).

### Experimental protocol

| Item | As stated |
|---|---|
| Data | N-CMAPSS DS01–DS05; 54 units: **33 development, 21 test** (the official split) |
| Inputs | 18: four scenario descriptors (altitude, Mach, throttle angle, inlet temperature) and 14 measured sensors |
| Sampling | decimated to 0.1 Hz; windows of 30 samples (5 minutes) |
| Normalisation | z-score per feature (one set of statistics) |
| Label | RUL in cycles, **capped per unit at its RUL when the health-state flag `hs` changes** (the onset of abnormal degradation) |
| Split | "We **randomly split the sliding windows** in the development set into 90% for training and 10% for validation" — 238,182 / 26,464 windows; test 144,015 windows |
| Metric | over all test windows: MAE, RMSE, negative log-likelihood, calibration error, sharpness |
| Runs | 10 for HNN (two discarded "because of significant anomalies in the training and validation curves"), 5 for each other method; the five ensembles are random draws of 5 from the HNN runs |

### Results

**Table 7 (test set, mean ± sd over runs; RMSE and sharpness in cycles).**

| Method | MAE | RMSE | NLL | Calibration error | Sharpness |
|---|---|---|---|---|---|
| Deep ensemble (5 HNNs) | 6.28 ± 0.17 | **8.16 ± 0.14** | 2.37 ± 0.02 | 0.063 | 10.68 |
| MC dropout | 6.38 ± 0.14 | 8.47 ± 0.22 | 2.40 ± 0.02 | 0.071 | 11.28 |
| Single HNN | 6.20 ± 0.16 | **8.28 ± 0.18** | 2.52 ± 0.06 | 0.049 | 8.73 |
| Radial Bayesian | 6.48 ± 0.10 | 8.62 ± 0.10 | 3.18 ± 0.53 | 0.051 | 9.47 |
| LRT Bayesian | 6.40 ± 0.11 | 8.55 ± 0.12 | 4.55 ± 2.01 | 0.076 | 9.03 |
| Flipout Bayesian | 6.16 ± 0.11 | 8.24 ± 0.11 | 5.01 ± 0.47 | 0.089 | 8.58 |

**Table 8 (by subset, averaged over methods).** RMSE: DS05 5.77, DS01 6.52, DS03 7.82, DS02 8.19, **DS04 11.37**.

**Cost (Table 6).** One HNN run 1.4 ± 0.7 h; MC dropout 6.2 h; Bayesian nets 6.8–20.6 h.

**Other findings.**
- Accuracy is nearly the same for all methods; what differs is the uncertainty. Ensembles and dropout are under-confident (intervals too wide); mean-field Bayesian nets over-confident.
- Three test units (DS02 unit 11, DS03 units 11 and 12) have degradation trajectories outside the range of the development units. On them, every method has high error **and lower predicted uncertainty than on in-distribution units**: none of the methods detects that it is extrapolating.
- DS04 (the only subset with fan degradation; no short-haul flights) is hardest in training as well as in test; there the methods are uncertain and well calibrated.
- Error and predicted uncertainty both fall towards the end of life.
- Data noise dominates the decomposed uncertainty; the model-uncertainty part is small and roughly constant.

### What the authors conclude

"No method clearly outperforms the others"; a plain two-output network "can achieve strong results without the added training complexity and extra parameters" of Bayesian networks; the likelihood score favours under-confident models and should not be used alone; robustness to out-of-distribution units is poor for all methods.

### Critical assessment

1. **The validation set is drawn by shuffling windows.** With stride 1 at 0.1 Hz, neighbouring windows share 29 of 30 samples, so every validation window has near-copies in training (review 3.4). Validation loss therefore tracks training loss — the paper itself remarks that "training and validation curves are very close" — and can neither detect over-fitting nor choose hyperparameters for generalisation to new units. Early stopping and the 60-trial search were steered by this signal. The test set is the official held-out units, so the reported test figures are honest; the configurations that produced them are just not well selected.
2. **Two of ten HNN runs were discarded** on inspection of their curves, and the HNN mean and the ensembles are computed from the remaining eight. The rule for discarding is not stated. A 20% failure rate is itself a result (compare the collapsed runs in review 3.2) and removing it understates the method's variance.
3. **The ensemble's gain in accuracy is small and within noise:** 8.16 ± 0.14 against 8.28 ± 0.18, a difference of 0.12 cycles (1.4%), with the five ensembles drawn from the same eight networks and therefore not independent. In mean absolute error the single network is better (6.20 against 6.28). Averaging five networks of this size on this dataset barely moves the point estimate; its effect is on the predicted variance.
4. **Metrics are per window, pooled over units.** Long-lived units and long flights contribute more windows; no per-unit average is given in the tables (the per-unit breakdown is a radar plot). An RMSE of 8.2 "cycles" pooled over 144k windows is not comparable with a last-window C-MAPSS figure nor with CruiseBench's (different cap, sampling and rows).
5. **The cap comes from the simulator's health flag,** which a deployed system would not have. It is physically sensible (review 3.7) and declared.
6. **One set of normalisation statistics over all flight phases and classes**, with altitude and Mach as inputs so that the network can condition on the regime itself.
7. **All methods share one backbone and one data pipeline**, so the comparison among them is clean; the choice of backbone "after preliminary testing" is not documented.
8. **Strengths.** Repeated runs with standard deviations for every method; equal tuning budgets; public code; analysis by subset, unit, flight class and life fraction; an explicit and unflattering out-of-distribution result; a clear statement that differences in accuracy are "statistically insignificant".

### What it means for our study

- **Run-to-run variation on N-CMAPSS is about 0.1–0.2 RMSE at an error of 8.2 (roughly 1.5–2.5%)** for a 187k-parameter network on 238k windows. That is much tighter in relative terms than on C-MAPSS (about 3–4% for small models), because the window count is large; but the number of independent units is small (33), so variation across *unit splits* — which this paper does not measure — is probably larger. If we run N-CMAPSS, the equivalence margin must be set from our own pilot with unit-level splits.
- **An ensemble of five is a weak teacher here by the accuracy criterion** (1.4% better than one member). A student distilled from it cannot gain much through "a better target"; any gain would have to come from regularisation. This matters for the ensemble-teacher arm of the design: before interpreting it we report the ensemble-over-member gap, and where that gap is inside the margin the arm is labelled a no-gap pair.
- **What a teacher could legitimately pass to a student in regression is a variance.** A heteroscedastic teacher provides, per window, a mean and a standard deviation; a student could be trained on the teacher's distribution (a Gaussian KL, or a loss weighted by the teacher's confidence) instead of its scalar output. This is the regression analogue of soft labels, and the attentive-imitation loss of Saputra et al. (review 5.2) and the outlier-rejection scheme of Takamoto et al. (review 5.3) are special cases that use an error-based weight. The benchmark shows such variances are reasonably calibrated in distribution (calibration error 0.05) and wrong out of distribution. We note this as the natural extension if the scalar-matching arms are null; it is not added to the present design.
- **Teachers do not know when they extrapolate.** On units outside the training range, error rises and predicted uncertainty falls. A student trained to copy the teacher will copy that over-confidence. For the boundary analysis this suggests one diagnostic at no extra cost: report teacher–student agreement separately on the hardest test units, since fidelity there is fidelity to an error.
- **Protocol choices we take from it for N-CMAPSS:** inputs W + Xs (18 channels, the same rule as review 3.2); decimation to 0.1 Hz with 30-step windows as a compute-feasible setting (238k training windows for five subsets; about 1.4 GPU-hours per run for a 187k-parameter model on a 1080 Ti); the per-unit cap at the `hs` change as one of the two cap conventions to report.
- **A choice we do not take: the window-level validation split.** Ours is by unit.
- **DS04 is an outlier in difficulty (11.4 against 5.8–8.2)**; pooled N-CMAPSS figures are dominated by it. Results should be given per subset.

---

## 3.7 The N-CMAPSS dataset paper

Arias Chao, Kulkarni, Goebel, Fink. "Aircraft Engine Run-to-Failure Dataset under Real Flight Conditions for Prognostics and Diagnostics." Data 6(1):5, 2021. DOI 10.3390/data6010005. Open access; dataset under CC0. ETH Zürich and NASA Ames.

**Read:** whole paper (14 pages), Tables 1–8, all equations, the technical-validation and usage sections. Table 2's per-set failure-mode columns (which components are degraded in which set) are tick marks that did not survive text extraction and are not reproduced here. **PDF:** `past-papers/3.7_AriasChao2021_N-CMAPSS-dataset.pdf`. **Data:** NASA prognostics data repository, HDF5 files, with loading notebooks.

### What the paper sets out to do

It is a data descriptor: it documents how a new turbofan run-to-failure dataset was generated and what the files contain. It reports no model and no benchmark result.

We review it because N-CMAPSS is the optional second dataset in our plan. Three papers already reviewed use it with different label definitions, splits and sampling rates (reviews 3.2, 3.6, 4.6), and a fourth uses it without stating any of them (1.9). The definitions have to come from the source.

**What was wrong with the original C-MAPSS, according to its own maintainers.** Two of the authors (Goebel, Kulkarni) are from the group that released C-MAPSS. The paper states two limits of the 2008 dataset:
- Operating conditions are "restricted to six snapshots during a standard cruise phase".
- "The onset of an abnormal degradation … is not dependent on the past operating profile. Therefore, the onset of the fault cannot be predicted; only the evolution of the fault can."

The second sentence is the official statement of why the piecewise RUL label exists. Before the fault starts there is no signal from which remaining life could be predicted.

### Method in detail (how the data are generated)

The engine model is the same C-MAPSS simulator, written as `[x_s, x_v] = F(w, θ)`: scenario descriptors `w` and unobservable health parameters `θ` go in; measured signals `x_s` and unmeasured quantities `x_v` come out.

**1. Flight conditions.** Real recordings from one commercial jet (NASA DASHlink, tail 687): altitude, Mach number, throttle-resolver angle and fan-inlet temperature through climb, cruise and descent above 10,000 ft. Flights are grouped by length:

| Flight class | Length | Flights available |
|---|---|---|
| 1 | 1–3 h | 18 |
| 2 | 3–5 h | 149 |
| 3 | over 5 h | 185 |

Each simulated engine is assigned one class for its whole life.

**2. Degradation.** Imposed on the flow and efficiency of five rotating components (fan, low- and high-pressure compressor, high- and low-pressure turbine; the original dataset degraded two). Three parts:
- *Initial wear:* uniform on [0, 0.01] per component, giving a starting health index between 0.9 and 1.0.
- *Normal degradation:* linear, slope −0.001 per flight, until the fault-onset time `t_s`.
- *Abnormal degradation* after `t_s`: `1 − exp(a·t^b)` with `a` uniform on [0.001, 0.003] and `b` uniform on [1.4, 1.6], plus Gaussian process noise (sd 0.001 for efficiencies, 0.002 for flows). Because of the noise, health parameters can improve from one flight to the next: the loss "is not locally monotonic".

**3. Fault onset depends on usage.** Each component is assumed to withstand a random (Gaussian) amount of accumulated energy, the integral of the power it has processed. `t_s` is the flight at which that amount is exceeded. Engines flying long flights reach onset sooner: in DS02, unit 11 (class 3) at 19 cycles, unit 15 (class 2) at 24, unit 14 (class 1) at 36.

**4. End of life.** A health index — the minimum of four normalised margins (stall margins of fan, low- and high-pressure compressor, and exhaust-gas temperature, all at a reference condition) — reaches zero, **or the unit has completed 100 cycles**.

**5. Sensor noise.** Gaussian, with a target signal-to-noise ratio of 65 dB, added to `x_s`. The flight-condition channels already contain real sensor noise.

### What is in the files

Eight sets, DS01–DS08 (DS08 in five files, a–e), **128 units** in total, seven failure modes.

| Set | Units | Flight classes | Rows |
|---|---|---|---|
| DS01 | 10 | 1, 2, 3 | 7.6 M |
| DS02 | 9 | 1, 2, 3 | 6.5 M |
| DS03 | 15 | 1, 2, 3 | 9.8 M |
| DS04 | 10 | 2, 3 | 10.0 M |
| DS05 | 10 | 1, 2, 3 | 6.9 M |
| DS06 | 10 | 1, 2, 3 | 6.8 M |
| DS07 | 10 | 1, 2, 3 | 7.2 M |
| DS08 | 54 | 1, 2, 3 | 35.6 M |

DS02 is the only set with two failure modes. Each file has a development part and a test part with the same variables:

| Variable | Content | Count |
|---|---|---|
| `W` | scenario descriptors: altitude, Mach number, throttle-resolver angle, fan-inlet temperature | 4 |
| `X_s` | measured signals: fuel flow; fan and core speed; temperatures at LPC, HPC, HPT and LPT outlets; seven pressures | 14 |
| `X_v` | virtual sensors: burner-outlet temperature, internal pressures and flows, **the three stall margins**, fuel-flow ratio | 14 |
| `T` | health parameters `θ`: efficiency and flow modifiers of the five components — the imposed degradation itself | 10 |
| `Y` | RUL in flight cycles | 1 |
| `A` | unit number, flight cycle number, flight class, **health state `hs`** (1 before fault onset, 0 after) | 4 |

DS02: development units 2, 5, 10, 16, 18, 20; test units 11, 14, 15.

**Metrics as defined in the paper.** RMSE and NASA's score, with exponents 1/13 for under-estimates and 1/10 for over-estimates, both summed over **all test samples**. There is no "last window" convention as in C-MAPSS.

**Validation performed.** Flight profiles checked to lie inside the simulator's envelope; degradation profiles checked for the intended shape; outputs checked for physical bounds. Two sets had been used before publication (DS01 for diagnostics, DS02 for prognostics).

### What the authors conclude

The dataset is closer to real operation in two respects (full flights, usage-dependent onset) and should make methods "more easily transferable". Because `θ` is provided, it also supports physics-informed methods and diagnostics (detecting `t_s`).

### Critical assessment (of the dataset as a benchmark)

1. **Very few independent units.** DS02 has six development and three test engines. Millions of rows hide the fact that the number of independent degradation trajectories is two orders of magnitude smaller than in C-MAPSS (100–260 training engines per subset). Variance across engines is large, and a random split of *windows* shares engines across splits.
2. **RUL is in flight cycles and lives are short.** A cap at 100 cycles is built into the generator; DS02 onsets are at 19–36 cycles. An RMSE of 5–8 cycles (reviews 3.6, 4.6) is a large fraction of a life, and numbers are not comparable with C-MAPSS RMSEs in any sense.
3. **The label is constant within a flight.** Every one of the thousands of rows of a flight carries the same RUL. Per-row RMSE over "all test samples" weights each unit by its recorded seconds, so long-flight engines dominate. Papers differ on whether they score per row, per window or per flight.
4. **The files contain variables that must not be inputs.** `T` is the degradation itself. `X_v` contains the stall margins from which the end-of-life criterion is computed. A model given `X_v` is handed three of the four quantities that define failure. Papers differ on whether virtual sensors are used; a result that uses them describes a different task.
5. **Flight class is partly a proxy for life.** Onset depends on accumulated energy, hence on flight length, and class is fixed per unit. A model can infer class from the scenario descriptors within one flight. With three test units of three different classes in DS02, some of what looks like prognostic skill may be class recognition.
6. **The cycle counter is in the auxiliary data** and normal degradation is linear in it. As in C-MAPSS, a model that sees age has a shortcut (our cycle-index control; review 4.7).
7. **No preprocessing is prescribed.** Sampling rate, window, normalisation, label cap and validation split are left to the user, and the papers reviewed chose differently in every one.
8. **Accelerated and simplified.** The authors' own limits: engines live tens of flights where real ones live thousands; only faults expressible as flow and efficiency changes; one aircraft's flight records; noise level assumed, since "there were no real data available to characterize true noise levels". It is still a simulation.
9. **The table of which components fail in which set is essential for cross-set experiments** (review 1.9 transfers between DS04, DS01 and DS03) and should be quoted from the PDF, not from a text extraction, by anyone designing such an experiment.

### What it means for our study

- **Definitions to fix if the optional N-CMAPSS stage runs** (stated in every table):
  - inputs: the 4 scenario descriptors and the 14 measured signals only; no `X_v`, no `T`, no cycle counter;
  - label: constant until the unit's fault onset given by `hs`, then decreasing by one per flight (the choice of review 3.6), since before onset the data contain by construction only slow linear wear;
  - split: by unit, with validation units taken from the development units;
  - subset: DS02 with the published six/three division, for comparability with the graph-network papers;
  - decimation factor, window and stride stated;
  - scoring: per flight as the primary figure (one prediction per unit and cycle, aggregated from its windows), with per-window RMSE alongside for comparison with published numbers.
- **The number of independent units limits what distillation experiments can show there.** With six training engines a data-fraction sweep has at most six levels, and each seed's split leaves four or five engines. Seed variance will be dominated by which engines are held out. N-CMAPSS can serve as a check that a finding from C-MAPSS is not peculiar to it. It cannot carry the boundary analysis. This strengthens the decision to keep it optional and last.
- **An argument for our analysis by RUL band on C-MAPSS.** The maintainers say that in C-MAPSS the fault onset is unpredictable from the data. The flat part of the piecewise label and the knee are therefore regions where no model, teacher included, has information; the label there is a convention. Any effect of a teacher at the knee is an effect on how a convention is fitted, not on prognostic skill. In N-CMAPSS the onset is tied to usage and marked by `hs`, so the same analysis has a ground truth.
- **A natural experiment for the "teacher as denoiser" mechanism, recorded as a possible extension.** The files contain the noise-free degradation state `θ`. A teacher given `θ` (privileged information) and a student given only `W` and `X_s` is a clean case of a teacher that knows something the labels do not carry. It is outside the costed plan.
- **A citable description of what C-MAPSS lacks**, written by its own authors, for the limitations section of our paper.

---

## 3.8 The C-MAPSS dataset paper (added 2026-10-22)

Saxena, Goebel, Simon, Eklund. "Damage Propagation Modeling for Aircraft Engine Run-to-Failure Simulation." Proc. 1st International Conference on Prognostics and Health Management (PHM08), Denver CO, October 2008. NASA Ames / NASA Glenn / GE Global Research.

**Read:** whole paper (9 pages), Tables 1–3, equations 1–11, Figures 1–11, references. **PDF:** shipped inside the dataset download as `CMaps/Damage Propagation Modeling.pdf` (local copy `Downloads/archive/CMaps/`; also copied to `past-papers/3.8_Saxena2008_C-MAPSS-damage-propagation.pdf`). The dataset's own `readme.txt` names this paper as the reference for FD001–FD004 and gives the subset table (FD001: 100/100 engines, one condition, HPC fault; FD002: 260/259, six conditions, HPC fault; FD003: 100/100, one condition, HPC + fan; FD004: 248/249, six conditions, HPC + fan).

### What the paper does

Describes how run-to-failure trajectories were generated with the C-MAPSS simulator (a 90,000 lb-thrust turbofan model in MATLAB/Simulink, run closed-loop) for the PHM'08 data challenge.
- **Degradation:** flow and efficiency of a module follow `1 − d − exp(a·t^b)` (eqs. 5–6) with initial wear `e0, f0 ∈ [0.99, 1]`, `a ∈ [0.001, 0.003]`, `b ∈ [1.4, 1.6]` (eqs. 9–10). The trajectory is masked by a mixture of two noise distributions (process noise; between-flight maintenance is modelled as noise, so health is "not locally monotonic", Fig. 5), fed to the simulator, and measurement noise is added to every output.
- **End of life:** a health index equal to the minimum of normalised fan, HPC and LPC stall margins and an EGT margin (eq. 8; limits 15% stall margin, about 2% EGT margin) reaches zero. The margins are not given to participants.
- **Outputs:** 21 of the simulator's 58 outputs (Table 2: T2, T24, T30, T50, P2, P15, P30, Nf, Nc, epr, Ps30, phi, NRf, NRc, BPR, farB, htBleed, Nf_dmd, PCNfR_dmd, W31, W32) plus three operational settings; one snapshot per flight.
- **Challenge data:** HPC degradation under six combinations of altitude (0–42k ft), Mach (0–0.84) and TRA (20–100); training trajectories run to failure, test and validation trajectories truncated; test RUL 10–150, validation RUL 6–190 (the latter not announced).
- **Score (eq. 11):** asymmetric exponential sum over units under test, `a1 = 10`, `a2 = 13`, with `d = estimated − true RUL`.
- **Discussion of the metric:** the authors note the score could weight short true RULs more and should be paired with a correlation-type metric, because equal aggregate scores can hide very different behaviour (Figs. 10–11).

### Critical assessment

1. **Equation 11 as printed contradicts its own text and figure.** It pairs `a1 = 10` with `d < 0` (early) and `a2 = 13` with `d ≥ 0` (late), which would penalise *early* predictions more. The text says "late predictions were more heavily penalized", and Fig. 9 is steeper on the positive-error side (about 150 at +50 against about 40 at −50; `exp(50/10) − 1 = 147`, `exp(50/13) − 1 = 46`). The field's convention — early: `exp(−d/13) − 1`, late: `exp(d/10) − 1` — follows the text and the figure; so does our code (`evaluate_test.nasa_score`) and the N-CMAPSS paper (review 3.7). We state this in the paper.
2. **The paper describes the PHM'08 challenge data, not FD001–FD004 as such.** It says "degradation of other modules was not included intentionally in the challenge data", yet FD003/FD004 contain a fan fault, and one-condition sets are not described. FD001–FD004 were generated by the same process; the subset-level facts (engine counts, conditions, fault modes) come from the dataset readme, which we cite alongside.
3. **The mapping from file columns to physical sensors is by order.** The readme calls the columns "sensor measurement 1 … 21" without names; the paper's Table 2 lists 21 outputs. Every C-MAPSS paper we reviewed maps column k to the k-th row of Table 2. Under that mapping our 14 inputs are T24, T30, T50, P30, Nf, Nc, Ps30, phi, NRf, NRc, BPR, htBleed, W31, W32; the seven dropped are T2, P2, P15, epr, farB, Nf_dmd, PCNfR_dmd. Checked on the training files 2026-10-22: within each operating regime these columns take at most 3 distinct values in both subsets (s1, s5, s18, s19: exactly 1; s10, s16: 1 on FD001, 2 on FD002; s6: 2 and 3) — they carry no degradation signal. That is a property of the data, independent of the name mapping; the names matter only for interpretation.
4. **The score is summed, not averaged**, so it grows with the number of test engines (100 on FD001, 259 on FD002) and cannot be compared across subsets. We report it per subset only.
5. **Small typos:** Table 1's last row reads "HPT flow modifier / LPT_flow_mod" (should be LPT); Section IV.B heading reads "Coffin-Mason". Neither matters here.

### What it means for our study

- The citation for the dataset is now read; the paper can cite it, with the readme for the subset table.
- Our score definition is the one the authors describe in words and plot; the equation's typo is noted in the paper's Method section.
- The authors' own remark that an aggregate score needs a companion metric supports reporting RMSE as primary and the score as secondary (protocol §14), and the per-seed paired analysis rather than single aggregates.
- The noise process (mixture process noise, between-flight "maintenance", measurement noise) sets an irreducible floor on per-cycle RUL error; a teacher cannot remove noise that is in the labels' inputs by construction. This is one reason a larger model need not beat a small one on these data.

---

## What Part 3 establishes

1. **On the multi-condition subsets, protocol outweighs architecture.** Under a leakage-safe factorial design of 1,080 runs (3.1), per-condition normalisation lowers RMSE by 4.39 on FD002 and 7.40 on FD004, in 90 of 90 matched cells on each; normalisation and the RUL cap together explain over 80% of the variance among small models there, architecture 8–11%. On FD001/FD003 architecture explains about three quarters. Published distillation gains of 0.8–1.6 on FD002/FD004 sit on top of a choice worth four to seven.

2. **The protocol we adopt, with its sources.**
   - Regime key `(round(op1), round(100·op2), round(op3))` per record; statistics per regime from training engines only (3.1; the K-means equivalent in reviews 4.5, 4.7).
   - Engine-level validation split, redrawn per seed (3.1, 3.5); no engine in two splits, asserted in code (3.1, 3.4).
   - Windows are built after units are assigned to splits (3.4).
   - Official test set, last window per engine; first-cycle padding for short engines (3.1; review 4.5).
   - Selection on validation RMSE only; the test set is opened once per arm (3.1, 3.5).
   - Nine reporting fields in every table caption (3.1).
   - Both capped-test and uncapped-test RMSE reported, since they differ by several units (3.1; reviews 2.5, 4.5).

3. **Noise levels to plan against.**
   - Small models, 15 epochs: seed standard deviation 0.1–0.45 (3.1).
   - Single runs under a 20% engine hold-out differ by about 2 RMSE between nominally equivalent conditions (3.3: error non-monotone in the amount of data removed).
   - A published Transformer re-run by another group with validation-based selection is 0.9–2.1 worse than its paper (3.3).
   - N-CMAPSS, 187k-parameter network on 238k windows: seed standard deviation 0.1–0.2 at an RMSE of 8.2 (3.6); two of ten runs discarded as anomalous.
   - Recurrent models can collapse to a constant on N-CMAPSS (3.2: near-zero spread at high error).

4. **Under one tuning budget and an honest protocol, simple models lead (3.5).** XGBoost 11.57 / 12.80 / 11.92 / 14.58; MLP 12.73 / 13.09 / 12.06 / 14.60; LSTM 13.23 / 13.13 / 12.84 / 14.19; Transformer and TCN behind. These are single-seed figures with 30 trials, so the ordering is indicative; the levels are the nearest published reference for what our own baselines should reach. A tree ensemble and an MLP are rows in our RQ4 table.

5. **The NASA score cannot be tuned or trusted on a small validation set.** Models tuned for the score scored worse on it than models tuned for R² (3.5); 5% of engines carry 74–90% of a score difference (3.1).

6. **"Best of N" is not an estimate.** 3.3 selects the best of ten runs on a 20-engine validation set and its "single" and "ensemble" figures differ by −3.4 to +1.8; 3.2 reports the best test epoch per run. We report means and intervals over all seeds.

7. **Leakage has two levels, and only the engine-level split removes both on C-MAPSS.** Window-level random splitting with stride 1 gives 99.9% accuracy where a leakage-controlled split gives 30% (3.4); but a chunk-based split that guarantees no shared rows still puts the same engine on both sides (3.4, our reading). The uncertainty benchmark draws its validation set by shuffling windows (3.6), so its model selection is leaked while its test figures are not.

8. **An ensemble of identical networks gains little accuracy:** five heteroscedastic networks 8.16 ± 0.14 against 8.28 ± 0.18 for one, on N-CMAPSS (3.6). An ensemble teacher is not automatically a strong teacher; the ensemble-over-member gap is reported before the ensemble-teacher arm is interpreted.

9. **Teachers do not know when they extrapolate (3.6):** on test units outside the training range, error rises and predicted uncertainty falls. A student that copies its teacher copies that.

10. **N-CMAPSS rules for the optional stage.** Inputs W + Xs only (18 channels); no virtual sensors, health parameters, unit, cycle, flight class or health state in the features (3.2, 3.6, 3.7). The virtual sensors include the three stall margins from which end of life is computed, and the generator stops every unit at 100 cycles (3.7). State subsets, sampling factor, window, stride, cap, and whether the metric is per window, per flight or per unit (3.2's table of fifteen incompatible protocols). DS02 has six training units; DS04 is far harder than the rest (3.6). Results are within-study only.

11. **A decision recorded:** we evaluate the validation-selected checkpoint without refitting on training + validation engines. Refitting gains 0.2–1.1 RMSE on FD002/FD004 (3.1) but would require refitting teachers as well; every arm is treated alike, so comparisons are unaffected and absolute numbers are slightly conservative.
