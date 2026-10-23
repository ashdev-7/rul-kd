# Plan of action — v1.3

v1.3 (2026-10-06, after the final in-depth pass over all 54 sources): the teacher-free comparison becomes a headline question (hypothesis H7) with five teacher-free arms on all subsets; every teacher-using method gains a label-derived "twin"; a fixed set of diagnostics is logged for every run; four boundary axes are added on FD001; gates G3 and G4 are reworded; the table of alternatives gains a tree ensemble and an MLP; budget revised. Reasons: `literature-review/00-synthesis.md` §3.2, §7.2, §7.3 and `decision-log.md` F-012, D-023, D-024. Changes are marked "v1.3". Additions are tiered: **A** = all subsets, core; **B** = FD001 (plus one other subset where stated); **C** = recorded follow-up, not costed.

v1.2 (2026-10-05, after the last nine papers were read; 53 sources in total): gate G1 closed as a final pass; Stage 5 gains a replication arm for the three-paper pair, variance as a pre-registered outcome and two controls; two harness tests added; budget revised. Reasons: `literature-review/00-synthesis.md` §4, §7.3 and `decision-log.md` D-019 to D-021. Changes are marked "v1.2".

v1.1 (2026-10-05, after the full-text review of 45 sources): Stage 1 marked as done except for the papers that could not be obtained; Stage 5 gains three diagnostics and makes the teacher-free controls mandatory; budget revised. Reasons are in `literature-review/00-synthesis.md` §6 and `decision-log.md` D-017. Everything not marked "v1.1" is unchanged from v1.0.

Date: 2026-10-05. Replaces v0.1. Built on `problem-statement.md` (now v0.3), `literature-review/00-synthesis.md` and `verification-record.md`.

## 1. Rules that apply to every step

1. The archive (`rul-kd-archived/`) is read-only. No code, number or setting is taken from it without re-verification.
2. Every decision is logged in `notes-for-selff.md` (what, why, how, when, where) and, if it changes the study, in `decision-log.md`.
3. Each stage ends in a gate with a pass criterion written before the stage starts. A failed gate changes the paper; it is not worked around.
4. The test set is evaluated once, by a script that refuses to run a second time.
5. Results are written only by code, each with its config, seed and git commit.
6. A number enters a document only with its source. Anything not read in full is labelled.

## 2. Assumptions to confirm

| Assumption | Used for | Status |
|---|---|---|
| Kaggle gives about 30 GPU-hours per week and sessions end after roughly 9–12 hours | Budget in §5 | **Assumed; check your account** |
| One training run takes about 1 minute with early stopping and about 4 minutes on a long fixed schedule | Budget in §5 | Estimated from the archive's logs (about 56 s per run, different GPU). Measured properly at gate G3 |
| N-CMAPSS can be stored and loaded within Kaggle's limits | RQ3 on a larger dataset | Unchecked |
| No deployment device | RQ4 limited to CPU | Until you say otherwise |

## 3. Stages and gates

### Stage 0 — Reset, survey, verification (done)

Archive reviewed; first survey and matrix written; cross-check done with six errors found and fixed (`verification-record.md`). Gate G1 was a provisional pass at that point (final pass in Stage 1).

### Stage 1 — Close the literature (done, v1.3)

54 sources read and reviewed in depth, each rewritten to one template in the final pass (v1.3; about 100,000 words in parts 1–8) in `literature-review/` (parts 1–8), with the synthesis in `00-synthesis.md` and the search method and unread sources in `09-…`. `literature-matrix.csv` has 40 rows. Exact loss definitions are recorded for every method to be implemented (reviews 1.1–1.7, 1.11, 5.1–5.3, 7.1–7.4). PDFs are in `past-papers/`.

**Gate G1: pass, final** (decision log D-019). Kurnianingsih et al. publish a five-seed null on FD001 for a pair with a 0.37 RMSE gap; the ICT Express review contains no methodological criticism. Neither contains an equal-budget comparison on a pair with a gap, a teacher-free control, a replication of the published pairs, or a boundary analysis. The positioning changed and is recorded in `problem-statement.md` v0.3.

v1.3: Ren 2023 has been read (review 1.11). Still optional and not blocking: Cao 2024 (IEEE IoT Journal, DOI 10.1109/JIOT.2024.3404112), a teacher-free mutual-distillation scheme and the closest unread paper to H7. The paper will state that it was not read unless it is obtained.

### Stage 2 — Protocol and pre-registration (about 1 week, no GPU)

Write `protocol.md`. Proposed defaults, each to be confirmed and logged:

| Item | Proposal | Basis |
|---|---|---|
| RUL cap | 125 main; 130 for the replication arm | Common convention; KDnet-RUL and CAKD use 130 |
| Window, stride | 30, 1 | KDnet-RUL, CAKD, A-DDF, LiteGKD |
| Sensors | The 14 commonly retained; operating settings not fed as inputs | Same papers; the archive's noise-channel fault |
| Normalisation | z-score fitted on training engines only; per condition on FD002/FD004 with regimes assigned from training engines | Gupta 2026; archive fault |
| Split | By engine, 80:20, redrawn per seed | Gupta 2026; LiteGKD |
| Target | Divided by the cap | Archive fault (slow start, unscaled output) |
| Short test windows | Padding rule fixed and identical in training | Archive fault; Gupta checklist |
| Optimiser, schedule | AdamW; one schedule for all models; long fixed epoch budget with best-validation checkpoint | Beyer et al. on long schedules; archive stopped at about epoch 16 |
| Seeds | 10 per cell; a seed fixes split, initialisation and data order; teacher and student of a pair share the split | Seed sd 0.3–0.9 in the archive |
| Tuning | Random search with the same number of trials for student-alone and for each KD method, on validation only | The gap in the literature |
| Validation metric | Computed on last-window-style samples as well as all windows | Archive: validation did not predict test |
| Reporting | Gupta's nine fields in every table caption | Gupta 2026, Table 3 |
| Test RMSE (v1.3) | Both against capped and against uncapped test labels | Reviews 3.1, 2.5: they differ by several units |
| Refit (v1.3) | None: every arm is evaluated at its validation-selected checkpoint, without refitting on training + validation engines | Review 3.1: refitting gains 0.2–1.1 on FD002/FD004 but would need teachers refitted too; all arms treated alike |
| Baseline loss (v1.3) | MSE | Review 5.3: an L1 baseline changes what "robust" arms are compared with |
| Batches (v1.3) | Drawn across engines and life stages, identically for an arm, its twin and the baseline | Reviews 7.1, 7.4: relational targets are normalised within the batch |
| What a seed controls (v1.3) | Split, teacher initialisation and training, student initialisation and data order. A second analysis re-seeds the student only, with split and teacher fixed, so the two sources of variance are reported separately | Review 1.8: a three-seed table that does not say what the seed controls; review 2.2 |

Analysis fixed in advance:
- Paired differences across seeds (same seed, same split) for KD versus student-alone; bootstrap confidence intervals; Wilcoxon signed-rank; Holm correction across methods.
- An equivalence margin for "no effect" claims, set before training from the measured seed standard deviation.
- Variance comparison between arms for RQ2b.
- Fidelity (student–teacher agreement) reported separately from accuracy, with an independently trained network of the teacher's architecture as the reference level (v1.1; Stanton et al.).
- Errors reported by RUL band — at the cap, around the knee, late life — as well as overall (v1.1; 39–49% of training windows sit at the cap, where teacher and label coincide).
- Equal-total-compute rule (v1.1): where a teacher is trained only to distil, the student-alone arm is also reported with the teacher's training cost spent on it (extra tuning trials, or selection among extra seeds).
- (v1.3) **Teacher-free share (H7).** For each subset and pair: (best teacher-free arm − student alone) divided by (best teacher-based arm − student alone), with a bootstrap interval over seeds; reported only where the denominator exceeds the equivalence margin.
- (v1.3) **Planned contrast for the size sweep:** gain at the middle sizes minus the mean gain at the two extreme sizes, one test, replacing any after-the-fact choice of the best size (review 8.1).
- (v1.3) **Subset contrast for relational arms (H8):** gain of RKD and PKT over their label-derived twins on FD003/FD004 minus the same on FD001/FD002.
- (v1.3) **Diagnostics logged for every run, with no extra training:** training error; validation and test error by RUL band; signed error and NASA score; calibration slope of predicted against true RUL; stopping epoch; label-fit and teacher-fit separately; fidelity to the teacher on held-out engines; the teacher's training error; adapter reconstruction error for hint-type arms; checkpoint hash.
- (v1.3) Budget is counted over all stages of a multi-stage method; GPU-hours including teacher training are reported beside the configuration count (reviews 6.4, 6.7).

Also in this stage: the experiment grid with a GPU-hour count per cell, cut to fit the quota (§5).

**Gate G2.** Pass when a co-author who did not write `protocol.md` signs it off, Gupta's checklist is satisfied, and the grid fits the stated number of quota-weeks.

### Stage 3 — Harness (about 2 weeks, light GPU)

1. New repository in a new folder; nothing copied from the archive without review.
2. Layout for Kaggle: code in a git repository that a notebook clones; a manifest lists every run; each run writes one result file and is skipped if that file exists, so a session that dies loses at most one run; results are pushed out at the end of every session.
3. One training function for every model and arm.
4. Tests: no engine in two splits; windows built only after units are assigned to splits (v1.3; review 3.4); scalers fitted on training engines only; label alignment; padding; same seed gives identical numbers through every call path; parameter counts. v1.2: no quantity computed on validation or test data enters any training loss (Reinforced KD uses validation batches in its reward); arms compared with each other receive the same total number of epochs (a distil-then-fine-tune schedule is matched by a student-alone arm of equal length).
5. Timing benchmark: seconds per run for each family and size, to replace the estimates in §2.

**Gate G3.** All must hold:
- The rebuilt KDnet-RUL teacher and student have exactly 114,753 and 8,949 weights (verified from the paper's Table IV). v1.3: the teacher count is reached only by a bidirectional five-layer LSTM (112,640) with a 64 → 32 → 1 regressor (2,113) — our arithmetic, since the paper does not say "bidirectional". Both the bidirectional and the unidirectional form are built; which one reproduces the count is recorded.
- Under KDnet-RUL's own protocol (cap 130, min-max, 9:1, batch 256, Adam 1e-3, 160 epochs) the teacher's 10-seed mean on FD001 falls inside a band around the published 13.17. v1.3: the band is fixed in `protocol.md` before the run and is not narrower than the measured seed standard deviation; a result outside it is recorded with its cause, since an independent re-run of a published Transformer came out 0.9–2.1 worse than its paper (review 3.3).
- v1.3: every student-alone baseline beats a constant predictor by a wide margin and lies inside the published range for its subset. An RMSE near 30 on FD002/FD004 is the signature of global normalisation (reviews 2.6, 3.1) and fails the gate.
- Two runs with the same seed give identical results.
- Measured run time confirms the grid fits the quota.

If the student-alone result under that protocol differs from the published 15.40, that is recorded as a first result, not as a harness failure.

### Stage 4 — Baseline strength, RQ1 (about 2 weeks of quota)

1. Three families at five sizes each (roughly 1k to 500k parameters), four subsets, 10 seeds, labels only. v1.3: the five sizes of the student family are scaled copies of one design (review 8.1), so that the size sweep in Stage 5 changes one thing.
   - v1.3, CPU only: a gradient-boosted tree on window statistics and an MLP, tuned with the same number of trials (review 3.5 has XGBoost at 11.57 / 12.80 / 11.92 / 14.58 and an MLP at 12.73 / 13.09 / 12.06 / 14.60 on one seed; review 2.4 deploys a tree). They are rows in the RQ4 table and reference levels for G4.
   - v1.3: a cycle-index control — the student alone with and without elapsed cycles as an input — so that "knowing the engine's age" is separated from anything a teacher adds (reviews 4.7, 3.7).
2. The published students (dilated CNN 8,949; BiGRU 20,753) and teachers, tuned with the same budget.
3. Plots of validation RMSE against size with seed spread.

**Gate G4 — is there a gap to close?** For each subset and family: the large model beats the small one on validation by more than two seed standard deviations. v1.3: the comparison is against the *tuned* student alone, and every teacher–student pair that fails it is labelled a "no-gap pair" in all later tables (the published null of review 1.6 was obtained on such a pair; in review 4.6 a 10k-parameter model beats the KDnet-RUL teacher's architecture).
- Gap on some subsets: distillation is studied there; the others are reported as "nothing to recover".
- No gap anywhere: H1 holds. Stage 5 shrinks to confirming that KD adds nothing, and the data-fraction sweep becomes the main experiment.

### Stage 5 — Distillation, RQ2 and RQ3 (about 8 weeks of quota; v1.3, was 6–7)

Order of work, so that a quota shortfall cuts the least important part:
1. Output matching versus tuned student-alone, all pairs, all subsets, 10 seeds. Answers H2, H3, H5.
   - 1a (v1.1; widened in v1.3, tier A). **Teacher-free arms** on two pairs, all subsets, ten seeds: (i) born-again training, (ii) generation-wise / moving-average self-teacher, (iii) previous-mini-batch consistency, (iv) mutual learning between two students, (v) an ensemble of independently seeded students as the teacher, with the ensemble itself also scored. Required before any positive claim, and reported as hypothesis H7. Published tables already contain four of these: 14.52 and 15.13 on FD001 against a student alone at 15.40 (review 1.1); 14.92 against 15.65, better than standard distillation from the LSTM (review 1.2); 12.51 against 14.37, better than every single-teacher method (review 1.11).
   - 1b (v1.1). **Regularisation-sweep diagnostic**, FD001 and FD002, one pair: student-alone and output-distilled students at four regularisation strengths. If the gain shrinks to zero as the baseline approaches its best setting, the effect is regularisation (ridge theory, review 5.5). v1.2: pruning with fine-tuning is a third arm here, since it improved an under-trained small RUL model in review 2.6; if all three help the weak baseline and none helps the tuned one, the common cause is regularisation.
   - 1c (v1.1). **Weight diagnostic**, FD001 and FD002: α ∈ {−0.5, 0, 0.5, 1, 1.5}. Checks the sign rule and reports pure distillation. v1.2: one matched temperature control (temperature 4 at the same α) as a replication of the cancellation shown by Kurnianingsih et al.
   - 1d (v1.2). **Replication arm for the three-paper pair** (LSTM 114,753 → CNN 8,949): student alone, standard KD, attention transfer, RKD and PKT, ten seeds each, under the group's protocol (cap 130, min-max, 9:1) and under ours. The literature gives 14.64–15.65 for the student alone on FD001, 13.82–15.44 for standard KD and 13.48–13.91 for attention transfer; this arm says which, if any, is reproducible.
   - 1e (v1.2). **Variance as an outcome (H6).** For every arm in item 1 and 1a, the seed standard deviation with a bootstrap interval, and a test on variances between arms. Kurnianingsih et al. report 0.41 → 0.12 from five seeds.
2. Data-fraction sweep (10, 25, 50, 100% of training engines) on two subsets, two pairs. Answers H4. v1.1: two designs — (a) teacher and student both see the fraction; (b) teacher trained on all engines, student sees the fraction and the teacher's predictions on the rest. Design (b) is the setting in which distillation gains were actually observed elsewhere (Hinton et al.; scaling-laws paper).
3. Feature, attention and relation methods on the pairs where G4 found a gap. Attention transfer first: it is the largest reported effect (CAKD) and the most informative replication.
   - 3a (v1.3, tier B: FD001 and FD003; the two relational twins on all four subsets for H8). **A label-derived twin for every teacher-using method**, run with the same budget:

     | Method | Twin without a teacher | Review |
     |---|---|---|
     | Output matching | smoothed or neighbour-averaged labels with a Huber loss | 5.3, 5.6, 8.2 |
     | Teacher-bounded loss (both published forms: label-pull and teacher-pull) | hard-example weighting by the student's own error | 5.1, 5.2 |
     | Attentive imitation | life-stage (RUL-dependent) weighting; teacher errors computed out-of-fold | 5.2 |
     | Teacher outlier rejection | two-headed student on labels | 5.3 |
     | Binned response | label-smoothed histogram target | 1.4 |
     | FitNets | label-free pre-training of the same layers (reconstruct the window), then equal total updates | 7.2 |
     | Attention transfer | fixed temporal prior as the target map | 7.3 |
     | RKD | label distances `|y_i − y_j|`, batch-normalised, as the target for embedding distances | 7.1 |
     | PKT | label kernel `exp(−(y_i − y_j)²/2s²)` as the target distribution | 7.4 |

   - 3b (v1.3, tier B, FD001). Negatively correlated *students* as a teacher pool, with the pairwise correlation of their errors reported (reviews 1.7, 6.6).
4. Capacity-ratio sweep. v1.1: expect an inverted U over student size, not a monotone trend; at least five student sizes and three teacher quality levels including an early-stopped teacher.
   - 4a (v1.3, tier B, FD001 and FD002). **Teacher quality as a continuous moderator:** the distilled student's error plotted against the teacher's validation error, across families and across three early-stopped checkpoints of one teacher (reviews 6.2, 6.7, 5.5).
   - 4b (v1.3, tier B, FD001 and FD002). **Schedule control:** the teacher term switched off for the final phase of training (reviews 6.2, 1.6; all four feature-method papers decay it).
5. (v1.1) **Function matching**: teacher queried on mixup and perturbed windows, with a long schedule and with early stopping. The one output-level method that is not label blending. v1.3 (tier B, FD001): made into a **transfer-set axis** — same windows; within-regime mixup or jitter; unlabelled real windows — with the amount of extra input varied, the label term on and off, and the same schedule and augmentation given to the student alone. Use of test-engine *inputs* as unlabelled data is flagged as transductive and reported separately. In linear theory same-input distillation dominates an equal number of fresh inputs (review 5.5) and the benefit is not monotone in their amount (5.6), so no direction is assumed.
6. Label-noise sweep at the knee, with LiteGKD's noise-corrupted-target control. v1.3: run as a dose (three noise levels) so that a dose–response can be read (review 5.3).
7. Teacher-bounded, attentive-imitation and binned-response losses.
8. (v1.1, only if quota remains) Extension cell: frozen foundation-model teacher with cached predictions (review 4.7), reported separately because the teacher sees the whole engine history. v1.3: preceded by a contamination check (was the benchmark in the model's pre-training corpus? review 8.3) and read against the cycle-index control of Stage 4.
9. (v1.3, tier C — recorded, not costed) A variance-predicting teacher (review 3.6); a sequence-output student matched to the teacher's RUL trajectory at several scales (8.2); disagreement-seeking perturbations as transfer inputs (5.8); one teacher-assistant condition on a pilot (6.4); on N-CMAPSS, a teacher given the noise-free health parameters as privileged input (3.7).

**Gate G5.** Per cell: the paired gain exceeds the pre-set margin, or equivalence within the margin is shown, or the cell is reported as inconclusive. The result is the map of these three outcomes.

### Stage 6 — Alternatives and cost, RQ4 (about 1 week, mostly CPU)

0. (v1.3) The table has one row per route to a small model: tuned student alone; distilled student (best teacher-based arm); best teacher-free arm; pruned teacher; quantised student; gradient-boosted tree; MLP. Each row carries accuracy with interval, parameters, file size, measured latency, and total training GPU-hours including any teacher.
1. Magnitude pruning and INT8 quantisation of teachers and students. v1.2: structured pruning, or unstructured pruning reported as an accuracy experiment only; quantisation-aware training as well as post-training quantisation (static post-training INT8 destroyed a 33k model in review 1.6; dynamic INT8 and unstructured pruning slowed CPU inference in review 2.6).
2. Exported file size; single-thread CPU latency with repeats and spread.
3. A device measurement only if hardware is available by then.

**Gate G6.** Latency repeats within 5% across sessions.

### Stage 7 — Test evaluation and writing (about 3 weeks)

1. Freeze code, configs and selected models. Run the test set once.
2. Write around RQ1–RQ4; release code, configs, per-seed results.
3. Venue chosen from the outcome:

| Outcome | Realistic targets |
|---|---|
| Boundary result on C-MAPSS and N-CMAPSS | IJPHM; a mid-tier reliability or applied-AI journal |
| Negative result on C-MAPSS only | PHM Society conference; IJPHM technical brief |
| Replicated positive gain with a mechanism | Mid-tier journal |

## 4. Timeline

About 17 weeks end to end if the assumptions in §2 hold (v1.3; was 15): stages 1–3 in weeks 1–4, stage 4 in weeks 5–6, stage 5 in weeks 7–13, stage 6 in week 14, stage 7 in weeks 15–17. Stages 1 and 2 need no GPU and can overlap.

## 5. Compute budget (rough; replaced by measured numbers at G3)

| Block | Runs | At about 4 min each | Quota-weeks at 30 h |
|---|---|---|---|
| Stage 3 reproduction and timing | about 100 | 7 h | 0.2 |
| Stage 4: 3 families × 5 sizes × 4 subsets × 10 seeds, plus tuning | about 900 | 60 h | 2 |
| Stage 5 item 1: 5 pairs × 4 subsets × 2 arms × 10 seeds, plus tuning | about 700 | 47 h | 1.6 |
| Stage 5 item 2: 4 fractions × 2 subsets × 2 pairs × 2 arms × 10 seeds | 320 | 21 h | 0.7 |
| Stage 5 items 3, 4, 6, 7 (v1.0 items 3–6) | about 1,200 | 80 h | 2.7 |
| v1.1 additions: controls 1a (160), diagnostics 1b–1c (260), fraction design (b) (120), function matching (140) | about 680 | 45 h | 1.5 |
| v1.2 additions: replication under the group's protocol (200), pruning arm in the regularisation sweep (80), temperature control (20) | about 300 | 20 h | 0.7 |
| v1.3 tier A: three more teacher-free arms on two pairs × 4 subsets × 10 seeds, mutual learning counted twice (320) | about 320 | 21 h | 0.7 |
| v1.3 tier B: nine twins × 2 subsets × 10 seeds (180) + two relational twins on two more subsets (40) + negatively correlated pool (30) + teacher-quality checkpoints (60) + schedule control (40) + transfer-set amounts (60) + noise doses (40) + cycle-index control (80) + student-only re-seeding analysis (40) | about 570 | 38 h | 1.3 |
| Total | about 5,100 | about 340 h | about 11.3 |

The v1.3 additions are almost all small-student runs, which the timing benchmark at G3 is expected to show are well under the 4-minute figure used here; the hour and week columns are therefore upper estimates on an assumption that is still unconfirmed (§2). Tree and MLP baselines run on CPU and are not counted.

Ways to stay inside the quota, in order of preference: run several small models in parallel on one GPU; train the smallest models on CPU; drop tier B items in this order — transfer-set amounts, noise doses, negatively correlated pool, then the non-relational twins on FD003; then Stage 5 items 6, 5, 4. Tier A and the seed count are cut last: the teacher-free arms and the tuned twin are the paper.

## 6. Risks

| Risk | Effect | Response |
|---|---|---|
| (v1.2, resolved) Kurnianingsih 2026 or the ICT Express review already covers the planned comparison | It covers one cell: FD001, one pair without a gap, null result | Positioning changed to a re-evaluation of conflicting published results; `problem-statement.md` v0.3 |
| A reviewer says the null is already known | Novelty questioned | Table of what that paper leaves open (synthesis §4); pairs with a gap; four subsets; replication of the positive results; controls; boundary |
| No capacity gap anywhere (G4) | No positive case | Negative result plus data-fraction boundary |
| Leakage-safe numbers look worse than the literature band | Reviewer objection | Replication arm under KDnet-RUL's own protocol shows the harness reproduces published teachers |
| Quota or session limits slower than assumed | Stage 5 overruns | Priority order in Stage 5; resumable manifest |
| N-CMAPSS does not fit on Kaggle | H4 tested on C-MAPSS only | Data-fraction sweep still gives a boundary; weaker venue |
| Paywalled competitor missed | Novelty claim wrong | Author-copy requests; state the search limits in the paper. v1.3: the specific case is Cao et al. 2024 (online mutual distillation for RUL) |
| (v1.3) Teacher-free arms match the teacher-based ones | The headline becomes "the teacher is not needed", which some co-authors may read as a negative result | It is the more interesting finding and has support in three published tables; framed as a measured share (H7) with intervals |
| (v1.3) The grid has grown to about 11 quota-weeks on unconfirmed assumptions | Overrun | Tier B is FD001-centred and cut first, in the stated order; timing measured at G3 before any Stage 5 run |
| Co-authors do not accept a negative headline | Framing changes | Needs an answer before Stage 2 closes |

## 7. Needed from you

1. Done: the nine blocked papers and Ren 2023. Still wanted: **Cao et al. 2024**, IEEE Internet of Things Journal 11(16):27828–27839, DOI 10.1109/JIOT.2024.3404112 ("Online knowledge distillation for machine health prognosis considering edge deployment"). The file added on 2026-10-06 was Ren et al., not this one.
2. Your Kaggle weekly GPU quota and session limit, as shown on your account.
3. A co-author to review `protocol.md` at G2.
4. Agreement on a negative or boundary headline; venue and deadline if any.
5. Whether any board (ESP32, STM32, Raspberry Pi) can be obtained.
