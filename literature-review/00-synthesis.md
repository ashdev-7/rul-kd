# Literature review — synthesis (version 3, final pass)

Written 2026-10-06. This file draws the conclusions of the literature survey. The evidence for each sentence is in the part files, cited as [part.section]. Where a claim rests on a paper that was not read in full, it says so.

**What changed from version 2.**
- Every one of the 54 reviews was rewritten to one template at full depth (about 100,000 words in the eight part files). Each paper's method, protocol, results tables, authors' conclusions, our critical assessment and the consequence for our study are now stated separately.
- One more source was read: Ren et al. 2023 (MDER) [1.11], supplied as a PDF. The paper still missing is Cao et al. 2024.
- **The main new finding:** teacher-free arms that are already printed in the published RUL-distillation tables recover a large share of the reported gains (§3.2). In one paper a self-distillation baseline with no teacher beats every single-teacher method and, on FD001, the teachers themselves.
- **A second new finding:** the only multi-seed table from the founding group, in the first author's thesis, removes the newest method's lead on three of four subsets (§3.1).
- **Corrections to version 2:** one misattributed number (§3.2, note); two claims about very small models withdrawn (§7.6); a row in the side-by-side table changed.
- **The design gained a set of teacher-free "twins", diagnostics and boundary axes** (§7.3), each traced to the paper that motivates it.

## How to read this folder

| File | Contents |
|---|---|
| `00-synthesis.md` | This file: conclusions, tables that cut across papers, consequences for the study |
| `01-distillation-for-rul.md` | 11 reviews: every obtained paper that distils an RUL model, the first author's thesis, the one systematic review |
| `02-small-models-and-deployment.md` | 7 reviews: small RUL models, pruning and quantisation, microcontroller and CPU deployment |
| `03-protocol-and-benchmarks.md` | 7 reviews: evaluation-protocol audits, re-runs, tuning studies, the N-CMAPSS dataset paper |
| `04-rul-predictors.md` | 7 reviews: Transformer, attention, graph and foundation-model predictors (teacher candidates) |
| `05-distillation-for-regression.md` | 8 reviews: three regression-distillation methods, four theory papers, one data-free method |
| `06-when-distillation-works.md` | 7 reviews: the general literature on when distillation helps |
| `07-feature-and-relation-methods.md` | 4 reviews: FitNets, attention transfer, PKT, RKD, with exact losses |
| `08-distillation-for-time-series.md` | 3 reviews: classification and forecasting |
| `09-search-method-and-unread-sources.md` | How the literature was searched, and every relevant source known only from its abstract |

Each review has the same headings: citation; what was read, where the PDF is, whether code exists; what the paper sets out to do; method in detail; experimental protocol (a table); results (tables); what the authors conclude; critical assessment (numbered); what it means for our study. Statements under the last two headings are ours. Each part file ends with "What Part N establishes". PDFs are in `past-papers/`, named by review number.

## 1. Bottom line

1. **No published study does what we plan; one does a part of it.** Kurnianingsih et al. [1.6] compare regression-appropriate distillation variants with a scratch-trained student of identical architecture over five seeds on FD001 and find no significant gain. Their teacher leads their student by 0.37 RMSE, less than one seed standard deviation, so no other result was possible. No paper tests, with seeds and a matched twin, a pair in which there is something to recover. None tunes both arms equally. None maps where the effect begins and ends.

2. **The published positive results are not stable in their own source.** The same 8,949-parameter student, trained alone by the same group on the same data, scores 15.40, 15.65 and 14.64 on FD001 in three papers and 17.03, 15.88 and 16.15 on FD002 [1.1, 1.2, 1.7]. Standard output distillation for that pair gains 0.07, 0.21 and 0.82. The journal figures are single runs with seed 42 [1.8]. Re-run with three seeds, the newest method is no longer ahead of its predecessor on FD002, FD003 and FD004 (§3.1).

3. **Teacher-free procedures in the published tables already recover much of the gain (new).** Generation-wise self-distillation, born-again training, mutual learning between two students and self-distillation from the previous mini-batch each move the student by 0.3–1.9 RMSE with no large teacher [1.1, 1.2, 1.11]. In CAKD's table, two students teaching each other beat standard distillation from the LSTM on all four subsets. In MDER's table, the previous-mini-batch method beats every single-teacher method. None of these papers discusses the point.

4. **Plain output distillation of a scalar is label blending.** For a squared loss this is an identity. It is proved for linear models [5.4, 5.5], shown as a bound in a forecasting paper [8.2], written out for temperature scaling in an RUL paper with a numerical control [1.6], and written literally as a squared error to a blended target in another [1.11]. The founding author calls output-based knowledge "not suitable for regression tasks where the output is a scalar" [1.8]. Direct imitation of a regression teacher gave no gain or a loss in all three regression-distillation method papers [5.1–5.3].

5. **Theory puts the boundary at the tuned baseline.** In ridge regression, same-data distillation strictly improves a mis-regularised model and gives exactly nothing at the optimal penalty [5.5]. The best mixing weight has a sign rule and in every real-data case where a gain was found it lay outside [0, 1] [5.4, 5.5]; all RUL papers confine it to [0, 1]. A gain measured against an untuned baseline is what this predicts whether or not anything is transferred.

6. **A teacher demonstrably helped elsewhere under identifiable conditions:** the student has fewer labels than the teacher [6.5, 6.7]; the teacher is queried on inputs the labels do not cover, in large number [6.3, 5.7]; the labels are noisy and the teacher is a cleaner target [5.3, 8.2]; the teacher holds outside data [6.3, 8.3]. None holds by default in standard C-MAPSS training, where teacher and student see the same windows and labels for many epochs. Each can be created under control, and that is where a positive result should be looked for.

7. **Feature- and relation-level methods carry the large reported gains, and each has a teacher-free twin.** The evidence conflicts: attention transfer on FD001 is 13.48 in CAKD and 13.91 in the same group's later paper [1.2, 1.7]; feature and attention variants gained nothing over five seeds in [1.6]. In their original papers, hints solve an optimisation problem [7.2], attention transfer is bracketed by two teacher-free penalties [7.3], and PKT's largest gain comes from a label-derived target [7.4]. For regression the labels themselves order and space all training windows, so a relational target exists without any teacher [Part 7, item 5].

8. **Capacity is not what limits small models on C-MAPSS.** A 10,458-parameter network trained without a teacher beats the model carrying the KDnet-RUL teacher's parameter count in an independent benchmark [4.6]; a tuned MLP and a gradient-boosted tree beat the KDnet-RUL teacher under an engine-level validation split [3.5]; in the one study with 30 runs per configuration, two attention layers are worth about 1 RMSE over a plain LSTM and nothing on FD004 [4.5].

9. **On FD002/FD004, protocol outweighs everything else.** Per-condition normalisation is worth 4.4 and 7.4 RMSE in 90 of 90 matched cells [3.1]. The largest distillation gains and the largest architectural gains are claimed on these subsets, mostly in papers that do not state their normalisation [1.2, 1.4, 1.11, 4.1–4.3].

10. **Seed noise on C-MAPSS is 0.2–0.7 RMSE** where it is reported, larger for smaller models (§5). Differences below about 0.4 need ten or more paired seeds. Most differences between distillation methods in the literature are below that.

11. **Deployment claims need measurements on the device.** In two independent studies, compression that shrank the file made inference slower [1.6, 2.6]; post-training quantisation changed or destroyed small models [1.6, 2.7]; a recurrent model could not be run on the microcontroller at all [1.6, 2.3].

12. **Secondary sources are unreliable for numbers.** The one systematic review [1.10] reports several figures that do not match the papers it cites, and several papers copy baseline rows from earlier papers without marking them [1.7, 4.2, 4.6]. Every figure in this file comes from the primary paper.

## 2. What was read

54 sources reviewed in depth.

| Part | Sources |
|---|---|
| 1 | KDnet-RUL; CAKD; A-DDF; LiteGKD; Molo thesis ch. 5; Kurnianingsih (ETASR); Reinforced KD; Xu NTU thesis; Qi (KTHDN, N-CMAPSS); ICT Express systematic review; Ren (MDER) |
| 2 | TBiGNet; AeroConv1D; Zhou PHM21; Almheiri; FTT-GRU; Bakhtiyari (Machines); Kumar (Applied Sciences, ESP32-S3) |
| 3 | Gupta audit; CruiseBench; Noot et al.; leakage audit; multi-objective tuning; uncertainty benchmark; N-CMAPSS dataset paper |
| 4 | DAST; Chen Sci Rep 2024; PerFormer; TSFM embeddings; MDSA; THGNN; Chronos-2 adapter (PHME 2026) |
| 5 | Chen 2017; Saputra 2019; Takamoto 2020; Pareek 2024; Dang 2026 (two papers); Wu 2026; Zhou and Chiam 2023 |
| 6 | Stanton; Cho and Hariharan; Beyer; Mirzadeh; Hinton; Guo 2024; Busbridge 2025 |
| 7 | RKD; FitNets; attention transfer; PKT |
| 8 | Abdullayev (classification); TimeDistill; DistilTS |

**Read in part, stated so nothing is over-claimed.** Each review's "Read" line is exact. The main partial readings:
- Xu thesis [1.8]: chapters 1, 4 (experiments) and 7 and the relevant literature-review sections in full; chapters 3, 5, 6 (classification) for scope and conclusions only.
- Molo thesis [1.5]: chapter 5 and conclusion (chapters 1–4 are on classification).
- ICT Express review [1.10]: main text; its supplementary table of the 48 studies not read.
- Appendices of the longest theory and scaling papers were read selectively; the reviews name the sections.
- Results that exist only as plots (the MDSA ablation, parts of A-DDF, the KTHDN ablation) were read from rendered figures and are marked as such.

**Still unread:** about 20 relevant sources known from abstracts only, all paywalled (`09-…`). Two are RUL-distillation papers on turbofan data: Cao et al. 2024 (IEEE IoT Journal) and Zheng et al. 2025 (RESS).

## 3. The direct literature, side by side

RMSE on FD001 / FD002 / FD003 / FD004, from each paper's own tables.

| Paper | Teacher → student (parameters) | Teacher | Student alone | Output KD only | Best method | Runs / variance | Teacher-free arm in the paper |
|---|---|---|---|---|---|---|---|
| KDnet-RUL [1.1] | LSTM 114,753 → CNN 8,949 | 13.17 / 14.47 / 13.57 / 16.11 | 15.40 / 17.03 / 15.68 / 17.08 | 15.33 / 16.51 / 15.49 / 16.85 | 13.68 / 14.47 / 12.95 / 15.96 | mean of 5; no spread | yes, two (§3.2) |
| CAKD [1.2] | same pair | same | 15.65 / 15.88 / 15.97 / 17.39 | 15.44 / 15.57 / 14.90 / 16.85 | 13.41 / 14.23 / 12.95 / 15.85 | mean of 5; no spread | yes, as a baseline row (§3.2) |
| Reinforced KD [1.7] | 20 LSTMs → same CNN | not reported | 14.64 / 16.15 / 15.34 / 17.38 | 13.82 / 15.59 / 14.16 / 16.86 | 13.07 / 14.22 / 12.82 / 15.71 | one run, seed 42 [1.8] | no (a uniform teacher average: 13.60 / 15.27 / 14.12 / 16.42) |
| MDER [1.11] | LSTM 349k, Transformer 328k, CNN 209k → CNN 70k in training, 19k deployed | average 13.16 / 14.90 / 10.93 / 15.64 | 14.37 / 16.80 / 11.57 / 17.71 | 14.13 on FD001 (from the CNN teacher) | 11.65 / 14.21 / 10.17 / 15.10 | not stated; settings tuned on test RMSE | yes, as a baseline row (§3.2) |
| A-DDF [1.3] | BiLSTM 114,753 → BiGRU 20,753 | 13.48 / 14.43 / 14.38 / 16.22 | 13.94 / 16.02 / 15.54 / 18.02 | 13.84 / 14.67 / 15.42 / 16.41 (term ill-defined for a scalar) | 13.43 / 14.36 / 14.11 / 16.25 | not stated | no |
| LiteGKD [1.4] | graph net 9.64 M → 0.41 M | 11.78 / 16.82 / 11.97 / 19.62 | 13.31 / 19.07 / 13.43 / 22.12 | 12.82 / 18.29 / 12.94 / 21.23 (binned response) | 12.14 / 17.26 / 12.36 / 20.02 | 5 seeds; sd on FD001 | no (has a noise-target control: 13.22) |
| Kurnianingsih [1.6] | TTSNet 147,617 → 32,905 | 15.41 ± 0.32 (FD001 only) | 15.78 ± 0.41 | 15.96 ± 0.19 | 15.61 ± 0.27 | 5 seeds, every row | no |
| Qi [1.9] | BiLSTM → MLP, N-CMAPSS, with domain adaptation | not given | not given (a curve) | the only method used | 0.05–0.13 on a normalised scale | not stated | — |
| Molo thesis [1.5] | decentralised peers | a different setting (mutual learning among clients); see the review | | | | | |

No paper tunes the student alone with the budget given to the distilled student. No paper has all of: validation-only selection, seed-level variance, both arms tuned, a teacher-free control interpreted as such.

### 3.1 One student, three papers — and the thesis's three seeds

The 8,949-parameter dilated CNN, same data and preprocessing, by the same group:

| | FD001 | FD002 | FD003 | FD004 |
|---|---|---|---|---|
| Student alone — KDnet-RUL 2021 | 15.40 | 17.03 | 15.68 | 17.08 |
| Student alone — CAKD 2021 | 15.65 | 15.88 | 15.97 | 17.39 |
| Student alone — Reinforced KD 2024 | 14.64 | 16.15 | 15.34 | 17.38 |
| **Range** | **1.01** | **1.15** | **0.63** | **0.31** |
| Standard KD — KDnet-RUL | 15.33 | 16.51 | 15.49 | 16.85 |
| Standard KD — CAKD | 15.44 | 15.57 | 14.90 | 16.85 |
| Standard KD — Reinforced KD | 13.82 | 15.59 | 14.16 | 16.86 |
| Attention transfer — CAKD | 13.48 | 14.43 | 13.23 | 16.03 |
| Attention transfer — Reinforced KD | 13.91 | 15.38 | 14.75 | 17.02 |
| RKD — CAKD | 13.63 | 14.31 | 13.19 | 16.07 |
| RKD — Reinforced KD | 13.67 | 15.18 | 14.04 | 16.55 |
| PKT — CAKD and Reinforced KD (identical) | 13.57 | 14.41 | 13.17 | 15.94 |

The baseline moves by up to 1.15 between papers; the improvement of each new method over the previous best is 0.1–0.6. The PKT row, the KDnet-RUL row and the CAKD row in the 2024 table are carried over digit for digit, while attention transfer and RKD were re-run and came out 0.4–1.5 worse. CAKD's FD004 values for standard distillation and both FitNet variants are digit for digit those of KDnet-RUL [1.2].

**The thesis table [1.8, Table 4.5].** The reinforced method re-run with three seeds:

| Seed | FD001 | FD002 | FD003 | FD004 |
|---|---|---|---|---|
| 42 (the journal row) | 13.07 | 14.22 | 12.82 | 15.71 |
| 99 | 13.04 | 14.16 | 12.69 | 15.79 |
| 123 | 12.96 | 14.37 | 13.07 | 16.09 |
| Mean | 13.02 | 14.25 | 12.86 | 15.86 |
| CAKD, same table (one run, copied) | 13.41 | 14.23 | 12.95 | 15.85 |

One seed in three is worse than CAKD on FD002, FD003 and FD004; the mean is behind on FD002 and FD004. The spread (0.06–0.20) is smaller than any other source reports, probably because the seed re-draws only part of the pipeline; the thesis does not say what it controls. The NASA score ranges from 225 to 289 on FD001 while RMSE moves by 0.11.

### 3.2 Teacher-free arms already in the published tables (new)

| Paper | Student alone | Arm without a large teacher | Result | Standard KD from the large teacher | Full method |
|---|---|---|---|---|---|
| KDnet-RUL [1.1] | 15.40 / 17.03 / 15.68 / 17.08 | generation-wise "learning during teaching" alone (the student's earlier generation as teacher) | 14.52 / 15.65 / 15.05 / 17.24 | 15.33 / 16.51 / 15.49 / 16.85 | 13.68 / 14.47 / 12.95 / 15.96 |
| KDnet-RUL [1.1] | same | born-again training (same architecture) | 15.13 / 15.05 / 14.86 / 16.15 | same | same |
| CAKD [1.2] | 15.65 / 15.88 / 15.97 / 17.39 | deep mutual learning (two students) | 14.92 / 15.26 / 14.54 / 16.44 | 15.44 / 15.57 / 14.90 / 16.85 | 13.41 / 14.23 / 12.95 / 15.85 |
| MDER [1.11] | 14.37 / 16.80 / 11.57 / 17.71 | self-distillation from the last mini-batch | **12.51 / 15.73 / 10.95 / 16.59** | 14.13 on FD001 | 11.65 / 14.21 / 10.17 / 15.10 |

Reading:
- In three of the four rows the teacher-free arm beats standard output distillation from the large teacher on most or all subsets.
- In MDER the teacher-free arm closes 1.86 of the 2.72 RMSE between student alone and the full three-teacher method on FD001, and is better than the average of the teachers (13.16).
- The share recovered varies by subset; on FD004 it is small in KDnet-RUL (the self-distilled student is worse than the student alone) and about 40% in MDER.
- These are single tables without variance, with the caveats of §3.1. They establish that the control is informative, not what its outcome will be under ten seeds and a tuned baseline.

*Correction to version 2.* Version 2 gave "15.05 on FD002" as the self-distillation result of KDnet-RUL. 15.05 on FD002 is the born-again row; the learning-during-teaching row has 15.65 on FD002 and 15.05 on FD003.

In Reinforced KD a related, weaker control exists: a uniform average of several teachers with an output-only loss reaches 13.60 on FD001, as good as feature transfer from the single best teacher (13.57). With reinforcement-learned selection the output loss alone and the feature loss alone both give 13.3 [1.8, Fig. 4.5]. An averaged teacher is an ensemble; its output is a better target than one teacher's.

### 3.3 Gain from output-level distillation alone, by subset

Student alone minus output-only distillation, RMSE; positive means distillation helped.

| | FD001 | FD002 | FD003 | FD004 | Note |
|---|---|---|---|---|---|
| KDnet-RUL | 0.07 | 0.52 | 0.19 | 0.23 | |
| CAKD | 0.21 | 0.31 | 1.07 | 0.54 | |
| Reinforced KD | 0.82 | 0.56 | 1.18 | 0.52 | same pair as the two rows above |
| MDER | 0.24 | — | — | — | L2 from the CNN teacher |
| A-DDF | 0.10 | 1.35 | 0.12 | 1.61 | softmax-KL on a scalar; implementation unknown |
| LiteGKD | 0.49 | 0.78 | 0.49 | 0.89 | binned response, not a scalar difference |
| Kurnianingsih | −0.18 | — | — | — | five seeds; not significant |

"Output distillation does nothing" is supported on FD001 by four of the six scalar-difference rows and contradicted by one from the same group as two of the four. On the other subsets every paper reports a gain, largest where its student-alone number is worst. Only the last row has an uncertainty. The claim to test is therefore not "the gain is zero" but "the gain does not survive a tuned twin and ten paired seeds".

### 3.4 Irregularities in the primary tables

| Paper | What does not add up |
|---|---|
| KDnet-RUL [1.1] | The teacher's 114,753 weights are reproduced only by a *bidirectional* five-layer LSTM (112,640) with a 64 → 32 → 1 regressor (2,113) — our arithmetic. The paper does not say "bidirectional". |
| CAKD [1.2] | FD004 rows for three baselines identical to KDnet-RUL's although the batch size differs; normalisation on FD002/FD004 unstated. |
| LiteGKD [1.4] | MAE divided by RMSE is 0.780 in all forty cells (0.7796–0.7803). The MAE table is not an independent measurement. FD002/FD004 errors of 17–28 across its baselines suggest global normalisation. |
| A-DDF [1.3] | The "soft-target KL" on a scalar is undefined as printed; fixed loss weights (1 : 8 : 1) beat the adaptive weighting the method is named for; teacher leads student alone by 0.46 on FD001. |
| Reinforced KD [1.7] | Validation batches enter the training reward; a one-layer selector (14.21) is worse than choosing a teacher at random (14.15); pool size 20 in the text, 10 in the network table. |
| MDER [1.11] | The student beats the average of its teachers by 0.5–1.5; hyperparameters and mask ratio shown against test RMSE; the output loss is a blended label with weight 0.7–0.9 on the teacher. |
| KTHDN [1.9] | No sizes, no teacher score, no student-alone number; a "bootstrap interval" over four task means; by our arithmetic teacher and student are of the same order of size. |
| Systematic review [1.10] | MDER's "3.68× parameter reduction" is the re-parameterisation of the student, not a teacher-to-student ratio; a 22% RMSE increase is summarised as "typically less than 10%"; six of seven authors are authors of A-DDF. |

## 4. What the closest competitor leaves open

Kurnianingsih et al. [1.6] is the paper a reviewer will cite against us.

| Their paper | Ours must |
|---|---|
| FD001 only | Cover FD001–FD004, with the multi-condition subsets treated separately |
| One pair; teacher − student = 0.37 RMSE | Include pairs with a measured gap of several seed standard deviations, and label every pair without one as "no-gap" |
| Teacher (15.41) worse than a GRU in the same table (14.26) | Choose teachers by validation RMSE within each family; include the published KDnet-RUL/CAKD pair |
| Does not attempt the published positive results | Replicate the three-paper pair and the attention/relation methods under the group's protocol and under ours |
| Five unpaired seeds; no equivalence margin; variance claim from one comparison in eight | Ten paired seeds; a pre-set margin; variance as a pre-specified outcome with a test |
| Tuning budgets and selection data not stated | Equal, stated budgets on an engine-level validation split |
| No teacher-free control | Five teacher-free arms and a label-derived twin for every teacher-using method |
| Distil-then-fine-tune schedule against a student of unstated length | Equal total updates; teacher term switched off in the final phase as a control |
| No data-fraction or size sweep | Boundary analysis over both, plus teacher quality, label noise and transfer set |
| Reasons offered in prose | Test them: regularisation sweep, mixing weight outside [0, 1], fidelity with an independent-teacher control |

Their own text asks for the first half of this: "future studies should always compare against a scratch-trained student of identical architecture and verify that KD yields statistically significant improvement". The systematic review asks for the rest in general terms: "standardized evaluation frameworks that enable fair comparison" and "regression-specific distillation mechanisms" [1.10].

## 5. Reference numbers for planning

**Seed standard deviation of test RMSE on C-MAPSS.**

| Source | Model | Runs | sd (FD001 / FD002 / FD003 / FD004 where given) |
|---|---|---|---|
| Gupta audit [3.1] | small models, 15 epochs | 3 per cell, 1,080 runs | 0.1–0.45 |
| DAST [4.1] | Transformer and ablations | 10 | FD002 only: 0.21–0.39 |
| Chen [4.2] | Transformer variant | 10 | 0.21 / — / — / 0.25 |
| MDSA [4.5] | LSTM with attention | 30 | single runs range over about 1.5 |
| THGNN [4.6] | 10k-parameter GRU + graph | 5 | 0.53 / 0.65 / 0.42 / 0.73 |
| Chronos-2 adapter [4.7] | frozen backbone, small head | 10 | 0.34 / 0.21 / 0.31 / 0.17 |
| Kurnianingsih [1.6] | six architectures, FD001 | 5 | 0.32–0.61; distilled students 0.12–0.41 |
| Xu thesis [1.8] | reinforced method only | 3 | 0.06 / 0.11 / 0.19 / 0.20 (partial re-seeding, probably) |
| Bakhtiyari [2.6] | same model trained on two machines | 2 | differences of 0.3–2.2 |
| Noot et al. [3.3] | single runs, 20% engine hold-out | 1 per condition | about 2 between equivalent conditions |

Smaller models are noisier. For 10k-parameter students a working figure is 0.4–0.6 unpaired. With ten seeds paired on split and initialisation, a difference of 0.4 is detectable and one of 0.1 is not. The equivalence margin is set from the measured value at gate G3 and will not be below about 0.3–0.4. The NASA score has coefficients of variation of 22–72% across seeds [2.2] and is a secondary metric.

**What a tuned model reaches under validation-based selection.**

| Source | Model | FD001 | FD002 | FD003 | FD004 | Caveat |
|---|---|---|---|---|---|---|
| Multi-objective tuning [3.5] | XGBoost on window statistics | 11.57 | 12.80 | 11.92 | 14.58 | one seed, 30 trials |
| same | MLP | 12.73 | 13.09 | 12.06 | 14.60 | one seed |
| same | LSTM | 13.23 | 13.13 | 12.84 | 14.19 | one seed |
| MDSA [4.5] | plain three-layer LSTM | 12.42 | 14.06 | 12.68 | 14.42 | 30 runs; read from a plot; validation split not described |
| THGNN [4.6] | 10,458 parameters, no teacher | 13.15 | 13.84 | 12.61 | 14.65 | 5 runs; settings chosen on test curves |
| Noot et al. [3.3] | DAST re-run by another group | 12.35 | 16.48 | 13.43 | 19.89 | published 11.43 / 15.25 / 11.32 / 18.36 |
| KDnet-RUL [1.1] | LSTM teacher | 13.17 | 14.47 | 13.57 | 16.11 | cap 130 |
| KDnet-RUL [1.1] | CNN student alone | 15.40 | 17.03 | 15.68 | 17.08 | untuned |
| KDnet-RUL [1.1] | distilled student | 13.68 | 14.47 | 12.95 | 15.96 | |

A tuned MLP at 12.7 and a 10k-parameter network at 13.2 are better than the KDnet-RUL teacher and its distilled student. If our tuned 9k CNN lands near 13–14, the gap that distillation is credited with closing is mostly a tuning gap. That is hypothesis H3.

**The only large, protocol-clean gap.** Frozen Chronos-2 with an adapter: 9.97 / 11.16 / 9.31 / 10.83, engine-level validation, ten seeds [4.7]. It sees the whole engine history and therefore the engine's age, so part of its lead may be age information. Its authors, the Xu thesis [1.8] and DistilTS [8.3] all name distillation of time-series foundation models as future work.

**Deployment orders of magnitude.** 30k-parameter models: 0.6–0.7 ms on a desktop CPU and 1.8–3 ms on a two-core ARM server [2.6]; 57–84 ms on an ESP32-S3 [1.6]; 42 ms for a small dense network on the same chip [2.7]; 3.7 ms for a 19k-parameter CNN on a Raspberry Pi 3B [1.11].

## 6. Cross-cutting findings

**F-A. Output distillation of a scalar adds no information on the training set.** `α(ŷ_S − ŷ_T)² + (1−α)(ŷ_S − y)²` has the same minimiser as a squared loss on `αŷ_T + (1−α)y`, plus a constant. Sources: [5.4, 5.5] exact for linear models; [8.2] Theorem 4.1; [1.6] temperature cancellation with a matched control; [1.11] the loss written that way; [5.1–5.3] no gain or a loss. On windows at the cap — 39–49% of training windows [3.5] — teacher and label nearly coincide, so any effect is confined to the degradation phase. C-MAPSS's maintainers state that fault onset cannot be predicted from the data [3.7], so the knee of the label is a convention that neither teacher nor student can know.

**F-B. The gain from blending is a regularisation effect, largest for badly regularised baselines.** [5.5] strict improvement at every non-optimal ridge penalty, equality at the optimum; [5.1] output distillation lowers training accuracy and raises test accuracy; [6.5] the founding paper's student is "regularized solely by" soft targets; [8.1] "a regularization mechanism"; [7.2] "a form of regularization"; [2.2, 2.6] coarse quantisation and pruning improve badly conditioned RUL models. Predicts: the gain shrinks as the baseline's tuning improves; the best α can be negative or above 1.

**F-C. Much of what is credited to the teacher is available without one (new).** Self-distillation, born-again training, mutual learning and previous-batch consistency in the RUL tables (§3.2); label-derived or penalty-based twins in the method papers [7.3, 7.4]; teacher-keyed weights that could be student-keyed [5.1, 5.2]. Against this: one carefully run teacher-free control failed to reproduce a gain, in forecasting [8.2], and ensembles of independently trained models beat sequential self-distillation [6.2]. The outcome for RUL is open; the control is mandatory.

**F-D. A teacher adds information only where the labels are absent or worse than the teacher.** Fewer labels for the student [6.5, 6.7]; many unlabelled inputs with single-pass training and a teacher without blind spots [5.7]; noisy labels [5.3]; outside data [6.3, 8.3]. Fresh inputs are not automatically better: same-input distillation dominates an equal number of fresh inputs in the linear theory [5.5], and Gaussian inputs fail for structured data [5.8].

**F-E. The mechanism most likely to operate for RUL is label denoising.** A teacher fits structure before noise [5.3]; a student of a teacher averages labels over similar inputs [5.6]; the best-controlled positive result in time series attributes its gain to the teacher's forecast being "simpler and more learnable" [8.2]. RUL labels are a convention — a constant cap and a straight line. Denoising can be had without a teacher (smoothed labels, a robust loss), which is a direct test.

**F-F. Bigger or better teachers do not give better students beyond a point** [6.2, 6.4, 6.7, 8.3]; more than 3–5 teachers hurt [1.7]; an early-stopped teacher can be better [6.2]. The response is governed by the teacher's loss, not its size [6.7].

**F-G. The benefit across student sizes is an inverted U** [8.1 three times; 6.2; 6.4]. The evidence is win counts chosen after the fact (64–6–42, p ≈ 0.04 unadjusted by our calculation) [8.1]. A single pair cannot show it; a planned contrast over five sizes can.

**F-H. Agreement with the teacher is not evidence of benefit** [6.1, 6.6], and accuracy relative to the teacher is not evidence that the teacher was needed [1.10 is the example of this reasoning]. Students that beat their teachers [1.3, 1.11, 7.1, 8.2] are not obtaining their accuracy from them.

**F-I. With matched resources, supervised training of the student matches or beats distillation; if the teacher is trained only to distil, direct training wins at equal total compute** [6.7; consistent with 5.5, 6.2]. Reinforced KD trains twenty teachers for one student with no equal-compute baseline [1.7].

**F-J. Reported C-MAPSS numbers are moved by protocol as much as by methods.** Per-condition normalisation [3.1]; cap and test-label capping [3.1, 4.5]; split unit [3.4]; selection on the test set, explicit [2.1, 2.6, 3.2] or evident [1.11, 4.1, 4.3, 4.6]; validation data inside the training signal [1.7]; best-of-N reporting [2.1, 3.3, 6.4, 8.3]; number of runs.

**F-K. Feature and relation methods have a mixed record where they were proposed and a conflicting one on C-MAPSS** [7.1–7.4; 1.2 against 1.7 against 1.6]. Weaker constraints transferred better than stronger ones [7.3], which is what regularisation, not instruction, would produce.

**F-L. A possible real effect: variance.** One five-seed study reports the student's seed standard deviation falling from 0.41 to 0.12 under feature distillation (the most extreme of eight variants) [1.6]; the time-series classification study reads distillation as preventing "extreme failures" [8.1]. Weak evidence, cheap to test, and of practical interest if true.

**F-M. Method papers in this area share weaknesses**: single runs or means without spread; best-over-trials reporting; copied baseline rows mixed with re-runs [1.7, 4.2, 4.6]; no student-alone twin [1.9, 5.8, 6.6]; tables that are not independent measurements [1.4, 4.4].

**F-N. File size and bit-width are not proxies for speed** [1.6, 2.6]; operator support in the runtime decides deployability [1.6, 2.3]; post-training quantisation is not free for small models [1.6, 2.7].

## 7. What this does to the study

### 7.1 Positioning

The paper is a **controlled multi-seed re-evaluation with a boundary analysis**:
- the published positive results (KDnet-RUL, CAKD, Reinforced KD, MDER) and the published null (Kurnianingsih) are both in the literature;
- the positive results have unstable baselines and single runs, and their own tables contain teacher-free arms that recover much of the gain; the null was obtained where there was no gap;
- we replicate both under one protocol, add the controls neither side ran, and map the conditions under which a gain appears.

The introduction leads with §3.1 and §3.2. What changes in emphasis after this pass: the teacher-free comparison moves from "a control" to **a headline question** — how much of the published benefit needs a larger teacher at all.

### 7.2 Hypotheses

| | Status after the final pass |
|---|---|
| H1, H2 (FD001/FD003: small gap; no gain beyond seed sd against a tuned twin) | Strengthened: [3.5], [4.6], [1.3], the five-seed null [1.6]. H2 on FD001 is a replication of [1.6] with a tuned baseline and a pair that has a gap. |
| H3 (FD002/FD004 gains shrink under a tuned, per-regime-normalised baseline) | Untested by anyone. Mechanism in F-B and F-J; the 4–7 RMSE normalisation effect [3.1] is the specific alternative explanation. |
| H4 (benefit under data scarcity, and in a band of student sizes) | Supported indirectly [6.5, 6.7, 5.7, 8.1]; untested on RUL. Needs the full-data-teacher design. |
| H5 (output distillation = label blending; exceptions are gated, binned or function-matching losses) | The identity is published four times over. Ours to add: the mixing-weight curve outside [0, 1] read against the sign rule [5.5], and a test of each exception with its teacher-free twin. |
| H6 (variance: distillation narrows the across-seed spread without moving the mean, and a teacher-free arm does the same) | From [1.6] and [8.1]; pre-specified secondary outcome. |
| **H7 (new): teacher-free arms recover most of the gain of teacher-based arms on a tuned student** | From §3.2. Pre-specified as the share of the (teacher-based − student-alone) difference reached by the best teacher-free arm, per subset, with an interval. |
| **H8 (new): relational transfer from a teacher has more to offer on FD003/FD004 than on FD001/FD002** | Labels already give the relational structure except where fault modes separate windows of equal RUL [Part 7, item 5]. Tested by the label-derived twins of RKD and PKT. |

### 7.3 Design additions from the final pass

Tiers: **A** = part of the core grid on all subsets; **B** = run on FD001 (and FD003 or FD002 where stated) only; **C** = recorded follow-up, not costed. The plan (v1.3) carries the run counts.

**A. Teacher-free arms and twins.**

| Arm | Teacher-free counterpart of | Source | Tier |
|---|---|---|---|
| Born-again (same architecture, sequential) | any large-teacher output arm | [1.1, 6.2] | A |
| Generation-wise / moving-average self-teacher | KDnet-RUL's second stage | [1.1] | A |
| Previous-mini-batch consistency | MDER's baseline row | [1.11] | A |
| Mutual learning between two students | CAKD's baseline row | [1.2] | A |
| Ensemble of independently seeded students as teacher; ensemble of students scored directly | multi-teacher and ensemble-teacher arms | [1.7, 6.2, 6.5, 3.6] | A |
| Negatively correlated students as the teacher pool, with pairwise error correlation reported | Reinforced KD's teacher pool | [1.7, 6.6] | B |
| Smoothed or neighbour-averaged labels with a Huber loss | output matching as denoising | [5.3, 5.6, 8.2, 1.8] | B |
| Hard-example weighting by the student's own error | teacher-bounded loss | [5.1] | B |
| Life-stage (RUL-dependent) weighting; teacher errors computed out-of-fold | attentive imitation | [5.2] | B |
| Label-distance target `|y_i − y_j|` for embedding distances | RKD | [7.1] | B (all four subsets, for H8) |
| Label kernel `exp(−(y_i − y_j)²/2s²)` as target distribution | PKT | [7.4] | B (all four subsets, for H8) |
| Fixed temporal prior as the target map | attention transfer | [7.3] | B |
| Label-free pre-training of the same layers, equal total updates | FitNets | [7.2] | B |
| Label-smoothed histogram target | binned-response distillation | [1.4] | B |
| Two-headed student on labels | teacher outlier rejection | [5.3] | B |

**B. Diagnostics logged for every arm (no extra runs).** Training error beside validation and test error [5.1]; fidelity to the teacher on held-out engines, with a student distilled from an independent teacher as the reference [6.1]; label-fit and teacher-fit separately [6.2]; the teacher's training-set error [6.4]; calibration slope of predicted against true RUL, to detect over-shrunk students [6.7]; stopping epoch; across-seed standard deviation with an interval [1.6, 5.4]; adapter reconstruction error for hint-type arms [7.2, 5.1]; error correlation among pool members [6.6]; signed error and NASA score, so that a method that merely predicts early is visible [2.7]. Plus two sweeps already in the plan, now with a stated reading: the mixing weight over {−0.5, 0, 0.5, 1, 1.5} against the sign rule [5.4, 5.5], and the regularisation sweep on the student alone with as many configurations as any distilled arm.

**C. Boundary axes.**

| Axis | Levels | Source | Tier |
|---|---|---|---|
| Student size | five scaled copies of one design, each alone and distilled; one planned contrast for the inverted U | [8.1, 6.2] | A |
| Data fraction | 10 / 25 / 50 / 100% of engines, teacher on all | [6.5, 6.7] | A |
| Teacher quality | teacher validation RMSE as a continuous moderator, across families and early-stopped checkpoints of one teacher | [6.2, 6.7, 5.5] | B |
| Label noise | noise added around the knee, as a dose | [5.3, 1.4] | B |
| Transfer set | same windows; within-regime mixup or jitter; unlabelled real windows (test-engine inputs flagged as transductive); amount varied | [6.3, 5.7, 5.6, 5.8] | B |
| Schedule | teacher term switched off for the final phase | [6.2, 1.6, 7.2, 7.3] | B |
| Subset contrast | FD003/FD004 against FD001/FD002 for relational arms | Part 7 | A (analysis only) |

**D. Protocol rules.**
- Both capped-test and uncapped-test RMSE reported [3.1, 2.5].
- No refit on training + validation engines; every arm evaluated at its validation-selected checkpoint [3.1] (a recorded decision).
- Equal configuration budget for every arm, counted over all stages of a multi-stage method [6.4]; GPU-hours including teacher training reported beside it [6.7].
- A gradient-boosted tree and an MLP as rows in the table of alternatives [2.4, 3.5].
- A cycle-index control: the student alone with and without elapsed cycles as an input [4.7, 3.7].
- Gate G3 as a band around published values with the cause of any difference recorded [3.3]; gate G4 labels a pair "no-gap" unless the teacher beats the tuned student alone by more than the margin [1.6, 4.6].
- The student-alone baseline must beat a constant predictor and fall inside the published range; an RMSE near 30 on FD002/FD004 is the signature of global normalisation [2.6, 3.2].
- MSE as the baseline loss [5.3]; batches drawn across engines and life stages, identically for an arm, its twin and the baseline [7.1, 7.4].
- No quantity computed on validation data in any training loss [1.7]; selection among settings of an arm on validation engines only [2.6].
- Seeds re-draw split, teacher and student; a second analysis varies the student only, so the two sources of variance are reported separately [1.8, 2.2].
- A contamination check before any foundation-model teacher is interpreted [8.3].
- Checkpoint hash logged with every reported number [2.6].

**E. Follow-ups recorded, not costed (tier C).** Distilling the Chronos-2 adapter into a 9k student [4.7, 8.3, 1.8]; a variance-predicting (heteroscedastic) teacher [3.6]; a sequence-output student matched to the teacher's RUL trajectory at several scales [8.2]; disagreement-seeking perturbations as transfer inputs [5.8]; one teacher-assistant condition on a pilot [6.4]; on N-CMAPSS, a teacher given the noise-free health parameters as privileged input [3.7].

### 7.4 Protocol confirmations

Engine-level split before windowing [3.1, 3.4]; cap 125 main and 130 for replication [1.1, 3.1]; regime key `(round(op1), round(100·op2), round(op3))` with statistics from training engines [3.1]; official test set, last window per engine [3.1]; validation-only selection; ten paired seeds with a statement of what the seed controls; paired tests with effect sizes and an equivalence margin; per-seed results released; nine reporting fields in every caption [3.1].

### 7.5 N-CMAPSS (optional stage)

Inputs W + X_s only (18 channels); label constant until the `hs` flag changes, then decreasing per flight; unit-level split; DS02 with its published six/three division; decimation, window and stride stated; per-flight scoring as primary [3.2, 3.6, 3.7]. With six training units it can check a C-MAPSS finding and cannot carry the boundary analysis. The one N-CMAPSS distillation paper [1.9] leaves the controlled question entirely open.

### 7.6 Claims withdrawn or corrected in this pass

| Earlier statement | Now |
|---|---|
| TBiGNet shows a 1,890-parameter model at the level of large models | Withdrawn. Best of ten runs; inconsistent tables; ablation confounded with size [2.1]. |
| Zhou et al. (PHM 2021) show that tiny models suffice for RUL | Withdrawn. MAE of 24–27 cycles on a demonstration; not evidence on accuracy [2.3]. |
| KDnet-RUL self-distillation gives 15.05 on FD002 | Corrected: 15.65 (FD002); 15.05 is FD003, and the born-again row's FD002 [1.1]. |
| Ren 2023 unread | Read in full [1.11]. |
| The Xu thesis seed table shows the method is stable | It shows the method's lead is within its own seed spread [1.8]. |

## 8. Gate G1 — is there still a paper?

**Pass, final.**

- None of the 54 sources contains an equal-budget, multi-seed comparison on a pair with a gap; a teacher-free control interpreted as such; a replication of the published pairs; or a boundary analysis.
- The two papers that came closest: [1.6] publishes a null for one pair without a gap on FD001 and asks for the study we plan; [1.11] prints a teacher-free row that beats its single-teacher rows and comments only that it "is still limited by the capacity of the student model".
- What is not ours to claim: the temperature cancellation; the first seed-level comparison with a scratch-trained twin; the first microcontroller measurement; the observation that the output loss is a blended label.
- What is ours: the cross-paper instability table; the teacher-free share as a measured quantity; tuned twins on four subsets; the boundary map; the mechanism tests.
- Residual risk: Cao et al. 2024 (online mutual distillation for RUL — a published teacher-free scheme) and Zheng et al. 2025 are known from abstracts and from the review's one-sentence summaries only. Nothing in either suggests a controlled re-evaluation, but Cao is the closest unread paper to H7 and the paper must say it was not read.

## 9. What remains unread

Listed with what each abstract says in `09-search-method-and-unread-sources.md`. In order of importance:

| Paper | Venue | Why it matters |
|---|---|---|
| Cao et al., "Online knowledge distillation for machine health prognosis considering edge deployment" | IEEE IoT Journal 11(16), 2024, DOI 10.1109/JIOT.2024.3404112 | Teacher-free (mutual) distillation for RUL — a published version of one of our control arms |
| Zheng et al., simultaneous distillation and pruning for gas-turbine RUL | RESS 253, 2025, DOI 10.1016/j.ress.2024.110562 | Distillation combined with pruning |
| Chen et al., adaptive KD with MMD on N-CMAPSS | ICSMD 2023 | Second N-CMAPSS distillation paper |
| Kang and Kang, KD with insufficient data for regression | EAAI 2024 | Regression distillation under data scarcity; cites KDnet-RUL |
| Chen et al., two bearing-RUL self-distillation papers | RESS 2025; IEEE IoT Journal 2025 | Domain adaptation on bearings; outside C-MAPSS |
| Molo, Vadicamo, Carlini | COMPSAC 2026 | Long form already read as thesis chapter [1.5] |
| PAOLTransformer; BTCAN; GT-MRNet; LVDACNN; ETFA 2022 TinyML; FPGA deployment | various | Small-model and deployment references |

The paper must state this search limit: the claim "no prior controlled comparison exists" is supported by full text for the open literature and by abstracts for these.
