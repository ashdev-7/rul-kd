# Part 8 — Distillation for time series outside RUL

Three sources: a large study of soft-label distillation for time-series classification, and two papers on distilling forecasters. They are the nearest neighbours of our study in data type, and none is on regression of a single latent quantity.

Each review follows the template described at the head of Part 1. PDFs are in `past-papers/`, named by section number.

**Sections.** 8.1 Soft-label distillation for time-series classification on 112 datasets · 8.2 TimeDistill · 8.3 DistilTS

---

## 8.1 Soft-label distillation for time-series classification across 112 datasets and a range of student sizes

Abdullayev, Devanne, Weber, Forestier. "Enhancing deep learning models for time series classification via knowledge distillation." Knowledge and Information Systems 68:215, 2026. DOI 10.1007/s10115-026-02818-x. Open access. Université de Haute-Alsace.

**Read:** whole paper (20 pages of text), Tables 1–3 and Figures 1–11 with captions. **PDF:** `past-papers/8.1_Abdullayev2026_KD-time-series-classification.pdf`. **Code:** public (github.com/MSD-IRIMAS/KD-4-TSC).

### What the paper sets out to do

Distillation has been tested mainly on images. The paper asks how well plain soft-label distillation works for **time-series classification**, on the largest public benchmark collection, for three model families, and — the part that matters most to us — **how the benefit depends on the size of the student**. It proposes no new method: "our aim is not to develop a state-of-the-art model but rather to investigate the effectiveness of knowledge distillation".

### Method in detail

**Loss.** Hinton's: `α·cross-entropy(labels) + (1 − α)·KL(softened teacher ‖ softened student)`, with **α = 0.5 and temperature 10 fixed for every dataset and model**. The stated reason: "By using fixed hyperparameters across all datasets and architectures, we avoid the risk of overfitting to the test set through hyperparameter selection."

**Teachers and student ladders.**

| Family | Teacher | Students (parameters) |
|---|---|---|
| FCN (three conv blocks) | 128–256–128 filters; 267,018 parameters | nine: from 64–128–64 (67,978) down through 20–40–20 (7,170) and 8–16–8 (1,338) to 4–8–4 (418) |
| Inception | six Inception modules; about 421,000 | five: 5 modules (325k), 4 (245k), 3 (165k), 2 (84k), 1 (3k) |
| ConvTran (convolution + self-attention) | 8 heads, embedding 16; 33,026 | four: 6 heads (24.7k), 4 (16.4k), 2 (8.3k), 1 (4.3k) |

Every student is "essentially a quantized version" of its teacher (same design, fewer filters, modules or heads).

### Experimental protocol

| Item | As stated |
|---|---|
| Data | UCR Archive 2018: 112 univariate datasets after exclusions; original train/test splits; z-normalised |
| Teacher | trained five times per dataset; the run with the **lowest training loss** is used |
| Students | each distilled student and each student trained alone is run **five times**; accuracies averaged per dataset |
| Comparison | **counts of wins, ties and losses over the 112 datasets** |
| Training | Adam; batch 16 (FCN) or 64; learning-rate reduction on plateau |
| Validation | none ("the UCR archive does not provide separate validation data"); one analysis figure monitors loss on the test set |
| Statistical tests | none |

### Results

**Distilled student against the same student trained alone (wins over 112 datasets).**

| Family | Large students | Mid-sized students | Small students |
|---|---|---|---|
| FCN | the student alone wins more often (64- and 32-filter models) | distillation wins more often; best at 20–40–20 filters: **64 wins / 6 ties / 42 losses** | distillation "results in suboptimal performance" (8- and 4-filter models) |
| Inception | 5 modules: distillation "slightly degrades" | 4 modules: 16 more wins than alone | 3, 2, 1 modules: distillation "degrades the performance" |
| ConvTran | 6 heads: "nearly equal" | 2 heads: **62 / 8 / 42** | 1 head: distillation still helps |

**Asymmetry (Fig. 5).** Where the distilled student wins, the margin is small; where the student alone wins, a few margins are large. The authors: "KD acts as a regularization mechanism that prevents extreme failures but also limits exceptional gains by guiding the student toward performance level of the teacher."

**Student against teacher.** The 4-module Inception student has 50 wins / 14 ties / 48 losses against its teacher with 42% fewer parameters. An FCN student with **fewer than 1% of the teacher's parameters** (8–16–8 filters) beats the teacher on about a third of the datasets; small students in general beat their teachers "on roughly one-fourth of the UCR Archive datasets", which the authors attribute to small models being "less prone to overfitting on smaller datasets".

**Analyses on one dataset (EOGVerticalSignal, Inception).** First-layer filters of the distilled student lie closer to the teacher's than those of the student alone (t-SNE of pairwise DTW distances). The student alone over-fits after about 200 epochs; the distilled student's train–test gap is about half as large; accuracies 0.483 (distilled), 0.447 (alone), 0.477 (teacher).

### What the authors conclude

"KD significantly improves performance of student models with intermediate complexity across all three architectures." Students close to the teacher in size do not benefit; very small convolutional students are harmed; distillation "leads to better generalization" and acts as a regulariser.

### Critical assessment

1. **The headline is an inverted U over student size, found three times,** and it is the most direct empirical precedent for our size hypothesis on sequence data. Benefit at intermediate sizes, none near the teacher, harm at the smallest sizes (for two of three families).
2. **The evidence for "significantly improves" is a win count with no test.** At the best FCN size the record is 64–6–42. Under the null hypothesis that a win is as likely as a loss, 64 or more wins out of 106 decided datasets has a two-sided sign-test probability of about 0.04 (our calculation); for 62–42 it is about 0.06. These are the *best* of 18 student sizes examined, chosen after the fact. After any correction for having looked at 18 configurations, neither is distinguishable from chance. The larger pattern (alone ahead at both ends, distilled ahead in the middle) is suggestive because it repeats across families; no single cell is established.
3. **No effect sizes are given.** The paper reports how often one arm wins, not by how much on average. Its own Fig. 5 shows the wins are small and the losses include a few large ones, so the mean accuracy difference at the "best" size may be near zero or negative. A mean difference with an interval, or the average-rank comparison standard in this literature, would settle it and is absent.
4. **Hyperparameters are fixed, for a good reason, with a cost.** Refusing to tune α and the temperature on test data is correct practice where there is no validation split. But α = 0.5, τ = 10 for 112 datasets with 2 to 60 classes means distillation was probably mis-set for many of them; the result is a lower bound on what tuned distillation could do, and the student alone has no corresponding handicap. The authors note this.
5. **The teachers are weak on small datasets.** A model with under 1% of the teacher's parameters beating it on a third of the datasets means the teacher over-fits there. Distilling from an over-fitted teacher into a student that would do better alone is the "student handicapped by the teacher" case of review 5.7 (Lemma 2), and probably accounts for part of the harm at small sizes.
6. **The two explanatory analyses use one dataset each,** chosen where distillation helped, and the generalisation figure uses the test set as the validation curve. The filter-similarity plot shows that a distilled student resembles its teacher more than an undistilled one does, which is what distillation is; it does not show that the resemblance causes the gain.
7. **Univariate classification only,** with soft labels over 2–60 classes — the setting in which the original mechanism (relative probabilities of wrong classes) exists. Nothing here bears directly on scalar regression.
8. **Strengths.** Breadth (112 datasets, three families, 18 student sizes); five runs per arm; an explicit student-alone arm at every size; refusal to tune on test data; and conclusions that include where distillation hurts.

### What it means for our study

- **It is the nearest published design to our size sweep, in the nearest domain, and it found the inverted U.** We cite it as the time-series precedent for H5 and adopt its structure: a ladder of students that are scaled-down copies of one design, each trained alone and distilled, several runs each. Our ladder has five sizes around the 9k-parameter reference; theirs suggests the informative range is roughly 1% to 25% of the teacher's size.
- **Its analysis is what we must improve on.** For each size we report the mean paired difference in RMSE with an interval over seeds, and test the pre-specified shape (largest gain at an intermediate size) with a single planned contrast, instead of selecting the best cell afterwards. With one benchmark and four subsets we cannot count wins over datasets; our unit of replication is the seed, and across-subset consistency is reported descriptively.
- **Their "regularisation" reading comes from the data, and matches ours.** Distillation removed the worst over-fitting and capped the best outcomes. If the same holds for RUL, the distribution of per-seed results should be *narrower* for distilled students than for students alone, with a similar or slightly better mean. We report the across-seed standard deviation per arm as an outcome (see also reviews 2.2, 5.4).
- **Check the teacher before blaming the student.** Where a small student beats its teacher, the teacher is over-fitted; harm from distillation at small sizes may be inherited from that. Gate G3 (teacher tuned and clearly better than every student alone) exists to exclude this case; if it cannot be met for a subset, the pair is labelled a no-gap pair and interpreted accordingly.
- **Fixed against tuned distillation hyperparameters.** They fixed α and τ because they had no validation data. We have an engine-level validation split, so α is tuned — over the same number of configurations as the baseline's regularisation — and we also report the result at the conventional fixed value (0.7–0.9 as in the RUL papers) so that readers can see how much tuning matters.
- **What does not transfer:** their task has soft class labels; ours has a scalar. The inverted U may have a different cause in regression (review 6.4, 6.7). We take the shape as a hypothesis and the design as a template.

---

## 8.2 TimeDistill — distilling multi-scale and multi-period patterns into an MLP forecaster

Ni, Liu, Wang, Jin, Jin. "TimeDistill: Efficient Long-Term Time Series Forecasting with MLP via Cross-Architecture Distillation." Proceedings of the 32nd ACM SIGKDD Conference on Knowledge Discovery and Data Mining (KDD '26), 2026. DOI 10.1145/3770854.3780218. Emory University and Griffith University.

**Read:** the main paper in full (9 pages: Sections 1–6, Tables 1–5, Figures 1–9 with captions); from the 18-page appendix, the implementation details and per-dataset loss weights (B, Table 7), the fairness statement (C), the five-seed robustness table (Table 8), the experiment that matches the same patterns in the *ground truth* without a teacher (I, Table 10), the efficiency table (J, Table 11), the comparison with other time-series distillation methods (M, Table 13), and the statements of the two theorems' proofs (A). **PDF:** `past-papers/8.2_Ni2026_TimeDistill.pdf`. **Code:** public (linked from the paper).

### What the paper sets out to do

In long-horizon forecasting, Transformer and convolutional models are accurate and heavy; simple MLPs are fast and somewhat worse. The paper asks whether an MLP can be brought to, or beyond, the level of those models by distillation, and what exactly should be distilled, given that matching the teacher's forecast point by point "risks overfitting noise in the teacher's predictions".

### Method in detail

**Motivating observations.**
- *Complementarity.* Although the MLP is worse on average, it has the lower error on about half of individual test samples (mean 49.9%; on one dataset 81%).
- *Where the MLP falls short.* When forecasts are down-sampled to coarser time scales the teachers track the truth and the MLP deviates; in the frequency domain the teachers reproduce the dominant periodicities and the MLP does not.

**Task.** Input: a look-back window of 720 steps of a multivariate series. Output: the next 96–720 steps of every variable — a long sequence, not a scalar.

**Loss.** `L = L_sup + α·(L_scale^Y + L_period^Y) + β·(L_scale^H + L_period^H)`, where Y denotes forecasts and H intermediate features.

- **Multi-scale term.** Teacher and student forecasts are down-sampled M times by a stride-2 convolution; the mean squared difference is averaged over the M + 1 scales. Coarse scales carry the trend.
- **Multi-period term.** Take the amplitude spectrum (FFT) of each forecast, remove the constant component, turn it into a probability distribution over frequencies with a softmax at temperature 0.5 (which sharpens the dominant periods), and match teacher and student by KL divergence.
- **Feature level.** The same two terms on intermediate features, the student's passed through a learned regressor to the teacher's width.
- **Label term.** Ordinary MSE to the ground truth.

The teacher is pre-trained and frozen. α and β are set per dataset (values from 0.1 to 2; Table 7).

**Theoretical reading (Theorems 4.1–4.2).** The supervised loss plus the multi-scale distillation loss is an upper bound on the loss of training against **a mixture of the ground truth and the teacher's prediction**, with mixing coefficient `λ = 1/(1 + η)` — "analogous to label smoothing in classification". The multi-period term likewise bounds a KL divergence to a mixture of the true and the teacher's period distributions.

### Experimental protocol

| Item | As stated |
|---|---|
| Data | eight standard long-horizon benchmarks: Electricity, ETTh1/h2/m1/m2, Solar, Traffic, Weather |
| Models | student: channel-independent MLP, **about 1.08 M parameters** on Electricity; default teacher ModernTCN (**about 132 M**); also iTransformer, TimeMixer, PatchTST and others as teachers |
| Baselines | eight published forecasters re-run in one public library with input length 720; the plain MLP "the only difference … is the inclusion of the distillation loss" |
| Metrics | MSE and MAE on normalised data, averaged over horizons 96, 192, 336, 720 |
| Seeds | five seeds reported for the proposed method only (Table 8) |
| Selection of α, β, epochs, normalisation | per dataset; the selection data are not stated |

### Results

**Student alone, teacher, distilled student (MSE; Table 2/4, ModernTCN teacher).**

| Dataset | MLP alone | Teacher | TimeDistill | Without the label term |
|---|---|---|---|---|
| Electricity | 0.173 | 0.167 | 0.157 | 0.165 |
| ETT (mean of four) | 0.397 | 0.371 | 0.342 | 0.344 |
| Solar | 0.194 | 0.191 | 0.184 | 0.192 |
| Traffic | 0.434 | 0.413 | 0.387 | 0.506 |
| Weather | 0.234 | 0.238 | 0.220 | 0.225 |

- The distilled MLP is better than the MLP alone by 5–14% and **better than its teacher** on every dataset shown; with other teachers it exceeds the teacher by up to 21%.
- On Solar and Weather the MLP alone already equals or beats several teachers.
- Five-seed standard deviations of the distilled model: 0.000–0.004 in MSE.

**Ablation (Table 4).** Removing the multi-period term changes almost nothing (identical on Electricity, ETT, Solar). Removing the multi-scale term or the prediction-level terms costs most on ETT (0.342 → 0.377 / 0.373).

**Teacher-free control (Appendix I, Table 10).** The same multi-scale and multi-period losses computed against the **ground truth** instead of the teacher, with no teacher at all: ETTh1 0.509 (TimeDistill 0.429), ETTh2 0.398 (0.345), ETTm1 0.402 (0.348), Electricity 0.165 (0.157) — about 9.5% worse than TimeDistill on average and no better than the plain MLP. The authors' explanation: "noise present in the ground truth, making it harder to fit, whereas the teacher model provides simpler and more learnable knowledge".

**Sample-level analysis (Table 5).** The share of test samples on which the student beats the teacher rises from 35.6% to 59.7% on Electricity, and the distilled student keeps 77–99% of the samples the plain MLP already won.

**Against other distillation methods for forecasting (Table 13).** Average improvement over the MLP: TimeDistill 12.4%; two generic distillation methods about 5–6%.

**Efficiency (Table 11).** 1.10 ms per batch against 6.22 ms for ModernTCN; 1.08 M parameters against 132 M.

### What the authors conclude

A lightweight MLP can "surpass complex teachers" by distilling multi-scale and multi-period patterns; the distillation loss "can be interpreted as a specialized form of mixup data augmentation".

### Critical assessment

1. **This is the best-controlled positive result for distillation on time series in our collection.** The student-alone arm shares the pipeline; the gains (5–14%) are many times the reported seed standard deviation; and — unusually — a teacher-free version of the proposed loss was run and did *not* reproduce the gain. On this evidence the teacher's forecasts carry something the labels do not.
2. **What they carry is, by the authors' own account, denoising.** The student beats the teacher; removing the label term barely hurts on four of five rows; the explanation offered twice is that ground truth is noisy and the teacher's forecast is "simpler and more learnable"; and the theorem identifies the loss with training on a blend of label and teacher forecast, likened to label smoothing. A future 720-step sequence contains a predictable part (trend, seasonality) and an unpredictable part. A teacher's forecast is an estimate of the predictable part. Training a student on it removes target noise the student would otherwise try to fit. That mechanism is real, and it is not transfer of a capability the student lacks — the student ends up *better* than the source.
3. **The target is a long multivariate sequence, which is why the mechanism has room to work.** Each training example supplies hundreds of target values with shared structure across scales and frequencies; the teacher's version of that target differs from the truth in a structured way. This is closer to the rich-output setting of classification than to scalar regression. A single RUL value has no scales or periods to match.
4. **The "frequency" half of the method contributes nothing measurable** in the paper's own ablation (three of five rows unchanged to three decimals). The method is, in effect, multi-scale matching of forecasts and features.
5. **The student is not small:** about a million parameters, and on two datasets it is as good as its teachers before any distillation. The teachers are over-sized for these benchmarks (a 132 M-parameter model within 3% of a 1 M-parameter MLP), a known feature of this benchmark family. "Student beats teacher" partly reflects weak, over-parametrised teachers.
6. **Loss weights are chosen per dataset and it is not said on which split.** In this benchmark culture, selection on the test split is common. Seeds are reported only for the proposed method; the plain MLP and the teacher-free control are single numbers. Given the size of the gaps this probably does not change the conclusion.
7. **The teacher-free control changes two things:** it removes the teacher *and* keeps the noisy target. A control that denoises the target without a teacher — for example matching only the coarse scales of the ground truth, or a moving-average-smoothed target — would test the denoising explanation directly. The control that was run includes the finest scale, where the noise lives.
8. **Complementarity is argued from per-sample win rates near 50%,** which is what two models of similar accuracy with partly independent errors produce by default; it does not show that the models capture different patterns.

### What it means for our study

- **It confirms, in a published theorem, the identity at the centre of our problem statement.** Label loss plus a squared matching loss to the teacher is training on a blended target; the authors call it mixup of label and teacher output and compare it to label smoothing. For a scalar RUL output there is nothing else in the loss: the blended target is one number. We cite the theorem alongside our own derivation.
- **It is the strongest case for the denoising account of how distillation could help RUL** (reviews 5.3, 5.6, 5.7), and it sharpens what to test. If a teacher helps by supplying a smoother, more learnable target, then:
  - the effect should grow with label noise — the dose–response already added from review 5.3;
  - a teacher-free smoothed target should recover it. For RUL the natural smooth target is not the hard-kneed piecewise-linear label but a softened version (a smooth transition around the cap, or the label averaged over neighbouring cycles and similar engines). This "smoothed-label" arm is the regression counterpart of the control this paper did *not* run, and it is in our teacher-free set;
  - the student may exceed the teacher. If it does, we report it as evidence for denoising, not as a success of transfer.
- **Where sequence-shaped teaching could be given to an RUL student.** The one way to supply a regression student with a structured target is to have it predict the RUL *trajectory over the window* (one value per time step) instead of only the last value, and match the teacher's trajectory at multiple scales. That changes the student's task as well as its teacher signal, so its control is the same sequence-output student trained on label trajectories. We record it as a candidate extension; it is outside the costed plan.
- **Their teacher-free control is a model for ours, and its outcome is a caution.** They ran the proposed loss against labels and it failed to match the teacher version. We should not assume our teacher-free twins (label-relation for RKD, label-kernel for PKT, fixed temporal prior for attention transfer, smoothed labels for output matching) will close the gap; the study is informative either way, and the paper will say so in advance.
- **Benchmark caution that transfers:** when a million-parameter MLP rivals 100 M-parameter models, teacher superiority is not established. Our gate G3 requires a demonstrated teacher advantage per subset before any transfer claim.
- **What does not transfer:** forecasting many future values of the input series is a different task from regressing one latent quantity. The size of their effect is not a prior for ours.

---

## 8.3 DistilTS — distilling time-series foundation models into small forecasters

Li, Ding, Yang, Chen, Tian. "Distilling Time Series Foundation Models for Efficient Forecasting." arXiv 2601.12785v1, 19 January 2026 (IEEE ICASSP 2026). City College of New York; Chinese Academy of Sciences; Stevens Institute of Technology.

**Read:** whole paper (4 pages of content plus references), all three tables and the three figures' captions. **PDF:** `past-papers/8.3_Li2026_DistilTS.pdf`. **Code:** public (github.com/itsnotacie/DistilTS-ICASSP2026).

### What the paper sets out to do

Time-series foundation models (TimeMoE, MOIRAI, Chronos, TimesFM) have tens of millions to billions of parameters and are slow at inference. The paper asks how to distil one into a small forecaster, and identifies two obstacles specific to forecasting: errors grow with the forecast horizon, so a uniform loss is dominated by the easy near-term steps; and the teacher and a light student organise their hidden states differently (per time point against per variable).

### Method in detail

**Students.** DLinear (a linear model) and iTransformer (one token per variable; hidden width 512, feed-forward 2048).

**Loss.** `L = L_sup + L_KD + L_FTA`.

- **Supervised term.** Ordinary MSE to the ground truth, **uniform over the horizon**.
- **Horizon-weighted distillation term.** MSE between student and teacher forecasts with weight `w_t ∝ exp(α·t/(T − 1))`, normalised to mean one, increasing with the forecast step t. The authors compare the parameter α to the temperature in classification distillation: it "amplifies the contribution of harder long-horizon steps".
- **Factorised temporal alignment (FTA).** The teacher has a hidden state per variable *and* time step; the student has one vector per variable. The student's vector is projected, multiplied element-wise by a learned embedding for each time step, passed through a non-linearity and projected to the teacher's width; the result is matched to the teacher's hidden states by MSE: `Ĥ_T[b,d,t] = W_out·φ((W_s·h_S[b,d]) ⊙ E_t)`. A proposition shows that in a limiting case (one-hot time embeddings and a student embedding that is a concatenation of per-step embeddings) this construction can reproduce point-wise states exactly.

**Two simpler variants for comparison.** Trend-projection distillation (match coarse trends of the forecasts) and frequency-and-difference distillation (match spectra and first differences).

### Experimental protocol

| Item | As stated |
|---|---|
| Data | ETTh1, ETTh2, ETTm1, ETTm2, Weather; horizons 96 and 192 only (336 and 720 are excluded as too long relative to the input) |
| Teachers | TimeMoE (50 M, 200 M), MOIRAI (small, base, large), Chronos (small, base, large), TimesFM, Moment — used as published |
| Students | trained on each target dataset: DLinear for 10 epochs, iTransformer for 4, early stopping with patience 3; z-scored inputs |
| Reported student result | "Table 1 reports the **best distilled performance across all teacher TSFMs**" |
| Runs | "repeated five times, and the average results are reported"; no standard deviations |
| Exclusion | TimesFM on Weather, because Weather was in its pre-training data |

### Results

**Table 1 (MSE averaged over the two horizons).**

| Dataset | DistilTS, DLinear student | DistilTS, iTransformer student | Best foundation model in the table |
|---|---|---|---|
| ETTm1 | 0.320 | 0.334 | 0.330 (TimeMoE-200M) |
| ETTm2 | 0.194 | 0.208 | 0.211 (Chronos-base) |
| ETTh1 | 0.380 | 0.394 | 0.370 (TimeMoE-200M) |
| ETTh2 | 0.307 | 0.336 | 0.325 (Chronos-base) |
| Weather | 0.191 | 0.176 | 0.188 (TimeMoE-50M) |
| Mean | 0.278 | 0.289 | 0.291 |

The distilled students have the best figure in 13 of the table's cells; parameters reduced "by up to 1/150" and inference "by up to 6000×".

**Table 2, ablation (iTransformer student, TimeMoE-50M teacher; MSE averaged over horizons).**

| Dataset | Student alone | Alignment only | Horizon weighting only | Both |
|---|---|---|---|---|
| ETTh1 | 0.414 | 0.399 | 0.402 | 0.395 |
| ETTm2 | 0.215 | 0.210 | 0.211 | 0.208 |

**Table 3, against the two simpler distillation variants (DLinear student, ETTh2; MSE / MAE).** DistilTS 0.287 / 0.355; frequency-and-difference 0.290 / 0.357; trend-projection 0.291 / 0.358.

**Teacher choice (Fig. 3).** Which foundation model is the teacher "significantly impacts distillation performance"; going from TimeMoE-50M to TimeMoE-200M "provides only limited additional benefits".

### What the authors conclude

DistilTS "enables lightweight student models that retain the forecasting strength of large teacher models" with "orders-of-magnitude improvements in efficiency".

### Critical assessment

1. **The headline comparison is between unlike things.** The foundation models are evaluated as published — that is, without training on the target dataset — while the students are *trained on the target dataset with its labels* and distilled as well. A small model fitted to ETTh1 beating a general model that has never been fitted to ETTh1 is what one would expect with or without distillation. The paper's own baseline shows it: the iTransformer student trained alone scores 0.414 on ETTh1, already ahead of five of the ten foundation models in Table 1 (0.424–0.688).
2. **The measured contribution of distillation is 3–5%.** Student alone against the full method: 0.414 → 0.395 (ETTh1) and 0.215 → 0.208 (ETTm2), from an ablation on two datasets with one teacher. No standard deviations are given; five runs are averaged.
3. **The contribution of the proposed components over simpler distillation is about 1%** (0.287 against 0.290 and 0.291 in Table 3; 0.395 against 0.399 and 0.402 in Table 2) — differences of 0.003–0.007 in MSE without any measure of spread.
4. **The student figures in Table 1 are the best over ten teachers,** chosen by test performance. That is a selection over ten draws for the proposed method and none for the baselines.
5. **Horizon weighting is applied to the teacher term only; the label term stays uniform.** So the experiment cannot separate "the teacher helps at long horizons" from "weighting long horizons more helps". The teacher-free control — the same exponential weights on the *label* loss — is missing. The authors' own motivation (optimisation is dominated by easy short horizons) is a statement about the loss, not about the teacher.
6. **The alignment module is a learned decoder from one student vector to T teacher states.** With a learned time embedding and two projections it has enough capacity to fit the teacher's states while constraining the student's vector only weakly (the concern raised for adapters in reviews 5.1 and 7.2). The proposition shows representability in a special case, not that the student's representation is improved.
7. **Larger teacher, no better student** (TimeMoE 50 M against 200 M), consistent with reviews 6.2 and 6.7.
8. **Four pages, two horizons, five related datasets** (four of them ETT variants). The exclusion of TimesFM on Weather for pre-training overlap is good practice and shows the authors are aware of contamination; overlap for the other teacher–dataset pairs is not discussed.
9. **What is useful.** The setting itself — a pretrained general model as teacher, a small in-domain model as student that also has labels — and the observation that the choice of teacher matters more than its size.

### What it means for our study

- **It is the forecasting counterpart of the follow-up experiment we have listed after the main grid: distilling a foundation-model-based RUL predictor (review 4.7) into a small student.** It shows the experiment is feasible with modest compute (students trained for a handful of epochs) and what its correct baseline is: the student trained alone on the same labels. In this paper that baseline removes most of the apparent benefit; the distillation effect proper is 3–5%.
- **The like-for-like rule for that follow-up.** If the teacher is a frozen foundation model with an adapter trained on C-MAPSS labels, teacher and student have both seen the labels, and the teacher additionally carries pre-training. Three numbers must then be reported together: the student alone; the distilled student; the teacher. And the "outside knowledge" question is answered only by the first two.
- **A teacher-free weighting control, by analogy.** Horizon weighting here is the analogue of the error-based or life-stage-based sample weighting discussed in review 5.2: for RUL, a weight that grows as the engine nears failure. Any weighting scheme we attach to a teacher term is also run on the label term alone.
- **One-to-many alignment modules need a capacity check.** If a student's pooled embedding is to be matched to a teacher's per-time-step states (the case for a CNN student with global pooling and a Transformer or LSTM teacher), the decoder that expands it must be kept small and its reconstruction error reported; otherwise the decoder, not the student, learns the teacher's states. In our feature-level arms the match is made at equal temporal resolution (pooling the teacher, not expanding the student), which avoids the issue.
- **Contamination check for foundation-model teachers.** The authors drop a teacher whose pre-training corpus contained the test dataset. The same check applies to Chronos-2 and C-MAPSS (raised in review 4.7): before any foundation-model result of ours is interpreted, the pre-training corpus description is examined for C-MAPSS or derived data, and the outcome is stated.
- **Evidence weight:** low for the size of effects (short paper, selected teachers, no spread), adequate for the existence of the setting and for the statement that a larger foundation model was not a better teacher.

---

## What Part 8 establishes

1. **An inverted U over student size has been observed on time series, three times in one study (8.1).** Across FCN, Inception and ConvTran student ladders on 112 UCR datasets: students near the teacher's size do not benefit; mid-sized students benefit; the smallest convolutional students are harmed. This is the nearest precedent for our size hypothesis and the template for our size sweep.

2. **The evidence for it is weaker than its presentation.** The best cells are win counts of 64–6–42 and 62–8–42 over datasets, chosen from 18 student sizes after the fact, with no test and no effect size; by our sign-test calculation they are at p ≈ 0.04 and 0.06 before any correction. The repeated shape across three families is what carries the conclusion. Our analysis reports mean paired differences with intervals at every size and tests the shape with one planned contrast.

3. **The authors of 8.1 read their own data as regularisation:** where the distilled student wins, margins are small; where the student alone wins, a few margins are large. Distillation "prevents extreme failures but also limits exceptional gains". The prediction for RUL is a narrower across-seed distribution with a similar mean.

4. **The best-controlled positive result is for long-horizon forecasting (8.2), and its mechanism is denoising.** Gains of 5–14% over the same MLP trained alone, many times the seed spread; a teacher-free version of the proposed loss was run and did not reproduce the gain. But the student beats its teacher on every dataset, removing the label term barely hurts, and the authors attribute the effect to the teacher's forecast being "simpler and more learnable" than noisy ground truth. Their Theorem 4.1 states that the label loss plus a squared matching loss is an upper bound on training against a blend of label and teacher output — the identity at the centre of our problem statement.

5. **Why that mechanism has room in forecasting and little in scalar regression.** A forecast is a long multivariate sequence with structure across scales; a teacher's version differs from the truth in a structured way. A single RUL value has no scales or periods to match. The effect size in 8.2 is not a prior for ours.

6. **The teacher-free control in 8.2 is a model and a caution.** It shows such a control can fail to close the gap. It also leaves the denoising explanation untested: it removed the teacher while keeping the noisy fine-scale target. The decisive control — a smoothed target without a teacher — is the one we run for RUL.

7. **Foundation-model distillation: most of the apparent benefit is in-domain training (8.3).** Small students trained on the target data are compared with foundation models used as published. The student alone already beats half of them; distillation adds 3–5%; the paper's specific components add about 1%; the best of ten teachers is reported. A larger foundation model was not a better teacher.

8. **Weak or over-fitted teachers recur.** A model with under 1% of the teacher's parameters beats the teacher on a third of UCR datasets (8.1); a 1 M-parameter MLP rivals 100 M-parameter forecasters before distillation (8.2). Harm from distillation at small student sizes may be inherited from such teachers. Gate G3 requires a demonstrated teacher advantage per subset.

9. **Good practice worth copying.** Fixed distillation hyperparameters where no validation data exist (8.1) — and, where a validation split exists as in our case, tuned and fixed values both reported; five runs for both arms at every size (8.1); a teacher excluded where the test dataset was in its pre-training corpus (8.3); a teacher-free version of the proposed loss (8.2).

10. **What this adds to our design.**
    - The size ladder as scaled-down copies of one student design, five sizes, each trained alone and distilled (8.1).
    - Across-seed standard deviation per arm as an outcome (8.1).
    - A smoothed-label arm as the teacher-free counterpart of output matching (8.2).
    - Any weighting scheme attached to a teacher term is also run on the label term alone (8.3).
    - A contamination check before any foundation-model teacher result is interpreted (8.3).
    - Recorded extensions outside the costed plan: a sequence-output student matched to the teacher's RUL trajectory at several scales (8.2); distilling the Chronos-2 adapter (8.3; review 4.7).

11. **The gap in the literature.** No paper applies a controlled, multi-seed comparison of distillation against a tuned student-alone baseline and teacher-free twins to a time-series *regression* benchmark. 8.1 does the size sweep for classification without effect sizes; 8.2 does one teacher-free control for forecasting. Our study combines the three elements for RUL.
