# Part 1 — Distillation for RUL prediction

Eleven sources: nine experimental papers or theses that distil an RUL model, one decentralised-learning thesis chapter that uses the word differently, and one systematic review. This is the literature our study re-evaluates.

**How to read each review.** Every review follows one template: citation; what was read, where the PDF is, whether code exists; what the paper sets out to do; the method in enough detail to rebuild it; the experimental protocol as a table; the results as tables; what the authors conclude; a numbered critical assessment; and what the paper means for our study. Statements under "Critical assessment" and "What it means for our study" are ours. Everything else is taken from the paper, with page-level care; where a number was read from a plot or computed by us, the review says so. PDFs are in `past-papers/`, named by section number.

**Sections.** 1.1 KDnet-RUL · 1.2 CAKD · 1.3 A-DDF · 1.4 LiteGKD · 1.5 Decentralised distillation (thesis chapter) · 1.6 Distillation and quantisation-aware training on an ESP32-S3 · 1.7 Reinforced multi-teacher distillation · 1.8 PhD thesis of the KDnet-RUL first author · 1.9 Distillation with domain adaptation on N-CMAPSS · 1.10 Systematic review · 1.11 MDER (multi-teacher distillation, early exit, re-parameterisation)

---

## 1.1 KDnet-RUL — the founding paper of RUL distillation on C-MAPSS

Xu, Chen, Wu, Wang, Wu, Li. "KDnet-RUL: A Knowledge Distillation Framework to Compress Deep Neural Networks for Machine Remaining Useful Life Prediction." IEEE Transactions on Industrial Electronics, 2021 (accepted-manuscript version). DOI 10.1109/TIE.2021.3057030.

**Read:** whole paper, twice (first pass and this final pass), every table and the bar-chart values of Figures 7 and 8. **PDF:** `past-papers/1.1_Xu2021_KDnet-RUL.pdf` (author-hosted copy). **Code:** none linked.

### What the paper sets out to do

LSTM models were the most accurate RUL predictors of the time but are expensive at inference; CNNs are cheap but, in the authors' experience, less accurate. Earlier distillation work mostly paired a teacher with a thinner copy of itself. The paper asks whether an LSTM's competence can be transferred to a structurally different, much smaller CNN, and proposes a three-part procedure to do it.

### Method in detail

**Networks.**
- Teacher: five stacked LSTM layers, 32 hidden units each, as feature extractor; two fully connected layers as regressor. **114,753 weights; 2,423,360 floating-point operations.**
- Student: three parallel branches, each a pair of 1-D convolutions with LeakyReLU followed by max-pooling. Every branch starts with a convolution of kernel 3, stride 2, dilation 1; the second convolution differs by branch: kernel 3 with dilation 4, kernel 5 with dilation 2, kernel 7 with dilation 1 (all stride 2). Branch outputs are concatenated, flattened and passed to two fully connected layers. **8,949 weights; 52,400 operations** (12.8× and 46.2× fewer).

**Part 1 — GAN-KD (LSTM → CNN), in two stages.**
- *Feature stage.* The student's feature extractor G is treated as a generator and a discriminator D is trained to tell the teacher's feature vector Φ(x) from the student's G(x). D maximises `log D(Φ(x)) + log(1 − D(G(x)))`. G minimises `log(1 − D(G(x))) + β·‖Φ(x) − G(x)‖₁`, i.e. the adversarial term plus an L1 distance to the teacher's features, with β = 1. An "adaptor" maps between feature sizes (shown in Fig. 3, not specified in the text).
- *Regressor stage.* With the feature extractor trained, the student's regressor is trained with `L_KD = α·‖ŷ_S − ŷ_T‖² + (1 − α)·‖ŷ_S − y‖²`. This is the plain output-matching loss. α is searched over 0.0–1.0 in steps of 0.1; 0.7 is used on FD001–FD003 and 0.8 on FD004. The authors observe that "the soft labels produced by teacher are more contributive to the performance than the ground truth. In most cases, a higher α value tends to yield better performance."

**Part 2 — LDT-KD ("learning during teaching", CNN → CNN).** A second copy of the student network acts as teacher. The student is first pre-trained for some epochs by ordinary distillation from that teacher; then, at every step, (i) the student is updated on `L_KD` with the teacher's outputs as soft labels, and (ii) the teacher's weights are replaced by an exponential moving average of the student's, `W_T ← γ·W_T + (1 − γ)·W_S`, γ = 0.99. This is the "mean teacher" scheme. Training stops when "the performance of the teacher on the validate data starts to drop". In the full method the initial teacher is the student produced by GAN-KD.

**Part 3 — sequential distillation.** LDT-KD is repeated for several "generations", each starting from the teacher selected on validation in the previous one. Used only on FD002 and FD004, three generations. Unlike Born-Again Networks (BAN), no ensemble of generations is kept; the final single network is used.

**What "KDnet-RUL" means in the tables:** GAN-KD + LDT-KD on FD001/FD003; GAN-KD + three generations of LDT-KD on FD002/FD004.

### Experimental protocol

| Item | As stated |
|---|---|
| Data | C-MAPSS FD001–FD004; PHM 2008 challenge set (score from the NASA server) |
| Sensors | 14 (indices 1, 5, 6, 10, 16, 18, 19 removed) |
| Normalisation | min–max to [0, 1]; "FD002 and FD004 have 6 working conditions and we normalize the data in each working condition". The data on which the minima and maxima are computed is not stated ("applied … to all the training, validation and test data") |
| Window, stride | 30, 1; test sample is the last window of each test engine |
| RUL cap | **130** |
| Validation | training engines split 9:1 at random **by engine** (90/10 on FD001) |
| Optimiser | Adam, learning rate 1e-3, batch 256, 160 epochs |
| Selection | "We use the validation set to choose the student model"; α, β, γ by "grid search … on the validation set" |
| Runs | "all reported results are the average of 5 repeats"; **no standard deviations** |
| Teacher | "After properly training and hyperparameter tuning, we can obtain a decent performance for the teacher". Nothing equivalent is said of the student trained alone |

### Results

**Table II (RMSE; score).**

| Method | FD001 | FD002 | FD003 | FD004 |
|---|---|---|---|---|
| Student only | 15.40; 446 | 17.03; 1575 | 15.68; 606 | 17.08; 1602 |
| Teacher (LSTM) | 13.17; 276 | 14.47; 983 | 13.57; 349 | 16.11; 1289 |
| Standard KD (output matching) | 15.33; 402 | 16.51; 1198 | 15.49; 675 | 16.85; 1361 |
| L1-KD | 15.12; 390 | 16.13; 1082 | 17.60; 831 | 17.12; 1424 |
| L2-KD | 15.14; 397 | 16.21; 1111 | 15.39; 611 | 16.99; 1369 |
| MMD feature alignment | 14.82; 381 | 16.42; 1104 | 16.88; 778 | 17.01; 1340 |
| CORAL feature alignment | 14.88; 387 | 16.53; 1229 | 17.53; 885 | 17.52; 1564 |
| **BAN** (self-distillation, ensemble of five generations, no LSTM) | **15.13; 441** | **15.05; 1045** | **14.86; 547** | **16.15; 1315** |
| KDnet-RUL | 13.68; 362 | 14.47; 929 | 12.95; 327 | 15.96; 1303 |

**Ablation (values printed on the bars of Figures 7 and 8; RMSE).**

| Variant | FD001 | FD002 | FD003 | FD004 |
|---|---|---|---|---|
| Student only | 15.40 | 17.03 | 15.68 | 17.08 |
| **LDT-KD alone** (teacher = the CNN trained from scratch; no LSTM) | **14.52** | **15.65** | **15.05** | **17.24** |
| GAN-KD alone (LSTM teacher) | 13.92 | 14.76 | 14.47 | 16.16 |
| GAN-KD + LDT-KD | 13.68 | 14.74 | 12.95 | 16.09 |
| + sequential generations (FD002/FD004 only) | — | 14.47 | — | 15.96 |
| Teacher | 13.17 | 14.47 | 13.57 | 16.11 |

**Table III — a conventional CNN as student.** Trained alone: 17.24 / 22.79 / 20.23 / 23.17. Inside KDnet-RUL: 16.15 / 19.65 / 18.22 / 20.96.

**Table V — PHM 2008 score** (lower is better): student only 3136; standard KD 2124; L1-KD 1766; L2-KD 1704; MMD 1580; KDnet-RUL 1489; teacher 1602; earlier LSTM 1862; attention-LSTM 1584.

**Sensitivity figures.** RMSE against α falls roughly monotonically from α = 0 to about 0.7–0.8 on all subsets (for example from about 14.8 to 13.7 on FD001); α = 1.0 is omitted because without labels "the performance of teacher and student will degrade rapidly over generations due to the error accumulation". β = 0 (no L1 feature term) is the worst setting; performance degrades again for β from 1 to 10. Small γ makes training unstable.

### What the authors conclude

All distillation methods improve the student; the proposed framework is the best, is "comparable" to the LSTM teacher with 12.8× fewer weights, and beats the teacher on FD002 (score), FD003 and FD004 (RMSE). Sequential distillation is "compulsory for complex datasets" and unnecessary on simple ones.

### Critical assessment

1. **The paper contains two teacher-free arms, and both recover a large part of the gap.**
   - LDT-KD alone, whose "teacher" is a moving average of the student itself: 15.40 → 14.52 on FD001 (40% of the 2.23 gap to the LSTM), 17.03 → 15.65 on FD002 (54%), 15.68 → 15.05 on FD003 (30%). On FD004 it is slightly worse than the student alone (17.24 against 17.08).
   - BAN, five generations of the student distilled from itself and ensembled: 17.03 → 15.05 on FD002 (77% of the gap), 17.08 → 16.15 on FD004 (96%), 15.68 → 14.86 on FD003 (39%), and only 0.27 on FD001.
   Neither involves the LSTM. The paper presents BAN as a competitor that "does not have the ability of model compression" because it keeps an ensemble, and LDT-KD as a component. It does not draw the inference that follows: on FD002 and FD004 most of the benefit attributed to the framework is available without the large teacher.
2. **Plain output matching from the LSTM does almost nothing, and the authors' own reading of α contradicts that.** Standard KD moves the student by 0.07 / 0.52 / 0.19 / 0.23. Yet the α-sensitivity curves for the full method show a gain of about one RMSE from raising α, and the authors conclude that soft labels are "more contributive" than the ground truth. In the full method α weights the output term *after* adversarial feature training and inside the moving-average loop, so what the curve measures is the weight of self-consistency, not of LSTM information. The two observations are compatible only if the gain is a regularisation effect.
3. **The student-alone baseline is not tuned.** The teacher is described as tuned; the student alone is "trained from scratch under the supervision of ground truth only". Its hyperparameters are those of the method (learning rate, batch, epochs). A conventional CNN in the same table (17.24 on FD001; 22.79 on FD002) is far above what such CNNs reach elsewhere, which says the label-only training recipe is weak. In the later papers of the same group the same student scores 15.65 and 14.64 on FD001 and 15.88 and 16.15 on FD002 (reviews 1.2, 1.7).
4. **Means of five runs with no spread.** The margins that decide the paper's claims are small: KDnet-RUL against GAN-KD alone is 0.24 on FD001 and 0.29 on FD002; "outperforms the teacher" is 0.00 on FD002, 0.15 on FD004. Elsewhere, seed standard deviations on these subsets are 0.2–0.7.
5. **Feature-alignment baselines are erratic.** MMD and CORAL make FD003 worse than the student alone by 1.2 and 1.85. L1 output matching makes FD003 worse by 1.9 while L2 improves it by 0.3. Differences of this size between near-identical losses indicate high run-to-run variance or untuned baselines.
6. **How much data the procedure sees.** The validation engines are used to pick the student after GAN-KD, to stop each LDT-KD run, to pick the teacher for each generation, and to tune α, β and γ. With 10 validation engines on FD001 (26 on FD002) and several selection steps in sequence, the validation set is heavily reused by the proposed pipeline and once by the baseline.
7. **The method labels do not match their citations.** "L2-KD" is attributed to the FitNets paper (which matches intermediate features, in two stages) and "L1-KD" to Chen et al. 2017 (whose contribution is the teacher-bounded loss). What was implemented under each name is not described.
8. **The teacher is almost certainly bidirectional, which the paper does not say.** A unidirectional five-layer LSTM with 32 hidden units on 14 inputs has 39,936 recurrent weights; no plausible two-layer regressor brings that to 114,753. A **bidirectional** five-layer LSTM with 32 units has 12,288 + 4 × 25,088 = 112,640 recurrent weights, and a regressor 64 → 32 → 1 adds 2,080 + 33, giving exactly 114,753. (My arithmetic, using the standard parameterisation with two bias vectors per gate set.) A-DDF (review 1.3), which copies this teacher and states the same 114,753, calls it bidirectional. A rebuild from the paper's wording alone would be a third of the size.
9. **Normalisation scope is not stated,** and the cap is 130 where most of the literature uses 125. Table I lists 248 training and 249 test trajectories for FD004; the dataset has 249 and 248.
10. **What is sound.** Engine-level validation split; last-window test rule; per-condition normalisation on the multi-condition subsets; exact parameter and operation counts; an ablation with numbers; a held-out evaluation on the PHM 2008 server, where the ordering of methods is the same (student alone 3136, KDnet-RUL 1489, teacher 1602).

### What it means for our study

- **This is the primary replication target**, and it is fully specified: 114,753 → 8,949 weights, cap 130, min–max, 9:1 by engine, Adam 1e-3, batch 256, 160 epochs, five runs. Gate G3 of our plan checks that our rebuilt networks have exactly these weight counts and that the teacher reproduces 13.17 on FD001 within a pre-set tolerance. The teacher must be built as a bidirectional LSTM with a 64 → 32 → 1 regressor to reach 114,753 (critical point 8); the student's 8,949 has to be matched the same way by trying the unstated channel widths.
- **The two teacher-free rows (LDT-KD alone and BAN) are the reason our teacher-free controls are mandatory.** They are in the founding paper and have never been followed up. Our study runs them with seeds beside the LSTM-teacher arms on a tuned student. LDT-KD is cheap: one extra copy of the student updated by moving average.
- **Three numbers to test against a tuned twin:** the student alone at 15.40 on FD001 (is a 9k CNN really 2.2 RMSE worse than a 115k LSTM when tuned?), the 0.07 gain of standard KD, and the 1.5–2.7 gains of the full method.
- **Its α curve is a testable prediction of the regularisation account:** if a higher weight on a self-generated target helps the untuned student, the same sweep on a tuned student should be flat.
- **The adversarial feature stage is the expensive, hard-to-reproduce part** (no code, unspecified adaptor and discriminator). We place it last in priority: if the cheap arms explain the gain, it is not needed; if they do not, it becomes the thing to reproduce.

---

## 1.2 CAKD — contrastive adversarial distillation, and the widest baseline table in the field

Xu, Chen, Ragab, Wang, Wu, Li. "Contrastive Adversarial Knowledge Distillation for Deep Model Compression in Time-Series Regression Tasks." Neurocomputing, 2021 (preprint dated 25 January 2021).

**Read:** whole paper; every table; the sensitivity figures for the ranges on their axes. **PDF:** `past-papers/1.2_Xu2021_CAKD.pdf` (author-hosted copy). **Code:** none linked.

### What the paper sets out to do

Same group, same teacher and student as KDnet-RUL (review 1.1), a few weeks apart. The stated gaps: distillation research is on classification and on teacher–student pairs of similar shape; feature-matching methods either align whole feature distributions or individual samples, not both. The paper proposes to do both for an LSTM teacher and a CNN student, and compares the result with eight existing distillation methods. That comparison table is the reason the paper matters to us: it is the only place where FitNets, attention transfer, PKT, RKD, variational information distillation and mutual learning are all reported on C-MAPSS.

### Method in detail

Two stages.

**Stage (a), feature distillation — trains the student's feature extractor.**
- *Adversarial alignment.* A discriminator F_d classifies a feature vector as coming from the teacher (frozen) or the student. Because the two feature vectors have different sizes, a single linear layer ("adaptor") f is put on the student's features. Discriminator loss: `−E[log F_d(Φ_T(x)) + log(1 − F_d(f(Φ_S(x))))]`. Student and adaptor minimise `E[log(1 − F_d(f(Φ_S(x))))]`. The two are updated alternately. (KDnet-RUL's additional L1 feature term is not used here.)
- *Contrastive alignment.* Two trainable linear embeddings E_S and E_T map student and teacher features of a sample to vectors v and v⁺ of equal size. For each sample, K negative vectors are drawn from a memory bank holding the embedded vectors of all training samples from the previous iteration (updated with momentum 0.9). The critic is `H(u, v) = exp(uᵀv) / (exp(uᵀv) + K/N)` and the loss is `L_c = −E[log H(v⁺, v)] − K·E[log(1 − H(v⁻, v))]`, the noise-contrastive form of contrastive representation distillation (Tian et al.). K = 512 after a search over powers of two up to 1024.
- Combined: `L_G + λ·L_c`, λ = 1.

**Stage (b), knowledge distillation — trains extractor and regressor.** `L_KD = α·‖ŷ_S − ŷ_T‖² + (1 − α)·‖ŷ_S − y‖²`. The paper says explicitly that the temperature of classification distillation is dropped because "the prediction output of regression tasks is a single value … There are no such logits being soften". α = 0.8 on FD001, FD002, FD004 and 0.6 on FD003. "Empirically, a higher α often yields a better student."

**Networks.** Teacher: five LSTM layers of 32 units and two fully connected layers; "115 K" parameters, 2.4M operations. Student: the dilated three-branch CNN of KDnet-RUL; its flattened feature has 42 dimensions; regressor 42 → 21 → 1 with ReLU and **dropout 0.5** between the two layers; "9 K" parameters, 0.052M operations.

### Experimental protocol

| Item | As stated |
|---|---|
| Data | C-MAPSS FD001–FD004 |
| Sensors | 14 |
| Normalisation | **not described in this paper** (KDnet-RUL describes min–max, per condition on FD002/FD004) |
| Window, stride, cap | 30, 1, **130**; last window of each test engine |
| Validation | 9:1 by engine; "we use the validation set to select model parameters" |
| Optimiser | Adam, learning rate 1e-3, **batch 64** (KDnet-RUL used 256); number of epochs not stated |
| Search | K ∈ {2⁰ … 2¹⁰}, memory momentum ∈ [0.1, 0.99], α ∈ [0, 1] by grid search; λ swept from 0 to 20 |
| Runs | "averaged over 5 repeats"; no standard deviations |
| Baselines | Standard KD; FitNet; FitNet with L1; attention transfer (activation-based); PKT; RKD with distance and angle terms weighted 1 and 2 "following the original paper"; VID; deep mutual learning with 2 networks. Layer choices and loss weights for these are not given |
| Hardware | Raspberry Pi 3B+ |

### Results

**Table 2 (RMSE; score).**

| Method | FD001 | FD002 | FD003 | FD004 |
|---|---|---|---|---|
| Student only | 15.65; 478 | 15.88; 1405 | 15.97; 604 | 17.39; 1809 |
| Teacher | 13.17; 276 | 14.47; 983 | 13.57; 349 | 16.11; 1289 |
| Standard KD | 15.44; 409 | 15.57; 1131 | 14.90; 566 | 16.85; 1361 |
| FitNet-L1 | 15.06; 379 | 15.24; 1161 | 15.53; 620 | 17.12; 1424 |
| FitNet | 15.00; 384 | 15.15; 1098 | 15.10; 577 | 16.99; 1369 |
| Attention transfer | 13.48; 305 | 14.43; 1012 | 13.23; 367 | 16.03; 1315 |
| PKT | 13.57; 332 | 14.41; 996 | 13.17; 351 | 15.94; 1292 |
| RKD (distance + angle) | 13.63; 342 | 14.31; 1008 | 13.19; 355 | 16.07; 1292 |
| VID | 13.68; 333 | 14.45; 1013 | 14.46; 478 | 16.09; 1317 |
| **Deep mutual learning** (two students teach each other; no LSTM) | **14.92; 402** | **15.26; 1192** | **14.54; 480** | **16.44; 1332** |
| CAKD | 13.41; 294 | 14.23; 976 | 12.95; 325 | 15.85; 1257 |

**Table 5, ablation (RMSE).**

| Variant | FD001 | FD002 | FD003 | FD004 |
|---|---|---|---|---|
| Student only | 15.65 | 15.88 | 15.97 | 17.39 |
| KD only (output loss) | 15.44 | 15.57 | 14.90 | 16.85 |
| Contrastive feature stage only | 16.02 | 15.40 | 16.71 | 16.46 |
| Adversarial feature stage only | 15.41 | 15.37 | 15.01 | 16.58 |
| Contrastive + KD | 14.68 | 14.85 | 14.87 | 16.25 |
| Adversarial + KD | 14.12 | 14.38 | 14.63 | 16.10 |
| Both + KD (CAKD) | 13.41 | 14.23 | 12.95 | 15.85 |

**Table 4, conventional CNN student.** Alone: 16.45 / 16.84 / 16.61 / 18.40. With CAKD: 15.04 / 15.44 / 15.04 / 16.50.

**Table 3, Raspberry Pi 3B+.** Teacher 24.92 MB, 1.372 s per sample; student 4.38 MB, 0.182 s.

**Sensitivity.** RMSE falls as α rises on every subset (on FD001 from about 14.8 at α = 0 to about 13.4 at 0.8). K has an optimum near 512. The response to λ and to the memory momentum is shown as curves with RMSE ranges of 1–3 across settings.

### What the authors conclude

All distillation methods help; the proposed one is best and beats the teacher on FD002–FD004; "combining feature distillation based on Euclidean distance with KD does not always guarantee better performance than standard KD"; attention, probability and relation transfer help more; adversarial alignment contributes more than contrastive.

### Critical assessment

1. **The proposed method's margin over three off-the-shelf methods is negligible.** On FD001: CAKD 13.41, attention transfer 13.48, PKT 13.57, RKD 13.63. On FD002: 14.23 against 14.31–14.43. On FD004: 15.85 against 15.94–16.07. Differences of 0.07–0.2 from means of five runs without spread cannot rank these methods. The real finding of the table is different from the paper's headline: **three simple feature-level losses, with no adversarial or contrastive machinery, take the student from 15.65 to about 13.5 on FD001** — to within 0.3–0.5 of the teacher.
2. **That finding is itself unexplained and unreplicated.** In their original papers, attention transfer and RKD add 0.5–1.5 accuracy points on image classification and are weaker than plain distillation there (reviews 7.1, 7.3). Here they are reported to remove 85% of a 2.5-RMSE gap that plain distillation leaves almost untouched. Which layers are matched, how a three-branch CNN's activations are aligned in time with an LSTM's, and what the loss weights are, is not stated for any of the eight baselines. In the group's later paper the same attention-transfer baseline scores 13.91 / 15.38 / 14.75 / 17.02 (review 1.7), 0.4–1.5 worse than here.
3. **The student-alone baseline differs from KDnet-RUL's for the same network**: 15.65 / 15.88 / 15.97 / 17.39 here against 15.40 / 17.03 / 15.68 / 17.08 there. FD002 moves by 1.15. The batch size differs (64 against 256) and this paper applies dropout 0.5; neither is discussed. The conventional-CNN student differs far more: 16.84 on FD002 here, 22.79 there.
4. **Some rows appear to be carried over from the other paper despite the different training setup.** Standard KD on FD004 is 16.85 with score 1361.24 in both papers. FitNet-L1 on FD004 (17.12; 1423.88) and FitNet on FD004 (16.99; 1369.45) equal KDnet-RUL's "L1-KD" and "L2-KD" FD004 entries to every digit, while the same rows differ between the papers on the other three subsets. Identical values to two decimals in RMSE and score from independent five-run averages with a different batch size are not credible as coincidence. At least part of the baseline table is not a fresh, like-for-like run.
5. **A teacher-free method is in the table and again recovers a substantial share.** Deep mutual learning — two copies of the student trained together, each matching the other's output, no LSTM — gains 0.73 / 0.62 / 1.43 / 0.95 over the student alone. That is more than standard KD from the LSTM on every subset (0.21 / 0.31 / 1.07 / 0.54). A scalar output from a peer of the same size helps more than a scalar output from the large teacher.
6. **The ablation is not additive and not monotone.** The contrastive stage alone makes FD001 and FD003 worse than the student alone (16.02, 16.71). Adversarial + KD reaches 14.63 on FD003 and adding the contrastive term jumps to 12.95, a 1.7 gain from a component that by itself costs 0.7. Effects of this kind usually indicate run-to-run noise of the same size as the effects.
7. **"Higher α is better" is read as "soft labels are more informative".** As in KDnet-RUL, the curve is for the full pipeline; and by the identity discussed in the synthesis, a higher α means training on a target closer to the teacher's smooth output. That is a statement about the target's smoothness, not about extra information.
8. **Normalisation is not described at all**, the epoch count is missing, and what the validation set selects is given in one clause.
9. **The explanation offered for the student beating the teacher** — contrastive learning lets the student "learn some distinct features from other negative samples, which is not available during teacher's training" — is not tested. The teacher was not trained with a contrastive term, and no experiment gives it one.
10. **Sound elements.** The explicit statement that temperature has no role in regression; the engine-level split; a measured latency and memory on a real board; the breadth of the comparison, which no other RUL paper attempts.

### What it means for our study

- **The attention-transfer, PKT and RKD rows are our most informative replication targets.** Two published values now exist for attention transfer on FD001 (13.48 here, 13.91 in review 1.7) against two different student-alone values (15.65, 14.64). Ten seeds with a stated layer mapping decide whether these cheap losses really close the gap. If they do, on a tuned student, that is a positive finding and the core of a different paper than a null. If they do not, the central claim of this literature falls.
- **Implementation choices we must make and state, because the paper does not:** which student layer (the 42-dimensional concatenated feature is the natural choice) and which teacher layer (last LSTM layer's output); for attention transfer, how a time axis is recovered from the student's pooled branches; loss weights; whether the feature loss is applied in a separate stage, as in CAKD, or jointly.
- **Deep mutual learning joins LDT-KD, BAN and DLB as a fourth teacher-free arm reported in this literature and not interpreted** (reviews 1.1, 1.11). All four are cheap. Their consistency across three papers is the strongest reason to expect that part of any gain is self-regularisation.
- **Carried-over rows are a reason to re-run every baseline ourselves** and never to quote a baseline number from one paper next to a method number from another.
- **Dropout 0.5 in the student's regressor** is a design detail to keep in the replication arm and to tune in ours: for a 9k-parameter network it is heavy regularisation and may be part of why the student alone is weak.
- **Deployment reference:** 182 ms per sample for a 9k-parameter CNN on a Raspberry Pi 3B+ is slow (Ren et al. report 3.7 ms for a 19k CNN on a Pi 3B; review 1.11), which suggests the measurement includes framework overhead. Latency numbers from different papers are not comparable without the measurement procedure.

---

## 1.3 A-DDF — adaptive dual distillation, LSTM to GRU

Cheng, Chaw, Sahrani, Ang, Gunasekaran, Mahmoud, Zaman, Zhao, Ren. "An adaptive dual distillation framework for efficient remaining useful life prediction." Complex & Intelligent Systems 11:253, 2025. Open access (CC BY-NC-ND).

**Read:** whole paper (27 pages), every table; figures 13 and 14 hold results only as bar charts. **PDF:** `past-papers/1.3_Cheng2025_A-DDF.pdf`. **Code:** none; data statement refers only to the public dataset.

### What the paper sets out to do

The question posed in the introduction: "In resource-constrained edge environments, how can we design a lightweight deep learning model that not only ensures accurate prediction of device RUL but also minimizes storage and computational resource consumption?" The proposed answer is to distil a deep bidirectional LSTM into a shallow bidirectional GRU using two losses at once — one on outputs, one on the correlation structure of intermediate features — with weights that set themselves during training, so that no loss weights have to be tuned.

### Method in detail

**Networks.**
- Teacher: five stacked **bidirectional** LSTM layers, hidden size 32, dropout 0.5 after each layer; a dense layer with ReLU and dropout; output. **114,753 parameters** — the same count as the KDnet-RUL teacher (see review 1.1, critical point 8).
- Student: two stacked bidirectional GRU layers, hidden size 24, dropout 0.5 after each; "a feature mapping layer" that maps the student's features to 64 dimensions (so that they can be compared with the teacher's 64-dimensional bidirectional output); a regressor of two linear layers. **20,753 parameters**; 5.34× fewer.

**Loss 1 — "soft target distillation".** As written in the paper: teacher and student "logits" Z_T and Z_S are passed through a softmax at temperature T; the loss is `T² · KL(P_S, P_T)`, with `P = softmax(Z/T)`. The value of T is never given. The model has one output.

**Loss 2 — correlation alignment (the paper's own contribution).** For a feature representation F (teacher's or student's), subtract the mean, and form `C = (F − μ)ᵀ(F − μ) / (‖F − μ‖² + ε)`, a normalised second-moment matrix across feature dimensions. The loss is the Frobenius norm of the difference between teacher's and student's matrices, `‖C_t − C_s‖_F`. The authors distinguish it from DLKD, which correlates across samples, by saying theirs captures "internal feature correlations within individual samples". Whether the mean and the product are taken over the batch, over time steps, or both, is not specified.

**Loss 3 — supervised.** `L_student = MSE(z_S, y)`.

**Adaptive weights.** With `L_total = L_student + L_distill + L_correlation`, define `α = L_student / L_total` and `β = L_correlation / L_total`. Final loss: `α·L_student + (1 − α)·L_distill + β·L_correlation`. So each of the supervised and correlation terms is weighted by its own share of the total — the larger a loss currently is, the more weight it gets — and the output-distillation term gets the complement of the supervised share. Whether α and β are treated as constants in back-propagation is not stated.

### Experimental protocol

| Item | As stated |
|---|---|
| Data | C-MAPSS FD001–FD004 |
| Sensors | 14 (indices 1, 5, 6, 10, 16, 18, 19 removed) |
| Normalisation | FD001/FD003: "globally normalized". FD002/FD004: "condition parameters were discretized, followed by independent normalization" |
| Window, stride | 30, 1; last window of each test engine |
| RUL cap | "capped at the maximum RUL" — **the value is given nowhere in the paper** |
| Validation | "randomly split the original training data into training and validation sets with a 9:1 ratio"; unit of the split not stated; what the validation set is used for not stated |
| Optimiser | AdamW, initial learning rate 1e-3, "decayed in a stepwise manner at the end of each epoch" |
| Not stated | batch size, epochs, stopping rule, temperature T, number of runs, seeds, any variance |
| Statistics | Friedman test over five methods, Nemenyi post-hoc |
| Deployment | half-precision (FP16) cast; size and time per iteration on an unnamed device |

### Results

**Table 2, ablation (RMSE; score).**

| Arm | FD001 | FD002 | FD003 | FD004 |
|---|---|---|---|---|
| Baseline 1: GRU student alone | 13.94; 314 | 16.02; 1206 | 15.54; 455 | 18.02; 1872 |
| Baseline 2: + soft-target loss | 13.84; 324 | 14.67; 1007 | 15.42; 528 | 16.41; 1338 |
| Baseline 3: + correlation alignment | 13.44; 307 | 14.57; 1113 | 14.59; 446 | 16.48; 1393 |
| LSTM teacher | 13.48; 299 | 14.43; 983 | 14.38; 409 | 16.22; 1378 |
| A-DDF (both, adaptive) | 13.43; 297 | 14.36; 937 | 14.11; 403 | 16.25; 1274 |

**Table 3, other metrics.** MAE on FD001: student 11.70, A-DDF 10.43, teacher 9.84. MAPE on FD001: 25.2%, 18.4%, 14.2%. On FD004: MAE 14.98, 12.68, 11.99; MAPE 40.9%, 25.9%, 23.2%. On these metrics the teacher is clearly better than the distilled student.

**Table 5, "shallow" comparison models, RMSE on FD001 / FD002 / FD003 / FD004.** Linear regression 21.40 / 22.09 / 21.97 / 26.74; MLP (2 × 128) 17.06 / 18.43 / 20.74 / 21.73; single-layer RNN (32 units) 14.22 / 15.41 / 16.22 / 17.29; **Transformer (2 encoder layers, 4 heads) 20.87 / 21.51 / 18.31 / 24.05**; CNN 17.94 / 16.79 / 21.56 / 20.53.

**Table 6, against DLKD** (re-implemented): FD001 13.84 against 13.43; FD004 16.42 against 16.25.

**Table 7, fixed weights against adaptive (RMSE; score).**

| Configuration | FD001 | FD004 |
|---|---|---|
| Equal weights | 13.43; 306 | 16.26; 1302 |
| Feature-driven (α 0.1, β 0.9) | 13.49; 296 | 16.32; 1329 |
| Student-driven (α 0.9, β 0.1) | 13.60; 316 | 16.36; 1311 |
| Weights 1 : 1 : 8 (feature priority) | 13.50; 298 | 16.31; 1336 |
| Weights 1 : 8 : 1 (soft-target priority) | **13.38**; 304 | **16.25**; 1296 |
| Adaptive (A-DDF) | 13.43; 297 | 16.25; 1274 |

**Table 8, FP16.** 87.5 KB → 45.9 KB; 0.28–0.35 ms → 0.26–0.32 ms per iteration; RMSE unchanged to two decimals.

**"Generality" experiments.** (i) five-layer RNN → two-layer RNN; (ii) **a Transformer with two encoder layers → a structurally pruned copy of it.** Both are reported only as line plots of RMSE and score for teacher, student and distilled student on the four subsets (Figs. 13, 14). No numbers are printed and no model sizes or pruning ratio are given. Values read off the rendered figures by eye (accuracy about ±0.1):

| RMSE, read from figures | FD001 | FD002 | FD003 | FD004 |
|---|---|---|---|---|
| RNN teacher (5 layers) | 14.1 | 14.7 | 14.5 | 16.1 |
| RNN student (2 layers), alone | 14.6 | 15.0 | 15.0 | 17.0 |
| RNN student after A-DDF | 14.1 | 14.4 | 14.7 | 16.1 |
| Transformer teacher (2 encoder layers) | 15.2 | 17.6 | 18.0 | 20.0 |
| Pruned Transformer, alone | 16.3 | 17.8 | 18.4 | 20.1 |
| Pruned Transformer after A-DDF | 15.1 | 17.5 | 18.1 | 20.0 |

**Statistics.** Friedman p = 0.00796 (RMSE) and 0.01592 (score) across the five arms of Table 2. Nemenyi: A-DDF differs significantly from Baseline 1; it "exhibits an improvement trend" over Baselines 2 and 3 (not significant); and is indistinguishable from the teacher.

### What the authors conclude

The dual strategy "outperforms the GRU (student) model across all evaluation metrics, with overall performance even surpassing the LSTM (Teacher) model"; the adaptive weights remove manual tuning; the method generalises to other architectures; the quantised model is deployable.

### Critical assessment

1. **On FD001 there is almost nothing to distil.** Student alone 13.94; teacher 13.48. The entire FD001 story happens inside 0.5 RMSE, with no measure of run-to-run spread. The larger gaps are on FD002 (1.59), FD003 (1.16) and FD004 (1.80).
2. **The soft-target loss is not defined for this model.** A softmax over a single regression output is identically 1 for teacher and student, and the KL divergence is then identically zero. For "Baseline 2" to differ from "Baseline 1" at all — and it differs by 1.35 on FD002 and 1.61 on FD004 — the softmax must be taken over something else, most plausibly over the samples in a mini-batch. In that case the term makes the student match the teacher's *ranking and relative spacing of predictions within a batch*: a relational loss on outputs, not output matching. The paper does not say. Until the implementation is known, the two largest "output distillation" gains in the RUL literature cannot be interpreted, and they should not be counted as evidence about scalar output matching.
3. **The adaptive scheme does not beat a fixed setting, and "no tuning" is not shown.** In Table 7 the fixed 1 : 8 : 1 configuration is better on FD001 RMSE (13.38) and equal on FD004 (16.25). The five fixed configurations span 13.38–13.60 and 16.25–16.36, ranges of 0.22 and 0.11 — whatever the weights, the result is the same within any plausible noise. The adaptive rule's design is also questionable: it gives the most weight to whichever loss is currently largest, and the units of the three losses (squared cycles, a KL divergence, a matrix norm) are unrelated.
4. **The significance testing cannot carry the claims.** A Friedman test needs blocks; with five methods the only blocks available are the four subsets (possibly doubled by using two metrics). With four blocks the test has very little power, it treats one unreplicated number per cell as the observation, and it says nothing about training variance. The paper's own post-hoc result is that A-DDF is not significantly better than either single-loss variant.
5. **"Surpassing the teacher" is selective.** By RMSE the student is ahead by 0.05, 0.07, 0.27 and behind by 0.03. By MAE and MAPE (Table 3) the teacher is ahead on both subsets shown, by 0.6–0.7 cycles and 2.6–4.2 percentage points.
6. **The comparison models are too weak to be informative.** A two-layer Transformer at 20.87 on FD001, worse than a single-layer RNN at 14.22 and close to linear regression at 21.40, is an untrained or mis-configured model. An MLP at 17.06 compares with 12.7 for a tuned MLP elsewhere (review 3.5). These rows do not establish that the proposed student is strong.
7. **The Transformer-to-pruned-Transformer experiment starts from a poor teacher and has almost no gap to close.** Read from Figure 14, the Transformer teacher is at about 15.2 / 17.6 / 18.0 / 20.0 — 1.7 to 3.8 RMSE worse than the paper's own LSTM teacher — and the pruned student alone is within 0.1–0.4 of it on FD002–FD004. Only FD001 shows a gap (about 1.1), which distillation closes. The experiment is shown without printed numbers, sizes or pruning ratio. (The 20.87 "Transformer" in Table 5 is evidently a different configuration from this teacher.) It is nonetheless the only appearance of Transformer-to-Transformer distillation for RUL in the literature.
8. **Unreproducible as written.** Cap, batch size, epochs, temperature, selection rule, runs: all missing. The cap in particular changes RMSE by itself.
9. **Deployment evidence is a half-precision cast** on an unnamed machine, timed per "iteration".
10. **Useful facts.** Exact parameter counts for a second teacher–student pair with a teacher identical in size to KDnet-RUL's; explicit statement that the teacher is bidirectional; per-condition handling on FD002/FD004; MAE and MAPE reported alongside RMSE, which expose what RMSE hides.

### What it means for our study

- **A second replication pair of recurrent networks**, BiLSTM 114,753 → BiGRU 20,753. Because the cap and schedule are unknown it can be replicated only in spirit: our protocol, their architectures.
- **Critical point 2 becomes an experiment.** Implement the soft-target term both ways — softmax over the output dimension (expected to be exactly zero) and softmax over the batch — and report which, if either, moves the student. A batch-wise softmax is a cheap relational loss on outputs that nobody has named as such; if it is what produced the 1.35–1.61 gains, that is a finding.
- **The correlation loss is a member of the relation family** (RKD, PKT; reviews 7.1, 7.4): it matches second-order structure of features instead of the features themselves and needs no shared dimensionality beyond a mapping layer. It belongs in our feature/relation arm; the dimension over which the correlation is taken has to be chosen and stated.
- **Its Table 7 is evidence for a rule we adopt:** fixed, stated loss weights chosen on validation, not self-adjusting schemes. The spread across weightings there (0.1–0.2) is also a rough indication of how flat the loss-weight landscape is.
- **Reporting MAE and MAPE beside RMSE** is worth copying: here they reverse the "student beats teacher" reading.
- **Transformer-to-Transformer distillation for RUL remains unmeasured.** That cell of our grid is open, as far as the 54 sources read show.
- The review article by largely the same authors (review 1.10) describes this paper's result as the student "outperforming" the teacher; the tables above are what that statement rests on.

---

## 1.4 LiteGKD — graph distillation with a relation loss, seeds and edge measurements

Fei, Li, Zhang, Li. "A Lightweight Graph Knowledge Distillation Framework for Real-Time Equipment Health Prediction on Edge Devices." International Journal of Computational Intelligence Systems 19:356, 2026. DOI 10.1007/s44196-026-01498-3. Open access.

**Read:** whole paper (25 pages), all eleven tables; figures for the quantities the text reports from them. **PDF:** `past-papers/1.4_Fei2026_LiteGKD.pdf`. **Code:** "available on reasonable request".

### What the paper sets out to do

Graph neural networks represent dependencies between sensors and reach good RUL accuracy, but graph Transformers with dense attention are too slow for embedded gateways. Ordinary distillation passes only the teacher's final prediction, while (the authors argue) most of a graph teacher's value is in which sensors it attends to. The paper frames the task as "relation-preserving graph compression": train an expensive graph Transformer, then distil it into a sparse student at three levels — node features, attention-derived relations, and outputs — and measure the result end to end on a Raspberry Pi.

### Method in detail

**Graph.** Nodes are the 14 retained C-MAPSS sensors, one scalar per node per time step; an input is a sequence of L = 30 graph snapshots. Edges combine two sources:
- a *prior* adjacency from sensor groups — thermal {2, 3, 4}, pressure/flow {7, 11, 12, 15, 20, 21}, speed {8, 9, 13, 14}, bleed {17}, plus self-loops (62 directed entries, density 0.316);
- a *dynamic* adjacency from the Pearson correlation of each pair of sensor traces over the last W = 20 samples; magnitudes below τ = 0.3 are pruned and the rest rescaled, `max(0, (|ρ| − τ)/(1 − τ))`; the sign is kept as an edge attribute.
- Fusion: `W = σ(θ)·A_prior + (1 − σ(θ))·A_dynamic`, with θ learned (starting at 0.5). The authors stress the prior is a "weak scaffold", not a real plant topology.

**Teacher.** Four graph-Transformer layers, 8 heads, hidden 256; attention scores are content similarity plus a learnable multiple of the fused edge weight (a soft topology bias, not a mask). A three-layer GRU over the 30 steps, a two-layer MLP and a readout over nodes. **9.64M parameters, 38.5 MB.**

**Student.** Two GraphSAGE-style layers, hidden 64, with separate weight matrices for self, neighbours, and sign-weighted neighbours, over the pruned sparse graph. Temporal encoder: one depthwise-separable 1-D convolution, kernel 5. Linear readout. **0.41M parameters, 1.62 MB.** A small "relation head" (a linear layer on concatenated pairs of node states and edge attributes, softmax over a node's neighbours) exists only during training.

**Losses.** `L = L_task + 0.4·L_feat + 0.4·L_rel + 0.2·L_KD`.
- `L_task`: squared error on the target divided by the cap (so the target is in [0, 1]).
- `L_feat`: mean over nodes of `‖P·h_S − h_T‖²`, P a learned projection from 64 to 256 dimensions.
- `L_rel`: teacher attention is averaged over heads and layers, restricted to the student's sparse neighbourhood and renormalised; the Jensen–Shannon divergence between that and the relation head's distribution is averaged over nodes.
- `L_KD`, the response term: teacher and student outputs are each turned into a distribution over **B = 50 ordered bins** on [0, 1] with a Gaussian kernel, `p(b) ∝ exp(−(ŷ − c_b)² / 2(T·Δ)²)`, with T = 4 bin spacings; the loss is KL(p_T ‖ p_S). The authors' description: it "regularizes the student toward the teacher's smoother degradation trajectory".

### Experimental protocol

| Item | As stated |
|---|---|
| Data | C-MAPSS FD001–FD004; IEEE PHM 2012 bearings (nine extracted features as nodes) |
| Sensors | 14: 2, 3, 4, 7, 8, 9, 11, 12, 13, 14, 15, 17, 20, 21. Operating settings are not inputs |
| Window, stride, cap | 30, 1, **125**; target divided by 125; RMSE reported on the capped-cycle scale |
| Normalisation | "all normalization statistics are computed from the training split". **Per-operating-condition normalisation is not mentioned** |
| Validation | **20% of training engines, split by engine**; redrawn per seed |
| Test | official test units, "used only for final evaluation" |
| Optimiser | Adam, learning rate 1e-3, weight decay 1e-4, batch 64; at most 200 epochs (teacher) and 150 (student); early stopping on validation RMSE, patience 20 |
| Seeds | five; "the seed controls parameter initialization, data-loader ordering, and train/validation unit split. The same splits and seeds are used for all baselines and ablations" |
| Tuning | loss weights by grid search on validation. Baselines "adapted from prior work" tuned on validation over layers {2, 3, 4}, hidden {64, 128, 256}, dropout {0, 0.1, 0.2}, learning rate {1e-4, 5e-4, 1e-3} |
| Statistics | 95% paired bootstrap intervals **over test units**; Wilcoxon signed-rank on paired per-unit errors; Holm correction |
| Hardware | Raspberry Pi 4B (CPU only) and Jetson Nano; batch 1 after warm-up; latency includes normalisation and dynamic-graph construction; energy = integrated active power minus idle |

### Results

**Table 4, RMSE (mean ± sd over five seeds) and Raspberry Pi latency.**

| Model | FD001 | FD002 | FD003 | FD004 | ms |
|---|---|---|---|---|---|
| LSTM | 15.72 ± 0.18 | 24.36 ± 0.27 | 16.01 ± 0.21 | 28.54 ± 0.34 | 22.6 |
| 1D-CNN | 14.64 ± 0.16 | 22.72 ± 0.25 | 15.23 ± 0.18 | 26.86 ± 0.31 | 18.4 |
| TCN | 13.83 ± 0.13 | 20.86 ± 0.22 | 14.08 ± 0.16 | 23.72 ± 0.27 | 31.7 |
| Temporal Transformer | 13.42 ± 0.12 | 19.64 ± 0.18 | 13.74 ± 0.14 | 22.96 ± 0.24 | 96.2 |
| STGCN | 12.72 ± 0.10 | 18.61 ± 0.17 | 12.91 ± 0.13 | 21.44 ± 0.21 | 141.8 |
| GCAN | 12.39 ± 0.09 | 17.92 ± 0.15 | 12.57 ± 0.11 | 20.91 ± 0.20 | 166.9 |
| Teacher | 11.78 ± 0.07 | 16.82 ± 0.12 | 11.97 ± 0.08 | 19.62 ± 0.16 | 236.4 |
| Student alone | 13.31 ± 0.12 | 19.07 ± 0.18 | 13.43 ± 0.15 | 22.12 ± 0.23 | 7.8 |
| Output-only KD | 12.82 ± 0.10 | 18.29 ± 0.16 | 12.94 ± 0.12 | 21.23 ± 0.20 | 7.9 |
| LiteGKD | 12.14 ± 0.08 | 17.26 ± 0.13 | 12.36 ± 0.09 | 20.02 ± 0.17 | 7.8 |

**Table 5, MAE.** Teacher 9.19 / 13.12 / 9.34 / 15.30; student alone 10.38 / 14.87 / 10.48 / 17.25; output-only 10.00 / 14.27 / 10.09 / 16.56; LiteGKD 9.47 / 13.46 / 9.64 / 15.62.

**Table 6, NASA score.** Teacher 185 / 1368 / 231 / 1734; student alone 271 / 1966 / 328 / 2584; output-only 244 / 1742 / 303 / 2247; LiteGKD 202 / 1495 / 255 / 1881.

**Table 7.** LiteGKD against student alone: RMSE reduction 1.53 [1.39, 1.68], p < 0.001. Against output-only KD: 0.87 [0.75, 0.99], p = 0.002.

**Table 10, ablation (FD001; FD004; mean change).** Without relation loss 12.83; 21.04 (+0.85). Without feature loss 12.49; 20.43 (+0.38). Without response loss 12.37; 20.28 (+0.25). Without prior graph +0.70; without dynamic graph +0.51; GRU-free temporal convolution replaced +0.61.

**Controls.**
- *Teacher quality* (FD001; FD004): full teacher 12.14; 20.02 — medium 12.42; 20.48 — small 12.87; 21.25 — under-trained 12.74; 21.08.
- *Relation targets mixed with uniform noise*: clean 12.14; 20.02 — 50% noise 12.66; 20.93 — **100% noise 13.22; 21.88**.
- *Prior-graph corruption*, 60% mixed: 13.58; 22.46.

**Table 11, Raspberry Pi 4B.** Teacher 9.64M, 38.5 MB, 236.4 ms, 2134 mJ. LiteGKD 0.41M, 1.62 MB, 7.8 ms, 49.7 mJ.

**PHM 2012 (normalised lifetime).** Teacher 0.081; student alone 0.109; output-only 0.096; LiteGKD 0.087.

### What the authors conclude

Compression makes edge inference possible; output-level distillation "alone does not preserve enough of the teacher's relational evidence"; the relation loss is "the decisive ingredient"; the method needs a good teacher.

### Critical assessment

1. **The FD002 and FD004 numbers are far outside the range obtained elsewhere with per-condition handling.** An LSTM at 24.36 and 28.54, a temporal Transformer at 19.64 and 22.96, and the paper's own teacher at 16.82 and 19.62 compare with 13–16 in papers that normalise per operating regime (reviews 1.1, 3.5) and with the 4–7 RMSE penalty that Gupta's audit measures for a single set of statistics (review 3.1). The paper computes statistics "from the training split" and feeds neither operating settings nor regime labels. The largest distillation gains are on exactly these two subsets. A plausible reading: the dynamic correlation graph and the teacher's relation targets partly make up for the missing regime normalisation — the six regimes change which sensors co-vary — which is a different effect from distillation helping a well-posed problem.
2. **The MAE table is a constant multiple of the RMSE table.** In all 40 cells of Tables 4 and 5 (ten models, four subsets) MAE divided by RMSE lies between 0.7796 and 0.7803 — that is, 0.780 up to rounding. The ratio of mean absolute error to root-mean-square error depends on the shape of the error distribution and differs between models and subsets in every other paper that reports both (in A-DDF, review 1.3, it runs from 0.73 to 0.84 within one table). Ten different architectures on four datasets producing the same ratio to three digits is not what measured results look like. The PHM 2012 table shows the same ratio (0.77–0.79). Whatever the explanation, the MAE numbers add no independent information, and this is a reason for caution about the rest.
3. **The results are otherwise unusually regular.** Every method ranks identically on all four subsets, on RMSE, MAE and score, and on each of the 11 bearings. Standard deviations are about 1% of the mean in every cell and decline smoothly with the mean (0.18 for the worst model on FD001, 0.07 for the best). Other multi-seed C-MAPSS results show 0.2–0.7 with no such ordering (synthesis §5). The seed here also redraws the validation engines, which normally increases spread.
4. **The significance tests use the wrong unit for the claim.** Bootstrap and Wilcoxon are over test engines. That asks whether these particular trained networks differ on these engines; it does not account for the variation between training runs, which is what a claim about a training method needs. With five seeds the seed-level comparison was available.
5. **Whether the student-alone arm was tuned is unclear.** The search grid is described for baselines "adapted from prior work"; the loss weights of the proposed method were grid-searched on validation; nothing says the student's own learning rate, dropout or width were searched when trained alone.
6. **The noise control is the paper's best piece of evidence, and it cuts both ways.** Replacing the teacher's relation targets with uniform noise gives 13.22 on FD001 — the student-alone level (13.31) — while keeping the feature and response terms. Three numbers on FD001 should be read together: student alone 13.31; feature and response terms without any relation loss 12.83; all three terms with pure-noise relation targets 13.22. So the feature and response terms are worth about 0.5, a relation loss fed with noise *costs* about 0.4 (it is not a harmless regulariser), and a relation loss fed with the teacher's attention gains a further 0.7 (12.83 → 12.14). The relation term's benefit therefore depends on the content of the teacher's targets, which is what a transfer claim requires. This is the only experiment in the RUL distillation literature that tests content against form.
7. **"Output-only KD" here is not scalar matching.** It is the binned-response loss, which gains 0.49 / 0.78 / 0.49 / 0.89. It is a different object from the blended-label loss of reviews 1.1 and 1.2.
8. **Scale.** "Lightweight" means 0.41M parameters, 20–45 times the students of KDnet-RUL and A-DDF, with a 9.64M-parameter teacher for a 14-channel, 30-step input. Relative sizes and absolute errors are not comparable with the rest of the field.
9. **No code.** With points 2 and 3, the numbers are to be treated as reported, not verified.
10. **Protocol elements that are right and rare:** target scaled by the cap; engine-level validation split redrawn per seed; statistics from the training split; a seed defined as controlling initialisation, data order and split; test set used once; latency measured end to end including graph construction; energy measured; a teacher-quality sweep; a noise-corrupted-target control.

### What it means for our study

- **The binned-response loss is the one output-level distillation in the RUL literature that is not label blending**, and it is fully specified: 50 bins on the scaled target, Gaussian kernel of width four bins, KL divergence. It turns two scalars into two overlapping distributions, so its gradient depends on the distance between teacher and student in a saturating way and gives the student a "soft" target around the teacher's value. It belongs in our list of output-level variants that hypothesis H5's identity does not cover.
- **The noise-corrupted-target control is the design to copy** for any feature or relation method we test: replace the teacher's signal by noise of the same form and check that the gain disappears. It distinguishes "the teacher's information helps" from "an auxiliary loss regularises".
- **Its protocol checklist is the closest published match to ours** and can be cited as precedent for each item, independently of whether its numbers are reliable.
- **Its FD002/FD004 levels are a warning.** If our per-condition-normalised baselines land at 13–16 there, the comparison with this paper's 17–22 is a comparison of preprocessing. Any claim about multi-condition subsets has to state the normalisation in the same sentence.
- **Unit of analysis.** We test differences across seeds (paired by seed and split), and may add per-engine analyses as descriptive detail, not the other way round.
- **Reason to release code and per-seed results:** points 2 and 3 are the kind of doubt that only released per-run outputs can settle.

---

## 1.5 Decentralised peer-to-peer distillation for RUL (Pisa thesis, chapter 5)

Molo. "Leveraging Knowledge Distillation in Decentralized Learning." PhD thesis, University of Pisa, 2026. Chapter 5, "Decentralized knowledge distillation for regression tasks", and chapter 6 (conclusion and future work).

**Read:** chapter 5 and chapter 6 in full, in two passes. Chapters 1–4 (background; a teacher–student system for smart-camera vehicle detection; divergence measures and network topology for decentralised distillation in classification) were not read. **PDF:** `past-papers/1.5_Molo2026_thesis_KD-decentralised.pdf`. The COMPSAC 2026 paper by Molo, Vadicamo and Carlini on the same experiments is paywalled; this chapter is its long form.

### What the chapter sets out to do

The thesis studies distillation as a way for devices to learn from each other without a server and without sharing data. Chapters 2–4 do this for classification. Chapter 5 asks whether the same peer-to-peer scheme works when the output is a continuous value, and uses RUL prediction on C-MAPSS as the test case. The author is explicit that RUL is "an experimental testbed", not the application focus. **This is not model compression**: every client has the same architecture, and nobody is a larger teacher.

### Method in detail

**Setting.** K clients, each with a private dataset, connected by a communication graph (here fully connected). All clients run the same network.

**Procedure.**
1. Round 0: every client trains its model on its own data only.
2. Rounds 1–5: each client receives the current models of its neighbours, and fine-tunes its own model (continuing from the previous round, not from scratch) on its own data with the loss `L = α·MSE(ŷ_k, y) + (1 − α)·L_KD`, α = 0.5.
3. Three forms of `L_KD`, all squared errors between a client's output and its neighbours' outputs on the client's own inputs:
   - *pairwise*: the sum over neighbours of `MSE(ŷ_k, ŷ_j)`;
   - *holistic*: `MSE(ŷ_k, mean_j ŷ_j)` — match the average of the neighbours;
   - *weighted*: `MSE(ŷ_k, Σ_j γ_kj·ŷ_j)` with `γ_kj ∝ 1/L_kj`, where `L_kj` is neighbour j's loss on client k's local data, normalised to sum to one. Neighbours whose models fit the client's data better count more.

**Model input.** The formulation in §5.1.1 is autoregressive: the model predicts the target at step n from "past target measurements y_{n−τ:n−1}" together with the sensor inputs x_{n−τ:n}. Taken literally, the network is given the true RUL of the preceding τ cycles as an input. Whether the implementation does this is not confirmed elsewhere in the chapter.

**Network.** Two LSTM layers with 32 and 64 hidden units, two fully connected layers of 16 units with ReLU, a linear output. About 132 KB as stored.

### Experimental protocol

| Item | As stated |
|---|---|
| Data | C-MAPSS FD001–FD004. Each training subset is split among clients: FD001 and FD003 into two clients of 50 engines; FD002 into four of 65; FD004 into three of about 83. Eleven clients in total; the communication-cost calculation treats all eleven as mutually connected |
| Sensors | 14 (1, 5, 6, 10, 16, 18, 19 removed) |
| Normalisation | min–max per sensor, with minimum and maximum "computed over the training data". No per-condition normalisation |
| Window; cap | 30; **125** |
| Optimiser | Adam, learning rate 1e-3, batch 128, 130 epochs per model |
| Rounds | 5 distillation rounds; federated averaging baseline with 130 rounds of 2 local steps |
| Evaluation | "local": on the client's own data distribution; "generalised" ("merge"): on the union of all clients' data. Which engines form these evaluation sets (official test set or held-out training engines) is not stated |
| Selection | "Results are shown at the iteration yielding the minimum RMSE for each configuration" |
| Runs | one; the "± std" in the aggregate table is across clients |

### Results

**Table 5.3, mean ± standard deviation across the eleven clients.**

| Mode | Local RMSE | Merged RMSE | Local gain | Merged gain |
|---|---|---|---|---|
| Supervised, each client alone | 33.5 ± 11.2 | 58.1 ± 14.3 | — | — |
| Federated averaging | 45.2 ± 12.5 | 49.8 ± 10.9 | −34.9% | +14.2% |
| Pairwise distillation | 36.0 ± 11.0 | 49.2 ± 12.1 | −7.5% | +15.3% |
| Holistic distillation | 34.8 ± 10.8 | 57.2 ± 13.7 | −3.9% | +1.6% |
| Weighted distillation | 31.8 ± 9.5 | 57.5 ± 12.4 | +5.1% | +1.0% |

**Table 5.2, per client (local RMSE; a selection).** Client 1: supervised 21.98; pairwise 20.70; holistic 25.00; weighted 20.40; federated 41.79. Client 4: supervised 44.10; pairwise 45.37; holistic 54.48; weighted 61.79. Client 5: supervised 55.11; weighted 29.62. Client 7: supervised 19.98; pairwise 31.95; weighted 18.54; federated 72.88. Individual changes range from −74% to +46%. The best iteration is 1 in several rows and 5 in others.

**Communication.** With 11 clients and a 132 KB model: 5 rounds × 14.2 MB ≈ 71 MB for the decentralised scheme against 130 rounds × 2.84 MB ≈ 369 MB for federated averaging.

### What the author concludes

Decentralised distillation is "a viable and communication-efficient alternative to federated learning" for regression. Pairwise distillation improves generalisation across clients; weighted distillation gives the best and most stable local accuracy; holistic averaging "can dilute client-specific information".

### Critical assessment

1. **The absolute errors are three to five times those of any standard C-MAPSS result.** Local RMSE of 19–62 and merged RMSE of 36–97 with a cap of 125 compare with 12–17 elsewhere. A constant prediction at the cap's midpoint would score in the low 40s. Clients are trained on 50–83 engines with one set of min–max statistics; the merged evaluation mixes single- and six-regime subsets without per-condition normalisation, so a client trained on FD001 is tested on FD002/FD004 data it has never seen in any normalised form. The numbers describe that mismatch more than they describe distillation.
2. **The "best iteration" is chosen on the reported metric.** Each row reports the round with minimum RMSE. With five rounds per method and per client, taking the minimum biases every distillation row downward relative to the supervised row, which has a single value. Several "gains" are of the size this selection would produce.
3. **A single run with very large effects in both directions.** Changes of −74% and +46% for individual clients, with no repetition, say that run-to-run variation is probably of the same order as the reported aggregate gains (+5.1% local, +15.3% merged).
4. **The aggregate "± std" is across clients, not runs**, so it measures heterogeneity between clients (which is by design large) and cannot be used to judge any difference between methods.
5. **Possible label leakage in the input.** If the past true RUL values are indeed inputs (as the formulation says), the task is next-step extrapolation of a known linear target and has no bearing on RUL prediction. If they are not, the formulation is misdescribed. Either way the chapter cannot be used as an RUL benchmark.
6. **All three losses are scalar output matching** and so fall under the blended-label identity: holistic distillation at α = 0.5 trains the client on the midpoint between its label and the peers' mean prediction. The weighted variant gives the most weight to the neighbour that already fits the client's labels best, which moves the blended target back toward the label — and it is the variant with the smallest (and only positive) local change. The pattern is what the identity predicts.
7. **The evaluation split is not described.**
8. **What is of value.** The clear separation between "local" and "merged" evaluation; the observation that averaging model *weights* (federated averaging) damages local accuracy under heterogeneity far more than exchanging *predictions* does; and the communication-cost accounting.

### What it means for our study

- **It is outside our question and should be cited as such.** It is the only work on RUL that uses distillation between equal peers, and a reader searching for "distillation + C-MAPSS" will find it. Our paper should say in one sentence that it addresses collaboration under data separation, not compression, and that its accuracy levels are not comparable.
- **It is one more instance of mutual (teacher-free) distillation applied to RUL**, alongside deep mutual learning in CAKD's table (review 1.2). Here the peers have *different data*, so they do carry information the client lacks; in our teacher-free control the peers have the same data. The contrast is useful for explaining what a control can and cannot show: gains from peers with other data are transfer; gains from peers with the same data are regularisation.
- **Its heterogeneity result suggests a factor for the boundary analysis:** output matching helped most on the merged evaluation, i.e. when the "teacher" had seen operating regimes the student had not. That is the privileged-teacher design of our data-fraction experiment in another form.
- **A caution about selection:** reporting the best round, the best epoch or the best of several configurations per row is the most common source of inflated gains in the papers reviewed here (see also reviews 1.11, 2.6, 3.2).

---

## 1.6 Distillation and quantisation-aware training for RUL on an ESP32-S3 — five seeds, a scratch-trained twin, and a null

Kurnianingsih, Aji, Hendrawati, Susanto, Widyowati, Yusuf, Riyadi, Purwitasari, Munawaroh, Sukardiman. "Knowledge Distillation and Quantization-Aware Compression for Remaining Useful Life Prediction on Resource-Constrained IoT Devices." Engineering, Technology & Applied Science Research 16(4):37784–37792, 2026. Open access.

**Read:** whole paper (9 pages), all five tables and the three figures' captions. **PDF:** `past-papers/1.6_Kurnianingsih2026_KD-QAT-ESP32.pdf`. **Code:** none stated.

### What the paper sets out to do

Three aims: to compare model families for RUL under one training protocol; to find out which distillation mechanisms carry over from classification to scalar regression, "documenting the cancellation identity explicitly"; and to push a compressed model all the way onto a microcontroller and measure it there. It is the closest published study to ours in intent: it asks, with seeds and a matched twin, whether distillation helps an RUL student.

### Method in detail

**Models.**

| Model | Description | Parameters |
|---|---|---|
| Teacher: TTSNet | linear projection to width 96, then three parallel branches — a temporal convolutional network, a Transformer encoder (1 layer, 3 heads, feed-forward 48), a self-attention branch — mean-pooled, concatenated, three-layer head; dropout 0.2; chosen by a hyperparameter search | 147,617 |
| Student: StudentTTSNet | same three-branch topology at width 48; depthwise-separable convolutions; single-head Transformer; 2-head self-attention; head 144 → 48 → 24 → 1 | 32,905 |
| Baselines | GRU (2 layers × 64); Transformer encoder (1 layer, 4 heads, feed-forward 128); CNN-LSTM with CBAM attention; MLP; a compact TCN | 50,945; 67,969; 91,157; 3,585; 25,985 |

The student keeps the teacher's topology on purpose, "isolating KD from architectural changes".

**Distillation loss.** `L = α·L_hard + (1 − α)·L_soft` (α is the weight on the label).

**Temperature cancellation.** For squared error, dividing both outputs by a temperature τ and multiplying the loss by τ² returns the original loss: `τ²·MSE(ŷ_S/τ, ŷ_T/τ) = MSE(ŷ_S, ŷ_T)`. Temperature does nothing for a scalar regression output.

**Variants tested on the same student.**

| Label | Loss |
|---|---|
| V0 | the classification recipe copied over: τ = 4, α = 0.3 (weight 0.7 on the teacher) |
| V0′ | τ = 4, α = 0.5 — a control that differs from V1 only in the temperature |
| V1 | plain MSE to the teacher, α = 0.5 |
| V2 | feature-based |
| V3 | Huber loss to the teacher (δ = 10) |
| V4 | normalised-output matching |
| V5 | attention transfer |
| V6 | combined: Huber + feature + label |

Schedule: distillation for up to 150 epochs, then up to 50 epochs of fine-tuning on the label loss alone.

**Quantisation.** INT8 quantisation-aware training (fake-quantisation modules, straight-through estimator), a fresh student per seed, 100 epochs; post-training static quantisation as a comparison.

**Deployment.** PyTorch → Keras by manual weight transfer → TensorFlow Lite; 1-D convolutions reshaped to 2-D for TensorFlow Lite Micro.

### Experimental protocol

| Item | As stated |
|---|---|
| Data | C-MAPSS **FD001 only**; 14 sensors; cap 125 |
| Preprocessing | z-score; windows of 30; exponential smoothing (α = 0.3); min–max scaling |
| Training windows | 14,241 (about 80% of the 17,731 windows of length 30, so a hold-out exists; how it was drawn is not stated) |
| Training | Adam, batch 64, learning rate 5 × 10⁻ⁿ (exponent lost in the source), early stopping with patience 30 |
| Seeds | **five: 42, 123, 456, 789, 1024**; mean ± standard deviation for every row |
| Statistics | bootstrap 95% intervals on differences; Cohen's d in the ablation |
| Hardware | ESP32-S3 DevKitC (240 MHz, 512 KB SRAM, 8 MB PSRAM); esp-tflite-micro 1.3.5; latency averaged over 100 × 10 runs |

### Results

**Table I — model families under one protocol (FD001, five seeds).**

| Model | RMSE | Parameters |
|---|---|---|
| GRU | 14.26 ± 0.61 | 50,945 |
| Transformer | 14.73 ± 0.46 | 67,969 |
| TTSNet (the teacher) | 15.41 ± 0.32 | 147,617 |
| CNN-LSTM-CBAM | 16.13 ± 0.32 | 91,157 |
| MLP | 18.56 ± 0.38 | 3,585 |

**Table II — distillation variants on the 32,905-parameter student (five seeds).**

| Variant | RMSE |
|---|---|
| Student alone | 15.78 ± 0.41 |
| V0 (τ = 4, α = 0.3) | 16.20 ± 0.41 |
| V0′ (τ = 4, α = 0.5) | 15.96 ± 0.19 |
| V1 plain MSE | 15.96 ± 0.19 |
| V2 feature-based | 15.91 ± 0.12 |
| V3 Huber | 15.82 ± 0.32 |
| V4 normalised output | 15.77 ± 0.19 |
| V5 attention transfer | 15.96 ± 0.22 |
| V6 combined | 15.61 ± 0.27 |

V0′ equals V1 to two decimals, confirming the cancellation experimentally. "All bootstrap 95% CIs include zero."

**Table III — compression.** Student INT8 with quantisation-aware training 15.87 ± 0.39 (35 KB in PyTorch; 70.9 KB as deployed); post-training quantisation fails (33.91).

**Table IV — on the ESP32-S3.**

| | Student INT8 | Student FP32 | GRU |
|---|---|---|---|
| Model file | 70.9 KB | 146.4 KB | 380.3 KB |
| Total memory | 163.2 KB | 450.5 KB | 511.6 KB |
| Latency | 83.9 ms | 56.8 ms | 423.7 ms |
| Correct outputs | yes | yes | **no** |

INT8 is 48% slower than float because the vendor's optimised INT8 kernels were faulty and reference kernels had to be used. The GRU could not be made to give correct outputs: the work-around pushes the unrolled 30-step network past the interpreter's limit of 1,024 tensors.

**Table V — branch ablation of the student.** Removing the Transformer branch costs 1.10 RMSE (d = 3.26); removing the TCN branch *improves* by 0.11.

**Second dataset.** A seven-sensor plant-extraction dataset with author-defined failure thresholds: distilled student 1.924 ± 0.132 against teacher 1.988 ± 0.101.

### What the authors conclude

"KD provides at best a marginal benefit over the from-scratch training for RUL regression, with no variant achieving statistically meaningful improvement." A scalar teacher output "carries no relational information beyond the prediction itself. The student can obtain equivalent supervision directly from the ground-truth label." "The one clear benefit of KD is variance reduction." "Future studies should always compare against a scratch-trained student of identical architecture and verify that KD yields statistically significant improvement." And on deployment: "desktop accuracy rankings do not necessarily hold on embedded runtimes."

### Critical assessment

1. **The experiment tests distillation where there is nothing to distil.** The teacher (15.41 ± 0.32) and the student alone (15.78 ± 0.41) differ by 0.37 RMSE — less than one standard deviation of either. A perfect transfer could gain at most 0.37; the best variant gains 0.17. A null is the only outcome this design allows. It says nothing about a pair with a real gap.
2. **The teacher is not the best model in the paper.** A GRU with a third of its parameters is better by 1.15 RMSE (14.26 against 15.41), and a plain Transformer by 0.68. The teacher was chosen for its topology, so that the student could be a scaled copy, and then both lose to the simplest recurrent baseline. The authors say so themselves: the three-branch model is over-parametrised for 14k windows.
3. **Five seeds give wide intervals.** With standard deviations of 0.2–0.4, a difference of about 0.5 is the smallest that five unpaired seeds could detect reliably. The stated conclusion — "no variant achieves a statistically meaningful improvement" — is correct and is a statement of low power as much as of no effect. No equivalence margin is set, so "no difference" is not established either.
4. **"KD reduces variance" rests on one comparison among eight.** V2's standard deviation is 0.12 against 0.41 for the student alone. With five seeds each, a ratio of variances of about 12 is at the edge of significance for a single pre-planned test, and it is the most extreme of eight variants (others: 0.19–0.41). It is a hypothesis worth carrying, not a finding.
5. **The training budgets may not be equal.** Distilled students get up to 150 epochs of distillation plus up to 50 of label-only fine-tuning. The epoch limit for the student alone is not given. If anything this favours distillation, which makes the null more convincing.
6. **How the validation data were separated is not stated,** and early stopping depends on it. If the 80/20 hold-out is by window (review 3.4), stopping is steered by near-copies of training windows — for every arm alike.
7. **The preprocessing is unusual:** inputs are z-scored, exponentially smoothed and then min–max scaled. Smoothing the inputs removes noise the model would otherwise have to average out and may reduce the room for any regulariser to help.
8. **Small inconsistencies.** The ablation's "full model" row is 15.61 ± 0.35 while the corresponding rows elsewhere are 15.78 ± 0.41 (student alone) and 15.61 ± 0.27 (V6); which training produced the ablation models is not said. The student's size reduction is given as 77.7% and 75.6% in different places (parameters against file size).
9. **FD001 only;** the authors list FD002–FD004 as future work.
10. **What is exemplary.**
    - A scratch-trained twin of identical architecture for every distilled result.
    - Listed seeds; mean ± standard deviation in every table; intervals on differences.
    - A negative control (V0) and a matched control (V0′) for the temperature claim.
    - Measurement on the device, with failures reported: an inaccurate INT8 kernel, a recurrent model that could not be deployed, post-training quantisation that collapses.
    - A plain statement of a null result against the direction of the literature.

### What it means for our study

- **This is the closest prior work and its limitation defines our contribution.** It asks our question on one subset, with one teacher–student pair whose gap is 0.37, five seeds and no equivalence margin. We ask it on four subsets, with pairs whose gap is first verified (gate G3), ten paired seeds with a pre-set margin, a tuned baseline, teacher-free arms, and a size sweep. Its Table II is a row in our comparison of published results, marked "no-gap pair".
- **It independently states two of our premises:** temperature is inert for a scalar output, and a scalar teacher output is "equivalent supervision" to the label. We cite it for both alongside the blended-label identity (the derivation in our problem statement and Theorem 4.1 of review 8.2).
- **Its recommended practice is our protocol,** and we add what it lacks: a check that the teacher is clearly better than the student alone; pairing by seed; an equivalence test so that a null can be asserted; and the regularisation sweep that tells a reader *why* a gain appears or does not.
- **Variance reduction becomes a pre-specified secondary outcome.** We report the across-seed standard deviation of every arm with an interval (with ten seeds), and include the plain comparator for variance reduction — an ensemble or weight-average of students.
- **Budget parity in two-phase schedules.** Their distilled arms had a distillation phase and a label-only fine-tuning phase. Our equal-steps rule (reviews 7.2, 6.4) gives the student alone the same total updates, and the "teacher term off for the final phase" control (review 6.2) is the same schedule they used.
- **A warning about choosing a teacher by topology.** Their teacher lost to a GRU. In our study teachers are chosen by validation accuracy within each family, and the family sweep precedes the distillation grid.
- **Deployment facts we rely on** (with reviews 2.3 and 2.7): 57–84 ms for a 33k-parameter attention model on an ESP32-S3; INT8 can be slower than float; recurrent students may not run on TensorFlow Lite Micro at all; post-training quantisation can destroy a small regressor (33.91) where quantisation-aware training costs 0.26. Any deployment claim of ours needs a measurement on a device and a convolutional or dense student.
- **Quantisation-aware training is the natural alternative to distillation in our RQ4 table:** on this pair it costs 0.26 RMSE for a fourfold smaller model, which is about as much as distillation gained.

---

## 1.7 Reinforced multi-teacher distillation — the third paper of the KDnet-RUL group, and a third set of numbers for the same baselines

Xu, Wu, Wu, Mao, Li, Chen. "Reinforced Knowledge Distillation for Time Series Regression." IEEE Transactions on Artificial Intelligence 5(6):3184–3194, June 2024. DOI 10.1109/TAI.2023.3341854.

**Read:** whole paper (10 pages), all four tables, Algorithms 1–2, and the captions and discussion of Figures 1–6 (the ablation and the sensitivity to the number of teachers exist only as bar charts). **PDF:** `past-papers/1.7_Xu2024_Reinforced-KD.pdf`. **Code:** public (github.com/xuqing88/RL-KD-for-time-series-regression).

### What the paper sets out to do

With several teachers available, averaging their outputs or weighting them by a fixed rule ignores that a teacher can be good on some samples and poor on others. The paper wants (a) teachers that differ from each other and (b) a rule that picks which teachers to use for each mini-batch.

It matters to us for a second reason. It uses the **same LSTM teacher architecture and the same 8,949-parameter CNN student** as KDnet-RUL (review 1.1) and CAKD (review 1.2), on the same four subsets with the same preprocessing. It therefore supplies a third set of numbers for baselines that should be identical across the three papers.

### Method in detail

**1. Negatively correlated teachers.** A pool of LSTM teachers is initialised with different seeds and trained *together*. Teacher i minimises

`L_i = (ŷ_i − y)² + λ·(ŷ_i − ȳ)·Σ_{j≠i}(ŷ_j − ȳ)`, λ = 0.5,

where ȳ is the pool's mean prediction. The second term pushes each teacher's error to be negatively correlated with the others'. The text says the pool has M = 20 teachers; the Q-network's layer table is computed for M = 10.

**2. Teacher selection by reinforcement learning.** For each mini-batch, a dueling double deep Q-network selects K teachers, one per step.
- *State:* the stacked intermediate feature maps of all teachers for the batch (batch × feature dimension × M), with teachers already chosen zeroed out.
- *Action:* which remaining teacher to add.
- *Reward:* `r = clip(tanh(4·(P − P′)/P), −1, 1)`, the relative improvement in the student's RMSE **on a random batch from the validation set** after one optimisation step with the selected teachers.
- *Q-network:* three convolutional layers, then separate value and advantage streams; discount 0.9; target network updated by a moving average (0.999); replay buffer; Huber loss; batch 32; learning rate 1e-4.
- K = 3 on FD001/FD003 and K = 5 on FD002/FD004.

**3. Distillation loss.** `L = λ1·L_hard + λ2·L_soft + λ3·L_PKT`, the three weights summing to one at every step, with the PKT weight decreasing and the other two increasing over training.
- `L_soft`: squared difference between the student's output and the **average output of the selected teachers**.
- `L_PKT`: probabilistic knowledge transfer (review 7.4) between the student's features and the averaged features of the selected teachers.
- The stated reason for the schedule: early in training "the feature maps of the selected teachers could provide more information than a scalar, like soft label and ground truth".

### Experimental protocol

| Item | As stated |
|---|---|
| Data | C-MAPSS FD001–FD004; a second task, indoor localisation from WiFi signal strength (two sites) |
| Preprocessing | "the same data preprocessing method … as [CAKD]" |
| Split | training engines divided **9 : 1 by trajectory** into training and validation (for example 90 and 10 engines on FD001) |
| Networks | teacher: five LSTM layers of 32 units and a two-layer regressor; student: three parallel dilated-convolution branches and a two-layer regressor — the pair of reviews 1.1 and 1.2 |
| Training | teachers: Adam, 1e-3, batch 64; student: Adam, 1e-3 with step decay |
| Single-teacher baselines | distilled from "the teacher with best performance on the validation set" in the pool |
| Runs, variance | **not stated; every figure is a single number** |
| Teacher accuracy | **not reported**, for individual teachers or for the pool |

### Results

**Table III (RMSE on FD001 / FD002 / FD003 / FD004; last two columns are localisation error in metres).**

| Scenario | Method | RMSE | Lab | Office |
|---|---|---|---|---|
| No teacher | Student only | 14.64 / 16.15 / 15.34 / 17.38 | 1.78 | 2.12 |
| Single teacher | Standard KD | 13.82 / 15.59 / 14.16 / 16.86 | 1.76 | 1.95 |
| | Attention transfer | 13.91 / 15.38 / 14.75 / 17.02 | 1.70 | 2.01 |
| | RKD (distance + angle) | 13.67 / 15.18 / 14.04 / 16.55 | 1.73 | 2.02 |
| | PKT | 13.57 / 14.41 / 13.17 / 15.94 | 1.66 | 1.92 |
| | KDnet-RUL | 13.68 / 14.47 / 12.95 / 15.96 | 1.51 | 1.83 |
| | CAKD | 13.41 / 14.23 / 12.95 / 15.85 | 1.53 | 1.79 |
| Multiple teachers | one teacher at random | 14.15 / 15.41 / 14.09 / 16.89 | 1.58 | 1.85 |
| | weighted average (by validation accuracy) | 13.76 / 15.56 / 13.94 / 16.60 | 1.60 | 1.89 |
| | **uniform average** | 13.60 / 15.27 / 14.12 / 16.42 | 1.58 | 1.87 |
| RL selection | independent teachers | 13.55 / 15.10 / 13.72 / 16.53 | 1.50 | 1.78 |
| | snapshot teachers | 13.71 / 15.03 / 13.87 / 16.41 | 1.52 | 1.84 |
| | **negatively correlated teachers (proposed)** | **13.07 / 14.22 / 12.82 / 15.71** | 1.47 | 1.76 |

**Ablation (Fig. 5, bars only).** RL selection with feature transfer beats RL selection with the output loss. The authors: "not surprising … since the soft label in the regression task is just a scalar … The knowledge provided by a scalar is very limited."

**Number of teachers (Fig. 6).** Best at K = 3 (FD001, FD003) or K = 5 (FD002, FD004); more teachers make the student worse.

**Depth of the Q-network's encoder (Table IV).** One layer: 14.21 / 15.96 / 14.87 / 17.02. Three, five or seven layers: within 0.05 of each other (13.04–13.07 on FD001).

### What the authors conclude

Negatively correlated teachers "are more comprehensive and suitable for multi-teacher KD"; reinforcement-learned selection "significantly and also consistently outperforms" other distillation methods, by 5% in RMSE over single-teacher methods and 7% over multi-teacher ones.

### Critical assessment

1. **The same student, trained alone, now has three published scores.**

   | Source | FD001 | FD002 | FD003 | FD004 |
   |---|---|---|---|---|
   | KDnet-RUL (2021) | 15.40 | 17.03 | 15.68 | 17.08 |
   | CAKD (2021) | 15.65 | 15.88 | 15.97 | 17.39 |
   | This paper (2024) | 14.64 | 16.15 | 15.34 | 17.38 |

   The range is 1.01 on FD001 and 1.15 on FD002. The whole advantage of the proposed method over CAKD is 0.34 / 0.01 / 0.13 / 0.14. The baseline moves three times as much between papers as the method improves within one.

2. **Standard output distillation gains 0.82 on FD001 here, against 0.07 in KDnet-RUL and 0.21 in CAKD,** for the same pair. Standard KD at 13.82 is within 0.14 of the *full* KDnet-RUL method (13.68). Since output matching is a blended label, whatever produces a change of 0.82 between papers lies in the training set-up.

3. **The comparison rows mix re-runs with copied numbers, unmarked.**
   - The KDnet-RUL row (13.68 / 14.47 / 12.95 / 15.96) and the CAKD row (13.41 / 14.23 / 12.95 / 15.85) are digit-for-digit the headline figures of those papers, including their scores. They were obtained against student-alone baselines of 15.40 and 15.65, not this paper's 14.64.
   - The PKT row (13.57 / 14.41 / 13.17 / 15.94) equals CAKD's PKT row to two decimals on all four subsets.
   - The attention-transfer and RKD rows do *not* match CAKD's: attention transfer was 13.48 / 14.43 / 13.23 / 16.03 there and is 13.91 / 15.38 / 14.75 / 17.02 here (worse by 0.4–1.5); RKD was 13.63 / 14.31 / 13.19 / 16.07 and is 13.67 / 15.18 / 14.04 / 16.55.
   So attention transfer, which CAKD reported as nearly closing the gap, is here barely better than standard KD, and worse on FD003 and FD004.

4. **No runs, no variance, no teacher score.** The first author's thesis (review 1.8) contains a three-seed table for this method whose seed-42 row equals the published numbers exactly; the journal table is a single run.

5. **The validation set is used inside training.** The reward is the student's improvement on validation batches at every step, so the selection policy is fitted to the validation engines; those engines are then the basis for model selection. The proposed method sees far more of the validation data than the baselines do. With ten validation engines on FD001 this is a real channel for optimism.

6. **A badly trained selector is worse than no selector.** With a one-layer encoder the method scores 14.21 on FD001 — worse than the uniform average of teachers (13.60) and than a randomly chosen teacher (14.15). The value of "learned selection" is the difference between a tuned selector (13.07) and plain averaging (13.60): 0.53 on a single run, after tuning the selector's depth and K on reported results.

7. **Twenty teachers are trained to distil into one 9k-parameter student.** No baseline receives comparable compute: no ensemble of students, no student chosen from twenty seeds, no longer tuning of the student alone.

8. **The control the paper contains and does not discuss.** A uniform average of several teachers with an output-only loss (13.60 on FD001) is about as good as a single well-chosen teacher with feature-level PKT (13.57) and better than standard KD from the single best teacher (13.82). An average of many teachers is an ensemble; this is the ensemble effect, delivered through the output alone. Note that this arm still uses teachers: what it removes is the selection mechanism.

9. **K is chosen per subset from the reported curves,** and the pool size is inconsistent between text (20) and network table (10).

10. **Strengths.** A trajectory-level validation split, stated; public code; an explicit comparison of three ways to build a teacher pool; the candid remark about scalar soft labels.

### What it means for our study

- **The strongest single piece of evidence for our premise.** One group, one student network, one benchmark, three papers: the student-alone score spans 14.64–15.65 on FD001 and 15.88–17.03 on FD002, and the same baseline methods change by 0.4–1.5 between papers. The instability is in the primary sources. It goes into our introduction as a table.
- **Replication targets are concrete and conflicting.** Attention transfer on FD001: 13.48 (CAKD) or 13.91 (this paper). Standard KD: gains of 0.07, 0.21 or 0.82. A ten-seed replication under a stated protocol decides between them, or shows that all are within noise of each other and of the student alone.
- **The ensemble effect needs its teacher-free counterpart.** Uniform averaging of teachers recovers most of the gain with an output loss. Our design has (a) an ensemble-of-students arm and (b) an ensemble-teacher arm; the comparison between "student distilled from an ensemble of large teachers" and "student distilled from an ensemble of students of its own size" tests whether the teachers need to be large.
- **Negative correlation learning is a cheap, well-defined way to build a diverse pool** and is one arm: negatively correlated *students* as the teacher pool. Following review 6.6, the pairwise correlation of pool members' errors is reported, so that "diversity" is a number.
- **A rule for our harness:** no quantity computed on validation data may enter the training loss or any training-time decision of any arm other than early stopping and hyperparameter selection, applied identically to all arms.
- **Compute parity.** A method that trains twenty teachers is compared with a student given the same total GPU-hours (review 6.7's accounting), in addition to the per-arm configuration budget.
- **A quotable statement of our hypothesis from inside the founding group:** a scalar soft label carries "very limited" knowledge.

---

## 1.8 PhD thesis of the KDnet-RUL first author — a three-seed table that the journal paper does not have

Xu, Qing. "Deep Model Compression via Knowledge Distillation for Time-Series Data Analytics." PhD thesis, Nanyang Technological University, 2025.

**Read in full:** chapter 1 (motivation, contributions); from chapter 2 the sections on output-based knowledge (§2.2.1) and on teacher-specified and teacher-free distillation (§2.3.2); the discussion and conclusion of chapter 3 (§3.4–3.5); the whole experimental part of chapter 4 (§4.3–4.4: Tables 4.1–4.5, Figures 4.5–4.6 with their printed values); the conclusions of chapters 5 and 6; chapter 7. **Read for scope only:** the methods and experiments of chapters 3, 5 and 6, which are classification studies on activity-recognition, bearing-fault and sleep-stage data. **Not re-read:** the method section of chapter 4, which repeats the journal paper of review 1.7. **PDF:** `past-papers/1.8_Xu2025_NTU-thesis_KD-time-series.pdf`.

### What the thesis sets out to do

To make distillation work better for time-series models in two settings: teacher and student on the same data distribution (Part I), and teacher trained on one domain with the student deployed on another (Part II). Its stated diagnosis of existing work is that single-teacher methods "overly rely on teacher's outputs", so the student "may inherit these biases", and that simple averaging of several teachers loses information.

We read it expecting the long form of KDnet-RUL and CAKD, with protocol details the two papers omit. It is not that. Neither is a chapter. C-MAPSS appears only in chapter 4; KDnet-RUL and CAKD are cited as prior work and appear as comparison rows.

### Method in detail (what each chapter is)

| Chapter | Method | Task type | Data |
|---|---|---|---|
| 3 | ConDRK: the soft target for a sample is a blend of the teacher's logits for that sample and the centroid of the teacher's logits over other samples of the same class; a contrastive loss on top | classification | two activity-recognition datasets |
| 4 | AdaptKD: negatively correlated teachers and teacher selection by a dueling double Q-network — the method of review 1.7 under a new name | **regression** | **C-MAPSS**; WiFi indoor localisation |
| 5 | UNI-KD: cross-domain distillation with a feature-domain and a data-domain discriminator | classification | activity recognition (two sets), bearing faults, sleep stages |
| 6 | RCD-KD: cross-domain distillation with reinforcement-learned selection of target samples; reward built from Monte-Carlo-dropout uncertainty and teacher–student output distance | classification | the same four |

Chapter 3's regularised target is worth noting: it replaces part of the teacher's per-sample output by a class average. It is a smoothing of the teacher's signal, motivated by the teacher's per-sample outputs being unreliable. The thesis states it cannot be applied to regression because it is "formulated using logits".

### Experimental protocol (chapter 4, the only part on RUL)

Identical to review 1.7: C-MAPSS with a 9 : 1 split of training trajectories into training and validation; preprocessing "as [CAKD]"; the five-layer LSTM teacher and the three-branch dilated-CNN student of KDnet-RUL; a pool of M = 20 teachers trained together with a correlation penalty of 0.5; K = 3 selected teachers per batch on FD001/FD003 and K = 5 on FD002/FD004; Adam at 1e-3; one NVIDIA 2080 Ti. The Q-network's layer table is again computed for M = 10.

What the thesis adds to the journal paper is §4.3.5, "Discussion on Reinforcement Learning Training Stability", with one table.

### Results

**Table 4.3** is the journal paper's Table III, digit for digit (review 1.7).

**Figure 4.5 — the component ablation, with the bar values printed** (the journal figure was read as bars only). RMSE:

| | Student alone | RL selection + output loss | RL selection + feature loss (PKT) | Both (proposed) |
|---|---|---|---|---|
| FD001 | 14.6 | 13.3 | 13.3 | 13.1 |
| FD002 | 16.1 | 15.3 | 14.9 | 14.2 |
| FD003 | 15.3 | 14.2 | 14.1 | 12.8 |
| FD004 | 17.4 | 16.6 | 16.3 | 15.7 |

Scores, same order: 392 / 323 / 309 / 289; 1287 / 1062 / 937 / 902; 602 / 565 / 501 / 312; 1760 / 1507 / 1358 / 1241.

**Table 4.5 — "Stability analysis of AdaptKD under different random seeds"** (RMSE / score).

| Seed | FD001 | FD002 | FD003 | FD004 |
|---|---|---|---|---|
| 42 | 13.07 / 288.82 | 14.22 / 901.74 | 12.82 / 311.55 | 15.71 / 1241.31 |
| 99 | 13.04 / 278.36 | 14.16 / 896.70 | 12.69 / 303.65 | 15.79 / 1244.16 |
| 123 | 12.96 / 224.71 | 14.37 / 946.12 | 13.07 / 388.02 | 16.09 / 1212.72 |
| Mean (ours) | 13.02 | 14.25 | 12.86 | 15.86 |
| Sample sd (ours) | 0.06 | 0.11 | 0.19 | 0.20 |

The text: "the proposed method achieves consistent performance across different seeds on all datasets … the learned teacher-selection policy is stable with respect to initialization and stochastic training factors."

**Chapters 5 and 6**, by contrast, report every method "across three independent runs" with the spread, and remark that for small students "large variance can be observed".

### What the author concludes

- On output matching for regression (§2.2.1): output-based knowledge "is originally designed for classification tasks and not suitable for regression tasks where the output is a scalar but not a probability distribution vector … further research is still needed". Chapter 4 opens by calling regression a setting "where logits-based knowledge is not directly applicable", and repeats that a scalar soft label carries "very limited" knowledge.
- On teacher-free distillation (§2.3.2.3): its "major drawback … is that the knowledge transferred is inherently limited, as it lacks the guidance of a more powerful teacher network … resulting in suboptimal performance compared to teacher-based methods."
- On deployment (§7.1.2): all proposed methods add cost at training time only; no latency, memory or energy measurement is reported.
- Future work (§7.2): structure-preserving distillation for multivariate series; interpretable distillation; "scalable KD for efficient TS foundation models".

### Critical assessment

1. **The seed-42 row is the journal table.** Every number matches the "Proposed" row of review 1.7. The published results are therefore one run with seed 42. The other arms of that table — student alone, standard KD, attention transfer, PKT, the averaging baselines — have no repeated runs in either document.
2. **With three seeds, the published ranking does not hold.** The journal paper claims the method "significantly and also consistently outperforms" the rest. Against the CAKD row of the same table (13.41 / 14.23 / 12.95 / 15.85):
   - seed 123 is worse on FD002 (14.37), FD003 (13.07) and FD004 (16.09);
   - the three-seed mean is worse on FD002 (14.25) and FD004 (15.86), and better on FD003 by 0.09.
   - On FD004, seed 123 is also behind PKT from a single teacher (15.94) and KDnet-RUL (15.96).
   Only FD001 survives. And this is with seeds varied for the proposed method alone; the comparison rows are single numbers, two of them copied from other papers.
3. **The spread is too small to be the spread of the whole pipeline.** 0.06–0.20 here, where every source that reports seed variation on C-MAPSS finds 0.2–0.7 (reviews 1.6, 3.3, 4.1, 4.5) and review 1.6's small students have 0.12–0.41. The section is about the stability of the reinforcement-learning module, so the likely reading is that the seed varies the selector (and perhaps the student's initialisation) while the split and the twenty teachers stay fixed. The thesis does not say what the seed controls. If so, the real variability is larger and point 2 is stronger.
4. **The score is far less stable than the RMSE.** On FD001 the score ranges from 224.71 to 288.82 (25%) while RMSE moves by 0.11; on FD003 from 303.65 to 388.02 while RMSE moves by 0.38. The journal's "15% improvement in score" over single-teacher methods is inside this range.
5. **The ablation shows the output loss doing as much as the feature loss.** With reinforcement-learned selection, output matching alone and PKT alone both give 13.3 on FD001 and differ by 0.1–0.4 elsewhere — after the text has said that a scalar carries "very limited" knowledge and that it is "not surprising" that features win. Each alone recovers 1.1–1.3 RMSE of the gap from 14.6 on FD001; together they add 0.2 more. On FD003 the two together gain 1.3–1.4 beyond either alone, which is not what two redundant signals would do and is unexplained; on single runs it cannot be distinguished from noise.
6. **The claim that teacher-free distillation is inferior is an assumption.** No experiment in the thesis compares a teacher-free arm with a large-teacher arm at equal cost. The author's own earlier paper (review 1.1) contains a teacher-free arm that recovers most of the gain, and the thesis cites that paper in this very section as the example of sequential self-distillation.
7. **The thesis applies a different standard to regression than to classification.** Chapters 5 and 6 report three runs for every method and discuss variance. Chapter 4 reports one run for every method and three for the proposed one. The tools were available; they were not used where our question lies.
8. **Deployment is argued, not measured** (§7.1.2), in a thesis whose title is model compression.
9. **Minor.** The teacher pool is 20 in the text and 10 in the Q-network table, as in the journal; the same table gives a flattened size of 2,304 and a following layer of input 2,034.

### What it means for our study

- **It closes a loose end.** There is no hidden long-form protocol for KDnet-RUL or CAKD. What the two papers print is all there is: window, cap, sensor list and normalisation come from those papers and their public code, and the validation split appears only from 2024 onward.
- **Documentary proof that the group's journal tables are single runs,** with the seed named. Our related-work section can state this as a fact with a citation, not as an inference.
- **The first multi-seed evidence on any method of this group, and it removes the method's lead on three of four subsets.** This goes into the introduction next to review 1.7's table of drifting baselines: differences of 0.1–0.4 RMSE between distillation methods on C-MAPSS are within seed-to-seed variation even when only part of the pipeline is re-seeded.
- **Design consequence: seeds vary everything.** Our ten seeds re-draw the engine-level split, the teacher's initialisation and training, and the student's. A second, cheaper analysis holds the teacher and split fixed and varies the student only, so that the two sources of variance are reported separately. A table like 4.5 would then say which one it shows.
- **Score is a secondary metric and is reported with intervals.** A 25% range across three seeds at near-constant RMSE means single-run score differences of 5–15% carry no information.
- **Two statements by the founding author that we quote.** (i) Output-based knowledge is "not suitable for regression tasks where the output is a scalar". (ii) Teacher-free distillation is "inherently limited". The first is our premise; the second is the claim our teacher-free arms test. Both are stated without an experiment, and the thesis's own ablation (point 5) sits awkwardly with the first.
- **A teacher-free twin suggested by chapter 3.** Replacing a per-sample teacher output by an average over similar samples is, for regression, averaging the target over neighbouring windows of the same engine or over windows with similar labels. That is the smoothed-label arm already in our design (review 8.2), with one more source to cite for the idea that the per-sample teacher signal is noisy.
- **Foundation-model distillation named again as future work** (§7.2.3), the third independent statement after reviews 4.7 and 8.3. It stays a recorded extension outside the costed plan.

---

## 1.9 Distillation combined with domain adaptation on N-CMAPSS — the one N-CMAPSS distillation paper

Qi, Wang, Wang, Wu, Hu, Chen. "Knowledge Transfer-Based Heterogeneous Distillation Network for Remaining Useful Life Prediction Under Cross-Working Conditions." Machine Learning and Knowledge Extraction 8(8):249, 2026. DOI 10.3390/make8080249. Open access (CC BY). Guangzhou University.

**Read:** whole paper (16 pages), all five tables; Figures 3–7 from their captions and the accompanying text (the ablation and the comparison with other methods exist only as plots). **PDF:** `past-papers/1.9_Qi2026_KTHDN-N-CMAPSS.pdf`. **Code:** none.

### What the paper sets out to do

Two problems are posed together. A model trained on engines from one N-CMAPSS subset must work on engines from another, where flight profiles and failure modes differ; and it must be small enough for limited computing resources. The proposed "knowledge transfer-based heterogeneous distillation network" (KTHDN) combines adversarial domain adaptation with distillation from a recurrent teacher to a fully connected student.

### Method in detail

**Stage 1 — domain-invariant features.**
- A convolutional feature extractor: two blocks of convolution (64 then 32 filters, kernel 3), ReLU and max-pooling.
- A domain discriminator: one fully connected layer (40,960 → 128) and a two-way output, trained to tell source-subset from target-subset samples; the extractor is trained adversarially against it.

**Stage 2 — RUL estimation on those features.**
- *Teacher:* two stacked bidirectional LSTM layers, **hidden size 10, 5 time steps**, then a fully connected layer and an output; trained with squared error on RUL.
- *Student:* three fully connected layers, 128 → 20 → 10 → 1, dropout 0.5.
- *Student loss:* `L_total = α·L_Stu + (1 − α)·L_dis`, where `L_Stu` is the squared error to the label and `L_dis` "quantif[ies] the difference between the prediction results of the teacher model and the student model". This is plain output matching; nothing else is transferred. The value of α is not reported.

### Experimental protocol

| Item | As stated |
|---|---|
| Data | N-CMAPSS subsets DS01, DS03, DS04 |
| Tasks | 1–2: train on units 1–9 of DS04, test on units 9 and 10 of DS01; 3–4: train on units 1–9 of DS01, test on units 6 and 9 of DS03 |
| Target data in training | unit 1 of the target subset is listed with the test data for every task; the text speaks of "limited training samples" in the target domain. Whether its labels are used is not stated |
| Training | Adam, learning rate 1e-3, batch 64, **500 epochs** |
| Window, decimation, input channels, normalisation, label definition and cap | **not stated** (the plots show RUL on a 0–1 scale) |
| Validation data, model selection | not stated |
| Runs, seeds | not stated |
| Parameter counts, latency, memory | not given, although "lightweight" is the stated goal |
| Comparators | five methods re-implemented by the authors: two fine-tuning methods, two feature-transfer methods, one distillation method with fully connected teacher and student |

### Results

**Table 4 (normalised RUL scale).**

| Task | RMSE | MAE | Score |
|---|---|---|---|
| 1 | 0.13 | 0.11 | 0.80 |
| 2 | 0.08 | 0.07 | 0.45 |
| 3 | 0.06 | 0.05 | 0.28 |
| 4 | 0.05 | 0.04 | 0.29 |
| Mean | 0.08 | 0.07 | 0.46 |
| "Bootstrap 95% CI" | [0.06, 0.11] | [0.05, 0.10] | [0.29, 0.67] |

**Ablation (Fig. 5, trajectories on tasks 3 and 4, no numbers).** Five configurations: the full method; without the student (teacher used directly); without the teacher (student alone); teacher with a unidirectional LSTM; without the adversarial module. The text: the student alone "shows larger fluctuations and deviations from the real RUL trajectory"; without domain adaptation there are "noticeable deviations during the middle and late degradation stages".

**Comparison (Figs. 6–7, plots).** The proposed method has the lowest bars; the abstract's "44.83% lower RMSE and 41.30% lower MAE" is against the five re-implemented methods.

### What the authors conclude

Combining domain alignment with heterogeneous distillation gives "a better balance between prediction accuracy and computational efficiency"; the method "achieves promising effectiveness and strong generalizability". They acknowledge local deviations early in task 3 and late in task 4.

### Critical assessment

1. **The numbers needed to judge a compression method are absent.** No sizes for teacher and student, no accuracy for the teacher, no number for the student trained alone. The one relevant ablation ("without teacher network") is a curve described in a sentence.
2. **It is not clear which network is larger.** The teacher is a two-layer bidirectional LSTM with hidden size 10; on any plausible input width that is a few thousand parameters. The student's first layer is 128 × 20 = 2,560 weights, about 2,800 parameters in all. The two are of the same order; the 40,960-input discriminator dwarfs both. "Lightweight" and "heterogeneous distillation" may describe a pair of nearly equal size.
3. **The confidence interval is a bootstrap over four task means.** It describes the spread of four numbers from four different tasks, not the uncertainty of the method on any of them. There are no repeated runs.
4. **Errors are on an unstated normalised scale** and cannot be compared with any other N-CMAPSS result (review 3.6 reports about 8 flight cycles; review 3.2 about 2–7 under tight caps).
5. **Two test units per task, 500 fixed epochs, no validation set described.** Any tuning against the test units would dominate the result, and with two units the result is a statement about those units.
6. **Target-domain data appear in training.** If unit 1 of the target subset is used with labels, the tasks are few-shot adaptation, not unsupervised transfer; if without labels, it is used for adversarial alignment. The paper does not say.
7. **Two effects are entangled and the paper's own text attributes most of the improvement to domain alignment.** Distillation's separate contribution is never measured.
8. **Basic protocol information is missing:** window length (the teacher has "5 time steps"), sampling rate, which channels, how RUL is scaled, whether it is capped. N-CMAPSS results are meaningless without these (review 3.2's table).
9. **Dataset description errors:** N-CMAPSS is said to contain "100 aircraft units from seven different failure modes" in "nine subsets, namely DS01, DS03–DS07, DS08a, DS08b, and DS08c"; the dataset paper (review 3.7) describes eight sets, DS01–DS08, with 128 units, DS02 among them.

### What it means for our study

- **As evidence: very little.** It is a census entry. It is the one paper that applies distillation to RUL on N-CMAPSS; it uses output matching only; and it reports no student-alone number, no sizes and no runs.
- **The gap it leaves is exactly the optional N-CMAPSS stage of our plan:** the same controlled question — distilled student against tuned student alone, with seeds — on N-CMAPSS with a stated protocol (inputs W + Xs, unit-level splits, stated sampling, window, stride and cap; reviews 3.2, 3.6, 3.7).
- **A caution for any cross-domain extension of ours.** When distillation is combined with another mechanism (domain adaptation here; adversarial or contrastive terms in reviews 1.1 and 1.2), each mechanism needs its own ablation *with numbers*, against the student alone under the same remaining mechanisms. Otherwise the more powerful component takes the credit for both.
- **The minimum a reader needs, which this paper shows by omission:** sizes of both networks; teacher accuracy; the student trained alone; number of runs; the scale of the target. These five items are on the checklist we apply to our own tables.
- **Not used:** none of its figures enters any comparison in our paper.

---

## 1.10 Systematic review of distillation in predictive maintenance

Wang, Chaw, Ang, Cheng, Zaman, Gunasekaran, Mahmoud. "A systematic review of knowledge distillation in industrial predictive maintenance: Applications, methods and challenges." ICT Express 12:147–167, 2026 (received August 2025, online 29 November 2025). DOI 10.1016/j.icte.2025.11.013. Open access (CC BY-NC-ND).

**Read:** whole main text (21 pages), Tables 1–6, reference list. **Not read:** the supplementary Table A1 (the per-study extraction sheet for the 48 included studies), which is a separate download. **PDF:** `past-papers/1.10_Wang2026_KD-PdM-systematic-review.pdf`.

### What the paper sets out to do

It is the first systematic review of distillation in predictive maintenance. Three questions: (RQ1) where is distillation applied; (RQ2) which methods are used and with what effect on accuracy and efficiency; (RQ3) what are the open challenges.

It was on our list for two reasons. A review could have listed prior work we missed. And it could already have made the methodological criticism we intend to make. Both had to be checked before gate G1 could be closed.

### Method in detail (how the review was done)

| Step | As stated |
|---|---|
| Procedure | PRISMA, following Kitchenham's guidelines |
| Databases | Scopus, IEEE Xplore, Web of Science |
| Period | 2015–2025 |
| Sources | peer-reviewed journal and conference papers in English; **preprints excluded by design** |
| Search string | ("Knowledge Distillation" OR "Model Compression" OR "Knowledge Transfer" OR "Teacher-Student Model" OR "Efficient Model Training") AND (a list of maintenance terms including "Remaining Useful Life", "RUL", "PHM") |
| Flow | 1,067 records → 605 after removing 462 duplicates → 103 read in full → **48 included** |
| Quality score | relevance (0–2), novelty (0–2), clarity and reproducibility of method (0–3), depth and validity of results (0–3); two reviewers; studies under 6 of 10 dropped |
| Extracted per study | bibliographic details; type of distillation; task; data source; model size, speed, accuracy or RUL error; key findings and limitations |

**Taxonomy.** Six method classes — output ("logits") based, feature based, attention based, hybrid, multi-teacher, self-distillation — crossed with three teacher–student arrangements: same family, different family, several teachers.

### Experimental protocol

Not applicable: no experiment is run. The comparisons are aggregates of numbers reported by the included studies.

### Results

**By task (RQ1).**

| Task | Studies | Share |
|---|---|---|
| Fault diagnosis (classification) | 34 | 71% |
| **RUL prediction** | **9** | 19% |
| Anomaly detection | 5 | 10% |

**By method (RQ2), with the review's pooled figures.**

| Class | Studies | Pooled figures as printed |
|---|---|---|
| Hybrid | 21 | compression 44.2×, FLOPs reduction 60.3×, accuracy drop 0.25% |
| Output-based | 15 | compression 37.6×, speed-up 11.6×, accuracy drop 1.0% |
| Feature-based | 5 | FLOPs reduction 53×, compression 1.2×, accuracy drop 1.97% |
| Self-distillation | 3 | — |
| Multi-teacher | 2 | "5%–80%" fewer parameters, about 90% fewer FLOPs, 1–2% drop |
| Attention-based | 2 | — |

**The RUL studies, as far as they can be identified from the text and reference list** (eight of the nine):

| Study | What the review says about it |
|---|---|
| KDnet-RUL (our review 1.1) | 12.8× fewer parameters, 46.2× fewer operations, "comparable RMSE" to the teacher |
| Ren et al. 2023, "MDER" (1.11) | three teachers of different families; "3.68× parameter reduction and 1.59× inference speedup" |
| A-DDF (1.3) | "remarkable results: student models outperformed teachers on FD001 (RMSE 13.43 vs. 13.48)" with 83% fewer parameters |
| Zheng et al., RESS 2025 | distillation with pruning for gas turbines; 1.5 M → 95k parameters; RMSE 9.233 → 11.281 |
| Reinforced KD (1.7) | "reduce training time by 45% while achieving 67% parameter reduction" |
| Cao et al. 2024, IoT Journal | online mutual distillation; "12%–24% RMSE improvement for student models" |
| Chen et al., RESS 2025 | mutual-learning self-supervised distillation for domain shift; bearings and a turbopump |
| Chen et al., IoT Journal 2025 | source-free domain adaptation; bearings |

C-MAPSS is the benchmark in 5 of the 9.

**Headline numbers.** Across fault diagnosis: 70–90% smaller models, 30–50% faster inference, accuracy within 1–2% of the teacher. For RUL: 67–93% fewer parameters with "typically less than 10% RMSE increase".

**Why RUL work is scarce, according to the review.** (i) Distillation was designed for class probabilities and regression has none — "this structural mismatch complicates the direct adaptation of KD to regression-based RUL models". (ii) Long temporal dependencies are hard to transfer through single-layer matching. (iii) Run-to-failure labels are scarce, which limits the teacher.

**Challenges named (RQ3).** Limited adaptability to regression and anomaly detection; data scarcity and class imbalance (including that "degraded teacher supervision can propagate errors to the student"); weak generalisation across domains; training cost of hybrid and multi-teacher schemes.

### What the authors conclude

Distillation "consistently" delivers the headline savings. For RUL, future work should develop "regression-specific distillation mechanisms that naturally align with continuous prediction objectives", sequence-level transfer, and "standardized evaluation frameworks that enable fair comparison across diverse RUL scenarios". Self-distillation is called promising where no teacher is available, but "its performance … has not yet been sufficiently validated".

### Critical assessment

1. **The review reports what the papers claim and does not examine how the claims were established.** The extraction template has no field for number of runs, variance, validation split, whether a student-alone baseline exists, or whether it was tuned. The words "seed" and "student alone" do not occur in the analysis. The quality score rates clarity and depth of reporting, not the validity of the comparison.
2. **Every comparison is against the teacher, never against the same student trained without one.** "Accuracy within 1–2% of the teacher" is presented as evidence that distillation works. A small model that matches a large one may do so with or without a teacher. The review's own example makes the point: it calls A-DDF "remarkable" because the student beats the teacher on FD001 (13.43 against 13.48), without mentioning that the student alone scores 13.94 in the same table, or that the paper's own test found no significant difference (review 1.3).
3. **Six of the seven authors are also authors of A-DDF** (Cheng, Chaw, Ang, Zaman, Gunasekaran, Mahmoud; Cheng is A-DDF's first author), and A-DDF is discussed approvingly. This is not improper, but the review is not an independent assessment of that paper.
4. **Several descriptions of the RUL papers do not match the papers.**
   - *MDER.* "3.68× parameter reduction and 1.59× inference speedup" is, in the paper, the gain from re-parameterising the training-time student (70.29k parameters) into its deployed form (19.09k); see review 1.11. It is not a teacher-to-student compression figure and has nothing to do with distillation.
   - *KDnet-RUL.* Its second stage is described as handling "identical architectures through layer-wise knowledge transfer" and later as "temporal supervision". In the paper it is generation-wise self-distillation of the student (review 1.1).
   - *Reinforced KD.* A 45% reduction in training time and a 67% parameter reduction are attributed to it. We found neither figure in the paper (review 1.7), whose method trains twenty teachers and a Q-network and whose student is the 8,949-parameter network of KDnet-RUL.
   - *The two bearing papers* are described with their reference numbers exchanged between §4.2.2 and §4.3.6.
5. **The RUL headline contradicts the review's own table of facts.** "Typically less than 10% RMSE increase" cites three studies. One of them goes from 9.233 to 11.281, a 22% increase. The other two (KDnet-RUL, A-DDF) report students at or below the teacher's error.
6. **The pooled numbers are averages over incomparable studies.** The review says so itself — the tables "reflect only general performance tendencies" and are "not intended to serve as direct numerical benchmarks"; "direct quantitative benchmarking is not methodologically appropriate" — and then puts the pooled figures in the abstract-level conclusion. Some are internally odd: feature-based methods are given a pooled compression ratio of 1.2× in the paragraph that cites a 98.88% parameter reduction.
7. **The description of distillation is the classification one** (softmax, temperature, KL divergence, with the temperature "typically selected between 1 and 20") and is carried into the RUL section. The review notes a "structural mismatch" with regression but does not say what replaces the softened distribution, and does not observe that with a scalar output and squared error the temperature cancels and output matching reduces to a blended label (review 1.6; our problem statement).
8. **The claim that feature-based distillation "shows advantages for RUL prediction by capturing multi-scale temporal dependencies"** is stated in the background section without a study that tests it against output matching under controls.
9. **Search limits.** No preprints, three databases, English only. CAKD (review 1.2) and LiteGKD (1.4) are not among the RUL studies discussed in the text; Kurnianingsih et al. (1.6) appeared after the search window. Whether CAKD is in the supplementary table could not be checked.
10. **What it does well.** A stated search string and PRISMA flow; an honest paragraph on the heterogeneity of the corpus; recognition that anomaly-detection "distillation" is a different use of the teacher–student pair (the disagreement is the detector) and should not be pooled with compression.

### What it means for our study

- **Gate G1, second half: the review does not pre-empt us.** It contains no criticism of baselines, no replication, no variance analysis and no boundary analysis. It asks for "standardized evaluation frameworks that enable fair comparison across diverse RUL scenarios" and "regression-specific distillation mechanisms" as future work. Both are citable as a peer-reviewed statement that the gap exists.
- **Census check.** Its RUL studies contain no paper our own search had missed. Of the eight identifiable ones we have now read four in full (KDnet-RUL, MDER, A-DDF, Reinforced KD). Two remain unread behind paywalls (Cao 2024; Zheng 2025) and two are bearing papers on domain adaptation, outside C-MAPSS. Our search found three that the review does not discuss (CAKD, LiteGKD, Kurnianingsih).
- **A quantified statement of how small this literature is:** nine RUL studies in ten years against thirty-four on fault diagnosis. A controlled re-evaluation of nine studies' worth of claims is a tractable scope.
- **It shows what the field currently accepts as evidence** — a single table against the teacher. That is the audience our paper has to persuade, and the review is the reference for "this is how results are currently reported".
- **Secondary sources are not to be trusted for numbers.** Point 4 is the reason every figure in our comparison table of published results is taken from the primary paper and marked with the table it came from. The MDER case shows how a deployment trick becomes a "distillation compression ratio" one citation later.
- **Its three reasons for the scarcity of RUL distillation are, restated, our hypotheses.** "Regression has no class probabilities" is the blended-label identity. "Labels are scarce, which limits the teacher" is the weak-teacher condition of our gate G3. The review states them as obstacles to engineering; we treat them as reasons to expect small or null effects and test for that.
- **Self-distillation "not sufficiently validated" for progressive degradation** is a second citable gap: the teacher-free arms of our design (generation-wise, previous-batch, mutual, moving-average) are the validation it asks for.

---

## 1.11 MDER — multi-teacher distillation, dynamic exiting and re-parameterisation

Ren, Wang, Jia, Li, Han. "A Lightweight and Adaptive Knowledge Distillation Framework for Remaining Useful Life Prediction." IEEE Transactions on Industrial Informatics 19(8):9060–9070, August 2023 (online November 2022). DOI 10.1109/TII.2022.3224969.

**Read:** whole paper, including Tables II–VI, which are drawn as vector graphics in the PDF and were read from rendered page images. **PDF:** `past-papers/1.11_Ren2023_MDER-multi-teacher-KD.pdf` (supplied by Yash through an institutional IEEE Xplore licence). **Code:** none linked.

### What the paper sets out to do

Three problems are named. (1) Sensor data have features at several scales and of several kinds; different network families are good at different ones, yet RUL distillation had used one teacher. (2) All samples are processed with the same amount of computation although some are easy. (3) Multi-branch students distil well but are slow at inference. The paper proposes one framework, called MDER, with three parts answering these in turn: **M**ulti-teacher distillation, **D**ynamic **E**xiting, **R**e-parameterisation.

### Method in detail

**Teachers.** Three networks of different families, trained separately on the labels and then frozen:
- T1: five-layer bidirectional LSTM, hidden size 50; two fully connected layers (100, 50) before the LSTM; three (256, 128, 1) after it. 349.44k parameters.
- T2: four-layer Transformer, hidden size 48, 8 heads; one fully connected layer (48) before; two (100, 1) after. 328.0k parameters.
- T3: six convolutional layers, adaptive average pooling, three fully connected layers (256, 128, 1). 208.92k parameters.
- Mean over the three: 295.45k parameters, 6.64 million FLOPs.

**Student during training ("multi-head, multi-branch").** A stack of L blocks. In each block several 1-D convolutions with different kernel sizes run in parallel, each followed by batch normalisation; their outputs and an identity path are summed and passed through ReLU. After the last block the feature map is flattened and fed to **one "KD head" per teacher**: a linear layer with batch normalisation whose output has the dimension of that teacher's penultimate layer. Each head then predicts RUL through a further linear layer and ReLU. 70.29k parameters in this form.

**Loss.** For head i and teacher i:
- feature term: a criterion (plain squared error is used) between the student head's output and the teacher's penultimate-layer activations, scaled by the ratio of feature dimensions;
- output term: `‖ŷ_S,i − (λ·ŷ_T,i + (1−λ)·y)‖²`. **This is written by the authors directly as a squared error to a blend of teacher prediction and label**, with blend weight λ.
- total: sum over heads of `μ·feature term + output term`.

**"Improved KD" (IKD), two additions.**
1. *Strict supervision*, adopted from KDnet-RUL and extended to several teachers: for a given sample, head i is distilled from teacher i only if that teacher's absolute error on the sample is below the mean absolute error of the teachers **and** below the student's own current error. Otherwise the distillation term for that sample is switched off.
2. *Distillation mask*: hidden units of the teacher's penultimate layer whose outgoing weights are below a quantile threshold are excluded from the feature term, on the argument that they carry little signal. The paper uses a 25% mask.

**Dynamic exiting.** After each block, a 1×1 convolution ("adapter") brings the flattened feature to a common width and a classifier shared by all exits outputs a confidence. The target confidence for training the classifier is `1 − clip(tanh(|(ŷ − y)/β|^α), 1)`, with β set to "the best RMSE value of the validation set" and α = 0.75. Training is in stages: distil the student; freeze it and train the adapters; generate confidence labels; freeze everything else and train the shared classifier. At inference a sample leaves at the first exit whose confidence passes a threshold.

**Re-parameterisation.** After training, (a) each convolution is fused with its batch normalisation, and the parallel kernels and identity path of a block are summed into a single kernel; (b) the several heads, each a linear map followed by batch normalisation and a linear output, are averaged into one linear map. The result is a plain single-branch, single-head CNN ("SHSB") of 19.09k parameters that computes the average of the heads' predictions. The authors call the head merge "an implicit ensemble".

### Experimental protocol

| Item | As stated |
|---|---|
| Data | C-MAPSS FD001–FD004; PHM 2008 challenge set; FEMTO/PRONOSTIA bearings (condition 1; bearings 1-1, 1-2 train; 1-3 to 1-7 test) |
| Sensors | 14 (constant ones removed) |
| Window, stride | **50**, 1 (a 21-step window is used once, in Table VI) |
| RUL cap | 125 |
| Normalisation | min–max per sensor to [0, 1]. Per-operating-condition normalisation is **not mentioned** |
| Validation | training set "further split into a training set and a validation set, with the ratio of 9 to 1"; unit of the split (engine or window) not stated |
| Optimiser | Adam, learning rate 6×10⁻⁴, batch 256, 160 epochs, early stopping with patience 20; same settings for teachers and student |
| Hyperparameters | μ = 0.8, λ = 0.7 on FD002/FD004; μ = 0.2, λ = 0.9 on FD001/FD003; "obtained from a grid search as shown in Section IV-D" |
| Runs, seeds, variance | **not stated anywhere** |
| Hardware | Raspberry Pi 3B (1.2 GHz BCM2837, 1 GB RAM): FLOPs, CPU memory, inference time |

### Results

**Table II of the paper (RMSE / score).** "S" is the student trained on labels alone; "T_avg" the average of the three teachers' metrics; rows marked T3(·) distil from the CNN teacher only.

| Method | FD001 | FD002 | FD003 | FD004 | FLOPs (k) | Mem (MB) | Time (ms) |
|---|---|---|---|---|---|---|---|
| S, student alone | 14.37 / 366 | 16.80 / 522 | 11.57 / 425 | 17.71 / 1821 | 379.6 | 0.51 | 13.1 |
| T_avg | 13.16 / 250 | 14.90 / 362 | 10.93 / 327 | 15.64 / 1708 | 6640.2 | 5.07 | 166.9 |
| T3, L2 output matching | 14.13 / 315 | 16.40 / 473 | 11.19 / 391 | 17.64 / 1822 | 379.6 | 0.51 | 13.1 |
| T3, attention transfer | 14.08 / 324 | 16.77 / 438 | 11.22 / 387 | 17.02 / 1858 | | | |
| T3, MMD feature matching | 13.64 / 303 | 16.46 / 392 | 11.06 / 364 | 17.23 / 1827 | | | |
| KDnet-RUL (quoted) | 13.68 / 362 | 14.47 / 929 | 12.95 / 327 | 15.96 / 1303 | 52.4 | – | – |
| **DLB, self-distillation from the last mini-batch** | **12.51 / 244** | **15.73 / 526** | **10.95 / 288** | **16.59 / 1977** | 379.6 | 0.51 | 13.1 |
| CAKD (quoted) | 13.41 / 294 | 14.23 / 976 | 12.95 / 325 | 15.85 / 1257 | 52.4 | 4.38 | 182 |
| DAST (re-run, window 50) | 11.43 / 203 | 15.25 / 925 | 11.32 / 155 | 18.36 / 1491 | 8090.8 | 4.39 | 93.7 |
| MCTAN | 11.69 / 189 | 16.41 / 447 | 10.72 / 252 | 17.36 / 1722 | 2440.1 | 2.76 | 68.8 |
| T1, T2 (two teachers) | 12.09 / 216 | 14.97 / 416 | 10.58 / 331 | 15.93 / 1738 | 298.3 | 0.34 | 3.7 |
| T1, T2, T3 (three teachers) | 11.61 / 183 | 14.27 / 386 | 10.23 / 230 | 15.43 / 1774 | 298.3 | 0.34 | 3.7 |
| three teachers + IKD, light student | 13.12 / 292 | 14.54 / 415 | 10.91 / 370 | 15.68 / 1624 | 42 | 0.13 | 2.8 |
| three teachers + IKD (final) | 11.65 / 186 | 14.21 / 364 | 10.17 / 222 | 15.10 / 1509 | 298.3 | 0.34 | 3.7 |

**Table III.** Parameters: LSTM 349.44k, Transformer 328.0k, CNN 208.92k; training-time student 70.29k; after merging heads 23.89k; after merging branches 65.49k; after both 19.09k (3.68 times fewer than the training-time student; 1.59 times faster). Wall time on a PC: 24.18 ms (teacher average) against 3.47 ms.
Dynamic exiting, FD003: 24% of samples leave at the first exit, 54% at the second, 22% at the last; FD004: 3%, 29%, 68%. RMSE with exits against without: 10.90 against 10.73 (FD003), 15.28 against 15.19 (FD004). Random exiting: 10.99 and 15.93.

**Table IV.** PHM 2008 score: MDER 1028; DAST 845; a Transformer 1309; KDnet-RUL 1489. FEMTO RMSE: MDER 0.0533; MCTAN 0.0571.

**Table V, mask ratio and strict supervision (RMSE).**

| | 0% | 25% | 50% | 75% | 100% |
|---|---|---|---|---|---|
| FD003 | 10.48 | 10.23 | 10.31 | 10.30 | 10.62 |
| FD003, strict supervision | 10.35 | 10.17 | 10.32 | 10.18 | 10.57 |
| FD004 | 15.32 | 15.43 | 15.44 | 15.62 | 15.56 |
| FD004, strict supervision | 15.53 | 15.10 | 15.35 | 15.45 | 15.50 |

**Table VI, FD002 with a 21-step window.** Student alone 18.40; teacher average 17.28; MDER 17.48. With physics-derived features added: 16.48, 15.85, 15.72.

**Figure 7** plots test RMSE and score against μ and λ on FD003 and FD004; the response is jagged (for example RMSE on FD004 moves between about 15.1 and 17.2 as λ goes from 0 to 1 in steps of 0.1, without a trend).

### What the authors conclude

Multi-teacher distillation "significantly outperforms the state-of-the-art KD methods", most on FD004; the student gains adaptive inference; re-parameterisation gives a plain network that is faster on an edge device.

### Critical assessment

1. **A teacher-free method in the paper's own table beats every single-teacher method and, on FD001, the teachers themselves.** DLB (self-distillation from the previous mini-batch; no teacher network at all) takes the student from 14.37 to 12.51 on FD001, 16.80 to 15.73 on FD002, 11.57 to 10.95 on FD003 and 17.71 to 16.59 on FD004. On FD001 that is better than the teacher average (13.16). Output matching, attention transfer and MMD matching from a real teacher gain 0.2–0.7 on FD001; self-distillation gains 1.86. The paper comments only that DLB "is still limited by the capacity of the student model". This is the clearest teacher-free control in the RUL literature, and it is positive: most of what distillation buys this student, it buys without a teacher.
2. **The student beats its teachers by a wide margin.** Final student 11.65 / 14.21 / 10.17 / 15.10 against teacher average 13.16 / 14.90 / 10.93 / 15.64. A student that is 1.5 RMSE better than the average of the models it imitates is not obtaining its accuracy from them. Either the ensemble of three is much better than its members (the ensemble's own score is not reported), or the training procedure regularises the student. An ensemble row and a "three heads, no teachers" row are the missing controls.
3. **Hyperparameters are shown being chosen on test metrics.** Section IV-D is called "Hyperparameters Optimization"; its Table V is titled "RMSE of the CMAPSS subdataset" and its bold entries (25% mask with strict supervision: 10.17 and 15.10) are exactly the final numbers in Table II. Figure 7's axes are RMSE and score for FD003 and FD004. Nothing says these are validation values, and they coincide with reported test results. μ and λ are then set per pair of subsets. With swings of 1–2 RMSE across adjacent values of λ in Figure 7, picking the best of eleven settings on the test set is by itself worth more than the reported margins.
4. **The improvements credited to IKD are inside that noise.** Three teachers without IKD: 11.61 / 14.27 / 10.23 / 15.43; with IKD: 11.65 / 14.21 / 10.17 / 15.10. Differences of 0.04–0.06 on three subsets, 0.33 on FD004. Table V's rows move by 0.1–0.4 between adjacent mask ratios with no pattern.
5. **No runs, seeds or variance.** Every number is, as far as the text shows, one run.
6. **The baselines are not comparable with each other.** KDnet-RUL and CAKD rows are quoted from papers that use a 30-step window, cap 130 and a different student (their FLOPs column reads 52.4k against 379.6k here). The window here is 50. The paper itself explains DAST's better PHM 2008 score by its 60-step window.
7. **The output loss is literally a blended label**, as written in the paper's equation (9). With λ = 0.9 on FD001/FD003 the student is trained almost entirely on teacher predictions; with λ = 0.7 on FD002/FD004 mostly so.
8. **Normalisation.** Only per-sensor min–max is described. FD002/FD004 student-alone errors (16.80, 17.71) are in the range other papers obtain with per-condition handling, so it may have been done and not described; it cannot be told from the text.
9. **The physics table shows how weak the 21-window setting is** (student alone 18.40 on FD002) and that input features move RMSE by 2, more than any distillation component.
10. **What is solid.** The re-parameterisation is exact algebra and its cost numbers are measured on a Raspberry Pi 3B. The observation that halving FLOPs (the "light" student) barely changed measured time is a useful measurement. Dynamic exiting costs 0.1–0.2 RMSE and saves little on FD004, where 68% of samples go to the last layer.

### What it means for our study

- **It changes the status of our teacher-free control from "a control nobody ran" to "a control that one paper ran, reported as a baseline, and did not interpret".** DLB's row is the strongest published support for the hypothesis that the benefit attributed to teachers in RUL distillation is mostly a self-regularisation effect. Our study's contribution on this point becomes: run it deliberately, with seeds, next to the large-teacher arms, on a tuned student. DLB itself (consistency with the previous mini-batch's predictions) is cheap to implement and should be one of our teacher-free arms alongside generation-wise self-distillation and an ensemble of students.
- **A second student-alone reference for a CNN of similar scale:** 14.37 / 16.80 / 11.57 / 17.71 at window 50, cap 125. On FD003 the untutored student (11.57) is already better than every result in the KDnet-RUL/CAKD/Reinforced-KD tables (12.82–12.95), which were obtained at window 30 and cap 130. Window length and cap move the numbers more than the methods do.
- **The paper is an example of the selection problem our protocol is built to exclude:** component choices and loss weights displayed against test RMSE, final numbers equal to the best cells. It supports the rule that every tuning plot in our paper is on validation data and says so.
- **Three-family teachers are diverse** (the t-SNE figure shows three separate clusters of last-layer features), which is the property Reinforced KD later engineered with negative correlation learning. For us: an ensemble teacher of different families is a legitimate arm, but it must be compared with an ensemble of students of equal total size.
- **Multi-head merging is a tidy way to deploy a student distilled from several teachers at no inference cost**; relevant only if a multi-teacher arm survives the controls.
- **Deployment reference:** a 19k-parameter CNN at 3.7 ms on a Raspberry Pi 3B, against 167 ms for the teacher average and 182 ms quoted for CAKD's pipeline.

---

## What Part 1 establishes

1. **No paper in this literature gives the student trained alone the tuning budget of the distilled student, and none reports seed variance for its headline table.** The one paper that uses seeds and a matched scratch-trained twin (1.6) finds no significant gain — on a teacher–student pair separated by only 0.37 RMSE, where no gain could have been found.

2. **The student-alone baseline is unstable inside the founding group's own papers.** The same 8,949-parameter CNN trained alone scores 15.40, 15.65 and 14.64 on FD001 in three papers (1.1, 1.2, 1.7), and the "conventional CNN alone" row moves from 17.24 / 22.79 / 20.23 / 23.17 (1.1) to 16.45 / 16.84 / 16.61 / 18.40 (1.2). Standard output distillation for the same pair gains 0.07, 0.21 and 0.82 on FD001 across those papers. The thesis (1.8) shows the journal numbers are single runs with seed 42.

   **The only multi-seed table from this group removes the method's lead.** The thesis re-runs the reinforced multi-teacher method with seeds 42, 99 and 123: 13.07 / 13.04 / 12.96 on FD001, 14.22 / 14.16 / 14.37 on FD002, 12.82 / 12.69 / 13.07 on FD003, 15.71 / 15.79 / 16.09 on FD004. Against the CAKD row of the same table (13.41 / 14.23 / 12.95 / 15.85), one seed in three is worse on FD002, FD003 and FD004, and the three-seed mean (13.02 / 14.25 / 12.86 / 15.86) is ahead only on FD001 and, by 0.09, on FD003. The NASA score ranges over 25% on FD001 while RMSE moves by 0.11.

3. **Teacher-free arms already present in the published tables recover a large share of the reported gains.** This is the main new finding of the final pass.

   | Paper | Student alone (FD001 / FD002 / FD003 / FD004) | Teacher-free arm | Result | Full method with teacher |
   |---|---|---|---|---|
   | 1.1 KDnet-RUL | 15.40 / 17.03 / 15.68 / 17.08 | learning-during-teaching alone (EMA self-teacher, no LSTM) | 14.52 / 15.65 / 15.05 / 17.24 | 13.68 / 14.47 / 12.95 / 15.96 |
   | 1.1 KDnet-RUL | same | born-again (same-architecture) | 15.13 / 15.05 / 14.86 / 16.15 | same |
   | 1.2 CAKD | 15.65 / 15.88 / 15.97 / 17.39 | deep mutual learning (two students, no LSTM) | 14.92 / 15.26 / 14.54 / 16.44 — better than standard distillation from the LSTM (15.44 / 15.57 / 14.90 / 16.85) | 13.41 / 14.23 / 12.95 / 15.85 |
   | 1.7 Reinforced multi-teacher | 14.64 / 16.15 / 15.34 / 17.38 | uniform average of several teachers, output loss only (teachers are still used; the control removes the selection mechanism) | 13.60 / 15.27 / 14.12 / 16.42 | reinforcement-learned teacher selection |
   | 1.11 MDER | 14.37 / 16.80 / 11.57 / 17.71 | self-distillation from the last mini-batch (no teacher) | **12.51 / 15.73 / 10.95 / 16.59** | 11.65 / 14.21 / 10.17 / 15.10 with three teachers |

   In 1.11 the teacher-free arm beats every single-teacher method in the table (L2 from a CNN teacher: 14.13 on FD001; attention transfer 14.08; MMD 13.64).

4. **Scalar output matching, by itself, is the weakest arm everywhere.** In 1.1 it moves FD001 by 0.07; in 1.11 by 0.24; the authors of 1.7 write that a scalar soft label carries "very limited" knowledge; 1.11 writes its output loss literally as a blended label. The thesis of the founding author (1.8) calls output-based knowledge "not suitable for regression tasks where the output is a scalar". The gains that are reported come from feature- and relation-level terms, adversarial terms, or several teachers. One exception needs explaining: with several selected teachers, the output loss alone reaches 13.3 on FD001 from 14.6, the same as the feature loss alone (1.8, Figure 4.5) — an averaged teacher is an ensemble, and its output is a better target than one teacher's.

5. **Several tables cannot be taken at face value.**
   - 1.2: the FD004 rows for standard distillation, FitNet-L1 and FitNet are digit-for-digit those of 1.1, although the batch size differs.
   - 1.4: the ratio MAE/RMSE is 0.780 in all forty cells (0.7796–0.7803); the MAE table is not an independent measurement.
   - 1.11: hyperparameters and the mask ratio are shown tuned against test RMSE; no runs or variance.
   - 1.3: the "soft-target KL" on a scalar output is not defined (possibly a softmax over the batch); fixed weights (1 : 8 : 1) beat the adaptive weighting that the method is named for; several key values exist only as plots.

6. **The founding teacher is under-specified.** The 114,753 weights reported for the KDnet-RUL teacher are reproduced only by a bidirectional five-layer LSTM (112,640) with a 64 → 32 → 1 regressor (2,113) — our arithmetic; the paper does not say "bidirectional". The same count and operation count appear for "KDnet" in an independent benchmark (review 4.6), where a 10,458-parameter model trained without a teacher outperforms it.

7. **Normalisation on FD002/FD004 is unstated in 1.2 and 1.11 and appears global in 1.4**, while the largest claimed gains are on those two subsets — the subsets where the normalisation choice alone is worth 4–7 RMSE (review 3.1).

8. **Controls inside the papers point away from "knowledge transfer".** In 1.4 the relation module with 100% noise targets still gives 13.22 against 13.31 for the student alone and 12.14 with clean targets; feature + response without relation gives 12.83. Some of the benefit is not carried by the content of the teacher's relations.

9. **Deployment evidence is thin and specific.** 1.6 measures 57–84 ms on an ESP32-S3 for a 33k-parameter model and finds INT8 slower than float; 1.11 reports 3.7 ms on a Raspberry Pi 3B for a 19k-parameter re-parameterised CNN. No paper compares distillation with direct training, pruning and quantisation under one protocol.

10. **Outside C-MAPSS:** 1.9 (N-CMAPSS, with domain adaptation) gives no sizes, no matched twin, no runs and errors on an unstated normalised scale; by our arithmetic its teacher and student are of the same order of size. 1.5 is federated mutual learning among eleven clients with RMSE of 19–97 and is not compression.

11. **The one systematic review (1.10) accepts teacher-relative accuracy as evidence** and lists standardised evaluation as future work. Its extraction template has no field for runs, variance or a student-alone baseline, and several of its descriptions of the RUL papers do not match the papers (for example, MDER's "3.68× parameter reduction" is the re-parameterisation of the student, not a teacher-to-student ratio). Figures for our tables are taken from primary sources only.

12. **The claim that teacher-free distillation is inferior is asserted, not tested.** The thesis (1.8) states that it "lacks the guidance of a more powerful teacher network" and gives "suboptimal performance compared to teacher-based methods"; the review (1.10) says self-distillation "has not yet been sufficiently validated" for progressive degradation. Item 3 is the evidence that exists, and it points the other way.

**Still missing from Part 1.** Cao et al. 2024 (IEEE Internet of Things Journal, DOI 10.1109/JIOT.2024.3404112) has not been obtained; the file added under that expectation was Ren et al. 2023 (review 1.11). It is listed in `09-search-method-and-unread-sources.md`.
