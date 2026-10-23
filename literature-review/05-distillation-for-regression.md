# Part 5 — Distillation for regression: methods, theory, data-free

Eight sources. Three propose regression-specific distillation losses (5.1–5.3); four analyse distillation in linear models, where exact answers exist (5.4–5.7); one studies distillation without training data (5.8).

The theory papers are included because they are the only place where the question "does a teacher's prediction add anything to the label in a regression problem?" has been answered exactly. A linear result proves nothing about a CNN on C-MAPSS. It tells us what to look for and which controls separate the possible explanations.

**Notation used throughout this part.** The student minimises `(1 − ξ)·‖y − ŷ_S‖² + ξ·‖ŷ_T − ŷ_S‖²`; ξ is the weight on the teacher (α in our plan).

Each review follows the template described at the head of Part 1. PDFs are in `past-papers/`, named by section number.

**Sections.** 5.1 Teacher-bounded regression loss · 5.2 Attentive imitation loss · 5.3 Teacher outlier rejection · 5.4 Repeated self-distillation in linear regression · 5.5 Optimal self-distillation in ridge regression · 5.6 Prediction-only distillation on fresh inputs · 5.7 Spectral analysis of teacher-to-student transfer under SGD · 5.8 Data-free distillation for regression

---

## 5.1 The teacher-bounded regression loss (object detection)

Chen, Choi, Yu, Han, Chandraker. "Learning Efficient Object Detection Models with Knowledge Distillation." Advances in Neural Information Processing Systems 30 (NIPS 2017).

**Read:** whole paper (9 pages of content), all five tables; the supplementary material was not available to us. **PDF:** `past-papers/5.1_Chen2017_teacher-bounded-loss.pdf`. **Code:** none.

### What the paper sets out to do

Until 2017 distillation had been shown for image classification. A detector (here Faster R-CNN) has to classify region proposals *and* regress bounding-box coordinates, and its labels are dominated by the background class. The paper adapts distillation to this setting. It is in our review because it is the **origin of the claim that regression outputs should not be matched to the teacher directly**, and of the loss that the RUL distillation papers cite for that claim.

### Method in detail

Total loss: region-proposal loss + region-classification loss + γ · hint loss, with γ = 0.5.

**1. Classification head — soft labels with class weights.** `L_cls = μ·L_hard(P_s, y) + (1 − μ)·L_soft(P_s, P_t)`, with `L_soft = −Σ_c w_c P_t log P_s` and a larger weight on the background class (1.5 against 1). Temperature is kept at 1: the authors report that softening adds noise on a hard task.

**2. Regression head — the teacher-bounded loss.** The stated motivation: "the teacher's regression outputs can provide very wrong guidance toward the student model, since the real valued regression outputs are unbounded. In addition, the teacher may provide regression direction that is contradictory to the ground truth direction." So the teacher's output is used as a threshold and never as a target:

```
L_b(R_s, R_t, y) = ‖R_s − y‖²   if ‖R_s − y‖² + m > ‖R_t − y‖²
                 = 0             otherwise
L_reg = SmoothL1(R_s, y) + ν · L_b(R_s, R_t, y),   ν = 0.5
```

In words: the student always pays the ordinary label loss; it pays an additional squared label loss on exactly those samples where it is not yet better than the teacher by the margin m. The gradient always points at the ground truth. The teacher only decides *which samples get extra weight*. The value of m is not given in the main text.

**3. Hints with an adaptation layer.** L2 (or L1) distance between an intermediate teacher layer and the corresponding student layer, after a learned adaptation layer on the student side (a 1 × 1 convolution, or a fully connected layer). The authors find the adapter helps "even when the number of channels in the hint and guided layers are the same".

### Experimental protocol

| Item | As stated |
|---|---|
| Framework | Faster R-CNN |
| Teachers / students | VGG16 (138 M parameters, 283 ms per image), VGG-M (80 M), AlexNet (62 M), Tucker-decomposed AlexNet (11 M, 47 ms) in various pairings; also a same-architecture pair with a half-resolution student |
| Data | PASCAL VOC 2007, KITTI, MS COCO, ILSVRC 2014 detection |
| Baseline | "For student models without teacher's supervision, we train them to the best numbers we could achieve" |
| Metric | mean average precision |
| Runs, variance | single values throughout |

### Results

**Table 4, component study (teacher VGG16, student Tucker; mAP).**

| Component | PASCAL | KITTI |
|---|---|---|
| Student alone | 54.7 | 49.3 |
| **L2 to the teacher's regression output** | **54.6** | **48.5** |
| Teacher-bounded regression loss | 55.9 | 50.1 |
| Soft labels (classification) | 57.4 | 50.8 |
| Soft labels, class-weighted | 57.7 | 51.3 |
| Hints, no adapter | 56.9 | 50.3 |
| Hints with adapter | 58.0 | 52.1 |
| Bounded + weighted soft labels | 58.4 | 51.7 |
| All three | 59.4 | 53.7 |

**Table 1, full method.** Gains of +0.2 to +4.7 mAP for every pair and dataset; larger with a stronger teacher (Tucker student on PASCAL: +2.9 with AlexNet, +3.5 with VGG-M, +4.7 with VGG16) and smaller on the large datasets (COCO at the strict metric: +0.2 to +1.2).

**Table 5, training against test accuracy (Tucker student, VGG16 teacher).**

| | Alone | Distillation | Hint | Both |
|---|---|---|---|---|
| PASCAL train+val | 79.6 | 78.3 | 80.9 | 83.5 |
| PASCAL test | 54.7 | 58.4 | 58.0 | 59.4 |
| COCO train | 45.3 | 45.4 | 47.1 | 49.6 |
| COCO val | 25.4 | 26.1 | 27.8 | 28.3 |

The authors read this as: output distillation "mostly improves the generalization capability" (training accuracy falls, test accuracy rises), whereas hints help *optimisation* (both rise), the student being under-fitted.

### What the authors conclude

Distillation works for detection once each component is adapted; for regression the teacher should bound and not dictate; adapters are necessary for hints; detectors under-fit, and hints relieve that.

### Critical assessment

1. **The paper contains the earliest negative result for scalar output matching in regression, and states it only in passing.** Plain L2 to the teacher's box regression gives 54.6 against 54.7 on PASCAL and 48.5 against 49.3 on KITTI — no gain and a loss. Every later regression-distillation paper that "improves on L2" starts from this observation.
2. **The bounded loss transfers no target information.** Its gradient is the label gradient. The teacher contributes one bit per sample: "are you worse than me (minus a margin)?". It is a teacher-keyed hard-example weighting of the label loss, equivalent to multiplying the label loss on some samples by a constant. The comparison that would show the teacher matters — the same up-weighting keyed by the *student's own* error rank, or by a fixed threshold — is not run.
3. **Its gain is small and unreplicated: +1.2 and +0.8 mAP, single runs, no variance.** The paper says "a 1% improvement in object detection task is considered very significant", which is an assertion about the field's habits, not a statistical statement.
4. **Most of the full method's gain comes from the parts that are not regression distillation:** soft class labels (+3.0 on PASCAL) and hints with an adapter (+3.3). The regression component is the smallest contributor.
5. **The baseline is described as tuned "to the best numbers we could achieve"** — better than most — but there is no record of the tuning budget, and all student-alone numbers are single runs.
6. **The train-versus-test table is the most informative thing in the paper** and is rarely cited: output distillation *lowered* training accuracy while raising test accuracy, the signature of a regulariser; hints raised both, the signature of an optimisation aid for an under-fitted student. That distinction — regularisation or optimisation help, as opposed to transfer of information — is the one our study is built around.
7. **Gains shrink as the dataset grows** (+4.7 on PASCAL, +0.8 to +2.9 on COCO), consistent with a regularisation effect that matters most when data are scarce.
8. **The regression here is four box offsets per proposal inside a detector,** with a classification head trained jointly. Transfer of its conclusions to a single-output time-series regressor is by analogy.

### What it means for our study

- **It fixes how the "teacher-bounded" arm must be described and controlled.** KDnet-RUL and CAKD list a teacher-bounded variant among their baselines, and our design includes it. Since the loss never uses the teacher's value as a target, its proper control is a **teacher-free hard-example weighting**: the same extra label loss applied to samples chosen by the student's own error (for example those above the batch median). If the teacher-keyed and the teacher-free versions perform alike, the teacher is not contributing. We add this control arm to the bounded-loss comparison; it costs one extra configuration.
- **It is the first of several sources showing plain L2 matching of a scalar target does nothing** (compare the blended-label algebra in our problem statement, and reviews 5.2, 5.3). The arm stays in our design as the reference null.
- **The train/test diagnostic is adopted for every arm.** For each method we report training error and validation/test error of the student against the student-alone baseline. Lower training error with lower test error indicates an optimisation aid; higher training error with lower test error indicates regularisation — in which case the regularisation sweep (weight decay, dropout, label noise, early stopping) is the fair comparator.
- **Adapters for feature matching are not optional.** Our FitNets-style arm uses a learned projection on the student side even where dimensions agree, as this paper found necessary (see also review 7.2).
- **Expectation on data size:** gains concentrated on the small datasets suggest that if distillation helps anywhere on C-MAPSS it should be on FD001/FD003 (100 training engines), not on FD002/FD004 (249–260). The published RUL results claim the opposite (largest gains on FD002/FD004). That contradiction is one of the things the controlled comparison is meant to resolve.
- **A margin `m` is a hyperparameter of the bounded loss** whose value neither this paper nor the RUL papers report; we tune it on validation within the equal-budget rule and report the chosen value.

---

## 5.2 Attentive imitation loss — weighting the teacher by its own error (visual odometry)

Saputra, de Gusmão, Almalioglu, Markham, Trigoni. "Distilling Knowledge From a Deep Pose Regressor Network." IEEE/CVF International Conference on Computer Vision (ICCV), 2019, pp. 263–272.

**Read:** whole paper (9 pages of content), all three tables; Figures 4 and 6 from their captions and the text; the supplementary material was not available. **PDF:** `past-papers/5.2_Saputra2019_attentive-imitation-loss.pdf`. **Code:** none.

### What the paper sets out to do

The paper states the regression problem more clearly than any other in the collection: in classification the teacher's soft output carries "the relative similarity of the incorrect predictions"; "this advantage does not exist in the regression problem … both teacher and ground truth label have the same characteristic. Intuitively, we would prefer to minimize S's prediction directly w.r.t. the ground truth labels since the teacher label is plagued with an unknown error distribution." It then compares six ways of combining the label loss and the teacher-imitation loss for a regression network that predicts 6-degree-of-freedom camera motion, and proposes a seventh.

### Method in detail

Notation: student loss `‖p_S − p_gt‖²`, imitation loss `‖p_S − p_T‖²`, teacher loss `‖p_T − p_gt‖²`.

**The alternatives compared.**
1. *Baseline:* student loss only.
2. *Minimum:* per sample, the smaller of student loss and imitation loss.
3. *Additive (the direct analogue of Hinton):* `α·student + (1 − α)·imitation`.
4. *Teacher as upper bound:* `α·student + (1 − α)·imitation`, the imitation term switched on **only where the student is worse than the teacher**. Note the difference from the original bounded loss (review 5.1): there the gated term pulls towards the label; here it pulls towards the teacher.
5. *Probabilistic imitation (Laplace or Gaussian):* the student also predicts a scale σ and minimises `‖p_S − p_T‖/σ + log σ`, learning to discount the teacher where imitation is hard.
6. **Attentive imitation loss (AIL), proposed:**
   `L = (1/n) Σᵢ [ α·‖p_S − p_gt‖²ᵢ + (1 − α)·Φᵢ·‖p_S − p_T‖²ᵢ ]`,
   `Φᵢ = 1 − ‖p_T − p_gt‖²ᵢ / η`, `η = max(e_T) − min(e_T)` over the whole training set.
   The teacher's own error on each training sample, normalised to [0, 1] by the range of teacher errors, sets how much that sample's imitation term counts: imitate the teacher where it is right.

**Attentive hint training (AHT).** FitNets-style matching of one intermediate layer (the teacher's first fully connected layer after its LSTMs; a fully connected layer of the student), with each sample's hint loss multiplied by the same Φᵢ.

**Two stages.** First train the student up to the guided layer with AHT; freeze; then train the remaining layers with AIL. Joint training was tried and found worse.

**Networks.** Teacher: ESP-VO — nine convolutional layers initialised from FlowNet, two LSTM layers, fully connected layers; 33.64 M parameters, 286.9 MB, 87 ms per frame on a Jetson TX2. Students: the teacher with its last convolutional layers and both LSTMs removed and one or two fully connected layers added; from 18.59 M down to 2.37 M parameters (7.05% of the teacher; 7.3 MB; 41 ms). The student's convolutions are also initialised from FlowNet.

### Experimental protocol

| Item | As stated |
|---|---|
| Data | KITTI odometry: sequences 00–08 for training, 09–10 for testing; Málaga for qualitative testing only |
| Training | Adam, 1e-4; dropout 0.25; up to 30 epochs per stage |
| Metrics | RMS relative pose error (translation, rotation) per frame pair; RMS absolute trajectory error (ATE, metres) |
| Validation, selection | not described |
| α and other weights | not given in the main text |
| Runs, variance | single values |

### Results

**Table 3 (student at 7.05% of the teacher's size).**

| Method | Relative error, translation | Relative error, rotation | ATE (m) |
|---|---|---|---|
| Teacher | 0.1197 | 0.2377 | 26.74 |
| Student alone | 0.1367 | 0.1627 | 71.75 |
| "KD": additive imitation, no hints | 0.1875 | 0.1439 | **165.22** |
| Chen's bounded loss + hints | 0.1197 | 0.1416 | 46.23 |
| FitNets: hints + additive imitation | 0.1450 | 0.1409 | 31.96 |
| AHT + AIL (proposed) | 0.1053 | 0.1406 | 29.03 |

**Table 1 (student at 72.88%; ATE in metres).** No hints, student loss 80.84; hints, student loss 65.25; hints, AIL 36.46; attentive hints, student loss 52.32; attentive hints, AIL 32.26. Hint training reduces the student's reconstruction error of the teacher's layer from 0.62 to 0.025.

**Figure 4 (comparison of the blending rules, hints fixed).** AIL best; the two rules that trust the teacher everywhere (minimum; additive) "have inferior performance even if compared to the baseline"; the bounded rule in between; the probabilistic rules good per frame but with more drift.

**Table 2 (distilled students by size; ATE in metres).** 55% → 26.92; 41% → 29.69; 34% → 18.09; 27% → 32.26; 20% → 25.86; 7% → 29.03 (teacher 26.74).

### What the authors conclude

Regression distillation works if the student imitates the teacher "only when we trust" it; with that, a student of 7% of the teacher's size loses 8.6% in trajectory error and runs twice as fast.

### Critical assessment

1. **The paper's most robust finding is negative and agrees with review 5.1:** adding an L2 imitation term to the label loss, with no other device, made the student much worse (ATE 165 against 72 alone). In the blending study the two "trust the teacher" rules were below the baseline. Plain output matching fails in regression in both of the papers that first tried it.
2. **The noise level of the headline metric is as large as the differences claimed.** In Table 2 the distilled student's ATE is not monotone in size: 26.9, 29.7, **18.1**, 32.3, 25.9, 29.0. A student with a third of the teacher's parameters "beats" the teacher by 32% and one slightly smaller is 20% worse. ATE integrates frame-to-frame errors along a trajectory, so one bad turn changes it by tens of metres; with single runs on two test sequences, differences below roughly 10 m carry no information. The margin of the proposed method over FitNets-with-hints (29.0 against 32.0) is inside that band. What survives is the coarse ordering: hints matter a great deal (81 → 65 → 32–36); unweighted imitation without hints is harmful.
3. **The student-alone baseline is weak for a visible reason.** It is the teacher with its recurrent layers cut out, trained for 30 epochs under the teacher's settings, with no tuning described; its reconstruction error of the teacher's layer (0.62 against 0.02) shows it is far from converged to anything similar. The teacher itself has a *worse* rotation error than every student in Table 3 (0.2377 against 0.14–0.16), so "teacher" and "student" are not ordered on all metrics.
4. **Most of the gain is from hints, i.e. from an optimisation aid.** Table 1 shows hints alone, with the plain label loss, moving ATE from 80.8 to 65.3 (or 52.3 with attentive hints); this is the pattern review 5.1 identified as help with under-fitting, not transfer of output information.
5. **What Φ does in practice is reject a few outliers.** It is `1 − e_T/(max − min)`. If the teacher's training errors are heavy-tailed (Fig. 2 of the paper shows they are), nearly all samples have Φ close to 1 and a handful near the maximum error have Φ near 0. AIL is then "additive imitation, minus the samples where the teacher is badly wrong". Why that alone should turn the worst rule into the best is not analysed; the comparison in Fig. 4 was run with hint pre-training in place, whereas the catastrophic "KD" row of Table 3 was run without it, so the two effects are not separated.
6. **Φ is computed from training-set teacher errors.** A teacher that has fitted its training data has small errors there, which (a) makes Φ uninformative and (b) means the imitation target is nearly the label. Neither is discussed.
7. **The "upper bound" baseline here is not Chen et al.'s loss** (it pulls towards the teacher, not the label), yet it is labelled as theirs. Two different losses now circulate under one name.
8. **Hyperparameters (α, the hint weight) and any validation procedure are absent from the main text.**

### What it means for our study

- **It gives the standard statement of why scalar regression is the hard case for distillation**, and two of the arms in our design (attentive imitation; hints). Both are cited by the RUL papers.
- **For C-MAPSS, Φ has a specific and predictable shape.** A teacher's training error is largest in early life, where the capped label is a constant that the sensors cannot yet distinguish, and smallest near failure. AIL therefore amounts to *imitating the teacher near end of life and ignoring it on the plateau*. A teacher-free loss with the same shape — a weight that rises as the true RUL falls below the cap — is the right control: if a fixed RUL-dependent weighting of the label loss does as well as AIL, the teacher's values are not what helps. We add this control beside the AIL arm (one extra configuration, analogous to the hard-example control for the bounded loss in review 5.1).
- **Φ must be computed on data the teacher did not fit.** We compute teacher errors for the weighting out-of-fold (teachers trained on the training engines, errors measured on held-out engines by cross-fitting), or state plainly that in-sample errors were used and what their distribution looked like. This also applies to any "teacher confidence" scheme.
- **Two "teacher-bounded" losses must be distinguished in our write-up:** label-pull (Chen et al., review 5.1) and teacher-pull (this paper's Eq. 4–5). KDnet-RUL's "teacher-bounded" baseline does not say which it implements. We run the label-pull form as the named arm and note the other.
- **Hints dominate; outputs do little.** Across reviews 5.1 and 5.2 the consistent positive effect comes from intermediate-layer matching in an under-fitted student. Our analysis therefore reports, for feature-level arms, the student's *training* error against the baseline (optimisation help shows up there), and runs the longer-training control: the student alone, trained with the same total number of gradient steps as the two-stage procedure.
- **A lesson on evaluation noise:** a table in which a method's error is non-monotone in model size by ±30% is a table of single noisy draws. Our size sweep reports intervals at every size.

---

## 5.3 Teacher outlier rejection — the teacher as a label-noise filter, tested with 100 repetitions

Takamoto, Morishita, Imaoka. "An Efficient Method of Training Small Models for Regression Problems with Knowledge Distillation." arXiv 2002.12597v1, 28 February 2020 (NEC; a version appeared at IEEE MIPR 2020).

**Read:** whole paper (6 pages of content), all three tables. **PDF:** `past-papers/5.3_Takamoto2020_teacher-outlier-rejection.pdf`. **Code:** none.

### What the paper sets out to do

The paper starts from a property of regression that the earlier work (reviews 5.1, 5.2) did not address: continuous labels always carry annotation or measurement error. It proposes that the useful role of a teacher in regression is to identify training samples whose labels are probably wrong, and to offer its own prediction as a cleaner label, relying on the observation that deep networks fit clean, easy data before they memorise noise.

### Method in detail

**1. Teacher outlier rejection (TOR) loss.**

```
L_TOR = ‖R_s − t‖²           if |t − R_t| < ε      (label and teacher agree: use the label)
      = f(R_s − R_t)          otherwise             (they disagree: follow the teacher, weakly)
```

with `f(x) = √x` "to reduce effects from noise data" (the paper notes that setting the term to zero is also possible). The threshold comes from asking where, under Gaussian noise of scale σ, fewer than about η samples per batch of size B are expected: `ε = σ·√(−2 ln(η√(2π)/B))`, with σ estimated robustly as 1.4826 × the median absolute deviation of (label − teacher prediction) and η "around unity".

**2. Two-headed student.** One head is trained with L_TOR; a second head is trained to reproduce the teacher's output with an L1 loss (L_D). Total loss `c_TOR·L_TOR + c_D·L_D`. **The final prediction is the average of the two heads.**

### Experimental protocol

| Item | As stated |
|---|---|
| Toy task | fit a sinusoid from 10⁵ samples; Gaussian label noise of standard deviation 0, 0.5, 1, 3, 5; teacher: one hidden layer of 150 units; student: 40 units; batch 1,000, dropout 0.5, 100 epochs |
| Image tasks | MPIIGaze gaze angle (2 × 10⁴ images per training) and Multi-PIE head pose (10⁴ images), with added label noise of 0 to 10; wide-ResNet-like teacher with 80 channels, students with 20 or 40 |
| Repetitions | **100 trials** per cell on the toy task (mean ± sd); **10 trials** on the image tasks (means only), with the same ten initialisations reused across methods |
| Comparators | student with L1; student with MSE; teacher matching only (L_D); TOR only; L1 + the teacher-bounded loss of review 5.1; a robust (Tukey) loss |
| Hyperparameters | `(c_TOR, c_D)` and η are set differently for different noise levels and datasets: (1, 1) or (10, 1) on the toy task, (1, 25) or (1, 10) on images; η = 1 or 2. How they were chosen is not stated |

### Results

**Table 2, sinusoid (mean absolute error × 10², mean ± sd over 100 trials).**

| Label noise | Teacher | Student, L1 | Student, MSE | Full method | Teacher-matching only | TOR only | L1 + bounded |
|---|---|---|---|---|---|---|---|
| 0 | 2.2 | 6.9 ± 1.3 | 7.2 ± 1.4 | 7.0 ± 1.2 | 7.8 ± 1.2 | 6.9 ± 1.2 | 7.2 ± 1.5 |
| 0.5 | 1.8 | 7.1 ± 1.2 | 7.3 ± 1.2 | 7.0 ± 1.2 | 7.3 ± 1.2 | 7.2 ± 1.1 | 7.3 ± 1.2 |
| 1 | 2.7 | 7.4 ± 1.2 | 7.5 ± 1.2 | 7.5 ± 1.3 | 7.8 ± 1.2 | 7.3 ± 1.2 | 7.6 ± 1.1 |
| 3 | 3.6 | 9.1 ± 1.3 | 8.4 ± 1.4 | 8.0 ± 1.3 | 9.4 ± 1.2 | 8.4 ± 1.4 | 9.1 ± 1.3 |
| 5 | 5.0 | 9.7 ± 1.5 | 8.3 ± 1.5 | 8.4 ± 1.5 | 9.4 ± 1.2 | 8.3 ± 1.4 | 9.5 ± 1.2 |

**Table 3, images (mean absolute error in degrees, mean of 10 trials).**

| Dataset, noise, width | Teacher | Student L1 | Student MSE | Full | Teacher-matching only | TOR only | L1 + bounded |
|---|---|---|---|---|---|---|---|
| MPIIGaze, 0, 20 | 1.171 | 1.648 | 1.664 | 1.621 | 1.620 | 1.654 | 1.640 |
| MPIIGaze, 5, 20 | 1.383 | 1.712 | 1.714 | 1.669 | 1.664 | 1.718 | 1.710 |
| MPIIGaze, 10, 20 | 1.764 | 1.838 | 1.802 | 1.729 | 1.748 | 1.804 | 1.832 |
| MPIIGaze, 5, 40 | 1.381 | 1.503 | 1.482 | 1.453 | 1.484 | 1.485 | 1.503 |
| Multi-PIE, 5, 20 | 1.296 | 1.899 | 1.978 | 1.869 | 1.919 | 1.960 | 1.945 |
| Multi-PIE, 10, 20 | 2.009 | 2.186 | 2.201 | 2.095 | 2.179 | 2.188 | 2.191 |

### What the authors conclude

"Consistent improvement in accuracy regardless of the annotation error level"; a teacher can serve "as a new annotator and an outlier detector"; learning the teacher's prediction "is very effective when the label is contaminated".

### Critical assessment

1. **On the toy problem, with 100 repetitions, there is no effect of any distillation variant when labels are clean or nearly clean.** At noise 0, 0.5 and 1 every method lies between 6.9 and 7.8 with standard deviations of 1.2–1.5; the best "method" is the plain L1 student or within 0.1 of it. Matching the teacher alone is the *worst* column at four of five noise levels. The teacher-bounded loss is never better than plain L1. This is the best-powered experiment on scalar regression distillation in our collection, and for clean labels it is a null.
2. **The null holds despite a threefold teacher–student gap.** The teacher's error is 2.2 against the student's 6.9. A much better teacher is available and the student cannot use it: the 40-unit student is limited by its own capacity or optimisation, not by the quality of its targets. A large gap is therefore not a sufficient condition for distillation to help.
3. **With heavy label noise the gain is over L1 only, not over MSE.** At noise 3 the full method is 8.0 against 8.4 for the MSE student (0.3 standard deviations; with 100 trials about two standard errors); at noise 5 it is 8.4 against 8.3. The apparent large improvements (9.1 → 8.0; 9.7 → 8.4) are against the L1 baseline, which is simply the wrong loss for Gaussian noise. The paper names L1 "the baseline".
4. **On images the improvements are 1.5–6%, reported without standard deviations** although ten trials were run. They grow with the injected noise (1.6% at noise 0, 5.9% at noise 10 on MPIIGaze), which fits the label-denoising account. At the highest noise the student beats the teacher (1.729 against 1.764), which the authors attribute to the smaller model over-fitting less.
5. **The method's own hyperparameters change with the noise level and dataset** (loss weights from 1:1 to 1:25; η of 1 or 2), with no description of how they were chosen and no comparable tuning of the baselines.
6. **The final prediction averages two heads.** A two-headed student is a small ensemble; part of the full method's edge over either single-head variant may be variance reduction. The control — two heads both trained on labels, averaged — is missing.
7. **The TOR loss as written is not well defined** (`√` of a signed difference); presumably the absolute value is meant.
8. **The mechanism requires that the teacher has not memorised the noisy labels.** That depends on the teacher's regularisation and stopping point, which are not examined; a teacher trained to convergence on noisy labels reproduces them and filters nothing.
9. **Strengths.** The only paper in Part 5 with enough repetitions to see a null; honest reporting of the toy table, including columns where its own components lose; a clear and testable account of *when* a teacher should help in regression (noisy labels) and *how* (as a denoiser).

### What it means for our study

- **It supplies the most plausible mechanism by which distillation could help RUL, and that mechanism is not "knowledge transfer".** C-MAPSS labels are a convention: a constant cap followed by a straight line to failure. In early life the sensors carry little information about the label; around the knee the true onset of degradation differs from engine to engine, so the piecewise-linear label is systematically wrong for many windows. In this paper's terms the labels are noisy, with structured noise. A teacher's predictions are a smoothed version of those labels — closer to what the inputs can support. Training a student on them is training on **denoised labels**. If that is what helps, it can be had without a teacher: label smoothing around the knee, a robust loss (Huber), a self-distillation round from the student's own early-stopped predictions, or an EMA mean-teacher (the LDT-KD arm of review 1.1). This is the core of our H2/H3 and the reason the teacher-free arms are in the design.
- **A direct test follows, and we add it to the boundary analysis:** inject or remove label noise. (a) With labels made cleaner — for example by using the per-engine degradation onset where it can be estimated, or on N-CMAPSS the health-state flag — the benefit of distillation should shrink. (b) With extra noise added to training labels, it should grow. A dose–response of the distillation gain against label noise is cheap on FD001 and distinguishes denoising from other explanations.
- **Expect nulls for scalar matching under clean labels, even with a strong teacher.** The toy table predicts it; so does the blended-label algebra. Our reference arm (L2 to the teacher) is expected to be equivalent to the baseline, and the equivalence test is how we will say so.
- **A large teacher–student gap is necessary, not sufficient.** Gate G3 verifies the gap; the size sweep then asks whether the student can use it.
- **Use the right loss for the baseline.** Student-alone baselines are trained with MSE (and the Huber control), not L1, so that a gain is not an artefact of a mismatched baseline loss.
- **The two-head averaging trick motivates one control already in our plan** (ensemble of students) and one more that is nearly free: a two-headed student with both heads on labels.
- **Power.** One hundred trials resolved 0.4 on a standard deviation of 1.3. Our ten paired seeds will not resolve effects below roughly a third of a standard deviation unless pairing removes most of the variance; the plan's sequential rule (add seeds where the interval straddles the margin) is the remedy.

---

## 5.4 Repeated self-distillation in linear regression — distillation as a spectral filter

Pareek, Du, Oh. "Understanding the Gains from Repeated Self-Distillation." arXiv 2407.04600v1, 5 July 2024 (NeurIPS 2024).

**Read:** the main paper in full (11 pages: all five theorems, their proof sketches, the experiments and Table 1); of the appendices, B (choice of norm), C (parametrisation of multi-step distillation), K (choosing the mixing weights) and L (experimental details) were read in full, and the detailed proofs in D–I were followed at the level of statement and structure. **PDF:** `past-papers/5.4_Pareek2024_repeated-self-distillation.pdf`. **Code:** not stated.

### What the paper sets out to do

Self-distillation — a student with the *same* architecture as its teacher, trained on the same data — is often reported to beat the teacher, and to keep improving when repeated. No "dark knowledge" from a bigger model can explain that. The paper asks how large the gain from repeating self-distillation can be, in the one setting where everything is computable: fixed-design linear regression with ridge estimators.

### Setting and method

**Model.** `Y = Xᵀθ* + η`, noise variance γ², n samples, d dimensions. Baseline: ridge, `θ̂(λ) = (XXᵀ + λI)⁻¹ X Y`. Excess risk is measured in the norm of the sample covariance.

**One step of self-distillation.** The student minimises `ξ·‖teacher predictions − Xᵀθ‖² + (1 − ξ)·‖Y − Xᵀθ‖² + λ‖θ‖²`. The paper writes the solution two ways (Eqs. 5–6):

- as ridge fitted to a **new label**, `ξ·(teacher prediction) + (1 − ξ)·Y`;
- as the ordinary ridge estimator multiplied by a **pre-conditioner**, `[(1 − ξ)I + ξ·Ω⁻¹XXᵀ] · θ̂(λ)`, with Ω = XXᵀ + λI.

The mixing weight **ξ is any real number**, not confined to [0, 1]; the objective stays convex for every ξ.

**k steps.** Each student becomes the next teacher, with its own ξ. The result (Eq. 8) is again ridge times a pre-conditioner, now a polynomial of degree k in `Ω⁻¹XXᵀ`. In the eigenbasis of the data, ridge shrinks direction j by the factor `s_j²/(s_j² + λ)`; k-step self-distillation multiplies that by a degree-k polynomial in the same factor, with k free coefficients. **Self-distillation changes how much each spectral direction is shrunk, and nothing else.**

### Results (theory)

| Statement | Content |
|---|---|
| **Theorem 1** | There are problem families (distinct singular values; θ* aligned with one eigenvector) on which r-step self-distillation, r = rank(X), has excess risk at most γ²/n, while ridge with its best λ and one-step self-distillation with its best (λ, ξ) both have excess risk of order r·γ²/n. The separation is a factor of r, up to d. |
| **Remark 4.1** | The gain is a reduction of **variance**. |
| **Theorem 2** | If all non-zero singular values of X are equal, no number of steps beats ridge. |
| **Theorem 3** | If θ* is equally aligned with every eigenvector, no number of steps beats ridge. |
| **Theorem 4 and Lemma 4.1** | Any estimator of the form "spectral filter in the data's eigenbasis × XY" has excess risk at least `(γ²/n) Σ_j ⟨θ*,u_j⟩² / (⟨θ*,u_j⟩² + γ²/s_j²)`. The optimal filter shrinks each direction according to its own signal-to-noise ratio. With distinct singular values, r steps of self-distillation can realise that optimal filter exactly; more steps add nothing. |
| **Theorem 5** | The excess risk is a quadratic function of the (re-parametrised) mixing weights, so the best weights for a given λ can be found from a few validation evaluations instead of a grid search. |

### Experiments

**Synthetic (d = r = 4).** Each additional step lowers the best achievable excess risk when the two conditions of Theorem 1 hold; when either is violated, extra steps give little or nothing (Fig. 3).

**Three UCI regression datasets, linear models.** λ chosen on a validation split for each estimator; ξ from the quadratic fit of Theorem 5; test MSE on a held-out split.

| Dataset | Ridge | One step | Two steps | Chosen mixing weights |
|---|---|---|---|---|
| Air Quality | 2.01 | 1.99 | 1.06 | ξ = −4.1; (−0.9, −16.2) |
| Airfoil | 1.34 | 1.22 | 1.19 | ξ = 66.5; (−1.8, −7.8) |
| AEP | 0.62 | 0.62 | 0.63 | ξ = 0.1; (−2.4, −2.3) |

### What the authors conclude

Repeated self-distillation "can use data more effectively"; the gain can be as large as a factor of d; it is obtained "at the cost of introducing additional hyperparameters and setting them to their optimal values".

### Critical assessment

1. **The paper proves, in the linear case, that output distillation is a regulariser and nothing more.** The student's solution is the ridge solution with a different spectral shrinkage. No information enters that was not in (X, Y, λ). Its Eq. 5 is, in matrix form, the blended-label identity our problem statement derives for the scalar loss used by the RUL papers.
2. **The gain is over a deliberately restricted baseline.** Ridge has one knob and shrinks every direction by a fixed formula. The optimal per-direction filter (Lemma 4.1) can be reached by any regulariser with enough freedom: a general Tikhonov penalty, principal-component truncation, or per-direction penalties. Self-distillation is one roundabout way of adding k knobs to the filter. Theorems 2 and 3 say the same from the other side: where ridge's one knob is already enough (isotropic data, or evenly spread signal), distillation gives nothing. So the theory supports "distillation helps when the baseline's regularisation family is too poor for the problem", not "distillation helps".
3. **The useful mixing weights are not distillation in the usual sense.** In every case where the real-data experiments show a gain, the chosen ξ lies outside [0, 1]: −4.1, 66.5, −16.2, −7.8. A negative ξ pushes the student *away* from the teacher's predictions; a ξ of 66 extrapolates far beyond them. The one in-range value (0.1, on AEP) gives no gain. The paper says ξ is unrestricted, and cites earlier work for the fact that the optimum can lie outside the unit interval, but does not remark that its own gains all come from there. Conventional distillation, with a weight between 0 and 1, is a convex blend of label and teacher and corresponds to a narrow sub-family of filters.
4. **The empirical evidence is thin:** three datasets, linear models, one train/validation/test split each, no repetition and no intervals. The headline "47%" is one number on one split, and comes with ξ₂ = −16.2, a setting in which the estimator is very sensitive to estimation error in the weights. On the third dataset two-step distillation is slightly *worse* than ridge.
5. **Fixed design, same λ for teacher and student, n > d.** The theorems do not cover random design, over-parametrised models, or a student smaller than the teacher. The authors state the fixed-design limit.
6. **The conditions for a large gain are restrictive:** signal concentrated in one eigendirection and well-separated singular values. As singular values approach each other the required weights blow up (their Fig. 4), i.e. the procedure becomes ill-conditioned exactly where the data are close to the no-gain case.
7. **Strengths.** Exact, closed-form results; necessity of the assumptions shown, not only sufficiency; a lower bound that tells the reader what any such method can achieve; honest reporting of the dataset where nothing is gained.

### What it means for our study

- **It is the theoretical basis of our regularisation-equivalence hypothesis.** In linear regression, matching a teacher's outputs with weight ξ is identical to training on a blended label and identical to changing the spectral filter of the fit. The prediction for networks is that whatever output-level distillation achieves for an RUL student should also be achievable by tuning the student's own regularisation (weight decay, early stopping, dropout, label smoothing) over a family at least as rich. The plan's regularisation sweep on the student-alone baseline is the direct test; this paper says what result to expect and why.
- **It predicts where output distillation can and cannot help.** Gains need (a) a baseline whose regularisation is mis-matched to the problem's spectrum and (b) signal concentrated in few directions. C-MAPSS sensor windows are highly collinear (a few principal directions carry the degradation trend), which is the favourable case for *some* spectral re-weighting — and equally the case in which a well-tuned weight decay or early-stopping point changes results substantially. This is why the baseline's tuning budget is the crux.
- **A cheap diagnostic we add: sweep the mixing weight beyond [0, 1].** The RUL papers fix α at 0.7–0.9. If the theory carries over, the validation error as a function of α is roughly quadratic (Theorem 5) and its minimum need not lie in [0, 1]. On the pilot we evaluate α ∈ {−0.5, 0, 0.5, 1, 1.5} for the scalar-matching arm. A minimum at or near 0 says the teacher adds nothing; a minimum outside [0, 1] says the "teacher" is functioning as a correction term, not a target; a flat curve says the arm is inert.
- **Self-distillation is the right teacher-free comparator, and "repeat it" is a free extension.** The born-again arm (BAN) in our design is one step; this paper is the reason a second generation is worth one extra configuration, and also the reason not to expect much from it unless the first step already helps.
- **The size of the possible gain is bounded by variance.** The mechanism is variance reduction. With ten seeds we measure the student's seed variance directly; an arm that helps through this channel should reduce the across-seed standard deviation as well as the mean error, and an ensemble of students — the plain way to cut variance — is the comparator already in the plan.
- **Limits of the transfer:** the result is for linear models with identical teacher and student. It does not cover a large teacher and a small student (review 5.6 does), nor feature-level transfer. We cite it for the output-level arms only.

---

## 5.5 Optimal self-distillation in ridge regression — "a cheap correction for a mis-regularised teacher"

Dang, Patil, Rinaldo. "Optimal Unconstrained Self-Distillation in Ridge Regression: Strict Improvements, Precise Asymptotics, and One-Shot Tuning." arXiv 2602.17565v1, 19 February 2026 (University of Texas at Austin).

**Read:** the main paper in full (21 pages: Sections 1–6, every theorem, proposition and corollary, Tables 1–2, the captions and discussion of Figures 1–11); from the 57-page supplement, the experiment details (F.1–F.3), the additional real-data comparisons (E.1–E.3, including the constrained-weight experiment), and the statements of the lemmas used for the extensions; the random-matrix proofs (B, C) were followed at the level of structure. Table 2's tick marks, lost in text extraction, were read from a rendered image. **PDF:** `past-papers/5.5_Dang2026_optimal-self-distillation-ridge.pdf`. **Code:** public (github.com/hhd357/optimal_self_distillation_ridge).

### What the paper sets out to do

Three questions about self-distillation (same model class, same data): (Q1) when does the best-mixed student strictly beat its teacher, and by how much; (Q2) can self-distillation from a badly tuned teacher approach a well-tuned teacher; (Q3) how can the mixing weight be chosen without a grid search. All three are answered completely for ridge regression, without assuming the data follow a linear model.

### Setting

- **Teacher:** ridge with penalty λ, fitted on (X, y).
- **Pure-distilled predictor:** ridge with the same λ fitted on (X, teacher's fitted values).
- **Self-distilled student:** ridge fitted with the loss `(1 − ξ)·‖y − Xβ‖² + ξ·‖ŷ_teacher − Xβ‖²`. Because ridge is linear in the response, the student is **exactly the affine combination** `(1 − ξ)·teacher + ξ·pure-distilled` (Eq. 4), and equivalently ridge on the blended label `(1 − ξ)y + ξŷ`.
- **ξ ranges over all real numbers.** ξ = 0 is the teacher; ξ = 1 is pure distillation.
- **Risk:** any squared prediction risk, conditional on the training data; the test distribution may differ from the training distribution.

### Results

**Structural results (no distributional assumptions).**

| Result | Statement |
|---|---|
| **Proposition 2.1** | The risk is a quadratic in ξ. The optimum is `ξ* = (R − C)/D` and the optimal risk `R*_sd = R − (R − C)²/D`, where R is the teacher's risk, C the covariance of teacher and pure-distilled residuals, and D the mean squared difference between the two predictors. |
| **Theorem 2.2 (sign rule)** | `ξ*(λ) = −(λ/2)·R′(λ)/D(λ)` and `R*_sd(λ) = R(λ) − (λ²/4)·R′(λ)²/D(λ)`. The student strictly improves on the teacher **if and only if the teacher's risk has non-zero slope in λ**, i.e. the teacher is not at a stationary point of its own regularisation path. The sign of ξ* is opposite to the slope: **ξ* > 0 when the teacher is under-regularised; ξ* < 0 when it is over-regularised.** |
| **Consequence** | At the teacher's best λ, R′ = 0, so ξ* = 0 and **self-distillation gives exactly nothing.** |
| **Proposition 2.3 (curvature test)** | The *global* minimum over λ of the self-distilled risk is strictly below the global minimum of ridge if `D(λ*) < (λ*²/2)·R″(λ*)`. This is a sufficient condition and can fail. |

**Three regimes of the optimal weight.** 0 ≤ ξ* ≤ 1: interpolation between labels and teacher; ξ* > 1: "anti-learning" (a negative weight on the labels; occurs with a strongly under-regularised teacher and noisy labels); ξ* < 0: "pro-learning" (move away from an over-shrunk teacher).

**Proportional asymptotics (Theorem 3.1).** With n, p → ∞ at fixed p/n, general covariance, and no well-specified model, exact deterministic limits for the teacher risk, the pure-distilled risk, their covariance, ξ* and the optimal student risk. For an isotropic random signal (Corollary 3.2) the picture is exact: the student beats the teacher at every λ except the optimal `λ* = γσ²/r²`, where they coincide, and ξ* changes sign exactly there.

**Extreme teachers (Proposition 3.3).** In the isotropic case, where optimally tuned ridge is Bayes-optimal, the best self-distilled student of a grossly under- or over-regularised teacher (λ → 0 or λ → ∞) comes very close to the optimum for many (signal-to-noise, p/n) combinations — within 0.01% in one quoted case.

**One-shot tuning (Theorem 4.1).** ξ* and the student's risk can be estimated consistently from the training data alone, by generalised cross-validation applied to the teacher and pure-distilled residuals. No hold-out, no grid.

**Extensions.**
- *Multiple rounds* (Proposition 5.1): if each round uses its own optimal weight and the previous student as teacher, risk never increases with rounds. A variant anchored to the original labels can get worse.
- *Fresh unlabelled inputs* (Theorem 5.2): in the isotropic setting, with as many fresh points as training points, distilling on the **same** inputs is at least as good as distilling on fresh ones. "This result is somewhat counterintuitive … the gains characterized in the main paper are intimately tied to self-distillation on the same data."
- *Other smoothers* (Theorem 5.3): the sign rule holds for generalised (Tikhonov) ridge and for kernel ridge.

### Experiments

| Data | Setting | Outcome |
|---|---|---|
| BlogFeedback (n = 2,619, p = 280) | 5%/95% split | student below teacher at every λ away from the optimum; curvature test holds; lower global minimum |
| Communities and Crime (n ≈ 99–398, p = 99) | 20%/80% split | improvement at every non-optimal λ; curvature test fails; **no global gain** |
| CIFAR-10 on frozen ResNet-18 features (n = 2,000, p = 5,120) | squared loss on one-hot labels | same; **no global gain** |
| Air Quality (n = 5,175, p = 8) | sequential 70/30 split (distribution shift) | curvature test holds; "substantially smaller global minimum"; ξ* reaches the hundreds to over a thousand |

Synthetic curves (30 simulations) match the asymptotic formulas closely at n = 400, p = 200. With ξ restricted to [0, 1] (supplement, Fig. 16) the student's risk curve "mostly overlaps with either the original ridge or the pure-distilled ridge curves"; in the over-regularised half of the path the constrained student cannot improve at all.

### What the authors conclude

"At least in ridge-type problems, optimal self-distillation acts as a cheap and tractable correction for a mis-regularized teacher using the teacher's own fitted values to move along the regularization path in a direction determined by the risk slope."

### Critical assessment

1. **This is the sharpest available statement of what output distillation does in regression, and it is unflattering to the usual account.** The student is an affine combination of two members of the same regularisation family. The whole benefit is a move along the regularisation path. It vanishes when the teacher's penalty is already right. Nothing resembling knowledge is transferred; the result holds for any squared risk and without modelling assumptions.
2. **The practical reading is the reverse of the paper's enthusiasm.** "Strict improvement at every non-stationary λ" means: if you have not tuned λ, distillation partly repairs that. The alternative repair is to tune λ. In two of the four real datasets the tuned teacher is not beaten at all; in the other two the gain appears with weights far outside any conventional range.
3. **Conventional distillation (weights in [0, 1]) is the weak special case.** The paper's own figure with the constraint shows the student pinned to the teacher or to the pure-distilled curve. With an over-regularised teacher the correct weight is negative, and the constrained student gains nothing. Published RUL distillation uses 0.7–0.9.
4. **The real-data risk curves use an oracle weight.** The supplement states that in the main figures "the optimal mixing parameter is computed … where R, R_pd and C are calculated using the test data". The curves are therefore upper limits on what self-distillation could deliver; the one-shot estimate is plotted beside them and tracks well in some panels and less well under the train/test shift of Air Quality.
5. **Very large optimal weights (hundreds to 1,600 on Air Quality) signal ill-conditioning.** ξ* = (R − C)/D blows up as D → 0, i.e. as teacher and pure-distilled predictor coincide (small λ). An estimator that multiplies a tiny difference by 1,000 is not something to deploy; the gain there is fragile.
6. **Limits of scope.** Teacher and student are the same model class with the same penalty; the loss is squared; the estimator is linear in the response. A smaller student (compression), a neural network, and early stopping as the regulariser are all outside the theorems. The authors say so and pose the extension as open. Review 5.6, by the same authors, lets the student have a different penalty and different inputs; review 5.7 treats a student of lower capacity.
7. **The fresh-data theorem is narrow** (isotropic, as many fresh points as labelled ones) but points against a common intuition, and the authors flag the regime of abundant unlabelled data as open.
8. **Strengths.** Distribution-free structural identities; exact asymptotics checked by simulation; the necessity of going outside [0, 1] demonstrated; honest tabulation of where no global gain occurs; public code.

### What it means for our study

- **It states our H2 as a theorem for the linear case:** output-level distillation is equivalent to moving the student along its regularisation path, and helps only to the extent that the student-alone baseline is mis-regularised. The test implied for networks is the one in our plan: sweep the student-alone baseline's regularisation (weight decay, dropout, early-stopping point) with the same budget as the distilled arm, and see whether the gap closes. If the published gains come from under-tuned baselines, it will.
- **The sign rule gives a concrete, falsifiable diagnostic.** For the scalar-matching arm we fit validation error as a quadratic in the mixing weight α over a range that includes negative values and values above 1 (the pilot grid in review 5.4). Then:
  - optimum near 0 → the baseline is at a stationary point; distillation is inert;
  - optimum clearly positive → the baseline is under-regularised, and more regularisation of the baseline should do the same job;
  - optimum negative → the baseline is over-regularised (plausible for a 9k-parameter student with dropout 0.5, as in CAKD), and *less* regularisation should do the same job.
  In each case the prediction is checked against the regularisation sweep. Agreement between the two is the evidence for the mechanism.
- **It explains how three papers from one group can report such different student-alone baselines and such different gains** (reviews 1.1, 1.2, 1.7): the gain is a function of how far the baseline's configuration is from its own optimum, which differs with batch size, dropout and training length.
- **It weakens the case for a function-matching or mixup arm on fresh inputs.** If distilling on the same inputs dominates distilling on fresh ones in the tractable case, extra synthetic inputs are not an obvious win. We keep the mixup arm, as a test of the classification-derived claim (review 6.3), and expect less from it than that literature suggests.
- **Multi-round self-distillation must chain from the previous student** (not re-anchor to the labels) to be guaranteed not to hurt; our optional second BAN generation follows that form.
- **Its closing sentence names our open question:** "how much of this regularization path geometry persists beyond ridge regression, including … more general learners". A controlled, multi-seed neural experiment on a regression benchmark, with a regularisation-matched baseline and an unconstrained mixing weight, is a direct empirical answer for one domain. This is a positioning point for the paper.
- **Caveat we carry:** the theory is for identical teacher and student classes. For the compression case (large teacher, small student) the theory in our collection is review 5.7, and the evidence is our own size sweep.

---

## 5.6 Prediction-only distillation — a student trained on the teacher's outputs alone, on fresh inputs

Dang, Patil, Rinaldo. "Prediction-Only Distillation in Linear and Logistic Regression." arXiv 2607.15450v1, 16 July 2026 (University of Texas at Austin; the sequel to review 5.5).

**Read:** the main paper in full (20 pages: Sections 1–7, every proposition, corollary and theorem, Table 1, the captions and discussion of Figures 1–7); from the supplement, the additional real-data figures and tables (Section I: Figures 8–13, Tables 2–12) and the experimental details (Section J); proofs were followed at the level of statement. **PDF:** `past-papers/5.6_Dang2026_prediction-only-distillation.pdf`. **Code:** not stated in the pages read.

### What the paper sets out to do

Review 5.5 assumed the student is retrained on the teacher's own training data, labels included. Often those data are gone and only the trained predictor can be queried. The paper asks: with **no labelled training data**, only a teacher that can be queried and a supply of fresh unlabelled inputs (possibly from a different distribution), can the teacher be improved?

### Setting

- **Teacher:** ridge with penalty λ_t on labelled data that are no longer available. λ_t need not be known.
- **Pure-distilled (PD) student:** ridge with its own penalty λ_s, trained on fresh inputs X̃ **labelled only by the teacher's predictions**. This is distillation with the label term switched off (mixing weight 1 in the usual loss).
- **Prediction-mixed predictor (PMSD):** `(1 − ξ)·teacher(x) + ξ·PD-student(x)`, ξ any real number. The deployed predictor is an affine combination of the two models' outputs — both must be kept.
- **Risk:** squared prediction risk on the teacher's original distribution.

### Results

| Result | Statement |
|---|---|
| **Proposition 3.1** | The same quadratic identity as in review 5.5: `ξ* = (R − C)/D`, `R* = R − (R − C)²/D`; hence the optimally mixed predictor is never worse than the better of teacher and PD student. |
| **Theorem 3.2** | Exact deterministic limits of the teacher risk, PD risk and their covariance when the three sizes (labelled, unlabelled, dimension) grow in proportion, for general covariance of the labelled and of the fresh inputs. |
| **Propositions 4.1–4.2** | The mixed predictor strictly improves on the teacher for all but finitely many pairs (λ_t, λ_s). |
| **Corollary 4.3(a)** | In the isotropic case the only teacher that cannot be improved is the **optimally tuned** one, `λ_t* = γ_t σ²/r²`. |
| **Corollary 4.4** | With as much fresh data as labelled data and equal penalties, the sign rule of review 5.5 reappears: the optimal weight has the sign opposite to the slope of the teacher's risk in λ. |
| **Corollary 4.5** | Fresh inputs drawn from an *isotropic Gaussian* — unrelated to the real data distribution — still give strict improvement for almost every λ_t. |
| **PD student alone** | "Although the PD student can outperform the teacher, such gains are not guaranteed"; when the teacher is over-regularised "the PD student cannot improve upon it and may perform worse" (citing Moniri and Hassani 2025; shown in their Fig. 2). |
| **Section 4.3** | At fixed penalties the optimal risk is **not monotone in the amount of fresh unlabelled data**: more unlabelled data can make the mixed predictor worse (the risk is unimodal in p/n_s). |
| **Section 5 and Theorem 5.1** | The optimal weight **cannot be identified from unlabelled data and teacher queries alone** — two response models with weights 0 and 1 are indistinguishable. A small independent *labelled* calibration set identifies it consistently, with no refitting. |
| **Theorems 6.1–6.3 (logistic regression, noisy hard labels from the teacher)** | A PD student corrects some of the teacher's label errors by "label averaging among highly correlated instances"; beyond a noise threshold it cannot; mixing with a weight above 1 extrapolates the correction and can recover all labels, even when the teacher is wrong on more than half. |
| **Section 7.2** | "Fresh unlabeled data need not recover information lost in the teacher, regardless of the fresh sample size." In the isotropic case the method "generally cannot attain the optimal ridge risk or outperform the optimally tuned teacher". In a one-spike covariance model with more dimensions than labelled samples, fresh unlabelled data *can* beat the best same-data self-distillation. |

### Experiments

**Regression (UCI BlogFeedback, n_t = 2,619, n_s = 5,240, p = 280; Communities and Crime, n_t = 400, n_s = 800, p = 99).** Across the teacher's penalty path, the PD student is better than the teacher on one side and worse on the other; the mixed predictor with the oracle weight lies below both. With isotropic-Gaussian fresh inputs the optimal weights reach −40 (BlogFeedback) and −400 (Communities and Crime).

**Classification by linear probing on frozen ResNet-34 features, corrupted training labels (Table 1: CIFAR-100, 20% hierarchical corruption; accuracy %).**

| λ | 10⁻⁴ | 10⁻³ | 10⁻² | 10⁻¹·⁵ | 10⁻¹ | 10⁻⁰·⁵ | 1 |
|---|---|---|---|---|---|---|---|
| Teacher | 52.8 | 52.9 | 54.0 | 56.1 | **57.7** | 50.4 | 35.9 |
| PD student | 53.1 | 55.0 | **57.3** | 56.8 | 47.3 | 20.8 | 2.3 |
| Mixed, calibrated weight | 54.5 | 55.6 | 57.4 | 57.3 | **59.0** | 54.1 | 43.1 |
| Weight ξ | 10.5 | 2.1 | 0.9 | 0.7 | −17.8 | −15.0 | −20.0 |

The best PD student over the path (57.3) does not beat the best teacher over the path (57.7); the mixed predictor's best (59.0) uses ξ = −17.8.

### What the authors conclude

"Prediction mixing can exploit fresh unlabeled data to improve a fixed teacher, and a small labeled sample can make this improvement operational, but PMSD cannot in general recover the information in the original labeled sample."

### Critical assessment

1. **The object that improves is not a student.** The predictor with guarantees is teacher plus ξ times (student minus teacher), and at deployment both models run. It is a two-member ensemble with a learned, often negative or very large, combination weight. Nothing is compressed. The paper is exact about this; a reader looking for support for "students trained on teacher outputs get better" will find the opposite in the PD rows.
2. **A student trained only on teacher outputs carries no guarantee.** It beats the teacher when the teacher is under-regularised (the student adds shrinkage) and loses, sometimes catastrophically (2.3% against 35.9% in Table 1), when the teacher is over-regularised. Over the whole path its best is not better than the teacher's best. This is the cleanest statement in our collection of what "matching the teacher" does by itself: it applies the regulariser a second time.
3. **The well-tuned teacher is again the fixed point.** As in review 5.5, nothing improves an optimally regularised teacher in the tractable (isotropic) case. Every gain shown is a gain over a mis-tuned model.
4. **Labels are needed after all.** The mixing weight is provably unidentifiable without labelled data. The "prediction-only" method requires a labelled calibration set; in the experiments it also uses a grid over [−20, 20] for ξ and, in some figures, a grid for λ_s, chosen on that set.
5. **The main regression figures use the oracle weight** (stated in the captions), so they show what is possible, not what a calibration set of a given size delivers.
6. **Weights of −17.8 or −400 are a warning sign.** A weight of −17.8 means the output is 18.8 × teacher − 17.8 × student: a difference of two nearly equal predictors, amplified. It works in expectation and is sensitive to estimation error in ξ; no sensitivity analysis is given for the classification table.
7. **Why isotropic noise inputs "work"** is a property of linear ridge: querying a linear teacher anywhere reveals its coefficient vector, and a ridge fit on those queries re-shrinks it. For a network the teacher's behaviour off the data manifold is arbitrary, and the result should not be expected to carry over.
8. **Scope.** Linear and logistic models with the same feature dimension for teacher and student; proportional asymptotics; the student differs from the teacher only in its penalty and its inputs. A lower-capacity student is not treated.
9. **Strengths.** A complete map of when mixing helps; the unidentifiability result; the non-monotonicity in unlabelled sample size; an explicit section on limitations that says the method cannot recover information the teacher has lost.

### What it means for our study

- **It characterises the α = 1 arm (student trained on teacher outputs only).** That arm is expected to behave as extra regularisation of the same kind the teacher already has: helpful if the teacher (and hence its targets) is under-smoothed, harmful if over-smoothed, and never better than a well-tuned model in the tractable case. If we include a pure-distillation arm at all, it is as a diagnostic: its sign relative to the teacher tells us on which side of its optimum the teacher sits.
- **It tells us what to expect from extra unlabelled or synthetic inputs** (mixup windows, function matching; review 6.3). In the linear theory, (a) the benefit is not monotone in the amount of extra data, (b) fresh data cannot recover information the teacher lacks, and (c) the benefit again presupposes a mis-tuned teacher. Our mixup arm therefore varies the *amount* of synthetic data (at least two levels) instead of assuming more is better, and is interpreted against the regularisation sweep.
- **The classification half supports the denoising account of review 5.3.** A student trained on a teacher's outputs corrects label errors by averaging over similar inputs. That is the mechanism by which distillation could help RUL (structured label noise around the degradation onset), and it can be reproduced without a teacher by any method that averages labels over similar windows: label smoothing along the trajectory, kernel smoothing of targets, or a k-nearest-neighbour label average. One of these goes into the teacher-free arms as the explicit "label-averaging" control.
- **An idea outside our scope but worth one sentence in the discussion:** if a teacher must be kept anyway, an affine output-level combination of teacher and student, calibrated on a few labelled engines, is guaranteed not to be worse than either. That is ensembling, not compression, and is the honest name for several "student beats teacher" results.
- **A caution on reporting:** when a student is said to outperform its teacher, check the teacher's tuning. In both Dang et al. papers the tuned teacher is the ceiling in the tractable case. Gate G3 in our plan requires each teacher to be tuned on validation over a stated grid, so that "student ≥ teacher" cannot arise from a neglected teacher.
- **What neither this paper nor review 5.5 covers:** a student of smaller capacity than the teacher. For that case the theory in our collection is review 5.7; empirically it is our size sweep.

---

## 5.7 A spectral theory of teacher-to-student transfer under SGD — when a strong teacher provably helps a weak student

Wu, Zhang, Zhang, Fang. "What Makes a Strong Model? A Unified Spectral Analysis of Knowledge Transfer over High-dimensional Linear Regression." Proceedings of the 43rd International Conference on Machine Learning (ICML), PMLR 306, 2026. arXiv 2606.01292v1.

**Read:** the main paper in full (9 pages: Sections 1–8, Lemmas 1–2, Theorems 1–5, Corollary 1, both experimental figures and their captions); from the 40-page appendix, the statements of the detailed theorems (6–10), the nested-space argument (E.2) and the experimental details (F); the SGD recursions were followed at the level of structure. **PDF:** `past-papers/5.7_Wu2026_spectral-analysis-knowledge-transfer.pdf`. **Code:** not stated.

### What the paper sets out to do

Reviews 5.4–5.6 treat teacher and student of the same class, fitted in closed form. This paper treats the case our study is about — **a strong teacher and a weaker student** — and also the reverse (a weak teacher and a strong student), in one framework, and it analyses stochastic gradient descent instead of a closed-form estimator. It asks when training on a teacher's outputs is more efficient than training on labels, and why.

### Setting

- **Data:** `y = ⟨w*, ψ(x)⟩ + ε`, with ψ an orthonormal basis rich enough to express the truth.
- **Models:** linear in their own features, `φ_T = M_T ψ`, `φ_S = M_S ψ`. A model's "strength" is the spectrum of its feature covariance: eigenvalues decaying as `k^(−a)`. **Smaller a = slower decay = stronger model.** Strong teacher, weak student: `1 < a_T ≤ a_S`; then the student's function space is nested inside the teacher's.
- **Training:** single-pass SGD with step-decay learning rate.
  - Phase 1: the teacher sees N labelled samples.
  - Phase 2: the student sees **n separate, unlabelled samples, labelled by the teacher only** (no ground-truth term).
- **Measures:** *distillation efficiency ratio* DER = (excess risk of the student trained directly on N labelled samples) / (excess risk of the student trained on n teacher-labelled samples). For the reverse case, *performance gap recovered*.

### Results

**Lemma 1 (what one-pass SGD learns).** After N samples SGD has learned the top `k*` spectral directions, where `k*` is set by the eigenvalue threshold of order `log N/(γ₀N)`; the bias in those decays as `N⁻²`; the tail is untouched. The variance is proportional to an **effective noise** `σ² + ‖(part of the target the model cannot represent)‖²`: what a model cannot fit acts on its optimisation as extra label noise.

**Lemma 2 (geometric consistency).** Transfer converges to the same solution as direct learning if and only if the teacher is not blind to anything the student can represent (`Π_S Π_T^⊥ w* = 0`). Otherwise the transferred student has an **irreducible bias, even with infinite data**: "the Student is structurally handicapped by the Teacher."

**Theorem 1 (risk decomposition).** The transferred student's excess risk is bounded by three terms:
1. *propagated teacher error* — inherited one-for-one in the directions the student has learned, and **damped** (by a factor of order δ²) in the directions it has not;
2. *student optimisation error* — goes to zero as the number of unlabelled samples n grows;
3. *alignment bias* — the blind-spot term of Lemma 2.

**Strong teacher, weak student.**
- **Theorem 2.** If the student spans a strict subspace of the teacher's features, then as n → ∞, DER > 1. Mechanism: learning from labels, the weak student's own approximation error acts as noise on its SGD; the teacher's targets are noise-free functions of the input.
- **Theorem 3.** If the target has a heavy spectral tail (energy `i^(−β)`) and the teacher can learn it, then as n → ∞, `DER = Θ(N^κ)`, with `κ = (a_T − 1 − β)(1/a_T − 1/a_S) > 0`. The advantage grows with the labelled sample size and with the gap in spectral decay. Interpretation ("spectral horizon expansion"): from N samples the teacher's learned horizon `k*_T ∼ N^(1/a_T)` is far beyond the student's `k*_S ∼ N^(1/a_S)`; given unlimited teacher-labelled inputs the student can copy what the teacher has resolved.

**Weak or identical teacher (weak-to-strong, self-distillation).**
- **Theorem 4.** If both models can express a low-dimensional target, then for large enough n the student trained on teacher labels has lower risk than the teacher.
- **Theorem 5.** There is an optimal number of student steps (early stopping); beyond it the student starts to inherit the teacher's variance in more directions. With optimal stopping the recovered gap tends to 1 as N grows.
- **Corollary 1.** With identical architectures (self-distillation) the gain is "pure denoising" of the teacher's optimisation variance.

### Experiments

| Experiment | Setting | Outcome |
|---|---|---|
| Synthetic, d = 100 | teacher on N = 2,000 labelled samples; student on **n = 500,000** teacher-labelled samples, against the student on the N labelled samples | the distilled student's excess risk approaches the teacher's and is below the directly trained student's; the advantage grows with N and with a_S − a_T |
| Spectral decay of real networks | feature covariance of pretrained ResNet-18/50, ViT-B/16, ViT-L/16 on 2,000 UTKFace images | larger models have slower decay |
| **UTKFace age regression** | teacher: fine-tuned ViT-L/16; students: **linear probes** on frozen ResNet-18, ResNet-50, ViT-B features, trained on labels or on the teacher's predictions | validation MSE lower with the teacher's predictions for every student; the gain is larger for weaker students (values only in a plot) |
| Weak-to-strong, synthetic and UTKFace/others | AlexNet or ResNet-18 teacher, stronger frozen-feature students | best student performance at an intermediate training time; gap recovered rises then falls |

### What the authors conclude

Transfer efficiency "is governed by the interplay between implicit regularization and heterogeneous spectral learning speeds". A strong teacher extends the student's reach; a strong student denoises a weak teacher. Three indicators of a strong model: representation rank, spectral decay rate, task-specific intrinsic dimension.

### Critical assessment

1. **This is the one theory in our collection in which a strong teacher gives a weak student a real, growing advantage — and the conditions under which it does so are specific.**
   - The student is trained on **far more inputs than there are labels** (the theorems take n → ∞; the simulation uses 250 times as many). The teacher is the channel through which N labels are spread over those inputs.
   - Optimisation is **single-pass SGD**, in which each sample is seen once and the unrepresentable part of the target acts as gradient noise. The benefit is a sample-efficiency benefit under that regime.
   - The teacher must be a better estimator from N samples than the student is — true by assumption (slower spectral decay) — and must not be blind to anything the student can represent.
   - The student receives teacher outputs only; there is no label term.
2. **None of these conditions is met by the published RUL distillation set-up.** There the student is trained for many epochs on the *same* windows the teacher was trained on, with labels available. In that same-data setting the applicable theory is reviews 5.4–5.5, where output matching reduces to a change of regularisation. The present paper's mechanism needs a transfer set larger than the labelled set.
3. **DER compares a student with N labelled samples against a student with unlimited unlabelled ones.** The ratio mixes two things: the value of the teacher's function and the value of having many more inputs. A student given the same n inputs with *true* labels would do better still; that comparison is not the point of the paper but is what a practitioner should keep in mind.
4. **Lemma 2 is a negative result that deserves more prominence.** A teacher that has not learned something the student could have learned from the labels caps the student below its label-trained level, for ever. Dropping the label term is therefore risky whenever the teacher has blind spots.
5. **The real-data experiment gives the student less than it seems.** The teacher is a fully fine-tuned ViT-L; each student is a linear layer on frozen features. The teacher has adapted its features to the task and the student cannot. That the probe does better on the teacher's smooth predictions than on raw integer age labels is as consistent with label denoising (age labels are noisy; review 5.3) as with horizon expansion. No repetition or interval is reported, and the values are only plotted.
6. **Linear models with fixed features, a "spectral compatibility" assumption tying the student's features to the teacher's eigenbasis, and upper bounds, not exact risks.** The appeal to the neural-tangent regime is a motivation, not a proof for networks that learn features.
7. **Early stopping is part of the mechanism in the denoising regime** (Theorem 5): train the student too long on the teacher's outputs and it reproduces the teacher's variance. That is an actionable and testable statement.
8. **Strengths.** Covers both directions of capacity gap; analyses the optimiser actually used; separates three error sources cleanly; states when transfer is *harmful*.

### What it means for our study

- **It gives the boundary analysis its sharpest prediction: the size of the transfer set matters, and on C-MAPSS it is the same as the labelled set.** If distillation's provable advantage for a weaker student comes from teacher-labelled inputs beyond the labelled data, then standard RUL distillation — same windows, labels present — should show little, and the place to look for an effect is where extra inputs exist. We add a "transfer-set" axis to the boundary analysis, at small cost:
  - *same windows* (the published set-up);
  - *augmented inputs* labelled by the teacher (mixup or jittered windows; this is the function-matching arm of review 6.3, now with a theoretical reason);
  - *unlabelled real windows* the labels do not cover: on C-MAPSS the sensor windows of the official test engines (inputs only, no labels). That use is transductive; if run, it is reported separately and flagged as such. On N-CMAPSS, the windows discarded by subsampling are a large, legitimate unlabelled pool.
  The prediction: gains, if any, increase with the amount of teacher-labelled input and are near zero in the same-windows condition once the baseline is tuned.
- **It tells us which student sizes should benefit.** The advantage grows with the gap in spectral decay — i.e. with how much weaker the student's representation is. Together with Lemma 2, this gives the inverted-U our H5 anticipates: a student close to the teacher gains nothing (no gap); a moderately weaker one gains most; a student too small to represent what the teacher knows cannot copy it. The size sweep (five student sizes) is designed to locate this.
- **A measurable proxy.** The decay exponent of the feature-covariance spectrum can be estimated for our teacher and students from their penultimate-layer activations on the training windows (a log–log fit to the leading eigenvalues, as in their Fig. 2c). We report it for each model; it costs nothing and lets the reader place our teacher–student pairs on this paper's axis.
- **It warns against the α = 1 arm when the teacher is imperfect** (irreducible bias from blind spots), agreeing with review 5.6. Keeping the label term is the safe default.
- **It explains why self-distillation and EMA teachers can help without any capacity gap** (denoising of optimisation variance, with early stopping), which is the mechanism behind our teacher-free arms. If those arms match a large-teacher arm, the benefit is denoising, not horizon expansion.
- **Early stopping must be handled identically across arms.** In the denoising regime the optimal stopping time is part of the effect; an arm that happens to be stopped earlier will look better. All arms use the same validation-based stopping rule and the stopping epoch is reported.
- **What remains open after Part 5:** whether a learned-feature neural student, trained by multi-epoch mini-batch optimisation on the same labelled windows as its teacher, shows any of the "horizon expansion" effect. The theory does not say; our experiment does.

---

## 5.8 Data-free distillation for regression — training a student on synthetic inputs labelled by the teacher

Zhou, Chiam. "Synthetic data generation method for data-free knowledge distillation in regression neural networks." Expert Systems with Applications 227, 2023 (arXiv 2301.04338). Bioinformatics Institute, Singapore.

**Read:** whole paper (18 pages of text), all six tables; the ten figures from their captions and discussion. **PDF:** `past-papers/5.8_Zhou2023_data-free-regression-KD.pdf`. **Code and data:** public (github.com/zhoutianxun/data_free_KD_regression).

### What the paper sets out to do

When the teacher's training data cannot be used (privacy, ownership), the student must be trained on inputs made up for the purpose. For classification this is usually done with a generator network trained adversarially against the student. The paper asks how best to make such inputs for a *regression* teacher, and proposes to drop the generator.

### Method in detail

**Student loss.** `L_S(x) = (T(x) − S(x))²` on synthetic x. There are no labels anywhere: this is pure teacher matching.

**Three ways to obtain x.**
1. *Random sampling.* Draw x from a distribution resembling the inputs — N(0, I) if the features are standardised; per-pixel Gaussians clipped to [0, 1] for images.
2. *Generator (Kang and Kang 2021).* A network G maps noise to inputs and is trained to **maximise** the student–teacher gap, `L_G = −(T(x_g) − S(x_g))² + β‖x_g‖² + γ·S(x_g)²`, alternating with student updates.
3. *Direct optimisation (proposed).* Start from random samples and take a few gradient **ascent** steps on the same objective with respect to the inputs themselves — in effect an adversarial perturbation of random points towards where student and teacher disagree. Where the teacher has no gradients, use a black-box optimiser (differential evolution).

**Mixing.** The student's loss is `α·L_S(x_g) + (1 − α)·L_S(x_p)`, x_p plain random samples; α either decreases over training or is fixed at 1.

**Stated guarantees.** With a small enough step each ascent step increases the disagreement; with a bounded number of steps the generated point stays within a bounded distance of its random starting point. Two steps of size 0.1 were found to keep points near the data distribution while raising the disagreement.

### Experimental protocol

| Item | As stated |
|---|---|
| Tabular data | seven UCI/KEEL regression sets (10 to 520 features): Compactiv, Cpusmall, CTScan, Indoorloc, Mv, Pole, Puma32h; 5,000 training samples each; of the rest, 10% validation and 90% test |
| Models | teacher: one hidden layer of 500 tanh units; student: one hidden layer of 25 or 50 |
| Training | RMSProp, 1e-3, weight decay 1e-5; 2,000 epochs of 10 batches of 50 synthetic points; best validation checkpoint (validation uses real data) |
| Standardisation | computed on the whole dataset before splitting, after checking that train-only scaling changed the teacher's RMSE by under 1.5% |
| MNIST as regression | predict the digit's value; CNN teacher (10 base filters) and student (5); log-cosh loss; five runs |
| Protein solubility | 3,148 proteins, 20 amino-acid fractions; teacher: a support-vector machine (no gradients); student: RBF layer of 100 units; five runs |
| Reporting | mean ± sd for every cell |
| **Missing arm** | **the student trained on the real data with labels** |

### Results

**Table 4, student with 50 hidden units (RMSE on standardised targets, mean ± sd).**

| Dataset (features) | Teacher | Random inputs | Generator, decreasing α | Generator, α = 1 | Direct, decreasing α | Direct, α = 1 |
|---|---|---|---|---|---|---|
| Compactiv (21) | 0.1450 ± 0.0062 | 0.1553 ± 0.0077 | 0.1551 ± 0.0060 | 0.1837 ± 0.0124 | 0.1514 ± 0.0068 | 0.1531 ± 0.0066 |
| Cpusmall (12) | 0.1663 ± 0.0037 | 0.1760 ± 0.0043 | 0.1744 ± 0.0040 | 0.1842 ± 0.0079 | 0.1737 ± 0.0027 | 0.1737 ± 0.0049 |
| CTScan (384) | 0.1032 ± 0.0048 | 0.1980 ± 0.0111 | 0.1458 ± 0.0058 | 0.2165 ± 0.0092 | 0.1320 ± 0.0047 | 0.1316 ± 0.0050 |
| Indoorloc (520) | 0.0844 ± 0.0039 | 0.0965 ± 0.0043 | 0.1020 ± 0.0035 | 0.1549 ± 0.0076 | 0.0890 ± 0.0021 | 0.0913 ± 0.0027 |
| Mv (10) | 0.0226 ± 0.0027 | 0.0237 ± 0.0023 | 0.0235 ± 0.0019 | 0.0441 ± 0.0059 | 0.0235 ± 0.0021 | 0.0271 ± 0.0022 |
| Pole (26) | 0.1539 ± 0.0055 | 0.2163 ± 0.0143 | 0.1964 ± 0.0074 | 0.2094 ± 0.0059 | 0.2092 ± 0.0114 | 0.2324 ± 0.0165 |
| Puma32h (32) | 0.2625 ± 0.0057 | **0.2521 ± 0.0035** | 0.2554 ± 0.0036 | 0.2639 ± 0.0123 | **0.2518 ± 0.0057** | **0.2495 ± 0.0045** |

With 25 hidden units the pattern is the same at slightly higher errors.

**MNIST regression (Table 5).** Teacher MAE 0.157; students: random inputs 1.554 ± 0.014, generator 2.422 ± 0.027, direct 1.179 ± 0.132. A constant prediction scores about 2.5.

**Protein solubility (Table 6).** Teacher (SVM) 0.250; random inputs 0.287 ± 0.001; direct optimisation with differential evolution 0.267 ± 0.005.

**Diagnostics.** Generator outputs collapse to one or two tight clusters and drift off the data distribution late in training; directly optimised points stay spread and near the data (UMAP plots). Without mixing in random samples (α = 1) the generator method degrades sharply; direct optimisation does not.

### What the authors conclude

Direct optimisation "allows the student model to learn better and emulate the performance of the teacher model more closely" than random sampling or a generator; it extends to image inputs and to non-differentiable teachers. Time-series and signal data are named as future work, for "industrial monitoring applications".

### Critical assessment

1. **The question "does distillation help?" cannot be answered from this paper: there is no student trained on the real data.** Every column is a student trained on teacher outputs over made-up inputs. Whether a 50-unit network trained normally on the 5,000 labelled samples would do better or worse than any of them is not shown. The paper's goal is fidelity to the teacher without data, and for that goal the omission is defensible; for ours it means the tables say nothing about gains.
2. **Plain Gaussian noise is a strong baseline on low-dimensional tabular problems.** On Compactiv, Cpusmall and Mv (10–21 features) the student trained on N(0, I) inputs is within 4–7% of the teacher, and the proposed method's edge over it is inside one standard deviation (0.1514 ± 0.0068 against 0.1553 ± 0.0077). A smooth function of a few standardised variables can be copied by sampling it anywhere.
3. **The proposed method matters only where inputs are high-dimensional and structured.** Clear gains are on CTScan (384 features: 0.132 against 0.198) and Indoorloc (520 features). On Pole the generator is as good or better. The count "lower RMSE on 6 out of 7 datasets" treats differences of 0.0002 the same as differences of 0.07.
4. **On Puma32h every student beats the teacher, including the one trained on noise.** A 25- or 50-unit student copying a 500-unit teacher on random inputs has a lower test error (about 0.250) than the teacher (0.2625). The paper does not comment. The plain explanation is that the teacher over-fits a hard, noisy target and the small student, unable to reproduce the teacher's irregularities, returns a smoothed version of it. This is the "student as low-pass filter of the teacher" effect of reviews 5.6 and 5.7, appearing in a neural experiment — and it is a capacity-regularisation effect, obtainable by regularising the teacher.
5. **On image-shaped inputs the method fails in absolute terms.** MNIST regression: the best student's MAE is 1.18 against the teacher's 0.157. Off-manifold inputs carry little of what the teacher knows about real images.
6. **Hyperparameters differ by task** (step size 0.1 and 2 steps for tabular; 1e-3 and 20 steps for MNIST; regularisation weights changed; a bespoke loss with a random target for MNIST and protein), chosen by experiment; the tabular settings were chosen by inspecting data generated on one dataset.
7. **"Data-free" is not strictly so:** checkpoint selection uses a validation set of real data, and the sampling distribution uses statistics of real data. Both are acknowledged.
8. **Standardisation statistics were computed before the split** — a small leak, disclosed, with a check that it changes the teacher's error by under 1.5%.
9. **Strengths.** Standard deviations in every cell; a clear negative finding about adversarial generators (mode collapse, off-distribution drift); public code; a non-differentiable teacher handled.

### What it means for our study

- **It is the practical counterpart of the transfer-set argument in review 5.7.** A student can be trained entirely on synthetic inputs labelled by a teacher, and how well that works depends on how close the synthetic inputs are to the data manifold: adequate for a handful of standardised variables, poor for hundreds of structured ones. A C-MAPSS window is 30 × 14 = 420 correlated values with strong temporal structure — the regime in which noise inputs fail here. The consequence for our augmented-transfer-set condition: synthetic windows must stay on or near the manifold of real windows. Convex mixtures of real windows from the same operating regime, small jitter, and time-warping are candidates; Gaussian noise is not.
- **Disagreement-seeking perturbation is a cheap option for that condition.** Two gradient-ascent steps on `(T(x) − S(x))²` from real training windows produce inputs where the student most differs from the teacher while staying close to real data. If the plain mixup condition shows any benefit, this is the natural second variant; it is recorded as optional and not costed.
- **It reinforces the need for the baseline this paper lacks.** Any synthetic-input arm of ours is compared with the student trained on real labelled windows under the same budget, and with the student trained on the *same synthetic inputs labelled by nothing better than the nearest real label* (to separate "more inputs" from "teacher's function").
- **"Student beats teacher" on Puma32h is a small warning for gate G3.** A teacher that a tiny student outperforms merely by smoothing it is an over-fitted teacher. Our teachers are tuned and early-stopped on validation, and a student-beats-teacher outcome triggers a check of the teacher's regularisation before it is interpreted.
- **It marks the edge of the literature.** The authors cite CAKD as the only time-series regression distillation method they know and name time-series as untested. As of our search, no paper applies data-free or synthetic-input regression distillation to prognostics; we note the gap and do not claim to fill it beyond the mixup condition.
- **Deployment setting outside our scope:** distilling without access to training data (a supplier's proprietary model, for example) is a real industrial case; one sentence in the discussion.

---

## What Part 5 establishes

1. **Plain matching of a scalar teacher output has failed wherever it was tested with care.**
   - Object detection (5.1): L2 to the teacher's box regression gives 54.6 against 54.7 for the student alone on PASCAL, 48.5 against 49.3 on KITTI.
   - Pose regression (5.2): adding an imitation term without hints raises trajectory error from 72 to 165.
   - A toy regression with 100 repetitions (5.3): with clean labels every distillation variant is within noise of the plain student; teacher-matching alone is the worst column — although the teacher's error is a third of the student's.

2. **The regression-specific remedies do not use the teacher's value as a target.** The teacher-bounded loss (5.1) pulls towards the label on samples where the student is worse than the teacher: a teacher-keyed hard-example weighting. Attentive imitation (5.2) down-weights samples where the teacher is wrong: in effect outlier rejection. Outlier rejection (5.3) uses the teacher to flag labels that are probably wrong. In each, the teacher supplies a *weight or a flag*; each therefore has a teacher-free twin (weighting by the student's own error; weighting by life stage; a robust loss), and none of the three papers runs it.

3. **Two different losses circulate under the name "teacher-bounded"** — label-pull (5.1) and teacher-pull (5.2's version). The RUL papers do not say which they implement.

4. **Where gains are large in these papers, they come from intermediate-layer hints applied to an under-fitted student** (5.1: hints with an adapter +3.3 mAP; 5.2: 81 → 65 m from hints alone). 5.1's train/test table separates the two effects: output distillation lowers training accuracy and raises test accuracy (regularisation); hints raise both (optimisation help).

5. **In linear regression, same-data output distillation is exactly a change of regularisation.** The student is ridge fitted to a blended label, equivalently ridge with a re-shaped spectral filter (5.4), equivalently an affine combination of two members of the same regularisation path (5.5).
   - It strictly helps if and only if the teacher is not at the optimum of its own regularisation path; at the optimum it gives exactly nothing (5.5, Theorem 2.2).
   - The optimal weight has the sign opposite to the slope of the teacher's risk in λ: positive for an under-regularised teacher, **negative for an over-regularised one** (5.5).
   - In every real-data case where a gain was found, the chosen weight was outside [0, 1] (5.4: −4.1, 66.5, −16.2; 5.5: into the hundreds). With the weight confined to [0, 1], as in all RUL papers, the student's risk curve "mostly overlaps" the teacher's (5.5).
   - Repeating helps only as far as it adds freedom to the spectral filter, and only when signal is concentrated in few directions and singular values are well separated (5.4).

6. **A student trained only on teacher outputs carries no guarantee.** It beats an under-regularised teacher and can be far worse than an over-regularised one; over the whole path its best is not better than the teacher's best (5.6). If the teacher is blind to something the student could have learned from labels, the student is capped below its label-trained level for ever (5.7, Lemma 2).

7. **The one theory in which a strong teacher provably helps a weaker student has specific conditions (5.7):** the student is trained on far more inputs than there are labels; optimisation is single-pass; the teacher is a better estimator from the labelled sample than the student could be; the teacher has no blind spots relative to the student. The advantage grows with the gap in representational strength and with the labelled sample size. Published RUL distillation meets none of the first two conditions: same windows, many epochs, labels present.

8. **Fresh or synthetic inputs are not a free improvement.** In the linear theory, distilling on the same inputs dominates distilling on an equal number of fresh ones (5.5); the benefit of unlabelled data is not monotone in its amount (5.6); the mixing weight cannot be identified without labels (5.6). Empirically, Gaussian-noise inputs copy a low-dimensional tabular teacher well and fail for hundreds of structured inputs (5.8).

9. **The mechanism most likely to operate for RUL is label denoising.** A teacher fits clean structure before noise (5.3); a student trained on its outputs averages labels over similar inputs (5.6); self-distillation is "pure denoising" of optimisation variance (5.7); a small student can beat an over-fitted teacher by smoothing it (5.8, one dataset). C-MAPSS labels are a convention — a constant cap and a straight line — and are structurally noisy around the onset of degradation. Denoising can be had without a teacher.

10. **What this adds to our design** (each item is cheap; tiers are set in the plan).
    - *Diagnostics for every arm:* training error beside validation/test error (5.1); the validation curve over the mixing weight including negative values and values above 1 (5.4, 5.5), read against the sign rule and against the regularisation sweep; across-seed standard deviation as an outcome (5.4).
    - *Teacher-free twins:* hard-example weighting for the bounded loss (5.1); a life-stage weight for attentive imitation, with teacher errors computed out-of-fold (5.2); smoothed or neighbour-averaged labels and a Huber loss for output matching (5.3, 5.6); a two-headed student on labels (5.3).
    - *Boundary axes:* label noise as a dose (5.3); the transfer set — same windows, on-manifold augmented windows, unlabelled real windows — with the amount varied (5.7, 5.6, 5.8); teacher regularisation, via early-stopped checkpoints (5.5).
    - *Baseline rules:* MSE (not L1) as the baseline loss (5.3); a regularisation sweep on the student alone with the same number of configurations as any distilled arm (5.4, 5.5).

11. **The open question our study answers empirically.** The closing sentence of 5.5 asks "how much of this regularization path geometry persists beyond ridge regression". For a learned-feature network trained for many epochs on the same labelled windows as its teacher, no theory in this part applies. A multi-seed neural experiment with a regularisation-matched baseline and an unconstrained mixing weight is a direct answer for one domain.
