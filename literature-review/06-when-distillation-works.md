# Part 6 — When and why distillation works or fails (general literature)

Seven sources from the general distillation literature: the original paper, four empirical studies of when it works, one large scaling study, and one paper on fidelity. All are on classification or language modelling. Each review says what carries over to scalar regression and what does not.

Each review follows the template described at the head of Part 1. PDFs are in `past-papers/`, named by section number.

**Sections.** 6.1 Does knowledge distillation really work? · 6.2 On the efficacy of knowledge distillation · 6.3 A good teacher is patient and consistent · 6.4 Teacher-assistant distillation · 6.5 Distilling the knowledge in a neural network · 6.6 Low fidelity as a feature · 6.7 Distillation scaling laws

---

## 6.1 "Does Knowledge Distillation Really Work?" — fidelity and generalisation are different things

Stanton, Izmailov, Kirichenko, Alemi, Wilson. "Does Knowledge Distillation Really Work?" Advances in Neural Information Processing Systems 34 (NeurIPS 2021). arXiv 2106.05945v2.

**Read:** the main paper in full (10 pages: Sections 1–7, Table 1, Figures 1–6 with captions and discussion); from the appendix, the training procedures (A), the sections on teacher capacity and ensemble size (B.1–B.2), and the alternative-cause checks (C.1–C.5: student capacity, architecture, dataset scale, text data, and showing the student true labels). **PDF:** `past-papers/6.1_Stanton2021_does-KD-really-work.pdf`. **Code:** public (github.com/samuelstanton/gnosis).

### What the paper sets out to do

The usual account of distillation is that the student learns to reproduce the teacher. The paper separates two quantities that this account runs together:

- **fidelity** — how closely the student's predictions match the teacher's (top-1 agreement; KL divergence from teacher to student);
- **generalisation** — how well the student predicts held-out data.

It then asks whether students in fact match their teachers, and if not, why not.

### Method

**Controlled instrument.** To avoid confounding with labels, the student is trained on the teacher's outputs only (the label weight is zero) in all main experiments. Fidelity is always compared with a *control*: a second student distilled, by the same procedure, from an **independent** teacher. If the control agrees with the first teacher almost as much as the real student does, the agreement reflects both being accurate, not transfer.

**Set-ups.** ResNet-56 teachers (single networks and ensembles of 3 or 5) and ResNet-56 students on CIFAR-100; LeNet-5 on MNIST/EMNIST as an easy case; checks with VGG, ImageNet and a text task. Three trials per condition; ten for Table 1.

**Two hypotheses for low fidelity.**
- *Identifiability:* the distillation data are too few or the wrong ones, so matching on them does not pin down matching elsewhere. Tested by enlarging the distillation set (GAN samples, heavy augmentation, mixup, out-of-distribution images, noise) and by distilling on held-out data the teacher never saw.
- *Optimisation:* the student fails to match the teacher even on the distillation data. Tested by measuring agreement on the training set, training up to 5,000 epochs, changing optimiser, and initialising the student part-way to the teacher's weights.

### Results

1. **Where distillation is easy, it does what the name says and gives no gain.** LeNet-5 self-distillation on MNIST with up to 700k extra images: over 99% test agreement, and student accuracy equal to the teacher's ("self-distillation does not improve generalization").
2. **With modern networks the student does not match the teacher.** ResNet-56 self-distillation on CIFAR-100: test agreement in the low-to-mid 70s%. With a 5-member ensemble teacher and the best augmentation, about 86%. A student distilled from a *different* teacher often agrees with the teacher "nearly as" well.
3. **In self-distillation, higher fidelity means lower accuracy.** As GAN samples are added, agreement rises and test accuracy *falls* towards the teacher's. "This result is only possible by virtue of failing at the distillation procedure: if the student matched the teacher perfectly then the student could not outperform the teacher."
4. **With a much stronger teacher (ensemble), fidelity and accuracy move together**, but weakly, and the best-generalising augmentations (mixup, GAN) are not the highest-fidelity ones.
5. **Distilling on the teacher's own training data gives higher student accuracy and lower fidelity than distilling on fresh data;** using both is best.
6. **Out-of-distribution or noise inputs make everything worse.**
7. **The student cannot match the teacher even on the distillation set.** With heavy augmentation, training-set agreement in self-distillation falls to about 60%. A ResNet-20 student trained for 5,000 epochs reaches 83.3% training agreement (78.95% at 300 epochs). Adam is worse than SGD.
8. **A matching solution exists and is not found.** Initialising the student at `λ·teacher + (1 − λ)·random`: for λ ≤ 0.25 the student converges to a different basin with low agreement; at λ = 0.375 it converges to the teacher's basin with nearly 100% agreement. Sharing only the teacher's *initial* weights changes nothing measurable (Table 1: agreement 77.1 ± 0.2 against 77.2 ± 0.4 over ten trials).
9. **Not explained by** student capacity (increasing it barely changes fidelity), architecture, dataset scale, data domain, or the absence of labels.
10. **Calibration:** when distilling ensembles, the highest-fidelity student is always the best calibrated, though not always the most accurate.

### What the authors conclude

"Does knowledge distillation really work? In short: Yes, in the sense that it often improves student generalization … No, in that knowledge distillation often fails to live up to its name, transferring very limited knowledge from teacher to student." The root cause identified is optimisation: the distillation objective is "an exceptionally difficult optimization problem".

### Critical assessment

1. **The fidelity/generalisation distinction is the paper's lasting contribution, and its control is what makes fidelity interpretable.** Agreement between two accurate models is high by default; only the excess over an independently distilled student measures transfer. Hardly any applied distillation paper, and none of the RUL ones, reports either fidelity or this control.
2. **The paper shows that gains from self-distillation are, by construction, not knowledge transfer.** A student that outperforms an equal-capacity teacher must differ from it. Whatever helps is a side effect of the training procedure — the regularisation reading of reviews 5.4–5.5, reached here empirically.
3. **Everything is classification with soft labels.** A 100-way probability vector is a rich target; a scalar is not. Matching a scalar on the training set is easy for any network that can fit the labels at all, so the optimisation obstacle found here probably does *not* carry over to scalar regression. What carries over is the logic: fidelity must be measured, and a gain without fidelity is not transfer.
4. **Three trials per condition** for most figures; differences of a fraction of a percentage point in accuracy are within the shaded bands, and the paper's claims are mostly about agreement, where effects are several points.
5. **The label weight is zero throughout the main text.** The appendix shows that a non-zero label weight can raise accuracy in self-distillation; with labels present the student is pulled away from the teacher, which again lowers fidelity.
6. **GAN samples and heavy augmentation shift the input distribution**, which the authors note; the "data recycling" split is the cleaner experiment.
7. **The initialisation experiment requires an identical architecture** and says nothing about small students, for which the teacher's weights are not even in the parameter space.

### What it means for our study

- **Fidelity becomes a reported quantity for every arm.** For regression the analogues are: the RMSE between student and teacher predictions on test engines; their correlation; and the same two quantities for the **independent-teacher control** — a student distilled from a teacher trained with a different seed, compared against the first teacher. If the control's fidelity equals the real student's, the student has not learned anything specific from its teacher. The control needs no extra training runs when several teacher seeds exist: students and teachers are simply cross-compared.
- **The decisive pattern to look for.** For each arm we report the pair (change in test error against the student alone; change in fidelity against the control):
  - error down, fidelity up → consistent with transfer;
  - error down, fidelity unchanged → regularisation or optimisation help, not transfer;
  - fidelity up, error unchanged or worse → the student copies the teacher, including its mistakes.
  This two-way table is the core of the boundary analysis and is how H3 ("gains, where present, are not accompanied by higher fidelity") is tested.
- **Expect regression to differ in one respect and say so.** Scalar targets are easy to match, so fidelity under an L2 matching loss may be high *and* useless — the student reproduces a teacher that is only marginally better than what the labels give. Reporting the teacher-over-student-alone gap next to fidelity (gate G3) is what makes high fidelity interpretable.
- **Same-data distillation is where accuracy gains appear and fidelity is lowest;** fresh data raise fidelity. This is the empirical side of the transfer-set argument (review 5.7) and of the same-data dominance result (review 5.5). The transfer-set axis added to the boundary analysis reports both error and fidelity under each condition.
- **Noise and off-distribution inputs hurt** — consistent with review 5.8; synthetic windows stay on the data manifold.
- **Calibration follows fidelity.** If any arm of ours yields a predictive distribution (the binned-response arm does), its calibration is compared with the teacher's.
- **Reporting practice adopted from the paper:** the independent control; shaded bands over trials; a zero-label-weight condition as a diagnostic, kept apart from the practical arms.

---

## 6.2 "On the Efficacy of Knowledge Distillation" — bigger teachers are not better teachers

Cho, Hariharan. "On the Efficacy of Knowledge Distillation." IEEE/CVF International Conference on Computer Vision (ICCV), 2019. arXiv 1910.01348v1. Cornell University.

**Read:** the main paper in full (8 pages; Tables 1–10, Figures 2–6 with captions) and the supplementary tables (11–19) for the CIFAR-10 teacher sweeps and the ImageNet teacher details. **PDF:** `past-papers/6.2_Cho2019_efficacy-of-KD.pdf`. **Code:** none stated.

### What the paper sets out to do

It starts from a reported failure — the authors of attention transfer were "unable to achieve positive results with knowledge distillation on ImageNet" — and asks, by a large empirical sweep, what characterises the cases in which distillation does not help, which teacher–student pairs work, and whether the failures can be repaired.

### Method

**Loss.** The standard one: `α·cross-entropy(labels) + (1 − α)·KD`, with temperature 4 and **α = 0.9** (i.e. weight 0.1 on the teacher term, scaled by τ²), kept at the "popular choice" throughout; attention transfer (weight 1000) in some rows.

**Design.** The student is held fixed and the teacher's size is varied.

| Dataset | Students | Teachers | Repetitions |
|---|---|---|---|
| CIFAR-10 | WideResNet-16-1, WideResNet-28-1, DenseNet-40-12 | the same families at increasing width or depth (up to 3.97 M parameters) | **5 runs**; median, mean, standard deviation |
| ImageNet | ResNet-18 | ResNet-18, 34, 50, 152 | single runs |

**Two interventions tested.**
- *Early-stopped distillation (ESKD):* switch the teacher term off part-way through student training and finish on labels only.
- *Early-stopped teachers:* train the teacher for a quarter to a third of the usual epochs (with a compressed learning-rate schedule) and distil from that.

Also tested: sequential ("born-again") distillation over five generations, and step-wise distillation large → medium → small.

### Results

**1. Student accuracy rises and then falls as the teacher grows.** On CIFAR-10 (Fig. 2; supplementary Table 15, WideResNet-16-1 student, alone 8.75 ± 0.13% error): teachers of depth 40 → 250 have errors 6.52 → 5.27%; the student's error with them goes 8.32, 8.48, 8.57, 8.67, 8.81, 8.48, 8.55, 8.79 — best with the *smallest* teacher and, with the largest, no better than alone.

**2. On ImageNet, standard distillation makes the student worse with every teacher (Table 1).**

| Teacher (error) | ResNet-18 student error |
|---|---|
| none | 30.24 |
| ResNet-18 (30.24) | 30.57 |
| ResNet-34 (26.70) | 30.79 |
| ResNet-50 (23.85) | 30.95 |

**3. The student cannot mimic a large teacher (Table 2).** The fraction of training examples on which student and teacher disagree grows with teacher size, as does the student's test error (WideResNet-28-1 student: 4.05% → 4.81% as the teacher widens from 3 to 8).

**4. Distillation hurts late in training; stopping it early repairs the damage (Table 3).** On ImageNet the validation curve with distillation is ahead early and behind at the end. With early-stopped distillation: 29.01 / 29.16 / 29.35% for ResNet-18/34/50 teachers, all better than the 30.24% baseline. The early-stopped students have *lower* training cross-entropy and *higher* distillation loss: with full distillation the under-fitted student trades fit to the labels for fit to the teacher.

**5. Repeating distillation does not help (Tables 4–7).**
- For small students (ResNet-8, ResNet-14) the fifth-generation student is *worse* than training from scratch.
- An ensemble of the five generations is worse than **an ensemble of five independently trained models** (ResNet-8: 12.79 against 10.18% error; WRN-16-2: 5.18 against 4.87%).
- A teacher improved by five rounds of self-distillation (5.34 → 4.89% error) is not a better teacher (student 7.67 ± 0.19 against 7.68 ± 0.26).
- Large → medium → small (7.99 ± 0.24) is no better than large → small (8.03 ± 0.14) and worse than medium → small (7.68 ± 0.26).

**6. Early-stopped teachers are better teachers (Fig. 4, Tables 11–15).** For both CIFAR students, every early-stopped teacher gives a better student than the best fully trained teacher. Example (WideResNet-16-1 student, DenseNet teachers): fully trained, 8.30–8.76%; early-stopped, 7.85–8.05%. On ImageNet, the best result (28.61%) combines an early-stopped ResNet-34 teacher, early-stopped distillation and attention transfer.

**7. Not explained by temperature.** Raising τ to 20 does not rescue full distillation from large teachers.

### What the authors conclude

"Knowledge distillation is not a panacea and cannot succeed when student capacity is too low to successfully mimic the teacher." Teacher accuracy "is a poor predictor of the student's performance". Regularising the teacher by stopping it early yields a solution "more amenable for the student".

### Critical assessment

1. **The paper documents, with repeated runs on CIFAR-10, that the textbook recipe can fail outright,** and that on ImageNet it failed for every teacher tried. This predates and agrees with review 6.1. It is the standard citation for the "capacity gap".
2. **The effects on CIFAR-10 are small relative to the spread.** Student errors with different teachers differ by 0.2–0.5 percentage points with standard deviations of 0.1–0.2 over five runs. The non-monotone curve is visible but its exact shape (for instance 8.81 then 8.48 then 8.55 as depth goes 88 → 100 → 154) is within noise; the secure statement is "larger teachers do not help more", not a precise optimum.
3. **The ImageNet results are single runs,** and the differences among early-stopped variants (29.01 to 29.45) are not resolved.
4. **Hyperparameters are fixed at inherited values** (α = 0.9, τ = 4). With α = 0.9 the label term dominates; a failure of "standard distillation" is a failure at one setting. The supplementary sweep over α and τ addresses the early-stopped-teacher claim on CIFAR only.
5. **"Capacity mismatch" is inferred, not shown.** The evidence is that disagreement with the teacher grows with teacher size. Review 6.1 later found low agreement even at *equal* capacity and traced it to optimisation. Both readings fit this paper's tables. What the data do establish: the student matches large teachers worse, and matching worse coincides with doing worse.
6. **The successful remedies point away from "transfer".** Stopping the teacher term early means the final student is fitted to labels; an early-stopped teacher is a smoother, less confident function. Both make the teacher signal act like a regulariser or curriculum early in training, and both reduce how much of the fully trained teacher's function the student is asked to copy. The paper's own Table 3 shows better students with *higher* distillation loss — lower fidelity, better accuracy — the pattern review 6.1 names.
7. **The independent-ensemble comparison is a model control** and is rarely repeated: five self-distilled generations, ensembled, lose to five plain models, ensembled. Sequential distillation's benefit over a single model is partly an ensembling benefit obtained inefficiently.
8. **Classification only; convolutional networks only.**

### What it means for our study

- **It is the empirical source of our size hypothesis (H5) and of the teacher-size axis.** The prediction for RUL: the student's error as a function of teacher capacity is flat or U-shaped, not decreasing; the best teacher for a 9k-parameter student may be a modest one. Our design distils each student from at least two teachers of different size (the LSTM and the attention model) and, on the pilot subset, from a small "assistant-sized" teacher, so that the shape can be seen.
- **Early-stopped teacher as an arm.** It costs nothing extra to save a teacher checkpoint at about a third of training. Distilling from it tests whether a smoother teacher helps more than the best one — the regression counterpart of this paper's main positive finding, and directly related to the label-denoising account (reviews 5.3, 5.7): an early-stopped network has fitted the trend and not the noise.
- **Early-stopped distillation as a control for the schedule.** Turning the teacher term off for the last part of student training separates "the teacher helps early optimisation" from "the teacher's function is the better final target". If the early-stopped variant equals or beats full distillation, the teacher's final values are not what helps. This is one extra configuration on the pilot.
- **Report training loss on labels and on the teacher separately** for every distilled student (their Table 3). A distilled student whose label-fit is worse than the baseline's is being pulled away from the data; one whose label-fit is better is being helped to optimise.
- **The independent-ensemble comparison is already in our plan** (ensemble of students against the distilled student and against sequential self-distillation); this paper is its precedent and predicts the ensemble wins.
- **Sequential/step-wise schemes are deprioritised.** Teacher-assistant chains (review 6.4) are contradicted here under repeated runs; we include at most one assistant condition, on the pilot.
- **A caution on fixed hyperparameters:** the published RUL papers also inherit α and never tune it against a tuned baseline. Our equal-budget rule tunes α and the baseline's regularisation over grids of the same size.

---

## 6.3 "A good teacher is patient and consistent" — distillation as function matching

Beyer, Zhai, Royer, Markeeva, Anil, Kolesnikov. "Knowledge distillation: A good teacher is patient and consistent." IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 2022. arXiv 2106.05237v2. Google Research.

**Read:** the main paper in full (8 pages: Sections 1–5, Tables 1–2, Figures 1–7 with captions); from the appendix, the tables of test accuracies (A), the baseline table behind Fig. 7, the split definitions (E) and the captions of the consistency plots for the other datasets (C). **PDF:** `past-papers/6.3_Beyer2022_patient-consistent-teacher.pdf`. **Code and models:** public (the `big_vision` codebase).

### What the paper sets out to do

It proposes no method. It asks how the original distillation recipe should be *set up* so that a very large image classifier can be compressed into a standard small one without loss, and identifies choices that are usually made implicitly and, the authors argue, wrongly. This is the strongest positive result for distillation in our collection, and reviews 6.1 and 6.2 are its negative counterparts; it matters to us for the conditions under which it holds.

### Method in detail

**View taken.** Distillation is not "the teacher supplies better labels for the training images". It is **function matching**: make the student's function equal the teacher's on as many inputs as possible.

**Loss.** KL divergence between teacher and student class probabilities, with a temperature. **No term for the ground-truth labels at all.**

**Three ingredients.**
1. **Consistency.** Teacher and student must see *exactly the same* input — the same crop, the same augmentation — at every step. Four set-ups are compared:
   - *fixed teacher:* teacher targets pre-computed once per image (from a resized image, a central crop, or an average over 1,000 crops), student sees random crops;
   - *independent noise:* each gets its own random crop;
   - *consistent teaching:* one random crop, given to both;
   - *function matching:* consistent teaching plus **aggressive mixup** (mixing coefficient uniform on [0, 1]) to create inputs between and beyond the training images, labelled by the teacher on the fly.
2. **Patience.** Train far longer than supervised practice: up to 10⁴–10⁶ epochs on small datasets, 9,600 on ImageNet.
3. **A strong teacher.** BiT-M-ResNet-152x2, **pre-trained on ImageNet-21k** (about 14 million images) and fine-tuned on the target dataset; roughly ten times the compute of the student. Student: ResNet-50 (group normalisation), trained from scratch.

**Tuning.** For every distillation setting on the four smaller datasets: all combinations of 4 learning rates × 5 weight decays × 4 temperatures. Design choices and hyperparameters are selected on a validation split; results are reported on the test split. Every run is plotted.

### Results

1. **Consistency decides the outcome (Fig. 3, Flowers102, 10,000 epochs).** All fixed-teacher and independent-noise settings plateau lower; consistent teaching is clearly better; function matching is best. The fixed-teacher students reach a far **lower distillation loss on the training set and generalise worse**: with pre-computed targets "using a fixed teacher leads to strong overfitting".
2. **Patience (Fig. 4).** With function matching the student's test accuracy keeps rising with training length and eventually **reaches the teacher's** on Flowers102 (1,020 images; up to one million epochs), Pets, Food101 and SUN397. "There is no overfitting even when we optimize for a 1M epochs." At the customary 100 epochs the distilled student is *worse* than simply fine-tuning a pre-trained ResNet-50.
3. **Baselines.** A ResNet-50 trained from scratch on labels, with learning rate and weight decay tuned, "is substantially outperformed by our student". A pre-trained ResNet-50 fine-tuned on labels "fares much better, but is eventually also outperformed".
4. **ImageNet (Fig. 5, Tables 1–2).** Teacher 83.0%. Fixed teacher: overfits after about 600 epochs. Function matching: 80.30 / 81.54 / 82.18 / 82.31% at 300 / 1,200 / 4,800 / 9,600 epochs. With a higher-resolution teacher 82.64%, with a two-model ensemble teacher 82.82% — against 77.2% for the original ResNet-50 and 80.7% for the best previous distilled one.
5. **The same recipe without a teacher (Fig. 7).** A ResNet-50 trained on labels with the same long schedule and mixup reaches about 76–78% and "starts to overfit for long training schedules".
6. **Out-of-domain inputs (Fig. 6).** Distilling a pet classifier using only food images gives about 30% accuracy; using related images (ImageNet) comes close to in-domain data given a longer schedule. "Distilling using in-domain data works the best."
7. **Optimisation.** A second-order optimiser (Shampoo) reaches in 1,200 epochs what Adam reaches in 4,800. Initialising the student from pre-trained weights helps short runs and makes no difference to long ones.

### What the authors conclude

"When performed correctly, knowledge distillation can be a powerful tool for reducing the size of large models without compromising their performance." The correct set-up is identical inputs for teacher and student, aggressive augmentation to enlarge the set of matching points, and very long training.

### Critical assessment

1. **The teacher knows things the training set does not contain.** It was pre-trained on 14 million images outside every target dataset. A student trained from scratch on 1,020 flowers cannot learn what that teacher knows from the labels; the teacher's outputs are the only channel for it. That the distilled student beats a from-scratch student "substantially" is therefore expected and is not evidence that a teacher trained on the *same* data helps. The fairer baseline, a fine-tuned pre-trained ResNet-50, is beaten only "eventually", after schedules of 10⁴–10⁶ epochs.
2. **The conditions for success are the ones the theory in review 5.7 requires:** a teacher that generalises far better than the student could from the labels; an effectively unlimited transfer set (mixup creates new inputs at every step); and a very long optimisation. The paper is the empirical confirmation that when those hold, plain output matching works — and, by its own short-schedule results, that when the last does not hold it does worse than fine-tuning.
3. **The baselines are properly tuned and the selection is on validation data.** This is the protocol standard our study aims for, and it is one reason the positive result is credible.
4. **The no-teacher control uses the same recipe (Fig. 7),** which rules out "long training plus mixup" as the explanation on ImageNet. It is run only on ImageNet and is a single curve per optimiser.
5. **Single runs.** With dozens of thousands of models trained for the sweeps, each final configuration is still one run; differences of a few tenths of a point on ImageNet between variants are not resolved. The headline gaps (2–5 points) are.
6. **Fidelity is not reported,** only accuracy; "eventually, the teacher will be matched" means accuracy parity. Review 6.1, which examined the same interventions, found that agreement with the teacher stays well below 100% even so.
7. **Cost.** 9,600 ImageNet epochs, or a million epochs on Flowers, is a budget few can spend; the authors say optimisation is the bottleneck.
8. **Classification with rich soft targets.** For a scalar regression output, "matching the function" is the same goal, but each matched point conveys one number.

### What it means for our study

- **The published RUL distillation set-up is this paper's "fixed teacher" condition — the worst of its four.** Teacher outputs are computed once for the training windows and the student is fitted to them on those same windows. Here that condition produced students that match the targets on the training set and generalise worse than every consistent variant. If the analogy holds for regression, the published set-up is not a fair test of what distillation can do, and a null there does not close the question. This is why our design has a function-matching arm: teacher evaluated on the fly on augmented windows (within-regime mixup; small jitter), the same augmented window given to both.
- **But the paper's success also depended on a teacher with outside knowledge, which RUL teachers lack.** An LSTM or attention teacher trained on the 100 FD001 engines has seen exactly what the student sees. Reviews 5.4–5.5 say that in that situation output matching is re-regularisation. So function matching on C-MAPSS is predicted to help less than it did here, and to help most with the one kind of teacher that does carry outside information: the frozen foundation-model adapter of review 4.7. The boundary analysis can state this as a two-by-two expectation — (same-data teacher or outside-knowledge teacher) × (fixed targets or function matching) — of which the main study runs the first row and the follow-up the second.
- **"Patience" has to be given to the baseline as well.** Students are small (about 9k parameters) and FD001 has under 18k windows, so long schedules are affordable on the pilot. Whatever schedule the distilled arm gets, the student-alone arm gets the same schedule and the same augmentation (the control of their Fig. 7). In their control the label-trained model over-fitted under the long schedule; with early stopping on validation ours should not, and the comparison is then at each arm's best validation epoch.
- **Mixup for sensor windows needs a rule.** Mixing two windows from different operating regimes or different life stages produces an input no engine generates. We mix only windows from the same regime key, and report the mixing distribution. Review 6.1 and review 5.8 both found that off-distribution inputs hurt.
- **No label term is a legitimate design here because the teacher is trusted;** for imperfect teachers reviews 5.6 and 5.7 warn against it. Our function-matching arm is run with and without the label term.
- **Protocol elements we take from it:** full grids for learning rate and weight decay for *every* arm including baselines; selection on validation, reporting on test; every run plotted.
- **Its claim, restated for our paper:** distillation works "when performed correctly" *and when the teacher has something to give*. Our study tests the first clause under conditions where the second is doubtful.

---

## 6.4 Teacher-assistant distillation — the "capacity gap" and an intermediate model to bridge it

Mirzadeh, Farajtabar, Li, Levine, Matsukawa, Ghasemzadeh. "Improved Knowledge Distillation via Teacher Assistant." Proceedings of the AAAI Conference on Artificial Intelligence 34, 2020. arXiv 1902.03393v2. Washington State University and DeepMind.

**Read:** the whole paper (8 pages), Tables 1–3 and the comparison table in Fig. 6, Figures 2–7 with captions; the appendix (in the code repository) was not available. **PDF:** `past-papers/6.4_Mirzadeh2020_teacher-assistant.pdf`. **Code:** public (github.com/imirzadeh/Teacher-Assistant-Knowledge-Distillation).

### What the paper sets out to do

Given a fixed small student and a fixed large pre-trained teacher, the obvious assumption is that the two "form a perfect transfer pair". The paper reports that a student distilled from a very large teacher can be worse than one distilled from a smaller teacher, names this the **capacity gap**, and proposes to insert a medium-sized "teacher assistant" (TA): distil teacher → TA, then TA → student.

### Method in detail

**Loss.** Standard: `(1 − λ)·cross-entropy(labels) + λ·τ²·KL(student, teacher)` at temperature τ.

**Observation motivating the method (Figs. 2–3).** A plain CNN student with 2 convolutional layers, distilled from teachers with 4, 6, 8 and 10 layers on CIFAR-10 and CIFAR-100: teacher accuracy rises with size; student accuracy first rises and then falls. Dually, with a 10-layer teacher, the *gain* from distillation over training alone is largest for a mid-sized student and smaller for both larger and smaller ones.

**Three competing factors proposed.** As the teacher grows: (1) it is a better predictor; (2) it becomes too complex for the student to mimic; (3) it becomes more certain, so its soft targets are "less soft". Factor 1 helps; factors 2 and 3 hurt.

**Teacher-assistant chain.** An intermediate network is distilled from the teacher and then serves as teacher to the student. Chains with several assistants (for instance 10 → 8 → 6 → 4 → 2) are also evaluated.

**Argument for why it should work.** A bound from statistical learning theory: the student's error from a teacher is (capacity of student / n)^α + approximation error, with a rate α that is assumed to be lower when the gap between learner and target is larger. Two small gaps are argued to be better than one large one. The authors note that they "work with the upper bounds not the actual performance".

### Experimental protocol

| Item | As stated |
|---|---|
| Data | CIFAR-10, CIFAR-100; one experiment on ImageNet |
| Networks | plain CNNs with 2–10 convolutional layers; ResNets with 8–110 blocks |
| Training | SGD with Nesterov momentum, learning rate 0.1, 150 epochs |
| Tuning | λ and τ by a tree-structured Parzen estimator |
| **Reported number** | "all the accuracy results reported in this paper, are the **top-1 test accuracy reached by the hyper-parameter optimizer after running each experiment for 120 trials**" |
| Variance | none reported |

### Results

**Table 1 (test accuracy, %).**

| Model, dataset | No distillation | Direct distillation | With one assistant |
|---|---|---|---|
| Plain CNN (S = 2, TA = 4, T = 10), CIFAR-10 | 70.16 | 72.57 | 73.51 |
| Plain CNN, CIFAR-100 | 41.09 | 44.57 | 44.92 |
| ResNet (S = 8, TA = 20, T = 110), CIFAR-10 | 88.52 | 88.65 | 88.98 |
| ResNet, CIFAR-100 | 61.37 | 61.41 | 61.82 |
| ResNet (S = 14, TA = 20, T = 50), ImageNet | 65.20 | 66.60 | 67.36 |

**Assistant size (Tables 2–3).** For the plain CNN the smallest assistant (4 layers) is best; for ResNets, 14 or 20 blocks. Proposed heuristic: choose the assistant whose accuracy is near the mean of teacher and student accuracies.

**Longer chains (Fig. 5, CIFAR-100).** Every chain beats direct distillation; the full chain through all sizes is best.

**Against other methods (ResNet-26 teacher; ResNet-8 and ResNet-14 students; CIFAR-10).** The assistant-trained student is reported ahead of FitNets, attention transfer, FSP, BSS and deep mutual learning, whose numbers are taken from another paper.

**Loss-surface plots.** The assistant-trained student is said to sit in a flatter minimum.

### What the authors conclude

"The size (capacity) gap between teacher and student is important"; "introducing intermediary TA networks improves the distillation performance", and more assistants improve it further.

### Critical assessment

1. **Every number in the paper is the best test accuracy over 120 hyperparameter trials.** There is no validation set and no repeated run: each cell is the maximum of 120 draws evaluated on the test data. A maximum over many noisy evaluations is biased upward, and more so for procedures with more stages — the assistant pipeline runs the 120-trial search twice (teacher → assistant, assistant → student), a four-assistant chain five times. Whether the undistilled baseline, which has no λ or τ to tune, also received 120 trials is not stated.
2. **Several of the claimed gains are smaller than any plausible noise.** ResNet rows: direct distillation improves on no distillation by 0.13 (CIFAR-10) and 0.04 (CIFAR-100) points; the assistant adds 0.33 and 0.41. For comparison, the five-run standard deviations in review 6.2 for similar networks on CIFAR-10 are 0.1–0.3 points. On these rows the paper's own data show that *direct distillation does nothing* for a ResNet-8, and the assistant's contribution is within selection noise.
3. **The plain-CNN rows show large gains (2.4–3.5 points from distillation) with tiny further gains from the assistant (0.35–0.94).** A 2-layer CNN reaching 70% on CIFAR-10 is a very weak, under-fitted model; that almost any auxiliary signal helps it is the "under-fitted student" case of reviews 5.1 and 5.2.
4. **An independent test with repeated runs found the opposite.** Cho and Hariharan (review 6.2), five runs per cell, WideResNet students: large → medium → small gives 7.99 ± 0.24% error against 8.03 ± 0.14% for large → small directly, and both are worse than medium → small (7.68 ± 0.26). Step-wise distillation "does not work".
5. **The non-monotone curve itself (Fig. 2) is the paper's durable observation,** reported in the same year by review 6.2 with repeated runs. That students do not benefit more from larger teachers is established; the proposed remedy is not.
6. **The theoretical argument assumes its conclusion:** the rate exponent is posited to be smaller for larger gaps. It is an inequality between upper bounds with unknown constants.
7. **The comparison with other methods mixes sources:** the competitors' figures come from another paper's runs; the proposed method's from this paper's best-of-120.
8. **"The full chain is best" has no cost accounting.** A five-stage chain trains five networks; an ensemble or a longer schedule given the same compute is not compared.

### What it means for our study

- **We cite the paper for the capacity-gap observation and for the three-factor explanation, not for the remedy.** Factor 3 (a confident teacher gives uninformative soft targets) has no analogue for a scalar output; factor 2 (the student cannot mimic) is doubtful for scalar regression, where matching one number per window is easy. That leaves factor 1 alone: in regression, a bigger teacher should help exactly to the extent that it is more accurate. If our size sweep nevertheless shows an inverted U, the cause must be something else — for instance that larger teachers fit the training labels more exactly, so that their outputs on training windows approach the labels and stop carrying any smoothing (the early-stopped-teacher argument of review 6.2, and the denoising account of review 5.3). The analysis therefore records, for each teacher, its *training-set* error next to its test error: a teacher with near-zero training error offers targets indistinguishable from labels.
- **A teacher-assistant condition is not in the main design.** It is contradicted under better protocol, and with roughly 9k-parameter students and teachers of at most a few hundred thousand parameters the size ratio in our study (about 10–25×) is no larger than the 2-versus-10-layer CNN case. One intermediate-teacher condition is kept on the pilot only, as part of the teacher-size axis, so the claim can be checked for regression at negligible cost.
- **The paper is a worked example of the selection problem our protocol is designed to remove:** the test set chooses hyperparameters; multi-stage methods get more draws; no variance is shown. Our rules — selection on validation engines only, an equal number of configurations per arm *counted over all stages of a pipeline*, the same number of seeds for all arms — answer each point. The second rule is easy to miss: a two-stage method (for example hint pre-training followed by distillation, or CAKD's stages) is charged for the tuning of both stages.
- **The student-size axis of our design is the dual experiment of its Fig. 3** (gain against student size at a fixed teacher). Their curve peaks at a mid-sized student. We run five student sizes and report the gain with an interval at each.

---

## 6.5 The original paper — "Distilling the Knowledge in a Neural Network"

Hinton, Vinyals, Dean. "Distilling the Knowledge in a Neural Network." NIPS Deep Learning and Representation Learning Workshop, 2014. arXiv 1503.02531v1, 9 March 2015. Google.

**Read:** whole paper (9 pages), all five tables. **PDF:** `past-papers/6.5_Hinton2015_distilling-knowledge.pdf`. **Code:** none.

### What the paper sets out to do

Training and deployment have different needs: a "cumbersome" model (an ensemble, or one very large regularised net) extracts structure best; a small model is what can be served. The paper proposes a way of training the small model to behave like the cumbersome one — "distillation" — building on the model compression of Buciluǎ, Caruana and Niculescu-Mizil. The paper is in our review as the source of the definitions, and because its own text states, more carefully than later citations do, what the method is and when it should work.

### The argument, in the paper's terms

- **Knowledge is the function, not the weights:** "a learned mapping from input vectors to output vectors".
- **Where the extra information is:** in the probabilities the big model gives to the *wrong* classes. "An image of a BMW … may only have a very small chance of being mistaken for a garbage truck, but that mistake is still many times more probable than mistaking it for a carrot." These ratios "tell us a lot about how the cumbersome model tends to generalize", and they define "a rich similarity structure over the data".
- **Why it should help:** soft targets with high entropy "provide much more information per training case than hard targets and much less variance in the gradient between training cases, so the small model can often be trained on much less data".
- **The assumption about the teacher:** it "generalizes well because, for example, it is the average of a large ensemble of different models".

### Method in detail

**Softened softmax.** `q_i = exp(z_i/T) / Σ_j exp(z_j/T)`. A temperature T > 1 spreads probability onto the wrong classes so that their ratios influence the loss.

**Loss.** A weighted average of two cross-entropies:
- with the teacher's soft targets, both models at temperature T, multiplied by T² so that its gradient scale does not change with T;
- with the true labels at temperature 1, given "a considerably lower weight".

**Transfer set.** "The same training set or a separate 'transfer' set", possibly unlabelled.

**Relation to logit matching (Section 2.1).** At high temperature, and with logits zero-meaned per case, the gradient of the soft-target loss with respect to a student logit is `(z_i − v_i)/(N·T²)`: distillation becomes minimising `½(z_i − v_i)²`, the squared difference between student and teacher logits — Caruana's method. At lower temperature the very negative logits, which are "almost completely unconstrained" by the teacher's training and "could be very noisy", are ignored; which is better "is an empirical question".

### Experiments and results

**MNIST.**

| Model | Test errors (of 10,000) |
|---|---|
| Large net: 2 × 1200 units, dropout, weight constraints, jittered inputs | 67 |
| Small net: 2 × 800 units, **no regularisation** | 146 |
| Small net "regularized solely by adding the additional task of matching the soft targets" (T = 20) | 74 |

- With 300 or more units per layer, any temperature above 8 works; with 30 units, temperatures of 2.5–4 are best.
- With every example of the digit 3 removed from the transfer set, the distilled net makes 206 errors (133 on threes); after raising the bias of class 3 by an amount "which optimizes overall performance on the test set", 109 errors, with 98.6% of threes correct.

**Speech (Android acoustic model; 85 M parameters; about 700 M training frames).**

| System | Frame accuracy | Word error rate |
|---|---|---|
| Single model | 58.9% | 10.9% |
| Ensemble of 10 (different initialisations) | 61.1% | 10.7% |
| Single model distilled from the ensemble | 60.8% | 10.7% |

Temperatures {1, 2, 5, 10} tried, weight 0.5 on the hard targets; the best is reported. "More than 80% of the improvement" of the ensemble is retained. Teacher and student have the **same architecture**.

**Soft targets as regularisers (Table 5).** Trained on only 3% of the speech data: hard targets give 67.3% training and 44.5% test accuracy (with early stopping); soft targets from the full-data model give 65.4% and 57.0%, with no early stopping needed.

**Specialists (JFT, 100 M images).** A generalist plus 61 specialist models on confusable class clusters: 25.0% → 26.1%. Distilling the specialists back is left as future work.

### What the authors conclude

"Distilling works very well for transferring knowledge from an ensemble or from a large highly regularized model into a smaller, distilled model." The section heading for the 3%-data experiment is "Soft Targets as Regularizers".

### Critical assessment

1. **The paper itself describes the MNIST effect as regularisation.** The small net that scores 146 errors has *no regularisation*; the large net has dropout, weight constraints and input jitter. The distilled small net is "regularized solely by" the soft targets. The comparison is between an unregularised model and the same model with one regulariser added; a small net with dropout and jitter is not shown. From the first paper, the baseline question is open.
2. **The speech result is an ensemble compressed into one of its own members.** There is no capacity gap. The gain (58.9 → 60.8% frame accuracy; 10.9 → 10.7% word error) is the gain of ensembling, moved into a single model: variance reduction transferred through the targets. A teacher's advantage here is a specific, well-understood one.
3. **In both experiments the teacher has something the student-alone model lacks:** regularisation and augmented data (MNIST); ten models' worth of averaging (speech); or, in the 3% experiment, 33 times more data. In none of them is the teacher merely a larger network trained on the same data in the same way.
4. **The argument for soft targets is specific to classification with many classes.** The information is in the relative probabilities of wrong classes. A scalar regression output has no wrong classes; a point prediction carries one number, the same kind of object as the label. The paper's reasoning gives no grounds to expect its effect in scalar regression, and the high-temperature limit it derives — squared error between student and teacher outputs — is, for a single output, exactly the loss whose minimiser is a blended label.
5. **Hyperparameters were chosen on test data in the MNIST omitted-digit experiment** (the bias "which optimizes overall performance on the test set") and the best temperature of four is reported for speech. No repetitions or intervals anywhere; it is a workshop paper and says its MNIST experiments are "preliminary".
6. **"A lower weight on the hard targets" and "the small model cannot exactly match the soft targets"** are stated as observations; later work (reviews 6.1, 6.2) made them central.
7. **What has lasted.** The temperature-softened loss; the idea of a transfer set distinct from the training set; the identification of soft targets as regularisers; and the framing of knowledge as a function.

### What it means for our study

- **The founding paper supports the regularisation reading, in its own words.** We can cite it directly for the statements that soft targets act as a regulariser and that the benefit shown was over an unregularised small model. Our H2 is not a revisionist claim.
- **Its conditions for success define the boundary we test.** In each positive result the teacher embodied one of: an ensemble; stronger regularisation; more data. Our design includes a teacher of each kind where feasible on C-MAPSS — an ensemble teacher (ensemble of the teacher architecture), a single large regularised teacher, and (as the follow-up) a teacher with outside data (review 4.7) — and, for each, the teacher-free arm that supplies the same ingredient directly: an ensemble of students for the first, a regularisation sweep on the student for the second. If the teacher-free arm closes the gap, the teacher was a vehicle for that ingredient.
- **Why the binned-response arm exists.** The only way to give a regression teacher "wrong-class probabilities" is to turn the output into a distribution over bins (LiteGKD, review 1.4; ordinal targets, review 3.3) or to give it a predictive variance (review 3.6). The binned arm tests whether the classification mechanism can be recreated for RUL. Its teacher-free control is a student trained on a *label-smoothed* histogram (a Gaussian around the true bin) — the same soft target without a teacher.
- **Scalar matching is the high-temperature limit and is expected to be inert** beyond its regularising effect; the paper's Section 2.1 and our blended-label identity say the same thing.
- **The 3%-data experiment suggests a data-size axis.** Soft targets from a full-data teacher rescued a model trained on 3% of the data. The RUL analogue — a teacher trained on all engines, a student trained on few — is a legitimate case of a teacher with more information, and it is cheap: train students on 10%, 25%, 50% and 100% of the training engines, with and without the full-data teacher. We add this to the boundary analysis on FD001. It is the condition under which the theory (review 5.7) and this paper both predict a real gain; finding one there and none at 100% would locate the boundary.
- **Transfer set ≠ training set** was in the original definition; the published RUL work always uses the training set. The transfer-set axis (review 5.7) restores the original option.

---

## 6.6 Low fidelity as a feature — teacher diversity, augmentation strength and student accuracy

Guo, Zhong, Liu, Feng, Ma. "Why does Knowledge Distillation Work? Rethink its Attention and Fidelity Mechanism." arXiv 2405.00739v1, 30 April 2024 (later in Expert Systems with Applications). North China Electric Power University and Amazon.

**Read:** the main paper in full (17 pages of text: Sections 1–7, Table 1, Figures 1–4 with captions); the appendices on settings (A), the A/B test (C) and the three-teacher and Transformer variants (E, F) at the level of their summaries in the main text. **PDF:** `past-papers/6.6_Guo2024_why-KD-works-attention-fidelity.pdf`. **Code:** public (github.com/zisci2/RethinkKD).

### What the paper sets out to do

Stanton et al. (review 6.1) showed that students often do not match their teachers and that matching better does not always generalise better, and blamed optimisation. This paper asks whether low fidelity is a defect at all. Its hypothesis: when the teacher is an ensemble whose members attend to different parts of the input, the student learns a broader view than any one teacher has, generalises better, and *therefore* agrees less with the teachers. Low fidelity would then be "an underlying characteristic rather than a pathology".

### Method in detail

**Set-up.** Ensemble distillation with two (or three) teachers. Each teacher is a ResNet-50 **pre-trained on ImageNet** and fine-tuned on the target data; the student is a ResNet-18 trained from scratch with the standard loss: cross-entropy on labels plus the mean of the temperature-scaled distillation terms for the teachers.

**Manipulation.** Each of teacher 1, teacher 2 and the student is trained with either weak augmentation (crops, flips, colour jitter) or strong augmentation (AutoAugment or RandAugment), giving the eight combinations T1{w,s} T2{w,s} S{w,s}.

**Measurements.**
- *Teacher diversity:* intersection-over-union (IoU) of the two teachers' class-activation attention maps on each image.
- *Fidelity:* top-1 agreement and KL divergence between the averaged teachers and the student; mutual information between their outputs.
- *Augmentation strength:* "affinity" = (accuracy of the student on augmented validation data) / (accuracy on clean validation data); lower affinity is read as stronger augmentation.
- *Generalisation:* validation accuracy; train–validation accuracy gap.

**A/B test for causality.** Control: ordinary ensemble distillation. Treatment: each training image is cut into a left and a right half, one given to each teacher, forcing their attention apart.

**Logit standardisation.** The z-score normalisation of logits proposed by Sun et al. (2024) to make teacher matching easier is compared with plain distillation.

**Data.** CIFAR-100 and ImageNet, each in a balanced and a long-tailed version.

### Results

**Table 1 (student validation accuracy by combination).**

| Dataset | Lowest | Highest | Combination with the highest |
|---|---|---|---|
| CIFAR-100 | 0.7952 (all weak) | 0.8195 | T1 strong, T2 weak, S strong |
| CIFAR-100, long-tailed | 0.4621 (all weak) | 0.5220 | T1 strong, T2 weak, S strong |
| ImageNet | 0.6878 | 0.6917 | T1 strong, T2 weak, S strong |
| ImageNet, long-tailed | 0.4791 (all weak) | 0.4968 | T1 weak, T2 strong, S strong |

- Across the eight combinations per dataset, lower teacher-attention IoU goes with higher student accuracy (Fig. 2), and lower student–teacher agreement and mutual information go with higher student accuracy (Fig. 3).
- Mixed-strength teachers (one strong, one weak) are at least as good as two strongly augmented teachers.
- In the half-image test, fidelity is lower in the treatment group in more than 95% of trials, with "comparable generalization performance".
- Logit standardisation reduces the train–validation gap in most cases and *lowers* fidelity.

### What the authors conclude

"Stronger data augmentation fosters a broader perspective provided by the divergent teacher ensemble and lower student-teacher mutual information, benefiting generalization." Optimising for mimicry "does improve the student generalization ability but is still at the cost of fidelity reduction". Designers should emphasise "increased diversity in teacher attentions and reduced mimicry".

### Critical assessment

1. **The evidence is correlational across eight configurations per dataset, each run once.** The scatter plots have eight points. No repetitions, no intervals. On ImageNet the whole range of student accuracy is 0.39 percentage points (68.78–69.17%), which a single-run design cannot resolve.
2. **The manipulation changes the student's own training at the same time.** In every dataset the four best combinations are the four in which the *student* is strongly augmented. Strong augmentation of the student lowers its fit to anything on the training set — labels and teachers alike — and improves its generalisation, with or without diverse teachers. The correlation "lower fidelity, higher accuracy" is therefore largely "stronger student augmentation, higher accuracy and lower training agreement". Comparing only within the strong-student rows, the differences attributable to teacher diversity are a few tenths of a point (CIFAR-100: 0.8129–0.8195).
3. **There is no student trained without teachers** under each augmentation. Without it, the benefit of the teachers cannot be separated from the benefit of the augmentation.
4. **The "p-value" is a proportion of trials,** not a test statistic with a sampling distribution, and the half-image treatment changes the teachers' accuracy and input, not only their attention overlap. The test shows that giving the teachers disjoint inputs lowers student–teacher agreement — unsurprising — and not that diversity causes better generalisation (accuracy was "comparable").
5. **"Affinity" as a measure of augmentation strength depends on the student being evaluated,** so the x-axis of the central plots is itself an outcome of training.
6. **Fidelity is measured on the training data during training,** where augmentation directly makes matching harder (review 6.1, Section 6); the test-set fidelity with the independent-teacher control of review 6.1 is not reported.
7. **The teachers are pre-trained on ImageNet and the students are not,** so on CIFAR-100 the teachers carry outside information; the paper does not discuss how this bears on its conclusions.
8. **What can be kept.** The paper adds further observations, on four datasets, that student accuracy and student–teacher agreement can move in opposite directions, and that a method designed to ease matching (logit standardisation) improved generalisation while reducing fidelity. Both agree with review 6.1. The causal story about attention diversity is not established.

### What it means for our study

- **It is a second, weaker, source for "fidelity is not benefit"**, and is cited after Stanton et al. for that point only. Our H3 does not depend on it.
- **It is an example of the confound our design removes:** an intervention applied to teacher and student together, with no teacher-free arm under the same intervention. In our study every training ingredient given to a distilled student (augmentation, schedule, regularisation) is given identically to the student trained alone.
- **Teacher diversity is relevant to the multi-teacher RUL papers** (Ren et al., review 1.11; the reinforced multi-teacher selection of review 1.7). Their teachers differ in architecture, and the simple average of three teachers is already most of the reported gain. If diversity matters, a negatively correlated or deliberately heterogeneous teacher ensemble should beat a homogeneous one of the same average accuracy. Our plan has a negative-correlation-learning arm; this paper is a reason to report, for any ensemble teacher, the pairwise correlation of its members' errors alongside its accuracy, so that "diversity" is a number.
- **Measure fidelity on held-out engines, not on training windows.** Training-set agreement falls mechanically with any regularisation of the student; only test-set fidelity against the independent-teacher control is interpretable (review 6.1).
- **A warning about single-run correlation plots:** eight unrepeated points do not support a mechanism. Our boundary analysis relates the gain to moderators (teacher–student gap, student size, label noise, transfer-set size) using per-seed data and reports uncertainty on each slope.

---

## 6.7 Distillation scaling laws — when distillation beats supervised training under a fixed budget

Busbridge, Shidani, Weers, Ramapuram, Littwin, Webb. "Distillation Scaling Laws." Proceedings of the 42nd International Conference on Machine Learning (ICML), PMLR 267, 2025. arXiv 2502.08606v2. Apple and University of Oxford.

**Read:** the main paper in full (9 pages: Sections 1–6, Tables 1–3, Figures 1–9 with captions); from the 60-page appendix, the extended background on the capacity gap (B.3), the kernel-regression and MLP demonstrations of the capacity gap (C.1–C.2), the reconciliation with the "patient teacher" result (D.1, Table 4), and the summary statements of the additional application results (D.2). The fitting procedure and coefficient tables (F) and the parameter/FLOP accounting (H) were read at the level of headings. **PDF:** `past-papers/6.7_Busbridge2025_distillation-scaling-laws.pdf`. **Code:** none.

### What the paper sets out to do

Language-model distillation consumes very large compute, and reports conflict on whether a distilled model is better than one trained directly. The paper asks, with a controlled sweep: given a total compute budget and a target student size, **is it better to distil or to train the student on the data — and how should compute be split between teacher and student?** It answers by fitting a predictive law for the student's loss.

### Method in detail

**Setting.** Transformer language models from 143 M to 12.6 B parameters, trained on up to 512 B tokens. Student loss: `(1 − λ)·next-token cross-entropy + λ·τ²·KL(teacher, student)` (plus a small stabilising term); in the main experiments pure distillation (λ = 1, τ = 1). The student is distilled on data from the **same distribution the teacher was trained on**, with essentially no repetition.

**Supervised scaling law (known form).** `L(N, D) = E + (A/N^α + B/D^β)^γ` for a model of N parameters trained on D tokens.

**Experimental protocols.** Students varied at fixed compute against fixed teachers; teachers varied at fixed compute (trading teacher size against teacher training data) against fixed students; and a wide grid of both.

**Two empirical findings that shape the law.**
1. Teacher size and teacher training data affect the student **only through the teacher's own loss** `L_T`. A small, long-trained teacher and a large, briefly trained one with the same loss give the same student.
2. **A capacity gap exists:** as the teacher's loss falls, the student's loss falls to an optimum and then *rises*.

**Distillation scaling law (Eq. 8).** `L_S = L_T + (student-ability-to-mimic term)`, in which the second term is a power law in student size and distillation tokens multiplied by a *broken* power law in `L_T` whose break occurs where the ratio of the teacher's loss to the loss the student would reach by itself, `L_T / L̃_S`, crosses a fitted constant. The law satisfies three sanity limits: an infinitely capable student matches any teacher; a random teacher gives a random student; too capable a teacher hurts. Fit and extrapolation errors are about 1%; coefficients carry bootstrap 90% intervals.

**Compute accounting.** Student training, plus (optionally) the teacher's inference to produce targets, plus (optionally) the teacher's own training. Four scenarios, from "teacher is free" to "teacher must be trained and used once".

### Results

1. **"Supervised learning always outperforms distillation given enough student compute or tokens."** With modest data, distillation is ahead; with enough data, the directly trained student is at least as good. With the best possible teacher and unlimited distillation data, distillation only *equals* supervised training.
2. **The crossover moves up with student size.** The budget below which distillation is preferable grows with the student; small students reach the point where direct training wins sooner.
3. **If the teacher must be trained and is used for one student, direct training is always better.** "If the only aim is to produce the best model of a target size and you do not already have access to a teacher, then supervised learning should be used." Distillation pays when the teacher exists already or serves many students.
4. **The capacity gap is a gap in learning capacity, not in size.** What matters is the ratio of teacher and student *losses on the task*; the optimal teacher loss decreases as a power law with student size.
5. **A student can outperform its teacher** (when the teacher is weak relative to what the student could learn).
6. **Reconciliation with the patient-teacher result (review 6.3; Appendix D.1).** In that work the teachers were pre-trained on ImageNet-21k and the students saw only the small target dataset, so the students "do not see the teacher training distribution directly, whereas ours do", and "there is no supervised baseline where a supervised model has access to both ImageNet21k and the target dataset". Long distillation does keep improving the student here too; it is just not better than spending the same compute on direct training.
7. **Capacity gap in kernel regression (Appendix C.1).** Teacher and student are functions in spans of the first m and n basis functions, each under a norm constraint, with infinite data. The student's error as a function of teacher capacity m is proved to be U-shaped: decreasing for m < n, increasing for m ≥ n. Mechanism: a norm-constrained teacher with more basis functions spreads its limited norm over components the student cannot represent, so the coefficients it gives to the components the student *can* represent are scaled down; the student inherits an over-shrunk target. A synthetic MLP task (four trials per point) shows the same U-shape when the teacher's width or training time is increased.

### What the authors conclude

"Distillation is only more efficient than supervised learning if (i) the total compute or tokens used for distillation is not larger than a student size-dependent threshold, and (ii) a teacher already exists, or the teacher to be trained has applications beyond its use in a single distillation."

### Critical assessment

1. **This is the largest controlled study of distillation, and its headline is a boundary statement, not an endorsement.** With matched resources and a proper supervised baseline, distillation is a way to reach a given student quality with *less student-side data or compute*, when a good teacher is already paid for. It never yields a better final student than direct training with enough data. That reframes the claim made in applied papers ("distillation improves the student") as a claim about a low-resource regime.
2. **The regime matters and differs from ours in every dimension:** next-token prediction over a vocabulary of tens of thousands (very rich soft targets); billions of non-repeated tokens (no over-fitting, no multi-epoch training); models of 10⁸–10¹⁰ parameters. C-MAPSS has under 20k windows seen for hundreds of epochs, a scalar target, and 10⁴-parameter students. The functional form of the law cannot be transferred. The *qualitative* statements are what we take.
3. **The key qualitative statement — the teacher matters only through its own loss — is well supported** (teachers of different size and data but equal loss collapse onto one curve) and is a strong simplification: it says the search over teacher architectures can be replaced by a search over teacher quality.
4. **The capacity-gap law is fitted, and the break point is a fitted constant;** the kernel-regression argument that explains it depends on a norm constraint on the teacher. It shows one sufficient mechanism (a regularised teacher shrinks what it passes to a smaller student), not the only one.
5. **Single training runs underlie each point** (unavoidable at this scale); the law is validated by extrapolation error, and the coefficient intervals come from resampling runs, not from repeated seeds.
6. **Pure distillation (no label term) is used for the law;** the appendix ablates the mixing weight and temperature and finds pure distillation at temperature 1 a reasonable default in their regime. That finding is specific to abundant fresh data.
7. **Strengths.** A real supervised baseline at matched compute; compute accounting that includes the teacher; explicit reconciliation with apparently conflicting earlier work; a clear statement of when not to distil.

### What it means for our study

- **It supplies the correct form of the practical question.** Not "does distillation improve the student?" but "under the same total budget, with the teacher's cost counted, is the distilled student better than the directly trained one?" Our RQ4 adopts this accounting: for each arm we report GPU-hours including teacher training, and compare with a student given that same total budget for its own tuning and seeds. On C-MAPSS the teacher must be trained for the purpose and is used for a handful of students — the scenario in which this paper finds direct training always preferable.
- **It predicts where on our axes an effect should appear.** Distillation helps in the low-data regime and loses its advantage as student-side data grow. The data-fraction axis added from review 6.5 (students trained on 10–100% of engines with a full-data teacher) is the regression analogue of their token-budget axis. The prediction is a positive gain at small fractions shrinking to zero at 100%.
- **"Only the teacher's loss matters" simplifies our teacher choice and gives a moderator for the boundary analysis.** Instead of treating teacher architecture as a factor, we use the teacher's validation RMSE as a continuous moderator: across teachers (LSTM, attention model, ensemble, early-stopped checkpoints) we plot the distilled student's error against the teacher's error. Their result predicts a single curve, with an optimum; early-stopped checkpoints of one teacher give several points on it at no training cost.
- **The capacity gap has a regression-specific mechanism we can test.** In the kernel-regression argument the over-capable, norm-constrained teacher hands the student an over-shrunk function on the student's subspace. For RUL the observable consequence would be a distilled student whose predictions are *compressed towards the mean* relative to the student trained alone (slope of prediction against truth below that of the baseline). We add the calibration slope of predicted against true RUL to the per-arm diagnostics. It also connects to the sign rule of review 5.5: an over-regularised teacher is the case where the optimal mixing weight is negative.
- **It explains the disagreement between reviews 6.2 and 6.3 in a way that carries to RUL:** distillation looked excellent where the teacher had data the student and the supervised baseline never saw, and looked poor where everything shared one dataset. C-MAPSS distillation as published is the second situation.
- **Limits of transfer, stated in our paper:** the law itself is for language models at scale; we cite its conclusions as hypotheses for a small-data regression setting, which our experiment then tests.

---

## What Part 6 establishes

1. **The founding paper describes its own effect as regularisation, and its teachers always had something the student lacked.** In Hinton et al. (6.5) the MNIST student that scores 146 errors has no regularisation and is "regularized solely by" the soft targets; the speech result compresses a ten-model ensemble into one of its members; the low-data result gives the teacher 33 times more data. In no experiment is the teacher merely a larger network trained on the same data in the same way.

2. **The argument for soft targets does not apply to a scalar.** The information is in the relative probabilities of wrong classes (6.5). A point prediction of RUL has no wrong classes. The paper's own high-temperature limit is squared error between outputs — for one output, the blended-label loss.

3. **Fidelity and generalisation are different quantities, and often move in opposite directions.**
   - Students do not match their teachers even on the training set, even at equal capacity (6.1: 78–83% training agreement after up to 5,000 epochs).
   - In self-distillation, more fidelity means less accuracy; a student can beat an equal-capacity teacher only by failing to copy it (6.1).
   - Stopping the teacher term early gives better students with *higher* distillation loss (6.2).
   - A method built to ease matching improved generalisation and lowered fidelity (6.6).
   - Agreement with the teacher is only interpretable against a control: a student distilled from an independent teacher (6.1).

4. **Bigger and better teachers do not make better students.** Student accuracy rises then falls with teacher size (6.2 with five seeds; 6.4; 6.7 at scale). On ImageNet standard distillation made a ResNet-18 worse with every teacher tried (6.2). At scale, teacher size and teacher data matter only through the teacher's own loss, and the capacity gap is a gap in learning capacity, not in parameter count (6.7).

5. **The proposed remedies point to schedule and smoothing, not to transfer.** Early-stopped teachers and early-stopped distillation help (6.2); teacher-assistant chains were reported to help on best-of-120-on-test figures (6.4) and did not help under five-seed evaluation (6.2); five generations of self-distillation, ensembled, lose to five independently trained models, ensembled (6.2).

6. **The strongest positive result has identifiable preconditions (6.3):** identical inputs for teacher and student at every step; aggressive mixup to create new matching points; very long training; and a teacher pre-trained on 14 million outside images. The "fixed teacher" condition — targets computed once on the training inputs, which is what every RUL paper does — was the worst of its four set-ups and over-fitted.

7. **With matched resources, distillation is a low-data, existing-teacher technique (6.7).** "Supervised learning always outperforms distillation given enough student compute or tokens"; if the teacher must be trained and serves one student, direct training is always preferable. The reconciliation with 6.3 is that 6.3's teachers held data the student and the supervised baseline never saw.

8. **A regression-specific mechanism for the capacity gap exists (6.7, appendix):** a norm-constrained teacher with more capacity spreads its norm over components the student cannot represent and hands the student an over-shrunk function. This links to the sign rule of review 5.5.

9. **Selection and repetition decide what is believable.** 6.4 reports the maximum over 120 trials on the test set, and more stages mean more draws; 6.6 rests on eight unrepeated configurations per dataset in which the student's own augmentation is confounded with teacher diversity; 6.2 and 6.1 use repeated runs and controls and reach more cautious conclusions.

10. **What this adds to our design.**
    - *Report fidelity for every arm,* on held-out engines, with the independent-teacher control (6.1). Read each arm on two axes — change in error, change in fidelity — as the core table of the boundary analysis.
    - *Teacher quality as a continuous moderator* (6.7): plot the distilled student's error against the teacher's validation error across teachers and across early-stopped checkpoints of one teacher (6.2).
    - *Schedule control:* the teacher term switched off for the final phase of student training (6.2).
    - *Function-matching arm:* teacher evaluated on the fly on within-regime mixup windows, with and without the label term, and with the same schedule and augmentation given to the student alone (6.3).
    - *Data-fraction axis:* students trained on 10–100% of engines with a full-data teacher (6.5, 6.7) — the condition under which a teacher holds more information than the student's data.
    - *Matched ingredients:* for an ensemble teacher, an ensemble of students; for a regularised teacher, a regularisation sweep on the student (6.5).
    - *Cost accounting:* GPU-hours including teacher training, against a student given the same total budget (6.7).
    - *Budget counted over all stages* of a multi-stage method (6.4).
    - *Diagnostics:* label-fit and teacher-fit reported separately (6.2); the teacher's training-set error (6.4); the calibration slope of predicted against true RUL, to detect over-shrunk students (6.7).

11. **The position this gives our paper.** Distillation works "when performed correctly" *and when the teacher has something to give*. Published RUL distillation uses the weakest set-up (fixed targets, same data, same labels) with teachers that have seen only what the student sees. Our study tests whether anything remains under those conditions once the baseline is tuned, and locates the conditions (less student data, more transfer inputs, noisier labels, an outside-knowledge teacher) under which something should.
