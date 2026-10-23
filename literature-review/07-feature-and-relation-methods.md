# Part 7 — Feature- and relation-level distillation methods

Four methods that transfer something other than the output: full intermediate features (FitNets), activation-energy maps (attention transfer), pairwise distances and angles (RKD), and neighbourhood probabilities (PKT). The RUL papers of Part 1 use all four as baselines, and CAKD reports each on C-MAPSS (FD001: FitNet 15.00, attention transfer 13.48, PKT 13.57, RKD 13.63, against a student alone at 15.65). They are the feature-level arms of our design and our replication targets.

Loss definitions are given exactly as in the papers, because we implement them. Each review follows the template described at the head of Part 1. PDFs are in `past-papers/`, named by section number.

**Sections.** 7.1 Relational knowledge distillation (RKD) · 7.2 FitNets · 7.3 Attention transfer · 7.4 Probabilistic knowledge transfer (PKT)

---

## 7.1 Relational knowledge distillation (RKD) — transferring distances and angles between samples

Park, Kim, Lu, Cho. "Relational Knowledge Distillation." IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 2019, pp. 3967–3976. POSTECH and Kakao.

**Read:** whole paper (8 pages of content), all six tables and Figures 2–4. **PDF:** `past-papers/7.1_Park2019_RKD.pdf`. **Code:** public (cvlab.postech.ac.kr/research/RKD).

### What the paper sets out to do

Almost all distillation methods make the student reproduce the teacher's output (or an intermediate activation) *for each input separately*; the paper calls this individual distillation. It proposes instead to transfer the **relations among the teacher's outputs for several inputs** — the geometry of a batch in the teacher's representation space — on the argument that "what constitutes the knowledge is better presented by relations of the learned representations than individuals of those".

### Method in detail

**General form.** For tuples of n examples, a *relational potential* ψ is computed on the teacher's representations `(t_1 … t_n)` and on the student's `(s_1 … s_n)`, and a loss penalises the difference: `L_RKD = Σ l(ψ(t_1..t_n), ψ(s_1..s_n))`. Individual distillation is the special case n = 1 with ψ the identity.

**Distance-wise loss (RKD-D).** For each pair in the mini-batch, `ψ_D(t_i, t_j) = ‖t_i − t_j‖ / μ`, with μ the **mean pairwise distance in the mini-batch**, computed separately for teacher and student. Loss: Huber loss between the teacher's and the student's normalised distances. The normalisation makes the loss indifferent to the overall scale of each embedding, and so to their dimensions.

**Angle-wise loss (RKD-A).** For each triplet, the cosine of the angle at the middle point: `ψ_A = ⟨(t_i − t_j)/‖t_i − t_j‖, (t_k − t_j)/‖t_k − t_j‖⟩`. Loss: Huber loss between teacher and student cosines. Invariant to scale, rotation and translation.

**Use.** `L_task + λ·L_RKD`; all pairs and triplets within the mini-batch are used. The representation f can be any layer. The authors state a limit: because the losses do not transmit individual values, they are "not adequate to use … alone" where "the individual output values themselves are crucial, e.g., softmax layer for classification"; there they must accompany a task loss or an individual distillation loss.

**Why a student might exceed its teacher.** "Continuous target labels of RKD (e.g., distance or angle) may also carry useful information, which cannot properly be encoded in binary (positive/negative) ground-truth labels."

### Experimental protocol

| Task | Teacher → student | Data | Notes |
|---|---|---|---|
| Metric learning (image retrieval) | ResNet-50 with 512-d embedding, triplet loss → ResNet-18 with 16–128-d embedding; both **ImageNet-pretrained** | CUB-200-2011, Cars 196, Stanford Online Products | RKD applied to the final embedding; **no task loss** for the student |
| Classification | ResNet-50 → VGG-11 (CIFAR-100); ResNet-101 → ResNet-18 (Tiny ImageNet) | — | RKD on the last pooling layer, with cross-entropy |
| Few-shot | prototypical network → same architecture | Omniglot, miniImageNet | self-distillation |

Competing methods' hyperparameters tuned by grid search. Single runs; confidence intervals only for miniImageNet (over evaluation episodes).

### Results

**Metric learning (recall@1; Table 1).**

| Student embedding | Cars 196: triplet baseline | FitNet | Attention | DarkRank | RKD-DA (no L2 norm) |
|---|---|---|---|---|---|
| 16-d | 45.39 | 57.46 | 46.44 | 64.00 | 66.04 |
| 128-d | 68.79 | 73.10 | 71.95 | 77.00 | 82.50 |
| Teacher (512-d) | 77.17 | | | | |

The gain grows as the embedding shrinks; the 128-d student **exceeds the teacher** (82.50 against 77.17).

**Self-distillation (Table 2).** Same architecture: CUB 61.24 → 65.68, Cars 77.17 → 85.65, Products 76.58 → 77.61 in the first generation; later generations do not improve (65.11, 64.26 on CUB).

**Cross-domain (Fig. 3).** A student trained by RKD on Cars 196 has "much lower recall@1 on different domains" than the triplet-trained teacher: RKD "strongly adapts models on the training domain at the cost of sacrificing generalization to other domains".

**Classification (Table 4; accuracy %).**

| Method | CIFAR-100 | Tiny ImageNet |
|---|---|---|
| Student alone | 71.26 | 54.45 |
| RKD-D | 72.27 | 54.97 |
| RKD-DA | 72.97 | 56.36 |
| Hinton KD | **74.26** | **57.65** |
| Hinton KD + RKD-DA | 74.66 | 58.15 |
| FitNet | 70.81 | 55.59 |
| Attention transfer | 72.68 | 55.51 |
| Teacher | 77.76 | 61.55 |

**Few-shot (Tables 5–6).** Self-distilled students are 0.1–1.3 points above the teacher; on miniImageNet the intervals (±0.7–0.8) overlap the teacher's.

### What the authors conclude

RKD "effectively transfers knowledge using mutual relations of data examples"; in metric learning it lets "smaller students … even outperform their larger teachers"; it is "complementary to other KD methods".

### Critical assessment

1. **The large effects are in the one task whose labels are themselves relational and coarse.** In metric learning the supervision is "same class or not"; a teacher's embedding supplies a real-valued distance for every pair. RKD there replaces a crude, hard-to-optimise loss (the triplet loss with margin and sampling heuristics) with a dense, smooth regression target. That is a real benefit, and largely a benefit of a better loss.
2. **The "student beats teacher" and self-distillation results show that the teacher was not the ceiling.** A same-architecture student trained by RKD gains 4–8 points over the triplet-trained teacher and a second round gains nothing. What improved is the training objective. No information was added.
3. **In classification, plain soft-label distillation is better than RKD.** RKD-DA: 72.97 / 56.36; Hinton's method: 74.26 / 57.65. Adding RKD to Hinton's method gives +0.4 / +0.5 on single runs. "Complementary" rests on those increments.
4. **The domain experiment is a caution the paper states and later citations omit:** the RKD student fits the training domain more tightly and transfers worse to others.
5. **Teacher and student are both pre-trained on ImageNet in the metric-learning experiments;** gains are measured in fine-tuning.
6. **Single runs** for Tables 1–5.
7. **The mean-distance normalisation is computed per mini-batch,** so the target depends on batch composition; with batches drawn at random from few classes (five images per class here) this is controlled, but in other data it is a source of noise.
8. **The limit the authors state is fundamental for regression:** a relational loss fixes the *shape* of the student's representation, not the values. Applied to a scalar output it is invariant to shifting and rescaling all predictions, so it cannot determine them; it has to act on an intermediate embedding alongside a label loss.

### What it means for our study

- **RKD is the relational arm of our feature-level methods, applied to the penultimate-layer embedding with the label loss.** It suits a teacher and student of different widths and families (no projection layer is needed), which is the situation for an attention teacher and a 9k-parameter CNN student, and it side-steps the mismatch of feature coordinates raised in review 4.3.
- **What the relation means for RUL.** Two windows at similar health states should be close in the teacher's embedding; windows far apart in life should be far. A distance-wise loss asks the student to arrange windows along the same degradation geometry. This is plausibly the most useful thing a regression teacher can pass on, and it is the idea behind the "relation" module of LiteGKD (review 1.4), where random relation targets removed most of the gain.
- **The teacher-free control is a label-derived relation.** The labels already supply a relational target: `|y_i − y_j|`, normalised by its batch mean. A student trained with a distance-wise loss between its embedding distances and the *label* distances receives the same kind of structure with no teacher. If this control matches teacher-based RKD, the teacher's embedding geometry adds nothing beyond what the capped-RUL labels imply. This control costs one configuration and is added to the design.
- **Batch construction is part of the method.** A mini-batch of windows from one engine at neighbouring cycles has almost no distance variation and the normalised distances are noise. Batches for the relational arm (and its control, and the baseline, for parity) are sampled across engines and life stages; within FD002/FD004 they are not stratified by regime, since per-regime normalisation should already have removed regime structure — which the embedding distances can verify.
- **Expect over-adaptation to the training distribution.** The paper's own Fig. 3 suggests relational students generalise less well off-domain. Our cross-subset check (train on FD001, test on FD003, and the reverse) is reported for the relational arm in particular.
- **The self-distillation pattern (one generation helps, more do not) matches the theory of reviews 5.4–5.5** and is one more reason our teacher-free arms stop at one or two generations.
- **A general reading for our paper:** when a "distillation" method lets an equal-capacity student surpass its teacher, the method is functioning as a better loss or regulariser. Our tables mark every such outcome and report the corresponding teacher-free variant beside it.

---

## 7.2 FitNets — hints from an intermediate teacher layer, as an initialisation for a thin, deep student

Romero, Ballas, Ebrahimi Kahou, Chassang, Gatta, Bengio. "FitNets: Hints for Thin Deep Nets." International Conference on Learning Representations (ICLR), 2015. arXiv 1412.6550.

**Read:** whole paper (9 pages of content), all five tables and Figure 2; the supplementary architecture tables were not needed. **PDF:** `past-papers/7.2_Romero2015_FitNets.pdf`. **Code:** public (github.com/adri-romsor/FitNets).

### What the paper sets out to do

In 2014 very deep networks were hard to train (before batch normalisation and residual connections). The paper wants students that are **deeper and thinner** than their teacher — fewer parameters, more layers — and finds that neither ordinary training nor Hinton-style distillation can train them. It proposes to guide a middle layer of the student with a middle layer of the teacher.

### Method in detail

**Stage 1 — hint training.** Choose a *hint* layer in the teacher (its middle layer) and a *guided* layer in the student (its middle layer). Because the teacher is wider, add a **regressor** r on top of the guided layer to map it to the hint's size, and train the student's lower half and the regressor to minimise

`L_HT = ½ ‖u_h(x; W_Hint) − r(v_g(x; W_Guided); W_r)‖²`.

For convolutional layers the regressor is convolutional, with a kernel sized so that its output has the hint's spatial size; this keeps its parameter count small.

**Stage 2 — distillation.** Starting from those weights, train the whole student with Hinton's loss, `cross-entropy(labels) + λ·cross-entropy(softened teacher, softened student)`, with λ **annealed linearly downward** during training.

**How the authors describe what hints are.**
- "Having hints is a form of regularization and thus, the pair hint/guided layer has to be chosen such that the student network is not over-regularized. The deeper we set the guided layer, the less flexibility we give to the network."
- "The only difference between HT and KD is the starting point in the parameter space: either random or obtained by means of the teacher's hint." Hint training "provides benefits from an optimization point of view".
- The whole procedure is presented as **curriculum learning**: first learn intermediate concepts, then train the whole network, with the teacher's confidence weighting easy examples more at the start.

### Experimental protocol

| Dataset | Teacher | Student (FitNet) | Notes |
|---|---|---|---|
| CIFAR-10 / CIFAR-100 | maxout network, 5 conv layers, 9 M parameters | 19 layers, 2.5 M parameters | student's 11th layer guided by teacher's 2nd |
| SVHN | maxout, 4.9 M | 13 layers, 1.5 M | |
| MNIST | maxout, 361 K | twice as deep, 30 K | "a sanity check" |
| AFLW faces | 3 conv layers | 7 conv layers, 15× or 2.5× fewer multiplications | |

Early stopping on a validation set for the analysis experiments; for the headline tables the FitNets are retrained on training plus validation data. Single runs throughout.

### Results

**Headline tables.**

| Dataset | Teacher | FitNet |
|---|---|---|
| CIFAR-10 accuracy | 90.18% (9 M) | 91.61% (2.5 M) |
| CIFAR-100 accuracy | 63.54% | 64.96% |
| SVHN error | 2.38% (4.9 M) | 2.42% (1.5 M) |
| MNIST error | 0.55% (361 K) | 0.51% (30 K) |

**MNIST, the same 30K-parameter student trained three ways (Table 4).** Ordinary training 1.9% error; distillation 0.65%; hints then distillation 0.51%.

**Depth study on CIFAR-10 at a fixed compute budget (Fig. 2).**
- At 30 M multiplications, ordinary training fails beyond 5 layers; distillation trains up to 7; hint training trains 13.
- At 107 M multiplications a 7-layer network gains 0.7 points from hints (89.45% → 90.1%).
- With hints, 11 layers beat 5 layers by 3.4–4.1 points at equal compute.

**Alternatives to teacher hints, all on the 19-layer student (Section 3.1).**
- Pre-training the lower half on the *labels*, then training the whole network: "failed to learn".
- The same followed by distillation: "failed to learn".
- Joint training with a supervised hint at the middle layer: "we could not find any combination to make the network learn".
- Deep supervision at every layer: 88.2%, against 91.61% with teacher hints.

**Size/speed trade-off (Table 5).** A 250 K-parameter FitNet reaches 89.01% (teacher 90.18%) with 36× fewer parameters.

### What the authors conclude

Hints allow "the training of thinner and deeper networks"; depth, enabled by hints, gives better generalisation per parameter; the student can match or exceed a much larger teacher.

### Critical assessment

1. **By the authors' own account, hints solve an optimisation problem.** The students could not be trained at all by gradient descent from random initialisation in 2014; hint pre-training gives a starting point from which they can. The benefit claimed is trainability, and the paper says so. It does not claim that the teacher's intermediate representation contains knowledge the student needs.
2. **That optimisation problem has since been solved by other means.** Batch normalisation, residual connections and better initialisation train networks of this depth and far deeper without any teacher. The FitNets result "a thin, deep student beats its wide, shallow teacher" is then a statement about depth, with the teacher serving as a training aid. Later controlled comparisons often find FitNets-style hints give little or nothing over a properly trained baseline (for example 70.81% against 71.26% for the student alone on CIFAR-100 in review 7.1; 31.96 against 29.03 with their own method in review 5.2).
3. **The student exceeding the teacher shows the teacher was not the ceiling,** as in review 7.1. Here the cause is plain: the student is a better architecture (deeper) than the teacher.
4. **Single runs, and the headline FitNets were retrained on training + validation data.** Gains over the teacher of 1.4 points (CIFAR-10/100) and −0.04 to +0.04 (SVHN, MNIST) carry no intervals.
5. **The "label hints fail" comparisons are informative but not conclusive:** each alternative was tried with a limited search and reported as "failed to learn". They show that a smooth target for a middle layer was easier to fit than a discriminative one in that setting.
6. **Hints constrain half the network to predict the teacher's features through a learned regressor;** how much of the teacher's representation is actually reproduced is not measured (no reconstruction error is reported). The regressor can absorb much of the mismatch.
7. **The choice of hint and guided layers is a hyperparameter with a stated risk of over-regularisation,** and the annealing schedule for λ is another. Neither is ablated.
8. **Lasting contributions.** The idea of matching intermediate representations; the adapter (regressor) for mismatched dimensions; the two-stage schedule; and an unusually frank description of the method as initialisation, regularisation and curriculum.

### What it means for our study

- **FitNets is the feature-regression arm of our design, and the original paper tells us what kind of help to expect from it: help with optimisation.** A 9k-parameter, two-or-three-layer CNN on 30 × 14 windows is not hard to optimise. There is no trainability problem for hints to solve. The expectation is therefore a small or null effect once the student-alone baseline is trained properly — and if an effect appears, the first suspect is that the two-stage procedure gave the student more gradient steps or a better learning-rate schedule.
- **Two controls follow directly from the paper's own framing.**
  - *Equal steps.* The student alone is trained for the same total number of updates as stage 1 plus stage 2, with the same schedule shape.
  - *Teacher-free pre-training.* Stage 1 is replaced by a self-supervised or label-free objective on the same layers (for example reconstructing the input window, or predicting the next cycle's sensor values) followed by the same stage 2. If that matches teacher hints, the teacher's features are not what helps; any reasonable pre-training of the lower layers does.
- **The adapter is mandatory and its capacity is reported.** Review 5.1 found an adapter necessary even at equal dimensions. A wide adapter can fit the teacher's features while the student's own features stay uninformative, so we use a single linear (or 1 × 1 convolutional) map and report the stage-1 reconstruction error — the measurement this paper omits.
- **Layer choice.** Following the paper's warning about over-regularisation, the guided layer is the student's last convolutional output (before pooling), matched to the teacher's last sequence representation pooled to the same temporal length; a deeper guided layer (the penultimate dense layer) is the relational arm's territory (review 7.1).
- **Annealing the teacher weight to zero** is the precursor of "early-stopped distillation" (review 6.2). Our schedule control for the output-level arms (teacher term switched off for the final phase) and this paper's annealed λ are the same idea; one configuration covers both.
- **Tuning cost is counted over both stages** (review 6.4): hint layer, adapter, stage lengths and λ schedule are hyperparameters, and the baseline receives the same number of configurations.
- **How to cite it in our paper:** as the origin of intermediate-layer matching, with the authors' own statement that its role is to provide a starting point and a regulariser.

---

## 7.3 Attention transfer — matching where the teacher's activations are large

Zagoruyko, Komodakis. "Paying More Attention to Attention: Improving the Performance of Convolutional Neural Networks via Attention Transfer." International Conference on Learning Representations (ICLR), 2017. arXiv 1612.03928.

**Read:** whole paper (9 pages of content), all five tables; the appendix figures (attention-map examples, convergence curves) from their descriptions in the text. **PDF:** `past-papers/7.3_Zagoruyko2017_attention-transfer.pdf`. **Code:** public (github.com/szagoruyko/attention-transfer).

### What the paper sets out to do

FitNets (review 7.2) matches full intermediate activations through a learned regressor. The paper proposes to transfer something smaller and parameter-free: a **spatial map of how strongly each location is activated**, which it calls attention, on the hypothesis that a strong network "pays attention" to the right places and a student can be taught to look there.

### Method in detail

**Activation-based attention.** For a layer's activation tensor A (C channels × H × W), collapse the channel axis into one map over spatial positions:

- `F_sum(A) = Σ_c |A_c|`
- `F_sum^p(A) = Σ_c |A_c|^p` (p > 1 emphasises the strongest locations)
- `F_max^p(A) = max_c |A_c|^p`

The assumption, stated as such: "the absolute value of a hidden neuron activation … can be used as an indication about the importance of that neuron w.r.t. the specific input".

**Transfer loss.** For each chosen pair of layers j, vectorise the maps, **normalise each to unit L2 norm**, and penalise their distance:

`L_AT = L_task(W_S, x) + (β/2) Σ_j ‖ Q_S^j/‖Q_S^j‖ − Q_T^j/‖Q_T^j‖ ‖_2`.

"Normalization of attention maps is important for the success of the student training." No extra weights are needed; if resolutions differ the maps are interpolated. For residual networks one loss is placed after each group of blocks. β is about 10³ divided by the map size and batch size, and is **decayed during training** when combined with soft-label distillation.

**Gradient-based attention.** The gradient of the loss with respect to the input, `J = ∂L/∂x`, is taken as a sensitivity map, and the student's is pulled towards the teacher's: `L + (β/2)‖J_S − J_T‖²`. This needs a second backward pass. A related teacher-free regulariser is also tried: making the gradient map invariant to horizontal flips.

### Experimental protocol

| Experiment | Teacher → student | Runs |
|---|---|---|
| CIFAR-10, activation-based | NIN-wide (1 M) → NIN-thin (0.2 M); WRN-16-2 → WRN-16-1; WRN-40-1 → WRN-16-1; WRN-40-2 → WRN-16-2 | **median of 5 seeds** |
| CIFAR-10, gradient-based | NIN-wide → NIN-thin, no batch normalisation, weight decay off | single deterministic runs |
| Fine-tuning on CUB and Scenes | ResNet-34 → ResNet-18, both ImageNet-pretrained | single |
| ImageNet | ResNet-34 → ResNet-18 | single; "we also did not have time to tune any hyperparameters" |

Soft-label distillation as comparator, with temperature 4 and α = 0.9.

### Results

**Table 1, CIFAR-10 test error (%, median of 5).**

| Student ← teacher | Alone | AT | Full-activation transfer | Soft labels (KD) | AT + KD | Teacher |
|---|---|---|---|---|---|---|
| NIN-thin ← NIN-wide | 9.38 | 8.93 | 9.05 | 8.55 | 8.33 | 7.28 |
| WRN-16-1 ← WRN-16-2 (same depth) | 8.77 | 7.93 | 8.51 | 7.41 | 7.51 | 6.31 |
| WRN-16-1 ← WRN-40-1 (deeper teacher) | 8.77 | 8.25 | 8.62 | 8.39 | 8.01 | 6.58 |
| WRN-16-2 ← WRN-40-2 | 6.31 | 5.85 | 6.24 | 6.08 | 5.71 | 5.23 |

- Choice of mapping (Table 2): sum-based maps are within 0.16 of each other (7.93–8.09); max-based slightly worse.
- One loss per group gives 8.11 / 7.96 / 7.97; all three, 7.93.
- **Full-activation (FitNets-style) transfer gives "minimal" improvement** (0.07–0.33 points) while speeding up convergence.

**Table 3, gradient-based variants (single runs, thin NIN without batch norm; error %).** Student alone 13.5; penalising the norm of the input gradient (Drucker and LeCun 1992; **no teacher**) 12.5; gradient-based AT 12.1; soft labels 12.1; flip-symmetry of the gradient map (**no teacher**) 11.8; activation-based AT 11.2.

**Fine-tuning (Table 4, error %).** CUB: student 28.5, KD 27.0, AT 27.0, teacher 26.5. Scenes: 28.2, 28.1, 27.1, 26.0.

**ImageNet.** ResNet-18 with AT: 1.1 points better top-1 than alone. "We were not able to achieve positive results with KD on ImageNet … it actually hurts convergence."

### What the authors conclude

Attention transfer gives "consistent improvements" across architectures and datasets, combines with soft-label distillation, and is "the first knowledge transfer method to be successfully applied on ImageNet".

### Critical assessment

1. **On CIFAR-10, with five seeds, plain soft-label distillation is as good as or better than attention transfer in two of four pairs** (8.55 against 8.93; 7.41 against 7.93), and the combination is not always better than soft labels alone (7.51 against 7.41). The method's distinctive claim rests on the deeper-teacher pairs and on ImageNet, where soft labels were run with CIFAR hyperparameters and not to completion.
2. **Medians of five runs are reported without any measure of spread.** Differences of 0.1–0.5 points between methods cannot be ranked; the improvement over the student alone (0.4–0.8 points) is probably real.
3. **Teacher-free regularisers do nearly as well as teacher-based transfer in the paper's own Table 3.** A penalty on the input-gradient norm (12.5) and a flip-symmetry penalty (11.8) sit on either side of gradient-based attention transfer from a teacher (12.1) and of soft-label distillation (12.1). The student in that experiment has no batch normalisation and no weight decay — a weakly regularised baseline (13.5) that most regularisers improve. The authors note the symmetry penalty "has a regularization effect".
4. **"Attention" here is an activation-magnitude map, not a learned attention mechanism.** Matching unit-normalised maps of summed squared activations constrains the *spatial distribution of energy* in a layer. It is a coarse, low-dimensional summary of the feature tensor: C × H × W numbers reduced to H × W.
5. **That a coarse summary transfers better than the full tensor is the paper's most informative finding:** full-activation matching through 1 × 1 adapters barely helps (8.51 against 8.77), while the map helps more (7.93). A weaker constraint leaves the student free to organise its channels its own way. This is consistent with the over-regularisation warning in FitNets and with the fidelity results of Part 6: forcing a close copy is not what helps.
6. **β is decayed during training,** as λ is in FitNets and as review 6.2 found necessary: the teacher signal is strongest early. The benefit may be one of early optimisation.
7. **The ImageNet result is one untuned run;** the failure of soft labels there was later repaired by early stopping (review 6.2).
8. **Images only.** The map is over two spatial dimensions of a convolutional feature tensor.

### What it means for our study

- **This is the "attention transfer" arm of our feature-level methods and a baseline in KDnet-RUL, CAKD and Ren et al.** For a 1-D convolutional student on a sensor window, the feature tensor is channels × time, and the map collapses channels to give **one value per time step**: `Q(t) = Σ_c |A_c(t)|²`, normalised to unit norm. Matching it asks the student to put its activation energy at the same time steps as the teacher — typically the most recent cycles. A second, complementary map collapses time to give one value per input sensor at the first layer (where channels still correspond to sensors), which is the analogue of DAST's sensor attention (review 4.1).
- **For an attention teacher the natural target is its actual attention weights** (over time steps and over sensors); for an LSTM teacher, the per-step hidden-state energy. We state which is used for each teacher, since "attention transfer" in the RUL papers is not defined precisely.
- **A teacher-free control exists in the paper itself and we adopt its logic.** If the benefit is "concentrate on the informative time steps", a fixed prior does the same job: a map that increases linearly or exponentially towards the end of the window, used as the target for the student's temporal energy map. If the student trained to that fixed map matches the student trained to the teacher's map, the teacher is supplying only "recent cycles matter more". One configuration; added to the design alongside the label-relation control (review 7.1) and the pre-training control (review 7.2).
- **Expect small effects and a strong dependence on the baseline's regularisation.** In the paper's cleanest table, teacher-based transfer is bracketed by two teacher-free penalties on a weakly regularised student. Our regularisation sweep on the student alone is the comparator for this arm too.
- **Normalisation of the maps and decay of β are part of the method** and are implemented as described; the equal-budget rule counts β and the layer choice.
- **The finding that weaker constraints transfer better** is a guide for ordering our feature-level arms from strongest to weakest constraint — full feature regression (FitNets), energy maps (this paper), pairwise relations (RKD), probability-matched similarities (PKT) — and for reading the results: if gains increase as the constraint weakens, the student is being regularised, not instructed.

---

## 7.4 Probabilistic knowledge transfer (PKT) — matching neighbourhood probabilities between feature spaces

Passalis, Tefas. "Learning Deep Representations with Probabilistic Knowledge Transfer." European Conference on Computer Vision (ECCV), 2018, pp. 268–284. Aristotle University of Thessaloniki.

**Read:** whole paper (15 pages of text), all four tables. **PDF:** `past-papers/7.4_Passalis2018_PKT.pdf`. **Code:** public (github.com/passalis/probabilistic_kt).

### What the paper sets out to do

Soft-label distillation needs a classification layer shared by teacher and student; hint methods need a projection between layers of different size. The paper wants a transfer method for **representation learning** — tasks such as retrieval, where there is no class output — that works between feature spaces of different dimension, needs no labels, and can take its "teacher" from any source of similarity, including a hand-crafted feature extractor or another modality.

### Method in detail

**Idea.** Describe each feature space by the probability that one sample "selects" another as its neighbour, as in stochastic neighbour embedding and t-SNE, and make the student's neighbour probabilities equal the teacher's.

**Conditional probabilities.** For a mini-batch of N transfer samples with teacher features x_i and student features y_i:

`p_{i|j} = K(x_i, x_j) / Σ_{k≠j} K(x_k, x_j)`, `q_{i|j} = K(y_i, y_j) / Σ_{k≠j} K(y_k, y_j)`.

Each row sums to one.

**Kernel.** A Gaussian kernel would need a bandwidth per space. To avoid tuning, the paper uses a **cosine-similarity kernel**, `K(a, b) = ½(aᵀb/(‖a‖‖b‖) + 1) ∈ [0, 1]`.

**Loss.** KL divergence from teacher to student, summed over pairs in the batch: `L = Σ_i Σ_{j≠i} p_{j|i} log(p_{j|i} / q_{j|i})`. Because KL is asymmetric, pairs that are close in the teacher's space dominate: "maintaining the geometry of local neighborhoods is more important … than recreating the global geometry". A symmetric quadratic divergence is mentioned for cases where global geometry matters, with the remark that a much smaller student often cannot reproduce it.

**Batches.** Probabilities are estimated on batches of 64–128, reshuffled each epoch.

**Supervised variant (S-PKT).** A second, **label-derived** target distribution, `p_{i|j} = 1` if i and j share a class and 0 otherwise, added as another divergence term (weight 0.001).

**Stated link to information theory.** If the kernel similarities of every pair are equal in the two spaces, the quadratic mutual information between features and any labelling is equal in the two spaces.

### Experimental protocol and results

| Experiment | Teacher → student | Result (mean average precision in retrieval unless noted) |
|---|---|---|
| CIFAR-10 retrieval | ResNet-18 penultimate layer (512-d; 11 M parameters) → 3-conv CNN with a 64-d layer (**about 15,000 parameters**); 20 epochs from a pre-trained student | student 38.96; soft-label distillation 40.13; hints through a random projection 21.40; **PKT 51.19**; teacher 91.39 |
| YouTube Faces | hand-crafted LBP descriptors (480-d) → small CNN (64-d); 5 repetitions | LBP itself 46.38 ± 0.88; hints 52.31 ± 1.31; PKT 54.84 ± 0.76; **S-PKT 70.11 ± 0.95** |
| SUN Attribute | HoG features → CNN | HoG 32.06 ± 1.20; hints 16.40; PKT 26.84 ± 1.74 |
| SUN Attribute, cross-modal | textual attribute vectors → CNN on images | hints 26.08 ± 3.53; PKT 47.26 ± 3.20 |
| PASCAL VOC 2007 detection | YOLOv2 layer → small YOLO layer, as initialisation | random init 18.39; ImageNet-pretrained init 38.02; PKT init 44.14 (mAP) |

### What the authors conclude

PKT "overcomes several limitations of existing KT methods by matching the probability distribution of the data in the feature space instead of their actual representation", works across dimensions and modalities, needs no temperature tuning, and can incorporate supervised information by construction of the target distribution.

### Critical assessment

1. **The method is t-SNE's objective used as a distillation loss,** with a cosine kernel. That is a sound and simple idea: it is invariant to rotation, scaling and dimension of either space, and it emphasises local neighbourhoods. It is one member of the relational family formalised a year later by RKD (review 7.1).
2. **The comparator for hints is a random projection, not a learned adapter.** FitNets uses a trained regressor (review 7.2); the "Hint" rows here use fixed random projections, and they make the student worse than no transfer (21.40 against 38.96). The headline margins over "Hint" are margins over a weakened baseline.
3. **The CIFAR-10 result shows how little is transferred in absolute terms.** A 15k-parameter student goes from 38.96 to 51.19 while the teacher is at 91.39. Three quarters of the gap remains. The student is also only fine-tuned for 20 epochs from a baseline initialisation at a low learning rate; whether a longer supervised training would have closed part of that gap is not shown.
4. **The most striking gain in the paper comes from labels, not from the teacher.** On YouTube Faces, PKT from the hand-crafted teacher gives 54.84; adding the label-derived distribution gives 70.11. The supervised relational term — a teacher-free construction — is worth three times as much as the teacher. The paper presents this as a feature of the framework.
5. **"Students" beat their hand-crafted "teachers"** (54.84 against 46.38 for LBP), which the authors attribute to the student's architecture and lower dimension "effectively regularis[ing] the learned representation". As in reviews 7.1 and 7.2, exceeding the teacher indicates that the teacher's signal acts as a training objective for a more capable learner.
6. **Single runs for CIFAR-10 and detection;** five repetitions with standard deviations for the two retrieval datasets, where the standard deviations (0.8–3.5) are a substantial fraction of several differences.
7. **Evaluation is retrieval precision of the learned embedding.** No classification or regression accuracy of a full student is reported; the method is evaluated as representation learning, which is its stated scope.
8. **The mutual-information argument is a sufficient condition** (equal kernel matrices imply equal quadratic mutual information) that the method does not achieve exactly; it motivates and does not guarantee.
9. **Batch dependence.** With row-normalised probabilities over a batch of 64–128, the target for each sample depends on which other samples are in the batch.

### What it means for our study

- **PKT is the fourth feature-level arm, and KDnet-RUL, CAKD and Ren et al. list it (or its near relatives) among their baselines.** It applies to the penultimate embeddings of teacher and student of any widths, needs no adapter, and has no temperature or bandwidth. It is the weakest constraint of the four (it fixes only which windows are neighbours of which).
- **The paper hands us the teacher-free control: its own supervised variant.** For regression the label-derived target distribution is built from RUL values: `p_{i|j} ∝ exp(−(y_i − y_j)²/2s²)`, row-normalised — windows with similar RUL should be neighbours in the student's embedding. A student trained with the PKT loss against this label kernel, with no teacher, is the control. In the paper's own face-retrieval experiment the label-derived term outweighed the teacher's by a wide margin; the same may hold for RUL. Together with the label-distance control for RKD (review 7.1) this gives each relational arm a matched teacher-free twin, at one configuration each. The scale s is tuned on validation within the equal-budget rule.
- **This reveals a general point for the paper:** for scalar regression, labels induce a complete relational structure over the training windows by themselves (unlike class labels, which only say same or different). A regression teacher's embedding geometry can add to it only where it departs from the ordering by RUL — for example by separating fault modes or operating regimes at equal RUL. On FD003/FD004, which have two fault modes, a teacher's relational structure has something to add in principle; on FD001/FD002 it has less. That is a testable, subset-specific prediction for the relational arms.
- **Batch construction matters as for RKD:** batches spanning engines and life stages, identical for the arm, its control and the baseline.
- **Its small-student case is the closest size match in Part 7** (15k parameters against our 9k), and there the student recovered a quarter of the gap to a teacher 700 times larger. Large capacity ratios leave most of the gap unclosed even when transfer "works".
- **Asymmetric KL emphasises local neighbourhoods.** For RUL the local structure (windows within a few cycles of each other) is dominated by sensor noise, and the global structure (early against late life) is what a regressor needs. The symmetric alternative the paper mentions may suit regression better; we run the published asymmetric form as the named arm and note the alternative.

---

## What Part 7 establishes

1. **The four methods, ordered from strongest to weakest constraint on the student.**

   | Method | What is matched | Needs an adapter | Invariances | Stated or evident role |
   |---|---|---|---|---|
   | FitNets (7.2) | the full feature tensor of a middle layer, through a learned regressor | yes | none | "a form of regularization"; a "starting point in the parameter space" for students that could not otherwise be trained |
   | Attention transfer (7.3) | unit-normalised map of summed squared activations over channels | no (interpolate if sizes differ) | channel permutation, scale | a coarse summary; full-activation matching in the same paper gave "minimal" gain |
   | RKD (7.1) | batch-normalised pairwise distances and triplet angles of embeddings | no | scale, rotation, translation, dimension | a better loss than the triplet loss in metric learning |
   | PKT (7.4) | row-normalised cosine-kernel neighbour probabilities, by KL | no | scale, rotation, dimension | emphasises local neighbourhoods |

2. **In each original paper, the effect is partly or mainly something other than transfer.**
   - FitNets' authors say hints solve an optimisation problem; the students beat their teachers because they are deeper (7.2). That optimisation problem has since been solved by normalisation and residual connections.
   - Attention transfer from a teacher (12.1% error) is bracketed by two teacher-free penalties on the same weakly regularised student: an input-gradient norm penalty (12.5) and a flip-symmetry penalty (11.8) (7.3).
   - RKD lets an equal-capacity student beat its teacher by 4–8 points, once, with no further gain from repetition; in classification it is worse than plain soft labels (72.97 against 74.26 on CIFAR-100) (7.1).
   - PKT's largest gain comes from adding a label-derived target distribution (54.84 → 70.11), not from the teacher (7.4).

3. **Weaker constraints transferred better than stronger ones** (7.3: maps beat full activations; 7.1/7.4: relations work across architectures). If, in our results, gains increase as the constraint weakens, the student is being regularised and not instructed.

4. **Each method has a teacher-free twin, and three of the four original papers contain its outline.**
   - FitNets → pre-train the same layers with a label-free objective (reconstruct the window; predict the next cycle), then the same second stage; and give the student alone the same total number of updates.
   - Attention transfer → a fixed temporal prior (weight rising towards the end of the window) as the target map.
   - RKD → distances between labels, `|y_i − y_j|` normalised by the batch mean, as the target for embedding distances.
   - PKT → a label kernel, `p_{i|j} ∝ exp(−(y_i − y_j)²/2s²)`, as the target distribution (the paper's own supervised variant, adapted to regression).

5. **A point specific to regression.** Class labels say only "same or different". RUL labels order and space all training windows, so they induce a complete relational structure without any teacher. A teacher's embedding geometry can add to it only where it departs from ordering by RUL — for example by separating fault modes or operating regimes at equal RUL. Prediction: relational transfer from a teacher has more to offer on FD003/FD004 (two fault modes) than on FD001/FD002, and the label-derived twins should close most of the gap on the latter.

6. **How each is defined for a sensor-window model.**
   - *Feature tensor:* channels × time.
   - *Temporal energy map:* `Q(t) = Σ_c |A_c(t)|²`, unit-normalised — one value per time step.
   - *Sensor map:* the same collapsed over time at the first layer, or the teacher's actual attention over sensors where it has one (DAST, MDSA).
   - *Embedding for RKD and PKT:* the penultimate layer.
   - *FitNets match:* student's last convolutional output to the teacher's last sequence representation pooled to the same length, through one linear (1 × 1) adapter; the stage-1 reconstruction error is reported, since a wide adapter can fit the teacher while the student learns little (also reviews 5.1, 8.3).

7. **Batch composition is part of RKD and PKT.** Their targets are normalised within the mini-batch. A batch of neighbouring cycles from one engine has almost no distance variation. Batches are sampled across engines and life stages, identically for the arm, its twin and the baseline.

8. **Cautions from the papers themselves.** A relational student adapts tightly to its training domain and transfers worse to others (7.1, Fig. 3) — our cross-subset check is reported for the relational arms. Hint layers placed too deep over-regularise (7.2). The asymmetric KL of PKT favours local structure, which for RUL is mostly sensor noise; the symmetric alternative is noted.

9. **All four schedules decay the teacher signal during training** (annealed λ in 7.2; decayed β in 7.3), consistent with the early-stopped-distillation finding of review 6.2. One schedule control covers them.

10. **Evidence quality.** Single runs in most tables; medians of five without spread in 7.3; standard deviations in two of PKT's four experiments. The hint baseline in 7.4 is a random projection, not a learned adapter, and makes the student worse than no transfer. None of the four papers tunes the student-alone baseline's regularisation.
