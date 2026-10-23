# Part 2 — Small RUL models and on-device deployment

Seven sources on compact RUL models and on running them on constrained hardware. None of them distils. They tell us what small models achieve when trained directly, what deployment costs, and which alternatives to distillation exist.

Each review follows the template described at the head of Part 1. PDFs are in `past-papers/`, named by section number.

**Sections.** 2.1 TBiGNet · 2.2 AeroConv1D (quantised federated updates) · 2.3 Cloud-assisted TinyML for PHM · 2.4 Edge RUL on a Jetson AGX Orin · 2.5 FTT-GRU · 2.6 Pruning and quantisation of compact RUL networks on desktop and ARM CPUs · 2.7 Fault classification and time-to-failure on an ESP32-S3

---

## 2.1 TBiGNet — a 1,890-parameter Transformer–BiGRU model

Wang, Li, Liu, Liu. "A Lightweight Transformer Edge Intelligence Model for RUL Prediction Classification." Sensors 25(13):4224, 2025. DOI 10.3390/s25134224. Open access.

**Read:** whole paper (28 pages) from the publisher PDF, all seven tables. **PDF:** `past-papers/2.1_Wang2025_TBiGNet.pdf`. **Code:** none; the data-availability statement links only to a copy of the dataset.

### What the paper sets out to do

The authors list three problems of existing RUL models: recurrent networks compress a long sequence into one hidden state and lose information; CNN–RNN hybrids have many parameters and are hard to shrink; attention models are accurate but expensive. They propose a very small encoder–decoder model that keeps attention, prunes features inside the encoder, and uses bidirectional GRUs in the decoder, and they add a rule that turns the predicted RUL into a two-class "maintain / normal" decision.

### Method in detail

**Encoder (two stacked layers).** Each layer has three parts.
1. *"Efficient" multi-head attention.* One linear layer maps the input to a vector three times the hidden size, which is split into queries, keys and values (instead of three separate linear layers). Scaled dot-product attention with 8 heads follows, then an output projection. The claimed saving is in memory reads of the input (once instead of three times); the arithmetic is the same as standard attention with a fused projection.
2. *Adaptive feature cropping.* A two-layer scorer, `I(x) = σ(W₂·ReLU(W₁x + b₁) + b₂)`, gives each element an importance in [0, 1]. Elements are sorted by score; the K-th score is the threshold; those below are multiplied by zero. K shrinks with depth: `K = max(K₀·0.9^layer, K₀/4)`; the example in the text starts from 26 features and keeps 23, then 21.
3. *Feed-forward block* with an expansion factor of 2 instead of 4.

**Decoder.** Two inputs: the "original" features (taken from the first encoder layer's attention, before cropping) and the fully cropped features. Each goes through its own bidirectional GRU; the two outputs are concatenated; two residual blocks of linear layer + GELU + dropout follow; the last time step goes to a two-layer regressor. No cross-attention and no autoregressive decoding: "decoder" here means a fusion head.

**Classification.** `class = 1 if predicted RUL > 30 else 0`. Nothing is trained for it.

**Size.** The text works its attention example with hidden dimension 8. Reported totals: **1,890 parameters, 131.59 K FLOPs** (Table 4: 1.31 × 10⁵).

### Experimental protocol

| Item | As stated |
|---|---|
| Data | C-MAPSS FD001–FD004, official test sets |
| Inputs | 14 sensors; exponential smoothing of every sensor; "statistical characteristics (mean, standard deviation, etc.) are calculated" from windows (how these enter the model is not described; the cropping example mentions 26 features) |
| Normalisation | z-score with mean and standard deviation "estimated from the training data"; **no per-operating-condition normalisation is mentioned** |
| Window, stride, cap | 30, 1, 125. Train and test labels both clipped to 0–125 |
| Short test engines | zero-padded at the front to 30 steps |
| Validation | training set split 8:2 into training and validation; unit of the split not stated |
| Augmentation | for samples with RUL ≤ 30: Gaussian noise and time warping; a weighted random sampler balances RUL ≤ 30 against RUL > 30 |
| Optimiser | AdamW, weight decay 1e-4, cosine annealing with warm restarts every 5 epochs from 1e-3 to 1e-5, batch 32, dropout 0.4, at most 150 epochs, early stopping after 15 epochs without validation improvement; the model with the best validation RMSE is saved |
| Runs | **"Each sub dataset is trained 10 times, and the best result is selected as the final result."** The criterion for "best" is not stated |
| Metrics | RMSE; a score function whose printed form has the constants 10 and 13 on the opposite branches from the standard definition; classification accuracy at the threshold of 30 |

### Results

**Table 3 (TBiGNet row), RMSE; score.** FD001 12.53; 219.80 — FD002 13.67; 812.10 — FD003 13.59; 775.69 — FD004 17.40; 2347.92.

Comparison rows are quoted from other papers, among them: GCU-Transformer 11.27 / 22.81 / 11.42 / 24.86; IDMFFN 12.18 / 18.19 / 11.89 / 21.72; BiGRU-TSAM 12.56 / 18.94 / 12.45 / 20.47; PAOLTransformer 12.49 / 21.63 / 12.66 / 23.86; BTCAN 14.46 / 19.88 / 12.79 / 22.03.

**Table 4, size.** PAOLTransformer 2.6 × 10⁵ parameters; GCU-Transformer 1.78M; BiGRU-TSAM 2.83M; AM-LSTM 90k; AM-BGRU 18.6k; TBiGNet 1,890.

**Table 5, mean over four subsets.** TBiGNet 14.20; BiGRU-TSAM 16.10; PAOLTransformer 16.28.

**Table 6, ablation (RMSE; score).**

| Model | FD001 | FD002 | FD003 | FD004 |
|---|---|---|---|---|
| Plain Transformer, 2 + 2 layers | 15.11; 480 | 15.87; 1780 | 15.33; 607 | 20.68; 6820 |
| Model 1: new encoder, old decoder | 14.22; 426 | 15.48; 1116 | 13.36; 390 | 19.79; 4822 |
| Model 2: old encoder, new decoder | 13.69; 421 | 15.22; 922 | 13.83; 481 | 18.54; 3181 |
| TBiGNet | 12.53; 220 | 13.67; 812 | **13.33; 371** | 17.40; 2348 |

**Table 7, size.** Plain Transformer 1.39 × 10⁵ parameters, 7.89M FLOPs; Model 1 7.18 × 10⁴; Model 2 7.03 × 10⁴; TBiGNet 1,890 parameters, 1.31 × 10⁵ FLOPs.

**Classification accuracy at RUL 30.** 94.00% / 98.07% / 97.00% / 93.55%.

### What the authors conclude

TBiGNet improves on a conventional Transformer by more than 15% in accuracy with more than 98% fewer parameters and operations, and "surpasses existing methods" on FD002 and FD004.

### Critical assessment

1. **The headline numbers are the best of ten training runs.** The paper says so in one sentence. If "best" was judged on the test set — the text gives no other criterion, and the validation set already selects the checkpoint within a run — the reported RMSE is a minimum over ten test evaluations, not an estimate of the method's accuracy. With seed standard deviations of 0.3–0.7 on these subsets, the minimum of ten draws lies roughly 0.5–1 below the mean. The comparison rows come from other papers under their own (mostly unstated) rules. The ranking in Table 3 cannot be relied on.
2. **The paper contradicts itself on FD003.** Table 3 gives 13.59 with score 775.69; Table 6 gives 13.33 with score 370.81 for the same model. The printed four-subset mean, 14.20, matches neither (14.30 with the first, 14.23 with the second).
3. **The parameter counts in the ablation do not add up.** Replacing only the encoder gives 71.8k parameters; replacing only the decoder gives 70.3k; replacing both gives 1,890 — thirty-seven times smaller than either half-change. Two independent replacements cannot each remove half of 139k and together remove 98.6%, unless the full model was also built with a much smaller hidden size than the variants. The ablation therefore does not isolate the components: the "full model" differs from the others in width as well as in design, and the 15% accuracy gain is confounded with whatever else changed.
4. **FD002 at 13.67 with a single set of z-score statistics is hard to credit.** Every other source with global normalisation reports 17–30 on FD002 (reviews 1.4, 2.6, 3.1), and the best per-condition results are around 13–15. Here FD002 is *better* than FD003, the reverse of every other paper. No regime handling is described, and operating settings are not listed among the inputs. Either preprocessing is under-described or the number benefits from point 1.
5. **Train-time manipulation of the label distribution.** Late-life samples are augmented and over-sampled. This shifts errors toward early-life windows and helps the last-window test metric where true RUL is often small; it is part of the method's accuracy and is not ablated.
6. **Test labels are capped** (stated), zero-padding is used for short test engines (which training never sees unless reproduced there), and the printed score formula has its two constants interchanged; whether the code does too is unknown, so scores are not comparable with other papers.
7. **The "classification" result is not a second task.** Accuracy at a threshold is a coarsening of the regression output; 94–98% mostly reflects that most test engines are far from 30 cycles on either side.
8. **The "60% less memory access" claim** is a count of how many times the input tensor is read by projection layers; the fused projection has the same number of weights and multiplications as three separate ones. No measurement of memory, latency or energy on any device is reported, although the title says "edge".
9. **What is credible and useful.** That a model with under 2,000 parameters can be trained to a plausible FD001 error at all; the general design (attention front end, recurrent fusion head, hidden size 8); and the plain-Transformer ablation row (15.11 on FD001 at 139k parameters) as one more data point that a larger vanilla Transformer is not better than small recurrent models on this data.

### What it means for our study

- **The "1.9k parameters, 12.53 on FD001" figure that circulates in comparison tables is a best-of-ten value and must not be used as a baseline or as evidence that tiny models match large ones.** Our archived notes once used it that way.
- **It is, however, a prompt for the low end of our size ladder (gate G4):** the capacity sweep should go down to about 1k–2k parameters, with means over ten seeds, to find where accuracy actually starts to fall. If a tuned 2k-parameter model is within a seed standard deviation of a 100k one on FD001, there is no gap to distil there.
- **A checklist of things our tables must state because this paper shows what happens when they are not:** what "best" means and over how many runs; the same parameterisation for every ablation arm; one value per model per subset throughout the paper.
- **Late-life over-sampling and augmentation are confounders to keep out of the main grid** (or to apply identically to every arm): they change the error profile by RUL band, which is one of our outcome measures.
- The related-work section cites Ren et al. (review 1.11) as the distillation approach to lightweight RUL models and GT-MRNet and PAOLTransformer as pruning approaches; no comparison with a distilled student is attempted.

---

## 2.2 AeroConv1D — quantised updates in federated RUL training, with ten seeds and paired tests

Loukili. "Quantization Impact on the Accuracy and Communication Efficiency Trade-off in Federated Learning for Aerospace Predictive Maintenance." arXiv 2604.08474v1, 9 April 2026.

**Read:** whole paper (14 pages), all five tables. **PDF:** `past-papers/2.2_Loukili2026_AeroConv1D-quantisation-FL.pdf`. **Code:** public (github.com/therealdeadbeef/aerospace-fl-quantization), including the FPGA estimation script.

### What the paper sets out to do

In federated learning each client sends its weight update to a server every round. On slow links the size of that update is the bottleneck. The paper asks how coarsely the updates can be quantised before RUL accuracy suffers, under a client split that is not artificially uniform, and whether the resulting model would fit an FPGA. A secondary, methodological claim is that the usual way of splitting data among clients hides variance and can make quantisation look beneficial when it is not.

**What is quantised.** Not the deployed model. Each client trains in full precision; the *difference* between its updated weights and the global weights is quantised before transmission. The global model stays in floating point. The FPGA section then separately projects what fixed-point *inference* would cost.

### Method in detail

**Model ("AeroConv1D"), 9,697 parameters, verified by an assertion in the code.**

| Layer | Output | Parameters |
|---|---|---|
| Input: 14 sensors × 50 steps | 14 × 50 | 0 |
| Conv1D 14 → 32, kernel 3, padding 1, ReLU | 32 × 50 | 1,376 |
| MaxPool 2 | 32 × 25 | 0 |
| Conv1D 32 → 64, kernel 3, padding 1, ReLU | 64 × 25 | 6,208 |
| Adaptive average pool, flatten | 64 | 0 |
| Linear 64 → 32, ReLU | 32 | 2,080 |
| Linear 32 → 1 | 1 | 33 |

A purely feed-forward design is chosen because recurrent state accumulates quantisation noise over time steps and prevents deep hardware pipelining.

**Federated setup.** FedAvg, 10 clients, 2 local epochs per round, 20 rounds, Adam at 1e-3, local batch 32. Aggregation: `w ← w + (1/N) Σ_k Q_b(w_k − w)`.

**Quantiser.** Symmetric uniform, per tensor: scale α = max |Δw| of the layer; values rounded to the nearest of `2^(b−1) − 1` levels on each side. b ∈ {32, 8, 4, 2}. At b = 2 the grid is {−α, 0, +α}.

### Experimental protocol

| Item | As stated |
|---|---|
| Data | C-MAPSS FD001 (100 training engines) and FD002 (260) |
| Sensors | 14: s2, s3, s4, s7, s8, s9, s11, s12, s13, s14, s15, s17, s20, s21 |
| Window; cap | **50**; 125 |
| Normalisation | z-score with training-set statistics, applied to the test set. No per-condition normalisation on FD002 |
| Client split | engines assigned to clients at random without replacement ("Non-IID": each client's RUL histogram differs from the global one; mean distance 3.9 cycles on FD001). An "IID" split by random index is run on FD001 for contrast |
| Test | official test files; **all sliding windows of every test engine** (about 8,700 on FD001, 22,000 on FD002), with labels built from the official RUL file |
| Validation | none described; all configurations run a fixed 20 rounds |
| Seeds | **10** (42, 123, 256, 789, 1024, 2024, 3141, 4242, 5555, 9999); a seed controls client partition, mini-batch order and weight initialisation |
| Statistics | mean ± sample standard deviation; **two-tailed paired t-test across seeds** against FP32; the paper notes that with 10 seeds the 95% interval on Cohen's d is about ±0.95 and treats effect sizes as "directional only" |
| Metrics | MAE; NASA score summed over all test windows; coefficient of variation of the score across seeds |
| Hardware | analytical projection for a Xilinx ZCU102 from the hls4ml scaling rules; "not validated on physical silicon" |

### Results

**Table 3 (mean ± sd over 10 seeds).**

| Subset | Updates | MAE | p vs FP32 | Score (×10³) | p | CV of score |
|---|---|---|---|---|---|---|
| FD001 | FP32 | 17.52 ± 0.47 | — | 449 ± 123 | — | 27.3% |
| | INT8 | 17.51 ± 0.48 | 0.520 | 447 ± 127 | 0.746 | 28.6% |
| | INT4 | 17.48 ± 0.51 | 0.341 | 452 ± 115 | 0.802 | 25.3% |
| | INT2 | 19.03 ± 1.62 | 0.018 | 802 ± 573 | 0.064 | 72.0% |
| FD002 | FP32 | 26.99 ± 1.69 | — | 923 ± 206 | — | 22.3% |
| | INT8 | 27.24 ± 1.40 | 0.265 | 951 ± 167 | 0.364 | 16.9% |
| | INT4 | 27.20 ± 1.84 | 0.264 | 938 ± 233 | 0.534 | 24.8% |
| | INT2 | 21.53 ± 2.31 | 0.001 | 749 ± 347 | 0.207 | 45.8% |

**Table 4, effect of the client split on FD001.** Random-index split: FP32 17.34 ± 0.36, score 421 ± 41; INT4 17.28 ± 0.26, score 440 ± 31. Engine-level split: FP32 17.52 ± 0.47, score 449 ± 123; INT4 17.48 ± 0.51, score 452 ± 115. The score's standard deviation triples under the engine-level split.

**Communication.** 37.88 KiB per round at 32 bits, 4.73 KiB at 4 bits.

**Table 5, projected FPGA resources.** FP32 needs 684% of the board's DSP blocks, INT8 171%, INT4 85.5% (fits), INT2 42.7%.

### What the author concludes

Four-bit updates are statistically indistinguishable from full precision at an eighth of the communication. Two-bit updates are unusable: worse on FD001, and on FD002 a significantly *lower* MAE that the author calls an "over-regularization artefact", with a score whose coefficient of variation doubles. Splitting data by random index "will systematically underestimate prediction variance".

### Critical assessment

1. **The accuracy level is poor, and the conclusions are about that regime.** MAE of 17.5 on FD001 and 27 on FD002 correspond to RMSE well above 20 — far from the 12–15 of ordinary centralised training. Causes are visible in the protocol: only 20 federated rounds with 2 local epochs; no per-condition normalisation on FD002; evaluation on *all* test windows, which includes many early-life windows where the capped label is 125 and the model is uncertain. So "INT4 equals FP32" means "coarser updates do not hurt an under-trained model"; whether it holds near convergence is not shown.
2. **The two-bit result on FD002 is the most interesting number in the paper and the explanation offered for it is not tested.** A 20% lower MAE (21.5 against 27.0, p = 0.001 over ten paired seeds) from an extremely coarse update is, on its face, a regularisation gain on a badly conditioned problem (global normalisation over six regimes). The author asserts it is conservative prediction "on some seeds" and relies on the larger variance of the score to dismiss it. No analysis of the predictions is shown. A reader could equally conclude that the full-precision baseline on FD002 is so poorly set up that almost any regulariser helps — which is the pattern our study is about.
3. **No validation data and a fixed number of rounds.** Nothing is selected on the test set, which is good; but nothing is tuned either, so every arm sits at the same arbitrary operating point.
4. **The "privacy proxy" is acknowledged by the author as not a privacy guarantee**, and the FPGA figures are formulas, not measurements.
5. **Single author, preprint, one small architecture.**
6. **What is exemplary, and why this paper is in the review.**
   - Ten seeds, listed.
   - A statement of exactly what a seed controls.
   - Paired tests across seeds — the correct unit for comparing training procedures.
   - An explicit caution about the width of effect-size intervals at n = 10.
   - A demonstration that the way data are partitioned changes the measured *variance* by a factor of three and thereby the apparent conclusion.
   - Reporting the coefficient of variation of the score as a result in its own right.
   - Public code and an asserted parameter count.

### What it means for our study

- **A methodological precedent we can cite for each element of our analysis plan:** seeds as the unit, paired tests, ten seeds, variance reported as an outcome. It is the only source in Part 2 that does all of these.
- **Its warning about effect sizes applies to us directly.** With ten seeds, a standardised effect is known only to about ±0.95. Our claims of "no effect" therefore need the pre-set equivalence margin on the raw RMSE scale, not a non-significant test — which is what the plan specifies.
- **The split-dependence of variance is a caution for our own design.** We redraw the engine-level validation split with the seed; our reported standard deviations will include split variation and will be larger than those of papers that fix the split. Each table should say what the seed controls.
- **The NASA score is far noisier than MAE or RMSE** (coefficients of variation of 22–72% here; compare the 25% range across three seeds in review 1.8). We treat it as a secondary metric with intervals.
- **The INT2/FD002 result is a second example, after pruning in review 2.6, of a "compression" intervention improving a poorly conditioned small model.** It strengthens the case for the regularisation-sweep diagnostic and for running FD002 baselines with per-condition normalisation before interpreting any gain there.
- **A 9,697-parameter CNN with a fully specified layer table and public code** is a convenient third small-CNN reference next to the KDnet-RUL student (8,949) and can be trained under our protocol to place its accuracy on the same scale.
- **Scope note for our RQ4:** this paper quantises communicated updates, not deployed weights; it does not bear on whether a quantised small model is an alternative to a distilled one.

---

## 2.3 Cloud-assisted TinyML patterns for prognostics (a vision paper with an ESP32 demonstration)

Zhou, Kang, Canady, Bao, Balasubramanian, Gokhale. "Exploring Cloud Assisted Tiny Machine Learning Application Patterns for PHM Scenarios." Annual Conference of the PHM Society, 2021. Open access (CC BY).

**Read:** whole paper (9 pages of content), all four tables. **PDF:** `past-papers/2.3_Zhou2021_cloud-assisted-TinyML-PHM.pdf`. **Code:** public (github.com/dustinjoe/TinyML-with-Cloud-for-PHM).

### What the paper sets out to do

The authors state the aim themselves: "We target this as a vision paper and aim to provide a high-level guideline for future PHM application designs involving smart MCU-based decision making." It asks how microcontrollers and a cloud server should share the work in a prognostics system, and illustrates the answer with two small case studies. It makes no claim about RUL accuracy.

### Content

**Three roles proposed for the cloud.** (1) training models and generating device code; (2) storing and integrating heterogeneous sensor data; (3) taking over computation the microcontroller cannot do.

**Three application modes, by how inputs depend on time.**
- *No temporal dependency* (for example single images): the device model acts as an early warning and as a filter that decides what is worth uploading.
- *Continuous*: every new sensor reading is uploaded and stored; the device gives a quick local estimate and the cloud a better one.
- *Discontinuous*: analysis happens occasionally and needs a whole window of past data; to save bandwidth the device uploads a **latent representation** — the output of the first half of its small network — instead of the raw window, and the cloud model consumes the concatenated latents of several devices.

**Device.** ESP32-CAM board: dual-core 240 MHz Xtensa LX6, 520 KB SRAM plus 4 MB external RAM, TensorFlow Lite Micro.

### Case study 1 — surface cracks (images)

A MobileNet-based binary crack detector, INT8, 584.9 KB, on 32×32 images runs on the ESP32 in **479 ms** with 99.5% accuracy; the cloud detector (22.4 MB, 224×224) reaches 99.7% in 2.4 ms on a GPU; segmentation (40.8 MB U-Net) stays in the cloud.

### Case study 2 — C-MAPSS FD001

**Setup.**
- FD001 only. All-zero features removed; min–max scaling to [0, 1]; 17 features kept (the three settings plus 14 sensors), divided into four groups by location in the engine: global (3), fan and splitter (5), high-pressure compressor and fuel (4), burner and turbines (5–6).
- Three microcontrollers each receive one sensor group. Each runs a three-layer perceptron with 16, 32, 16 hidden units on a flattened window (input dimension 40 for the 5-sensor group, i.e. a window of about 8–10 steps; the window length is not stated outright).
- The cloud model in continuous mode is a two-layer LSTM (100 and 50 units), 35,251 parameters. In discontinuous mode it is a small network on the three devices' 32-dimensional latents plus the global features, 9,137 parameters, with the device encoders frozen.
- Recurrent layers could not be used on the device: "these recurrent neural networks have not been supported as kernel operations in current TFLite-Micro".
- The cap, the split, the test rule and the number of runs are not stated. Metric: mean absolute error.

**Results.**

| Model | Parameters | Size | Latency | MAE |
|---|---|---|---|---|
| MCU 1 (one sensor group) | 1,905 | 57.9 KB | 638 µs | 26.29 |
| MCU 2 | 1,745 | 54.0 KB | 588 µs | 27.47 |
| MCU 3 | 1,905 | 58.0 KB | 647 µs | 25.15 |
| Cloud LSTM, all 17 features | 35,251 | 1,005.6 KB | 94 µs (GPU) | 24.02 |
| Cloud model on latents | 9,137 | 168.4 KB | 104 µs | 24.7 |

Uploading latents instead of raw windows saves 20–36% of the transmitted values per device. "For value regressions, we cannot use quantized models to save model size", so the device models are 32-bit floats.

### Critical assessment

1. **The RUL numbers are far too poor to mean anything about model size.** An MAE of 24–27 cycles on FD001 (uncapped or capped is not said) is worse than a constant prediction would be under many protocols, and the 35k-parameter LSTM with all features (24.02) is barely better than a 1.9k-parameter perceptron seeing five sensors (25.15). The pipeline was built to demonstrate data flow, and the authors say the dataset "is not a perfect example for this distributed prognostics case study and we use it under an ideal assumption for demonstration purposes only".
2. **No protocol.** No cap, split, selection rule, seeds or variance.
3. **Splitting one engine's sensors across three devices is artificial**, as the authors acknowledge.
4. **What is solid: the hardware facts.**
   - A perceptron of about 1,900 parameters runs in roughly 0.6 ms on an ESP32 in 32-bit floats and occupies about 55 KB as a TFLite-Micro model.
   - A 585 KB INT8 MobileNet takes 479 ms on the same chip: latency on this class of device is dominated by model size and operator type, across three orders of magnitude.
   - In 2021 the TFLite-Micro runtime could not run LSTM or GRU layers. Kurnianingsih et al. found in 2026 that a GRU still could not be made to run correctly within that runtime's limits (review 1.6).
   - The authors did not quantise the regression models.

### What it means for our study

- **Its contribution to us is two deployment constraints, both confirmed again five years later:** on microcontrollers with TensorFlow Lite Micro, recurrent students may not be deployable at all, and convolutional or dense students are. If any deployment claim is made for microcontrollers, the student family must be chosen with the runtime's operator set in mind, or a different runtime named.
- **An order-of-magnitude anchor:** about 0.6 ms for a 2k-parameter dense model on an ESP32, against 57–84 ms for a 33k-parameter three-branch attention model on the newer ESP32-S3 (review 1.6). Latency does not scale with parameter count alone.
- **It should not be cited for RUL accuracy of small models.** Earlier versions of our notes listed it as evidence that 1.4k–1.9k-parameter models work on C-MAPSS; the errors here do not support that.
- **The "upload a latent, finish in the cloud" pattern is split inference**, a deployment alternative to compressing the whole model. It is outside our scope and worth one sentence in the discussion of alternatives.

---

## 2.4 Real-time RUL on a Jetson AGX Orin with a hardware-in-the-loop sensor chain

Almheiri, Mohamed, Ragab, Alseiari, Almesafri. "Real-time Sensor Data Streaming for Deployment in Edge AI for Health Index Construction and Remaining Useful Life Prediction." Annual Conference of the PHM Society (Asia-Pacific), 2025. Open access (CC BY).

**Read:** whole paper (9 pages of content). **PDF:** `past-papers/2.4_Almheiri2025_edge-RUL-Jetson.pdf`. **Code:** none.

### What the paper sets out to do

The authors build a physical signal chain to test whether RUL inference can run in real time on an edge computer fed by analog sensor signals. They state the scope twice: "The primary focus of the paper is the characterization of the performance of the hardware setup and the efficiency of the data streaming pipeline, rather than an exhaustive exploration of the machine learning model itself."

### Method in detail

**Signal chain.**
1. A MATLAB/Simulink model replays 14 C-MAPSS FD001 sensor channels, scaled to 0–3.3 V.
2. An Opal-RT OP5707XG real-time simulator outputs them as analog voltages on 14 channels.
3. Four ADS1115 16-bit analog-to-digital converters (four channels each, distinct I²C addresses) digitise them.
4. An NVIDIA Jetson AGX Orin (12-core Arm Cortex-A78AE, 2048-core GPU, 32 GB) reads the I²C bus at 30 samples per second, buffers, preprocesses (z-score, moving average, min–max where needed), computes features, and predicts.

**Features.** Statistical descriptors (mean, variance, kurtosis, skewness) and temporal descriptors (rolling slope, first derivative, spectral entropy) over windows of 15, 30 and 45 cycles with stride 1, using past values only.

**Model.** A CatBoost gradient-boosted tree regressor (XGBoost, LightGBM and a similarity-based matcher are mentioned as alternatives). Hyperparameters by Bayesian optimisation over learning rate, depth, L2 coefficient, subsample ratio and minimum child weight, minimising cross-validated RMSE subject to inference under 50 ms. A first model is used with SHAP for recursive feature selection; the final model is trained on the selected features.

**Health index.** Feature importances from CatBoost are normalised to weights; the index is the logistic function of the weighted sum of z-scored features, smoothed by an exponential moving average. It is computed on the device.

### Experimental protocol

| Item | As stated |
|---|---|
| Data | C-MAPSS FD001 only; 14 sensors |
| Split | "we split by engine unit (grouped) and preserve chronology (no shuffling)"; model selection by GroupKFold over engines; "the final test set is a chronological hold-out of engines unseen during training" |
| Test rule | not the official test file; every window of the held-out engines, as far as the text shows |
| Cap | not mentioned |
| Runs, variance | one model; latency as mean ± sd over 10,000 predictions after 1,000 warm-up steps |

### Results

- **Accuracy:** R² = 0.9957, **RMSE = 4.48 cycles**, MAE = 2.85 cycles; mean residual −0.08.
- **Latency:** 2.8 ms per prediction on a desktop (Core i7-12700F, RTX 3060) and **7.5 ms on the Jetson**; both inside the 33 ms budget of a 30 Hz stream.
- **Training time:** 18 minutes on the desktop; an estimated 2.5–3 hours on the Jetson.
- **Power:** 250–350 W for the desktop, **20–40 W** for the Jetson.
- The most important features are long-window slopes and means (for example the 45-cycle slope of sensor 11 and the 45-cycle mean of sensor 17).

### Critical assessment

1. **An RMSE of 4.48 on FD001 is not comparable with the literature and is implausibly low as a like-for-like figure.** The best published values on the official test set are around 10–12, including a frozen foundation model with ten seeds (review 4.7). Three differences could each explain part of the gap, and the paper does not let them be separated:
   - the test set is held-out *training* engines, which run to failure, evaluated on all windows — a different and easier target distribution than the truncated official test engines;
   - the label may be uncapped or capped (not stated); with an R² of 0.9957 over whole trajectories the model is predicting the early-life region almost perfectly, which no model can do from sensor values alone before the fault begins (review 3.7) — this suggests that some feature encodes position in the trajectory;
   - multi-window slope and mean features are computed per engine over its history; any feature that grows monotonically with elapsed cycles (a cumulative statistic, or a long-window mean of a drifting sensor) lets a tree model read off time-since-start, and on a simulated fleet with similar lifetimes that is most of the RUL.
   The authors do not discuss the discrepancy with published results.
2. **No protocol details where they matter:** which engines were held out, how many, the cap, and the final hyperparameters. The model section mentions "categorical features (e.g., discretized operational modes, maintenance phase flags)", which FD001 does not contain.
3. **The hardware section is careful and is the contribution.** A complete analog chain with real converters, a stated real-time budget, latency with warm-up and many repetitions, and power for both machines.
4. **The device is not a constrained one.** A Jetson AGX Orin is a 12-core, 32 GB module; the result says a tree ensemble runs on it at 7.5 ms, which was not in doubt.

### What it means for our study

- **Not an accuracy reference.** The 4.48 must not appear in any comparison table.
- **A reminder to include a non-neural baseline.** A gradient-boosted tree on window statistics is the strongest model on three of four subsets in the one equal-budget tuning study (review 3.5: XGBoost 11.57 on FD001) and is cheap at inference (a few milliseconds on an Arm CPU here). If the practical question is "what is the best small model for RUL", a tree ensemble on engineered features is a competitor to both a distilled network and a directly trained one, and our RQ4 table is incomplete without one row for it.
- **A warning about engineered features and leakage:** any feature that depends on how long the engine has been running must be examined before it is used in either arm; a teacher that exploits such a feature would "teach" the student an artefact of the simulator.
- **Deployment reference for a different device class:** Jetson-class modules sit between microcontrollers (40–480 ms for small networks; reviews 1.6, 2.3, 2.7) and desktops, at tens of watts.

---

## 2.5 FTT-GRU — a linear-attention Transformer followed by a GRU

Chirukiri, Cheerala, Kanta, Karim, Damacharla. "FTT-GRU: A Hybrid Fast Temporal Transformer with GRU for Remaining Useful Life Prediction." arXiv 2511.00564v1, 1 November 2025.

**Read:** whole paper (5 pages). **PDF:** `past-papers/2.5_Chirukiri2025_FTT-GRU.pdf`. **Code:** none.

### What the paper sets out to do

Three stated questions: can a Transformer–GRU hybrid beat LSTM models on C-MAPSS; does attention with linear cost scale to long-range dependencies in degradation data; and can such a hybrid be both accurate and interpretable. Only the first is addressed by an experiment.

### Method in detail

Input window 30 × 24 (three operating settings and all 21 sensors) → sinusoidal positional encoding → "Fast Temporal Transformer" encoder: two layers, four heads, width 64, with a low-rank/frequency ("Fourier-mixing", linearised) attention in place of full self-attention → one GRU layer of 64 units → last hidden state → linear output. Mean squared error loss. The parameter count is not given.

### Experimental protocol

| Item | As stated |
|---|---|
| Data | C-MAPSS FD001 only |
| Inputs | 24 channels, min–max scaled to [0, 1] |
| Windows | length 30, **50% overlap** (stride 15) |
| RUL label | RUL at the last time step of the window; **no cap is mentioned** |
| Training | Adam, **at most 10 epochs**, early stopping on validation loss (elsewhere: cosine decay, patience 10, "all models reached early stopping within 10–12 epochs") |
| Test | last 30 steps of each of the 100 official test engines |
| Runs | k = 3; means with 95% bootstrap intervals; "we avoid hypothesis tests" |
| Latency | CPU, batch 1, same machine for all models |

### Results (Table I)

| Model | RMSE | MAE | R² | Latency (ms) |
|---|---|---|---|---|
| LSTM | 34.25 | 21.85 | 0.39 | 1.30 |
| Bi-LSTM | 32.67 | 20.14 | 0.41 | 1.91 |
| TCN-Attention | 31.12 | 19.76 | 0.44 | 2.93 |
| GRU only | 38.20 | 19.03 | 0.31 | 0.69 |
| FTT only | 33.10 | 27.23 | 0.18 | 0.42 |
| FTT-GRU | 30.76 | 18.97 | 0.45 | 1.12 |

Throughput at batch 32: 10,790 samples per second. The abstract claims an improvement over "the best published deep baseline" of 1.16% in RMSE.

### Critical assessment

1. **The error level is two to three times that of ordinary FD001 results.** RMSE of 30.76 with R² of 0.45 compares with 12–15 elsewhere. The causes are in the protocol: no RUL cap (the uncapped test labels range to well over 100 and early-life RUL is not predictable from the sensors; review 3.7), training for about ten epochs, a stride of 15 that discards most training windows, and min–max scaling of all 24 channels including constant ones. Under these conditions every model is under-trained, and differences between them say little about the architectures.
2. **The baselines are not "published" numbers.** LSTM at 34.25 and Bi-LSTM at 32.67 are far from what the cited papers report (about 16 and 14 with a cap); they were evidently re-run under this paper's uncapped, ten-epoch setup. Presenting them as "published baselines" and computing a percentage improvement against them is misleading.
3. **The claimed gain is 0.36 RMSE over three runs.** No standard deviations are printed in the table; the confidence intervals exist only as thin error bars in a figure. A 1.16% difference at this error level is not established.
4. **The ablation is internally inconsistent.** GRU-only has a *worse* RMSE (38.20) than every other row but nearly the *best* MAE (19.03); FTT-only has a mid-table RMSE (33.10) and by far the worst MAE (27.23). Such reversals between RMSE and MAE across variants indicate a few very large errors dominating RMSE in one model and a broad bias in the other; with three short runs they are probably noise.
5. **"Fast Temporal Transformer" is not specified** beyond a citation; the attention mechanism cannot be rebuilt from the paper.
6. **Usable facts:** CPU latency at batch 1 for a width-64 hybrid (about 1.1 ms) and for its parts (GRU 0.69 ms; attention block 0.42 ms), all on one machine.

### What it means for our study

- **Not an accuracy reference**, and a clear example of how the cap alone changes the scale of every number: uncapped labels roughly double RMSE on FD001. Every table in our paper states the cap and whether test labels are capped.
- **An illustration of the comparison practice our study criticises:** weak re-run baselines labelled as published, single-digit epochs, and a percentage improvement smaller than any plausible noise.
- **Latency anchor for desktop CPUs:** about 1 ms at batch 1 for models of this width, consistent with review 2.6 (0.6–0.7 ms for 30k-parameter models). On a desktop CPU all candidate students are fast; differences between them matter only on constrained devices.

---

## 2.6 Pruning and quantisation of compact RUL networks on desktop and ARM CPUs

Bakhtiyari, Hassani, Omidi. "CPU Deployment-Oriented Evaluation of Compact Neural Networks for Remaining Useful Life Prediction." Machines 14(4):375, 2026. DOI 10.3390/machines14040375. Open access (CC BY).

**Read:** whole paper (18 pages), all five tables; Figures 2–3 from their captions and the accompanying text (they re-plot Tables 2–4). **PDF:** `past-papers/2.6_Bakhtiyari2026_compact-RUL-CPU.pdf`. **Code:** none; data "available on request".

### What the paper sets out to do

Compression methods are usually tested on models with millions of parameters. The paper asks whether pruning and quantisation help a model that already has about 30,000, and whether smaller files mean faster inference on ordinary CPUs. From its abstract it looked like the nearest published version of our RQ4 (alternatives to distillation for getting a small RUL model), on all four subsets with measured latency. It turns out not to be, for the reasons in the critical assessment.

The authors exclude, on purpose, anything that changes the network or needs retraining from scratch: structured pruning, low-rank factorisation, quantisation-aware training and distillation. Their stated scenario is an already-trained model compressed after the fact.

### Method in detail

**Two models with a shared front end.** Two 1-D convolution layers (inputs → 32 → 32 filters, kernel 3, stride 1, padding 1, ReLU, no pooling), then:

| Model | Temporal part | Head | Parameters | File |
|---|---|---|---|---|
| CNN-GRU | one unidirectional GRU layer, 64 units; last hidden state | 64 → 64 → 1 | 28,481 | 0.113 MB |
| CNN-TCN | four residual blocks, width 32, dilations 1, 2, 4, 8, two dilated convolutions (kernel 3) per block, dropout; last time step | 32 → 64 → 1 | 32,449 | 0.133 MB |

**Pruning.** Global unstructured magnitude pruning of the convolutional and fully connected weights at 30, 50, 70 and 90% sparsity, followed by 5 epochs of fine-tuning with the original optimiser and schedule. A **control at 0% sparsity** receives the same 5 extra epochs with nothing removed, "to isolate sparsification effects from additional training". The text says all pruning results "are therefore interpreted relative to this matched control".

**Quantisation.** PyTorch dynamic INT8 quantisation, no retraining. It applies to the GRU and linear layers only. Convolutions stay in 32-bit floats, so in CNN-TCN only the head is quantised.

**Latency measurement.** Batch size 1; 50 warm-up inferences, 200 timed; the median is taken; the whole procedure is repeated five times and reported as mean ± standard deviation of the medians. Thread settings fixed across all configurations.

### Experimental protocol

| Item | As stated |
|---|---|
| Data | C-MAPSS FD001–FD004, official training and test files |
| Inputs | **all 24 channels** (21 sensors + 3 settings) |
| Normalisation | z-score with training-set statistics; **one set of statistics for all operating conditions** (per-condition normalisation is not mentioned) |
| Window | 50 |
| Label | cap 125, chosen after trying 100, 125 and 150 |
| Validation | "a small portion" of training trajectories, held out at trajectory level; size not given |
| Training | Adam, learning rate 1e-3 with cosine decay to 1e-4, **50 epochs**, batch 256, weight decay 1e-5, dropout 0.1, gradient-norm clipping at 1.0, MSE loss |
| Seeds | **one (42)**. Baseline accuracy is called "deterministic because … computed from a single fixed trained model" |
| Pruning runs | repeated (number not stated), reported as mean ± sd |
| Machines | Intel i9 desktop (24 physical cores, Windows 10, PyTorch 2.9.1); AWS ARM instance (2 cores, 1.8 GB, Linux, PyTorch 2.10.0) |

### Results

**Table 1 — baselines (RMSE, Intel / ARM).**

| | FD001 | FD002 | FD003 | FD004 | Latency Intel / ARM |
|---|---|---|---|---|---|
| CNN-GRU | 18.21 / 17.92 | 29.36 / 30.20 | 16.19 / 17.05 | 31.33 / 31.73 | ≈ 0.68 / 1.85 ms |
| CNN-TCN | 25.82 / 23.66 | 30.95 / 31.10 | 23.23 / 23.39 | 31.62 / 31.63 | ≈ 0.60 / 1.80 ms |

**Tables 2–3 — best pruned setting per subset and platform (change in RMSE against the 50-epoch baseline).**

| | FD001 | FD002 | FD003 | FD004 |
|---|---|---|---|---|
| CNN-GRU, Intel | −1.51 (90%) | −0.22 (30%) | +0.32 (30%) | −1.06 (70%) |
| CNN-GRU, ARM | −2.09 (90%) | −1.59 (30%) | −1.60 (90%) | −1.21 (70%) |
| CNN-TCN, Intel | −3.97 (70%) | −2.11 (70%) | −2.97 (70%) | −0.52 (50%) |
| CNN-TCN, ARM | −1.64 (70%) | −2.34 (70%) | −4.88 (70%) | −0.98 (70%) |

- Standard deviations of the pruned runs: 0.12–0.92.
- Saved file size **increases**: 0.113 → 0.151 MB (CNN-GRU), 0.133 → 0.260 MB (CNN-TCN), because masks are stored with the weights.
- Latency **increases** on ARM in every case (for example 1.88 → 2.42 ms for CNN-GRU on FD001 at 90% sparsity; 1.86 → 2.31 ms for CNN-TCN) and is unchanged or slightly higher on the desktop.

**Table 4 — dynamic quantisation.**

| | RMSE change | File | Latency Intel | Latency ARM |
|---|---|---|---|---|
| CNN-GRU | within ±0.2 | 0.113 → 0.051 MB (−55%) | 0.70 → 1.30 ms | 1.9 → 2.9–3.1 ms |
| CNN-TCN | within ±0.2 | 0.133 → 0.129 MB | 0.62 → 0.72 ms | 1.9 → 2.2–2.3 ms |

### What the authors conclude

- CNN-GRU is more accurate; CNN-TCN is faster and more predictable.
- Unstructured pruning "should be interpreted mainly as an accuracy-oriented regularization mechanism rather than a reliable deployment-acceleration technique".
- Dynamic quantisation saves memory and costs time; "reductions in model size do not necessarily translate into improved runtime performance on general-purpose CPUs".
- Static quantisation, quantisation-aware training, structured pruning and hardware with native INT8 support are named as future work.

### Critical assessment

1. **The accuracy level is far outside the usual range.** 18–26 on FD001 and 29–32 on FD002/FD004 compare with 12–15 and 13–19 in the literature for models of this size (reviews 1.1, 2.1, 3.5). The FD002/FD004 values are what one set of normalisation statistics produces on six operating regimes: review 3.1 measures a 4–7 RMSE penalty, and these are worse still. The paper compares itself with an early CNN (18.45 / 30.29 / 19.82 / 29.16) that had the same issue. Conclusions about "compact models" here are conclusions about under-trained or mis-normalised compact models.
2. **The same model has two accuracies.** "Intel" and "ARM" RMSE differ by up to 2.2 (CNN-TCN on FD001: 25.82 and 23.66). The paper attributes this to "variations in runtime environments and floating-point arithmetic". Differences of that size are not arithmetic. The likeliest explanation is that the models were trained separately on each machine. If so, this is an unintended two-run replicate, and it shows run-to-run differences of 0.3–2 RMSE in the paper's own baselines — as large as most of the pruning "gains".
3. **The pruning level is chosen on the test set.** The table footnotes: "The best pruned setting is selected by the lowest test RMSE among {0.0, 0.3, 0.5, 0.7, 0.9}". Picking the best of five on the test set guarantees an apparent gain. The validation split, which the text says is for this purpose, is not what the tables use.
4. **The control is described but not reported.** The 0%-sparsity control is the right design. Yet every "ΔRMSE" in Tables 2–3 is against the original 50-epoch baseline, not against the control, and the control's RMSE appears nowhere. Whether five more epochs alone give the same improvement cannot be read from the paper. (The candidate list above includes 0.0 and it is never the winner, which says only that some pruned setting beat it on the test set.)
5. **The baseline is compared as a single run against the mean of several.** Baseline RMSE is one number; pruned RMSE is a mean ± sd over repeated fine-tuning runs from that one checkpoint. The variation among baselines trained from different seeds is not represented.
6. **"Pruning acts as a regulariser" rests on points 2–5** and on a baseline that 50 epochs with a cosine schedule had evidently not brought to a good solution. The reading is plausible; the paper does not establish it.
7. **Two entries in the pruning tables are inconsistent with the rest.** CNN-GRU on FD003 (Intel) has a baseline latency of 1.815 ms where every other Intel figure is about 0.7; CNN-TCN on FD002 and FD003 (Intel) show 0.59 → 1.85 ms and 1.64 → 0.67 ms. The text calls these "hardware-specific runtime effects". They look like transposed or mislabelled cells.
8. **The latency findings are the solid part.** Measured carefully, on two architectures, with repeats; and they contradict the usual assumption in two ways. Unstructured sparsity does not speed up dense CPU kernels. Dynamic quantisation adds conversion overhead that exceeds its savings in a model with little arithmetic.
9. **The "ARM platform" is a two-core cloud server, not an embedded device.** There is no microcontroller, no run-time memory measurement and no energy measurement.
10. **No distillation and no directly trained smaller model.** The two alternatives that matter most for our RQ4 are absent.

### What it means for our study

- **It does not occupy our RQ4.** No distillation arm, no smaller model trained directly as an alternative, one seed, and accuracy levels that make the comparison uninformative. A table of distillation against direct training, pruning and quantisation under one validated protocol remains unpublished as far as our search shows.
- **Two findings to carry into the design of that table.**
  1. Report latency and file size as measured on the target, for every arm. Size, sparsity and bit-width are not proxies for speed. Two independent sources now say this: this paper, and review 1.6, where INT8 was 48% slower than float on an ESP32-S3.
  2. If pruning is an arm, use structured pruning, or report unstructured pruning as an accuracy experiment only.
- **The regularisation reading connects to our main thesis.** Here an intervention sold as compression improves a poorly regularised small model. That is the pattern the ridge theory predicts for distillation (review 5.5). In our regularisation-sweep diagnostic, pruning-with-fine-tuning is a cheap third arm next to student-alone and output distillation. If all three "help" the under-regularised baseline and none helps the tuned one, the common cause is regularisation.
- **The matched 0%-sparsity control is the analogue of a control we need, and the paper shows how it gets lost.** Any distillation arm that trains longer than the student alone (distil then fine-tune, as in review 1.6) is compared with a student given the same total updates, and *that* comparison is the one printed in the table.
- **Selection rule.** Any choice among settings of an arm (sparsity here; loss weight, layer or temperature in ours) is made on validation engines. The test set is touched once per arm and seed.
- **A cautionary example of what global normalisation does to FD002/FD004.** It goes with reviews 3.1 and 3.5 in our protocol section: an RMSE near 30 on FD002 or FD004 is the signature of this error, and our baseline gate (the student alone must fall inside the published range) would catch it.
- **A check on our own tables.** Results from two machines are never placed in one table as "the same model" unless the weights are the same file; the checkpoint hash is logged with every reported number.

---

## 2.7 Fault classification and time-to-failure on an ESP32-S3 with cloud fallback

Kumar, Terauds, Raji, Semenako, Smolaninovs, Sics, Thankappan. "Design of a Lightweight Edge-AI System for Predictive Maintenance on ESP32-S3." Applied Sciences 16:5287, 2026. DOI 10.3390/app16115287. Open access (CC BY). Riga Technical University.

**Read:** whole paper (22 pages). It has no numerical tables; every result is a figure, read from captions and text. **PDF:** `past-papers/2.7_Kumar2026_edge-AI-ESP32-S3.pdf`. **Code:** none; data "on request".

### What the paper sets out to do

A system paper. The aim is to show that a complete predictive-maintenance pipeline — fault classification, time-to-failure (TTF) regression, a confidence estimate, and a fallback to a cloud model — can run on a microcontroller costing under 20 euros with no accelerator, inside a 100 ms budget.

It was on our list because the title and abstract suggested a microcontroller deployment of an RUL-type model, a reference point for our deployment section. It is not on C-MAPSS and involves no distillation.

### Method in detail

**Edge model.** A feed-forward network on 17 engineered inputs: ReLU hidden layers, dropout 0.10, one head for fault class and one for TTF. Layer widths and the parameter count are not stated in the text.

**Cloud model.** Three parallel branches — a 1-D CNN, a dense branch and an autoencoder branch — concatenated, with a shared encoder trained on both tasks.

**Loss for TTF.** Asymmetric squared error: over-estimates of remaining life are multiplied by a factor above 1 (value not given). Samples with normalised TTF below 0.2 are weighted 3.

**Confidence.** Dropout is kept active at inference and the spread over several forward passes is used as the confidence estimate.

**Fusion.** Predictions with confidence above a threshold (0.70 at the chosen operating point) stay on the device; the rest go to the cloud. Class probabilities are combined by the maximum of the two models, TTF by the **minimum** (the more pessimistic estimate). If the cloud is unreachable the device answers alone.

**Deployment.** Post-training INT8 quantisation, TensorFlow Lite Micro under ESP-IDF, static tensor arena. ESP32-S3: dual-core 240 MHz, 512 KB SRAM.

**Explanation.** SHAP feature rankings; a module that turns outputs into maintenance advice through a commercial language-model API.

### Experimental protocol

| Item | As stated |
|---|---|
| Data | **built by the authors**; multi-sensor recordings (three vibration axes, temperature, current, humidity, sound) "augmented … to … simulate rare, physically plausible fault events"; classes: bearing fault, overheating, load imbalance, blockage, electrical surge, composite |
| External check | distributions compared with the SCANIA Component X dataset "for overall trends"; no result on it |
| Features | rolling mean, standard deviation, maximum and vibration magnitude over **5 ms windows at 10 kHz**; engineered features including `TTF_trend`, `is_recovery`, kurtosis, peak frequency, surge counts |
| Split | **stratified random 80/20 over samples**; the text also mentions stratified K-fold |
| Normalisation | min–max |
| Training | Adam (1e-3), exponential learning-rate decay, early stopping with patience 200 |
| Seeds, repeats | not stated; "bootstrap" intervals are over test samples |
| Dataset size, number of machines or recordings | not stated |

### Results

| Quantity | Edge, float | Edge, INT8 | Cloud | Hybrid |
|---|---|---|---|---|
| Top-1 accuracy | 62.5% | 59.5% | 74.0% | 72.5% |
| TTF mean absolute error (normalised) | 0.0451 | — | 0.0332 | — |
| Latency | — | 42.3 ms on device | higher, variable | "8.867 ms average" |

- Per-class recall changes after quantisation by −20 points (load imbalance) to +15 (overheating).
- With 50% of cloud requests failing, recall of critical faults is 0.924 (0.952 with none failing).
- Among edge–cloud disagreements, the fusion rule resolved 55 correctly and 29 incorrectly.

### What the authors conclude

The edge-first design with adaptive cloud fallback is "technically feasible for a full predictive maintenance workflow" on a commodity microcontroller; the hybrid "recovers 97.3% of the cloud accuracy gain at 92% of the cloud latency budget". Validation on public benchmarks and a comparison of stratified K-fold with walk-forward validation are listed as future work.

### Critical assessment

1. **Self-constructed, augmented data and a sample-level random split.** Rolling features over 5 ms windows of the same recording fall on both sides of the split; this is the failure demonstrated in review 3.4. The authors' own future-work list (walk-forward validation "for datasets representing continuous degradation trajectories") concedes the point. The accuracy figures cannot be compared with anything.
2. **A feature derived from the target may be among the inputs.** The histogram of "raw sensor features" includes `TTF_Hours`, and the engineered features that "provide clearer class separation" include `TTF_trend` and `is_recovery`. How `TTF_trend` is computed is not stated. If it is derived from the time-to-failure label, the regression head is given a function of its own target. On a deployed machine no such quantity exists.
3. **Headline numbers do not follow from the reported ones.** With the stated accuracies, the hybrid recovers (72.5 − 62.5)/(74.0 − 62.5) = 87% of the cloud's gain over the float edge model, or 90% over the INT8 model; 97.3% matches neither (72.5/74.0 is 98%). An "average latency of 8.867 ms" for the hybrid cannot be on the same clock as a 42.3 ms on-device inference that every sample passes through first.
4. **Quantisation is described as costing "1–2%" and measured at 3 points overall, with per-class swings of −20 to +15.** For a model that is right on 60% of samples, changes of that size per class say the quantised model is a different classifier. Review 1.6 saw post-training quantisation destroy a small regressor outright.
5. **The edge model is correct on fewer than two samples in three.** The paper calls this "satisfactory for a real-time, resource-constrained TinyML application". No simple baseline (logistic regression or a tree on the same 17 features) is reported, so it is unknown whether the network is needed.
6. **Model size, parameter count and memory are shown only in a figure;** seeds and repeats are not described; the bootstrap intervals describe test-sample uncertainty for one trained model.
7. **TTF error is on a normalised scale** with the range of TTF unstated; no error by life stage; the effect of the asymmetric loss is asserted and not ablated (no symmetric-loss comparison).
8. **The recommendation module depends on a commercial API;** the authors note the reproducibility problem themselves.
9. **What is real.** A network was run on the device and timed; the outage experiment is a sensible test of the fallback.

### What it means for our study

- **Almost nothing on method or accuracy.** It is recorded so that it is not mistaken for a C-MAPSS deployment paper or a compression study.
- **Order of magnitude for a deployment claim.** A second report of tens of milliseconds for a small dense network on an ESP32-S3 (42 ms here; 57–84 ms for a 33k-parameter attention model in review 1.6). If our paper makes a deployment statement, it needs a measurement on a device, and this is the range it would be read against.
- **Post-training quantisation is not a free step for small models.** Two sources (this one and review 1.6) show it changing behaviour materially. In our RQ4 table a quantised row is measured, not assumed, and quantisation-aware training is the fair version.
- **Asymmetric loss and near-failure weighting change the balance of early and late errors.** We report signed error and the NASA score for every arm so that a method which merely shifts predictions early is visible as such; we do not optimise an asymmetric loss in the main grid. This is the teacher-free analogue of life-stage weighting in our design (the attentive-imitation twin, review 5.2).
- **A reminder for the related-work section:** "predictive maintenance on a microcontroller" papers mostly do not use run-to-failure benchmarks with unit-level splits; claims drawn from them about RUL accuracy on devices do not transfer.

---

## Not obtained (paywalled); abstracts only

PAOLTransformer (RESS 2023), BTCAN (IEEE TIM 2024), GT-MRNet (IEEE TNNLS 2024), LVDACNN (IEEE TIM 2026), TinyML for turbofan RUL (ETFA 2022), FPGA deployment (IEEE Access 2026). Abstracts are in `literature-pool.csv`.

## What Part 2 establishes

1. **Claims that very small models work well on C-MAPSS do not survive a full reading.** Two earlier statements in our notes are withdrawn.
   - *TBiGNet (2.1):* the headline figures are the best of ten runs; FD003 is 13.59 in one table and 13.33 in another; the ablation variants have 70–72k parameters against 1,890 for the full model, so the ablation is confounded with size; global z-scoring is described while FD002 is reported at 13.67; the printed mean (14.20) matches neither table.
   - *Zhou et al. PHM 2021 (2.3):* a vision paper whose RUL demonstration has MAE of 24–27 cycles; a 35k-parameter LSTM (24.02) is barely better than a 1.9k-parameter perceptron on five sensors (25.15). It must not be cited for small-model accuracy.

2. **Error levels across this group span a factor of five because protocols differ, not because models do.** Last-window RMSE with a cap of 125 (2.1); MAE over all test windows with fixed 20 federated rounds (2.2: 17.5 on FD001, 27 on FD002); uncapped labels with ten epochs (2.5: RMSE 30.76); held-out *training* engines with engineered trend features (2.4: RMSE 4.48, probably with position leakage). None of these can be placed in one table without the protocol beside it.

3. **Two "compression" interventions improved a poorly conditioned model.** Coarse (2-bit) quantisation of federated updates on FD002 lowered MAE from 26.99 to 21.53 (p = 0.001 over ten paired seeds; 2.2); pruning improved some baselines in 2.6 (by 0.2–4.9 RMSE, with the sparsity level picked on the test set, the matched no-pruning control described but not reported, and two trainings of the same baseline differing by up to 2.2). Both look like regularisation of an under-regularised or badly normalised model — the pattern our study tests for distillation.

4. **Latency depends on device class by two to three orders of magnitude, and smaller does not mean faster.**
   - Desktop CPU: about 0.6–1.1 ms at batch 1 for models of 10k–100k parameters (2.5, 2.6).
   - Jetson AGX Orin (12-core, 20–40 W): 7.5 ms for a tree ensemble with feature extraction (2.4).
   - ESP32 class: about 0.6 ms for a 1.9k-parameter perceptron in 32-bit floats (2.3); 42 ms for a small dense network (2.7) and 57–84 ms for a 33k-parameter attention model (review 1.6); 479 ms for a 585 KB INT8 MobileNet (2.3).
   - Unstructured pruning and dynamic INT8 slowed CPU inference (2.6); INT8 was slower than float on the microcontroller (review 1.6). Post-training quantisation is not free for small models either: per-class recall moved by −20 to +15 points in 2.7, and a small regressor collapsed to RMSE 33.91 in review 1.6.

5. **The runtime decides what can be deployed.** TensorFlow Lite Micro could not run LSTM or GRU layers in 2021 (2.3), and a GRU still could not be made to work in 2026 (review 1.6). Convolutional and dense students are deployable on that runtime; recurrent ones may not be.

6. **A non-neural baseline belongs in the comparison.** A gradient-boosted tree on window statistics is the model actually deployed in 2.4 and is the best family under equal tuning in review 3.5 (XGBoost 11.57 on FD001). Our table of alternatives to distillation gains that row.

7. **One paper in this group is a methodological model (2.2):** ten listed seeds, a statement of what a seed controls, paired tests across seeds, an explicit caution that with ten seeds a standardised effect is known only to about ±0.95, and variance reported as an outcome. It also shows that the way data are partitioned triples the measured variance of the NASA score.

8. **The NASA score is too noisy to carry a conclusion:** coefficients of variation of 22–72% across seeds (2.2). It is a secondary metric in our study.

9. **No paper in this group compares distillation, direct training, pruning and quantisation under one protocol.** That comparison is our RQ4.
