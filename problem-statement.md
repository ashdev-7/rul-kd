# Problem statement — v0.4

v0.4 (2026-10-06, after the final in-depth pass over all 54 sources): a sixth weakness added to the motivation (teacher-free arms in the published tables already recover much of the gain); RQ2c, H7 and H8 added; the list of teacher-free controls widened; one more paper read (Ren et al. 2023). Evidence and reasoning: `literature-review/00-synthesis.md` §3.1, §3.2, §7.2; `decision-log.md` F-012, D-023. The working title and scope are unchanged.

v0.3 (2026-10-05, after all 53 obtainable sources were read in full): motivation rewritten around the two findings that changed the positioning — a published five-seed null on FD001 (Kurnianingsih et al.) and three conflicting sets of baseline numbers from the group that started this line of work. H5 restated, H6 added. Evidence and reasoning: `literature-review/00-synthesis.md` §3, §4, §7; `decision-log.md` D-019, D-020. The research questions and scope are unchanged.

v0.2, same date, replaced v0.1. Changes from v0.1: literature pass 2 folded in, three scope changes applied (decision log D-010, D-013), corrected numbers (see `verification-record.md`).

## 1. Working title

Does knowledge distillation help remaining-useful-life regression? A controlled, multi-seed re-evaluation with a boundary analysis.

## 2. Motivation

Papers that distil RUL models on C-MAPSS report that a small student trained with distillation approaches its teacher, while the same student trained alone is worse. The evidence has six weaknesses.

1. **The student-alone baseline is not tuned, and it is not stable.** KDnet-RUL, CAKD, Reinforced KD and A-DDF do not describe tuning it. For the same 8,949-weight network, three papers by the same group report 15.40, 15.65 and 14.64 on FD001, and 17.03, 15.88 and 16.15 on FD002. Standard output distillation for that pair gains 0.07, 0.21 and 0.82 on FD001. The first author's thesis shows the journal figures are single runs with one seed; with its two further seeds, the newest method is no longer ahead of its predecessor on FD002, FD003 and FD004.
2. **Variance is mostly missing.** Those papers report means of at most five runs, or do not state the run count. Two 2026 papers report seeds (Kurnianingsih et al.; LiteGKD), each for one model family.
3. **Protocol effects are as large as the claimed gains.** Output-only distillation gains range from 0.07 to 1.61 RMSE depending on paper and subset. Normalisation policy alone moves RMSE by 4–7 on FD002/FD004, and fit scope by 0.2–1.1 (Gupta 2026).
4. **The one seed-level comparison with a scratch-trained twin found nothing, where nothing could be found.** Kurnianingsih et al. (2026) compare six distillation variants with an identical student trained alone over five seeds on FD001: no significant gain, and a temperature term that cancels algebraically. Their teacher leads their student by 0.37 RMSE and is worse than a GRU in the same table. Whether the null holds for a pair with a real gap, on the other subsets, or against the published positive results is untested. On FD002–FD004 every paper reports output-level gains (0.2–1.6), largest where its student-alone number is worst.
5. **Linear theory predicts exactly this pattern.** For ridge regression, self-distillation strictly improves a mis-regularised model and gives nothing, to first order, at the optimal penalty. A gain against an untuned baseline is expected whether or not anything is transferred.

6. **Teacher-free procedures in the papers' own tables recover much of the gain, and nobody discusses it.** With no large teacher at all: generation-wise self-distillation takes the KDnet-RUL student from 15.40 to 14.52 on FD001 and born-again training to 15.13; two students teaching each other reach 14.92 from 15.65 in CAKD's table, better than standard distillation from the LSTM on all four subsets; self-distillation from the previous mini-batch reaches 12.51 from 14.37 in MDER's table, better than every single-teacher method there and than the average of the teachers. These are single tables without variance. They make "how much of the benefit needs a larger teacher?" an open, answerable question.

Our own archived experiments point the same way (a 9k student matching larger models without distillation) but used a flawed protocol and are not evidence.

So the literature holds published gains with unstable baselines and single runs, teacher-free rows that rival the teacher-based ones, and a published null obtained where there was no gap. No paper found tests, under one leakage-safe protocol with equal tuning effort and a teacher-free control, whether distillation beats direct training of the small model when there is a gap to close, for which model families, and under what conditions. Fifty-four sources were read in full to establish this; two paywalled RUL-distillation papers on turbofan data (Cao et al. 2024, an online mutual-distillation scheme; Zheng et al. 2025) are known from abstracts only (`literature-review/09-search-method-and-unread-sources.md`).

## 3. Research questions

- **RQ1 (baseline strength).** With equal tuning effort, how large is the accuracy gap between large and small models trained on labels alone, as a function of size, for LSTM/GRU, CNN and Transformer families?
- **RQ2 (distillation effect).** Where a gap exists, how much of it does distillation recover over the tuned student-alone baseline, for output-level, feature-level, relation-level and regression-specific losses?
  - RQ2a: is the effect on the mean larger than seed noise?
  - RQ2b: does distillation reduce seed-to-seed variance even where the mean does not move (as Kurnianingsih et al. report from five seeds), and does a teacher-free arm do the same?
  - RQ2c (v0.4): what share of any gain over the tuned student alone is reached by procedures that use no larger teacher — self-distillation, mutual learning, an ensemble of students, and a label-derived twin of each teacher-using loss?
- **RQ3 (boundary).** How does the effect depend on (a) the number of training units, (b) the teacher/student capacity ratio, (c) label noise around the knee of the piecewise target, and (d) single- versus multi-condition data?
- **RQ4 (alternatives, supporting).** How do a distilled student, a directly trained student, and a pruned or quantised model compare on accuracy and measured cost?

Transformer-to-Transformer distillation is one cell of RQ1–RQ3.

## 4. Hypotheses (fixed before any training)

- **H1.** With a tuned baseline, the student-alone gap to the teacher on FD001 and FD003 is under 1 RMSE for students of about 9k parameters and above.
- **H2.** On FD001 and FD003, no distillation method improves the tuned student-alone mean by more than one seed standard deviation.
- **H3.** On FD002 and FD004, the published output-only gains (0.2–1.6) shrink to within seed noise once the student-alone baseline uses the same leakage-safe per-condition normalisation and tuning budget.
- **H4.** A benefit, if any, appears when training units are scarce relative to capacity, or when the capacity ratio is large on a larger dataset (N-CMAPSS).
- **H5 (replication and extension of Kurnianingsih et al.).** Output matching of a scalar with a squared loss, with or without a temperature, equals training on a blended label and has no effect on a tuned student beyond that of the blend. The identity does not cover gated losses (teacher-bounded, attentive imitation), binned-response distillation or function matching on synthetic inputs; each is tested separately.
- **H6 (variance).** Distillation reduces the seed-to-seed standard deviation of the student without moving its mean, and a same-architecture or ensemble-of-students teacher does so equally. If the second half fails, the large teacher contributes something a teacher-free arm does not.

- **H7 (teacher-free share; v0.4).** On a tuned student, the best teacher-free arm recovers most of the difference between the best teacher-based arm and the student alone. Measured per subset as a ratio with an interval, only where that difference exceeds the equivalence margin.
- **H8 (relational transfer; v0.4).** RUL labels order and space all training windows, so they supply a relational target without a teacher. A teacher's embedding geometry can add to it only where it separates windows of equal RUL, for example by fault mode. Relation-level distillation therefore gains more over its label-derived twin on FD003/FD004 than on FD001/FD002.

Each can fail. If H1–H3 fail, the paper is a positive replication with tighter evidence. If they hold, it is a negative result with a boundary. H2 on FD001 is no longer a new claim: it replicates a published null with a tuned baseline and a pair that has a gap.

## 5. Scope

In scope:
- Data: C-MAPSS FD001–FD004. N-CMAPSS if it fits the compute budget (decided at gate G2).
- Families: LSTM/GRU, 1-D CNN, Transformer encoder. Same-family students at reduced size, plus the published pairs for replication (5-layer LSTM → dilated CNN; 5-layer BiLSTM → 2-layer BiGRU).
- Methods: output matching, FitNet-style features, attention transfer, relational KD, PKT, teacher-bounded loss, attentive imitation, binned-response distillation, function matching. Teacher-free arms (v0.4): born-again training, generation-wise or moving-average self-distillation, previous-mini-batch consistency, mutual learning between two students, an ensemble of students as teacher; and a label-derived twin for each teacher-using loss (list in `plan-of-action.md`, Stage 5 item 3a). Adversarial and reinforcement-learned schemes (KDnet-RUL, CAKD, Reinforced KD) only if time allows.
- Alternatives: direct training, magnitude pruning, INT8 quantisation; a gradient-boosted tree and an MLP as non-distilled reference rows (v0.4).
- Cost: parameter count, exported file size, single-thread CPU latency. A microcontroller or single-board measurement only if a device becomes available.

Out of scope: new architectures or losses; state-of-the-art claims; domain adaptation; censoring; uncertainty quantification; industrial-impact claims.

## 6. Claims discipline

- Architectures are baselines, not contributions.
- One training protocol for every model; every table row is a mean and standard deviation over the same seeds.
- "No effect" is claimed only through a pre-set equivalence margin, not through a non-significant test.
- The test set is used once, after all choices are frozen.
- Nothing known only from an abstract is cited as evidence.

## 7. Constraints

- Compute: Kaggle GPU with a weekly quota.
- No paywalled access.
- Deployment hardware: none confirmed.

## 8. Open items

1. Explicit agreement from all authors that a negative or boundary result is an acceptable headline.
2. Resolved in v0.3: the blocked papers were supplied and read; gate G1 is a final pass. v0.4: Ren 2023 has been read. Still unread: Cao et al. 2024 (IEEE IoT Journal, DOI 10.1109/JIOT.2024.3404112), which an institutional IEEE Xplore login may reach; it is the closest unread paper to H7.
3. Target venue and deadline.
4. Whether any deployment device can be obtained.
