# Decision log — RUL knowledge-distillation study

Append-only. Newest entries at the bottom. An entry is never edited after the day it is written; a changed decision gets a new entry that names the one it supersedes.

Entry types: **D** = decision, **F** = finding, **A** = assumption awaiting confirmation.
Fields: What / Why / How / Status.

---

## 2026-10-05

### D-001 — The earlier attempt is archived, not continued
- **What:** The code and results in `rul-kd\rul-kd` are frozen as "archived work". No number, plot or tuned setting from it will be reported.
- **Why:** Review found the teacher worse than the student, the KD effect inside seed noise, hyperparameters chosen on the test set, GPU-only latency, FLOPs that omit attention, and two result files that do not match their run log.
- **How:** Full read of all source, results, logs and git history; written up in `findings-archived-work.txt`.
- **Status:** Done. Folder rename to "archived work" still pending (must be done outside a Claude session; the session locks the folder).

### D-002 — Keep a dated decision log
- **What:** This file. Every design choice, scope change, gate result and finding is appended with what, why and how.
- **Why:** The archive's choices were undocumented and its results of mixed provenance; requested by Yash.
- **How:** One entry per decision on the day it is made.
- **Status:** Active.

### F-001 — Archive: small models match large ones on C-MAPSS
- **What:** In the archive's student sweep, FD001 test RMSE was flat (12.8–14.1) from 1,657 to 78,785 parameters; teachers of 103k–804k parameters were no better.
- **Why it matters:** Suggests FD001–FD004 are data-limited, not capacity-limited, at these sizes. If so there is no gap for distillation to close.
- **How obtained:** `tradeoff_sweep_all.csv` and pipeline logs; single seed per size, so indicative only.
- **Status:** Unverified hypothesis; to be tested as RQ1 / gate G4.

### F-002 — Archive: no measurable KD effect
- **What:** KD vs no-KD differences were 0.1–0.8 RMSE against seed standard deviations of 0.3–0.9; KD won on two subsets and lost on two.
- **How obtained:** 5 re-split runs per subset (earlier config) and 10-seed runs (final config, no no-KD arm).
- **Status:** Indicative; protocol was flawed. To be tested as RQ2.

### F-003 — Novelty gap #3 of the original proposal is closed
- **What:** Cheng et al. 2025 (A-DDF) includes an experiment distilling a 2-layer Transformer into a pruned Transformer on C-MAPSS.
- **Why it matters:** "First Transformer-to-Transformer KD for RUL" cannot be claimed.
- **How obtained:** Springer full-text page, extracted by an automated summariser; the experiment's section title was quoted. Numbers are in a figure only. Not yet read by a human.
- **Status:** Accepted as true for planning; hand verification queued.

### F-004 — Published KD-for-RUL gains rest on an untuned student-alone baseline
- **What:** KDnet-RUL, CAKD and A-DDF report student-alone FD001 RMSE of 15.40, 15.65 and 15.54 against teachers at 13.17–13.61. None tunes that baseline or reports variance; KDnet-RUL and CAKD disagree on it for the same architecture (FD002: 17.03 vs 15.88).
- **Why it matters:** The archive's 9k student trained alone reached 12.9–13.7. The literature's KD gain may be a weak-baseline effect.
- **How obtained:** KDnet-RUL and CAKD read in full from author PDFs; A-DDF via summariser.
- **Caveat:** Protocols differ (cap 130 vs 125, min-max vs z-score, 9:1 vs 8:2 split), so the numbers are not directly comparable. Hypothesis only.
- **Status:** Becomes hypothesis H1.

### F-005 — Independent support that temperature KD does nothing for regression
- **What:** Kurnianingsih et al. 2026 state that "temperature-scaled knowledge distillation is mathematically inert for regression tasks" and deploy a distilled, INT8 RUL model on an ESP32-S3.
- **Why it matters:** Agrees with the archive's own observation about its loss; also means MCU deployment of a distilled RUL model is not novel.
- **How obtained:** IEEE DataPort description only. Paper not read.
- **Status:** Top of the reading queue.

### D-003 — Reframe the paper as a question, not a pipeline
- **What:** Working title "Does knowledge distillation help remaining-useful-life regression? A controlled, multi-seed re-evaluation with a boundary analysis". Research questions RQ1–RQ4 and hypotheses H1–H4 are in `problem-statement.md`.
- **Why:** F-001 to F-005. A method/pipeline paper has no novelty left and a real chance of a null result; a question-framed study is publishable whichever way the result falls. Example of the intended kind of finding: "KD does not help RUL regression in data-limited regimes, and here is the boundary where it starts to."
- **How:** Contribution is evidence: tuned baselines, 10 seeds, leakage-safe protocol, capacity and data-fraction sweeps, measured hardware.
- **Status:** Provisional; depends on A-001.

### A-001 — A negative or boundary result is acceptable as the main finding
- **What:** Assumed that all authors accept a paper whose headline may be that KD does not help.
- **Why:** Asked on 2026-10-05; not answered directly, but the boundary-result phrasing was adopted in the follow-up request.
- **Status:** Awaiting explicit confirmation.

### D-004 — Transformer-to-Transformer KD is one cell of the study, not the headline
- **What:** LSTM/GRU, CNN and Transformer families are all included; published cross-family pairs are replicated.
- **Why:** F-003 removes the "first" claim; the weak-baseline question (F-004) applies to every family, and replication of the published pairs is what makes a negative result credible.
- **Status:** Active.

### D-005 — Go/no-go gates fixed in advance
- **What:** G1 novelty survives full reading; G2 protocol signed off; G3 harness reproduces a published number and is deterministic; G4 a capacity gap exists (large beats small by more than two seed standard deviations on validation); G5 KD gain exceeds seed noise; G6 hardware measurements repeat within 5%.
- **Why:** The archive kept tuning until something looked good. Gates with written criteria stop that.
- **How:** Defined in `plan-of-action.md`; each gate result will be logged here.
- **Status:** Active. Thresholds are first proposals and can be revised before Phase 2 closes, with a log entry.

### D-006 — Protocol rules adopted from the archive's failures
- **What:** Test set used once; scalers and clustering fitted on training units only; one training function and one recipe for every model; student is the teacher's family at reduced size; at least 10 seeds per table row; target scaled; no dropout before the output layer; efficiency measured on real hardware; results written only by code with config and commit.
- **Why:** Each rule maps to a specific fault in section 3–6 of the findings.
- **Status:** To be formalised in `protocol.md` in Phase 2.

### D-007 — Literature survey: pass 1 scope and honesty rule
- **What:** About 45 sources located by web search; 3 read in full, about 12 via automated extraction, the rest abstract-level or from memory. Each is tagged [F]/[S]/[A]/[M] in `literature-survey.md`. Nothing below [F] may be cited in the paper.
- **Why:** An "exhaustive" survey cannot be completed in one sitting; paywalls blocked several key papers; the archive's matrix had only 5 papers, 2 off-domain.
- **How:** Reading queue of 11 items in survey section 10; forward-citation search still to do.
- **Status:** Pass 1 done; pass 2 is Phase 1 of the plan.

### D-008 — File locations
- **What:** Working documents live in `C:\Users\YASH\OneDrive\Desktop\rul-kd\`: `findings-archived-work.txt`, `decision-log.md`, `problem-statement.md`, `literature-survey.md`, `plan-of-action.md`. New code will go in a new repository, not in the archive.
- **Status:** Active.

### F-006 — Correction to F-004: A-DDF's student-alone FD001 result is 13.94, not 15.54
- **What:** Read from the PDF (Table 2), A-DDF reports teacher 13.48 / 14.43 / 14.38 / 16.22 and student alone 13.94 / 16.02 / 15.54 / 18.02 on FD001–FD004. F-004 quoted 15.54 (FD001) and a teacher at 13.61; the summariser had shifted a row. KDnet-RUL (15.40) and CAKD (15.65) are unchanged.
- **Why it matters:** On FD001 a 20.7k BiGRU trained alone is within 0.46 RMSE of the 115k teacher in the paper's own table. This supports H1 on FD001 and limits the weak-baseline argument for A-DDF to FD002–FD004.
- **How obtained:** Full-text PDF, method section to conclusion, 2026-10-05. Supersedes the A-DDF numbers in F-004 and in pass 1 of the survey.
- **Status:** Verified [F].

### F-007 — Direct competitors found in pass 2
- **What:** (a) Kurnianingsih et al., ETASR 2026: KD + INT8 on ESP32-S3, FD001, 5 seeds; states temperature KD is inert for scalar regression and that KD cuts seed variance 3.5×. (b) LiteGKD, IJCIS 2026: graph KD with 5 seeds, standard deviations, a student-alone arm, Raspberry Pi 4B latency and energy, teacher-quality sweep. (c) Bakhtiyari et al., Machines 2026: pruning and INT8 of 28k–32k RUL models with x86/ARM latency. (d) A-DDF's Transformer-to-pruned-Transformer experiment confirmed by hand (Fig. 14, no numbers).
- **Why it matters:** "No variance reported", "no microcontroller deployment" and "KD inert for regression" are no longer available as novelty claims. F-003 is now verified by hand; F-005 is confirmed as a published paper.
- **How obtained:** OpenAlex forward-citation search on KDnet-RUL (133) and CAKD (47), keyword searches (755 records), arXiv API. (b) and (d) read in full; (a) and (c) abstract only because the publishers' bot checks blocked download.
- **Status:** (a) and (c) must be read in full before Phase 2 closes.

### D-009 — Gate G1 result: provisional pass
- **What:** No screened paper combines an equally tuned student-alone baseline across families, replication of the published teacher–student pairs, a data-fraction / capacity / label-noise boundary analysis, paired tests, and N-CMAPSS. The study goes ahead.
- **Why:** See `literature-survey.md` section 8.
- **Conditions:** Pass becomes final only after Kurnianingsih 2026, the ICT Express review, Qi 2026 (N-CMAPSS) and Bakhtiyari 2026 are read in full. Paywalled papers (Ren 2023, Cao 2024, RESS 2024 and others) cannot be checked beyond their abstracts; this is a stated limitation.
- **Status:** Provisional.

### D-010 — Scope adjustments following G1
- **What:** (1) H4 is reframed as replication and extension of Kurnianingsih's inertness claim, not a new claim. (2) A sub-question is added to RQ2: does KD reduce seed variance when it does not change the mean? (3) RQ4 hardware work is supporting evidence, not a headline contribution.
- **Why:** F-007.
- **Status:** Proposed; needs Yash's agreement before `problem-statement.md` moves to v0.2. Minimal edits marking these as proposed were made to v0.1 the same day.

### D-011 — Literature files reorganised
- **What:** `literature-survey.md` rewritten as v2 (pass 1 and pass 2 merged, errors corrected). New: `literature-matrix.csv` (25 core papers), `literature-pool.csv` (99 screened candidates), `papers/` (8 open-access PDFs). The archive's `Literature_Matrix.xlsx` is left untouched inside the archive and is superseded.
- **Why:** Requested by Yash; pass 1 contained two wrong numbers and an unsourced figure (the "4,081-parameter CNN" on N-CMAPSS, withdrawn).
- **Status:** Done.

### D-012 — Resource constraints recorded
- **What:** Compute is a Kaggle GPU with a weekly quota. No access to paywalled papers. The archive-folder rename is dropped as a task.
- **Why:** Stated by Yash on 2026-10-05.
- **How it affects the plan:** Phase 2 must include a GPU-hour budget before the experiment grid is fixed; runs must be resumable within Kaggle's session limit; only open-access or author-copy papers can reach [F]. Supersedes the pending rename in D-001.
- **Status:** Active. Hardware for RQ4 is still unknown.

### F-008 — Cross-check of the survey and the archive findings
- **What:** Every number quoted from KDnet-RUL, CAKD, A-DDF, LiteGKD, TBiGNet and the Gupta audit was re-read from the source text, and the main archive findings from the committed CSVs and logs. Six errors found (E1–E6 in `verification-record.md`); all other checked numbers match.
- **Most important correction:** output-only KD is near zero on FD001 in four papers (0.07–0.49), but papers report up to 1.07 on FD003 and 1.35–1.61 on FD002/FD004. "KD does nothing" is supported for FD001 only.
- **Also:** TBiGNet's "best of 10 runs" could not be found in its full text; A-DDF states neither its RUL cap nor its run count anywhere; a leakage-safe short-budget LSTM in Gupta's audit scores 15.97 on FD001, well above the published band.
- **How obtained:** `pdftotext` in reading order for tables; recomputed row averages to confirm column alignment; archive files re-read. Nothing executed.
- **Status:** Done. Unchecked items are listed in `verification-record.md` §3.

### D-013 — Problem statement v0.2 adopted
- **What:** `problem-statement.md` rewritten. Applies D-010 (inertness as replication, now H5; variance question, now RQ2b; RQ4 as supporting). Adds H3 and RQ3d: on FD002/FD004 the published output-only gains shrink to seed noise under a tuned, leakage-safe baseline. H1 and H2 are restricted to FD001/FD003.
- **Why:** F-008. The v0.1 hypotheses treated all four subsets alike, which the per-subset numbers do not support. A plan needs a fixed scope, so D-010 is applied instead of left pending.
- **Status:** Active; reversible if Yash or a co-author objects. Supersedes D-003's reference to H1–H4 and the "proposed" status of D-010.

### D-014 — Plan of action v1.0 adopted
- **What:** `plan-of-action.md` rewritten as seven stages with gates G1–G6, a protocol-defaults table with a source for each default, a Kaggle-oriented harness design (manifest of runs, one result file per run, resumable), a priority order inside the distillation stage, and a compute budget of about 3,200 runs / 215 GPU-hours / 7 quota-weeks.
- **Why:** v0.1 predated the survey, the cross-check and the compute constraint.
- **Changed gate:** G3 now requires exact weight counts for the rebuilt KDnet-RUL pair (114,753 and 8,949) and reproduction of that paper's teacher under its own protocol. Reproducing the student-alone number is deliberately not required, because a different value there is a result.
- **Caveat:** the budget rests on two unconfirmed assumptions (30 GPU-hours per week; about 4 minutes per run). Both are replaced by measurements at G3.
- **Status:** Active. Supersedes the gate wording in D-005 for G3.

### D-015 — Document set after cleanup
- **What:** Current: `problem-statement.md` v0.2, `plan-of-action.md` v1.0, `literature-survey.md` v2, `literature-matrix.csv`, `literature-pool.csv`, `verification-record.md`, `findings-archived-work.txt`, `decision-log.md`, `notes-for-selff.md`, `papers/`. The v0.1 texts of the first two were overwritten, not kept. `rul-kd-archived/` was not modified.
- **Status:** Done.

### F-009 — Full-text review of 45 sources: what it established
- **What:** Every source that could be obtained was read in full (or in main text, with the unread parts named) and reviewed in `literature-review/`: 5 on distillation for RUL, 5 on small models and deployment, 6 on protocol and benchmarks, 7 RUL predictors, 8 on distillation for regression (3 methods, 4 theory, 1 data-free), 7 on when distillation works, 4 feature/relation methods, 3 on time series. Conclusions are in `literature-review/00-synthesis.md`.
- **Main findings:**
  1. No source contains an equal-budget student-alone comparison for RUL with paired seeds, a teacher-free control and a boundary analysis.
  2. Output distillation of a scalar with a squared loss is label blending: exact identity; proved for linear models (Pareek 2024; Dang 2026); negative in three regression-KD method papers.
  3. Ridge theory places the boundary at the tuned baseline: strict gain over a mis-regularised model, none to first order at the optimal penalty.
  4. Conditions under which a teacher helped elsewhere: fewer labels for the student than the teacher, teacher queried on unlabeled or synthetic inputs, noisy labels, or a student too small to fit the labels.
  5. A tuned MLP (12.73) and LSTM (13.23) on FD001 under validation selection are at or below the published KD teachers (13.17), in one single-seed outside study.
  6. Seed sd on C-MAPSS is 0.2–0.7 RMSE in the papers that report it.
  7. KDnet-RUL's own same-architecture self-distillation reaches 14.52 on FD001 without the LSTM teacher (student alone 15.40; full method 13.68).
  8. The only teacher with a large, protocol-clean margin is a frozen Chronos-2 with an adapter (about 10–11 RMSE, engine-level validation, 10 seeds); its authors name distillation as future work.
- **Why it matters:** Replaces abstract-level statements in survey v2 with full-text evidence, and gives H3 and H5 a mechanism and tests that can discriminate between explanations.
- **Limits:** appendices of the general-KD and theory papers not read; about 12 paywalled papers at abstract level; 8 open-access items not obtained.
- **Status:** Done for everything obtainable.

### F-010 — TBiGNet best-of-ten confirmed; earlier "not found" withdrawn
- **What:** TBiGNet §4.2 states that each subset is trained 10 times and the best result is kept. F-008 said this could not be found; that was an error of mine (keyword search with the wrong phrasing).
- **Effect:** TBiGNet's 12.53 on FD001 is a best-of-ten figure and cannot be used as a mean. Survey v3 and matrix row L15 corrected; `verification-record.md` E5.
- **Status:** Done.

### D-016 — Structure and honesty rule for the in-depth review
- **What:** One review per source in `literature-review/`, in eight parts (files `01`–`08`, with letter suffixes), each with the same headings: problem, method, protocol, results, critical points, what carries over. The first line of each review states exactly which sections were read. `00-synthesis.md` holds the cross-paper conclusions. `literature-survey.md` (now v3) stays as the map of the field and points to the reviews.
- **Why:** Yash required a full, critical review before any further step; abstract-level entries are not a basis for a protocol. A stated read level per review prevents a partial read being cited as a full one.
- **Status:** Active.

### D-017 — Plan of action v1.1: additions from the review
- **What:** (1) Teacher-free controls (same-architecture self-distillation; ensemble-of-students teacher) are required before any positive claim. (2) New regularisation-sweep diagnostic. (3) New weight diagnostic with α outside [0, 1]. (4) Function matching on synthetic windows becomes a named arm. (5) Data-fraction sweep gets a second, privileged-teacher design. (6) Equal-total-compute rule when the teacher is trained only to distil. (7) Errors reported by RUL band. (8) Capacity sweep designed for an inverted U, with three teacher quality levels. (9) Optional extension cell with a frozen foundation-model teacher.
- **Why:** F-009 items 2–4, 7 and 8. Items (2) and (3) test the regularisation explanation directly; without them a null result is unexplained and a positive result is ambiguous.
- **Cost:** about 680 more runs; total about 3,900 runs, 260 GPU-hours, 8.7 quota-weeks under the same unconfirmed assumptions as D-014.
- **Status:** Active; supersedes the Stage 1 and Stage 5 text of D-014. Hypotheses in `problem-statement.md` v0.2 are unchanged; the synthesis §6.1 records how each stands.

### D-018 — Gate G1 after the full review
- **What:** G1 is a pass on all 45 sources read and remains provisional on two that could not be obtained: Kurnianingsih et al. (ETASR 2026) and the ICT Express review of KD in predictive maintenance.
- **Why not final:** from its abstract the first covers FD001, one family and the temperature-inertness argument; that would support F-009 item 2 and not pre-empt the study, but an abstract is not enough to close a gate.
- **Next:** Yash downloads the two papers; Stage 2 (protocol) proceeds in parallel since nothing in it depends on them.
- **Status:** Open. Supersedes D-009.

### F-011 — The last nine papers: what they established
- **What:** The nine sources that could not be downloaded automatically were supplied by Yash and read (reviews 1.6–1.10, 2.6, 2.7, 3.7; TBiGNet's PDF re-checked). Total reviewed: 53.
- **Findings:**
  1. **Kurnianingsih et al. (ETASR 2026)** compare six regression-appropriate distillation variants with a scratch-trained identical student over five seeds on FD001: student alone 15.78 ± 0.41, best variant 15.61 ± 0.27, all confidence intervals on the gain include zero. Temperature cancels algebraically and numerically. The teacher is at 15.41 ± 0.32 (a gap of 0.37) and a GRU in the same table is at 14.26. Feature distillation lowers the seed sd from 0.41 to 0.12. No validation split is described.
  2. **Reinforced KD (IEEE TAI 2024)** uses the KDnet-RUL/CAKD pair and prints a third student-alone score: 14.64 / 16.15 / 15.34 / 17.38 (against 15.40 / 17.03 / 15.68 / 17.08 and 15.65 / 15.88 / 15.97 / 17.39). Standard KD gains 0.82 on FD001 (0.07 and 0.21 before). Its attention-transfer row is 13.91 / 15.38 / 14.75 / 17.02 against CAKD's 13.48 / 14.43 / 13.23 / 16.03; its PKT row is identical to CAKD's. Runs not stated; validation batches are used in the training reward; twenty teachers are trained for one student.
  3. **Xu's NTU thesis** does not contain KDnet-RUL or CAKD. Its one new C-MAPSS table (three seeds, proposed method only) has a seed-42 row equal to the journal table, so the journal figures are single runs.
  4. **The ICT Express systematic review** (48 studies, 9 on RUL) records no runs, variance or student-alone baselines, judges methods against the teacher, and asks for standardised evaluation as future work. Six of its seven authors are authors of A-DDF. It lists no RUL paper our search missed.
  5. **Bakhtiyari et al.**: single seed, pruning level chosen on the test set, baseline errors of 18–31, the same model scoring up to 2.2 RMSE apart on two machines. Solid part: unstructured pruning and dynamic INT8 both increased CPU latency.
  6. **Qi et al.** (N-CMAPSS): output matching only; no sizes, no student-alone number, no runs.
  7. **Kumar et al.**: not a C-MAPSS paper.
  8. **N-CMAPSS dataset paper**: C-MAPSS's maintainers state that fault onset there "cannot be predicted; only the evolution of the fault can"; N-CMAPSS marks onset with a health-state flag; DS02 has six training and three test units.
- **Status:** Done. Evidence in `literature-review/`, checks in `verification-record.md` §6.

### D-019 — Gate G1 closed: pass, final
- **What:** The study goes ahead. The positioning changes from "nobody has checked" to "a controlled re-evaluation of conflicting published results, with the controls and the boundary analysis neither side ran".
- **Why:** F-011 items 1–4. One paper has published a null in one cell where no other result was possible; the positive results have unstable baselines and single runs; nobody has tested a pair with a gap under seeds and a twin, run a teacher-free control beside a headline, replicated the published pairs, or mapped the boundary.
- **Given up:** claiming the temperature cancellation, the first seed-level twin comparison, or the first microcontroller measurement as ours.
- **Alternatives considered:** (a) stop, on the ground that the null is published — rejected because the published null does not cover any case with a gap and contradicts three papers that are still cited as positive; (b) keep the original framing and cite Kurnianingsih in passing — rejected as misleading to a reviewer who knows that paper; (c) drop FD001 as already done — rejected because FD001 is where the replication of both sides is cheapest and most comparable; (d) pivot to distilling a foundation model — kept as an optional extension, not the main study, because it would abandon the re-evaluation the evidence supports.
- **Residual risk:** Ren 2023, Cao 2024 and Zheng 2025 are unread (paywalled).
- **Status:** Final. Supersedes D-018 and D-009.

### D-020 — Problem statement v0.3
- **What:** Motivation rewritten around F-011 items 1–2; H5 restated as replication and extension; H6 (variance, with a teacher-free comparison) added; RQ2b sharpened; methods list extended with PKT, binned-response distillation, function matching and the teacher-free controls. Research questions and scope unchanged.
- **Why:** The v0.2 motivation cited two baseline numbers and described Kurnianingsih from an abstract.
- **Status:** Active. Supersedes D-013.

### D-021 — Plan of action v1.2
- **What:** Stage 1 closed. Added: replication arm for the three-paper pair under both protocols; variance as a pre-registered outcome with a test on variances; a matched temperature control; pruning-with-fine-tuning as a third arm in the regularisation sweep; two harness tests (no validation-derived quantity in any training loss; equal total epochs between compared arms); deployment arms to use structured pruning and quantisation-aware training, measured on the target.
- **Cost:** about 300 more runs; total about 4,200 runs, 280 GPU-hours, 9.3 quota-weeks, still on the two unconfirmed assumptions of D-014.
- **Status:** Active. Supersedes the Stage 1 and Stage 5 text of D-017.

### D-022 — Working directory after clean-up
- **What:** `literature-review/` now has ten files: the synthesis, one file per part (1–8), and part 9 (search method and unread sources). The twenty-one split review files were merged into eight; `literature-survey.md` was folded into the synthesis and part 9 and deleted; `papers/` was deleted after its eight files were confirmed identical to copies in `past-papers/`; the nine supplied PDFs were renamed to the section-number scheme.
- **Current set:** `problem-statement.md` v0.3, `plan-of-action.md` v1.2, `literature-review/` (10 files), `literature-matrix.csv` (40 rows), `literature-pool.csv` (99 rows), `past-papers/` (53 PDFs + README), `verification-record.md`, `findings-archived-work.txt`, `decision-log.md`, `notes-for-selff.md`, `rul-kd-archived/` (untouched).
- **Not touched:** five non-paper files in `past-papers/` ("Monopoly — Nowhere Else to Go"), which are Yash's.
- **Status:** Done. Supersedes D-015 and the file layout in D-016.

### F-012 — The final in-depth pass: what it established
- **What:** All 54 sources re-read in full and every review rewritten to one template (citation; what was read; aim; method in detail; protocol table; results tables; authors' conclusions; numbered critical assessment; consequences for our study). Ren et al. 2023 added as review 1.11. About 99,500 words in parts 1–8.
- **Findings:**
  1. **Teacher-free arms in the published RUL tables recover much of the gain.** KDnet-RUL: learning-during-teaching alone 14.52 / 15.65 / 15.05 / 17.24 and born-again 15.13 / 15.05 / 14.86 / 16.15, against a student alone at 15.40 / 17.03 / 15.68 / 17.08 and a full method at 13.68 / 14.47 / 12.95 / 15.96. CAKD: mutual learning 14.92 / 15.26 / 14.54 / 16.44, better than standard distillation from the LSTM (15.44 / 15.57 / 14.90 / 16.85). MDER: previous-mini-batch self-distillation 12.51 / 15.73 / 10.95 / 16.59 against a student alone at 14.37 / 16.80 / 11.57 / 17.71, better than every single-teacher method and, on FD001, than the teacher average (13.16); full method 11.65 / 14.21 / 10.17 / 15.10. No paper comments on this.
  2. **The only multi-seed table from the founding group removes the newest method's lead.** Thesis Table 4.5: 13.07 / 13.04 / 12.96 (FD001), 14.22 / 14.16 / 14.37 (FD002), 12.82 / 12.69 / 13.07 (FD003), 15.71 / 15.79 / 16.09 (FD004). CAKD's row in the same table is 13.41 / 14.23 / 12.95 / 15.85.
  3. **The KDnet-RUL teacher is under-specified:** 114,753 weights are reproduced only by a bidirectional five-layer LSTM with a 64 → 32 → 1 regressor (our arithmetic).
  4. **Capacity does not limit small models on C-MAPSS in the evidence available.** THGNN (10,458 parameters, no teacher) 13.15 / 13.84 / 12.61 / 14.65 beats the row with the KDnet-RUL teacher's parameter count (13.54 / 14.04 / 13.01 / 15.53); XGBoost 11.57 / 12.80 / 11.92 / 14.58 and an MLP 12.73 / 13.09 / 12.06 / 14.60 under one tuning budget; a plain LSTM at 12.42 / 14.06 / 12.68 / 14.42 over 30 runs, with attention worth about 1 RMSE and nothing on FD004.
  5. **Per-condition normalisation is worth 4.39 (FD002) and 7.40 (FD004) RMSE** in 90 of 90 matched cells, more than any distillation or architecture effect claimed on those subsets.
  6. **Theory:** same-data distillation in ridge regression helps if and only if the teacher is off its optimal penalty; the optimal mixing weight follows a sign rule and was outside [0, 1] in every real-data case with a gain; a strong teacher provably helps only with many more transfer inputs than labels, single-pass training and no blind spots.
  7. **Every feature- and relation-level method has a teacher-free twin**, and three of the four original papers contain its outline; for regression, labels alone supply a relational target.
  8. **Tables that cannot be taken at face value:** LiteGKD (MAE/RMSE = 0.780 in all forty cells); CAKD (FD004 baseline rows identical to KDnet-RUL's); MDER (settings tuned on test RMSE); the systematic review (four misdescriptions of the RUL papers).
  9. **Two earlier claims withdrawn:** TBiGNet and Zhou et al. as evidence that very small models suffice.
- **Not obtained:** Cao et al. 2024 (IEEE IoT Journal). The file added in its place was Ren et al. 2023.
- **Status:** Done. Evidence in `literature-review/` (synthesis v3), checks in `verification-record.md` §7.

### D-023 — The teacher-free comparison becomes a headline question; H7 and H8 added
- **What:** `problem-statement.md` goes to v0.4. New sub-question RQ2c (what share of any gain is reached without a larger teacher), new hypothesis H7 (the best teacher-free arm recovers most of the teacher-based gain on a tuned student), new hypothesis H8 (relation-level transfer gains more over its label-derived twin on FD003/FD004 than on FD001/FD002). The motivation gains a sixth weakness.
- **Why:** F-012 item 1 and item 7. Until this pass the teacher-free arm was a control that "nobody ran"; it is in fact printed in three papers, uninterpreted, and in one it is the best single-source method. That changes it from a safeguard to a result worth stating in the abstract.
- **Alternatives considered:** (a) keep it as a control only — rejected: the published rows make it the most likely place for a clear, reportable finding, positive or negative; (b) make it the whole paper — rejected: without the tuned twin and the boundary axes, a teacher-free arm matching a teacher-based one could still be two regularisers on an untuned baseline; (c) add the adversarial and reinforcement-learned methods to compare against — still deferred (cost), since their own tables contain the cheap rows that decide the question first.
- **Risk:** Cao et al. 2024 may contain a controlled teacher-free comparison. Its abstract and the review's summary do not suggest one. The paper will say it was not read unless it is obtained.
- **Status:** Active. Supersedes D-020.

### D-024 — Plan of action v1.3
- **What:** (1) Five teacher-free arms on two pairs, all subsets, ten seeds (tier A). (2) A label-derived twin for each of nine teacher-using losses on FD001 and FD003, the two relational twins on all four subsets (tier B). (3) A fixed list of diagnostics logged for every run at no extra training cost. (4) Four boundary axes on FD001/FD002: teacher quality as a continuous moderator, schedule control, transfer-set amount, label-noise dose (tier B). (5) Gate G3 reworded as a band with the cause of any miss recorded, plus a baseline sanity rule; gate G4 labels "no-gap pairs". (6) Protocol rules: both capped and uncapped test RMSE; no refit on training + validation; MSE baseline; batch composition; a statement of what the seed controls and a student-only re-seeding analysis. (7) A gradient-boosted tree, an MLP and a cycle-index control in Stage 4. (8) Three pre-specified analyses: teacher-free share, a planned contrast for the size sweep, a subset contrast for relational arms. (9) Follow-ups recorded as tier C, not costed.
- **Cost:** about 890 more runs; total about 5,100 runs, 340 GPU-hours, 11.3 quota-weeks at the 4-minute figure, which is an upper estimate for small-student runs and still rests on the two unconfirmed assumptions of D-014. Timeline 17 weeks (was 15).
- **Cut order if quota is short:** tier B (transfer-set amounts, noise doses, negatively correlated pool, non-relational twins on FD003), then Stage 5 items 6, 5, 4. Tier A and the seed count last.
- **Alternatives considered:** (a) run every twin on all four subsets — rejected: +360 runs for arms whose prediction differs by subset only for the relational pair; (b) drop the twins and keep only the five teacher-free arms — rejected: the twins are what separate "the teacher's content matters" from "the loss shape regularises", method by method; (c) keep G3 as equality with the published number — rejected after review 3.3, where an honest re-run of a published model was 0.9–2.1 worse.
- **Status:** Active. Supersedes D-021.

### D-025 — Decisions on evaluation recorded during the pass
- **No refit.** Models are evaluated at the validation-selected checkpoint without refitting on training + validation engines. Refitting gains 0.2–1.1 RMSE on FD002/FD004 (review 3.1) but would require refitting teachers too. Every arm is treated alike; absolute numbers are slightly conservative.
- **Both test conventions.** RMSE against capped and against uncapped test labels in every results table.
- **Score is secondary.** The NASA score ranges over 25% across three seeds at near-constant RMSE (review 1.8) and has coefficients of variation of 22–72% (review 2.2). Reported with intervals; no conclusion rests on it.
- **Primary sources only.** No figure in our tables comes from a review or from another paper's comparison row.
- **N-CMAPSS stays optional and last,** with inputs W + X_s, the `hs`-based label, unit-level splits, DS02, and per-flight scoring; six training units cannot carry a boundary analysis.
- **Status:** Active.

### D-026 — Working directory after the final pass
- **Current set:** `problem-statement.md` v0.4, `plan-of-action.md` v1.3, `literature-review/` (10 files; synthesis v3; parts 1–8 rewritten; part 9 updated), `literature-matrix.csv` (40 rows; rows L01, L02, L06, L08, L40 updated), `literature-pool.csv` (99 rows), `past-papers/` (54 PDFs + README), `verification-record.md` (§7 added), `findings-archived-work.txt`, `decision-log.md`, `notes-for-selff.md`, `rul-kd-archived/` (untouched).
- **Removed:** `literature-review/01x-in-depth-rewrite-IN-PROGRESS.md`, after its content was merged into part 1.
- **Noted:** the five non-paper files recorded in D-022 are no longer in `past-papers/`; they were not removed by this work.
- **Status:** Done. Supersedes D-022.

## 2026-10-22

Note on this date block: the capstone decisions of 2026-10-06 (working log N-036 to N-042) were recorded only in `notes-for-selff.md` at the time and never entered here. D-027 to D-030 enter them now, dated today, without changing their content; the working-log entries remain the primary record of that day.

### D-027 — Capstone scope replaces the full study for the deadline (from N-036 to N-038)
- **What:** The work delivered is the capstone "Optimized Transformer-Based RUL Prediction via Knowledge Distillation": one Transformer teacher and four Transformer students (compression levels of 5.6×, 19.8×, 34.6× and 105×), FD001 and FD002 only, reported as RMSE, NASA score, parameters, file size, FLOPs and CPU inference time. Each student is trained alone (tuned with the same effort), with output distillation, with output-plus-attention distillation, and once without a teacher (size B).
- **Why:** Yash's deadline (one week, later 72 hours from 2026-10-21) and the 30 GPU-hour weekly quota rule out plan v1.3 (about 5,100 runs, 340 GPU-hours, 17 weeks). The registered title fixes the model family and the trade-off deliverable. The tuned student-alone column is kept because the literature review found its absence to be the main weakness of published RUL distillation work (F-009, F-012).
- **Alternatives considered:** the LSTM → CNN pair as anchor to published numbers (dropped: outside the title); FD004 instead of FD002 (Yash fixed FD001 and FD002); reporting distilled students only (rejected: cannot show what distillation contributed).
- **Status:** Active. Supersedes D-024 for the capstone; `plan-of-action.md` v1.3 and `problem-statement.md` v0.4 remain the description of the full study and are not edited.

### D-028 — `training-protocol.md` fixes every experimental choice before any run (from N-039, N-040)
- **What:** Protocol v1.0 written 2026-10-06; it is the single source for data handling, models, losses, optimisation, tuning, final runs, test evaluation, cost measures, gates, budget rules and the wording of conclusions, with the expected results written down before any run (§15).
- **Why:** Pre-specification is what makes a negative or null result credible, and it removes the test-set selection the archived work suffered from (D-001).
- **Status:** Active. Changes only through dated rows in its §16.

### D-029 — Wider tuning grid for every model (protocol v1.1; from N-042)
- **What:** Step 1a of tuning is learning rate {1e-3, 3e-4, 1e-4} × dropout {0, 0.1, 0.3} for every model (was 2 × 2); the training error of the kept model with dropout off is recorded for every run.
- **Why:** A CPU check (not a result) showed the 103k teacher over-fitting by epoch 4 at learning rate 1e-3 without dropout, as in the archive. A gentler setting is offered to every model alike, so the teacher gets a fair chance without breaking "one recipe for all".
- **Alternatives considered:** dropout ≥ 0.4 (masked the problem in the archive); teacher-only remedies (break equal treatment); smaller teacher (if the 103k model cannot beat the students after fair tuning, that is itself the finding); teacher ensemble (held for review after tuning).
- **Status:** Active.

### D-030 — Code written fresh, nothing taken from the archive (from N-041)
- **What:** `code/rulkd/` implements the protocol; 16 unit tests (protocol §12) pass. One notebook carries the code to Kaggle.
- **Status:** Done.

### D-031 — Run the protocol on Kaggle under Yash's account, private kernels (N-044)
- **What:** Kernels are pushed with the Kaggle command-line tool (version 2.2.4, account `ashdev07`), private, internet off, T4 GPU, dataset `behrad3d/nasa-cmaps`. Every session is limited to 11 hours of new runs (`--max-hours 11`) under Kaggle's 12-hour limit; later sessions restore earlier results and skip finished runs.
- **Why:** Yash approved on 2026-10-21 ("go ahead for the work"). The local CPU is too slow (about 23 s per teacher epoch).
- **Status:** Active.

### D-032 — Harness additions before any tuning run (N-045)
- **What:** Timing stage, time guard, GPU-side loss summation, notebook builder that writes a kernel folder; fix for an empty `%%writefile` cell. No protocol rule changed; recorded in protocol §16.
- **Status:** Done.

### F-013 — Timing on the Kaggle GPU (N-046)
- **What:** Tesla T4, torch 2.11.0+cu128. Seed-0 runs at learning rate 1e-3, dropout 0, weight decay 1e-4: FD001 teacher validation 14.829 (epoch 4 of 14, 10 s), student D 13.632 (41 of 51, 13 s); FD002 teacher 18.305 (3 of 13, 19 s), student D 15.675 (29 of 39, 25 s). Projected 1.4 GPU-hours for five seeds, at most 4.0 h.
- **Note:** at this one setting the 985-weight student beats the teacher on validation on both subsets. Not a result; tuning decides.
- **Status:** Recorded.

### D-033 — Ten seeds (protocol §13 rule applied)
- **What:** Final runs use seeds 0–9.
- **Why:** The pre-set rule: projected ≤ 12 GPU-hours for five seeds → extend to ten.
- **Status:** Active. Running as kernel `ashdev07/rulkd-grid-1`.

### D-034 — Test evaluation in a separate step after the validation results are checked
- **What:** The grid kernel does not open the test files. Evaluation (§9), cost measurement (§10) and the report (§14) run afterwards, once.
- **Why:** Leaves room to check the sanity gate and the teacher's validation gap before anything sees the test set. Any amendment prompted by validation results is recorded here before the test evaluation, never after.
- **Status:** Active.

### F-014 — Grid complete; on validation the tuned 103k teacher is worse than every student (N-049)
- **What:** 280/280 final runs, ten seeds, all on GPU, sanity gate passed (14.06 / 17.70). Ten-seed validation means: FD001 T 15.67, students 13.98–15.01; FD002 T 18.28, students 15.67–17.34; smaller is better almost monotonically. All 12 teacher tuning trials sit at 14.06–15.12 / 17.70–18.52 with best epochs 3–16, so the gap is not a tuning artifact. Weight decay ≤ 1e-2 had no effect (≤ 0.01 RMSE) at these learning rates and run lengths. Distillation effects on validation are −0.84 to +0.15; where they are clearly negative (FD001, B–D), the teacher-free `self` arm matches them (−0.95 at B).
- **Status:** Recorded. Validation only; no test file opened.

### D-035 — Amendment A (protocol v1.2): ensemble teachers and fewer-engine students, chosen from the literature
- **What:** Two conditions added before any test file is opened: A1, an ensemble of five large teachers (`ET`) and, as its teacher-free counterpart, an ensemble of five students of the student's own size (`ES`); A2, students trained on 25% and 50% of the training engines with the full-data teacher. Full specification in `training-protocol.md` §17, with expected results written before any run (§17.4).
- **Why:** F-014: the tuned teacher is worse than every student on validation, so the main grid can only conclude "nothing to distil", which is what review 1.6 (Kurnianingsih et al.) concluded and what our review criticised as a test with no gap. Yash asked to check how earlier work handled a similar problem and act accordingly. The reviews' answer is that distillation helps when the teacher has something the student lacks: (a) an ensemble — Hinton et al.'s speech result compresses a ten-model ensemble into one member (review 6.5); uniform teacher averaging carries most of the gain in RUL multi-teacher work (reviews 1.7, 1.11); averaging six runs improves C-MAPSS RMSE by 0.1–3.8 (review 3.3); (b) more data than the student — soft targets rescued a model trained on 3% of the data (review 6.5); with matched resources distillation is a low-data technique (review 6.7). Each comes with its matched teacher-free control (reviews 6.2, 6.5; plan v1.3 tier A).
- **Remedies considered and not adopted:**
  - *Early-stopped teacher* (review 6.2) — already the case: the kept teacher is its best-validation epoch (3–5).
  - *Teacher assistant* (review 6.4) — reported on best-of-120 test figures and contradicted under five-seed evaluation (review 6.2).
  - *Function matching with long schedules and mixup* (review 6.3) — its success depended on a teacher pre-trained on outside data; ours has none; long schedules exceed the deadline.
  - *Teacher-bounded and attentive-imitation losses* (reviews 5.1, 5.2) — designed for imperfect teachers, but when the teacher is worse they reduce to label-loss weighting and transfer nothing.
  - *Re-tuning the teacher with a wider grid or a different architecture* — the 12-trial grid already spans a 10× learning-rate range and dropout 0–0.3 with no setting below 14.06 / 17.70; a new architecture would change the capstone's design after seeing results. The weak weight-decay range (F-014) is reported as a limitation instead.
  - *Choosing the best-validating model as teacher regardless of size* (synthesis §5, plan rule) — for the capstone the teacher must be the larger model; the ensembles test teacher quality without breaking that.
- **Safeguards:** decided on validation results only; written before any amendment run; settings frozen, nothing tuned; the single test evaluation waits until every run exists and covers all conditions at once.
- **Cost:** about 1,200 runs, estimated 6–10 GPU-hours of the 27 remaining this week.
- **Status:** Active.

### D-036 — Amendment A launched as kernel `ashdev07/rulkd-amend-1`
- **What:** Code for §17 written and tested (21 unit tests pass; all 438 existing run names unchanged; dry run against the real results: 1,300 runs planned, 100 already done as main-grid runs, 1,200 to run, as §17.3 states). Pushed as a private T4 kernel with `rulkd-grid-1`'s output attached, ten seeds, `--max-hours 11`.
- **Status:** Running.

## 2026-10-23

### F-015 — Amendment A complete; validation results (recorded before any test file is opened)
- **What:** 1,200/1,200 amendment runs, ten seeds, T4 GPU, 7.1 h. Ten-seed validation RMSE, paired by seed (negative = better):
  - *Ensembles help every model:* `ET` − `T` −1.18 (FD001, 10/10 seeds), −0.95 (FD002, 9/10); `ES_m` − `m alone` −0.67 to −1.12 (FD001), −0.47 to −0.75 (FD002), 9–10/10 seeds.
  - *The ensemble teacher is still not better than the small students:* `ET` 14.49 vs D alone 13.98 (FD001); 17.33 vs B/C/D alone 15.67–16.59 (FD002). The best models of the study are the student ensembles: `ES_D` 13.16 (FD001), 15.21 (FD002).
  - *Distilling from ensembles:* FD001 −0.19 to −1.13 (attention arm −0.57 to −1.13); FD002 +0.19 to −0.43. The teacher-free `ES` teacher gives as much as or more than `ET` in 12 of 16 student × arm cells (FD001 5 of 8, FD002 7 of 8).
  - *Fewer engines:* at 25% of the engines the student alone is 3.9–7.3 worse than at 100%; the full-data teacher is 2.1–6.2 better than it; `kd_attn` gains −1.6 to −3.3, `kd_out` −0.34 to −2.58. At 50%: `kd_attn` −0.87 to −3.0, `kd_out` −0.53 to −0.80.
  - *Against §17.4 expectations:* direction right everywhere; magnitudes larger than expected for the data-scarcity loss (+3.9 to +7.3 against +1 to +3) and for distillation gains under scarcity; `ET` vs D on FD001 +0.51 (expected within ±0.5).
- **Caveat:** validation numbers select checkpoints for every arm alike, and α/β were tuned on full-data validation; conclusions rest on the test set.
- **Status:** Recorded. No test file opened. Report: `results/amend_validation_report.txt`; per-run table `results/amend_validation_runs.csv`.

### D-037 — Proceed to the single test evaluation; no further amendment
- **What:** Run `evaluate_test.py` once on all 1,180 rows (main + Amendment A), then `costs.py` on this laptop's CPU, then `report.py`.
- **Why:** Every pre-registered run exists (verification §8.7), the frozen settings check passes, and F-015 raises no reason to change the protocol: the results are interpretable as they stand (ensembles and data scarcity behave as the literature predicts in direction). A further amendment chosen after seeing F-015 would be a forking path.
- **Not done:** a third condition (e.g. ensemble teacher with fewer engines), re-tuning α/β per fraction. Both are listed as future work in the paper.
- **Status:** Active.

### D-038 — Authorship and openness
- **What:** Author list: Yash alone (affiliation to be supplied). Venue: undecided, so the paper stays format-neutral. Code, protocol, logs, per-run results and model weights will be public on Yash's GitHub; reviewed PDFs (copyright), the archived attempt and raw Kaggle downloads stay out (`.gitignore`); C-MAPSS is not redistributed.
- **Why:** Yash's instruction of 2026-10-23. Publishing the logs and protocol is what makes the pre-registration checkable.
- **Status:** Active. Repository not yet created or pushed (needs Yash's GitHub account and their go-ahead for the push).

### D-039 — Reference rows added after the main test evaluation: a gradient-boosted tree and an MLP
- **What:** `code/rulkd/reference.py`. Same data, splits, scaling, windows, labels and ten seeds as the main study. GBT: scikit-learn `HistGradientBoostingRegressor` on 56 window features (per sensor: last value, mean, sd, least-squares slope); boosting rounds (≤ 500) chosen on the validation split. MLP: flattened window (420) → 64 → 64 → 1, ReLU, dropout, 31,169 weights; trained with exactly the Transformer loop's optimiser, batch, warm-up, clipping, epoch cap and early stopping. Tuning on seed 0's validation split, 12 trials each in the shape of protocol §6 (3 × 3 grid — GBT learning rate {0.03, 0.1, 0.3} × leaves {15, 31, 63}; MLP lr {1e-3, 3e-4, 1e-4} × dropout {0, 0.1, 0.3} — then the regulariser at the best cell: GBT L2 {0, 0.1, 1, 10}, MLP weight decay {0, 1e-4, 1e-3, 1e-2}). Test set read once, into a separate file `results/test_metrics_reference.csv`.
- **Why:** plan-of-action v1.3 (Stage 6, item 0) committed to these two rows; the capstone protocol had left them out. After the test evaluation, FD001 RMSE of every Transformer (15.1–17.4) is about 3 above the honest-protocol references in review 3.5 (XGBoost 11.57, MLP 12.73). A reader cannot tell whether that is our pipeline or our models. Running simple models through the identical pipeline separates the two.
- **Safeguards and honesty:** added after the main test results were seen, and said so in the paper; these rows enter no distillation comparison and change no verdict; frozen settings are written before any final run; one test read. A smoke test on seed 0 (training and validation only) already showed the MLP at 12.36 and the GBT at 12.93 validation RMSE against the tuned teacher's 14.06 — recorded here before the full run.
- **Status:** Active.

### F-016 — Test results (one evaluation, 2026-10-23 00:04 IST; `results/test_metrics.csv`, SHA-256 7745c87c…)
Ten seeds, paired; negative = better; intervals are 95% bootstrap over seeds. Full tables: `results/table1-3.csv`.
- **Size:** smaller is not worse. FD001 test RMSE T 17.01 ± 1.15, A 16.39, B 17.44, C 16.28, D 15.90 ± 0.65; FD002 T 17.55 ± 0.74, A 16.33, B 15.98, C 15.57, D 14.31 ± 0.61. The teacher leads only student B on FD001 (by 0.43 < B's sd). **Main-grid verdicts are "nothing to distil" in all 18 cells**, as pre-registered wording requires. Inside that: `kd_out` changes nothing (all 8 intervals include 0); `kd_attn` improves FD001 B −1.21 [−1.67, −0.71] (9/10 seeds) and D −0.43 [−0.76, −0.08], FD002 B −0.37 and C −0.39 (intervals exclude 0), and worsens FD002 D +0.37 [+0.06, +0.69]; `self` (B) −0.38 (n.s.) and −0.61 [−1.21, −0.07].
- **A1, ensembles:** `ET` − `T` −1.39 [−1.90, −0.82] (FD001), −0.86 [−1.34, −0.43] (FD002). `ET` vs D alone: −0.28 [−0.79, +0.18] on FD001, +2.38 worse on FD002. The best model of the study is the five-student ensemble `ES_D`: 14.82 ± 0.32 (FD001), 13.77 ± 0.34 (FD002), with 4,925 weights and 1.6 ms. Verdict "helps" from `ET`: FD001 B only (`kd_out` −0.46, `kd_attn` −1.10). From the teacher-free `ES`: FD001 B `kd_attn`, D `kd_out` −0.34 [−0.45, −0.22] (10/10) and `kd_attn` −0.77; FD002 A `kd_attn` −0.52, B `kd_out` −0.32, B `kd_attn` −0.55.
- **A2, fewer engines:** at 25% the students alone lose 3.1–8.8 RMSE (FD001 +5.3 to +8.8, e.g. B 17.44 → 25.57; FD002 +3.1 to +4.5). Attention distillation from the full-data teacher recovers 1.47–4.18 (verdict "helps" in 7 of 8 cells; the eighth, FD002 D, is "nothing to distil" by the gap rule although the effect is −2.18 [−3.06, −1.37]); output distillation 0.18–2.97 ("helps" in 5 of 8). At 50%: attention −0.68 to −2.23, output −0.35 to −0.73; on FD002 at 50% the teacher leads no student by more than its sd (leads −1.29 to +0.14), so all eight FD002 verdicts are "nothing to distil", though every interval excludes 0.
- **Costs** (`results/costs.json`, interleaved timing on an i5-11400H, 1 thread): T 103,489 weights / 0.405 MB / 6.64 MFLOPs / 1.00 ms; D 985 / 0.009 MB / 0.066 MFLOPs / 0.32 ms — 105× fewer weights and 100× fewer FLOPs buy only 3.2× in latency; ensembles cost five members in sequence (ET 5.55 ms).
- **Exploratory (not pre-registered; plan v1.3 listed teacher quality as a moderator):** across all 40 cells per family, effect vs teacher lead r = −0.85 (`kd_attn`), −0.51 (`kd_out`); on full data only −0.62 / −0.80 (24 cells). Where the teacher is not better (14 cells), `kd_attn` still averages −0.30 (7 intervals below 0), `kd_out` −0.09 (4). `kd_attn` lowers the seed sd in 20 of 24 student cells (main + A2).
- **Against the predictions (§15, §17.4):** see N-058.
- **Status:** Recorded.

### F-017 — Reference rows (GBT, MLP): test results
- **What:** `python -m rulkd.reference` finished 2026-10-23 (restart after a memory stop, N-059). Frozen settings (`results/reference/frozen.json`): GBT lr 0.03, 15 leaves, L2 0.1 (both subsets); MLP lr 1e-3, dropout 0.1, weight decay 1e-3 (FD001) / 1e-4 (FD002). 40 test rows in `results/test_metrics_reference.csv`, SHA-256 `fccdf51601f33cdac70a8665c087b58764a72542ef75e8e29e695c3507968c3f`; tables 1–3 regenerated byte-identical, `table4.csv` added.
- **Results (test RMSE, mean ± sd, ten seeds):** FD001 GBT **12.47 ± 0.33**, MLP 14.25 ± 0.60; FD002 GBT 14.03 ± 0.30, MLP 14.84 ± 0.48. NASA score: FD001 243 / 394; FD002 941 / 1,126.
- **Paired against the Transformers (reference − Transformer; 10,000 bootstrap resamples, rng seed 0; computed from the two result files, test data not read again):**
  - FD001: GBT − T −4.54 [−5.31, −3.76]; GBT − D −3.44 [−3.83, −2.99]; GBT − ES_D −2.35 [−2.55, −2.17]; GBT − best distilled Transformer (D `kd_attn` from ES) −2.66 [−3.09, −2.25]; all 10/10 seeds. MLP − D −1.65 [−2.25, −0.92]; MLP − ES_D −0.56 [−0.95, −0.14].
  - FD002: GBT − T −3.52 [−4.03, −3.04]; GBT − D −0.27 [−0.63, +0.06] (tie); GBT − ES_D **+0.26 [+0.03, +0.52]** (the five-D ensemble is slightly better); MLP − D +0.53 [+0.05, +0.99]; MLP − ES_D +1.07.
- **Observation:** on FD001 the gap appears on the test set, not on validation: validation RMSE GBT 13.36 vs D 13.98, test 12.47 vs 15.90. Every FD001 Transformer is worse on test than on validation, by +1.3 (T) to +2.4 (B); the MLP by +0.8; the GBT is better on test (−0.9). On FD002 all models are better on test than on validation. Cause not tested; recorded as an observation only.
- **Also:** the GBT boosting-round cap (500) was reached in at least one FD001 seed (median best round 340), so the tree is if anything under-fitted; it would not get worse with a higher cap.
- **Consequence:** no distillation verdict changes (D-039). The paper must state plainly that on FD001 a 56-feature boosted tree beats every Transformer in the study by more than 2 RMSE, and that on FD002 the best small Transformers tie it.
- **Status:** Recorded.

### D-040 — Paper holds only completed, decided work; reference rows out of the draft until their role is decided; "why a Transformer" opened as a required question
- **What:** Yash (2026-10-23): the study is not a Transformer-versus-tree comparison; nothing goes into the paper before the work behind it is complete; if trees and an MLP are kept, the paper needs a clear, tested reason why anyone would use a Transformer for this problem. Done: every reference-row addition of 2026-10-23 removed from `paper/draft.md` (Table 1 rows, §4.2 paragraphs, abstract and contribution mentions, Discussion and Limitations sentences); one bracketed marker left in §4.2 pointing here. The reference results stay in `results/` and F-017 unchanged; nothing deleted.
- **On "the baseline was supposed to be an LSTM":** the records say the LSTM/GRU and CNN families and the LSTM → CNN replication pair belong to the full study (plan v1.3, problem statement v0.4, D-004). For the capstone, N-038 and D-027 (2026-10-06) fixed the models to Transformers only, after the registered title, and dropped the LSTM → CNN anchor as "outside the title"; the baseline of the capstone is each Transformer student trained alone with equal tuning. No LSTM was trained in the capstone runs.
- **Why the question matters (evidence already in the records, not new claims):** under one tuning budget and an honest protocol, review 3.5 orders models tree < MLP < LSTM < Transformer < TCN on three of four subsets (single seed, 30 trials); review 1.3 (A-DDF) has a Transformer teacher 1.7–3.8 worse than its own LSTM teacher; F-017 has a tree beating every Transformer of ours on FD001 and tying the smallest on FD002. No source we have read in full shows a Transformer ahead of a tuned simple model on C-MAPSS under an honest protocol.
- **Status:** Open. The reason to use a Transformer must come from a test or from a fully read source, not from argument. Options put to Yash 2026-10-23 02:35 IST; nothing run yet.

### D-041 — "Why a Transformer" is answered by a pre-registered test; Transformer-only paper is the backup
- **What:** Yash chose (2026-10-23, answer to the options in D-040): run a pre-registered comparison of model families under the study's pipeline (tuned Transformer, LSTM, tree, MLP; ten seeds), with the condition under which a Transformer could win taken from fully read sources, and report whatever comes out. Backup route if the test cannot be completed: a Transformer-only paper, which must still give a solid, logically argued reason for using a Transformer on this problem — argued from sources read in full or from our measurements, not asserted.
- **Order of work:** (1) audit of the draft for unsupported claims, listed to Yash before any change; (2) protocol section written and dated in `training-protocol.md` before any run of the comparison; (3) code, tests and a local smoke run; (4) Kaggle runs; (5) one test read.
- **Status:** Active.

### D-042 — Amendment B drafted (`training-protocol.md` §18, DRAFT): model-family comparison
- **What:** §18 drafted, not in force. Question 1: under our pipeline and §7's budget, is the best Transformer more accurate than the best non-Transformer? Question 2: do the two conditions where fully read sources measured an attention advantage — attention across sensors (reviews 4.1, 4.5) and longer windows (review 4.1's motivation; 4.1/4.5 window choices made on test data) — change the answer? New: sensor-attention Transformer (`ST`, `SA`, `SD`; same parameter count as `T`, `A`, `D` at window 30), LSTM at matched sizes (`LL` 99,353, `LM` 18,301, `LS` 1,051), window 60 for `A`, `D`, `SA`, `SD`, `LM`, `LS`, MLP, GBT. 504 GPU runs + 88 CPU runs. Family representatives chosen on validation only; the primary comparison and both conditions use the ±0.3 / interval rule of §14; predictions in §18.5 with their sources.
- **Disclosed in the section:** the window-30 Transformers, MLP and GBT test results are already known (F-016, F-017); only the new configurations are blind.
- **Not included, and why:** the whole-history foundation model of review 4.7 (needs a ~10⁸-weight pretrained model and full-history inputs); a CNN/TCN family (review 3.5 places TCN last; budget); every size at window 60 (budget; cut list in §18.6).
- **Status:** Approved by Yash 2026-10-23; §18 in force (§16 row of that date).

### F-018 — Left-padding tells the model the engine's age whenever the window reaches before cycle 1
- **What:** under §2.6, a window ending at cycle t < W is left-padded with W − t copies of the engine's first row. No two consecutive raw rows are identical in either subset (0 of 20,531 FD001 pairs; 0 of 53,499 FD002), so the padded rows identify t exactly. Share of training/validation windows with t < W: 5.3% at W = 30, 21.4% (FD001) / 21.3% (FD002) at W = 60. Test engines shorter than 60 cycles: 12 of 100 (FD001), 38 of 259 (FD002); shorter than 30: 0 and 6.
- **Consequence:** for every model in the study, a small share of inputs at W = 30 carry the age; at W = 60 four times as many do. Age is known in service, so this is not leakage, but a window-60 gain mixes a longer view of the trend with knowing the age. It also applies to the window-30 results already reported (main grid, A1, A2, references), at 5.3% of windows; this is stated, not tested.
- **Response:** §18.4 item 6 (padding control) added before any §18 GPU result and before any §18 test read (§16 row of 2026-10-23); written after the window-60 MLP/GBT seed-0 tuning values were seen (FD001 GBT 9.67, MLP 9.52 on validation).
- **Status:** Recorded.

### F-019 — Amendment B (§18) results: the primary comparison favours the tree on both subsets
- **Source:** `results/test_metrics_families.csv` (single §18 test read, 2026-10-23 15:51 IST), `families_table.csv`, `families_tests.csv`, `families_report.txt`, `families_padding_validation.csv`. Intervals: `report.bootstrap_ci` (paired over 10 seeds); verdicts by the ±0.3 / interval rule.
- **Representatives (chosen on validation, §18.4 item 1), test RMSE mean ± sd:** FD001 — time Transformer `D`@60 14.20 ± 0.89; sensor Transformer `SA`@60 13.23 ± 0.40; LSTM `LM`@60 14.46 ± 0.65; MLP@60 13.60 ± 0.57; GBT@60 12.59 ± 0.45. FD002 — `D`@60 13.80 ± 0.80; `SD`@60 12.19 ± 0.42; `LM`@60 12.93 ± 0.60; MLP@60 12.80 ± 0.26; GBT@60 11.83 ± 0.22. Every family's representative is at window 60.
- **Primary (item 2):** FD001 `SA`@60 − GBT@60 = +0.64 [+0.19, +1.08], Transformer better in 2 of 10 seeds; FD002 `SD`@60 − GBT@60 = +0.36 [+0.12, +0.65], 2 of 10. Verdict on both: "a non-Transformer model is the more accurate choice". §18.5 expected this for FD001; it had no expectation for FD002.
- **C1, sensor minus time attention, same size and window:** all 10 comparisons favour sensor attention (FD001 −1.07 to −3.12; FD002 −0.57 to −3.53); 7–10 of 10 seeds each. §18.5 expected −0.3 to −0.8 on FD002 at window 30: `SD`−`D` −0.57 is inside, `SA`−`A` −2.39 is outside (larger).
- **C2, window 60 minus 30, all test engines:** "window 60 is more accurate" for 11 of 16 configuration × subset cells; no detectable difference for FD001 `SA`, `LM`, `LS`, GBT and FD002 `D`. FD002 Transformers: `A` −2.21, `D` −0.50, `SA` −1.56, `SD` −1.54 (§18.5 expected 0 to −1.0; `D` inside, the others outside).
- **C2, difference of differences against the matched LSTM:** Transformer gains more from window 60 for `A` vs `LM` (FD001 −2.25, FD002 −0.95) and `D` vs `LS` on FD001 (−1.31); no detectable difference for `D` vs `LS` on FD002 and for both sensor Transformers on both subsets.
- **Padding control (item 6):** on validation windows ending at cycle ≥ 60 (no padding at either length), window 60 is more accurate for all 8 configurations on both subsets except FD001 `LS` (−0.62 [−1.20, +0.11]); mean gains there are −0.62 (FD001 `LS`) and −1.79 to −3.37 otherwise, and in all 16 configuration × subset cells larger than the same model's gain on all validation windows (−0.55 to −3.12). On test engines with ≥ 60 cycles (n = 88 FD001, 221 FD002), the verdicts equal the all-engine C2 verdicts for `SA`, `SD`, `LM`, `LS` on both subsets.
- **§18.5 row "best LSTM minus best time Transformer, window 30":** FD001 `LM` − `D` = −1.62 (inside −0.5 to −2); FD002 `LM` − `D` = −0.12 (outside; no tested difference was pre-registered for this row).
- **Observed, not tested (no §18.4 item covers it):** on both subsets the sensor-Transformer representative has a lower mean test RMSE than the LSTM and MLP representatives. On FD001 the validation choice `SA`@60 has a higher test mean (13.23) than `SD`@60 (12.34); the protocol's choice stands.
- **Checks:** `verification-record.md` §8.11–8.12.
- **Status:** Recorded. The consequence for the paper (D-041) is Yash's decision.

### F-020 — §18 inference cost (§18.4 item 4)
- **Source:** `results/costs_families.json`, `results/costs_families_log.txt`; Intel Core i5-11400H laptop, Windows 11, 1 thread, batch of one window, 21 interleaved rounds of 1,000 timed calls; medians with IQR.
- **Representatives (ms per window):** GBT@60 5.02 (FD001) / 3.97 (FD002); `SA`@60 0.73; `SD`@60 0.35; `LM`@60 0.40; MLP@60 0.09; `D`@60 0.51. Window-30 GBT: 6.49 / 5.47.
- **Scope of the GBT number:** measured as our code serves it — `reference.features` (numpy) plus scikit-learn `predict` on a model truncated at its best round (asserted equal to the evaluated prediction) — for the seed-0 model of each subset only. Not separated into feature and tree time; no other implementation tried.
- **Size measures differ by family:** networks report weights and analytic FLOPs; the GBT's `params` column in `families_table.csv` is its tree-node count (median over seeds), not comparable to weights, and it has no FLOP figure.
- **Status:** Recorded.

### D-043 — Direction after Amendment B; author; references; repository
- **What:** Yash approved (2026-10-23, after N-072) the direction: keep the registered title "Optimized Transformer-Based RUL Prediction via Knowledge Distillation" and answer the proposal's question with the measured results — (1) size: tuned small students match or beat the tuned teacher, so compression needs no distillation at full data (F-016); (2) architecture: attention across sensors is more accurate than across time and its FLOPs grow far less with window length (F-019, F-020); (3) distillation helps when the teacher has seen more data than the student (F-015/F-016, Amendment A); (4) the tree is the most accurate model under this pipeline and is stated plainly (F-017, F-019). The proposal's premises are kept as motivation from the literature and set against the measurements.
- **Author:** Yash alone for now; may change later (D-038 stands until then).
- **References:** only the study's own sources, read in full; the proposal's list [2]–[10] is not used for now.
- **Repository:** replace the content of `github.com/ashdev-7/rul-kd` with this study. Done as a new commit on top of the existing `master` (the old commit stays in history; no force-push). Excluded: copyrighted PDFs, the archived attempt, raw Kaggle downloads, C-MAPSS data. `.gitattributes` `* -text` so files are stored byte-for-byte and recorded SHA-256 values stay valid on any platform. Licence: not committed until Yash approves one.
- **Alternatives and why not:** Transformer-only paper (would leave out measured results); new experiments before the deadline (needs a new amendment and GPU time); force-push an orphan history (destroys the old commit for no gain).
- **Status:** Approved.

### D-044 — The paper does not argue "why a Transformer" for now; pace slowed
- **What:** Yash (2026-10-23): the paper need not specify why a Transformer is used, for now. This narrows D-041 and point (2) of D-043: the §18 results stay recorded (F-019, F-020) but no "why a Transformer" argument is written into the paper until Yash decides otherwise. No paper work starts until Yash has reviewed what was done (requested: models, the reason for each, results).
- **Also flagged for correction (not yet changed):** F-017's sentence "the tree is if anything under-fitted; it would not get worse with a higher cap" is an untested claim; only "the 500-round cap was reached in at least one FD001 seed" is measured.
- **Status:** Approved by Yash.

### D-045 — Option 1: establish a teacher that beats its students before anything else; no deadline pressure
- **What:** Yash (2026-10-23): the project's founding premise — a teacher more accurate than its students, and distilled students that keep most of that accuracy at a fraction of the cost — was never established (F-016: the tuned 103k teacher is worse than every student; N-074: it over-fits after epoch 3–4). Work now goes to establishing that premise properly, then re-running the core design (teacher → distilled students vs the same students alone). Completing by the deadline is not a goal if it means flawed work. No paper work, no new amendments run, until a written plan is approved.
- **Evidence gathered before planning (sources read in full):** the archived attempt had the same failure (`findings-archived-work.txt` items 1, 3: teacher worse than student on every subset, validation rising after epoch 4–17); in the RUL-distillation papers where the teacher beats the student by a margin, the student alone was untuned or a weaker architecture (synthesis §1 items 1, 8; reviews 1.1, 1.3), and the one study with a tuned matched student and seeds had a 0.37 gap (1.6); bigger teachers are not better teachers (6.2); within each Transformer family we measured, the smallest model is the most accurate (F-016, F-019). The one protocol-clean model in the reviews with a large lead over small models is a frozen pretrained Chronos-2 encoder with a ~73k-weight adapter, 9.97 / 11.16 on FD001 / FD002 over ten seeds, whose authors name distillation as future work (review 4.7; listed there as our first follow-up experiment on 2026-10-06 and not taken up when the teacher failed).
- **Status:** Approved by Yash (option 1); plan to be drafted for approval.

### D-046 — Route A (Amendment C, §19) approved; Route B not taken for now
- **What:** Yash approved §19 as drafted. Route B (frozen Chronos-2 teacher) is not taken now because it "still has variables that we might only discover on the fly" (no released code to reproduce review 4.7, unmeasured embedding cost, the age confound, unresolved pretraining-data question; N-075).
- **Order:** code and unit tests for §19.7 → results shown to Yash → Kaggle run (190 runs, validation only) → decision rule §19.5 applied as written.
- **Status:** Approved.

### D-047 — Correction to F-017 (flagged in D-044)
- **What:** F-017's sentence "so the tree is if anything under-fitted; it would not get worse with a higher cap" is withdrawn: it was never tested. What stands is the measurement only: the GBT's 500-round cap was reached in at least one FD001 seed (median best round 340). Whether a higher cap changes the tree's error is unknown. F-017 itself is left as written (append-only log); this entry supersedes that sentence.
- **Why:** no untested claims in the records (memory rule; Yash, "dont guess anythign at all").
- **Status:** Done 2026-10-24 IST on Yash's "do the needful" after the item was listed as waiting for their OK.

### F-021 — Amendment C (§19) result: the teacher is not established on either subset (validation only)
- **Run:** kernel `ashdev07/rulkd-teacher-1` v1, pushed 2026-10-24 03:25 IST, COMPLETE by 11:09; 80 unit tests passed on the T4 (incl. the 4 GPU-only); 190 runs in 170.9 min; checks in verification record §8.15. No test file opened.
- **§19.5 decision (seeds 1–5, validation RMSE):**

| Subset | T mean (sd) | S* mean (sd) | margin needed | T lead over S* | T better than S* | Verdict |
|---|---|---|---|---|---|---|
| FD001 | 13.872 (0.890) | A 13.508 (0.644) | 0.644 | −0.364 | 1 of 5 | not established |
| FD002 | 15.249 (0.430) | D 14.706 (0.475) | 0.475 | −0.543 | 0 of 5 | not established |

- **Every student size (T lead; seeds T better; §14 "nothing to distil"):** FD001 D +0.541 (3/5, applies), A −0.364 (1/5, applies), B +0.923 (3/5, applies), C −0.332 (2/5, applies); FD002 D −0.543 (0/5, applies), A −0.257 (1/5, applies), B +0.150 (3/5, applies), C +0.374 (4/5, does not apply: lead 0.374 > C's sd 0.227).
- **Gain from the wider search vs the §7 settings (same seeds 1–5):** T −2.141 / −2.729 (FD001 / FD002), A −1.441 / −1.812, B −0.622 / −0.670, C −1.158 / −0.646, D +0.279 (worse) / −0.412. The teacher gained the most; T's deficit to the best student shrank from −1.879 to −0.364 (FD001; §7 best student D) and from −2.860 to −0.543 (FD002; §7 best D).
- **Chosen settings:** in `results/configs_frozen_teacher.json` (SHA-256 file alongside). T: FD001 lr 1e-3, dropout 0.1, wd 1, noise 0.2; FD002 lr 1e-3, dropout 0.3, wd 1, noise 0.2. Weight decay 1 was chosen for 6 of 10 cells and noise for 9 of 10 (FD002 C has none).
- **Curves (seeds 1–5):** T best epoch FD001 {7, 15, 46, 106, 5}, FD002 {13, 26, 35, 28, 20} (§7: epoch 3–4, N-074); validation at the last epoch above the best by 1.59 / 0.74 on average. D best epoch FD001 {92, 158, 119, 128, 127}, FD002 {89, 35, 31, 102, 54}. Clean-input training RMSE: T 10.18 / 14.95, best student 11.88 (A) / 14.51 (D).
- **§19.6 expectations checked:** FD002 not established — as expected; FD001 not established — as expected ("more likely no"); "students gain ≤ 0.5 for C, D" — wrong for C on both subsets (1.16, 0.65) and for D on FD001 (D got 0.28 worse); right for D on FD002 (0.41).
- **What follows (§19.5, as written):** "Not established → Route A's answer is no, reported as such; the choice of Route B (D-045) is Yash's decision."
- **Not tested here:** test accuracy; whether any other teacher kind (Route B) would lead; why the wider search helped the teacher most (no cause is claimed).

### D-048 — Amendment D (§20) drafted: extend the §19 search past its edges, choose on three seeds
- **What:** Yash asked to "begin" the follow-up suggested after N-078. Drafted `training-protocol.md` §20 (DRAFT, not in force): from each model's §19 setting, one pass over noise → weight decay → learning rate → dropout, extending only the settings at an edge of the §19 range, along fixed ladders (noise to 0.8, wd to 10, lr to 5e-3 or down to 3e-5, dropout to 0.7 or down to 0), accepting a step only if the seeds 0–2 mean improves; settings frozen and hashed; confirmation on seeds 6–10 (and the §19 setting on seeds 6–10 for every model that changed); §19.5 rule unchanged. At most 280 runs, ≤ 14.7 GPU-hours if all ran 200 epochs.
- **Why:** §19's verdict holds only for its searched range: every chosen setting sits on an edge, and `T`'s error was still falling at the noise edge (N-078); one-seed selection was noisy.
- **Alternatives considered:** re-run the whole §19 grid on three seeds (280 more runs before any extension; rejected as cost without addressing the edges); a full grid over the extended ladders (thousands of runs; rejected); Route B (left to Yash, §19.5).
- **Status:** DRAFT for Yash's approval; no code written, nothing run.

### D-049 — §20 approved; run it through to the result without further stops
- **What:** Yash (2026-10-24, after the §20 draft): "bud do anything just get this shit done, others might have also had this overfitting problem, how tf we are so lost". Taken as approval of §20 as drafted (protocol v1.5) and as the go-ahead to build, check, push and analyse without waiting for another sign-off. Checks are kept (code review, unit tests, CPU rehearsal, independent re-derivation) because a wrong verdict would cost more than the time.
- **On "others had this problem":** from sources already read in full — in the RUL distillation papers where the teacher clearly beats the student, the student alone was untuned or a weaker architecture (synthesis §1 items 1, 8; reviews 1.1, 1.3); the one study with a tuned matched student and seeds found a 0.37 gap (1.6); review 1.3's Transformer teacher was 1.7–3.8 worse than its LSTM teacher. No new claim.
- **Status:** Approved.

### F-022 — Amendment D (§20) result: the teacher is still not established on either subset (validation only)
- **Run:** `ashdev07/rulkd-extend-1` v1 (Tesla T4), "done: 203 new runs in 170.1 min" = 41 ladder steps × 3 seeds (123 runs, bound 180) + 80 confirmation runs on seeds 6–10 (6 of 10 models changed). No run hit the 200-epoch cap. Checks: verification §8.17.
- **Chosen settings (seeds 0–2 mean, start → chosen):** FD001 `T` lr 1e-3→3e-3, noise 0.2→0.5 (13.471→12.367); `A` noise 0.3, dropout 0.0 (12.840→12.161, dropout at ladder end); `B` wd 3 (14.674→14.363); `C` lr 2e-3 (12.982→12.726); `D` unchanged. FD002 `T` lr 2e-3, noise 0.3 (15.407→15.380); `B` lr 5e-3, noise 0.5, dropout 0.0 (15.714→15.053, lr and dropout at ladder ends); `D`, `A`, `C` unchanged.
- **§19.5 on seeds 6–10:**

| Subset | `T` mean (sd) | `S*` | `S*` mean (sd) | Margin | `T` lead | `T` wins | Verdict |
|---|---|---|---|---|---|---|---|
| FD001 | 13.405 (0.458) | `A` | 13.486 (0.622) | 0.622 | +0.081 | 3/5 | not established |
| FD002 | 16.343 (0.646) | `B` | 15.922 (0.381) | 0.381 | −0.420 | 1/5 | not established |

- **Per student, seeds 6–10 (`T` lead, wins):** FD001 `D` +0.613 4/5, `A` +0.081 3/5, `B` +2.535 5/5, `C` +0.656 5/5. FD002 `D` −0.224 2/5, `A` +0.139 4/5, `B` −0.420 1/5, `C` +0.378 5/5.
- **Extension gain measured on seeds 6–10 (new − §19 setting):** FD001 `T` −0.240, `A` −0.142, `B` +1.510 (one seed 19.59, stopped at epoch 40), `C` +0.412; FD002 `T` −0.304, `B` −0.601. On seeds 0–2 the same changes had gained −1.104, −0.679, −0.311, −0.256, −0.027, −0.661. Two of six changes chosen on seeds 0–2 were worse on seeds 6–10. Observation only; no cause tested.
- **Seeds 6–10 vs 0–2:** on FD002 every model's seeds 6–10 mean is 0.87–1.26 higher than its seeds 0–2 mean (splits are redrawn per seed). Observation only.
- **§20.6 expectations:** FD001 uncertain → not established (closest result so far: first positive lead over `S*`, 0.081 against a 0.622 margin); FD002 "uncertain, more likely no" → no; `T`'s noise extension accepted on FD001 (0.3, 0.5) and FD002 (0.3) — as expected.
- **Status:** Recorded. Next step not decided; for Yash (§19.5 outcomes: Route B, or other).
### D-050 — Amendment E (§21): age control before any Chronos-2 work; approved
- **What:** Yash (2026-10-24), quoting my recommendation: "Before any Chronos-2 work, run one cheap check with no foundation model: train our tuned students on their own, with and without the engine's cycle number as an extra input. That takes a few GPU-hours. go forward with this". Written as §21 (protocol v1.6) before any code or run; carried through without further stops (memory: autonomy on approved work), all checks kept.
- **Choices made in writing §21 (mine, recorded so they can be challenged):** students only (as asked), at their §20 settings without re-tuning; seeds 6–10 so the without-age runs already exist; cycle number z-scored with training-split statistics; no noise on that channel; decision margin and win count as §19.5.
- **Alternatives not taken:** full-history input (changes the model, not a control); re-tuning with age (40 → hundreds of runs); adding `T` (not asked; cheap, can follow).
- **Status:** Approved.
### F-023 — Amendment E (§21) result: the cycle number materially helps the best student on both subsets (outcome E1; validation only)
- **Run:** `ashdev07/rulkd-age-1` v1 (Tesla T4), "99 passed", "done: 40 new runs in 31.3 min"; no run hit the 200-epoch cap. Checks: verification §8.19.
- **§21.4 on seeds 6–10 (without → with the cycle number; Δ = improvement):**

| Subset | Student | Without (sd) | With (sd) | Δ | Margin | Wins with | Materially helps |
|---|---|---|---|---|---|---|---|
| FD001 | `D` | 14.018 (0.786) | 14.293 (1.475) | −0.275 | 0.786 | 2/5 | no |
| FD001 | **`A` = `S*`** | 13.486 (0.622) | 12.440 (0.539) | +1.046 | 0.622 | 5/5 | **yes** |
| FD001 | `B` | 15.939 (2.156) | 15.872 (3.719) | +0.067 | 2.156 | 4/5 | no |
| FD001 | `C` | 14.061 (0.575) | 13.174 (1.302) | +0.887 | 0.575 | 3/5 | no |
| FD002 | `D` | 16.119 (0.593) | 15.001 (0.574) | +1.118 | 0.593 | 5/5 | yes |
| FD002 | `A` | 16.481 (0.634) | 15.136 (0.579) | +1.345 | 0.634 | 5/5 | yes |
| FD002 | **`B` = `S*`** | 15.922 (0.381) | 15.004 (0.673) | +0.919 | 0.381 | 5/5 | **yes** |
| FD002 | `C` | 16.720 (0.785) | 15.794 (0.971) | +0.926 | 0.785 | 5/5 | yes |

- **Outcome (§21.4): E1 on FD001 and FD002.** The engine's age is information our windowed students lack. Per §21.4, Route B must compare any full-history teacher with students given the cycle number, and such a teacher counts as established only if it beats them by the §19.5 margin.
- **For information (not a decision; §21.4):** the age-given students against the §20 `T` (which has no cycle number): FD001 `A` with age 12.440 vs `T` 13.405 (`T` wins 0/5); FD002 every age-given student is better than `T` by 0.55–1.34 (`T` wins 0–1/5). Not a like-for-like teacher comparison: `T` was not given the cycle number.
- **§21.5 expectations:** both "uncertain" → E1 on both.
- **Not tested:** whether age helps `T`; other encodings of age; re-tuning with age; test accuracy; anything about Chronos-2.
- **Status:** Recorded. Next step for Yash.
### D-051 — Amendment F (§22): give the teacher the cycle number too; approved
- **What:** after reporting F-023 I proposed: "The cheapest informative follow-up is to rerun the teacher with the age input too, about 10 runs and well under an hour ... Want me to draft that as the next amendment?" Yash (2026-10-24): "okay continue". Written as §22 (protocol v1.7) before any code or run; carried through without further stops (memory: autonomy on approved work), all checks kept.
- **Choices made in writing §22 (mine, recorded so they can be challenged):** `T` at its §20 setting without re-tuning (as the students in §21); seeds 6–10 so the students' age runs already exist; `S*` chosen among the age-given students (like for like), which on the §21 numbers is `A` on FD001 and `D` on FD002 (15.001 vs `B` 15.004); rule computed by the unchanged §19.5 code.
- **Alternatives not taken:** re-tuning `T` with age (hundreds of runs, and the students were not re-tuned either); comparing with the §21 `S*` chosen without age (not like for like).
- **Status:** Approved.
### F-024 — Amendment F (§22) result: with the cycle number on both sides, the teacher is still not established on either subset (outcome F2; validation only)
- **Run:** `ashdev07/rulkd-tage-1` v1 (Tesla T4), "103 passed", "restored 873 result files", "done: 10 new runs in 10.8 min"; no run hit the 200-epoch cap. Checks: verification §8.21.
- **§22.4 (the §19.5 rule on the age arm), seeds 6–10:**

| Subset | `T` with age (sd) | `S*` with age (sd) | Lead of `T` | Margin | `T` wins | Outcome |
|---|---|---|---|---|---|---|
| FD001 | 12.925 (0.543) | `A` 12.440 (0.539) | −0.485 | 0.539 | 2/5 | **F2, not established** |
| FD002 | 15.270 (0.946) | `D` 15.001 (0.574) | −0.269 | 0.574 | 2/5 | **F2, not established** |

- **`T`'s lead over every age-given student:** FD001 `D` +1.368 (5/5), `A` −0.485 (2/5), `B` +2.947 (4/5), `C` +0.249 (2/5); FD002 `D` −0.269 (2/5), `A` −0.134 (2/5), `B` −0.266 (2/5), `C` +0.524 (5/5). The §14 label "nothing to distil" applies to every student on both subsets (lead not above the student's sd).
- **For information, `T`'s gain from the cycle number (§21.4 quantities):** FD001 13.405 → 12.925, Δ +0.479, margin 0.458, 5/5 (materially helps); FD002 16.343 → 15.270, Δ +1.073, margin 0.646, 5/5 (materially helps). The age input helps the teacher too, by about as much as or less than the best students.
- **Meaning, within what was tested:** giving both sides the engine's age does not produce a teacher better than its best student; Route A's answer (F-021, F-022) stands with the age input. Not tested: re-tuning with age, other encodings of age, full history, test accuracy (§22.7).
### D-052 — Amendment G (§23): the §19–§22 chain on FD003; approved
- **What:** after F-024 I offered three options (accept the result; Route B; a harder subset such as FD003/FD004) and leaned to the first, possibly with the third as a check of generality. Yash (2026-10-25): "yes, lets go for fd003 - make sure this has no loose ends at all". Written as §23 (protocol v1.8) before any code or run; carried through without further stops (memory: autonomy on approved work), all checks kept.
- **Choices made in writing §23 (mine, recorded so they can be challenged):** the whole chain, not one stage — search (§19), extension (§20), age arm for every model (§21/§22) — so FD003 gets every test FD001/FD002 got; same seeds (0, 1–5, 0–2, 6–10) and rules; same 14 sensors although `s10` varies on FD003 (correlation −0.50 with the label): adding it would change the inputs, not test generality, and both sides get the same inputs; the age arm at the step-2 settings, not re-tuned (as §21/§22).
- **Alternatives not taken:** FD004 now (Yash named FD003); adding `s10` (listed in §23.8 as a follow-up); a separate test-set evaluation (the test set stays closed).
- **Status:** Approved.
### F-025 — Amendment G (§23) result on FD003: without the cycle number the teacher is not established (G2); with it on both sides it is (H1) (validation only)
- **Run:** `ashdev07/rulkd-fd003-1` v1 (Tesla T4), "109 passed", "restored 0 result files", "done: 233 new runs in 139.9 min"; 2 of 233 runs reached the 200-epoch cap, both seed-0 search trials at learning rate 1e-4 (`B` dropout 0.5: 13.949, best epoch 198; `D` dropout 0.1: 11.509, best epoch 183), neither chosen; no confirmation or age run reached it. Checks: verification §8.23.
- **§23.4 decisions:**

| Rule | `T` (sd) | `S*` (sd) | Lead of `T` | Margin | `T` wins | Outcome |
|---|---|---|---|---|---|---|
| §19.5 on seeds 1–5, step-1 settings (information) | 12.806 (0.951) | `D` 12.581 (0.823) | −0.224 | 0.823 | 2/5 | not established |
| **Primary:** §19.5 on seeds 6–10, step-2 settings | 11.482 (0.594) | `A` 11.342 (0.528) | −0.139 | 0.528 | 2/5 | **G2, not established** |
| **With age on both sides:** §19.5 on the age arm | 9.530 (0.390) | `D` 10.256 (0.515) | **+0.726** | 0.515 | **5/5** | **H1, established** |

- **`T`'s lead over every student:** without age (step 2) `D` −0.050 (2/5), `A` −0.139 (2/5), `B` +0.674 (4/5), `C` +1.129 (5/5); with age `D` +0.726 (5/5), `A` +0.819 (5/5), `B` +1.471 (5/5), `C` +2.347 (5/5).
- **Gain from the cycle number (§21.4 quantities, seeds 6–10):** `T` 11.482 → 9.530, Δ +1.951, margin 0.594, 5/5 (materially helps); `D` Δ +1.175 (5/5, materially); `A` Δ +0.993 (4/5, materially; `S*`, so outcome E1); `B` Δ +1.155 (5/5, materially); `C` Δ +0.733 (4/5, below its margin 0.858). On FD003 the age input helped `T` more than any student; on FD001/FD002 it did not (F-024). Why is not tested.
- **Settings (step 1 → step 2):** `T` lr 1e-3→2e-3, dropout 0.1→0.0, wd 1, noise 0.2; `D` lr 1e-3→5e-3, dropout 0.1, wd 0.1, noise 0.2; `A` lr 1e-3→2e-3, dropout 0.1→0.0, wd 1, no noise; `B` lr 1e-3→5e-3, dropout 0.5, wd 0.1, noise 0.1; `C` dropout 0.1→0.0, lr 1e-3, wd 1, noise 0.1. 21 ladder steps. **Ended at a ladder end:** `T`, `A`, `C` at dropout 0.0 (the floor); **`D` and `B` at learning rate 5e-3, the top of the §20 ladder**, so their learning-rate optimum is not bracketed.
- **Sanity check:** every step-2 and age run is below half of the constant predictor on every seed (worst 13.602 against 41.2–42.6).
- **Meaning, within what was tested:** on FD003 validation, with the cycle number given to every model, a teacher better than its best student by the §19.5 margin exists, the first in this study; by §23.4, distillation on FD003 becomes possible and any distillation run is a new section approved by Yash. Without the cycle number the FD001/FD002 result holds on FD003.
- **Limits of this result (recorded, not tested):** (1) the age arm uses the settings tuned without age, for the teacher and the students alike (§23.8); (2) the best age-given student `D` ended at the top of the learning-rate ladder, so a further-tuned `D` might narrow the 0.726 lead; (3) one set of five seeds; (4) validation only, the test set stays closed; (5) the same 14 sensors (`s10` not added).
### D-053 — Amendment H (§24): continue the learning-rate ladder for the FD003 students that ended at its top; approved
- **What:** after F-025 I recommended settling F-025's limit 2 (`D` and `B` at learning rate 5e-3, the top of the §20 ladder) before any distillation work, with going straight to a distillation section as the alternative. Yash (2026-10-25): "continue". Written as §24 (protocol v1.9) before any code or run.
- **Choices made in writing §24 (mine, recorded so they can be challenged):** selection in the age arm, because H1 is about that arm; the teacher left out, which makes the check conservative against H1; scope by a rule read from the frozen file (learning rate at the ladder top), not by naming models; continuation 1e-2, 2e-2, 3e-2, 5e-2; other settings fixed; the §20.4 acceptance rule unchanged.
- **Alternatives not taken:** re-tuning every setting of every model with the cycle number (larger, and it changes the teacher too; listed in §24.6); continuing the ladder in the arm without age and re-running both arms (does not judge the setting in the arm H1 is about); going straight to distillation (would rest on an unbracketed comparison).
- **Status:** Approved.
### F-026 — Amendment H (§24) result: with the learning rate of `D` and `B` bracketed, the teacher is no longer established on FD003 with the cycle number (I2; validation only)
- **Run:** `ashdev07/rulkd-fd003lr-1` v1 (Tesla T4), "115 passed", "restored 474 result files", "done: 31 new runs in 13.3 min"; no run reached the 200-epoch cap; none diverged. Checks: verification §8.25.
- **Ladder (seeds 0–2 with the cycle number):** `D` 5e-3 10.928 → 1e-2 10.912 (accepted) → 2e-2 10.697 (accepted) → 3e-2 10.864 (refused); `B` 5e-3 11.645 → 1e-2 11.596 (accepted) → 2e-2 11.754 (refused). Both learning rates are now bracketed (neither at the end of the continuation).
- **Seeds 6–10 with the cycle number at the new settings:** `D` 10.256 (sd 0.515) → **10.066 (sd 0.787)**; `B` 11.001 → 10.828.
- **§24.3 decision:** `T` 9.530 (0.390) against `S*` = `D` 10.066 (0.787): lead **0.536**, margin max(0.3, 0.787) = **0.787**, `T` wins **4/5** → **I2, not established**. Both parts of the margin moved: the lead fell from 0.726 to 0.536 and `D`'s sd rose from 0.515 to 0.787.
- **`T`'s lead over every student:** `D` +0.536 (4/5), `A` +0.819 (5/5), `B` +1.298 (5/5), `C` +2.347 (5/5). `T` has the lowest mean of all five models; by the §19.5 rule its lead over `D` is not large enough to count as established.
- **Meaning, within what was tested:** F-025's H1 does not survive the check fixed in §24 before the run: once the best age-given student's learning rate is bracketed, the teacher is not better than it by the §19.5 margin. Across §19–§24 and three subsets, no comparison under its pre-set rule has established a teacher better than its best student. Still not tested: re-tuning every setting of every model with the cycle number (§24.6), more seeds, test accuracy.
### D-054 — Amendment I (§25): distillation for students with fewer engines, with data and size controls; approved
- **What:** Yash (2026-10-25): "why dont we double down on this thing then, that student needs less data here"; deadline 72 hours, "we can go full - just make sure this has no assumptions, errors etc". Written as §25 (protocol v2.0) before any code or run.
- **Choices made in writing §25 (mine, recorded so they can be challenged):** the student alone re-tuned at every fraction with more trials than any distillation arm (the F-004 trap); α, β tuned equally for every teacher (so the controls are not handicapped); reused full-data teachers and students (no re-runs); seeds 0 / 6–10 and the §21.4-style rule (5 seeds, as §20–§24) rather than 10 seeds (compute and the 72-hour deadline); fractions 0.1 / 0.25 / 0.5; scaling statistics from the full split for every arm (as §17), stated as untested.
- **Alternatives not taken:** 10 confirmation seeds (about double the compute); two students only; self-distillation at f; tuning beyond the §19 grid at each fraction; recomputing scaling from the f engines (changes the teacher's inputs).
- **Status:** Approved.
### F-027 — Amendment I (§25) validation result: distillation from the full-data teacher helps students trained on fewer engines; the help comes from the teacher's extra engines, not its size (validation only; recorded before the §25.6 test read)
- **Runs:** kernels `ashdev07/rulkd-fewer-fd001` / `-fd002` / `-fd003` v1 (Tesla T4; "124 passed" in each; "restored 1370 result files" in each): "done: 948 new runs in 297.2 / 572.1 / 243.8 min"; 2,844 runs, all on the GPU, budget 200 / 20, none diverged. Checks: verification §8.27.
- **Q1, summary statement (§25.5; 12 cells per fraction = 3 subsets × 4 students; zero "hurts" anywhere in the 216 effect cells):**

| Fraction | `kd_out` from `T_full`: helps | `kd_attn` from `T_full`: helps | Statement |
|---|---|---|---|
| 0.10 | 5 / 12 | **8 / 12** | written for `kd_attn` only |
| 0.25 | **11 / 12** | **11 / 12** | written for both |
| 0.50 | **7 / 12** | **7 / 12** | written for both |

  By subset (primary arms, helps of 8): FD001 2 / 8 / 5; FD002 8 / 8 / 4; FD003 3 / 6 / 5 at 0.10 / 0.25 / 0.50.
- **Size of the effect (primary arms, mean Δ over 12 cells, RMSE cycles):** `kd_attn` 3.39 / 3.29 / 1.19; `kd_out` 2.45 / 3.07 / 1.03 at 0.10 / 0.25 / 0.50 (smallest cell Δ 0.18–1.00).
- **Q4, share of the data gap recovered (median over cells with a gap ≥ m):** `kd_attn` 0.38 / 0.78 / 0.82; `kd_out` 0.14 / 0.86 / 0.71 (12 / 12 / 9 cells with a gap). Mean students-alone RMSE, 0.10 / 0.25 / 0.50 / full data: FD001 23.19 / 17.90 / 15.78 / 14.38; FD002 22.53 / 18.56 / 17.33 / 16.31; FD003 24.70 / 18.41 / 13.66 / 11.89.
- **Q2, data control (`T_full` vs `T_f`, same loss, 12 cells each):** `T_full` better in 4 / 9 / 8 (`kd_attn`) and 4 / 9 / 4 (`kd_out`) cells at 0.10 / 0.25 / 0.50; the fraction teacher better in **0** cells. Distillation from `T_f` helps in 0 / 1–2 / 1 of 12 cells. **The help comes from the teacher having seen more engines.**
- **Q3, size control (`T_full` vs `S_full`, same loss):** no detectable difference in 10–12 of 12 cells at every fraction and type; `T_full` better in at most 1 cell, `S_full` better in at most 2. Distillation from `S_full` helps in 6–9 of 12 cells. **A teacher of the student's own size trained on all engines does about as well as the 103k teacher.**
- **Padding (F-018):** on validation windows ending at cycle ≥ 30, the primary verdicts agree in 69 of 72 cells (46 helps in both); the re-scored weights reproduce every stored validation RMSE within 1e-3 (asserted).
- **Runs at the 200-epoch cap:** 175 (89 seed-0 selection trials at lr 1e-4 / 3e-4; 86 confirmation runs, of which 82 distillation arms and 4 `alone`). A capped run keeps its best epoch, so more epochs could only have lowered its RMSE: the cap can only have understated the distillation arms (and 4 alone runs).
- **Meaning, within what was tested:** on C-MAPSS validation, when a student is trained on 10–50% of the engines, distilling from a teacher trained on all engines makes it more accurate, recovering a large part of the accuracy lost (median 71–86% at 25–50%); a teacher trained on the same few engines gives no such help, and a teacher as small as the student gives about the same help as the large one. What transfers is knowledge of engines the student never saw, not capacity. Not yet: test accuracy (§25.6, next); scaling statistics from the fraction alone, more seeds, the cycle number (§25.9).
### F-028 — Amendment I (§25.6) test result, read once: distillation from the full-data teacher helps students with fewer engines on the test set too (`results/fewer_test_*`)
- **Read:** `python -m rulkd.fewer_test --out ../results --confirm-validation-recorded`, 2026-10-26, after F-027 was recorded; 1,380 runs scored (last window of every test engine, `data.prepare_test` of each run's seed), none missing. A first call with `python -P -m` stopped before importing anything (module not found; no test file opened, nothing written).
- **Q1 summary on test (12 cells per fraction; zero "hurts" for every `T_full` and `S_full` arm):**

| Fraction | `kd_out` from `T_full`: helps | `kd_attn` from `T_full`: helps | Statement |
|---|---|---|---|
| 0.10 | 5 / 12 | **7 / 12** | written for `kd_attn` |
| 0.25 | **11 / 12** | **11 / 12** | written for both |
| 0.50 | 6 / 12 | **8 / 12** | written for `kd_attn` (`kd_out` one cell short) |

- **Effect and gap recovered on test (primary arms):** mean Δ `kd_attn` 3.17 / 3.75 / 1.06, `kd_out` 2.30 / 3.28 / 0.68; median share recovered `kd_attn` 0.41 / 0.76 / 0.56, `kd_out` 0.18 / 0.78 / 0.36 at 0.10 / 0.25 / 0.50.
- **Mean test RMSE over the four students (alone → `kd_attn` from `T_full`; full-data alone):** FD001 24.39 → 22.11, 20.62 → 16.59, 18.22 → 16.83 (full data 16.13); FD002 20.62 → 15.85, 16.64 → 15.01, 15.51 → 14.75 (14.41); FD003 26.73 → 24.27, 21.89 → 16.30, 15.89 → 14.86 (14.36).
- **Q2 on test:** `T_full` better than `T_f` in 6 / 11 / 8 (`kd_attn`) and 4 / 10 / 5 (`kd_out`) of 12 cells; `T_f` better in 0. Distillation from `T_f` helps in 0–2 cells per fraction and hurts in 2 (FD002 `C`, 0.10, both losses).
- **Q3 on test:** no detectable difference between `T_full` and `S_full` in 8–12 of 12 cells; `T_full` better in at most 2, `S_full` better in at most 2.
- **Checks:** every test verdict recomputed from `fewer_test_runs.csv` without `rulkd`: 0 mismatches in 216 (verification §8.28).
- **Meaning:** the validation result (F-027) holds on the test set with the same pattern: the full-data teacher's knowledge of engines the student never saw is what helps; a same-fraction teacher does not help; teacher size does not matter. Limits as F-027 (§25.9).
### D-055 — External-style review, A3 poster, and corrections to the public records (2026-12-03/04)
- **What:** (1) A referee-style review of the whole study: `review-2026-12-03.md`, three rounds; round 3 is a line-by-line read of the code behind every reported number. (2) The capstone poster, rebuilt in the team's own format (`poster/old_poster.png`), sized for A3 printing, with every figure generated from `results/` by `poster/make_poster_figures.py` and every number in its text checked by `poster/check_poster_numbers.py`. (3) Public records corrected: `README.md` rewritten for §19–§25 and FD003; `paper/draft.md` marked as superseded; `results-26-10-2026.md` changed from "never made a student worse" to "never rated hurts", naming the one cell whose mean was worse (FD001, 10 %, `C`, `kd_attn`: 24.61 → 24.81, inside the margin).
- **Why:** Yash asked for a review at the level of a strong venue and for a poster with no false or untested statement, for a national-level panel and A3 printing.
- **Main review findings (no coding bug found):**
  - 25 of the 26 student-alone settings chosen by the §25 search sit at a grid edge; 12 have weight decay and noise both at their maximum. The baseline at each fraction is therefore not bracketed. Untested.
  - Students trained on fewer engines still tune and early-stop on 20 / 52 / 20 labelled validation engines.
  - Validation and test score different mixes: 33–45 % of validation windows sit at the 125 cap, against 11–22 % of test engines.
  - `T_f` is often no more accurate than its students, so the data control does not isolate "more engines" from "a better teacher".
- **Poster decisions:**
  - The team's format was kept.
  - Three of the four Outcomes charts were kept, as the team asked; the controls chart was dropped and its result stated in the text.
  - Removed as false or untested: "teacher-free controls", "NASA score", "the tree beat every Transformer" (`SD` at window 60 scored 12.34 on FD001), "Transformers are too large for edge processors", and "an LSTM beat the best Transformer" (`SD` at window 30 scored 12.78 on FD001).
- **Status:** Done. The checks are in the verification record (§8.29).
### D-056 — Poster wording aligned with the code; live demo script for the project video (2026-12-04)
- **What:**
  - (1) The poster's evaluation bullet now states the rule as `fewer.effect` implements it: a cell helps if the mean RMSE drops by at least max(0.3, sd of the student alone) and the distilled student is better on at least 4 of 5 seeds. The earlier wording ("drops ≥ max(0.3, sd) on ≥ 4 of 5 seeds") read as a large drop on every seed.
  - (2) "so KD adds little" became "so there is little left for KD to add". The full-data distillation effect was measured only in the first experiment, with earlier settings; with the final settings it is an inference from the teacher not being better.
  - (3) `demo/demo.py`: loads the stored FD001 seed-6 runs (teacher T, student D, and student D at 25 % alone and with attention KD from the full-data teacher), predicts on all 100 test engines, and times one CPU prediction. Every RMSE it prints equals `fewer_test_runs.csv` (13.71, 16.22, 23.09, 15.63).
- **Why:** Yash asked that the video plan be coherent with the actual code, outputs, objectives and poster. The demo makes the guideline's "live demo of the working product" something that runs on the real saved models.
- **Status:** Done.
### D-057 — Project demonstration video built (2026-12-04)
- **What:** `video/RUL-KD-demo-video.mp4`: 7 min 22 s, 1920 × 1080, in the guideline's eight sections, each inside its time limit.
  - The narration (`video/narration.py`) is spoken by the Windows Zira voice.
  - The slides are drawn by `video/build_video.py` from verified content and the poster figures.
  - The live demo section replays a real, paced run of `demo/demo.py --pause …` and `poster/check_poster_numbers.py`, captured line by line with timestamps (`video/capture_demo.py`). Every RMSE shown equals the stored result.
  - Live CPU timings vary with machine load (1.09–1.63 ms for T, 0.32–0.47 ms for D across runs), so the narration states the stable ratio ("about three times faster") instead of absolute times.
- **Not done / pending:** photos of four team members (initials placeholders; rebuild once the files are in `video/photos/`). Photos and video outputs are git-ignored.
- **Status:** Done, pending photos.
### D-058 — Video audited against results and redesigned (2026-12-04)
- **What:** Yash asked for exact coherence with results, methodology and problem statement, and a more professional look. The narration was audited line by line, and four statements were corrected:
  1. The proposal's problem statement (cut size and inference time, keep accuracy, for resource-constrained use) is now stated in section 2.
  2. The workflow no longer says cost is measured on the test engines; cost comes from `costs.py`.
  3. Results no longer say "across five seeds" for size and speed, which are model properties.
  4. The checker claim is narrowed to "every number in our poster's text".
- **Design:** white slides, one navy accent, grey hierarchy, one message headline per slide, crossfades, and the same bullet style everywhere.
- **Charts:** re-drawn by `video/make_video_figures.py`. Every plotted value is recomputed from `results/` and asserted equal to `poster/poster_numbers.json` (the script stops on any mismatch). Cost ratios checked against `costs.json`: 105.06× weights, 100.27× FLOPs, 3.16× CPU (stated as 3.2×).
- **Result:** 7.71 min, all eight sections inside the guideline limits.
- **Status:** Done, pending four team photos.
### D-059 — Video narration re-voiced with ElevenLabs "Abhi" (Indian English) (2026-12-05)
- **What:** narration replaced by an Indian-English voice, as the team asked: ElevenLabs "Abhi - Natural, Clear and Intelligent", Multilingual v2, speed 1.0, stability 50%, similarity 75%, style 0, speaker boost on.
- **How:**
  - The text is `video/narration_elevenlabs.py`: the same audited claims as D-058, worded for natural speech. Section 7 was shortened by four words, with no claim changed.
  - Free ElevenLabs accounts cannot use library voices through the API (HTTP 402, `paid_plan_required`). Yash therefore generated the 18 clips on the website from a copy-button sheet (`video/make_clip_sheet.py`), and `video/import_clips.py` imports them, trimming silence to 0.10 s.
- **Checks:**
  - Clip order and lengths were checked against the text; the overall pace is 2.32 words per second.
  - A local speech-to-text pass (faster-whisper small.en, in a scratch environment) found every clip complete, apart from digit/word formatting and five doubtful spots.
  - Yash listened to those five and confirmed them correct; the larger-model re-check was stopped by Claude Code for low system memory and not re-run.
  - The live demo was re-captured with pauses matched to the new clips: every RMSE equals the stored result; T 0.75 ms vs D 0.23 ms on that run.
- **Result:** 8.01 min. Sections 9.4 / 83.4 / 52.3 / 105.3 / 34.2 / 92.0 / 59.7 / 44.3 s, all within limits. Section 7 gaps cut to 0.3 s each to stay under 60 s.
- **Status:** Done, pending four team photos. The Windows-voice clips are kept in `video/build/audio_zira`.
### D-060 — Research paper written for IJPHM, existing results only (2026-12-05)
- **What:** Yash chose IJPHM as the first target, with no new experiments. `paper/main.tex` is a full IJPHM paper (10 pages, layout per the IJPHM Word template, since the LaTeX template link on phmsociety.org returns 404).
  - **Story:** compression is nearly free on full data; distillation helps students with fewer engines; data and size controls say why.
  - **Superseded:** `paper/draft.md`.
- **New analysis (no training, no new test choices):** `paper/analysis.py`.
  - Re-predicts all 1,380 §25 test runs from the saved weights and asserts the stored test RMSE.
  - Adds, per fraction and arm, the pooled paired effect with a two-level bootstrap interval (seeds within subset × test engines within subset, 2,000 resamples), a mixed model (bootstrap primary; some fits warned of non-convergence) and a sign count.
  - Adds error by true-RUL bin. Attention KD from `T_full`: +3.17 [2.19, 4.31], +3.75 [2.73, 4.77], +1.06 [0.64, 1.54]; `T_f` intervals include 0 at every fraction.
- **Numbers:** tables and figures are generated by `paper/make_paper_assets.py` from `results/`. `paper/check_paper_numbers.py` traces every decimal in the prose (89; problems: none).
- **Review items addressed in the text, without compute:** M1, M4 wording, M7, M9, M12 framing, N1, N5. M2, M3, M5, M6, M8, M10 and M11 are stated as limitations.
- **Open (Yash):** authors and their order, corresponding e-mail, acknowledgements, licence for the repository.
- **Also:** TinyTeX packages installed from the TeX Live 2025 frozen archive (`tlmgr update --self` within 2025), since TinyTeX 2025 cannot install from the 2026 repository.
- **Status:** Draft complete, pending author details.


### D-061 — Paper authors (2026-12-05)
- **What:** author list set in `paper/main.tex`: Yash Tyagi, Prakul Bajaj, Divyansh Sharma, Navya Sharma, Maurya, and Manisha Malik (mentor, last author). Licence footnote: "Yash Tyagi et al." Mentor removed from the acknowledgement since she is an author.
- **Why:** Yash's instruction; the mentor goes last by the usual convention for a supervising author.
- **Still open:** corresponding e-mail, repository licence.
- **Check:** `paper/check_paper_numbers.py` problems: none; pdflatex 0 errors, 0 overfull boxes, 10 pages.


### D-062 — Paper details complete; MIT licence published (2026-12-05)
- **What:** fifth author's full name Maurya Kandhari; corresponding e-mail Yash's; repository licence MIT. `LICENSE` (MIT, present locally but git-ignored since D-043) is un-ignored and its copyright line now names all six authors; README Licence section updated; paper states the code is MIT-licensed.
- **Why:** Yash's instruction (2026-12-05).
- **Check:** no TODO markers left in `paper/main.tex`; number check problems: none; pdflatex 0 errors, 0 overfull, 10 pages; first page viewed.
- **Status:** paper ready for IJPHM submission; not committed.


### D-063 — Final presentation cross-checked and corrected (2026-12-05)
- **What:** every value and chart in `Final_Presentation.pptx.pdf` (19 slides) checked against `results/` and the code. Corrected copy: `Final_Presentation_corrected.pdf`, made by `verification-scripts/fix_final_presentation_2026_12_05.py` (text patched on slides 11, 14, 15 only).
- **Wrong and fixed:** slide 14 "smallest student matched the teacher" (FD001 D 15.86 vs T 14.52; now numbers per subset); "GBT more accurate than the tested Transformers" (false on FD001: SD@60 12.34 < GBT@60 12.59; now limited to time-attention models); "ensemble most accurate Transformer configuration" (only among main-grid window-30 time-attention models); slide 15 heading had no KD_out (5/11/6) and the key insight had no control numbers (T_f 1/0/2, S_full 9/12/7); slide 11 graphs are the main grid (teacher 17.01 on FD001, before the widened search) and now say so.
- **Correct as shown:** cost figure and 105x/100x/3.2x (costs.json), Figure 17 (families_table.csv, window 60), Figure 21 and the 7/11/8, hurts 0 table (fewer_test_summary), console screenshots, architecture and data-pipeline figures (model.py SIZES, data.py), 78 test functions / 124 collected, KD_attn loss description, Tesla T4, 7-of-12 bar (protocol section 25).
- **Not verifiable from the repo:** slide 6 reference numbers ("follow the project report", not in the repo) and TransKD (not in the reviewed literature; the TransKD paper we know of is on semantic segmentation, not RUL); slide 16 "UML diagrams" (none in the repo).
- **Why:** Yash's request; no claim beyond the result files.


### D-064 — Final presentation: word-by-word pass (2026-12-05)
- **What:** TransKD kept (Yash: the team read it); its description now says it is for semantic segmentation (arXiv 2202.13393). Further wording aligned with the code and records: slide 3 (Transformers' cost stated as measured quantities; distillation "aiming to keep accuracy"), slide 4 ("estimates remaining cycles"; small-model claim given as 985 weights, 0.32 ms per window on one CPU thread instead of an untested hardware claim), slides 8 and 12 ("cleaning" replaced by validation of rows, engines and regimes, which is what data.py does; test set read once), slide 9 (scikit-learn is used only for the gradient-boosted tree), slide 11 (main grid: D 15.90 vs T 17.01 on FD001 and 14.30 vs 17.55 on FD002, before the teacher's widened search; "improves slightly" was understated), slide 16 (124 test cases, not "approximately 120").
- **Checked, unchanged:** slide 5 objectives, slide 7 gaps (problem-statement.md weaknesses 1-6), slide 13 descriptions (train.py loss_fn), slide 18 roles (proposal section 9.2), UML (the proposal has an activity diagram). Slide 6 reference numbers and "added after the mid-semester review" (slide 5) are not in the repo and were left as written.
- **How:** `verification-scripts/fix_final_presentation_2026_12_05.py` regenerates `Final_Presentation_corrected.pdf` from the original.


### D-065 — Final presentation: readable graphs, slide references, no FD004 (2026-12-05)
- **What:** Figures 14, 15, 16 and 17 redrawn from the result files at presentation size (`verification-scripts/presentation_charts_2026_12_05.py`; every value asserted against the slide text) and each given its own slide; slide 14's findings now span the slide. FD004 removed (slide 5 line). References slide added (slide 23): 12 references, texts copied from the end-semester report, numbered in order of first citation in the deck ([1] C-MAPSS ... [12] repository), independent of the report's numbering, as Yash asked. Citation markers added on slides 4, 6, 9, 15 (algorithms), 19 (pipeline); slide 6 footnote points to slide 23. Page numbers renumbered (23 slides).
- **Cross-check with the end-sem report:** the slide-6 numbers in the original deck ([13] DAST, [14] TBiGNet, [7] KDnet-RUL, [17] A-DDF, [27] TransKD) match the report's list exactly.
- **How:** stage 1 `fix_final_presentation_2026_12_05.py` (text corrections), stage 2 `layout_final_presentation_2026_12_05.py` (charts, references, page numbers) -> `Final_Presentation_corrected.pdf`.


### D-066 — Final presentation: diagrams and console outputs on their own slides (2026-12-05)
- **What:** Figures 1-3 redrawn as slide-sized diagrams with the same content (`verification-scripts/presentation_diagrams_2026_12_05.py`; sensor count, T_MIN, RUL cap, model sizes and weights asserted against code/rulkd and results/costs.json), each on a full slide after its original slide (8, 12, 13), which keep their small versions. Slide 10's three console screenshots replaced by three slides that set the console text as real text read unchanged from results/fewer_test_report.txt (lines 1-22), results/report_output.txt (lines 1-15, FD001 main grid) and results/costs_families_log.txt (all 23 lines). Deck now 28 slides; references on slide 28; slide-6 footnote updated.
- **Why:** Yash: screenshots and diagrams were too small to read; the original images (also in the report) are low resolution, so they were redrawn rather than enlarged.


### D-067 — Final presentation cut to 19 slides in the guideline order (2026-12-05)
- **What:** Yash pasted the department's presentation rules (10-12 minutes, fewer than 20 slides, fixed order: title, contents, background, scope and utility, objectives, literature survey (2), architecture block diagram, techniques and tools, snapshots, 4 flexible slides, highlights, learning, individual roles and learning outcomes) and asked for strict adherence. Deck rebuilt to 19 slides: 1-7 as before; 8 architecture = redrawn Figure 2 full slide; 9 techniques and tools; 10 snapshot = Figure 14 graph; 11 methodology (Figure 1 redrawn in place); 12 algorithms (Figure 3 redrawn, vertical, in place); 13 experimental results; 14 limited data; 15 highlights; 16 learning; 17-18 roles and learning outcomes; 19 references + Thank You. Contents slide rewritten to the 12 sections in this order. Dropped: the three console slides, Figures 15, 16, 17 slides and the old small-figure architecture slide (their numbers remain in slides 13-14 text). Reference order unchanged (first citation order still holds).
- **Why:** department rules; slide count must be below 20.


### D-068 — Final presentation: exact guideline sequence (2026-12-05)
- **What:** Yash: adhere to the instructions exactly. Slides 1-17 now map one-to-one to the guideline items: 5 titled "Objectives"; 8 "Architecture of the Project (Block Diagram)"; 10 "Most Relevant Snapshots of the Project" = the final fewer-engine test run, console text from results/fewer_test_report.txt (replaces the graph); 17 "Individual Roles and Learning Outcomes" = role cards plus the seven student learning outcomes on one slide (the separate outcomes slide is removed; the box that described only one member is replaced). Slide 18: references + Thank You (requested earlier by Yash). 18 slides total; contents slide item 7 renamed "Most Relevant Snapshots".


### D-069 — Presentation references cut to the five cited papers (2026-12-05)
- **What:** Yash: the deck cites only five papers (literature survey), so the references slide lists only those: [1] DAST, [2] TBiGNet, [3] KDnet-RUL, [4] A-DDF, [5] TransKD, numbered in slide-6 order; texts unchanged from the end-sem report. Citation markers for C-MAPSS, PyTorch, scikit-learn, AdamW, Transformer, Hinton KD and the repository removed from slides 4, 9, 12 and 15. Deck stays at 18 slides. A scan of the final PDF finds bracketed citations only on slides 6 and 18.
