# notes-for-selff — working log

Running log of every decision made while working on the RUL knowledge-distillation study.
Append-only, newest at the bottom. An entry is not edited after the day it is written; a changed decision gets a new entry naming the one it replaces.

Each entry answers five things:

- **What** — the decision or observation, in one or two sentences.
- **Why** — the reason, with the evidence it rests on.
- **How** — how it was reached or how it will be carried out.
- **When** — date and time (IST).
- **Where** — the files, folders or lines it touches.

Relationship to `decision-log.md`: that file is the project's formal record (D-/F-/A- entries, What/Why/How/Status). This file is the day-to-day working log and adds When and Where. Entries here cite the formal IDs instead of repeating them.

**Changed again on 2026-10-05 (see N-023):** from N-023 onwards each entry also records what was found, why the work was done the way it was, which alternatives were considered and why they were not taken. Fields: What we did / What we found / Why this way / Alternatives and why not / When / Where.

**Changed on 2026-10-05 (see N-020):** from N-020 onwards, findings and results are written out in full in this file, not only cited by ID. An entry that reports a finding states the finding itself, with its numbers and its source.

---

## 2026-10-05

### N-001 — Read the whole project folder before doing anything else
- **What:** Read all five planning documents and the archive to get the full context of the study and where it stands.
- **Why:** Requested by Yash at the start of the session; nothing should be built on a partial picture, given that the archive failed for reasons that were only visible by reading everything.
- **How:** Read in full: `problem-statement.md`, `plan-of-action.md`, `decision-log.md`, `findings-archived-work.txt`, `literature-survey.md`; every file under the archive's `src/` and `scripts/`; `README.md`, `requirements.txt`, `.gitignore`; all five sheets of `Literature_Matrix.xlsx`; the combined result CSVs (`comparison_*`, `cv_summary_all`, `kd_ablation_all`, `tradeoff_sweep_all`, `teacher_arch_sweep_all`), the pipeline log/summary files, the short stdout logs, and the summary lines of `FD_FINAL_STDOUT.txt`. Not read line by line: `PIPELINE_STDOUT.txt` (517 KB), `teacher_sweep_v2_stdout.txt`, `fd_mastery_sweep_stdout.txt`, most of the 33 `.config.json` snapshots, the per-subset/per-fold CSVs that the `_all` files combine, and the 7 PNG plots. Nothing was executed.
- **When:** 2026-10-05, about 18:50 IST.
- **Where:** `C:\Users\YASH\OneDrive\Desktop\rul-kd\` and `rul-kd-archived\`.

### N-002 — Keep this file as the working log
- **What:** Created `notes-for-selff.md` with the five-field format above. Every decision from here on gets an entry on the day it is made.
- **Why:** Requested by Yash. It extends D-002 (keep a dated decision log) with When and Where, which `decision-log.md` does not record per entry.
- **How:** One entry per decision, appended at the bottom. `decision-log.md` is left untouched and stays the formal record; whether the two should be merged is Yash's call (assumed no for now).
- **When:** 2026-10-05, 18:50 IST.
- **Where:** `C:\Users\YASH\OneDrive\Desktop\rul-kd\notes-for-selff.md`.

### N-003 — The archive folder is now `rul-kd-archived`; three documents still use older names
- **What:** The archived code lives at `rul-kd\rul-kd-archived\`. `decision-log.md` D-001 still says the rename is pending and calls the folder `rul-kd\rul-kd`; `findings-archived-work.txt` calls it "archived work"; `plan-of-action.md` refers to it only as "the archive".
- **Why it matters:** Paths in those documents will not resolve as written. D-001's "rename pending" status is out of date.
- **How:** Not edited, because `decision-log.md` is append-only and its entries are frozen after the day they are written. Use `rul-kd-archived` in everything new; add a closing entry to `decision-log.md` when Yash confirms the name is final.
- **When:** 2026-10-05, 18:50 IST.
- **Where:** `decision-log.md` (D-001, D-008), `findings-archived-work.txt` (header), folder `rul-kd-archived\`.

### N-004 — Where the project stands and what comes next
- **What:** Phase 0 (reset) is complete. The next work is Phase 1, literature pass 2, ending in gate G1 ("is there still a paper?"). No code is to be written before Phase 3.
- **Why:** `plan-of-action.md` fixes the order; G1 has to pass before the protocol is worth writing, because two papers (Kurnianingsih et al. 2026; the 2025 systematic review) may already cover parts of the planned contribution.
- **How:** Work the 11-item reading queue in `literature-survey.md` section 10 in order, starting with Kurnianingsih et al. 2026, then Cheng et al. 2025 by hand. Four answers are still needed from Yash and are not assumed: whether a negative/boundary result is acceptable to all authors (A-001), available hardware and GPU, deadline or venue, and library access for IEEE/Elsevier.
- **When:** 2026-10-05, 18:50 IST.
- **Where:** `plan-of-action.md` (Phase 1, "Needed from you"), `literature-survey.md` section 10, `problem-statement.md` section 7.

### N-005 — Constraints given by Yash; rename dropped
- **What:** Compute = Kaggle GPU with a weekly quota. No paywalled papers. The folder-rename item (N-003) is closed without action.
- **Why:** Told directly by Yash.
- **How:** Logged formally as D-012. Every experiment plan from here assumes resumable runs and a counted GPU-hour budget; every paper I cannot open stays at abstract level and is labelled so.
- **When:** 2026-10-05, evening IST.
- **Where:** `decision-log.md` D-012; `plan-of-action.md` (status block, risks).

### N-006 — Used bibliographic APIs instead of web search for the survey
- **What:** Pulled forward citations and keyword results from the OpenAlex API and the arXiv API with scripts, and read PDFs as raw text with `pdftotext`, instead of relying on a summarising fetch.
- **Why:** Pass 1's summariser shifted a table row and produced two wrong A-DDF numbers. Raw text lets a number be checked against the table it came from.
- **How:** 133 + 47 citing works screened by title; 755 records pooled; 64 distillation-for-prognostics and 40 on-device C-MAPSS papers kept; 8 PDFs downloaded. Not searched: Semantic Scholar, Google Scholar, Chinese-language journals.
- **When:** 2026-10-05, evening IST.
- **Where:** `literature-pool.csv`, `papers/`; working files in the session scratchpad (not kept).

### N-007 — Rewrote the survey instead of appending a pass-2 section
- **What:** `literature-survey.md` is now one cleaned v2 document. Per-paper detail moved to `literature-matrix.csv`.
- **Why:** Yash asked for a cleanup; two documents with conflicting numbers would be worse than one. The survey is a working document, not an append-only log, so rewriting is allowed; the correction itself is recorded in `decision-log.md` F-006.
- **How:** Every claim keeps a verification tag. The unsourced N-CMAPSS "4,081-parameter CNN" figure was checked against the CruiseBench text, not found, and withdrawn.
- **When:** 2026-10-05, evening IST.
- **Where:** `literature-survey.md`, `literature-matrix.csv`.

### N-008 — Called gate G1 a provisional pass, not a pass
- **What:** G1 is recorded as provisional (D-009) and three scope changes are proposed, not applied (D-010).
- **Why:** Four open-access papers that bear directly on the gate could not be downloaded from this machine, and the closest one (Kurnianingsih 2026) is known only from its abstract. Changing the research questions is Yash's and the co-authors' call.
- **How:** Listed the four DOIs for manual download in survey section 9. Marked the proposed changes in `problem-statement.md` without bumping its version.
- **When:** 2026-10-05, evening IST.
- **Where:** `literature-survey.md` sections 8–9; `problem-statement.md` sections 2, 3, 4, 7; `plan-of-action.md`.

### N-009 — Re-verified numbers in reading-order text, not layout text
- **What:** Re-extracted the KDnet-RUL and CAKD PDFs with `pdftotext -raw` and checked every table row; confirmed LiteGKD's scrambled table by recomputing each row's average.
- **Why:** Layout mode interleaved the two columns of the KDnet-RUL results table, which is the same kind of fault that produced the wrong A-DDF numbers in pass 1.
- **How:** All KDnet-RUL and CAKD numbers match the survey. Checks and outcomes are in `verification-record.md` §2.
- **When:** 2026-10-05, night IST.
- **Where:** `verification-record.md`; `papers/Xu2021_KDnet-RUL.pdf`, `papers/Xu2021_CAKD.pdf`.

### N-010 — Corrected my own over-statement about output-only KD
- **What:** The survey said plain output KD gives 0.07–0.5 RMSE "in every paper". That holds on FD001 only; other subsets show up to 1.61.
- **Why:** I generalised from the FD001 column. Caught by computing the gain for every subset in every paper.
- **How:** Per-subset table added to survey §2.9; hypotheses split by subset type in problem statement v0.2 (H1/H2 for FD001/FD003, H3 for FD002/FD004).
- **When:** 2026-10-05, night IST.
- **Where:** `literature-survey.md` §2.9; `problem-statement.md` §4; `decision-log.md` F-008, D-013.

### N-011 — Wrote a separate verification record
- **What:** New file `verification-record.md`: errors found, numbers confirmed with their source, archive claims confirmed, what was not re-checked, and how strong each premise of the study is.
- **Why:** Yash asked for every step to be solid and backed up. A reader should be able to see which claims were checked and which were not without re-doing the work.
- **How:** One table per group; a claim that is not listed there has not been re-checked.
- **When:** 2026-10-05, night IST.
- **Where:** `verification-record.md`.

### N-012 — Overwrote problem statement and plan instead of keeping old versions
- **What:** `problem-statement.md` is now v0.2 and `plan-of-action.md` v1.0; the v0.1 texts are gone.
- **Why:** Yash asked for files with outdated data to be cleared. What changed and why is preserved in `decision-log.md` D-013 to D-015, so the history is not lost.
- **How:** Applied the scope changes of D-010 without waiting, because a plan needs a fixed scope; flagged as reversible. `decision-log.md` and `findings-archived-work.txt` were kept as they are (a log and a still-valid review). The archive folder was not touched.
- **When:** 2026-10-05, night IST.
- **Where:** `problem-statement.md`, `plan-of-action.md`.

### N-013 — Compute budget built from archive timings, labelled as an estimate
- **What:** Plan §5 assumes about 4 minutes per long-schedule run and 30 Kaggle GPU-hours per week, giving about 3,200 runs in about 7 quota-weeks.
- **Why:** The only timing evidence available is the archive's log (40 early-stopped runs in 2,238 s on another machine's GPU). The Kaggle figures are from general knowledge, not from Yash's account.
- **How:** Both assumptions are listed in plan §2 as unconfirmed; gate G3 includes a timing benchmark that replaces them. Stage 5 has a fixed cut order so a shortfall removes the least important experiments first.
- **When:** 2026-10-05, night IST.
- **Where:** `plan-of-action.md` §2, §3 (Stage 3, Stage 5), §5.

### N-014 — Stopped planning and read everything in full
- **What:** Yash refused to move on with 3 of about 45 sources read in full. All obtainable sources were then read and each written up as a critical review.
- **Why:** He is right that a protocol built on abstracts is not defensible; two of my own abstract-level statements turned out to be wrong once the papers were read (N-017).
- **How:** Full texts fetched with `curl` from arXiv, publisher open-access pages and author pages; converted with `pdftotext` (reading-order mode); read section by section from re-wrapped text files in the session scratchpad; reference lists skipped. No subagents.
- **When:** 2026-10-05, late night IST.
- **Where:** `literature-review/` (22 files), `literature-review/00-synthesis.md`.

### N-015 — One file per part, read level on the first line of every review
- **What:** Reviews are grouped into eight parts; long parts are split into `b`, `c`, `d` files. Each review starts with the citation and a sentence saying which sections were read and which were not.
- **Why:** A long single file kept failing to append from the shell, and separate files are easier to check. The read-level sentence is there so I cannot later cite a paper beyond what I read.
- **How:** Same six headings in every review. Formal record: D-016.
- **When:** 2026-10-05, late night IST.
- **Where:** `literature-review/01*` to `08*`.

### N-016 — Read the theory and scaling papers in main text only
- **What:** For the four linear-regression theory papers and the scaling-laws paper I read the main text and not the appendices (proofs; about 40 pages of extra experiments in the scaling paper).
- **Why:** The statements we rely on are the theorem statements and the headline empirical findings. Proof details do not change the design. Reading the appendices would have cost more than all the RUL papers together.
- **How:** Each review says so, and the three statements in the scaling-laws review that rest on an appendix are marked. Formulas transcribed from extracted text lost some symbols; the verification record says to re-check them against the PDF before quoting.
- **When:** 2026-10-05, late night IST.
- **Where:** `literature-review/05b-…`, `06d-…`; `verification-record.md` §5.3.

### N-017 — Errors I made during this pass, and how they were caught
- **What:** (a) Read an unrelated paper under a wrong arXiv ID for Saputra et al. before noticing. (b) Survey v2 described arXiv 2607.16493 from its abstract as a C-MAPSS leakage result; the full text shows the split ablation is on a bearing set and the C-MAPSS split shares engines across splits. (c) First draft of the synthesis table had wrong A-DDF and LiteGKD rows, written from memory. (d) Presented a DAST seed sd as covering all subsets when it is FD002 only.
- **Why it matters:** (b) is exactly the kind of error the full read was meant to remove; (c) shows that summary tables must be filled from the review files, not from memory.
- **How:** (a) title mismatch, re-fetched from CVF. (b) found on reading. (c) and (d) found by checking the synthesis against reviews 1.3, 1.4 and 4.1 before writing the logs. All in `verification-record.md` E7–E11.
- **When:** 2026-10-05, late night IST.
- **Where:** `verification-record.md` §5.1; `literature-review/00-synthesis.md` §3–§4.

### N-018 — Changed the plan to v1.1 instead of only listing suggestions
- **What:** Added three diagnostics and made the teacher-free controls mandatory in `plan-of-action.md`; budget raised from about 3,200 to about 3,900 runs.
- **Why:** The review's main result is that the likeliest explanation of published gains is regularisation of an untuned baseline. The v1.0 plan could detect "no gain" but could not show why. The additions are cheap and each tests one prediction.
- **How:** Marked every change "v1.1" in the plan so the v1.0 text is still recognisable; hypotheses left unchanged, with their status recorded in the synthesis §6.1. Formal record: D-017. Reversible if Yash prefers the smaller grid.
- **When:** 2026-10-05, late night IST.
- **Where:** `plan-of-action.md` (header, Stage 1, Stage 2 analysis list, Stage 5, §5).

### N-019 — Could not get eight open-access items; did not work around the blocks
- **What:** ETASR, MDPI, ScienceDirect and the NTU repository refuse automated download (browser checks, 403). I stopped after direct fetches and one reader proxy failed.
- **Why:** These are deliberate access controls; the papers are free to a person with a browser. Two of them decide gate G1.
- **How:** Listed with DOIs in survey v3 §9 and synthesis §8 for Yash to download into `papers/`. G1 stays provisional (D-018).
- **When:** 2026-10-05, late night IST.
- **Where:** `literature-survey.md` §9; `literature-review/00-synthesis.md` §8.

### N-020 — Findings are now written in full in this file
- **What:** Yash asked whether the eight findings of the literature review were in this file. They were not: N-014 to N-019 record what I did, and the findings themselves were only in `decision-log.md` F-009 and `literature-review/00-synthesis.md`. From this entry onwards every finding, result and conclusion is written out here in full as well.
- **Why:** This file is the one Yash reads as the record of the work. A log that says "see F-009" does not tell him what was found.
- **How:** N-021 below records the review's findings in full. The header of this file now states the rule. The formal log keeps its own entries; some repetition between the two files is accepted.
- **When:** 2026-10-05, late night IST.
- **Where:** this file (header and N-021).

### N-021 — What the full-text literature review established
- **What:** Eight findings from reading 45 sources in full.
  1. **No source does the planned study.** None has an equal-budget student-alone comparison for RUL with paired seeds, a teacher-free control and a boundary analysis. The nearest design anywhere is a time-series classification study (Abdullayev et al. 2026) that trains a student-alone twin for every student; it is not regression, tunes nothing and reports win counts, not effect sizes.
  2. **Output distillation of a scalar is label blending.** `α(ŷS − ŷT)² + (1−α)(ŷS − y)²` has the same minimiser as a squared loss on the blended target `αŷT + (1−α)y`. This is an exact identity, and it is proved for linear models (Pareek et al. 2024; Dang et al. 2026). Direct imitation of a regression teacher gave no gain or a loss in all three regression-KD method papers (Chen 2017; Saputra 2019: student error 165 against 72 with the additive form; Takamoto 2020). On FD001 the scalar output term gains 0.07 (KDnet-RUL), 0.21 (CAKD) and 0.10 (A-DDF).
  3. **Theory puts the boundary at the tuned baseline.** In ridge regression, self-distillation strictly improves a mis-regularised model and gives nothing, to first order, at the optimal penalty (Dang, Patil, Rinaldo 2026, Theorem 2.2); the best weight on the teacher is negative for an over-regularised model. Gains measured against untuned baselines are what this predicts whether or not anything is transferred.
  4. **Tuned small models may already be at teacher level.** One outside study (arXiv 2610.01530; 30 Optuna trials, engine-level validation) reports a tuned MLP at 12.73 and a tuned LSTM at 13.23 on FD001, against 13.17 for the KDnet-RUL teacher and 15.40 for its student alone. It uses a single seed.
  5. **KDnet-RUL's own control weakens its claim.** Same-architecture self-distillation, with no LSTM teacher, takes the student from 15.40 to 14.52 on FD001 (17.03 to 15.05 on FD002); the full method reaches 13.68. Also, the same student network scores 17.03 on FD002 in KDnet-RUL and 15.88 in CAKD.
  6. **Seed noise is 0.2–0.7 RMSE** in the papers that report it: DAST 0.21–0.39 (FD002 only, 10 runs); THGNN 0.53 / 0.65 / 0.42 / 0.73 (5 runs); Chronos-2 adapter 0.34 / 0.21 / 0.31 / 0.17 (10 runs). Most published output-KD gains on FD001 sit inside it.
  7. **A teacher helped elsewhere under specific conditions:** fewer labels for the student than for the teacher (Hinton et al.; scaling-laws paper), a teacher queried on unlabeled or synthetic inputs (Beyer et al.; Dang et al.; Zhou and Chiam), noisy labels (Takamoto: about one standard deviation), or a student too small to fit the labels (Wu et al. 2026). None holds by default in standard C-MAPSS training.
  8. **The only teacher with a large, protocol-clean margin** is a frozen Chronos-2 with an adapter: 9.97 / 11.16 / 9.31 / 10.83, engine-level validation, 10 seeds (Abdouni et al., PHM Europe 2026). Its authors name distillation as future work.
- **Also found:** 39–49% of training windows sit at the RUL cap, where a good teacher and the label coincide; a re-run of DAST by other authors is 1–2 RMSE worse than published (12.35 against 11.43 on FD001); TBiGNet's 12.53 is a best-of-ten figure; CAKD reports attention transfer at 13.48 on FD001 against 15.65 for the student alone, which no original method paper predicts and which is the most informative single replication.
- **Why it matters:** Findings 2–5 say the likeliest explanation of published gains is regularisation of an untuned baseline. Finding 7 says where a real gain should be looked for. Finding 1 says the study is still open.
- **How:** Each finding is traced to its reviews in `literature-review/00-synthesis.md`. Limits: finding 4 rests on one single-seed study; appendices of the theory papers were not read; two possibly competing papers are unread (N-019).
- **When:** 2026-10-05, late night IST (written here on Yash's request after the review was finished).
- **Where:** `literature-review/00-synthesis.md` §1, §3–§5; `decision-log.md` F-009.

### N-022 — Put the PDFs in `past-papers/`; nine could not be downloaded
- **What:** Created `past-papers/` with 44 PDFs, one per reviewed source, named by review section and first author. Nine items are missing: the TBiGNet PDF (reviewed from Europe PMC text), and eight unread items — Kurnianingsih (ETASR), the ICT Express review, Bakhtiyari (Machines), Qi (MAKE), the Applied Sciences ESP32 paper, the N-CMAPSS dataset paper, and two NTU repository items.
- **Why:** Yash asked for all papers under a folder with that name. The missing ones return HTTP 403 or a browser-check page to every request from this machine.
- **How:** Copied the PDFs fetched during the review from the session scratchpad. Retried the blocked ones with a browser user-agent, the OpenAlex-listed PDF links, Europe PMC, the ETASR direct link and the ETH repository; all refused, so I stopped. `past-papers/README.md` lists each missing file with its link and the name to save it under. The older `papers/` folder (8 files) is left in place because the review files cite its paths.
- **Result:** 44 of 53 wanted files present. Gate G1 is still provisional until the first two missing papers are read.
- **When:** 2026-10-05, late night IST.
- **Where:** `past-papers/`, `past-papers/README.md`.

### N-023 — Fuller log format, at Yash's request
- **What we did:** Changed the format of this log. Each entry now says what was done, what was found, why it was done that way, what else could have been done, and why those alternatives were not taken.
- **Why this way:** Yash asked for the log to cover "what we are doing, what did we find, what else could have we done, why did we do something the way we did it, what were its alternatives, why didnt we go for the alternatives". The earlier five fields (what, why, how, when, where) recorded decisions but not the options that were rejected, which is the part most easily forgotten.
- **Alternatives and why not:** (a) Rewrite the 22 earlier entries in the new format — not done, because this file is append-only and the earlier entries are a record of what was written at the time. (b) Keep the short format here and put alternatives in `decision-log.md` — not done, because Yash reads this file as the main record; the decision log keeps a one-line "alternatives considered" for formal decisions as well.
- **When:** 2026-10-05, night IST.
- **Where:** header of this file; all entries from here on.

### N-024 — Read the nine papers Yash downloaded
- **What we did:** Converted the nine PDFs to text and read them: Kurnianingsih et al. (ETASR 2026), Reinforced KD (IEEE TAI 2024), Qi et al. (MAKE 2026), the ICT Express systematic review, Bakhtiyari et al. (Machines 2026), Kumar et al. (Applied Sciences 2026) and the N-CMAPSS dataset paper in full; the NTU thesis of Qing Xu in the parts that concern C-MAPSS and teacher-free distillation; and the TBiGNet PDF only to re-confirm one sentence, since that paper had been reviewed from its web full text. Each was written up as a review with the same headings as the others, in more detail than the earlier ones.
- **What we found:**
  1. **Kurnianingsih et al.** is the closest paper to ours. On FD001, five seeds, a 147,617-parameter three-branch teacher and a 32,905-parameter student of the same shape. Student trained alone: 15.78 ± 0.41. Six distillation variants: 15.61 to 15.96; the best gains 0.17 and no confidence interval on a gain excludes zero. A temperature of 4 with weight 0.5 gives exactly the same result as plain squared error to the teacher (15.96 ± 0.19 both), which is the algebraic cancellation shown in numbers. Feature-based distillation lowers the spread across seeds from 0.41 to 0.12, and the paper's headline is that distillation helps consistency, not the mean. Two facts limit what this shows: the teacher scores 15.41 ± 0.32, only 0.37 better than the student alone, and a plain GRU in the same table scores 14.26. There was nothing to distil and a better teacher was available. No validation split is described. On an ESP32-S3 the INT8 student takes 83.9 ms and the 32-bit one 56.8 ms (INT8 slower), and the GRU could not be run at all.
  2. **Reinforced KD** is by the KDnet-RUL group and uses the same 8,949-parameter student. Its student-alone row is 14.64 / 16.15 / 15.34 / 17.38. KDnet-RUL printed 15.40 / 17.03 / 15.68 / 17.08 and CAKD 15.65 / 15.88 / 15.97 / 17.39 for the same network. Standard distillation gains 0.82 on FD001 here, 0.07 in KDnet-RUL and 0.21 in CAKD. Attention transfer is 13.91 here and 13.48 in CAKD; the PKT row is copied unchanged. The proposed method (twenty negatively correlated LSTM teachers, a reinforcement-learned selector, PKT plus output loss) reaches 13.07 / 14.22 / 12.82 / 15.71. Runs are not stated. The selector's reward is computed on validation batches during training. The authors write that a scalar soft label carries "very limited" knowledge.
  3. **The NTU thesis** is not the long form of KDnet-RUL and CAKD; neither is a chapter. It adds one table: three seeds of the reinforced method (FD001 13.07, 13.04, 12.96). The seed-42 row is the journal table, so the journal numbers are one run. The spread (0.06 on FD001) is far below the 0.2–0.7 everyone else reports, so the seed probably does not vary the split or the teachers; the thesis does not say.
  4. **The ICT Express review** covers 48 studies, 9 of them on RUL. It records model sizes and accuracy relative to the teacher and nothing about runs, variance or student-alone baselines. It calls A-DDF's student "remarkable" for beating its teacher without noting the student alone is 0.5 behind in the same table; six of its seven authors wrote A-DDF. It lists no RUL paper we had missed, and asks for "standardized evaluation frameworks that enable fair comparison".
  5. **Bakhtiyari et al.** train two 30k-parameter models with one seed. Baselines are 18–26 on FD001 and 29–32 on FD002/FD004 (one set of normalisation statistics for six operating conditions). The best pruning level is chosen by test RMSE. The same model scores up to 2.2 RMSE apart on their two machines. What is reliable: unstructured pruning made saved files larger and ARM inference slower; dynamic INT8 halved one file and nearly doubled latency.
  6. **Qi et al.** distil on N-CMAPSS with output matching only and give no model sizes, no student-alone number and no run count.
  7. **Kumar et al.** is not about C-MAPSS; a dense network on an ESP32-S3 at 42 ms, on a dataset the authors built.
  8. **The N-CMAPSS dataset paper** says of the original C-MAPSS that "the onset of the fault cannot be predicted; only the evolution of the fault can". N-CMAPSS ties onset to usage and marks it with a flag. Subset DS02 has six training engines and three test engines.
- **Why this way:** Read in the order of how much each could change the study (Kurnianingsih and the review first, since they decided gate G1). Read from `pdftotext -raw` output because it keeps table rows together. Wrote longer reviews for these nine because Yash asked for the most descriptive treatment and because two of them needed a point-by-point account of what they leave open.
- **Alternatives and why not:** (a) Read only the two papers that decided G1 — not done; the Reinforced KD paper, which was not one of the two, produced the strongest evidence of the whole review. (b) Read the thesis cover to cover (about 57,000 words) — not done; chapters 3, 5 and 6 are on classification under domain shift, and chapter 4 repeats the journal paper already read. The review says which parts were read. (c) Re-review TBiGNet from the PDF — not done beyond confirming the best-of-ten sentence, since the web full text is the same article.
- **When:** 2026-10-05, night IST.
- **Where:** `literature-review/01-…` (reviews 1.6–1.10), `02-…` (2.6, 2.7), `03-…` (3.7); `verification-record.md` §6.

### N-025 — Gate G1 closed as a pass; the paper's positioning changed
- **What we did:** Declared gate G1 passed for good and rewrote how the study is introduced.
- **What we found:** The headline "does distillation beat a scratch-trained student for RUL?" has been asked in print once, with a null answer, for one pair on FD001 where teacher and student were 0.37 RMSE apart. The positive results it contradicts (KDnet-RUL, CAKD, Reinforced KD) rest on a baseline that moves by 1.0–1.15 RMSE between the group's own papers and on single runs. Nobody has tested a pair with a real gap under seeds and a twin, run a teacher-free control next to a headline number, reproduced the published pairs, or mapped where an effect starts and stops.
- **Why this way:** The honest description of the literature is "conflicting results, each with a specific weakness". A re-evaluation that reproduces both sides under one protocol and adds the missing controls is what that situation calls for, and it is what the working title already says.
- **Alternatives and why not:**
  - *Stop, because the null is published.* Not taken: that null could not have come out otherwise, and three papers reporting gains of 1.7–2.2 RMSE are still the ones cited.
  - *Keep the old "nobody has checked" framing and cite Kurnianingsih briefly.* Not taken: a reviewer who knows that paper would see it as overclaiming, and it is.
  - *Drop FD001 since it has been done.* Not taken: FD001 is where all the published numbers for the KDnet-RUL pair can be compared most directly, and it is the cheapest subset.
  - *Make variance the whole paper.* Not taken: the variance claim rests on five seeds in one paper; it becomes one hypothesis (H6).
  - *Switch to distilling a foundation model.* Kept only as an optional extension: it is a new-method paper, and the evidence gathered supports a re-evaluation.
- **What we gave up:** claiming the temperature cancellation, the first seed-level comparison with a twin, and the first microcontroller measurement.
- **When:** 2026-10-05, night IST.
- **Where:** `literature-review/00-synthesis.md` §4, §7.1, §8; `problem-statement.md` v0.3; `decision-log.md` D-019, D-020.

### N-026 — Changed the plan to v1.2
- **What we did:** Added to the plan: (1) a replication arm for the KDnet-RUL pair covering student alone, standard KD, attention transfer, RKD and PKT, ten seeds each, under the group's protocol and under ours; (2) seed variance as a pre-registered outcome with a test; (3) one matched temperature control; (4) pruning-with-fine-tuning as a third arm in the regularisation sweep; (5) two harness tests — nothing computed on validation data may enter a training loss, and compared arms get equal total epochs; (6) deployment arms to use structured pruning and quantisation-aware training, measured on the target.
- **What we found that led to this:** three conflicting sets of numbers for one pair (N-024 item 2); a variance claim from five seeds (item 1); a method whose reward used validation data (item 2); a distil-then-fine-tune schedule and a prune-then-fine-tune schedule each compared with a shorter baseline (items 1 and 5); post-training INT8 destroying a small model (item 1) and unstructured pruning slowing inference (item 5).
- **Why this way:** Each addition answers one specific weakness seen in a paper read today, and each is small. Budget goes from about 3,900 to about 4,200 runs (280 GPU-hours, 9.3 quota-weeks on the same unconfirmed assumptions).
- **Alternatives and why not:** (a) Replicate the full adversarial and reinforcement-learning methods — not added to the core; they are expensive, their code is partly public, and the question is settled earlier if the cheap baselines in their own tables do not reproduce. (b) Add all four subsets to every diagnostic — not done; diagnostics stay on FD001 and FD002 to protect the seed count. (c) Leave the plan alone until protocol writing — not done; the harness tests in particular must exist before any code.
- **When:** 2026-10-05, night IST.
- **Where:** `plan-of-action.md` v1.2 (header, Stage 1, Stage 3 item 4, Stage 5 items 1b–1e, Stage 6, §5, §6, §7); `decision-log.md` D-021.

### N-027 — Cleaned up the working directory
- **What we did:**
  1. Merged the 21 split review files (`01`, `01b`, `01c`, …) into one file per part, eight in all, with reviews in section order and a closing "what this part establishes" section. Parts 1, 2 and 3 got new closing sections; part 2's was corrected.
  2. Folded `literature-survey.md` into the synthesis (its tables and conclusions) and a new part 9 (search method, limits, every source known only from an abstract), then deleted it.
  3. Deleted `papers/` after checking by MD5 that each of its eight files had an identical copy in `past-papers/`; repointed the review files to the new names.
  4. Renamed the nine PDFs Yash added to the section-number scheme and rewrote the folder's README.
  5. Rewrote the synthesis as version 2.
- **What we found while doing it:** the survey still described five papers from their abstracts in ways the full texts contradict (verification record E12–E17); part 2 claimed microcontroller latency of a few milliseconds where the measured figure is 57–84 ms.
- **Why this way:** There were three overlapping descriptions of the literature (survey, synthesis, reviews) and two folders of PDFs. One place for conclusions, one for each review, one for search method, one for PDFs. Merging by part keeps files of readable length (1,500–9,400 words); a single file would have been about 33,000 words.
- **Alternatives and why not:** (a) One big review file — not done; too long to navigate and it was the thing that failed to save earlier. (b) Keep the survey as a "map" — not done; after the full reads it mostly restated abstracts, and a second summary is a second place for errors. (c) Move the PDFs out of `past-papers/` into `papers/` instead — not done; Yash named the folder. (d) Delete the five "Monopoly — Nowhere Else to Go" files in `past-papers/` — not done; they are Yash's, they are not literature, and I did not open them. They are listed in the folder's README. (e) Rewrite the 44 earlier reviews at the length of the new nine — not done in this pass; see N-028.
- **Safety:** a copy of the review folder and the survey as they stood before merging is in the session scratchpad (temporary). The archive folder was not touched.
- **When:** 2026-10-05, night IST.
- **Where:** `literature-review/` (10 files), `past-papers/`, `literature-matrix.csv` (40 rows), `verification-record.md` §6, `decision-log.md` D-022.

### N-028 — What "most descriptive" was and was not done
- **What we did:** Wrote the nine new reviews at full length (protocol item by item, complete result tables, numbered critical points, a point-by-point statement of what each leaves open). Rewrote the synthesis with cross-paper tables. Merged the 44 earlier reviews without lengthening them.
- **What we found:** The earlier reviews already have the same headings and the numbers, but several are compact compared with the new nine.
- **Why this way:** The nine new papers and the synthesis were where the content changed. Expanding 44 reviews means going back to each PDF, which is a pass of its own; doing it from memory would risk adding detail that is not in the papers.
- **Alternatives and why not:** (a) Pad the earlier reviews from the notes I have — rejected; that is how the abstract-level errors arose. (b) Expand all 44 now — not done in this turn; it is the natural next step if Yash wants uniform depth, ordered by importance: parts 1, 3, 5, 7 first.
- **Open:** Yash to say whether to expand the earlier reviews before protocol writing.
- **When:** 2026-10-05, night IST.
- **Where:** `literature-review/01-…` to `08-…`.

### N-029 — Yash appears to have IEEE access
- **What we found:** The Reinforced KD PDF carries the stamp "Authorized licensed use limited to: Thapar Institute of Engineering & Technology … from IEEE Xplore". So "no access to paywalled papers" does not hold for IEEE.
- **Why it matters:** Two of the three unread RUL-distillation papers are IEEE (Ren 2023, TII; Cao 2024, IoT Journal), and so are several small-model papers (BTCAN, GT-MRNet, LVDACNN). Cao 2024 is a teacher-free (mutual) distillation scheme, a published relative of our control arm.
- **What we did:** Listed them with DOIs in part 9 and in the `past-papers/` README; treated them as optional, not blocking.
- **Alternatives and why not:** Hold gate G1 open until they are read — not done; their abstracts and the systematic review's summaries give no sign of a controlled re-evaluation, and the gate had already waited on the two papers that could have closed it.
- **When:** 2026-10-05, night IST.
- **Where:** `literature-review/09-…` §9.4; `past-papers/README.md`.


### N-030 — Final in-depth pass started; stopped early by the usage limit
- **What we did:** Began re-reading every PDF and rewriting each review at full depth (method step by step, full protocol table, all result tables, numbered critique, consequences). Finished four: KDnet-RUL (1.1), CAKD (1.2), A-DDF (1.3) and the new Ren et al. 2023 paper (1.11). They are in `literature-review/01x-in-depth-rewrite-IN-PROGRESS.md`. Set up a page renderer in the session scratchpad so tables and figures that are not extractable as text can be read as images.
- **What we found:** (1) The file Yash added is Ren et al. 2023 (IEEE TII, "MDER"), not Cao et al. (2) Ren's own table has a teacher-free self-distillation baseline (DLB) that takes the student from 14.37 to 12.51 on FD001, better than every single-teacher method and than the teacher average (13.16); its loss weights and mask ratio are shown tuned against test RMSE. (3) KDnet-RUL has two teacher-free arms: LDT-KD alone 14.52 / 15.65 / 15.05 / 17.24 and BAN 15.13 / 15.05 / 14.86 / 16.15, against student alone 15.40 / 17.03 / 15.68 / 17.08. Earlier notes gave "15.05 on FD002" as self-distillation; that figure is BAN on FD002 (and LDT-KD on FD003). (4) The 114,753-weight teacher is only reproducible as a bidirectional 5-layer LSTM with a 64-32-1 regressor (my arithmetic); KDnet-RUL does not say bidirectional. (5) CAKD's table has a teacher-free mutual-learning row (14.92 / 15.26 / 14.54 / 16.44) that beats standard KD from the LSTM, and some FD004 baseline rows are digit-for-digit identical to KDnet-RUL's despite a different batch size. (6) A-DDF's Transformer-to-pruned-Transformer figure, read by eye: teacher about 15.2 / 17.6 / 18.0 / 20.0, pruned student about 16.3 / 17.8 / 18.4 / 20.1.
- **Why this way:** One paper at a time from the PDF, written to disk before the next, so nothing depends on memory.
- **Alternatives and why not:** Lengthening the old reviews without re-reading was rejected (N-028).
- **Left to do:** 50 reviews (1.4–1.10 need only checking; parts 2–8 need the full rewrite), then merge, update synthesis, matrix, verification record, plan. Cao et al. 2024 is still not in `past-papers/`.
- **When:** 2026-10-06 IST.
- **Where:** `literature-review/01x-in-depth-rewrite-IN-PROGRESS.md`; `past-papers/1.11_Ren2023_MDER-multi-teacher-KD.pdf`.

### N-031 — Final in-depth pass finished: all 54 reviews rewritten from the PDFs
- **What we did:** Re-read every one of the 54 PDFs from its extracted text, in full and in order, and rewrote each review to one template: citation; exactly what was read, where the PDF is, whether code exists; what the paper sets out to do; the method in enough detail to rebuild it (losses, layer sizes, schedules); the experimental protocol as a table (data, cap, window, normalisation, split, selection rule, runs, hardware); the results as tables with the paper's own numbers; what the authors conclude, in their words where it matters; a numbered critical assessment; and what the paper means for our study. Each review was written to its own file before the next paper was opened, then the eight part files were assembled by a script that checks every review starts with its own section number. Each part file got a new closing section, "What Part N establishes". Total: about 99,500 words (it was about 33,000).
- **What we found:** The findings are in N-032 to N-035. On the reviews themselves: after the first assembly, eight reviews (1.6–1.10, 2.6, 2.7, 3.7) turned out to be still in the older short format. They had been written at more length than the rest in the previous pass and so had been skipped. All eight were re-read and rewritten too. Three of them changed in substance when re-read: the thesis (N-033), the systematic review (four of its descriptions of the RUL papers do not match the papers), and the Kumar ESP32 paper (its headline "97.3% of the cloud accuracy gain" does not follow from its own accuracies, which give 87–90%).
- **Why this way:** Yash asked for the final pass "in utmost depth … all papers, what each did, how exactly, what results". One template makes 54 papers comparable line by line and makes omissions visible (a missing run count shows as "not stated" in the same row of every table). Writing from the text of the PDF, one paper at a time, is the only way to avoid the abstract-level errors found earlier (verification record E12–E17).
- **Alternatives and why not:**
  - *Lengthen the existing reviews without re-reading.* Rejected in N-028 and again here: it adds words, not facts, and is how wrong detail gets in.
  - *Spawn parallel reading agents, one per paper.* Not done: the instruction for this session is not to use sub-agents unless asked, and cross-paper findings (a row copied from another paper's table, a parameter count that matches another paper's teacher) only appear when one reader holds all the papers.
  - *Summarise the long theory papers from their abstracts and main theorems only.* Not done: the conditions under which each theorem holds are in the body and appendices, and those conditions are what our design uses.
  - *Keep the eight older-format reviews as they were, since they were already detailed.* Not done: Yash asked for uniform depth, and re-reading three of them changed what we conclude.
  - *Put everything in one file.* Not done: about 100,000 words; one file per part stays navigable.
- **Limits, stated plainly:** chapters 3, 5 and 6 of the Xu thesis (classification) were read for scope and conclusions only; the supplementary table of the systematic review was not read; some results exist only as plots and were read by eye from rendered pages (marked in the reviews). Cao et al. 2024 is still not in the folder.
- **When:** 2026-10-06 IST (two sessions; the first was cut by the usage limit after four reviews).
- **Where:** `literature-review/01-…` to `08-…`; assembly script and per-review drafts in the session scratchpad (temporary).

### N-032 — Main finding of the pass: teacher-free rows in the published tables
- **What we found:** Procedures that use no larger teacher are printed in three of the RUL-distillation papers, as an ablation or a baseline, and they recover a large part of what the papers attribute to the teacher.
  - *KDnet-RUL* (student alone 15.40 / 17.03 / 15.68 / 17.08; full method 13.68 / 14.47 / 12.95 / 15.96): the student's own earlier generation as teacher gives 14.52 / 15.65 / 15.05 / 17.24; born-again training gives 15.13 / 15.05 / 14.86 / 16.15. Standard distillation from the LSTM gives only 15.33 / 16.51 / 15.49 / 16.85.
  - *CAKD* (student alone 15.65 / 15.88 / 15.97 / 17.39; full method 13.41 / 14.23 / 12.95 / 15.85): two students teaching each other give 14.92 / 15.26 / 14.54 / 16.44, better than standard distillation from the LSTM (15.44 / 15.57 / 14.90 / 16.85) on all four subsets.
  - *MDER* (student alone 14.37 / 16.80 / 11.57 / 17.71; full method with three teachers 11.65 / 14.21 / 10.17 / 15.10): self-distillation from the previous mini-batch gives 12.51 / 15.73 / 10.95 / 16.59. That beats every single-teacher method in the table and, on FD001, the average of the teachers (13.16). The authors' only comment is that it "is still limited by the capacity of the student model".
  - *Reinforced KD* has a weaker relative: a plain average of several teachers with an output-only loss (13.60 on FD001) does as well as feature transfer from the single best teacher (13.57).
- **A correction this forced:** earlier notes and the synthesis gave "15.05 on FD002" as KDnet-RUL's self-distillation result. 15.05 on FD002 is the born-again row; the self-distillation row has 15.65 on FD002 and 15.05 on FD003 (verification record E18).
- **What we did about it:** Made the teacher-free comparison a headline question. New sub-question RQ2c and hypothesis H7: on a tuned student, the best teacher-free arm recovers most of the gain of the best teacher-based arm, measured as a share with an interval. The plan now has five teacher-free arms on all four subsets (born-again; generation-wise or moving-average self-teacher; previous-mini-batch consistency; mutual learning; ensemble of students).
- **Why this way:** These rows are single runs without variance against untuned baselines, so they prove nothing yet. But they turn "nobody ran this control" into "three papers ran it, printed it and did not interpret it", which is a stronger and more specific statement, and it tells us which cheap arms to run first.
- **Alternatives and why not:** (a) Leave the teacher-free arm as a safeguard only — not done; it is the most likely source of a clear result either way. (b) Claim from the published rows that the teacher is unnecessary — not done; one carefully run teacher-free control in forecasting failed to reproduce the gain (review 8.2), and in another study an ensemble of independently trained models beat sequential self-distillation (review 6.2). The outcome for RUL is open. (c) Run only the arm that looked best in print (previous-mini-batch) — not done; the four published arms differ in mechanism (temporal ensembling, sequential, mutual, batch consistency) and the papers disagree on which helps where.
- **When:** 2026-10-06 IST.
- **Where:** reviews 1.1, 1.2, 1.7, 1.11; `literature-review/00-synthesis.md` §3.2, §7.2; `problem-statement.md` v0.4; `plan-of-action.md` v1.3 Stage 5 item 1a; `decision-log.md` F-012, D-023.

### N-033 — The thesis's three-seed table, read properly
- **What we found:** Table 4.5 of Qing Xu's thesis re-runs the reinforced multi-teacher method with seeds 42, 99 and 123: FD001 13.07 / 13.04 / 12.96; FD002 14.22 / 14.16 / 14.37; FD003 12.82 / 12.69 / 13.07; FD004 15.71 / 15.79 / 16.09. The seed-42 row is the journal table. In the previous pass this was read only as "the journal figures are single runs". Set against the CAKD row of the same table (13.41 / 14.23 / 12.95 / 15.85), seed 123 is worse than CAKD on FD002, FD003 and FD004, and the three-seed mean (13.02 / 14.25 / 12.86 / 15.86) is behind on FD002 and FD004. The journal paper's "significantly and also consistently outperforms" survives on FD001 only. The NASA score ranges from 224.71 to 288.82 on FD001 while RMSE moves by 0.11.
  The thesis also prints the values behind the journal's ablation bars: with reinforcement-learned teacher selection, the output loss alone and the feature loss alone both give 13.3 on FD001 (student alone 14.6; both together 13.1) — next to a sentence saying that a scalar soft label carries "very limited" knowledge. And in its literature review the author writes that output-based knowledge is "not suitable for regression tasks where the output is a scalar", and that teacher-free distillation is "inherently limited" — the second without an experiment.
- **What we did:** Put the table in the synthesis (§3.1) beside the three-papers table. Added a protocol rule: a seed in our study re-draws the split, the teacher and the student; a second analysis re-seeds the student only, so that a table like this one would say which variance it shows. Score is fixed as a secondary metric with intervals.
- **Why this way:** The spread in the table (0.06–0.20) is far below every other source (0.2–0.7), so the seed there probably re-draws only the selector or the student. Even so, it is enough to remove the method's lead on three subsets. That is direct evidence, from the group itself, that differences of 0.1–0.4 between distillation methods on C-MAPSS are inside seed variation.
- **Alternatives and why not:** (a) Read the whole thesis (about 57,000 words) — chapters 3, 5 and 6 are classification under domain shift; read for scope and conclusions, which was enough to see that they report three runs for every method while the regression chapter does not. (b) Treat the small spread as the true spread — not done; it contradicts six other sources.
- **When:** 2026-10-06 IST.
- **Where:** review 1.8; synthesis §3.1, §5; `verification-record.md` E24, E25.

### N-034 — What else the pass established, part by part
- **Part 1 (distillation for RUL).** The KDnet-RUL teacher's 114,753 weights are reproduced only by a bidirectional five-layer LSTM (112,640) with a 64 → 32 → 1 regressor (2,113); the paper does not say bidirectional (my arithmetic). CAKD's FD004 rows for three baselines are digit-for-digit KDnet-RUL's although the batch size differs. LiteGKD's MAE is 0.780 times its RMSE in all forty cells, so its MAE table is not a second measurement; its noise-target control (13.22 against 13.31 alone and 12.14 with clean targets) shows part of the benefit does not depend on the teacher's content. Kurnianingsih's null was obtained on a pair 0.37 apart with a teacher worse than a GRU in the same table. The one N-CMAPSS distillation paper gives no sizes, no student-alone number and errors on an unstated normalised scale. The systematic review misdescribes four of the RUL papers.
- **Part 2 (small models, deployment).** Two earlier claims withdrawn: TBiGNet (best of ten runs, inconsistent tables, ablation confounded with size) and Zhou et al. 2021 (MAE of 24–27 cycles) are not evidence that tiny models suffice. Latency spans three orders of magnitude by device class; pruning and INT8 can make inference slower; post-training quantisation changed or destroyed small models in two studies; recurrent layers may not run on TensorFlow Lite Micro. AeroConv1D is a model of method (ten listed seeds, a statement of what a seed controls, paired tests).
- **Part 3 (protocol).** Per-condition normalisation is worth 4.39 RMSE on FD002 and 7.40 on FD004 in 90 of 90 matched cells (Gupta's 1,080-run audit). An independent re-run of DAST with a validation split is 0.9–2.1 worse than the paper. Under one tuning budget XGBoost (11.57 / 12.80 / 11.92 / 14.58) and an MLP (12.73 / 13.09 / 12.06 / 14.60) lead; single seed. An ensemble of five identical networks gains little (8.16 ± 0.14 against 8.28 ± 0.18 on N-CMAPSS). A chunk-based "leakage-free" split still puts the same engine on both sides. N-CMAPSS's virtual sensors include the stall margins that define end of life, and its generator stops every unit at 100 cycles.
- **Part 4 (predictors).** A 10,458-parameter network with no teacher (13.15 / 13.84 / 12.61 / 14.65) beats the row carrying the KDnet-RUL teacher's parameter count (13.54 / 14.04 / 13.01 / 15.53) in an independent benchmark. Over 30 runs, attention adds about 1 RMSE to a plain LSTM and nothing on FD004. The best documented model is a frozen Chronos-2 with an adapter (9.97 / 11.16 / 9.31 / 10.83, ten seeds), which sees the whole history and so the engine's age. Three predictor papers cannot be used as teachers (mechanism undefined, no code, or private data).
- **Part 5 (regression distillation and theory).** Plain matching of a scalar output was null or harmful in all three method papers; their remedies use the teacher as a weight or a flag, never as a target, and each has a teacher-free twin. In ridge regression, same-data distillation helps if and only if the teacher is off its optimal penalty; the best mixing weight follows a sign rule and was outside [0, 1] in every real-data case with a gain. A strong teacher provably helps only with many more transfer inputs than labels, single-pass training and no blind spots. The most plausible mechanism for RUL is label denoising, which needs no teacher.
- **Part 6 (when distillation works).** Hinton's own student is "regularized solely by" soft targets, and his teachers always had more data or were ensembles. Fidelity and generalisation move apart; a control with an independent teacher is needed to read fidelity at all. Student accuracy rises then falls with teacher size; early-stopped teachers help; teacher-assistant chains were reported on best-of-120-on-test figures. The strongest positive result used a teacher pre-trained on 14 million outside images, and its "fixed teacher" condition — what every RUL paper does — was its worst. At matched resources, direct training wins unless the student has little data or the teacher already exists.
- **Part 7 (feature and relation methods).** FitNets' authors call hints an optimisation aid; attention transfer is bracketed by two teacher-free penalties in its own paper; RKD lets an equal-size student beat its teacher once; PKT's largest gain comes from a label-derived target. For regression, labels alone give a full relational structure, so a teacher can add only where it separates windows of equal RUL (hypothesis H8).
- **Part 8 (time series).** An inverted U over student size, seen three times in one classification study, but on win counts chosen after the fact (64–6–42, p ≈ 0.04 unadjusted by my sign test). In forecasting, a well-controlled positive result where the student beats its teacher and a teacher-free control fails to reproduce the gain; its own theorem is the blended-target identity. In foundation-model distillation, most of the gain is in-domain training and distillation adds 3–5%.
- **Why recorded here at this length:** Yash asked for findings to be written in this file in full (N-020), not only pointed to.
- **When:** 2026-10-06 IST.
- **Where:** the closing section of each part file; `literature-review/00-synthesis.md` §1, §5, §6; `decision-log.md` F-012.

### N-035 — Synthesis rewritten as version 3; plan to v1.3; problem statement to v0.4
- **What we did:**
  1. Rewrote `00-synthesis.md`: twelve bottom-line statements; the side-by-side table with MDER added; the three-papers table with the thesis's seeds; a new table of teacher-free rows; a table of irregularities in the primary tables; reference numbers for seed noise and for what tuned models reach; fourteen cross-cutting findings; hypotheses H1–H8; the design additions in five groups with tiers; a table of withdrawn or corrected claims.
  2. Changed the plan to v1.3 (list in `decision-log.md` D-024): five teacher-free arms on all subsets; a label-derived twin for nine teacher-using losses on FD001 and FD003; diagnostics logged for every run; four boundary axes on FD001/FD002; gates G3 and G4 reworded; protocol rules (both test conventions, no refit, MSE baseline, batch composition, what a seed controls); a tree ensemble, an MLP and a cycle-index control; three pre-specified analyses.
  3. Changed the problem statement to v0.4: a sixth weakness in the motivation, RQ2c, H7, H8.
  4. Updated part 9 (Ren read; Cao still missing; reading method), five rows of `literature-matrix.csv`, the `past-papers/` README, `verification-record.md` (§7: eleven corrections E18–E28, numbers computed by us, values read from images, checks), and `decision-log.md` (F-012, D-023 to D-026).
  5. Deleted `literature-review/01x-in-depth-rewrite-IN-PROGRESS.md` after its four reviews were in part 1.
- **What it costs:** about 890 more runs. Total about 5,100 runs, 340 GPU-hours, 11.3 quota-weeks at 4 minutes per run. That per-run figure is an upper estimate for small students and is still not measured; the weekly quota is still assumed to be 30 hours. Timeline 17 weeks (was 15).
- **Why this way:** Each addition answers a specific observation in a specific paper (the plan names the review beside each). The additions are tiered so that the expensive part of the grid does not grow much: tier A adds 320 runs on all subsets for the question that is now a headline; tier B adds about 570 runs centred on FD001, the cheapest subset; tier C is recorded and not costed. Diagnostics are logging, not runs.
- **Alternatives and why not:**
  - *Every twin on all four subsets.* Not done: 360 more runs, and only the relational pair has a prediction that differs by subset.
  - *Drop the twins, keep the five teacher-free arms.* Not done: the twins are what tell "the teacher's content matters" from "the shape of the loss regularises", method by method.
  - *Add KDnet-RUL's adversarial stage, CAKD's contrastive stage and the reinforcement-learned selector to the core.* Still deferred: each paper's own table contains the cheap rows that decide the question first, and the three-seed thesis table suggests the expensive methods' differences are within noise.
  - *Keep gate G3 as "match the published number".* Not done: an honest re-run of a published model was 0.9–2.1 worse (review 3.3); a band with the cause recorded is the testable version.
  - *Leave the plan unchanged until the protocol is written.* Not done: the seed rule, the no-refit rule and the diagnostics list have to exist before the harness is designed.
  - *Refit on training + validation engines before testing.* Not done (decision D-025): it would need teachers refitted too; all arms are treated alike.
- **Open items for Yash:** (1) Cao et al. 2024 (DOI 10.1109/JIOT.2024.3404112) — the file added on 2026-10-06 was Ren et al. 2023. (2) The Kaggle weekly quota and session limit as shown on the account. (3) Agreement that "most of the gain does not need a larger teacher" is an acceptable headline if H7 holds. (4) A co-author for the protocol sign-off at G2.
- **Also noted:** the five non-paper files recorded earlier in `past-papers/` are no longer there; I did not remove them.
- **When:** 2026-10-06 IST.
- **Where:** `literature-review/00-synthesis.md`, `09-…`; `plan-of-action.md` v1.3; `problem-statement.md` v0.4; `literature-matrix.csv`; `past-papers/README.md`; `verification-record.md` §7; `decision-log.md` F-012, D-023–D-026.

### N-036 — New constraints from Yash: one-week deadline, 30 GPU-hours, Cao et al. unobtainable
- **What we found:** Yash reports (1) Cao et al. 2024 could not be found anywhere; (2) the deadline is about one week; (3) 30 GPU-hours are available on Kaggle. Whether the 30 hours is the whole budget or one week's quota comes to the same thing with a one-week deadline.
- **What this does:** Plan v1.3 (about 5,100 runs, 340 GPU-hours, 17 weeks) cannot be carried out. It needs roughly eleven times the compute and seventeen times the calendar time. No code, protocol file or result exists yet; the work so far is the literature review, the problem statement and the plan.
- **What we did:** Summarised the standing for Yash and recommended a one-week core (not yet agreed): one teacher–student pair (the KDnet-RUL LSTM → 8,949-weight CNN), two subsets (FD001 and FD004), ten paired seeds, a tuned student alone, output distillation, attention transfer, and three teacher-free arms; about 250–300 runs. The boundary analysis, size sweep, twins, N-CMAPSS and the deployment table are dropped or left as future work. Cao et al. is to be stated as not read.
- **Why this way:** With one week, the only claim that can be both run and defended is the narrow one the literature review supports best: tuned twin versus distillation versus teacher-free arms, with seeds, on the pair that three papers disagree about.
- **Alternatives and why not:** (a) Cut seeds to cover four subsets — not recommended; differences of interest are 0.1–0.8 RMSE against seed noise of 0.2–0.7, and seeds are what the literature lacks. (b) Submit the literature review alone as a survey or position paper — a fallback if the harness is not working by day 3. (c) Keep the full plan and ask for an extension — Yash's call.
- **Open:** Yash to confirm the cut, the venue and its format, and whether the deadline is for a full paper or a report.
- **When:** 2026-10-06 IST.
- **Where:** this entry; `plan-of-action.md` v1.3 is not yet revised.

### N-037 — Yash fixes the subsets to FD001 and FD002; raises Transformer-to-Transformer as the pair
- **What we found:** Yash: "datasets to do are fd001 and fd002 only for now, also, it is transformer-to-transformer kd i guess". The first is a decision. The second is phrased as a guess, so it is treated as open until confirmed.
- **Where the record stands on Transformer-to-Transformer:** it was the headline of the original (archived) proposal. Decision D-004 (2026-10-05) made it one cell of the study, because A-DDF already contains a Transformer-to-pruned-Transformer experiment (F-003), so "first" cannot be claimed. `problem-statement.md` §3 says the same. The one-week core recommended in N-036 used the LSTM → CNN pair, not a Transformer pair.
- **What we did:** Replaced FD004 by FD002 in the recommended core (FD002 is where the published student-alone numbers disagree most: 17.03 / 15.88 / 16.15, and where normalisation is worth 4.39 RMSE). Set out for Yash what a Transformer pair gains and risks, and recommended: Transformer → small Transformer as the main pair with the full set of arms, plus the LSTM → CNN pair with three arms only (teacher, student alone, output distillation) as the anchor to published numbers; about 270 runs.
- **Why this way:** A Transformer pair has no published student-alone or distilled numbers to replicate (A-DDF's are in a figure: teacher about 15.2 / 17.6, pruned student about 16.3 / 17.8 on FD001 / FD002, read by eye), and under equal tuning Transformers trail an MLP and an LSTM (review 3.5), so the pair may have no gap. The anchor pair keeps the link to the three-paper instability table, which is the strongest motivation we have.
- **Alternatives and why not:** (a) Transformer pair only — viable and cheaper, but loses the replication link; (b) LSTM → CNN only — strongest evidence line, but drops the family the project started from; (c) both pairs with all arms — about 400 runs, at the edge of 30 GPU-hours on an unmeasured per-run time.
- **Open:** Yash to confirm the pair.
- **When:** 2026-10-06 IST.
- **Where:** this entry; plan and problem statement not yet revised.

### N-038 — The capstone's registered title and description settle the pair and the deliverables
- **What we found:** Yash supplied the capstone's title and description. Title: "Optimized Transformer-Based RUL Prediction via Knowledge Distillation". Description: develop an optimised Transformer-based RUL model using knowledge distillation; evaluate the trade-off between accuracy and efficiency by comparing RMSE, model size and inference time at different compression levels; goal is reliable, lightweight RUL models.
- **What this settles:** (1) The models are Transformers; the teacher and the students are both Transformers. This reverses, for the capstone, decision D-004 (Transformer-to-Transformer as one cell among several families). (2) The required output is a table and plot of RMSE, model size and inference time across several student sizes ("compression levels"). (3) The LSTM → CNN anchor recommended in N-037 is outside the title and is dropped unless hours are left over.
- **What we recommended to Yash (not yet confirmed):** one Transformer teacher; three or four smaller Transformer students; each student trained alone (properly tuned) and with distillation (copying the teacher's output; copying its attention); one no-teacher arm at one size; FD001 and FD002; five repeats to start, raised to ten if GPU hours remain; inference time measured on CPU. About 200 runs.
- **Why this way:** It delivers exactly what the description asks for, and the "student trained alone at every size" column, which the description does not forbid and any examiner would ask for, is where the critical findings of the literature review enter. The question-framed study (does distillation help at all?) becomes the honest-evaluation part of the capstone instead of its title.
- **Alternatives and why not:** (a) Keep the re-evaluation title and argue the capstone title is outdated — not ours to change in a week. (b) Report only distilled students, as the description literally reads — rejected: without the student-alone column the trade-off table cannot show what distillation contributed, and the review shows that is the weak point of the whole literature. (c) Ten repeats from the start — about 330 runs; risky on an unmeasured run time, so start at five and top up.
- **Consequence for claims:** if distillation adds little over the tuned student alone, the capstone still delivers its trade-off table; the report says plainly how much of each small model's accuracy came from distillation.
- **When:** 2026-10-06 IST.
- **Where:** this entry; `problem-statement.md` and `plan-of-action.md` to be rewritten to the capstone scope once Yash confirms.

### N-039 — Exact one-week specification proposed to Yash (awaiting go-ahead)
- **What we did:** At Yash's request ("surgically tell what to be done, how exactly, what are the expected results, design choices, and reasoning"), wrote out the full specification in the conversation. Nothing has been run.
- **The specification, in brief:**
  - *Data:* FD001, FD002; 14 sensors; window 30; RUL cap 125, target divided by 125; z-score from training engines, per operating condition on FD002; 80/20 split by engine, redrawn per repeat; official test set, last window per engine, opened once at the end.
  - *Models:* Transformer encoders. Teacher about 100k weights (width 64, 3 layers, 4 heads). Students about 19k, 5k, 3k and 1k weights (widths 32/16/16/8; layers 2/2/1/1). Exact counts printed by the code.
  - *Arms per student:* (1) alone; (2) output distillation, loss = (1−α)·MSE to label + α·MSE to teacher; (3) output + attention distillation, adding β·MSE between head-averaged last-layer attention maps (30×30 in every model, so no adapter). Plus one no-teacher check at the 5k size (born-again).
  - *Training:* AdamW, batch 256, up to 60 epochs, early stopping (patience 10) on validation RMSE.
  - *Tuning:* four trial settings for every arm at every size, one repeat, chosen on validation only.
  - *Repeats:* five to start (same split for teacher and its students), raised to ten if hours remain.
  - *Measurements:* test RMSE (mean ± sd), NASA score (secondary), weight count, saved file size, single-thread CPU time for one prediction (median of 200 after 50 warm-ups, five rounds).
  - *Size:* about 245 runs.
  - *Check before the grid:* time one run; teacher must land near published levels (about 12–14.5 on FD001, 13–17 on FD002); an FD002 score near 30 means a normalisation bug.
- **Expected results (predictions, stated before any run):** teacher about 12.5–14 (FD001) and 14–17 (FD002); the 19k and 5k students alone within about 1 RMSE of the teacher; the 1k student 1–3 worse; output distillation within about ±0.3 of the student alone; attention distillation 0–0.8 better at the smallest sizes at most; the no-teacher check close to output distillation; file size 5–100 times smaller; speed gain much smaller than size gain.
- **Why this way:** each choice is the one the literature review found defensible (engine-level split, per-condition normalisation, validation-only selection, equal tuning for every arm, repeats) or the cheapest that satisfies the capstone description (several sizes, three measured quantities). Attention maps were chosen as the feature-level signal because they have the same shape in every model size.
- **Alternatives and why not:** ten repeats from the start (about 330 runs, risky on untimed runs); feature-map matching with adapters (needs extra layers and tuning); pruning or quantisation as compression levels (the title says distillation; left as future work); all four subsets (Yash fixed two).
- **Known limit:** with five repeats, differences under roughly 0.5 RMSE cannot be told from luck; the report will say so.
- **When:** 2026-10-06 IST.
- **Where:** this entry; the conversation. To be turned into `protocol.md` and the rewritten plan on go-ahead.

### N-040 — Wrote `training-protocol.md` v1.0
- **What we did:** At Yash's request, wrote a strict training protocol that fixes every step before any code runs, with the reason beside each choice. Yash fixed the reported quantities to six: `rmse`, `score`, `params`, `size_mb`, `flops`, `inference_ms`, and asked that "speed is on a CPU, not a real embedded chip" not be listed as a limitation.
- **What changed from the specification in N-039:**
  1. *One RMSE, not two.* Test truth is capped at 125 and predictions are clipped to [0, 125]. The earlier rule of reporting both capped and uncapped RMSE is dropped because the report has one `rmse` column.
  2. *Tuning made exact.* The student alone and the teacher get 8 trials (learning rate × dropout, then a weight-decay sweep). Each distilled arm inherits those settings and gets 4 trials of its own (α; then β). Seed 0 only; settings then frozen and hashed.
  3. *Attention loss defined:* KL divergence between head-averaged last-block attention rows of teacher and student (30 × 30 in every model).
  4. *Padding fixed:* windows from cycle 20 onward, left-padded with the first row, in training, validation and test alike.
  5. *Each cost quantity given one definition:* `flops` is 2 × an analytic count of multiply–accumulates, with the expected value for each model written down and unit-tested; `size_mb` is the saved 32-bit state file; `inference_ms` is batch 1, one CPU thread, median of 1,000 calls, five rounds.
  6. *Exact model sizes computed:* 103,489 / 18,625 / 5,217 / 2,993 / 985 weights.
  7. *Gates, budget rule and cut order written down;* wording of conclusions fixed in advance (a difference counts as "helps" only at ≤ −0.3 RMSE with an interval excluding 0).
- **Why this way:** Yash asked for no open gaps. Each ambiguous point seen in the literature (which RMSE, which FLOPs counter, what a seed controls, how tuning effort is divided, how short test engines are handled) is a place where time would be lost later or a result could be questioned.
- **Alternatives and why not:**
  - *A FLOPs profiling library.* Not used: they disagree with one another and miscount attention; a formula can be checked.
  - *Equal trial counts with separate learning-rate searches for the distilled arms.* Not used: more runs, and inheriting the baseline's settings gives distillation the benefit of the doubt, which makes a "no effect" finding harder to dismiss.
  - *Selecting on one window per validation engine (test-like).* Not used: 20 samples is too noisy to select on.
  - *Feature-map matching.* Not used: needs adapters with their own settings.
  - *GPU timing.* Not used: at this size it measures launch overhead.
- **Run count:** about 285 (about 255 after reuse of seed-0 runs). Budget decision is made after timing two runs; six of the 30 GPU-hours are held in reserve.
- **Supersedes:** `plan-of-action.md` v1.3 for the capstone week (that file still describes the full study and is left as it is).
- **When:** 2026-10-06 IST.
- **Where:** `training-protocol.md`.

### N-041 — Harness written and tested; Kaggle runner built (Yash said "start")
- **What we did:**
  1. Wrote the code in a new folder, `code/`, with nothing taken from the archive: `rulkd/data.py` (loading, regime key, engine split, per-regime scaling, windows and padding), `rulkd/model.py` (the Transformer at five sizes, parameter and multiply–accumulate formulas), `rulkd/train.py` (one training run for every arm; never opens a test file), `rulkd/grid.py` (tuning, sanity gate, freezing of settings with a hash, final runs; every run skipped if its result file exists), `rulkd/evaluate_test.py` (test set, refuses to run twice), `rulkd/costs.py` (`params`, `size_mb`, `flops`, `inference_ms`), `rulkd/report.py` (Table 1, Table 2, two plots, verdict wording), `tests/test_protocol.py`.
  2. Ran the unit tests of protocol §12 on this machine against the C-MAPSS copy in `Downloads/archive/CMaps`: 16 passed (the ten protocol tests, some parametrised, plus one that runs every distilled arm for an epoch).
  3. Built `code/kaggle_run.ipynb` with `make_kaggle_notebook.py`. The notebook carries the source files, finds the data under `/kaggle/input`, restores results from an earlier version if one is attached, runs the tests, then the grid.
  4. Started one full teacher run on FD001 on this machine's CPU as a learning and sanity check, writing to `local-check/` (kept apart from real results, which will all come from the Kaggle GPU).
- **What we found:**
  - The data facts the protocol had stated from memory are correct: 20,631 / 13,096 / 53,759 / 33,991 rows; 100 / 100 / 260 / 259 engines; 1 and 6 regimes; no test engine shorter than 20 cycles.
  - Seed-0 split sizes: FD001 14,820 training and 3,911 validation windows; FD002 39,021 and 9,798. About a third of training windows are at the cap (32.8% and 33.5%).
  - A constant predictor scores 41.9 and 41.8 validation RMSE.
  - Parameter counts and multiply–accumulate counts from the code equal the protocol's table for all five models.
  - Cost measurement works; first local reading (taken while training was running on the same CPU, so not a result): about 3.3 ms for the teacher down to about 0.8 ms for student `D`.
  - The teacher learns: validation RMSE 20.6, 17.4, 16.4, 14.8 over the first four epochs on FD001, already under the gate limit of 18. The run was still going when this entry was written.
- **One change to the protocol, made before any tuning run:** result files are named without the stage, so a seed-0 final run identical to a tuning run is reused automatically (protocol §16).
- **Why this way:** One training function for every arm, so no arm can get different treatment by accident. Whole dataset held on the device and batched by index, because the models are tiny and data loading would otherwise dominate. A single notebook, because Yash has no repository to clone from and a notebook can be run as a background commit on Kaggle for up to a full session.
- **Alternatives and why not:** (a) Push the code to Kaggle with the command-line tool found on this machine — not done without asking; it uploads to an external service under Yash's account. (b) Run the experiment on this machine's CPU — about a minute or more per epoch for the teacher; far too slow for 285 runs. (c) `torch.nn.TransformerEncoder` — not used; it does not return attention maps.
- **Result of the local check (added when it finished):**
  - Teacher `T`, FD001, seed 0, learning rate 1e-3, dropout 0, weight decay 1e-4: best validation RMSE **14.83 at epoch 4**; stopped at epoch 14; 324 s on CPU (about 23 s per epoch). It passes the sanity gate (limit 18; half the constant predictor is 20.9).
  - It over-fits quickly: training RMSE fell to 4.1 by epoch 14 while validation rose to 16.9. The best epoch came one epoch after warm-up ended. With this setting, early stopping is doing the regularising.
  - Student `B`, FD002, seed 0, same settings, 8 epochs only: validation 16.39 at epoch 6, training RMSE 14.8 — no over-fitting. Per-regime scaling works (nowhere near the 28–30 that a scaling fault produces).
  - *What this suggests, from one setting each and not a result:* the teacher may end up no better than the students, which the protocol would report as "nothing to distil". The tuning grid's lower learning rate, dropout 0.1 and weight decay up to 1e-2 are the settings that could change this. The protocol was not altered on the strength of this one curve.
- **Open:** real seconds per run on the Kaggle GPU (protocol §11 step 2), which decides between five and ten seeds or the cuts of §13.

### N-042 — Teacher over-fitting: protocol amended to v1.1 (Yash: "do whatever is best")
- **What we found:** Yash asked how to avoid the teacher over-fitting seen in the archived work. The archive's record (`findings-archived-work.txt` §5.6): a 103k teacher on FD001 reached validation 13.2 at epoch 9 and then 17.5; the best checkpoint of every teacher run fell between epochs 4 and 17; raising dropout to 0.4 hid the gap between training and validation error without improving validation; dropout sat directly before the output layer; training error with dropout off was never logged. The local check of N-041 shows the same shape for the new teacher at learning rate 1e-3 without dropout (best 14.83 at epoch 4; training RMSE 4.1 by epoch 14).
- **What we did:**
  1. Widened the first tuning step for **every** model from 2 × 2 to 3 × 3: learning rate {1e-3, 3e-4, 1e-4} × dropout {0.0, 0.1, 0.3}; then the weight-decay sweep as before. Twelve trials for the teacher and for each student alone.
  2. Added `train_rmse_eval`: the training RMSE of the kept (best-epoch) model with dropout off, written to every result file and printed in the log.
  3. Protocol to v1.1 with a change-log entry; tests re-run; notebook rebuilt. Planned runs about 325 (about 295 after reuse).
  4. Removed the temporary `local-check/` output so no CPU result can be mistaken for a real one.
- **Why this way:** The saved model is already the best-validation epoch, so over-fitting after that point does no harm; what matters is whether the teacher's best validation score beats the students'. A slower learning rate and more dropout are the standard ways to give a large model on 80 engines a fair chance, and offering them to all models keeps the comparison fair. The validation score, not the look of the curves, decides.
- **Alternatives and why not:**
  - *Dropout of 0.4 or more.* Not offered: that is what masked the problem in the archive.
  - *Remedies for the teacher only* (augmentation, a special schedule). Not done: it breaks the rule of one recipe for all models.
  - *A smaller teacher.* Not done yet: if the 100k model cannot beat the 19k one after fair tuning, that is itself the finding ("nothing to distil"), and the trade-off table still stands.
  - *An ensemble of several teachers per split.* The one remedy that reliably gives a better teacher; held back because it multiplies teacher runs. To be considered after the tuning results are in.
  - *Input noise for all models.* Plausible; not added, to keep the number of moving parts down in a one-week run.
- **When:** 2026-10-06 IST.
- **Where:** `training-protocol.md` v1.1 (§6, §7, §13, §16); `code/rulkd/grid.py`, `train.py`; `code/kaggle_run.ipynb`.
- **When:** 2026-10-06 IST.
- **Where:** `code/`; `training-protocol.md` §16; `local-check/` (temporary check output).

### N-043 — Session resumed after a 15-day gap; status check, nothing run
- **What we did:** Yash returned after a long break and asked for the deliverables, where the work stands, and the standing working rules. Read the memory notes, `problem-statement.md`, `training-protocol.md` v1.1, `plan-of-action.md` headings, `findings-archived-work.txt` §0–1, `decision-log.md` headings, N-036 to N-042, and checked `code/` for results.
- **What we found:** (1) No experiment has been run. `code/kaggle_run.ipynb` has no saved outputs, there is no results folder in `rul-kd/`, and no file in `rul-kd/` is newer than 2026-10-06 apart from this log. The only training ever done is the CPU sanity check of N-041, whose output was deleted on purpose (N-042). (2) The one-week deadline stated in N-036 (about 2026-10-13) has passed; today is 2026-10-21. (3) `C:\Users\YASH\OneDrive\Desktop\CLAUDE.md` describes an unrelated project (AirStay, an Airbnb clone) and is loaded into every session started under the Desktop folder; it does not apply here.
- **Why this way:** A status summary only; no decision about the experiment was taken.
- **Open:** Yash to give the new deadline, confirm the Kaggle GPU-hours still available, and say whether to start the run (protocol §11 step 2: timing runs on the Kaggle GPU).
- **When:** 2026-10-21 IST.
- **Where:** this entry only.

### N-044 — Go-ahead: 72-hour deadline, full Kaggle quota; run the protocol on Kaggle
- **What we found:** Yash (2026-10-21): new deadline about 72 hours (about 2026-10-24); the full Kaggle GPU quota is available (Kaggle's standard weekly allowance, 30 h at the time of N-036; not re-checked); "go ahead for the work".
- **What we did:** Took this as approval to push notebooks to Kaggle under Yash's account (`ashdev07`) as **private** kernels. The Kaggle command-line tool on this machine (`python -m kaggle`, version 2.2.4) is signed in. Data source: the public Kaggle dataset `behrad3d/nasa-cmaps` (the same copy as the local `Downloads/archive/CMaps` used for the unit tests); the loader's row and engine checks (protocol §2.1) guard against a wrong copy.
- **Order:** protocol §11 as written. Step 2 (timing T and D on each dataset on the Kaggle GPU) first, then the projection of §13 decides five or ten seeds, then tuning and final runs, then the single test evaluation, cost measurement and report.
- **Why this way:** the protocol fixed this order before any run; skipping the timing step would mean guessing the seed count on a 12-hour session limit, and a session killed by the limit can lose its output.
- **Alternatives and why not:** (a) launch the whole grid at once with ten seeds — saves about 20 minutes but risks a killed session with nothing saved; (b) run on this machine's CPU — about 23 s per teacher epoch (N-041), far too slow for about 325 runs in 72 hours; (c) upload our own copy of the data as a private dataset — a second upload for no gain, since the public copy is checked by the loader.
- **When:** 2026-10-21 IST.
- **Where:** this entry; `code/` (Kaggle runner).

### N-045 — Harness additions for Kaggle; timing kernel pushed
- **What we did:** (1) Added a timing stage (protocol §11 step 2) and a time guard (`--max-hours`) to `code/rulkd/grid.py`; moved the per-batch training-loss sum onto the GPU in `train.py`. (2) `make_kaggle_notebook.py` now writes a ready-to-push Kaggle kernel folder `code/kaggle/<slug>/` (notebook + `kernel-metadata.json`: private, GPU, internet off, dataset `behrad3d/nasa-cmaps`, earlier kernels' outputs attached with `--after`). (3) Unit tests: 16 passed locally; a one-epoch smoke test of the timing stage and the time guard passed (output in a temporary folder, deleted, not a result). (4) Pushed `ashdev07/rulkd-timing` version 1, asking for a T4 GPU.
- **What we found:** Kaggle quota on 2026-10-21: 30.0 GPU-hours remaining, refreshed on 2026-10-24 00:00 (so about 60 GPU-hours fall inside the 72-hour deadline).
- **Why this way:** A Kaggle commit run is limited to 12 hours, and a run killed at the limit may save nothing; the guard stops starting new runs in time. Timing first is protocol §11. The timing runs are the first tuning trials, so no GPU time is wasted.
- **Alternatives and why not:** (a) checkpoint inside a run instead of between runs — a single run lasts minutes, so between-run granularity loses little and needs no new code path; (b) leave the per-batch copy — harmless for results but makes the GPU wait at every one of about 150 steps per epoch.
- **Recorded in:** `training-protocol.md` §16 (dated 2026-10-21 row).
- **When:** 2026-10-21 IST.
- **Where:** `code/rulkd/grid.py`, `code/rulkd/train.py`, `code/make_kaggle_notebook.py`, `code/kaggle/rulkd-timing/`, `code/kaggle_run.ipynb` (rebuilt), `training-protocol.md` §16.

### N-046 — Timing on the Kaggle GPU (protocol §11 step 2): ten seeds
- **What we found:** Kernel `ashdev07/rulkd-timing` v2 on a Tesla T4, torch 2.11.0+cu128; all 16 unit tests passed on Kaggle. (Version 1 failed in 10 s because `%%writefile` refuses an empty cell, which the empty `rulkd/__init__.py` produced; the builder now writes a one-line comment for empty files.) Runs, all at learning rate 1e-3, dropout 0, weight decay 1e-4, seed 0:
  - FD001 teacher `T`: best validation RMSE **14.829** at epoch 4 of 14, training RMSE (dropout off) 10.85, 10 s (0.72 s/epoch). Same value as the CPU check of N-041 (14.83), so the code gives the same result on both devices.
  - FD001 student `D` (985 weights): validation **13.632** at epoch 41 of 51, training 12.05, 13 s (0.25 s/epoch).
  - FD002 teacher `T`: validation **18.305** at epoch 3 of 13, training 13.83, 19 s (1.49 s/epoch).
  - FD002 student `D`: validation **15.675** at epoch 29 of 39, training 14.88, 25 s (0.65 s/epoch).
  - Projection (§13) for five seeds: about 1.4 GPU-hours, at most 4.0 h if every run went to 60 epochs.
- **What we did:** Applied §13 as written: projected ≤ 12 h, so the final runs use **ten seeds (0–9)**. Launched kernel `ashdev07/rulkd-grid-1` with the timing kernel's output attached (its four runs are tuning trials and are reused), `--seeds 0..9 --max-hours 11`, tuning then final runs in one session. The test evaluation is **not** in this session; it runs separately once the validation results have been checked.
- **What this suggests (not a result, one setting each):** at this setting the 985-weight student beats the 103k teacher on validation on both datasets, by 1.2 (FD001) and 2.6 (FD002), because the teacher over-fits within 3–4 epochs. Whether tuning (lower learning rate, dropout up to 0.3, weight decay) closes this is exactly what step 1 of §7 tests. If it does not, protocol §14 labels those sizes "nothing to distil".
- **Why this way:** the rule for the seed count was fixed in advance; ten seeds narrow the intervals of Table 2, which the protocol's "≤ −0.3 RMSE" wording depends on. Keeping the test evaluation separate leaves time to look at the validation results (sanity gate, teacher gap) before anything opens the test files.
- **Alternatives and why not:** (a) more seeds than ten — not in the protocol; (b) test evaluation in the same session — saves one push but removes the chance to check the gate and the tuning output first.
- **When:** 2026-10-21 IST.
- **Where:** Kaggle kernels `ashdev07/rulkd-timing` (v2), `ashdev07/rulkd-grid-1`; `code/kaggle/`.

### N-047 — Verification pass; formal records brought up to date
- **What we did:** Yash asked whether the GPU was really configured and asked for the work to be validated and verified to journal standard, with every choice logged in its respective file; the Desktop `CLAUDE.md` files are to be ignored.
  1. GPU: proved from three independent sources (kernel log, `device` field of each result file, quota consumption).
  2. Wrote an independent re-implementation of the data pipeline, test preparation, NASA score and cost formulas from the protocol text and compared it with `rulkd`: 32 checks, all pass (one weak check named and not counted). Kept as `code/tests/verify_independent.py` (not collected by pytest; run by hand with the data folder and code folder as arguments).
  3. Re-ran the GPU run `FD001_D_alone_s0` on this machine's CPU: identical best epoch, stopping epoch and validation RMSE (13.631794); per-epoch difference at most 0.000003.
  4. Listed every code path that opens test files: only `evaluate_test.py`.
  5. Read the training, tuning and report code against protocol §5–§8 and §14: no discrepancy.
  6. `decision-log.md`: the capstone decisions of 2026-10-06 (N-036 to N-042) had never been entered there; added as D-027 to D-030, dated today and saying so, plus D-031 to D-034 and F-013 for 2026-10-21/22.
  7. `verification-record.md` §8 written.
- **What we found:** no defect. The harness reproduces its own results across devices, so "seed s" means one exact run and any result can be re-created.
- **Why this way:** an independent implementation catches errors that tests written alongside the code share with it; a cross-device rerun is the cheapest proof that a reported number is reproducible.
- **Alternatives and why not:** (a) a GPU-to-GPU rerun — less informative than CPU vs GPU, which differ in kernels and summation order; (b) reviewing the code only — a reading can miss what a second implementation exposes.
- **Where each kind of record lives (for review and debugging):** decisions and their reasons → `decision-log.md` (D-/F-/A-) and this file (N-); protocol changes → `training-protocol.md` §16; checks and their outcomes → `verification-record.md`; run-level detail → one JSON per run in the Kaggle output `results/` (settings, seed, every epoch's training and validation RMSE, device, versions, wall time) and the kernel logs.
- **When:** 2026-10-22 IST.
- **Where:** `decision-log.md`, `verification-record.md` §8, `code/tests/verify_independent.py`, this entry.

### N-048 — Grid kernel finished; local download interrupted
- **What we found:** Kernel `ashdev07/rulkd-grid-1` v1 finished with status COMPLETE on 2026-10-22. Downloading its output with `python -m kaggle kernels output ashdev07/rulkd-grid-1 -p kaggle-output/rulkd-grid-1` was stopped part-way by Claude Code because this machine ran critically low on memory (not a fault of the command or of the run). 341 files had arrived in `kaggle-output/rulkd-grid-1/results/`; the kernel log and the rest had not.
- **What we did:** Nothing further; the download is not restarted without Yash's go-ahead. The complete output stays on Kaggle, so nothing is lost. The partial folder must not be analysed as if complete; the download will be redone in full and its file count checked against the expected run list before any analysis.
- **When:** 2026-10-22 IST.
- **Where:** `kaggle-output/rulkd-grid-1/` (partial).

### N-049 — Grid complete; validation results: the tuned teacher is the worst model on both subsets
- **What we did:** Re-downloaded the full output of `ashdev07/rulkd-grid-1` v1 (Yash: "go") into `kaggle-output/rulkd-grid-1/`: 438 run files, each with its weights, plus `configs_frozen.json` and its hash; the kernel log is extracted to `run-log.txt`. Wrote `code/rulkd/validation_report.py` (reads result files only, never the test set) and saved its output to `kaggle-output/rulkd-grid-1/validation_report.txt`, with the per-run table in `validation_runs.csv`. **No test file has been opened.**
- **Completeness and provenance:** all 280 expected final runs (2 subsets × 10 seeds × 14 model–arm cells) present with weights; frozen-settings hash verified; every result file says `cuda`, torch 2.11.0+cu128; unit tests passed on Kaggle (16); 8 earlier results restored, 434 new runs, 172 min of session time; 2.89 GPU-hours summed over all runs.
- **Sanity gate:** passed. Seed-0 tuned teacher validation 14.06 on FD001 (limit 18; constant predictor 41.86) and 17.70 on FD002 (limit 22; constant 41.84).
- **Frozen settings:** FD001 T lr 1e-3, dropout 0.1, wd 1e-2. FD002 T lr 1e-3, dropout 0.3, wd 1e-4. Students: lr 1e-3 everywhere except FD002 A (3e-4); dropout 0.1 except FD001 B and FD002 C (0.3); wd 1e-2 for all students; α = 0.25 everywhere except FD001 A (0.75); β: FD001 A 3, B 1, C 0.3, D 0.1; FD002 A 0.1, B 0.1, C 0.3, D 0.1.
- **What we found 1 — the teacher has nothing to give (validation, ten seeds).** Mean validation RMSE (sd): FD001 T 15.67 (1.00), A 14.85 (0.67), B 15.01 (1.19), C 14.47 (1.30), D 13.98 (0.86). FD002 T 18.28 (0.80), A 17.34 (1.01), B 16.45 (0.64), C 16.59 (0.91), D 15.67 (0.77). Paired by seed, every student alone beats the teacher: FD001 by 0.82, 0.66, 1.20, 1.70 (teacher better in 3, 2, 2, 0 of 10 seeds); FD002 by 0.94, 1.83, 1.69, 2.61 (teacher better in 1, 0, 0, 0). Smaller is better, almost monotonically. By the rule of protocol §14 applied to validation, every size is "nothing to distil". The test-set label will be decided by the test numbers, which do not exist yet.
- **What we found 2 — the teacher's weakness is not a tuning artifact.** All 12 seed-0 teacher trials: FD001 validation 14.06–15.12, FD002 17.70–18.52; best epoch 3–16 in every trial, including learning rate 1e-4 and dropout 0.3. Training RMSE of the kept model 10.6–14.3 (FD001), 10.5–15.0 (FD002), against validation 14–18.5: the teacher fits the 80 (FD001) or 208 (FD002) training engines and does not generalise better than a model 105 times smaller.
- **What we found 3 — weight decay had almost no effect in this grid.** At the chosen learning rate and dropout, wd 0, 1e-4, 1e-3 and 1e-2 give FD001 teacher validation 14.07, 14.07, 14.07, 14.06 and FD002 17.70, 17.70, 17.70, 17.71. With AdamW's decoupled decay, shrinkage per step is lr × wd ≤ 1e-5, and the teacher stops within a few hundred steps, so the sweep could not regularise. This weakens the protocol's argument (§7, review 5.5) that the student-alone baseline had its regularisation searched: dropout and learning rate were searched, weight decay effectively was not. To be stated as a limitation; not changed now, since it applies equally to every arm.
- **What we found 4 — distillation from a worse teacher (validation, paired by seed, distilled minus alone; negative = better).** FD001 `kd_out`: A −0.07, B −0.24, C −0.19, D −0.13 (better in 6, 7, 7, 8 of 10). FD001 `kd_attn`: A +0.02, B −0.84 (10 of 10), C −0.54, D −0.49. FD001 `self` (B, teacher = the same-size student): −0.95 (9 of 10). FD002 `kd_out`: A −0.18, B −0.08, C +0.06, D +0.10. FD002 `kd_attn`: A −0.17, B −0.06, C −0.05, D +0.15. FD002 `self`: −0.19. Where distillation helps at all (FD001, sizes B–D), the teacher-free `self` arm helps as much or more, which points to regularisation rather than transfer of the teacher's knowledge, as hypothesised (problem statement H6/H7, protocol §15). These are validation numbers: α and β were chosen on seed 0's validation set and every run's checkpoint is chosen on its validation set, so they are optimistic, but equally for every arm.
- **What we found 5 — winner's curse in seed-0 tuning.** The seed-0 teacher scores 14.06 (FD001) but the ten-seed mean is 15.67; the split varies by seed, so the seed-0 figure was selected on its own noise. Ten seeds are what expose this.
- **Expected results (protocol §15) against validation:** "teacher 12.5–14 FD001, 14–17 FD002" — failed (15.67, 18.28; the test set uses one window per engine, so test values will differ). "A, B alone within about 1 of the teacher" — holds in size, wrong in sign. "D alone 1–3 worse than the teacher" — failed: D is 1.7–2.6 better. "`kd_out` minus `alone` within ±0.3" — holds (all within ±0.24). "`kd_attn` 0 to −0.8, mainly C and D" — roughly holds on FD001 (B −0.84, C −0.54, D −0.49), not on FD002. "`self` minus `kd_out` within ±0.3" — FD001 B: −0.72, failed; FD002 B: −0.10, holds.
- **Open, for Yash, before the test set is opened:** whether to add a stronger teacher (see N-050), or go to the test evaluation as the protocol stands.
- **When:** 2026-10-22 IST.
- **Where:** `kaggle-output/rulkd-grid-1/` (results, `run-log.txt`, `validation_report.txt`, `validation_runs.csv`); `code/rulkd/validation_report.py`.

### N-050 — Amendment A: what earlier work did about a weak teacher, and what we adopt
- **What Yash asked:** given the validation result of N-049, "check what the prev works had to solve a similar problem and do accordingly" (answer to the question: add ensemble teachers / large-teacher ensemble only / go to test as is).
- **What we did:** Re-read in full Part 6 of the review (`literature-review/06-when-distillation-works.md`: Stanton 2021, Cho 2019, Beyer 2022, Mirzadeh 2020, Hinton 2015, Guo 2024, Busbridge 2025), review 1.6 (Kurnianingsih 2026) in full, and searched Parts 0, 1, 3, 5 and 8 and `findings-archived-work.txt` for every passage on weak, over-fitted or no-better teachers and on ensembles.
- **What we found (what earlier work did):**
  1. *Ensemble teacher.* Hinton et al. (6.5): a single acoustic model 58.9% frame accuracy, ensemble of ten 61.1%, single model distilled from the ensemble 60.8% — over 80% of the ensemble's gain kept, same architecture, no size gap. RUL: a uniform average of teachers reaches 13.60 on FD001 against 13.82 for standard KD from the best single teacher (1.7); in MDER (1.11) the teacher-free arm and teacher averaging carry most of the gain. C-MAPSS: averaging six DAST runs changes RMSE by −3.4 to +1.8 against the best single run, better in 9 of 12 cells (3.3). Caution: on N-CMAPSS five networks gain only 1.4% over one (3.6), so the ensemble's gap over a member must be reported first. The archive's 3-teacher ensemble did not help on FD003 (single seed; `findings-archived-work.txt` §5.4).
  2. *Teacher-free counterpart.* Cho and Hariharan (6.2): five self-distilled generations ensembled lose to five independent models ensembled (ResNet-8: 12.79% against 10.18% error). Hinton et al. (6.5): for an ensemble teacher, the matched control is an ensemble of students.
  3. *More data than the student.* Hinton et al. (6.5): trained on 3% of the speech data, hard targets give 44.5% test accuracy, soft targets from the full-data model 57.0%. Busbridge et al. (6.7): "supervised learning always outperforms distillation given enough student compute or tokens"; distillation pays below a student-size-dependent data threshold; a student can outperform a weak teacher; the teacher matters only through its own loss.
  4. *Early-stopped teachers* help (6.2: every early-stopped teacher gave a better student than the best fully trained one, e.g. 7.85–8.05% against 8.30–8.76% error) — our kept teacher already is its best-validation epoch, 3–5.
  5. *Teacher assistant* (6.4) — gains are best-of-120 on test; under five seeds, large→medium→small 7.99 ± 0.24 against 8.03 ± 0.14 direct (6.2): no effect.
  6. *Function matching* (6.3) — reaches the teacher only with a teacher pre-trained on 14 million outside images and 10⁴–10⁶ epochs.
  7. *Kurnianingsih et al.* (1.6) — the published null with a teacher gap of 0.37; our review's verdict was that it "tests distillation where there is nothing to distil" and "says nothing about a pair with a real gap". Stopping now would repeat that design.
  8. *Our own plan v1.3* already required an ensemble-teacher arm and an ensemble-of-students arm (tier A), a data-fraction axis (from 6.5/6.7), and the "no-gap pair" label (gate G4).
- **What we did next:** Wrote Amendment A into `training-protocol.md` (§16 row, new §17, expected results §17.4) and decision log D-035 before writing any code or running anything: A1 ensemble teachers `ET` (five teachers) and `ES_m` (five students of size m) with `kd_out`/`kd_attn` from each, ensembles also scored directly; A2 students on 25% and 50% of training engines with the full-data teacher. Frozen settings, nothing tuned, test still closed.
- **Why this way:** these are the two conditions under which the literature reports distillation working, each with the control that tells whether the teacher's size or the ensembling/data did the work. Running both turns the paper from "nothing to distil" into a boundary result: when, on C-MAPSS, a Transformer teacher has anything to give.
- **Alternatives and why not:** large-teacher ensemble only — cheaper but cannot say whether size mattered; going to test as is — fastest but repeats the no-gap design we criticised; the rest as in D-035.
- **Open risk:** frozen settings were tuned on the full data; for students with 25% of the engines they may be off. Applied equally to all arms within a fraction, so the within-fraction comparison stays fair; reported as a limitation.
- **When:** 2026-10-22 IST.
- **Where:** `training-protocol.md` §16–§17; `decision-log.md` D-035; this entry.

### N-051 — Amendment A implemented, tested and launched
- **What we did:**
  1. `code/rulkd/train.py`: optional settings `init` (initialisation seed of an ensemble member) and `frac` (fraction of training engines). They are added to the run-name hash only when set, so every main-grid run keeps its name; checked by recomputing the names of all 438 downloaded result files (0 changed) and by unit test 12, which pins the name `FD001_D_alone_s0_0ef253d5` of a real Kaggle run. A teacher can be several run names joined by `+`; `Ensemble` averages their outputs and their head-averaged last-block attention maps; every member must share the student's dataset and split (asserted).
  2. `code/rulkd/data.py`: `engine_fraction` takes the first ⌈f·n⌉ engines of a permutation (seed 2000 + s) of the training engines; validation engines and scaling statistics stay those of the full split.
  3. `code/rulkd/amend.py`: the run plan in the order of protocol §17.3, the list of expected table rows (ensembles scored directly have arm `ensemble`), the same time guard as the grid.
  4. `code/rulkd/grid.py`: the run log now shows `init`, `frac` and the number of teacher members, for debugging.
  5. `code/make_kaggle_notebook.py`: ships `amend.py` and `validation_report.py`; `--module amend`.
  6. Tests 13–16: fraction sizes (20 and 40 engines on FD001), subset of the full split, nested (25% ⊂ 50%), deterministic, validation and scaling unchanged; ensemble of identical models equals the model; ensemble attention rows sum to 1; ensemble-teacher `kd_out`/`kd_attn` and fraction runs train; `init` changes the model but not the split; plan size 1,300 with unique names, and every expected row's run (or ensemble member) is in the plan. All 21 tests pass on this machine.
  7. Dry run on the real results folder: 1,300 planned, 100 already done, 1,200 to run, matching §17.3.
  8. Pushed `ashdev07/rulkd-amend-1` v1 (private, T4, `rulkd-grid-1` output attached, seeds 0–9, `--max-hours 11`).
- **Why this way:** reuse every main-grid run (the five-member ensembles include the main run of each seed as member 0), keep names stable so nothing is retrained by accident, and keep one training function for all conditions.
- **Alternatives and why not:** (a) a separate training script for ensembles — two code paths could drift; (b) pre-computing ensemble targets once — would freeze teacher outputs and not allow attention averaging per batch; computing them on the fly matches the main grid's teacher handling exactly.
- **When:** 2026-10-22 IST.
- **Where:** `code/rulkd/{train,data,amend,grid}.py`, `code/tests/test_protocol.py`, `code/make_kaggle_notebook.py`, `code/kaggle/rulkd-amend-1/`; `training-protocol.md` §16; `decision-log.md` D-036.

### N-052 — Evaluation, costs and report extended for Amendment A; full pipeline rehearsed
- **What we did:** Extended `evaluate_test.py` (both conditions in one pass, ensembles scored directly, refuses while anything is missing, atomic write), `costs.py` (ensembles measured as deployed), `report.py` (condition column; Table 2 with the right baseline and teacher per condition; new Table 3 of ensemble gaps; four figures). Rehearsed the whole pipeline end to end in a throwaway folder (`<scratchpad>/rehearsal`, 1-epoch runs, gate disabled — not results). Checked ensemble scoring against a hand computation. Looked at the figures and fixed two layout defects. Details and numbers in `verification-record.md` §8.6.
- **What we found:** No defect in the pipeline. The rehearsal's odd-looking ensemble scores (a 5-student ensemble worse than member 0) come from 1-epoch members that are far off (unclipped member errors up to 126); the hand computation and Jensen's inequality confirm the code.
- **Why this way:** the test set is opened once; a crash or a wrong table after that cannot be repaired honestly, so every stage after training was exercised first on disposable data.
- **Figure design:** reference categorical palette validated with the dataviz validator (pass; low contrast for three colours, so marker shapes also carry the arm, and all numbers are in CSV tables); one y-axis per panel; thin lines; recessive grid; figure-level legend.
- **When:** 2026-10-22 IST.
- **Where:** `code/rulkd/{evaluate_test,costs,report}.py`; `verification-record.md` §8.6; `training-protocol.md` §16.

### N-053 — Paper draft started while the amendment runs
- **What we did:** Wrote `paper/draft.md`: title, introduction, related work, full method (summarised from the protocol), verification, the known validation results of the main grid, limitations, reproducibility, references. Abstract, results, discussion are marked [PENDING] until the test evaluation. Re-checked every literature number in the draft against the review files; corrected two statements before saving them as final: (1) the founding paper's teacher-free gains are two separate arms — moving-average self-teacher 40% / 54% of the gap on FD001 / FD002, and five self-distilled generations ensembled 77% / 96% on FD002 / FD004 (review 1.1) — not one "born-again and generation-wise" figure; (2) the systematic review (1.10) supports "nine RUL studies in ten years; calls for standardised evaluation and regression-specific mechanisms", not the claim about single-run reporting I first wrote.
- **What remains unread and is flagged in the draft:** the C-MAPSS source paper (Saxena et al.) — must be obtained and read before it is cited; Cao et al. 2024 and Zheng et al. 2025 — abstracts only.
- **Why this way:** the GPU run takes hours; methods and related work do not depend on its outcome, and writing them now leaves the remaining time for results and discussion.
- **Open for Yash:** target venue and format (journal or conference template, page limit), author list and affiliations, whether the code and records will be made public (and where).
- **When:** 2026-10-22 IST.
- **Where:** `paper/draft.md`.

### N-054 — Amendment output fetched through a one-file pack, checked byte for byte
- **What we did:** `rulkd-amend-1` finished (COMPLETE, 1,200 new runs in 427.7 min, no time-guard stop). The normal `kaggle kernels output` download fetched files one request at a time (about 750 of 3,300 after 25 minutes, roughly 3 h projected), so it was stopped and replaced by a CPU-only private script kernel `ashdev07/rulkd-pack-1` that zips the amendment output and writes a SHA-256 manifest on Kaggle. Downloaded (88 MB, 2 minutes), unpacked, verified every checksum, compared the restored main-grid files with the separate grid-1 download, built the combined folder `results/` (1,638 runs), confirmed completeness, and compared the code that ran on Kaggle with the local code.
- **What we found:** 3,300/3,300 checksums pass; 878/878 main-grid files identical; dry run 1,300/1,300 done; 1,180 table rows, 0 missing; training code identical; `costs/evaluate_test/report.py` on Kaggle are the pre-amendment versions (extended locally afterwards; not used in training). Total GPU time of all runs 10.02 h. Full table in `verification-record.md` §8.7.
- **Why this way:** one zip with a manifest made on the source side is both faster and a stronger integrity check than thousands of separate downloads.
- **Alternatives and why not:** (a) wait 3 h for the per-file download — wastes deadline time, no checksum; (b) run the test evaluation on Kaggle — would put the one-time evaluation and the cost measurement on a machine whose CPU we do not control, and we want costs measured on one named CPU.
- **When:** 2026-10-22/23 IST (finished 23:55).
- **Where:** `kaggle-output/rulkd-amend-1/`, `kaggle-output/pack/`, `code/kaggle/rulkd-pack-1/`, `results/`.

### N-055 — The C-MAPSS source paper read in full (it ships with the dataset)
- **What we did:** Found `Damage Propagation Modeling.pdf` (Saxena, Goebel, Simon, Eklund, PHM08) inside the local dataset folder `Downloads/archive/CMaps/`, next to `readme.txt`, which names it as the reference. Read all 9 pages; wrote review 3.8 in `literature-review/03-protocol-and-benchmarks.md`; copied the PDF to `past-papers/`; updated the unread-sources note (file 09).
- **What we found:** (1) Equation 11 as printed pairs a1 = 10 with early predictions, contradicting the paper's own text ("late predictions were more heavily penalized") and Figure 9 (about 150 at +50 vs about 40 at −50). Our `nasa_score` uses early /13, late /10 — the text and figure, and the field's convention. (2) The paper describes the PHM'08 challenge data; FD001–FD004 subset facts come from the readme. (3) Sensor names follow Table 2 by order; checked on the data that the seven dropped sensors take at most 3 distinct values inside any regime on FD001 and FD002 (s1, s5, s18, s19: exactly 1) — first draft of the review said "near-constant" without a check; replaced with the measured counts. (4) The score is a sum over engines, so not comparable across subsets.
- **Why this way:** the draft could not cite the dataset without reading its source; the rule is a full read before citing.
- **When:** 2026-10-23 IST.
- **Where:** `literature-review/03-protocol-and-benchmarks.md` §3.8; `literature-review/09-...md`; `past-papers/3.8_Saxena2008_C-MAPSS-damage-propagation.pdf`.

### N-056 — Amendment A validation summary, before the test set
- **What we did:** Wrote `code/rulkd/amend_validation.py` (validation only; scores each ensemble on its seed's validation split; never opens a test file) and ran it on `results/`. Output saved as `results/amend_validation_report.txt` and `results/amend_validation_runs.csv`. Recorded the findings as F-015 before running the test evaluation; decided (D-037) to make no further amendment.
- **What we found (ten-seed validation, paired):**
  - `ET` beats single `T` by 1.18 (FD001) and 0.95 (FD002); averaging five models helps every size (students −0.47 to −1.12).
  - `ET` (14.49 / 17.33) is still worse than student D alone (13.98 / 15.67). The best models are five-student ensembles: `ES_D` 13.16 / 15.21.
  - Distilling from an ensemble helps on FD001 (−0.19 to −1.13), barely on FD002 (+0.19 to −0.43); the teacher-free student ensemble teaches as well as or better than the big ensemble in 12 of 16 cells.
  - With 25% of engines, students lose 3.9–7.3 RMSE; the full-data teacher then leads by 2.1–6.2, and attention distillation recovers 1.6–3.3 of the loss; output distillation recovers 0.34–2.58 (large for A, small for B–D).
  - Against §17.4: every direction as written; data-scarcity loss and gains larger than predicted.
- **Why this way:** the protocol keeps validation-based decisions before the test evaluation (D-034); writing F-015 first makes it impossible to adjust the reading after seeing test numbers.
- **Alternatives and why not:** adding a third condition (ensemble teacher + few engines) now — attractive, but chosen after seeing results; listed as future work.
- **When:** 2026-10-23 IST.
- **Where:** `code/rulkd/amend_validation.py`; `results/amend_validation_*`; `decision-log.md` F-015, D-037, D-038.

### N-057 — The single test evaluation, cost measurement and report
- **What we did:** (1) Ran the 21 unit tests locally (pass). (2) Ran `evaluate_test.py` once at 2026-10-23 00:04:31 IST on all 1,180 rows: `results/test_metrics.csv`, SHA-256 `7745c87c4c8f84fcf5639394c9682ceeca00556098fc5f2a2459ebdad5968220`. (3) Cross-checked its validation column against `amend_validation_runs.csv` (computed separately): identical for all 1,180 rows (max difference 0.0). (4) Measured costs on this laptop (Intel Core i5-11400H, Windows 11, one thread). Two block-wise measurements disagreed by up to 1.9× (D 0.32 → 0.61 ms; ET 5.6 → 9.8 ms; per-round medians of one ensemble ranged 3.1–6.5 ms) while OneDrive was syncing in the background. Changed the procedure to interleaved rounds (protocol §16 row of 2026-10-23), kept both earlier files (`results/costs_run1.json`, `costs_run2.json`), and measured again: every ensemble now takes ≈ 5× its member (ET 5.55 ms vs T 1.00; ES_D 1.62 vs D 0.32), as it must. (5) Ran `report.py`: `table1-3.csv`, four figures, printed output in `results/report_output.txt`.
- **What we found:** recorded as F-016 in the decision log, with the comparison to the §15/§17.4 predictions.
- **Why this way:** the test set opened only after F-015 was written; the latency procedure changed only after showing the old one did not reproduce, with the evidence kept.
- **Alternatives and why not (latency):** (a) report the first measurement — it is not reproducible on this machine; (b) stop OneDrive — changing Yash's system settings is not ours to do; interleaving makes the comparison fair without it; (c) process CPU time instead of wall time — latency is a wall-clock quantity.
- **When:** 2026-10-23 00:04–00:40 IST.
- **Where:** `results/`; `code/rulkd/costs.py`; `training-protocol.md` §16.

### N-058 — Predictions written before the runs, scored against the test results
- **What we did:** compared every line of protocol §15 (written 2026-10-06, before any run) and §17.4 (written 2026-10-22, before any amendment run) with `results/table1-3.csv`. Counted cell by cell; no line was reworded.
- **What we found — §15 (main grid):**
  - Teacher RMSE 12.5–14 (FD001) / 14–17 (FD002): **failed** — 17.01 / 17.55.
  - A and B alone within about 1 of the teacher: FD001 held (−0.62, +0.43); FD002 **failed in direction** — both better than the teacher by 1.22 and 1.57.
  - D alone 1–3 worse than the teacher: **failed, reversed** — D is better by 1.11 (FD001) and 3.24 (FD002).
  - `kd_out` − `alone` within ±0.3: **held in 8 of 8** (−0.21 to +0.20).
  - `kd_attn` − `alone` 0 to −0.8, mainly C and D: **5 of 8 inside**; outside: FD001 A +0.75, FD001 B −1.21, FD002 D +0.37; the largest gain is at B, not C/D — "mainly C and D" **failed**.
  - `self` − `kd_out` (B) within ±0.3: FD001 −0.17 held; FD002 −0.60 **failed** (self better).
  - Latency falls 1.5–4× from T to D: **held** (3.2×).
- **What we found — §17.4 (amendment, test):**
  - `ET` − `T` −0.3 to −1.0: FD002 −0.86 held; FD001 −1.39 **larger than predicted**.
  - `ET` vs D alone (FD002 not better; FD001 within ±0.5): **held** (+2.38; −0.28).
  - `ES_m` − member −0.3 to −0.8: **1 of 8 inside** (FD002 D −0.54); the rest −0.85 to −1.20 — larger than predicted.
  - Distilling from `ES` at least as good as from `ET`: **10 of 16** (FD002 7 of 8; FD001 3 of 8). On FD001 the big ensemble teaches better in 5 of 8 cells.
  - Students on 25% of engines +1 to +3 worse: **failed, much larger** (+3.1 to +8.8).
  - `T` better than the 25% student: **held** on both subsets, every size.
  - Gains −0.3 to −1.0 at 25%, smaller at 50%, about 0 at 100%: the ordering **held in 8 of 8 cells for `kd_attn` and 6 of 8 for `kd_out`**; magnitudes **larger than predicted** for `kd_attn` (−1.47 to −4.18 at 25%).
- **Reading:** the protocol's wrong guesses are all about *levels* (our teacher is worse than we expected, small models better, data loss more costly); its right guesses are about *mechanism* (output distillation inert at full data; gains grow as the student's data shrinks; ensembles help). Both go in the paper as a table.
- **When:** 2026-10-23 IST.
- **Where:** `training-protocol.md` §15, §17.4; `results/table1-3.csv`; `decision-log.md` F-016.

### N-059 — Reference baselines: restart after the memory stop, reusing finished tuning
- **What we did:** the first reference run (D-039) was stopped by Claude Code for low system memory while it tuned the FD002 MLP; the laptop's other programs were closed and the run was started again. `reference.py` now loads a tuning file if it already exists (`results/reference/tuning_<ds>_<kind>.json`) instead of re-tuning; the three finished files (FD001 GBT, FD001 MLP, FD002 GBT) were reused; FD002 MLP is tuned fresh. `results/reference_log.txt` was overwritten by the restart (it held only the three "tuned" lines, which the JSON files also hold).
- **What we found:** before trusting the reuse, re-fitted the first saved trial (FD001 GBT, lr 0.03, 15 leaves, l2 0, seed 0): validation RMSE 12.61476821303857, identical to the saved value to every digit. The stopped run never reached the test-reading step: no `test_metrics_reference.csv` existed, so the test set is still unread for the references.
- **Why this way:** tuning uses seed 0 on CPU only, with fixed `random_state` and `set_seed`, so a re-run gives the same numbers; reusing saves about 20 minutes and lowers the chance of a second memory stop.
- **Alternatives and why not:** re-tuning everything from scratch — same result, longer, more exposure to another stop; moving the references to Kaggle — needs a new kernel and upload for a CPU-sized job.
- **When:** 2026-10-23 02:10 IST.
- **Where:** `code/rulkd/reference.py` (`main`, tuning loop); `results/reference/`; `results/reference_log.txt`.

### N-060 — Reference rows finished; the boosted tree wins on FD001
- **What we did:** finished the reference run, regenerated tables and figures, computed paired intervals of GBT/MLP against T, D, ES_D and the best distilled Transformer from the two result files, wrote F-017, verification §8.8, filled the paper's [REF] places.
- **What we found:** FD001 GBT 12.47 ± 0.33 beats every Transformer by 2.3–4.5 (10/10 seeds each); FD002 GBT 14.03 ties D (−0.27, interval includes 0) and loses to ES_D by 0.26. MLP (raw window, 31k weights) beats every FD001 Transformer but loses to D on FD002. The FD001 gap appears on test only (validation GBT 13.36 vs D 13.98) — open question, see F-017.
- **Why this way:** the reference rows were promised by plan v1.3 to place the Transformers honestly; the paper's main claim is about distillation, which these rows leave untouched, but hiding the comparison would be the kind of selective reporting the paper criticises.
- **Alternatives and why not:** dropping the rows — dishonest after running them; giving GBT raw windows only — boosted trees need summary features, and 56 simple features (last, mean, sd, slope) is the standard light choice; re-tuning with a larger round cap — post-hoc and would only widen a gap already reported.
- **Figure fix:** Figure 1/2 legend moved below the panels (it covered the FD001 MLP line, then student B's error bar).
- **When:** 2026-10-23 02:20 IST.
- **Where:** `results/test_metrics_reference.csv`, `results/table4.csv`, `code/rulkd/report.py` (legend), `decision-log.md` F-017, `verification-record.md` §8.8, `paper/draft.md` §4.2, §5, §6.
- **Addendum (same session, 02:30 IST):** abstract and contribution bullets written; [REF] places filled; "most accurate model in the study" changed to "most accurate Transformer model" (the tree wins FD001). Self-check against the tables corrected three overclaims before saving: the `kd_attn` main-grid range is −1.21 to +0.75 (not +0.37); the twin (`self`) beats teacher distillation on FD002 but not FD001 B (−0.38 vs `kd_attn` −1.21), so "the teacher-free control matches it" now says "on FD002"; ES teaches better than ET in 10 of 16 cells, so "as well or better" became "about as well". F-017's val→test wording also corrected (MLP +0.8 worse on test, not "similar").
- **Addendum 2 (2026-10-23):** Yash: "dont guess anything at all, everything needs to be well tested". Removed two untested explanations added today: (1) the FD001 validation-to-test gap "because validation and test weight RUL ranges differently" — removed from the draft §4.2 and F-017, now "cause not tested"; (2) the Discussion sentence that capacity does not limit accuracy and that trees and small models share a bias towards smooth trends — deleted. Rule from now on: a cause or mechanism goes into the records or paper only with a test that supports it; otherwise only the measured observation.

### N-061 — Reference rows taken out of the paper; "why use a Transformer at all" opened
- **What we did:** removed every tree/MLP addition from `paper/draft.md` (copy of the pre-removal draft kept in the session scratch folder only — the content is reproducible from F-017); left one marker in §4.2; fixed the Limitations bullet that still named the reference rows. Checked the records on the LSTM question before answering (D-027, N-038, plan v1.3 §Stage 4, problem statement §5).
- **What we found:** the LSTM was a family of the full study and the LSTM → CNN pair its replication anchor; both were dropped for the capstone on 2026-10-06 because the registered title names Transformers. No document in the records gives a tested reason to prefer a Transformer on C-MAPSS; the read literature (reviews 1.3, 3.5) and our F-017 point the other way.
- **Why this way:** Yash's instruction — the paper carries only finished, decided work; trees/MLP stay only if they serve a stated purpose, and then the paper must answer why a Transformer.
- **Alternatives and why not:** keeping the rows in the draft with a caveat — rejected by Yash; deleting the result files — no reason, they are a record.
- **Also found, not yet fixed (for the audit Yash may ask for):** draft §5 "Why the large Transformer loses" says a 30 × 14 window "carries little information beyond a smoothed trend" — no test in our records supports it.
- **When:** 2026-10-23 02:35 IST.
- **Where:** `paper/draft.md` §4.2, §5, §6, abstract, contributions; `decision-log.md` D-040.

### N-062 — Audit of `paper/draft.md` for claims without a measurement or a fully read source (list only; nothing changed)
- **What we did:** read the whole draft (277 lines) sentence by sentence against `results/table1–3.csv`, the decision log and the review files; re-computed three claims from `results/table1.csv`. Per D-041, the list goes to Yash before any edit.
- **A. Factually wrong (checked against our tables):**
  1. §4.2 "student D … has the smallest seed spread" — true on FD001 (0.65); false on FD002 (A 0.59 < D 0.61).
  2. §4.2 heading "the smaller Transformer is the better one" — not true for every size: FD001 B (17.44) is worse than the teacher (17.01).
  3. References: [r3.7] (N-CMAPSS dataset paper) is cited in §5 but missing from the reference list.
- **B. Mechanisms or causes stated without a test:**
  4. §4.2 latency "because at this scale fixed per-call overhead dominates the arithmetic" — not measured.
  5. §4.3 `kd_out` "training on a label blended with a teacher that is no better than the label; it changes nothing" — the algebra is sourced [r1.6]; "why it changes nothing" is not tested.
  6. §4.3 attention gain "cannot be the teacher's knowledge of RUL; the attention term acts as a constraint on where the student looks" — not tested.
  7. §5 "a window of 30 × 14 carries little information beyond a smoothed trend" — not tested.
  8. §5 "Smaller models stop later and generalise better" — the teacher's best epochs are in the records; students' best epochs not quoted or checked for this sentence.
  9. §5 "Attention transfer is a regulariser … a structural prior" (and the abstract's "behaves as a regulariser") — not tested.
  10. §5 A2 "the benefit comes from the data, not from the size" — no run had a small full-data teacher for the 25% students, so size and data are not separated.
  11. §6 "the gains at low data may be underestimated" — not tested.
  12. §6 "Relative latencies are reliable" — the interleaved timing was run once; reliability across sessions not shown.
- **C. Stronger than the evidence:**
  13. §1 item 3 "[r1.6]: a null was the only possible outcome" — our own main grid shows attention distillation gaining without a teacher lead, so a small lead does not force a null.
  14. §1 item 5 "The general literature predicts exactly this"; §1 "we followed what the literature does when a teacher has nothing to give" — framing, not evidence.
  15. §4.1 "the teacher's deficit is not a tuning artifact" — supported only within the 12-trial grid; should say "no trial in the grid removed it".
  16. §4.4 "the knowledge being transferred is available without the large model: five copies of the student contain it" and §5 "five copies of the student teach as well as five copies of the large model" — on FD001 the large ensemble teaches better in 5 of 8 cells.
  17. §5 "the teacher-free control usually recovers it" — `self` exists only at size B; ES is ahead in 10 of 16 cells.
  18. §1 "KD is the most common way proposed" and "RUL models are meant to run near the machine … little memory" — no count or source given.
- **D. Not re-checked this session (taken from earlier sessions' work):** numbers about other papers in §1–§2 (from the review files), the 32 pipeline checks in §3.8, prior-work gain range "0.07–1.6" in §5. To be re-checked against the review files before submission.
- **Checked and correct:** `kd_attn` narrows the seed sd in 7 of 8 main cells (FD001 A is the exception); ET leads A, B, C by 0.76, 1.81, 0.65 on FD001 and trails all four on FD002; "helps" in 12 of 16 cells at 25% (7 + 5).
- **When:** 2026-10-23 02:45 IST.
- **Where:** `paper/draft.md` (sections named above); `results/table1.csv`.

### N-063 — Audit fixes applied to `paper/draft.md` (Yash: "fix")
- **What we did:** applied every item of N-062 A–C by a script with exact-match replacements (each old sentence had to occur exactly once). Pre-fix copy kept in the session scratch folder.
  - A: D's smallest seed spread now "on FD001 (0.65)"; §4.2 heading now "the smallest Transformer is more accurate than the largest", with FD001 B worse than the teacher stated; [r3.7] Arias Chao et al. 2021 added to the references.
  - B: each untested cause removed or replaced by the observation: latency cause removed ("we did not measure where the remaining time goes"); `kd_out` sentence reduced to the sourced algebra [r1.6] plus the measured fact that the teacher is less accurate; attention "constraint/regulariser/structural prior" removed (abstract, §4.3, §5); "30 × 14 window carries little information" removed; "smaller models stop later" kept with the measured best-epoch medians (FD001 T 4.5, A 6.5, B 21.5, C 22.5, D 52; FD002 3, 9, 12.5, 25.5, 33.5, from `results/test_metrics.csv`); A2 "data not size" replaced by "no run separates the two"; low-data underestimate → "not tested"; latency "reliable" → "run once".
  - C: "teacher's deficit is not a tuning artifact" → "no setting in the tuning grid removes it"; ES vs ET stated cell counts both ways; "teacher-free control usually recovers it" → what was run and where it matched; [r1.6] "null the only possible outcome" → "little room to show a gain from the teacher's predictions"; "predicts exactly this" → "points the same way"; "most common way" and the unsourced deployment sentence removed; [r3.7] quote checked against review 3.7 line 675 and now attributed to the N-CMAPSS authors, quoted.
- **What we found while fixing:** `kd_attn` improved four main cells and in three of them (FD001 D, FD002 B, C) the teacher is the less accurate model — computed from Table 2's teacher-lead column; used in the abstract.
- **Not done:** group D of N-062 (numbers from other papers; §3.8 check count) still to be re-checked against the review files and verification record.
- **When:** 2026-10-23 IST.
- **Where:** `paper/draft.md` abstract, §1, §4.1–4.4, §5, §6, references.

### N-064 — Amendment B protocol drafted; two housekeeping fixes in `training-protocol.md`
- **What we did:** (1) read review 3.5 and all of Part 4 (reviews 4.1–4.7) to find, in fully read sources, the conditions under which an attention model was measured ahead of a simpler model inside one pipeline; found two (attention across sensors: DAST ablation, MDSA 30-run study; long windows: DAST's motivation, window choices made on test data). (2) Drafted §18 (D-042) with matched-size LSTM and sensor-attention Transformer families and a window-60 condition; parameter counts computed by building the PyTorch modules (the same formula reproduces the existing 103,489 / 18,625 / 985). (3) Moved three change-log rows (2026-10-22 ×2, 2026-10-23) that had been appended under the §17.4 table back to the end of §16; content unchanged, verified by comparing the sorted lines before and after. (4) The move briefly converted the file to CRLF line endings; the §18 append wrote it back as LF, its original form.
- **Self-check corrections before inserting §18:** removed quotation marks from "handle long windows poorly" (our paraphrase of DAST, not its words); replaced a wrong reason for the window-60 sizes ("A and D bracket the best sizes" — A is not second-best) with the true one (D best on validation, F-014: 13.98 / 15.67; A the largest student).
- **Found:** every file edited by Python today is CRLF and consistent within itself; `training-protocol.md` is LF. Line endings change no content; a `.gitattributes` with `* text=auto` would normalise them in the public repository.
- **When:** 2026-10-23 IST.
- **Where:** `training-protocol.md` §16, §18; `decision-log.md` D-042.

### N-065 — Amendment B approved, coded, verified, launched on Kaggle
- **What we did:** Yash approved §18 ("approve"); §16 row added and DRAFT marker lifted before any code. Read every file the change touches in full (data, model, train, grid, amend, evaluate_test, costs, tests, notebook builder). Implemented the window parameter, the sensor-attention Transformer and the LSTM, `families.py`, the save-only mode of `reference.py`, and `evaluate_families.py`; added tests 17–28. Verified (verification record §8.9) and pushed `ashdev07/rulkd-families-1` v1 at 03:12 IST (private, T4, C-MAPSS, seeds 0–9, `--max-hours 11`, no earlier results attached).
- **What we found:** (1) PyTorch's FLOP counter misses the attention products of the fused attention kernel by exactly 2·L·2·n²·d — our analytic formula is right, the counter undercounts; the test states this. (2) The FLOP counter does not count `nn.LSTM` at all (reports 0), so the LSTM formula is checked on a hand-written LSTM that is first shown to give the same output. (3) The rehearsal caught that finals were bound to an import-time list; fixed. (4) The builder edit first produced broken string literals (escaped newlines became real ones); caught by Python on the first build, fixed, rebuilt, sources compared byte for byte.
- **Why this way:** LSTMs on CUDA are non-deterministic without `CUBLAS_WORKSPACE_CONFIG` (PyTorch reproducibility notes), and the protocol requires same seed → same result; the GPU test checks it on Kaggle and a failed test now stops the notebook (before, a failed test cell would not have stopped the run cell).
- **Alternatives and why not:** CPU runs locally — 504 runs too slow; tuning and finals interleaved per configuration — would let finals of early configurations start before every setting is frozen, against §7.
- **Order of record:** the §16 harness row was written at 03:13, one minute after the push; the code was final before the push.
- **When:** 2026-10-23 03:00–03:15 IST.
- **Where:** `code/rulkd/{data,model,train,families,reference,evaluate_families}.py`, `code/tests/test_protocol.py`, `code/make_kaggle_notebook.py`, `code/kaggle/rulkd-families-1/`; `training-protocol.md` §16; `verification-record.md` §8.9.

### N-066 — Audit group D: numbers about other papers checked in context against the review files
- **What we did:** for each number or quotation in draft §1–§2 about other work, found it in `literature-review/` and read the surrounding sentence to check it says the same thing (not only that the number exists).
- **Correct as written:** 15.40 / 15.65 / 14.64 and 17.03 / 15.88 / 16.15 (review 1.11 synthesis, item 2); output-distillation gains 0.07 / 0.21 / 0.82 (reviews 1.1, 1.2, 1.7) and the baseline spread they sit inside; thesis three-seed table removing the lead on three of four subsets (1.8); teacher lead 0.37 and a GRU better than the teacher (1.6); DLB 12.51 from 14.37, better than every single-teacher row of the same table on FD001 (1.11 Table II); LDT-KD 40% / 54% and BAN 77% / 96% (1.1); nine RUL studies against thirty-four (1.10) and both quotations; Hinton 44.5% → 57.0% (6.5); "Supervised learning always outperforms distillation…" (6.7).
- **Wrong, corrected in the draft:**
  1. §1 item 2 attributed 0.2–1.1 RMSE to "the scope of the normalisation fit". In review 3.1 that range is the final-refit ablation, which changes the normaliser's fit and the amount of training data together, and the author does not attribute it to either. Now says so.
  2. §1 item 1 "the thesis shows the journal figures are single runs" — the thesis shows this for the reinforced multi-teacher paper (1.7: its published figures are the seed-42 row); KDnet-RUL and CAKD state means of five repeats. Narrowed.
  3. §2 "all but two report single runs or unstated run counts" — wrong count. Now listed paper by paper: means of five repeats without spread (1.1, 1.2); single seed (1.7 via 1.8); single run (1.5); no run count (1.3, 1.9, 1.11); seed spread (1.4, 1.6). Added [r1.5] and [r1.9] to the reference list.
- **Check added:** every bracketed citation in the text has a reference entry and every entry is cited (script; both lists empty).
- **When:** 2026-10-23 IST.
- **Where:** `paper/draft.md` §1, §2, References; `literature-review/01`, `03`, `06`.

### N-067 — Padding reveals the engine's age; diagnostic added to §18 before any §18 result
- **What we found:** the CPU job's window-60 tuning printed FD001 validation 9.67 (GBT) and 9.52 (MLP) against 12.61 / 12.34 at window 30. Before reading anything into it, checked a property of our own padding rule: padded rows are exact copies of the first row and real consecutive rows are never identical (0 of 74,030 pairs), so any window that reaches before cycle 1 tells the model the exact age. That happens for 21% of windows at length 60 against 5% at 30 (F-018).
- **What we did:** added §18.4 item 6 (validation windows ending at cycle ≥ 60; test engines with ≥ 60 cycles for the configurations whose both windows are new); `evaluate_families.py` now keeps per-engine predictions from its single read; `padding_control.py` (validation only) and `report_families.padding_tests`; tests 29–31; verification §8.10.
- **Why this way:** the diagnostic separates "longer view of the trend" from "knowing the age" without a second test read; for window-30 models whose test results already exist (A, D, MLP, GBT) only the validation half is possible.
- **Alternatives and why not:** change the padding rule (e.g. zero padding plus a mask) — would change every earlier result's inputs; re-run everything — no budget; ignore it — would let a window-60 gain be misread.
- **Order of record:** §16 row 03:18 IST; the window-60 MLP/GBT tuning values were seen first and the row says so; no §18 GPU result or test value had been read.
- **When:** 2026-10-23 03:15–03:35 IST.
- **Where:** `training-protocol.md` §16, §18.4; `decision-log.md` F-018; `code/rulkd/{evaluate_families,padding_control,report_families}.py`; `verification-record.md` §8.10.

### N-068 — Window-60 MLP and GBT (CPU, §18) finished
- **What we did / found:** `python -m rulkd.reference --out ../results --window 60 --save-models` completed (exit 0). Frozen settings (`results/reference_w60/frozen.json`): FD001 GBT lr 0.03, 31 leaves, L2 10; FD001 MLP lr 1e-3, dropout 0.1, wd 1e-2; FD002 GBT lr 0.03, 15 leaves, L2 0; FD002 MLP lr 1e-3, dropout 0.1, wd 1e-3. 40 final models saved (weights + JSON each), 4 tuning files; the log ends "test set not read"; no `test_metrics_families.csv` exists. Seed-0 validation is far below the other seeds (e.g. FD001 GBT 9.67 at seed 0, 13.11 at seed 9); not interpreted before the analysis.
- **When:** 2026-10-23 IST. **Where:** `results/reference_w60/`, `results/reference_w60_log.txt`.

### N-069 — Kaggle run `rulkd-families-1` downloaded, verified, imported; padding control run
- **What we did:** checked status (COMPLETE, 11:57 IST); downloaded the output to `downloads/rulkd-families-1/`; checked tests, sources, frozen plan, every run file (§8.11); copied the 1,010 run files into `results/`; ran `python -m rulkd.padding_control --out ../results` (validation only).
- **What we found:** 70 tests passed on the T4 including GPU determinism (LL, LM, SA); 504 runs in 211.8 min, all present, hashes and parameter counts correct; training code identical to the local copy. Padding control: 320 rows; every loaded GPU run reproduced its stored validation RMSE (≤ 1e-3) and every refitted window-30 MLP/GBT its stored value (≤ 1e-6).
- **Why this way:** the import is checked byte for byte before any analysis reads it; the padding control is validation-only, so it ran before the test read.
- **Alternatives and why not:** analysing the download folder in place — would split results across two folders the scripts do not read.
- **Problems:** the background watcher and the first padding-control run were stopped by Claude Code for low system memory (not a failure of either; nothing partial was written). Rerun at Yash's go-ahead in the foreground.
- **When:** 2026-10-23 11:57–15:51 IST. **Where:** `results/`, `results/padding_control_log.txt`, `results/families_kaggle_log.json`, `verification-record.md` §8.11.

### N-070 — Single §18 test read and analysis
- **What we did:** `python -m rulkd.evaluate_families --out ../results` (15:51 IST, once; 280 rows, 50,260 engine rows), then `python -m rulkd.report_families --out ../results`; independent re-derivation of the key numbers (§8.12); `costs.py --families` started for item 4.
- **What we found:** F-019. In short: the GBT at window 60 is the most accurate model on both subsets by the pre-registered rule; sensor attention beats time attention in every comparison; window 60 helps most configurations and the gain is still there on windows with no padding.
- **Why this way:** the scripts were written and tested on synthetic inputs before any result existed (tests 29–31), so the verdicts come from fixed code.
- **Alternatives and why not:** none considered; the analysis is fixed by §18.4.
- **When:** 2026-10-23 15:51–16:10 IST. **Where:** `results/test_metrics_families.csv`, `test_predictions_families.csv`, `families_table.csv`, `families_tests.csv`, `families_report.txt`; `decision-log.md` F-019.

### N-071 — §18 timing measured; report rerun with costs
- **What we did:** `python -m rulkd.costs --out ../results --families --cpu-label "Intel Core i5-11400H @ 2.70GHz (laptop, Windows 11, 1 thread)"` (about 20 min); reran `report_families` so `families_table.csv` carries the cost columns.
- **What we found:** F-020. On this laptop, one-window inference of the GBT took 4–6.5 ms against 0.09–1.4 ms for every network.
- **Why this way:** one interleaved session for every model, so a change in machine speed falls on all of them alike (§16, 2026-10-23).
- **Alternatives and why not:** timing GBT on a batch — §10 measures one window, as served.
- **When:** 2026-10-23 IST, finished after 16:10. **Where:** `results/costs_families.json`, `results/families_table.csv`, `results/families_report.txt`.

### N-072 — GitHub repo inspected; direction analysed against the registered proposal
- **What we did:** read-only check of `https://github.com/ashdev-7/rul-kd` (shallow clone into the session scratchpad; nothing run, nothing pushed). Compared it with `rul-kd-archived/`.
- **What we found:** the repo is public, branch `master`, one commit `14602f6` dated 2026-08-21 23:00 +0530, author name "Prakul-bajaj", message "Overfitting Issues Resolved". Its 144 files are identical to `rul-kd-archived/` (`diff -rq` empty), including `Literature_Matrix.xlsx` and old results for FD001–FD004. None of the current study is in it.
- **Direction analysis (for Yash's decision, nothing changed):** proposal premises set against F-016, F-019, F-020. Analytic FLOPs from window 30 to 60 (`costs_families.json`): `D` ×2.87, `A` ×2.37, `LM` ×2.00, `SD` ×1.25, `SA` ×1.05.
- **Open questions raised:** authorship (the commit author and the proposal's "CPG No. 256" against D-038's sole author); what to do with the old code in the repo; the proposal's reference list [2]–[10] (not yet read).
- **When:** 2026-10-23 IST. **Where:** this note; no project file changed.

### N-073 — Repository replaced with this study (D-043)
- **What we did:** README rewritten for the current state (no results claimed beyond the logs; every command checked against the scripts' options); `.gitignore` gains `downloads/` and `LICENSE`; `.gitattributes` `* -text`. Made the project folder a git repo on top of `origin/master` (`git reset` to the old commit without touching files, then `git add -A`), committed `ea2bcf4` "feat: replace the earlier attempt with the pre-registered KD study", pushed `14602f6..ea2bcf4` (no force).
- **What we found / checked:** 4,449 tracked files (4,408 in `results/`); all 141 old files removed, none left; no PDF, data, archive, Kaggle download or licence staged; secret scan of the project found only the word "token" in model code and notes; files stored byte-for-byte (`training-protocol.md`, `test_metrics.csv` kept CRLF, frozen JSON LF), so recorded SHA-256 values hold.
- **Why this way:** a normal commit keeps the old attempt recoverable at `14602f6`; `* -text` because git's line-ending conversion would change the bytes of files whose hashes are recorded.
- **Alternatives and why not:** force-push of a fresh history (loses the old commit); a separate repo (Yash asked to replace).
- **Open:** licence (MIT file exists locally, not committed); author list may change later.
- **When:** 2026-10-23 IST. **Where:** `github.com/ashdev-7/rul-kd`, `README.md`, `.gitignore`, `.gitattributes`.

### N-074 — Over-fitting looked at directly (main grid, seed 0 learning curves)
- **What we did:** read the per-epoch history of the seed-0 final `alone` runs of `T` and `D` (both subsets) and the ten-seed means of `train_rmse_eval`, `val_rmse`, `best_epoch` (Yash asked about over-fitting).
- **What we found (measured):** `T` FD001 validation falls to 14.1 at epoch 4 then rises to 17.0 by epoch 14 while training RMSE (dropout on) falls 13.8 → 6.2; `T` FD002 validation is lowest at epoch 3 (17.7) and rises to 20.4 while training falls to 8.1. `D` training and validation fall together to the end (FD001 validation 12.7–13.0 over the last 10 epochs; best epochs of the 10 seeds 34–60, so some stop at the 60-epoch cap). Ten-seed train/val gap (dropout off): `T` 4.94 / 3.27, `D` 2.07 / 1.05 (FD001 / FD002). This is over-fitting by its definition (validation error rising while training error falls), for `T` and `A`; early stopping keeps `T`'s epoch-3–4 weights.
- **Not tested:** whether stronger regularisation than §7 offered (dropout > 0.3, weight decay > 1e-2, noise or augmentation, smaller learning rate with longer training) would give a teacher better than the students; whether `D` would improve with more than 60 epochs.
- **When:** 2026-10-23 IST. **Where:** run JSONs in `results/` (`history`, `train_rmse_eval`).

### N-075 — Route A drafted (§19, DRAFT); Route B feasibility checked (no training)
- **What we did:** (1) wrote `training-protocol.md` §19 "Amendment C (DRAFT)": 14-trial wider search (lr × dropout up to 0.5; weight decay 0.1, 1; input noise σ 0.05–0.2; 200 epochs, patience 20) for `T` and all students alike, seed 0; confirmation on fresh seeds 1–5; decision rule fixed in advance; 190 GPU runs; no test read. Sources for each choice checked in the reviews (1.2, 1.3, 1.4, 1.11, 2.1, 3.3, 6.5). (2) Route B checks from primary pages (Hugging Face model card `amazon/chronos-2`; GitHub `amazon-science/chronos-forecasting` source `chronos2/model.py`, `pipeline.py`, `config.py`; dataset cards `autogluon/chronos_datasets`, `Salesforce/GiftEvalPretrain`; arXiv 2606.11990).
- **What we found (Route B):**
  - Chronos-2: 120M parameters, encoder-only, Apache-2.0, weights not gated; multivariate input through group attention; maximum context 8,192 steps.
  - No embedding method on the pipeline; `Chronos2Model.encode(...)` returns encoder outputs whose `last_hidden_state` has shape (batch, context patches + 1 + output patches, d_model); one row per series, multivariate groups via `group_ids`. Patch size is in the released `config.json` (not read).
  - Pretraining data: subsets of Chronos Datasets (67 named sets: energy, retail, traffic, weather, M-competitions, synthetic corpora; none named C-MAPSS, turbofan, NASA or prognostics), a subset of GIFT-Eval Pretrain (card lists no individual sources), synthetic data. Contamination not ruled out for the GIFT-Eval part.
  - arXiv 2606.11990 (El-Ghoussani et al., EUSIPCO 2026) uses Chronos-2 embeddings for RUL on proprietary Nokia data, chronological split, single runs, no code: not evidence for C-MAPSS.
  - Review 4.7 (Abdouni et al.): code promised, not found by search.
  - Not measured: compute cost of embedding every trajectory prefix; whether review 4.7's numbers reproduce.
- **When:** 2026-10-23 IST. **Where:** `training-protocol.md` §19; this note.

### N-076 — §19 code checked end to end on CPU; ready for Kaggle, not pushed
- **What we did:** finished the local checks of the Route A code (§19, D-046): noise-off equivalence with the committed `train.py`; tests 32–38; full suite; a full rehearsal of `teacher_search` + `teacher_report` with a 1-epoch budget (190 runs, tune → freeze → confirm → restart → report); an independent script that re-derives the tuning choices and the §19.5 decision from the raw JSONs; a check of the notebook's embedded files.
- **What we found:** everything matched (verification record §8.14): 76 passed / 4 GPU-only skipped; 190 planned = 190 on disk; restart adds 0; 0 mismatches in the independent re-derivation; §7 comparison column exact. The first rehearsal attempt was stopped by Claude Code for low memory after 71 runs; resumed after Yash closed programs (the rehearsal script was changed from "wipe folder" to "resume", so the 71 runs were kept).
- **Why:** §19 is the founding test of the project (is the teacher better than its students?); a fault in the search or the rule would waste ~11 GPU-hours or, worse, give a wrong verdict.
- **Alternatives:** push straight to Kaggle and rely on its unit tests — rejected, the GPU tests do not exercise the search/freeze/report path.
- **Open:** pushing `rulkd-teacher-1` needs Yash's go-ahead (quota refreshed 2026-10-24). Yash said "do the needful" (2026-10-24, about 02:50 IST); the push (`kaggle kernels push -p kaggle/rulkd-teacher-1`) was refused by Claude Code's permission check (external system write), so it was not run and nothing reached Kaggle. On Yash's explicit request it was then pushed at 2026-10-24 03:25 IST (`python -m kaggle kernels push -p kaggle/rulkd-teacher-1`): "Kernel version 1 successfully pushed", https://www.kaggle.com/code/ashdev07/rulkd-teacher-1 — the notebook pushed is the one checked in verification §8.14 (no code changed after the check). One session may hit the 11 h guard; a second version with `--after rulkd-teacher-1` would resume.
- **When:** 2026-10-24 IST (settings frozen 02:37, rehearsal finished 02:45 per file times; suite 02:46–02:47). **Where:** `verification-record.md` §8.14; scratchpad `rehearse_teacher.py`, `check_rehearsal_independent.py`, `rehearsal_teacher/`, `full_suite.log`.

### N-077 — §19 ran on Kaggle; the teacher is not established (Route A's answer is no)
- **What we did:** pushed `rulkd-teacher-1` (03:25 IST, Yash's request), downloaded the output (11:09), checked it (verification §8.15), imported it into `results/`, ran `teacher_report`, re-derived everything with the independent script, applied §19.5 as written. Added the measured-compute row to protocol §16 (§19.7 asks for it).
- **What we found:** F-021. The wider search lowered every model's error, the teacher's most (−2.1 / −2.7), but the best student is still better: FD001 A by 0.36 (T better in 1 of 5 seeds), FD002 D by 0.54 (0 of 5). Under §19.5: not established on both subsets.
- **Why it matters:** the founding premise (D-045) is still not met with a time-attention Transformer teacher trained from scratch on the same data.
- **Next (per §19.5):** the choice of Route B is Yash's. Nothing started.
- **Local watcher:** the status watcher was stopped by Claude Code for low memory after its 03:55 check; not restarted; the run itself was unaffected.
- **When:** 2026-10-24 IST. **Where:** `decision-log.md` F-021; `verification-record.md` §8.15; `results/teacher_search_*`; `training-protocol.md` §16.

### N-078 — Was Route A carried out properly? Code yes; the search grid did not bracket the teacher's optimum
- **What we did:** Yash asked whether Route A was implemented properly. Separated the two questions: (1) does the code do what §19 says; (2) did §19's design search well enough. Read the seed-0 trials and chosen settings from `results/teacher_search_trials.csv` and `configs_frozen_teacher.json`.
- **What we found (measured):**
  - (1) Code: every check in verification §8.14–8.15 holds (independent re-derivation, plan = disk, noise only in training, 80 tests on GPU). No implementation fault found.
  - (2) Design: `T`'s chosen setting is at the top edge of the grid in lr (1e-3), weight decay (1) and noise (0.2) on both subsets. In step 3, `T`'s seed-0 validation fell steeply up to the largest noise: FD001 13.98 (no noise) → 13.55 (0.05) → 13.25 (0.1) → 12.19 (0.2); FD002 16.00 → 16.00 → 16.08 → 15.47. The largest weight decay also beat the smaller ones in step 2 (FD002 17.71 → 17.74 → 16.00). All 10 chosen settings have at least one parameter at the top edge of its range (lr 1e-3, dropout 0.5, wd 1 or noise 0.2).
  - Seed-0 selection is noisy: seed-0 values differ from the seeds 1–5 means by up to 3.1 (FD001 B 11.69 vs 14.79); on FD001 the setting chosen for `D` on seed 0 is worse on seeds 1–5 than its §7 setting (14.41 vs 14.13).
  - FD002, `T` vs `C`: `T` better in 4 of 5 seeds (lead 0.374), but `D` (985 weights) is better than both `T` (5 of 5) and `C`.
- **Not claimed:** that a wider range would make `T` better than the students (untested).
- **When:** 2026-10-24 IST. **Where:** this note; `results/teacher_search_trials.csv`.

### N-079 — §20 (Amendment D) drafted
- **What we did:** wrote `training-protocol.md` §20 DRAFT (D-048). Measured inputs used: per-epoch times per model from the §19 Kaggle log (`results/teacher_kaggle_log.json`, 190 run lines parsed); maximum ladder steps per cell computed from `configs_frozen_teacher.json` (FD001 T 9, A 9, B 3, C 6, D 1; FD002 T 8, A 6, B 7, C 3, D 8 new values; 60 in all → 180 runs); seed 10 has no run in `results/` (checked), seeds 6–9 have 688 run files from §7/§17/§18.
- **Why these choices:** start from §19 settings because their seeds 0–2 runs already exist (no cost); one fixed-order pass bounds cost; seeds 6–10 never chose anything in §19/§20; the §19.5 rule kept so the two verdicts are comparable.
- **Alternatives:** see D-048.
- **Open:** Yash's approval; then code, tests, rehearsal (§20.7) before any Kaggle push.
- **When:** 2026-10-24 IST. **Where:** `training-protocol.md` §20; `decision-log.md` D-048.

### N-080 — §20 built, checked, pushed
- **What we did:** wrote `rulkd/teacher_extend.py`, `rulkd/teacher_extend_report.py`, tests 39–44, builder support; rehearsed on CPU; independent re-derivation; full suite; built and pushed `ashdev07/rulkd-extend-1` v1 at 13:53 IST with `rulkd-teacher-1` attached.
- **What we found:** one fault in my own code, caught by the rehearsal before any GPU run: the name-bound helper ignored that later ladder steps start from accepted values (verification §8.16). Fixed and re-tested; the extension logic itself was right.
- **Why the rehearsal matters:** without it the fault would only have shown as a failed plan check after the Kaggle run.
- **Next:** download when COMPLETE, verify as §8.15, apply §19.5 on seeds 6–10, report.
- **When:** 2026-10-24 IST. **Where:** `verification-record.md` §8.16.

### N-081 — §20 run downloaded, checked, result
- **What we did:** kernel COMPLETE at 16:49 IST check; downloaded to `downloads/rulkd-extend-1-v1/`; all checks of verification §8.17 passed; imported 408 files + log into `results/` (byte-identical); ran `teacher_extend_report` and the independent re-derivation — they agree.
- **What we found:** teacher not established on FD001 (lead +0.081, 3/5 wins, margin 0.622) or FD002 (`B` beats `T` by 0.420). `T` now clearly beats `D`, `B`, `C` on FD001 and `C` on FD002, but not the best student. Some seeds 0–2 gains did not hold on seeds 6–10 (FD001 `B`, `C`).
- **Why it matters:** two tuning rounds (§19, §20) on the same rule; on FD001 the student `A` (18,625 params) matches `T` (103,489) within seed noise.
- **Next:** Yash decides the next step (F-022). Nothing committed.
- **When:** 2026-10-24 IST. **Where:** `decision-log.md` F-022; `results/teacher_extend_report.txt`.
### N-082 — Search for review 4.7's code (Chronos-2 adapter); none released; two independent Chronos-2 RUL repos read
- **What we did (2026-10-24, Yash: "look for the papers code, check it super exhaustively"):** searched GitHub (repos, users, the first author's account `ilinii` = Ilias Abdouni, Cerisara's account, the MODAPTO project org), Hugging Face, arXiv, Google Scholar, the PHM Society article page, and web search; re-read the paper's own text; cloned the candidate repos into `scratchpad/ext_repos/` (read only, nothing run).
- **Official code: not found.** Paper (published 2026-07-03, DOI 10.36001/phme.2026.v9i1.4906): "The code and pre-trained adapter weights to reproduce these experiments will be open-sourced upon publication." The article page has no code link; `ilinii` has 6 repos (5 forks + `Self-Awareness`, 2024, an MLP+LSTM on FD004, no Chronos text in any file); `ilinii` on Hugging Face has 0 models; Cerisara's 124 repos and the Modapto org's repos have none. Not checked (access denied to the fetcher): HAL, Software Heritage, GitLab search; Zenodo inconclusive.
- **Third-party repos:**
  - `2682038367-commits/fangjiayu_for_work`: a search-engine summary describes an unofficial re-implementation of 4.7; the repo returns 404 / "Repository not found" to clone. Not read; nothing taken from it.
  - `alels001/rul-prediction-cmapss-fd001` (bachelor's thesis, FH Dortmund, MIT, read from clone): frozen `amazon/chronos-2` via `Chronos2Pipeline.embed`, whole history zero-pre-padded, 13 sensors, embedding mean-pooled to 768, MLP head; FD001 test (last cycle, official): Chronos-2 RMSE 12.08 (MAE 8.95 ± 0.40, 5 seeds) vs XGBoost on summary features 12.03 (MAE 8.59 ± 0.08), difference not significant (Holm p 0.43); embedding extraction 566 s on a T4. Its table 6.1: XGBoost validation MAE 8.55 with the last 50 cycles vs 6.91 with the full history. Not the 4.7 adapter (pooled, no wide branch), so not a reproduction test of 9.97.
  - `deshpandetanmay/chronos2-rul-replication` (MIT, Zenodo DOI 10.5281/zenodo.21970342): replicates arXiv 2606.11990, not 4.7; FD001 only, windows of 30, own split (eval on train-file engines); reports the frozen Chronos-2 arm worse than LightGBM by +5.98 RMSE at L = 30 (CI +1.60, +10.07), parity at L = 80; Chronos-2 embeddings measured permutation-equivariant across sensors (one permutation, 32 windows).
- **Correction to my message to Yash today:** I compared 4.7's 9.97 / 11.16 with our 13.4 / 15.9. Not like for like: theirs is official-test last-cycle RMSE; ours is validation RMSE over every window of held-out engines. No conclusion drawn from that comparison.
- **Why it matters:** no code → 4.7 would have to be re-implemented from the text; the only independent frozen-Chronos-2 results on C-MAPSS FD001 are at the level of a tree model on summary features, and full-history input helps even a tree model (the age question of review 4.7 item 2).
- **When:** 2026-10-24 IST. **Where:** this note; `scratchpad/ext_repos/`.
### N-083 — §21 (age control) written, built, checked, pushed
- **What we did:** on Yash's "go forward with this" (D-050): wrote §21 (protocol v1.6) before any code; added the optional cycle-number input (`age`) to `data`, `model`, `train`; wrote `rulkd/age_control.py` and tests 45–52; checked the no-age path byte for byte against the code before §21; full suite; 1-epoch CPU rehearsal and an independent re-derivation; built `code/kaggle/rulkd-age-1` and pushed it at 18:37 IST (kernel version 1, `rulkd-extend-1` attached).
- **What we found:** no fault in the checks (verification §8.18).
- **Next:** when COMPLETE: download into a new folder, verify as §8.17, import, report, independent check, apply §21.4, report to Yash.
- **When:** 2026-10-24 IST. **Where:** `training-protocol.md` §21; `verification-record.md` §8.18.
### N-084 — §21 run downloaded, checked, result (E1 on both subsets)
- **What we did:** kernel COMPLETE at the 19:33 IST check; the full output download failed repeatedly with an SSL error from `www.kaggleusercontent.com` ("UNEXPECTED_EOF_WHILE_READING"), so I downloaded with `--file-pattern` only what this run produced or the checks need (40 runs × json+pt, sources, tests, frozen files, log), retrying until the CLI exited 0; checks of verification §8.19 passed; imported 80 files + log; report and independent re-derivation agree.
- **What we found:** F-023 — the cycle number improves the best student by 1.05 (FD001 `A`, 5/5) and 0.92 (FD002 `B`, 5/5), above the margins 0.62 and 0.38; on FD002 all four students gain 0.9–1.3 (5/5 each); on FD001 `D` and `B` do not gain.
- **Why it matters:** a full-history teacher (Route B) would carry age information our students lack; the Route B comparison must include age-given students (§21.4 E1).
- **Next:** Yash decides.
- **When:** 2026-10-24 IST. **Where:** `decision-log.md` F-023; `results/age_control_report.txt`.
### N-085 — §22 drafted after Yash's "okay continue"
- **What we did:** wrote §22 (Amendment F, v1.7), §16 row and D-051 before any code or run.
- **Why:** §21's teacher comparison was not like for like (the teacher had no age input); the study's premise is a teacher better than its students.
- **Next:** driver `rulkd/teacher_age.py`, tests, rehearsal, push, run, download, check, report.
- **When:** 2026-10-24 21:25 IST. **Where:** `training-protocol.md` §22; `decision-log.md` D-051.
### N-086 — §22 built, checked and pushed
- **What we did:** `rulkd/teacher_age.py`, builder entry, tests 53–56 (one test-file import fixed after the first full run), CPU rehearsal and independent check (verification §8.20); pushed `code/kaggle/rulkd-tage-1` at 21:41 IST (kernel version 1, `rulkd-age-1` attached).
- **What we found:** no fault in the checks.
- **Next:** when COMPLETE: download into a new folder, verify as §8.19, import, report, independent check, apply §22.4, report to Yash.
- **When:** 2026-10-24 IST. **Where:** `training-protocol.md` §22; `verification-record.md` §8.20.
### N-087 — §22 run downloaded, checked, result (F2 on both subsets)
- **What we did:** one status check at 22:05 IST after Yash's "continue" (the background poll had been stopped for low memory and was not restarted); kernel COMPLETE; full output downloaded on the first try (939 files) into `downloads/rulkd-tage-1-v1`; checks of verification §8.21 passed; imported 20 run files, 3 report files and the log (`results/tage_kaggle_log.json`); local report equals Kaggle's.
- **What we found:** F-024 — `T` with the cycle number 12.925 / 15.270 against the best age-given students 12.440 (`A`) / 15.001 (`D`); `T` wins 2/5 on each subset; not established. The cycle number helps `T` (Δ 0.48 / 1.07, 5/5 each).
- **Next:** Yash decides.
- **When:** 2026-10-24 IST. **Where:** `decision-log.md` F-024; `results/teacher_age_report.txt`.
### N-088 — §23 (FD003) drafted after Yash's "go for fd003"
- **What we did:** measured FD003 on the local copy (counts, regimes, lengths, constant sensors, `s10`/`s6` variation, windows per split; test file: counts and shortest length only) and the Kaggle copy's file sizes; wrote §23, §16 row and D-052 before any code or run.
- **What we found:** FD003 = 24,720 rows / 100 engines / 1 regime / shortest test engine 38; `s10` varies on FD003 (4 values, correlation −0.50 with the capped label) and is constant on FD001.
- **Next:** generalise the plan functions (defaults unchanged), `data.EXPECTED`, `rulkd/fd003.py`, tests, rehearsal, push, run, download, check, report.
- **When:** 2026-10-25 IST. **Where:** `training-protocol.md` §23; `decision-log.md` D-052.
### N-089 — §23 built, checked and pushed
- **What we did:** resumed the FD003 rehearsal on Yash's "continue" (stopped for low memory at 127 runs, as the §19 and §20 rehearsals had been; resumed by run name, now in bounded foreground chunks so a kill cannot lose more than one run); independent re-derivation; full suite; time-guard check; built and checked the notebook `rulkd-fd003-1`; pushed.
- **What we found:** 245 = 245 planned, restart adds 0, every §23.4 number re-derived; one fault in my own checker (plan accounting for `A`'s search), corrected; 105 passed / 4 GPU-only skipped. Details: verification §8.22.
- **Next:** wait for the run (about 3 GPU-hours), download, check, import, report G/H.
- **When:** 2026-10-25 IST. **Where:** `verification-record.md` §8.22; `code/kaggle/rulkd-fd003-1`.
### N-090 — §23 run downloaded, checked, result (G2 without age, H1 with age)
- **What we did:** on Yash's "continue": kernel COMPLETE; full output downloaded (519 files) into `downloads/rulkd-fd003-1-v1`; checks of verification §8.23 passed; imported 474 files and the log (`results/fd003_kaggle_log.json`); local report equals Kaggle's; independent re-derivation agrees.
- **What we found:** F-025 — without age `T` 11.482 vs `A` 11.342 (2/5): not established (G2); with age on both sides `T` 9.530 vs `D` 10.256, lead 0.726 ≥ margin 0.515, 5/5: established (H1), the first established teacher in the study. `D` and `B` ended at the top of the learning-rate ladder.
- **Next:** Yash decides; any distillation run on FD003 is a new section approved by Yash (§23.4).
- **When:** 2026-10-25 IST. **Where:** `decision-log.md` F-025; `results/fd003_report.txt`.
### N-091 — §24 drafted after Yash's "continue"
- **What we did:** read `train.py` for behaviour at high learning rates (gradient clipping 1.0, 3-epoch warm-up; a run whose validation is never finite keeps RMSE infinity and stops after the patience, so it can never be accepted); measured FD003 run times (`D` median 32 s, `B` 40 s); wrote §24, §16 row and D-053 before any code or run.
- **Next:** `rulkd/fd003_lr.py`, tests, rehearsal, independent check, notebook with the §23 kernel attached, push.
- **When:** 2026-10-25 IST. **Where:** `training-protocol.md` §24; `decision-log.md` D-053.
### N-092 — §24 built, checked and pushed
- **What we did:** wrote `rulkd/fd003_lr.py` and tests 63–68; rehearsal at 1 epoch on a copy of the §23 rehearsal (one foreground run, no memory stop); independent re-derivation; full suite; dry check of the scope on the real §23 results (`D`, `B`); built and checked the notebook `rulkd-fd003lr-1` (attached: `rulkd-fd003-1`); pushed.
- **What we found:** the tests caught one code fault before any run (key order of the frozen file; the run would have stopped after freezing) and two faults in my own test fixtures; all corrected. Details: verification §8.24.
- **Next:** wait for the run (about 30 minutes), download, check, import, report I1/I2.
- **When:** 2026-10-25 IST. **Where:** `verification-record.md` §8.24; `code/kaggle/rulkd-fd003lr-1`.
### N-093 — §24 run downloaded, checked, result (I2)
- **What we did:** on Yash's "continue" after the memory stop: re-downloaded in the foreground without the `.pt` files, then only the 31 planned `.pt` (verification §8.25); checks passed; imported 67 files and the log; local report equals Kaggle's; independent re-derivation agrees.
- **What we found:** F-026 — `D` bracketed at 2e-2 and `B` at 1e-2; with the cycle number `T` 9.530 vs `D` 10.066, lead 0.536 below the margin 0.787 (`D`'s sd), 4/5: not established (I2). H1 (F-025) does not survive.
- **Next:** Yash decides.
- **When:** 2026-10-25 IST. **Where:** `decision-log.md` F-026; `results/fd003_lr_report.txt`.
### N-094 — §25 drafted after Yash's "double down" and "go full"
- **What we did:** read the proposal (`cs4 (2) (1).pdf`) in full: its deliverables (teacher, student, distillation with soft targets and feature alignment, evaluation of distillation in maintaining accuracy, trade-off analysis, LSTM baseline) are all covered by existing work; it does not promise that distillation beats the student alone. Read `amend.py`, `train.py`, `data.py`, `teacher_search.py`, `grid.py` for the fraction, teacher and loss code; measured §17 fraction run times (2–22 s at 60 epochs); checked that the §7 α, β belong to the old settings (so they are re-tuned). Wrote §25, §16 row, D-054 before any code or run.
- **Next:** `rulkd/fewer.py`, tests, rehearsal, independent check, notebooks, run, download, checks, validation report, one test read.
- **When:** 2026-10-25 IST. **Where:** `training-protocol.md` §25; `decision-log.md` D-054.
### N-095 — §25 built, checked and pushed (three kernels, one per subset)
- **What we did:** `rulkd/fewer.py`, `rulkd/fewer_test.py`, tests 69–77; rehearsal at 1 epoch on a reduced plan (FD001 + FD003, two fractions, two students, all teachers and arms); independent re-derivation; full suite; simulated the kernel restore from the verified downloads; built and checked three notebooks; pushed.
- **What we found:** all checks passed (verification §8.26); one fault in my own checker (run key without `age`), corrected; no fault in the driver.
- **Next:** wait for the three runs, download (foreground, no `.pt` first), checks, combined validation report, decision-log entry, then the single test read.
- **When:** 2026-10-25 IST. **Where:** `verification-record.md` §8.26; `code/kaggle/rulkd-fewer-fd00x`.
### N-096 — §25 downloaded, checked, validation result recorded (F-027)
- **What we did:** FD002 and FD003 had finished overnight (Yash's quota answer arrived after both were complete; no kernel was stopped). Downloaded all three in the foreground with narrow patterns; checks of verification §8.27 passed; imported; per-subset reports equal Kaggle's; combined report built and cross-checked; independent re-derivation agrees on all 2,844 runs and 360 verdict rows.
- **What we found:** F-027 — distillation from the full-data teacher helps students with fewer engines (statement written at 0.10 for `kd_attn`, at 0.25 and 0.50 for both; zero hurts); the same-fraction teacher does not help; a same-size full-data teacher helps about as much.
- **Next:** the single test read (§25.6), now that the validation result is recorded.
- **When:** 2026-10-26 IST. **Where:** `decision-log.md` F-027; `results/fewer_report_FD001-FD002-FD003.txt`.
### N-097 — §25.6 test read done (F-028)
- **What we did:** the single test read after F-027 was recorded; independent recomputation of the test verdicts.
- **What we found:** F-028 — on test, `kd_attn` from the full-data teacher meets the pre-set statement at all three fractions, `kd_out` at 0.25; zero hurts for full-data teachers; the same-fraction teacher does not help; teacher size does not matter.
- **Next:** Yash decides on the write-up (report sections, figures) and on committing; deadline 2026-10-28.
- **When:** 2026-10-26 IST. **Where:** `decision-log.md` F-028; `results/fewer_test_report.txt`.
### N-098 — Handoff written; results committed on a branch
- **What we did:** committed everything up to the §25 test read and `results-26-10-2026.md` on branch `results-2026-10-26` (commit `14f4bb5`; not merged, not pushed; the proposal PDF left out); wrote `handoff-2026-10-26.md` (state, file map, story, what is left, Kaggle facts, traps, working rules); copied the 53 check scripts from the temporary session scratchpad into `verification-scripts/` (the verification record cites them as `scratchpad/<name>`).
- **Next:** Yash decides: write-up of the report, merge and push.
- **When:** 2026-10-26 IST. **Where:** `handoff-2026-10-26.md`; `verification-scripts/`.
### N-099 — Closing note: how the problem was actually solved (read this before reopening the project)
- **The problem.** The registered plan (CPG No. 256) assumed a large Transformer teacher would be more accurate than small students, and that distillation would let a small student keep most of that accuracy at a fraction of the cost. On C-MAPSS that premise failed: in the main grid the tuned 103k teacher was worse than every student (F-014), and output distillation did nothing on the test set (F-016).
- **What we tried first (Route A: make the teacher better), and why it failed.**
  1. A wider, equal search for teacher and students (§19, F-021); then extending every setting past the edge of that search (§20, F-022). Result: the students improved as much as the teacher; no teacher beat its best student by the pre-set margin on FD001 or FD002.
  2. Giving the models the engine's age (cycle number), first to the students (§21, F-023), then to the teacher too (§22, F-024). Age helped everyone; the teacher still did not pull ahead.
  3. A harder subset, FD003, with the whole chain (§23, F-025). With age, the teacher was ahead (H1) — but once the two students whose learning rate had stopped at the top of the range were given a wider range (§24, F-026), the lead fell inside the margin (I2).
  Conclusion from six checks on three subsets: on full C-MAPSS data, capacity does not limit accuracy, so a big teacher has nothing a small student lacks. This agrees with the literature once baselines are tuned (F-001, F-004, F-012 item 4).
- **Why other people seemed to have solved it.** The published distillation-for-RUL papers compare against student baselines that were never tuned (students alone at 15.4–15.7 on FD001, while our tuned students reach about 12.4–13.0; F-004), and teacher-free tricks in their own tables recover most of the claimed gain (F-012 item 1). The gap they distilled was a weak-baseline gap. We did not fail at something others solved; tuning both sides properly makes that gap disappear.
- **The insight that solved it.** Theory read in full (F-012 item 6): distilling on the same data the student already has helps only if the teacher is badly tuned; a good teacher helps when the student has fewer labelled examples than the teacher learned from. Our only earlier distillation gain was exactly that case (A2, students on 25 % / 50 % of the engines; F-016). So the question was changed from "is the teacher better?" to "does a teacher that has seen more engines help a student that has seen fewer?" (Yash: "why dont we double down on this thing then, that student needs less data here").
- **How §25 was built so the answer could be trusted.**
  1. The student alone was **re-tuned at every fraction**, with more trials (up to 15) than any distillation arm (8) — the opposite of the weak-baseline trap.
  2. α, β tuned equally for every teacher, so the controls were not handicapped.
  3. Two controls that explain the effect: a teacher trained on the **same few engines** (is it the extra data?) and a teacher of the **student's own size** trained on all engines (is it the size?).
  4. Rules fixed in `training-protocol.md` §25 before any code or run; settings frozen with SHA-256 before the confirmation seeds; validation decides; the test set read once, after the validation result was recorded (F-027 before F-028).
  5. Unit tests (69–77), a CPU rehearsal, an independent re-derivation without the project code (0 mismatches on 2,844 runs and 360 verdict rows), and a padding check (F-018).
- **The answer (F-027 validation, F-028 test).** Distillation from a full-data teacher helps students trained on 10 / 25 / 50 % of the engines: on test, attention distillation helps in 7, 11 and 8 of 12 cells, output distillation in 5, 11 and 6; a full-data teacher never made a student worse (0 of 144 test cells). At 25 % of the engines it recovers about three quarters of the accuracy lost (median 76–78 %). A teacher trained on the same few engines gives almost no help (0–2 of 12 cells); a teacher of the student's own size trained on all engines helps about as much as the 103k teacher. **What transfers is knowledge of engines the student never saw, not capacity** — which also explains why distillation did nothing on full data.
- **What the report can say.** (1) Compression is free on C-MAPSS: student `D` (985 weights, 105× fewer than the teacher, 100× fewer FLOPs, 3.2× faster on CPU) matches the teacher on full data. (2) Distillation adds accuracy when the deployed student has fewer engines than the teacher learned from. (3) The published gains rest on untuned baselines. Caveats: five seeds; `kd_out` one or two cells short of the bar at 10 % and 50 %; scaling statistics from the full split; FD004, the cycle number with distillation and self-distillation untested (§25.9).
- **Lessons on how to work.** Write the rule before the run; tune the baseline at least as hard as the method; add the control that explains the effect, not only the one that shows it; check everything twice, once without the project code; record each step as it happens. And when a premise fails repeatedly under fair tests, change the question to the one the theory says can work instead of torturing the original one.
- **State at closing (2026-10-26).** All code, results, records, `results-26-10-2026.md`, `handoff-2026-10-26.md` and `verification-scripts/` committed and pushed to GitHub (`ashdev-7/rul-kd`, `master`). Next time: read `handoff-2026-10-26.md` first; the remaining work is the write-up (report sections and figures).
- **When:** 2026-10-26 IST. **Where:** this note; `handoff-2026-10-26.md`; `results-26-10-2026.md`; `decision-log.md` F-021–F-028.
## N-100 — External-style review, A3 poster, corrected public records (2026-12-03/04)
- **What we did:**
  - Reviewed the whole study as a referee would, in three rounds (`review-2026-12-03.md`); round 3 read the code line by line.
  - Rebuilt the capstone poster in the team's format, sized for A3 printing (`poster/`).
  - Corrected `README.md`, `paper/draft.md` (marked superseded) and one sentence of `results-26-10-2026.md`.
- **What we found:**
  - The numbers are right: 120 unit tests pass, and all 1,380 test scores reproduce from the saved weights with independently written preprocessing (largest difference 3.5e-6).
  - No coding bug.
  - The weaknesses are methodological. 25 of 26 student-alone settings at each fraction sit at a grid edge (baseline not bracketed). Few-engine students tune on 20 labelled validation engines. Validation and test score different mixes (33–45 % of windows at the cap against 11–22 % of test engines). The data control is confounded with teacher accuracy.
  - The main finding (distillation helps when the teacher has seen more data) is a careful confirmation, not a discovery.
  - Several poster statements were false or untested, and were removed (listed in D-055).
- **Why this way:** the panel will review the poster closely and it is printed on A3. Every statement must trace to a result file, and every font must be readable at A3 (body 12 pt, captions 9.6 pt, chart text 8–9 pt).
- **Alternatives and why not:**
  - Keeping the 40 × 30 in layout would print body text at about 10 pt and chart labels at about 7 pt on A3.
  - Keeping all four Outcomes charts goes against the team's request (keep 3 of 4).
  - Running new experiments, such as the baseline ladder extension at each fraction, needs GPU quota and time before the presentation. It is listed as the first follow-up instead.
- **When:** 2026-12-03 to 2026-12-04 IST.
- **Where:** `review-2026-12-03.md`; `poster/` (`RUL-KD-poster.pptx`, `.pdf`, `build_poster.js`, `make_poster_figures.py`, `check_poster_numbers.py`, figures); `README.md`; `paper/draft.md`; `results-26-10-2026.md`; decision log D-055; verification record §8.29.
## N-101 — Video plan checked against the code; poster wording fixed; live demo (2026-12-04)
- **What we did:**
  - Checked every claim of the video outline against the code, `results/` and the poster.
  - Fixed two poster statements (D-056).
  - Wrote and ran `demo/demo.py`.
- **What we found:**
  - The outline's hook ("985 weights predicted as well as 103,489") was false for FD001: student D is 1.34 RMSE worse there, 0.68 better on FD002 and 0.18 worse on FD003.
  - The poster's rule wording did not match `fewer.effect`.
  - The demo reproduces the stored test RMSEs exactly. Live CPU time on the laptop was 1.14 ms (T) and 0.33 ms (D), against the formal 21-round 1.00 / 0.32 ms in `costs.json`.
- **Why this way:** the video must show the actual working product and state nothing the code does not do.
- **Alternatives and why not:** a slideshow of results instead of a live run would not meet the guideline; retraining live takes too long and would not reproduce the reported numbers.
- **When:** 2026-12-04 IST.
- **Where:** `poster/build_poster.js`, `poster/RUL-KD-poster.pptx`/`.pdf`, `demo/demo.py`, decision log D-056.
## N-102 — Demonstration video (2026-12-04)
- **What we did:** built the video end to end. Narration was generated from the verified outline; the demo was run for real with pauses taken from the narration lengths; the slides were drawn in the poster's style; everything was assembled with ffmpeg.
- **What we found:**
  - The full unit-test run takes about 67 s with data loaded, too long for the demo slot. The demo therefore runs the poster number checker, and the 120 passing tests are stated in section 4 instead of being shown partially.
  - The first narration quoted absolute CPU times that did not match a later run; it now states the ratio.
- **Why this way:** Yash had no time to record; the guideline asks for a live demo of the working product. A paced real run keeps the program's own timing and outputs.
- **Alternatives and why not:**
  - A desktop screen capture would interrupt Yash's machine and depends on console fonts and window placement.
  - A slideshow of results only would not satisfy the guideline's live demo requirement.
- **When:** 2026-12-04 IST.
- **Where:** `video/` (`narration.py`, `make_audio.py`, `capture_demo.py`, `build_video.py`), `demo/demo.py` (new `--pause` option), `.gitignore`.
## N-103 — Video audit and redesign (2026-12-04)
- **What we did:** re-checked every spoken and on-screen claim against `results/`, the protocol, the proposal and the code; fixed the four over-reaching or missing statements (D-058); rebuilt the slides in a single-accent design; replaced the poster figure crops with charts drawn for 1080p from the result files.
- **What we found:** the earlier narration put size and speed "across five seeds", and said cost was measured on the test engines. Neither matches how `costs.py` works.
- **When:** 2026-12-04 IST.
- **Where:** `video/narration.py`, `video/build_video.py`, `video/make_video_figures.py`.
## N-104 — ElevenLabs narration (2026-12-05)
- **What we did:** re-voiced the video in Indian English using ElevenLabs (free plan, 10,000 credits; the 18 clips cost about 6,300).
- **What we found:**
  - Free accounts get HTTP 402 for library voices through the API, so the clips were made on the website.
  - The key first lacked read permissions; Yash enabled them.
  - Speech-to-text flagged five doubtful spots; Yash listened and confirmed all of them correct.
- **Why this way:** an Indian voice for a North Indian team, with no paid plan; a paid plan was offered and declined in favour of the website route.
- **To do:** delete or rotate the API key, which was pasted into the chat. Check ElevenLabs' free-plan attribution terms. Add the four photos, then rebuild with `python video/build_video.py` (the audio is already in `video/build/audio`).
- **When:** 2026-12-05 IST.
- **Where:** `video/narration_elevenlabs.py`, `make_clip_sheet.py`, `import_clips.py`, `build_video.py` (section 7 padding).
## N-105 — Venues and the IJPHM paper (2026-12-05)
- **Venues checked online:**
  - PHM Society 2027: abstract 20 Dec 2026 (optional), full paper 18 Apr 2027, conference 27–29 Sep 2027 in Long Beach; abstracts are not a prerequisite.
  - IJPHM: free, rolling, decision in about 8–12 weeks, no dual submission, APA style, CC BY 3.0 footnote.
  - TMLR: rolling, decision in about 9 weeks.
  - IEEE ICPHM 2027: the 1 Feb 2027 date comes from a snippet only; the site shows a placeholder.
- **Paper:** `paper/main.tex` with build scripts in `paper/`; build with TinyTeX pdflatex (twice).
- **Why this way:** the review recommended one story and honest wording, which needs no compute; Yash asked for existing results only.
- **When:** 2026-12-05 IST.


## N-106 — Paper authors filled in (2026-12-05)
- **What:** authors added to the paper (D-061); e-mail and licence still red TODOs.
- **GitHub contributors:** team members without push access should fork the repo, commit (e.g. their name in the README) and open a pull request; once Yash merges it into master they appear as contributors. Prakul already has 3 commits on master.
- **When:** 2026-12-05 IST.
