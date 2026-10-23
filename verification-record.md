# Verification record

Date: 2026-10-05. What was re-checked, against which source, and what came out. A claim not listed here has not been re-checked.

Method: PDFs converted to text with `pdftotext` (reading-order mode for tables, because layout mode scrambled multi-column tables); archive numbers re-read from the committed CSVs and logs; ratios recomputed by hand. Nothing was executed from the archive.

## 1. Errors found and fixed

| # | Where | What was wrong | Correct | Fixed in |
|---|---|---|---|---|
| E1 | `literature-survey.md` §2.9 | "Plain output-matching KD gives almost nothing in every paper (0.07–0.5 RMSE)" | True on FD001 only (0.07–0.49). On other subsets papers report up to 1.07 (CAKD, FD003) and 1.35–1.61 (A-DDF, FD002/FD004) | Survey §2.9, per-subset table added |
| E2 | `literature-survey.md` §2.9; `problem-statement.md` v0.1 | Student-alone FD001 range "13.3–15.7 for 9k–33k students" | 13.3 is LiteGKD's 0.41M-parameter student. For the 9k–21k students of KDnet-RUL, CAKD and A-DDF the range is 13.94–15.65 | Survey §2.9; problem statement v0.2 |
| E3 | `literature-survey.md` §0 | "64 distillation papers kept" | 64 matched, 59 kept after removing off-topic hits; pool file has 59 + 40 = 99 rows | Survey §0 |
| E4 | Chat summary of 2026-10-05 | A-DDF gap on FD002–FD004 given as "0.6–1.8" | 1.16–1.80 (16.02−14.43, 15.54−14.38, 18.02−16.22) | Stated here; the survey file already had 1.2–1.8 |
| E5 | Pass 1 and the archive's matrix | TBiGNet "10 runs, best result kept" | **Retracted correction.** I first reported this as not found (my keyword search used the wrong phrasing). On a full read, §4.2 of the paper states: "Each sub dataset is trained 10 times, and the best result is selected as the final result." The original claim was right; the set on which "best" is judged is not stated | `literature-review/02-small-models-and-deployment.md` §2.1 |
| E6 | Pass 1 (already logged as F-006) | A-DDF student-alone FD001 = 15.54, teacher 13.61 | 13.94 and 13.48 | Decision log F-006 |

## 2. Literature numbers confirmed against the source

| Paper | Checked | Result |
|---|---|---|
| KDnet-RUL | Table II all rows; Table III; Table IV; protocol paragraph | Student only 15.4 / 17.03 / 15.68 / 17.08; teacher 13.17 / 14.47 / 13.57 / 16.11; standard KD 15.33 / 16.51 / 15.49 / 16.85; L2-KD 15.14 / 16.21 / 15.39 / 16.99; KDnet-RUL 13.68 / 14.47 / 12.95 / 15.96. Weights 114,753 vs 8,949; TFPO 2,423,360 vs 52,400. Window 30, step 1, cap 130, 9:1 split, min-max, batch 256, Adam 1e-3, 160 epochs, "average of 5 repeats". **All match.** Extra: a conventional CNN student scores 17.24 alone on FD001 |
| CAKD | Table 2 all rows; Table 3; protocol | Student only 15.65 / 15.88 / 15.97 / 17.39; standard KD 15.44 / 15.57 / 14.90 / 16.85; FitNet 15.00 / 15.15 / 15.10 / 16.99; AT 13.48 / 14.43 / 13.23 / 16.03; PKT 13.57 / 14.41 / 13.17 / 15.94; RKD 13.63 / 14.31 / 13.19 / 16.07; CAKD 13.41 / 14.23 / 12.95 / 15.85. Raspberry Pi 3B+ 1.372 s vs 0.182 s, 24.92 MB vs 4.38 MB. Cap 130, 9:1 by engine, batch 64, 5 repeats. **All match.** Sizes are printed as "115 K" and "9 K" |
| A-DDF | Table 2, Table 4, Table 8; whole text searched for cap, run count, seeds | Numbers as in survey §2.3. Sizes 114,753 and 20,753. Cap value, run count and seeds are **not stated anywhere** in the paper. Transformer experiment is Fig. 14 only |
| LiteGKD | Table 4 column alignment, by recomputing each row's average | Teacher (11.78+16.82+11.97+19.62)/4 = 15.05 ✓; student 16.98 ✓; output-only KD 16.32 ✓; LiteGKD 15.45 ✓. Latency and energy from running text ✓ |
| Kurnianingsih et al. | Abstract (OpenAlex) and IEEE DataPort description | 147K → 33K (77.7%), INT8 3.98×, 70.9 KB, 1.6% RMSE cost, 56.8 / 83.9 ms, 3.5× variance reduction, 5 seeds, FD001. Abstract level only |
| Gupta audit | Abstract, §3, Table 3, Table 5 | −4.39 / −7.40; −1.119 to −0.206; 1,080 runs; seed controls split and initialisation; checklist fields; best leakage-safe LSTM 15.97 ± 0.45 on FD001 |
| TBiGNet | Result and ablation tables | 12.53 / 13.67 / 13.59 / 17.40; 1.89 K parameters; 131.59 K FLOPs; vanilla Transformer 15.11. The paper prints a mean of 14.20; the four values average 14.30 |
| CruiseBench | Searched for "4,081" / "4081" | Not present; the pass-1 figure stays withdrawn |

## 3. Archive findings confirmed against the committed files

| Claim in `findings-archived-work.txt` | Source re-read | Result |
|---|---|---|
| 10 seeds: FD001 teacher 14.64 ± 0.50, student 13.28 ± 0.91; FD002 13.42 ± 0.48, 12.45 ± 0.31 | `FD_FINAL_STDOUT.txt` summary lines | 14.644 ± 0.499; 13.277 ± 0.911; 13.416 ± 0.483; 12.446 ± 0.314 ✓ |
| 5 re-split table (§5.3) | `cv_summary_all.csv` | All twelve cells ✓ |
| Two result files differ from the log by single digits | `comparison_FD001.csv`, `comparison_FD002.csv` vs `comparison_all.csv` | 313.24 vs 288.24; 13.7327 vs 13.8327; 280.70 vs 295.70; 1.2827 vs 1.4827; 704.55 vs 730.55 ✓. Blank-line runs present ✓ |
| Hyperparameters chosen on test RMSE | `fd_mastery_sweep.py` (`idxmin` on `test_rmse`), `fd_mastery_sweep_stdout.txt` | ✓. FD001 winner d96_h2_l3 = 13.785 with neighbours 15.224 and 15.196 ✓ |
| Validation climbs after the best epoch under dropout 0.4 | `FD_FINAL_STDOUT.txt`, FD001 teacher | 13.456 at epoch 16, 19.628 at epoch 31, train 17–18 throughout ✓ |
| Size sweep flat from 1,657 to 78,785 parameters on FD001 | `tradeoff_sweep_all.csv` | 12.80–14.06; the 1,657-parameter model scores 13.13 ✓ |
| KD ablation best variant differs by subset | `kd_ablation_all.csv` | ✓ |
| Distilling from a 3-teacher ensemble: FD003 15.33 | `distill_ensemble_stdout.txt` | 15.327 ✓ |
| Parameter and latency ratios (§5.8) | `comparison_*.csv` | 25.8×, 3.0×, 11.6×; 1.26, 1.91, 0.98, 0.98 ✓ |
| Teacher beats the LSTM on 1 of 4 subsets in the pipeline run | `teacher_arch_sweep_all.csv`, `PIPELINE_LOG.txt` | ✓ |
| Scalers fitted before the validation split; zero-padded test windows; dropout before the output layer; unseeded LSTM baseline | `preprocessing.py`, `layers.py`, `evaluate.py` | ✓ by reading the code |
| FLOPs omit attention | Arithmetic on the d64/h4/l2 teacher | Input projection 32,640 + feed-forward 1,966,080 + head 2,080 = 2,000,800 of the reported 2,039,200 (98.1%); the rest is consistent with LayerNorm. No room for attention ✓ |

Not re-checked: the per-epoch claims about the dropout-0.2 runs in `PIPELINE_STDOUT.txt` and `teacher_sweep_v2_stdout.txt`; the 0.45 RMSE same-seed discrepancy explanation (marked "inferred" in the findings and still an inference); the seven plots.

## 4. How strong each premise of the study is

| Premise | Evidence | Strength |
|---|---|---|
| Published KD-for-RUL papers do not tune the student-alone baseline | KDnet-RUL, CAKD, A-DDF read in full; none describes tuning it | Solid for these three. Unknown for the paywalled papers and for Kurnianingsih |
| The student-alone number is unstable across papers | 15.40 vs 15.65 (FD001) and 17.03 vs 15.88 (FD002) for the same network, same group | Solid |
| No variance is reported | True for KDnet-RUL, CAKD, A-DDF. False for LiteGKD and Kurnianingsih | Solid, with the 2026 exceptions |
| Small models match large ones on C-MAPSS without KD | Archive size sweep (single seed, flawed protocol); A-DDF's own FD001 row (0.46 gap); TBiGNet 12.53 with 1,890 parameters | Suggestive only. Protocols differ and the archive is not citable. This is hypothesis H1, to be tested |
| Output-only KD does nothing | FD001: four papers agree (0.07–0.49). Other subsets: papers report up to 1.6 | Supported on FD001; **open** elsewhere |
| Temperature KD is mathematically inert for scalar regression | Kurnianingsih's abstract; the archive's own docstring showing the algebraic cancellation for squared error | The cancellation for squared-error forms is simple algebra and holds. The general claim depends on the loss form and has not been read in full |
| Nobody has done the planned study | Citation and keyword searches described in the survey §0 | Provisional. Four open-access papers unread; paywalled papers at abstract level; three databases not searched |
| Leakage-safe results sit above the published band | Gupta's best FD001 LSTM is 15.97 with a 15-epoch budget | One source, short training. A warning that our numbers may look worse than the literature, not a finding |

## 5. Full-text review pass (added 2026-10-05, late)

What changed in the evidence base when the 45 obtainable sources were read in full instead of at abstract level.

### 5.1 Errors found during the pass

| # | Where | What was wrong | Correct | Fixed in |
|---|---|---|---|---|
| E7 | Reading step | A wrong arXiv ID was used for Saputra et al. (ICCV 2019); the file fetched was an unrelated paper and was read before the mismatch was noticed | Paper re-fetched from the CVF open-access site and read in full | Review 5.2 is based on the correct paper |
| E8 | `literature-survey.md` v2 §0, §9 | "Four open-access papers could not be fetched" | Eight items: four publisher-blocked papers, the Applied Sciences ESP32 paper, the N-CMAPSS dataset paper, and two NTU repository items | Survey v3 §0, §9 |
| E9 | First draft of `literature-review/00-synthesis.md` §3 | A-DDF row gave the student as "LSTM/Transformer → smaller" and omitted three subsets; LiteGKD row had no numbers and said "no variance" | A-DDF: BiLSTM 114,753 → BiGRU 20,753, all four subsets filled. LiteGKD: 5 seeds, sd printed on FD001, numbers filled | Corrected against reviews 1.3 and 1.4 before the logs were written |
| E10 | Same draft, §4 | DAST seed sd "0.21–0.39" presented as covering FD001–FD004 | It is from the FD002 ablation table only (10 runs) | Synthesis §4 |
| E11 | `literature-survey.md` v2 §5 | arXiv 2607.16493 described from its abstract as showing leakage inflation "on C-MAPSS, IMS and a hydraulic set" | The split ablation is run on the bearing set only; the C-MAPSS split is by chunk, so engines are shared across splits | Survey v3 §5; review 3.4 |

### 5.2 Premises of §4, re-rated

| Premise | Change after the full read |
|---|---|
| Published KD-for-RUL papers do not tune the student-alone baseline | Now covers LiteGKD as well: its grid is described for the adapted baselines and for the loss weights, not for the student-alone arm (review 1.4). Still unknown for Kurnianingsih and the paywalled papers |
| Output-only KD does nothing | Has a derivation (blended-label identity), two linear-model proofs (reviews 5.4, 5.5), a bound from a forecasting paper (8.2) and three negative method-paper results (5.1–5.3). Still an empirical question for neural RUL models on FD002–FD004, and it does not cover binned-response, gated or function-matching variants |
| Small models match large ones on C-MAPSS without KD | One outside source under validation-based tuning: MLP 12.73 and LSTM 13.23 on FD001 with 30 trials (review 3.5), single seed. Upgraded from "suggestive only" to "supported by one independent single-seed study" |
| Nobody has done the planned study | 45 sources read in full or in main text; none has it. Two decisive papers still unread. Still provisional |
| Leakage-safe results sit above the published band | Second source: a re-run of DAST by other authors is 1–2 RMSE worse than published (review 3.3) |

### 5.3 Numbers taken from the 12 sources read last, and where they were read

All from reading-order text of the PDFs; none re-keyed from memory.
- arXiv 2610.01530, Table 4: per-model RMSE averaged over three tuning regimes; Table 2: share of training windows at the cap (39.4 / 39.5 / 49.4 / 49.2%).
- arXiv 2607.16493, Tables 5, 7, 12, 13: bearing accuracy by split; scaled RMSE and R² by model; same-backbone comparison.
- arXiv 2302.04730, Table 7: MAE, RMSE, NLL by method; §3.3: 60 trials, run counts, discarded runs.
- arXiv 2405.04336, Table 4: THGNN means and standard deviations; the second-hand KDnet row.
- PHM Europe 2026 (Abdouni et al.), Tables 2 and 3. Table 4 (ablation) was not legible and is not quoted.
- arXiv 2212.05772: protocol and parameter studies; its final comparison table was not legible and is not quoted.
- arXiv 2602.17565, 2607.15450, 2606.01292, 2407.04600: statements of the theorems as printed; formulas in the reviews are transcribed from the text, where some symbols were lost in extraction — check against the PDF before quoting a formula in the paper.
- arXiv 2502.08606: main-text findings only; three statements rest on unread appendices and are marked in review 6.7.

## 6. Final nine papers and folder clean-up (added 2026-10-05, night)

Note on file names: entries above that refer to `literature-survey.md` and `papers/` describe files that existed when the entries were written. `literature-survey.md` has since been folded into `literature-review/00-synthesis.md` and `09-search-method-and-unread-sources.md`; `papers/` was removed after its eight files were confirmed byte-identical (MD5) to copies in `past-papers/`.

### 6.1 Earlier statements that the full texts corrected

| # | Where | What was said | What the full text shows | Fixed in |
|---|---|---|---|---|
| E12 | Survey v2/v3 §2.4; matrix L04 | Kurnianingsih et al. described from the abstract as showing that KD is inert for scalar regression | The inertness shown is of the *temperature* (a cancellation identity plus a matched control). The broader null — six regression variants, none significant against a scratch twin — is for one pair whose teacher leads the student by 0.37 RMSE, with a teacher weaker than a GRU in the same table | Review 1.6; synthesis §4; matrix L04 |
| E13 | Survey v2/v3 §2.7; notes N-019 | The NTU thesis expected to be "the long form of KDnet-RUL/CAKD" | Neither is a chapter. C-MAPSS appears only in the reinforced-KD chapter. The thesis adds one three-seed table | Review 1.8 |
| E14 | Survey §2.6 | Reinforced KD listed as "IEEE TAI 2023" | Published in vol. 5 no. 6, June 2024 (online December 2023) | Review 1.7; matrix L07 |
| E15 | Synthesis v1 §1 and notes N-021 item 2 | "gains of 0.07–0.21 RMSE on FD001 in the three RUL papers that isolate a scalar output term" | A fourth paper, same pair as two of the three, reports 0.82 (Reinforced KD), and a fifth reports −0.18 (Kurnianingsih). The range on FD001 is −0.18 to 0.82 | Synthesis v2 §3.2 |
| E16 | Synthesis v1 §5 F-I and bottom line 5 | CAKD's attention-transfer result (13.48 on FD001) treated as the figure to replicate | The same group's later paper prints 13.91 for attention transfer with the same pair. There are two conflicting targets | Synthesis v2 §3.1 |
| E17 | Part 2 "What Part 2 establishes", item 3 | "latency on microcontroller- and CPU-class hardware is sub-millisecond to a few milliseconds" | True for CPUs; on an ESP32-S3 a 33k-parameter model takes 57–84 ms | Part 2 closing section |

### 6.2 Numbers taken from the nine papers, and where they were read

All from `pdftotext -raw` output of the supplied PDFs.
- Kurnianingsih et al.: Tables I–V (baselines, KD variants, compression pipeline, ESP32-S3 profile, branch ablation). The learning-rate exponent was lost in extraction and is not quoted.
- Reinforced KD: Table III in full. Cross-checked against CAKD's Table 2 as recorded in §2 above: the PKT rows are identical; the attention-transfer and RKD rows differ.
- Xu thesis: Table 4.5 (three seeds). Standard deviations 0.06 / 0.11 / 0.19 / 0.20 computed by me from the three values per subset (n − 1 denominator).
- Bakhtiyari et al.: Tables 1–4; the selection rule is the footnote printed under Tables 2 and 3.
- Qi et al.: Table 4 only; all other results in that paper are figures.
- ICT Express review: counts (48 studies; 34 / 9 / 5 by task; 15 / 5 / 21 / 2 / 3 / 2 by method) from the running text. The identities of the nine RUL studies were worked out from the citations in its §4.2.2 and its reference list.
- N-CMAPSS paper: Tables 1–8 and §3.
- TBiGNet: the best-of-ten sentence re-confirmed in the publisher PDF (it is in the experimental-setup paragraph).

### 6.3 Checks on the clean-up

- 53 review sections across parts 1–8 (10 + 7 + 7 + 7 + 8 + 7 + 4 + 3), counted after merging; no section number duplicated.
- A copy of the review folder and of `literature-survey.md` as they were before merging is in the session scratchpad; it is not kept in the project.
- `rul-kd-archived/` not touched.

### 6.4 Premises, re-rated once more

| Premise | Status |
|---|---|
| Published KD-for-RUL papers do not tune the student-alone baseline | Holds for all eight experimental papers read. In Kurnianingsih the budgets are simply not stated |
| The student-alone number is unstable across papers | Now three papers for one network: range 1.01 (FD001), 1.15 (FD002). Solid |
| No variance is reported | False for LiteGKD and Kurnianingsih; true for the founding group's three papers, which are single runs or unstated |
| Output-only KD does nothing | On FD001: −0.18 to 0.82 across five papers. Not established as a fact about the literature; established as an identity for the loss. The empirical claim to test is that the gain does not survive a tuned twin |
| Nobody has done the planned study | One paper has done one cell (FD001, no gap, null). The rest is open on the evidence of 53 full reads; three paywalled RUL-distillation papers remain at abstract level |

## 7. Final in-depth pass (added 2026-10-06)

All 54 PDFs were read again from their extracted text, in full and in order, and every review was rewritten to one template. Tables and figures that did not survive text extraction were rendered to images page by page and read from the image. This section records what that pass corrected, what it added, and how the result was checked.

### 7.1 Earlier statements that the pass corrected

| # | Where | What was said | What the source shows | Fixed in |
|---|---|---|---|---|
| E18 | Synthesis v2 §3 and §3.3; plan v1.2 item 1a; notes | KDnet-RUL's self-distillation gives "15.05 on FD002" | 15.05 on FD002 is the born-again row (15.13 / 15.05 / 14.86 / 16.15). The learning-during-teaching row is 14.52 / 15.65 / 15.05 / 17.24; its 15.05 is FD003 | Review 1.1; synthesis v3 §3.2; plan v1.3 item 1a |
| E19 | Synthesis v2 §2, §8, §9; part 9; README; matrix L06 | Ren et al. 2023 unread; summary taken from the systematic review ("3.68× fewer parameters, 1.59× faster") | Read in full. The 3.68× and 1.59× are the effect of re-parameterising the training-time student (70.29k → 19.09k), not teacher-to-student compression. The paper has a student-alone row, a teacher-free baseline row and no runs or variance | Review 1.11; part 9; matrix L06 |
| E20 | Notes N-030; README | The file added on 2026-10-06 was expected to be Cao et al. 2024 | It is Ren et al. 2023. Cao et al. is still not in `past-papers/` | README; part 9 §9.4; synthesis §9 |
| E21 | Notes N-021; earlier Part 2 summary | TBiGNet cited as showing a 1,890-parameter model at the level of much larger ones | Headline is the best of ten runs; FD003 is 13.59 in one table and 13.33 in another; ablation variants have 70–72k parameters against 1,890; the printed mean matches neither table | Review 2.1; Part 2 closing section; synthesis §7.6 |
| E22 | Notes N-021; earlier Part 2 summary | Zhou et al. (PHM 2021) cited for tiny models being sufficient for RUL | A vision paper whose RUL demonstration has MAE of 24–27 cycles | Review 2.3; synthesis §7.6 |
| E23 | Synthesis v2 §3 (LiteGKD row); review 1.4 as first written | LiteGKD's MAE table treated as a second set of measurements | MAE / RMSE is 0.780 in all forty cells (0.7796–0.7803, our division) | Review 1.4; synthesis §3.4 |
| E24 | Synthesis v2 §5; review 1.8 as first written | The thesis's three-seed table read only as "the journal figures are single runs" and as a small spread | The same table shows the method behind CAKD's row on FD002, FD003 and FD004 in one seed of three and on FD002 and FD004 in the three-seed mean | Review 1.8; synthesis §3.1 |
| E25 | Review 1.7 as first written | The component ablation of Reinforced KD "exists only as bars" | The thesis prints the bar values: output loss alone and feature loss alone are both 13.3 on FD001 (14.6 student alone; 13.1 both) | Review 1.8 |
| E26 | Review 1.10 as first written | The systematic review's descriptions of the RUL papers taken as accurate summaries | Four do not match the papers (MDER's ratios; KDnet-RUL's second stage; two figures attributed to Reinforced KD; exchanged reference numbers for the bearing papers), and "typically less than 10% RMSE increase" cites a paper with a 22% increase | Review 1.10 |
| E27 | Review 1.9 (draft of this pass) | N-CMAPSS said to have "no DS08b" | The dataset paper says DS08 is provided in five files, a–e | Review 1.9 (corrected before assembly); review 3.7 |
| E28 | README and decision log D-022 | Five "Monopoly — Nowhere Else to Go" files recorded as present in `past-papers/` | Not in the folder on 2026-10-06 (54 PDFs and the README only). They were not removed by this work | README |

### 7.2 Numbers computed by us in this pass (not printed in the sources)

| Quantity | Value | From |
|---|---|---|
| Parameters of a bidirectional 5-layer LSTM (hidden 32, 14 inputs) plus a 64 → 32 → 1 regressor | 112,640 + 2,113 = 114,753 | KDnet-RUL's layer description and Table IV total |
| MAE / RMSE over LiteGKD's forty table cells | 0.7796–0.7803 | LiteGKD's two result tables |
| Mean and sample sd of the thesis's three seeds | 13.02 / 14.25 / 12.86 / 15.86; 0.06 / 0.11 / 0.19 / 0.20 | Xu thesis Table 4.5 |
| Share of the cloud's accuracy gain recovered by the hybrid in Kumar et al. | 87% over the float edge model, 90% over the INT8 model (paper states 97.3%) | Accuracies 62.5, 59.5, 74.0, 72.5 printed in the paper |
| Order of size of KTHDN's student | about 2,800 parameters (128 → 20 → 10 → 1) | Qi et al., network table |
| Sign test on Abdullayev's best win–tie–loss counts | 64–6–42: p ≈ 0.04; 62–8–42: p ≈ 0.06, unadjusted | Abdullayev et al. tables |
| THGNN pooled N-CMAPSS result implied by its per-unit rows | 4.58 against 5.59 reported | THGNN N-CMAPSS table |
| Range of the same student trained alone across three papers | 1.01 (FD001), 1.15 (FD002), 0.63 (FD003), 0.31 (FD004) | Reviews 1.1, 1.2, 1.7 |

### 7.3 Values read from rendered images, not from text

- Ren et al. 2023: Tables II–VI (vector graphics in the PDF).
- MDSA: the ablation (Figures 10 and 15); values read by eye and marked so in review 4.5.
- A-DDF: the Transformer-to-pruned-Transformer figure; read by eye and marked.
- Dang et al. (ridge theory): Table 2's tick marks, lost in extraction.

### 7.4 Checks on the assembled files

- 54 review sections across parts 1–8 (11 + 7 + 7 + 7 + 8 + 7 + 4 + 3). The assembly script asserts that each review file begins with its own section number; every review contains the headings "Critical assessment" and "What it means for our study" (searched after assembly: none missing).
- About 99,500 words in the eight part files (was about 33,000 before the pass).
- 54 PDFs in `past-papers/`, one per review section, listed and matched by section number.
- `01x-in-depth-rewrite-IN-PROGRESS.md` deleted after its four reviews were confirmed present in part 1.
- `rul-kd-archived/` not touched.

### 7.5 Premises, re-rated a last time

| Premise | Status |
|---|---|
| Published KD-for-RUL papers do not tune the student-alone baseline | Holds for all nine experimental papers read |
| The student-alone number is unstable across papers | Solid: three papers for one network; and the one three-seed table removes the newest method's lead on three subsets |
| Output-only KD of a scalar is label blending | An identity; printed as such in MDER; conceded in the thesis |
| The teacher is needed for the reported gains | **Not established.** Four teacher-free rows in three papers recover 0.3–1.9 RMSE. Single tables, no variance; this is now hypothesis H7 |
| Small models are capacity-limited on C-MAPSS | Not supported: a 10k-parameter model, an MLP and a tree ensemble are at or below the KDnet-RUL teacher under stated protocols (reviews 4.6, 3.5), each on few or single seeds |
| Nobody has done the planned study | Holds on 54 full reads. Cao et al. 2024 (teacher-free RUL distillation) is the one unread paper that touches H7 |

## 8. Experiment harness and runs (added 2026-10-22)

What was checked about the capstone code and the Kaggle runs, how, and what came out. The independent script is kept with the code as `code/tests/verify_independent.py`.

### 8.1 The GPU is really used

| Check | Evidence | Result |
|---|---|---|
| Kaggle session has a GPU | Log of kernel `ashdev07/rulkd-timing` v2: `torch 2.11.0+cu128 cuda True Tesla T4` | ✓ |
| Runs trained on it | Every result file from that kernel records `"device": "cuda"` (four files, downloaded and read) | ✓ |
| Quota is being consumed | `kaggle quota` on 2026-10-22: 0.29 h of 30 h used while `rulkd-grid-1` runs | ✓ |

### 8.2 Independent re-implementation of the data pipeline and cost formulas

A separate script written from the protocol text (it does not call the project's loading, scaling or windowing code) was run on the local C-MAPSS copy and compared with `rulkd`'s output for seed 0. **32 checks; all pass.**

| Item | Result |
|---|---|
| Regimes: 1 on FD001, 6 on FD002; every test regime occurs in training | ✓ |
| Engine split 80/20, disjoint, complete; changes with the seed | ✓ (properties only; the random draw itself is project-specific by design) |
| Per-regime z-score from training engines only; training and validation windows (FD001 14,820 / 3,911; FD002 39,021 / 9,798 windows of 30 × 14) and labels | identical to `rulkd` within 1e-5 ✓ |
| Test inputs: last window per engine, left-padded, scaled with the seed's training statistics (100 and 259 engines); test truth = min(RUL, 125) | identical ✓ |
| NASA score formula (e < 0: exp(−e/13) − 1; e ≥ 0: exp(e/10) − 1) on a hand-computed case (2.876387) and late > early | ✓ |
| Multiply–accumulates of all five models counted by forward hooks on every linear layer plus the attention products, against the formula of §10 and the table | equal for T, A, B, C, D ✓ |
| Parameter counts of all five models | equal to the table ✓ |

Limitation of one check: the script's "no validation statistics in the scaler" line is a weak test and is not counted as evidence. The evidence that validation engines do not enter the scaler is that windows scaled with training-engine statistics only are identical to the project's.

### 8.3 Test files cannot reach training or selection

Every code path that opens `test_*.txt` or `RUL_*.txt` was listed: only `data.load_test` / `data.prepare_test`, called only from `evaluate_test.py`, which refuses to run if `test_metrics.csv` exists and refuses to start while any final run is missing. Unit test 10 forbids test-file access during training. The unit test of §2.1 reads the test files' row counts only. ✓

### 8.4 Same result on CPU and GPU

Run `FD001_D_alone_s0_0ef253d5` (student D, seed 0) trained on Kaggle's T4 and again on this machine's CPU (torch 2.9.1+cpu): same run name (same settings hash), best epoch 41 on both, 51 epochs on both, best validation RMSE **13.631794 on both**, largest per-epoch validation difference 0.000003. The teacher run `FD001_T_alone_s0` gave 14.829 on the GPU and 14.83 in the CPU check of 2026-10-06. ✓ Results do not depend on the device, and a seed reproduces its run.

### 8.5 Code read against the protocol

Read line by line on 2026-10-22 against §5–§8: the losses (`kd_out` blend, KL from teacher row to student row, last block, head-averaged), the teacher in `eval()` under `no_grad`, AdamW settings, warm-up per step over 3 epochs, clipping at 1.0, early stopping with patience 10 and restoration of the best epoch, the tie-break order, the tuning sequence (12 + 4 + 4 trials, seed 0), the frozen-settings hash, the order of final runs, the `self` arm (alone B of the same seed as teacher, initialisation seed 100 + s), and the report's verdict rules (§14). No discrepancy found.

### 8.6 Amendment A code (2026-10-22)

| Check | Result |
|---|---|
| Names of all 438 main-grid runs recomputed with the amended `train.run_name` | 0 changed ✓ |
| Unit tests 12–16 (name pinned to a real Kaggle run; engine fractions; ensemble averaging; ensemble-teacher and fraction runs; plan ↔ expected rows) | 21 of 21 pass ✓ |
| Dry run of `amend.py` on the real results folder | 1,300 planned, 100 already done, 1,200 to run — as protocol §17.3 ✓ |
| **End-to-end rehearsal** on a throwaway folder (1-epoch runs, FD001, students B and D, seeds 0–1, sanity gate disabled because 1-epoch models cannot pass it; numbers are not results): tuning and main grid (61 runs) → amendment (64 runs) → one-time test evaluation (62 rows) → second evaluation attempt → costs → report | every stage ran; the second evaluation was **refused** ✓; tables 1–3 and four figures written ✓ |
| Ensemble scoring cross-checked by an independent computation (members' predictions averaged by hand, clipped, RMSE): 6 ensembles (T, B, D × seeds 0–1) | equal to the code to 2 decimals in all six; MSE of each ensemble ≤ mean MSE of its members (Jensen) in all six ✓ |
| Ensemble costs measured as deployed (five members evaluated in sequence), not multiplied: e.g. local CPU, `ET` 517,445 parameters, 2.03 MB, 33.2 MFLOPs, 4.01 ms against `T` 1.00 ms | ✓ (local-CPU timings from the rehearsal; the reported ones are measured once at the end) |
| Figures rendered and inspected; two layout defects fixed (clipped axis label; legend missing entries when the first panel is empty) | ✓ |
| Palette: four arm colours from the reference categorical palette run through the dataviz validator (lightness, chroma, colour-blind separation, normal-vision floor): pass; contrast below 3:1 for three colours, so each arm also has its own marker shape and the numbers are in CSV tables | ✓ |

### 8.7 Amendment output received intact and complete (2026-10-23)

| Check | Result |
|---|---|
| Kernel `ashdev07/rulkd-amend-1` status | COMPLETE; log ends `done: 1200 new runs in 427.7 min`; no time-guard stop ✓ |
| Environment in the log | `torch 2.11.0+cu128 cuda True Tesla T4`; 21 of 21 unit tests passed on Kaggle before the runs ✓ |
| Transfer: output packed on Kaggle by a CPU-only kernel (`ashdev07/rulkd-pack-1`) into one zip with a SHA-256 manifest computed on Kaggle; zip downloaded and unpacked locally | 3,300 files; `sha256sum -c` passes for every file ✓ |
| Main-grid files inside the amendment output (restored from `rulkd-grid-1`) compared byte for byte with the separate `rulkd-grid-1` download | 878 of 878 identical ✓ |
| `configs_frozen.json` in the amendment output vs the grid-1 copy | identical; SHA-256 check in `amend.load_frozen` passes ✓ |
| Completeness: `amend.py --dry-run` on the combined `results/` | 1,300 planned, 1,300 done, 0 to run ✓ |
| Completeness for the tables: every row of `evaluate_test.all_rows` (280 main + 900 amendment) has its `.json` and `.pt`, ensemble members included | 1,180 rows, 0 missing ✓ |
| Code that trained the amendment (copy inside the output) vs the local code | `train.py`, `data.py`, `model.py`, `amend.py`, `validation_report.py`, tests: identical; `grid.py`: identical apart from line endings; `__init__.py`: the comment added for `%%writefile`. `costs.py`, `evaluate_test.py`, `report.py` differ: the Kaggle copy is the pre-amendment version, extended locally (N-052) after the kernel was pushed; none of the three is used in training ✓ |
| GPU time of all 1,638 result files (tuning + main + amendment) | 10.02 h ✓ |

### 8.8 Reference rows (2026-10-23)

| Check | Result |
|---|---|
| Reused tuning files reproduce: re-fit of FD001 GBT trial 1 (seed 0) | val RMSE 12.61476821303857, identical to the saved value ✓ |
| Final seed-0 validation equals the tuning winner, all four model/subset pairs | 12.614 / 12.337 / 15.456 / 15.594 match ✓ |
| Test read once | `test_metrics_reference.csv` absent before the run; written once (40 rows, 10 seeds × 2 models × 2 subsets) ✓ |
| Main tables unaffected | `table1–3.csv` regenerated; SHA-256 unchanged (`30372bb2…`, `f55058aa…`, `c7055796…`) ✓ |
| Figures read back after regeneration | Figure 1 reference lines at 12.5/14.3 (FD001), 14.0/14.8 (FD002), matching `table4.csv`; legend moved below the panels so it covers no data; Figure 5 r values match F-016 ✓ |

### 8.9 Amendment B code (2026-10-23, before the first §18 run finished)

| Check | Result |
|---|---|
| Unit tests (local CPU, real data) | 67 passed; 3 skipped (GPU determinism tests 24, run on Kaggle before any run; a failure stops the notebook) |
| Existing runs reload under the new code and give their stored validation RMSE | FD001 D s0 13.631794 → 13.631795; FD002 T s3 18.725252 → 18.725252; FD001 A kd_attn s7 16.084968 → 16.084968; FD002 C s9 19.574206 → 19.574204 (differences ≤ 2e-6: GPU-trained, CPU-evaluated) ✓ |
| Initial weights of the five original sizes vs the pre-change `model.py` (same seed) | identical, all tensors ✓ |
| Window-30 reference path unchanged | FD001 MLP tuning trial 1 reproduces 13.1183475062 to every digit ✓ |
| Run names of all earlier runs | unchanged (`window` enters the hash only when set; test 17 checks the Kaggle name `FD001_D_alone_s0_0ef253d5`) ✓ |
| Parameter counts of every new model and window | equal §18.2's table (test 18; MLP 31,169 / 58,049, test 18b) ✓ |
| Analytic MACs, Transformers (time and sensor, windows 30 and 60) | PyTorch's FLOP counter matches everything except the attention products, which it does not see in the fused attention kernel; counted = 2 × (MACs − 2·L·n²·d) exactly, for all 12 cases (test 19) ✓ |
| LSTM | output equals a hand-written LSTM of matrix products (tolerance 1e-5) and the FLOP counter on that version equals 2 × analytic MACs, all 6 cases (test 20) ✓ |
| Window 60 vs 30, both subsets | identical labels in training and validation; the last 30 rows of every 60-window equal the 30-window (test 22) ✓ |
| Determinism, CPU | same seed twice gives identical validation RMSE per epoch for LS, SD, D@60, LS@60 (test 23) ✓ |
| End-to-end rehearsal (throwaway settings; disposable copy of the data with **all test labels replaced by zeros**, so no real test answer was read) | tune → freeze → finals → restart re-runs nothing → CPU models saved without test read → one evaluation writes the expected 8 rows with correct windows and parameter counts → second evaluation refused ✓. The first rehearsal found that the final-run list was bound to the module's configuration list at import; changed so finals and evaluation read it from the frozen file |
| Kaggle notebook | all 13 embedded source files equal the local files; test-evaluation cell off ✓ |

### 8.10 Padding control and per-engine test predictions (2026-10-23, before any §18 result was read)

| Check | Result |
|---|---|
| Premise of F-018: consecutive raw rows never identical | 0 of 20,531 (FD001), 0 of 53,499 (FD002) ✓ |
| `report_families.padding_tests` on synthetic inputs with known effects | verdicts as constructed: −1.0 unpadded gain → "window 60 is more accurate"; 0 → "no detectable difference"; test subset counts the right engines (31 of 40 with ≥ 60 cycles) (test 31) ✓ |
| `report_families.tests` on synthetic inputs | primary verdict, C1, C2 and representatives chosen on validation as constructed; duplicate configurations refused (tests 29, 30) ✓ |
| Rehearsal with per-engine output (test labels zeroed) | 800 engine rows = 8 rows × 100 engines; cycles 31–303 as in `test_FD001`; per-engine RMSE reproduces every aggregate row (max difference 4.8e-6, float32 vs float64) ✓ |
| `padding_control.py` self-checks (run when results exist) | refitted window-30 MLP/GBT must reproduce their stored validation RMSE to 1e-6; every loaded GPU run must reproduce its stored validation RMSE to 1e-3; asserts stop the script otherwise |
| Unit tests | 70 passed, 3 GPU-only skipped ✓ |

### 8.11 Kaggle run `ashdev07/rulkd-families-1` v1 (Amendment B, 504 GPU runs) — download and checks (2026-10-23, before any §18 test read)

| Check | Result |
|---|---|
| Kernel status | COMPLETE (checked 11:57 IST); log ends "done: 504 new runs in 211.8 min"; no traceback ✓ |
| Unit tests on Kaggle (Tesla T4, torch 2.11.0+cu128) | "70 passed in 62.73s", 0 skipped; the pytest cache lists 70 test ids, including `test_24_new_runs_deterministic_gpu[LL]`, `[LM]`, `[SA]` — GPU determinism ran and passed ✓. the Kaggle copy had test functions 01–28 and 18b (29 functions; 70 cases with parametrisation); tests 29–31 (report/padding analysis, no training code) were written after the push |
| Sources the run used vs local code | identical: `data.py`, `model.py`, `train.py`, `families.py`, `reference.py`, `amend.py`, `evaluate_test.py`, `validation_report.py`; line endings only: `grid.py`, `report.py`; builder placeholder comment: `__init__.py`; changed after the push and not used in training: `costs.py` (`measure_families` added) ✓ |
| Frozen plan | `configs_frozen_families.json` SHA-256 `1fa667d8…` equals its `.sha256` file; plan in the file equals `families.CONFIGS`, datasets FD001/FD002, 60 epochs ✓ |
| Run files | 504 `.json` + 504 `.pt`, none unpaired; all 240 planned finals present; every run name equals the hash of its stored config; 11 tuning + 10 final runs for each of 24 dataset × configuration cells; device `cuda` for all 504 ✓ |
| Parameter counts | every run equals the §18.2 table (`model.EXPECTED_PARAMS_B`) ✓ |
| Import into `results/` | no name collisions before copying; 1,010 files copied (3,299 → 4,309); all byte-identical to the download; kernel log kept as `results/families_kaggle_log.json` ✓ |

### 8.12 §18 test read and analysis (2026-10-23)

| Check | Result |
|---|---|
| Padding control run | 320 rows (2 subsets × 10 seeds × 8 configurations × 2 windows); self-checks passed: GPU runs reproduce stored validation RMSE ≤ 1e-3, refitted window-30 MLP/GBT ≤ 1e-6 ✓ |
| Test read happened once | `evaluate_families` ran at 15:51 IST; before it neither `test_metrics_families.csv` nor `test_predictions_families.csv` existed; the script refuses a second run ✓ |
| Row counts | 280 metric rows = 240 GPU + 40 CPU; 10 seeds in every cell; 50,260 engine rows = 140 × 100 (FD001) + 140 × 259 (FD002) ✓ |
| Validation RMSE in the metric file | equals the value in each run's JSON for all 240 GPU rows ✓ |
| Per-engine predictions | reproduce every aggregate RMSE (max difference 1.6e-6) ✓ |
| Truth | per-engine truth equals NASA `RUL_FD00x.txt` capped at 125 (100 and 259 engines) ✓ |
| Primary comparison | recomputed by hand from the metric file: FD001 `SA`@60 − GBT@60 +0.640, FD002 `SD`@60 − GBT@60 +0.359, 2 of 10 seeds each — equals `families_tests.csv` ✓ |
| Engine counts in the padding test | ≥ 60 cycles: 88 of 100 (FD001), 221 of 259 (FD002) — equals F-018's counts ✓ |

### 8.13 §18 costs (2026-10-23)

| Check | Result |
|---|---|
| Truncated GBT equals evaluated prediction | asserted inside `measure_families` for FD001/FD002 × window 30/60 (np.array_equal on seed-0 validation windows); run completed, exit 0 ✓ |
| Network FLOPs | analytic `model.macs` × 2 (tests 19–20 tie them to the FLOP counter / hand-written LSTM) ✓ |
| Report includes costs | `families_table.csv` regenerated with `inference_ms` for every row ✓ |
