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

### 8.14 §19 harness — checks before any §19 GPU run (2026-10-23/24, local CPU; nothing pushed)

| Check | Result |
|---|---|
| Noise off reproduces the committed `train.py` | 4 runs (`T`, `D` × FD001, FD002; seed 3, 3 epochs, CPU), old code vs new: identical run names, identical validation histories at full precision, identical training error, byte-identical weights ✓ |
| New unit tests 32–38 | 6 passed, 1 GPU-only skipped (test 34, noise determinism on the GPU; runs on Kaggle before any run) ✓ |
| Full local suite | `pytest -q -rs tests`, 2026-10-24 02:46–02:47 IST: **76 passed, 4 skipped** (all 4 "no GPU": test 24 × 3, test 34) ✓ |
| End-to-end rehearsal (`scratchpad/rehearse_teacher.py`; budget patched to 1 epoch, patience 1; copies of the 50 §7 seed 1–5 JSONs; separate folder, `results/` untouched) | first attempt stopped by Claude Code for low memory after 71 runs (no frozen file written); resumed, finished-run files skipped by name; tune → freeze (SHA-256 file written) → confirmation: "done: 119 new runs in 21.6 min" ✓ |
| Plan vs disk | planned 190, new on disk 190, missing 0, unplanned 0 ✓ |
| Restart | second `main()` call: "done: 0 new runs" ✓ |
| Independent re-derivation (`scratchpad/check_rehearsal_independent.py`, reads only the raw JSONs, written from §19.3/§19.5 text) | 14 trials for each of the 10 dataset × model cells with exactly the §19.3 grid; all 10 frozen choices re-derived, 0 mismatches; 50 confirmation runs, all at the frozen settings, seeds 1–5; §19.5 numbers (means, S*, sd, margin, lead, wins, verdict) equal `teacher_report` to 3 decimals ✓ |
| §7 comparison column | `val_s7` in `teacher_search_table.csv` equals the mean of the 50 §7 runs found directly in `results/` (alone, 60 epochs, patience 10, §7 frozen settings, seeds 1–5); max difference 1.8e-15 ✓ |
| Report outputs | `teacher_search_trials.csv` 140 rows (10 × 14), `teacher_search_table.csv` 10 rows ✓ |
| Kaggle notebook `code/kaggle/rulkd-teacher-1` (built, **not pushed**) | 16 embedded files: 15 byte-identical to local code, `__init__.py` is the builder's placeholder for an empty file; run cell `python -m rulkd.teacher_search --out results --max-hours 11`; `RUN_TEST = False`; metadata private, GPU, no internet, `behrad3d/nasa-cmaps`, no earlier kernels attached ✓ |

The rehearsal's verdicts ("not established" on both) come from 1-epoch runs and carry no information about §19's outcome; they only show the rule is computed as written.

### 8.15 Kaggle run `ashdev07/rulkd-teacher-1` v1 (Amendment C, 190 GPU runs) — download and checks (2026-10-24, validation only)

| Check | Result |
|---|---|
| Kernel status | COMPLETE (checked 11:09 IST); log ends "done: 190 new runs in 170.9 min"; no traceback ✓ |
| Unit tests on Kaggle (Tesla T4, torch 2.11.0+cu128) | "80 passed in 65.65s", 0 skipped — includes the GPU-only tests 24 (×3) and 34 (noise determinism) ✓ |
| Sources the run used vs local code | identical: 13 modules and `tests/test_protocol.py`; line endings only: `grid.py`, `report.py`; builder placeholder: `__init__.py` ✓ |
| Frozen settings | `configs_frozen_teacher.json` matches its `.sha256`; max_epochs 200, patience 20, seeds 1–5 ✓ |
| Run files | 190 `.json` + 190 `.pt`, none unpaired; planned 190 = on disk, missing 0, unplanned 0; every run name equals the hash of its stored config; device `cuda` for all 190; every run has max_epochs 200, patience 20 ✓ |
| Parameter counts | T 103,489, A 18,625, B 5,217, C 2,993, D 985 ✓ |
| Import into `results/` | no name collisions; 382 files copied (4,320 → 4,703 with the log), all byte-identical to the download; kernel log kept as `results/teacher_kaggle_log.json` ✓ |
| Report | `python -m rulkd.teacher_report --out ../results`, exit 0; `teacher_search_table.csv`, `teacher_search_trials.csv`, `teacher_search_report.txt`; log `results/teacher_report_log.txt` ✓ |
| Independent re-derivation (`scratchpad/check_rehearsal_independent.py`, budget 200/20) | 0 mismatches in the 10 tuning choices; 50 confirmation runs at the frozen settings; §19.5 means, S*, sd, margin, lead, wins and verdict equal the report ✓ |

### 8.16 §20 harness — checks before the §20 GPU run (2026-10-24, local CPU)

| Check | Result |
|---|---|
| Tests 39–44 | 6 passed (edges and ladders; the extension rule on synthetic scores incl. ties, ladder end, later settings starting from accepted values; step bound 60 per the real §19 settings, longest path = 180 distinct names, none a §19 name; start runs = §19 names; JSON round trip of ladders and names; no test-file access) ✓ |
| Test literal vs frozen file | `S19` in the tests equals `results/configs_frozen_teacher.json` settings ✓; all 30 start runs (seeds 0–2 at the §19 settings) exist in `results/` ✓ |
| Full local suite | 2026-10-24 13:51–13:52 IST: **82 passed, 4 skipped** (all "no GPU") ✓ |
| CPU rehearsal (`scratchpad/rehearse_extend.py`, 1-epoch §19 rehearsal folder as start; `results/` untouched) | first attempt stopped by Claude Code for low memory after 96 runs; resumed on Yash's "continue"; "done: 160 new runs in 21.5 min"; settings frozen with SHA-256 ✓ |
| Rehearsal counts | 256 new runs = 156 ladder-step runs (52 steps × 3, all distinct, ≤ bound) + 100 confirmation runs, nothing else; restart: 0 new runs; report printed the §19.5 decision ✓ |
| **Fault found and fixed in the rehearsal** | the first rehearsal check used `max_trial_names`, which varied each setting only from the start point; after an accepted step, later steps start from the accepted value, so their names were outside that set (87 of 156 inside). The run itself was correct (the independent check below agreed); the bound function was wrong. Replaced by `max_steps` (count bound) and `trial_names` (replays the frozen steps and asserts they lead to the frozen setting); test 41 rewritten to cover a path with accepted steps. No run was affected ✓ |
| Independent re-derivation (`scratchpad/check_extend_independent.py`, no `rulkd` import, ladders typed from §20.3) | 0 setting mismatches; 52 steps identical to the frozen list; 100 confirmation runs, 0 missing, 0 unplanned; 0 unexplained seed 1–2 runs; §19.5 numbers equal the report ✓ |
| Notebook `code/kaggle/rulkd-extend-1` | 18 embedded files identical to local code; run cell `python -m rulkd.teacher_extend --out results --max-hours 11`; `RUN_TEST = False`; private, GPU, no internet, `behrad3d/nasa-cmaps`, kernel source `ashdev07/rulkd-teacher-1` (restores the §19 frozen file and runs) ✓ |
| Push | 2026-10-24 13:53 IST, "Kernel version 1 successfully pushed" ✓ |

Rehearsal verdicts come from 1-epoch runs and carry no information about §20's outcome.

### 8.17 Kaggle run `ashdev07/rulkd-extend-1` v1 (Amendment D, 203 GPU runs) — download and checks (2026-10-24, validation only)

| Check | Result |
|---|---|
| Kernel status | COMPLETE (checked 16:49 IST); log ends "done: 203 new runs in 170.1 min"; no traceback, no time-guard stop ✓ |
| Unit tests on Kaggle (Tesla T4, torch 2.11.0+cu128) | "86 passed in 69.51s" ✓ |
| Sources the run used vs local code | identical: 14 modules and `tests/test_protocol.py`; line endings only: `grid.py`, `report.py`; builder placeholder: `__init__.py` ✓ |
| Frozen settings | `configs_frozen_extend.json` matches its `.sha256`; start equals the §19 frozen settings; max_epochs 200, patience 20, seeds 6–10 ✓ |
| Run files (`scratchpad/verify_extend_download.py`) | 203 new `.json` + 203 `.pt`, none unpaired; new on disk = ladder-step runs (123, replayed by `trial_names`, ≤ bound 180) + confirmation (80), nothing else; every name equals the hash of its stored config; device `cuda`, budget 200/20 for all 203 ✓ |
| Parameter counts | T 103,489, A 18,625, B 5,217, C 2,993, D 985 ✓ |
| Download files shared with `results/` | all byte-identical ✓ |
| Import into `results/` | no collisions; 408 files copied (4,707 → 5,116 with the log), all byte-identical; log kept as `results/extend_kaggle_log.json` ✓ |
| Report | `python -m rulkd.teacher_extend_report --out ../results`, exit 0; log `results/teacher_extend_report_log.txt` ✓ |
| Independent re-derivation (`scratchpad/check_extend_independent.py`, budget 200/20) | 0 setting mismatches; 41 steps identical to the frozen list; 80 confirmation runs, 0 missing, 0 unplanned; §19.5 numbers equal the report ✓ |
### 8.18 §21 harness — checks before the §21 GPU run (2026-10-24, local CPU)

| Check | Result |
|---|---|
| Code changes | `data.add_age` + `prepare(age=)`; `model.build(n_inputs=)` (time-attention Transformers only, else assertion); `train`: optional key `age` (None or True; `alone` time-attention Transformers only), `n_inputs_of`, `add_noise` (no noise on the cycle-number column); new `rulkd/age_control.py` (driver + §21.4 report); builder: `age_control` module, no `--seeds` ✓ |
| Before/after equivalence, `age` unset (`scratchpad/equiv_s21.py`; code copied to `scratchpad/code_before_s21` before any edit) | FD001 `D` seed 6, 3 epochs, noise 0.2 and FD002 `C` seed 7, 2 epochs, no noise: names, per-epoch history, val RMSE, parameter counts and every weight byte identical between the two code versions; imports confirmed from each folder ✓ |
| `S20` literal in the tests | equals `results/configs_frozen_extend.json` settings ✓ |
| Unit tests 45–52 | age channel values, padding with cycle 1, training-only statistics, sensors and labels unchanged (both subsets); params + d for every size, other families refused; no noise on the cycle number and the no-age noise equal to the §19.3 expression; names unchanged without `age`, guards; 2-epoch age run deterministic and reloads to its stored val RMSE; plan 40 + 40 names, without-age = §20 student confirmation; decision rule on synthetic data (E1, floor, sd margin, 3 wins, harmful); no test-file access ✓ |
| Full suite (CPU) | "95 passed, 4 skipped in 89.74s"; the 4 skipped are the GPU-only tests ✓ |
| CPU rehearsal (`scratchpad/rehearse_age.py`, copy of the 1-epoch §20 rehearsal folder; `results/` untouched) | "done: 40 new runs in 5.8 min"; new runs = the 40 planned age runs; restart "done: 0 new runs"; report written ✓ |
| Independent re-derivation (`scratchpad/check_age_independent.py`, no `rulkd` import) on the rehearsal | 40 planned, 0 missing, 0 unplanned; params = without-age + d; every Δ, margin, win count, flag, `S*` and outcome equal the report ✓ |
| Notebook `code/kaggle/rulkd-age-1` | 19 embedded files identical to local code; run cell `python -m rulkd.age_control --out results --max-hours 11`; `RUN_TEST = False`; private, GPU, no internet, `behrad3d/nasa-cmaps`, kernel source `ashdev07/rulkd-extend-1` (its output holds the §19 and §20 results and both frozen files) ✓ |

Rehearsal numbers come from 1-epoch runs and carry no information about §21's outcome.
### 8.19 Kaggle run `ashdev07/rulkd-age-1` v1 (Amendment E, 40 GPU runs) — download and checks (2026-10-24, validation only)

| Check | Result |
|---|---|
| Kernel status | COMPLETE (checked 19:33 IST); log: "restored 790 result files", "done: 40 new runs in 31.3 min"; no traceback, no time-guard stop ✓ |
| Unit tests on Kaggle (Tesla T4, torch 2.11.0+cu128) | "99 passed in 72.17s" (includes the 4 GPU-only tests) ✓ |
| Download | full download failed repeatedly (SSL EOF from `www.kaggleusercontent.com`); downloaded with `--file-pattern` the 40 runs (json + pt), `rulkd/`, `tests/test_protocol.py`, the frozen files and the log (plus one restored file, `FD001_A_alone_s0_0b8ca852.json`, byte-identical to `results/`). The other restored files were not re-downloaded; they came from `rulkd-extend-1`, already checked in §8.17 ✓ |
| Sources the run used vs local code | 16 modules and `tests/test_protocol.py` identical; line endings only: `grid.py`, `report.py`; builder placeholder: `__init__.py` ✓ |
| Frozen files | `configs_frozen_extend.json`, `configs_frozen_teacher.json` and both `.sha256` byte-identical to `results/` ✓ |
| Run files (`scratchpad/verify_age_download.py`) | the 40 planned age runs present with `.pt`; none existed in `results/` before; every name equals the hash of its stored config; `age` true, device `cuda`, budget 200/20 for all; 0 hit the cap; params `D` 993, `A` 18,657, `B` 5,233, `C` 3,009 (= §21.2) ✓ |
| Import into `results/` | no collisions; 80 files copied (5,120 → 5,201 with the log), byte-identical; log kept as `results/age_kaggle_log.json` ✓ |
| Report | `python -m rulkd.age_control --out ../results --max-hours 0.001` ("done: 0 new runs"), exit 0; `age_control_runs.csv`, `age_control_table.csv`, `age_control_report.txt`; log `results/age_control_report_log.txt` ✓ |
| Independent re-derivation (`scratchpad/check_age_independent.py`, budget 200/20) | 40 planned, 0 missing, 0 unplanned; params = without-age + d; every mean, Δ, margin, win count, flag, `S*` and outcome equal the report ✓ |
### 8.20 §22 harness — checks before the §22 GPU run (2026-10-24, local CPU)

| Check | Result |
|---|---|
| Code changes | new `rulkd/teacher_age.py` (driver; asserts every §20 confirmation run and the 40 §21 age-arm runs exist; 10 `T` runs; report through `teacher_report.decide` unchanged, `T`'s gain for information); builder: `teacher_age` module, no `--seeds`. No change to `data.py`, `model.py`, `train.py`, `age_control.py`, `teacher_report.py` ✓ |
| Unit tests 53–56 | plan 10 names, all `T`, seeds 6–10, = §20 `T` setting + `age`, disjoint from every §20 and §21 name; the report reads exactly the §21 age-arm students and the new `T` runs (fake result files); §19.5 rule on synthetic age-arm data: `S*` chosen among age-given students, 0.3 floor, sd(`S*`) margin, 3 wins, ties toward `D`; `T` gain; no test-file access. `T` with age = 103,553 weights is test 46 ✓ |
| Full suite (CPU) | "99 passed, 4 skipped in 117.55s"; the 4 skipped are the GPU-only tests. The first full run failed test 54 only (`json` not imported in the test file); fixed in the test file, no code change ✓ |
| CPU rehearsal (`scratchpad/rehearse_tage.py`, copy of the 1-epoch §21 rehearsal folder; `results/` untouched) | "done: 10 new runs in 9.6 min"; new runs = the 10 planned `T` age runs; restart "done: 0 new runs"; report written ✓ |
| Independent re-derivation (`scratchpad/check_tage_independent.py`, no `rulkd` import) on the rehearsal | 10 planned, 0 missing, 0 unplanned; `T` params 103,553; `T` and `S*` means, lead, margin, wins, verdict, leads over every student and `T`'s gain equal the report ✓ |
| Notebook `code/kaggle/rulkd-tage-1` | 20 embedded files identical to local code (empty `__init__.py` written as `# empty module`); run cell `python -m rulkd.teacher_age --out results --max-hours 11`; `RUN_TEST = False`; private, GPU, no internet, `behrad3d/nasa-cmaps`, kernel source `ashdev07/rulkd-age-1` (its log: "restored 790 result files", plus its 80 new runs and both frozen files) ✓ |

Rehearsal numbers come from 1-epoch runs and carry no information about §22's outcome.
### 8.21 Kaggle run `ashdev07/rulkd-tage-1` v1 (Amendment F, 10 GPU runs) — download and checks (2026-10-24, validation only)

| Check | Result |
|---|---|
| Kernel log | "restored 873 result files from earlier versions"; Tesla T4; "103 passed in 74.23s"; "done: 10 new runs in 10.8 min"; report printed ✓ |
| Download | full output, `downloads/rulkd-tage-1-v1`, 939 files, CLI exit 0 on the first try ✓ |
| Sources (`scratchpad/verify_tage_download.py`) | 20 files: identical, except `grid.py` and `report.py` (line endings only) and `rulkd/__init__.py` (local file empty; the notebook writes `# empty module`, as the builder does) ✓ |
| Frozen files | `configs_frozen_extend.json`, `configs_frozen_teacher.json` and both `.sha256` byte-identical to local ✓ |
| The 10 planned runs | all present, none already local; names re-derived from cfg, device cuda, budget 200/20, `age` true, `.pt` present, none at the cap, `T` params 103,553 ✓ |
| Earlier runs read by the report (50 §20 + 40 §21) | 90, all byte-identical to the local copies ✓ |
| Independent re-derivation (`scratchpad/check_tage_independent.py`, no `rulkd` import) | `S*`, means, leads, margins, wins, outcomes, leads over every student and `T`'s gain equal the Kaggle report ✓ |
| Import | 23 new files copied to `results/` (20 run files, 3 report files) + log as `tage_kaggle_log.json`; 870 overlapping files identical; 3 differ only in line endings (`age_control_*`, local copies written on Windows; numbers identical), local kept; local re-run of the report equals the Kaggle report (modulo CRLF) and both CSVs equal ✓ |
### 8.22 §23 harness — checks before the §23 GPU run (2026-10-25, local CPU)

| Check | Result |
|---|---|
| Code changes | `data.EXPECTED` gains FD003 (24,720 / 100; 16,596 / 100; 1 regime), nothing else in `data.py`; `teacher_search.confirm_cfgs`/`plan_names` and `teacher_extend.trial_names`/`confirm_cfgs` take an optional subset list (default = the current one); new `rulkd/fd003.py` (search → extension → age arm, own frozen files with SHA-256, report through the unchanged `teacher_report.decide`, `age_control.decide`, `teacher_age.teacher_gain`); builder: `teacher_age` and `fd003` modules. No change to `model.py`, `train.py`, `grid.py`, `age_control.py`, `teacher_age.py`, `teacher_report.py`, `teacher_extend_report.py` (compared with the snapshot taken before §23) ✓ |
| FD001/FD002 unchanged (`scratchpad/equiv_s23.py`, before/after pickles) | §19 plan and confirmation configs, §20 trials, confirmation configs, extension runs and table, §21 and §22 run tables, expected names and the §20–§22 decisions: identical under the old and the new code ✓ |
| Unit tests 57–62 | FD003 loads with the asserted counts and seed-0 windows (18,471 / 4,349); default-argument plans unchanged; plan 95 search names, 25 age names, 145 in total when no setting changes, all FD003 and disjoint from FD001/FD002; frozen round trip and tamper refusal; §23.4 decisions on synthetic data; no test-file access ✓ |
| Full suite (CPU) | "105 passed, 4 skipped in 79.80s"; the 4 skipped are the GPU-only tests ✓ |
| CPU rehearsal (`scratchpad/rehearse_fd003.py`, 1 epoch, patience 1, empty folder; `results/` untouched) | first attempt stopped by Claude Code for low memory after 127 runs (search frozen, extension under way), as the §19 and §20 rehearsals were (§8.14, §8.16); resumed by run name on Yash's "continue" in two foreground chunks of at most 9.5 minutes (the first ended by the chunk timeout; the resume re-ran nothing finished: the `.json` is written last, through a temporary file and `os.replace`, and every one of the 127 had its `.pt`, none a `.tmp`); runs on disk 245 = planned 245; restart "done: 0 new runs"; report written ✓ |
| Independent re-derivation (`scratchpad/check_fd003_independent.py`, no `rulkd` import) on the rehearsal | search choice = frozen step 1; extension = frozen step 2 and all 25 ladder steps equal; 245 planned, 0 missing, 0 unplanned, no budget or cfg problems; the three §19.5 rows (seeds 1–5 step 1; G; H) equal the report. The first pass counted 244 / 1 missing / 2 unplanned: a fault in the checker, which built `A`'s step-2 weight-decay candidates from its final setting (noise 0.2) instead of the step-1 choice (noise None); corrected in the checker, no code change ✓ |
| Time guard (`scratchpad/guard_fd003.py`, 1 epoch, fresh folder, 0.006 h) | stops before a new run; no frozen file, no report, no `.tmp`; the restart skips the finished run and adds the next ✓ |
| Notebook `code/kaggle/rulkd-fd003-1` | 21 embedded files identical to local code (empty `__init__.py` written as `# empty module`); run cell `python -m rulkd.fd003 --out results --max-hours 11`; `RUN_TEST = False`; private, GPU, no internet, `behrad3d/nasa-cmaps`, no kernel source (the chain starts from an empty folder, as rehearsed) ✓ |

Rehearsal numbers come from 1-epoch runs and carry no information about §23's outcome (they exercised both G2 and H1 paths). Known and accepted: `fd003._freeze` writes the frozen file and then its `.sha256` without a temporary file, as the §19 writer does; a kill between the two makes the next start fail at the hash assertion, never use an unchecked setting.
### 8.23 Kaggle run `ashdev07/rulkd-fd003-1` v1 (Amendment G, 233 GPU runs) — download and checks (2026-10-25, validation only)

| Check | Result |
|---|---|
| Kernel log | "restored 0 result files from earlier versions"; Tesla T4; "109 passed in 74.85s"; both frozen files written; "done: 233 new runs in 139.9 min"; no traceback; report printed ✓ |
| Download | full output, `downloads/rulkd-fd003-1-v1`, 519 files, CLI exit 0 (moved to the background by the 10-minute tool limit; finished on its own) ✓ |
| Sources (`scratchpad/verify_fd003_download.py`) | 21 files: identical, except `grid.py` and `report.py` (line endings only) and `rulkd/__init__.py` (the notebook writes `# empty module`) ✓ |
| Frozen files | both load through `fd003.load_search`/`load_extend` (SHA-256, models, subsets, seeds, ladders, start = search settings asserted); budget 200 / 20 in both ✓ |
| The runs | planned 233 = on disk 233; none already in `results/` (no local FD003 run existed); names re-derived from cfg; all cuda, budget 200 / 20, subset FD003, `.pt` present; params `T` 103,489 / 103,553 with age, `D` 985 / 993, `A` 18,625 / 18,657, `B` 5,217 / 5,233, `C` 2,993 / 3,009; 2 at the cap (seed-0 search trials at lr 1e-4, not chosen) ✓ |
| Independent re-derivation (`scratchpad/check_fd003_independent.py`, no `rulkd` import, budget 200 20) | search choice = frozen step 1; extension = frozen step 2 and all 21 ladder steps equal; 233 planned, 0 missing, 0 unplanned, no problems; the three §19.5 rows equal the report (G2, H1); §21.4 quantities and `T`'s gain as reported; constant-predictor check passes on seeds 6–10 ✓ |
| Import | 474 files copied to `results/` (466 run files, 4 frozen-file files, 4 report files), no name clash; log as `results/fd003_kaggle_log.json`; local re-run of `fd003.report` on `results/` equals Kaggle's four report files (modulo CRLF) ✓ |
### 8.24 §24 harness — checks before the §24 GPU run (2026-10-25, local CPU)

| Check | Result |
|---|---|
| Code changes | new `rulkd/fd003_lr.py` (scope read from the §23 frozen file, the §24.2 ladder rule, own frozen file with SHA-256, report through the unchanged `teacher_report.decide`); builder: `fd003_lr` module, no `--seeds`. Every other shipped module identical to the code that ran §23 (`downloads/rulkd-fd003-1-v1/rulkd`, line endings aside) ✓ |
| Unit tests 63–68 | scope (lr 5e-3 only, never `T`, none when no student is at the top); the ladder rule on synthetic scores (accept while falling, stop at the first rise, to the end of the continuation, a 6-decimal tie refused, an infinite score refused); plan at most 40 names, all FD003 age runs of in-scope students, disjoint from every §23 name, replay must lead to the frozen setting; frozen round trip, tamper, wrong start and wrong ladder refused; report from fake result files uses the new setting only for the changed student, outcome I2 at a 0.25 lead and I1 with `S*` = `A` when the changed student got worse; no test-file access ✓ |
| Faults found by the tests before any run | (1) in the code: `load_lr` compared the order of the frozen file's keys with the scope order, but `_freeze` sorts keys (`B` before `D`), so the real run would have stopped right after freezing; now compared as sets, and the report lists students in model order; (2) in the tests: a stand-in §23 file whose start did not lead to its settings, and a 0.3 lead against the 0.3 floor (established, as in §8.20); both test fixtures corrected ✓ |
| Full suite (CPU) | "111 passed, 4 skipped in 193.79s"; the 4 skipped are the GPU-only tests ✓ |
| CPU rehearsal (`scratchpad/rehearse_fd003_lr.py`, 1 epoch, on a copy of the 1-epoch §23 rehearsal; `results/` untouched) | scope there `D`, `A`, `C` (a different set from the real one); `C` moved to 1e-2, the rest refused at the first step; "done: 26 new runs in 4.1 min"; new runs 26 = planned 26, none overlapping §23; restart "done: 0 new runs"; report written ✓ |
| Independent re-derivation (`scratchpad/check_fd003_lr_independent.py`, no `rulkd` import) on the rehearsal | scope, start, every ladder step, chosen settings equal the frozen file; 26 new, 0 missing, 0 unplanned; decision values and outcome equal the report ✓ |
| Dry check on the real §23 results | scope `D`, `B` (as §24.2 states); 25 §23 age runs present; no §24 frozen file yet; local §23 frozen files byte-identical to the §23 download ✓ |
| Notebook `code/kaggle/rulkd-fd003lr-1` | 22 embedded files identical to local code (empty `__init__.py` written as `# empty module`); run cell `python -m rulkd.fd003_lr --out results --max-hours 11`; `RUN_TEST = False`; private, GPU, no internet, `behrad3d/nasa-cmaps`, kernel source `ashdev07/rulkd-fd003-1` ✓ |

Rehearsal numbers come from 1-epoch runs and carry no information about §24's outcome.
### 8.25 Kaggle run `ashdev07/rulkd-fd003lr-1` v1 (Amendment H, 31 GPU runs) — download and checks (2026-10-25, validation only)

| Check | Result |
|---|---|
| Kernel log | "restored 474 result files from earlier versions"; Tesla T4; "115 passed in 86.02s"; scope `D`, `B`; frozen file written; "done: 31 new runs in 13.3 min"; no traceback ✓ |
| Download | first attempt (full output, background) stopped by Claude Code for low memory after 21 files (none of them a results file); not restarted until Yash's "continue". Partial folder deleted; then, in the foreground, every file except `.pt` (`--file-pattern '^(?!.*\.pt$).*'`, 324 files) and the `.pt` of exactly the 31 planned runs (pattern built from the downloaded frozen file); the other `.pt` are §23 checkpoints already in `results/` ✓ |
| Sources (`scratchpad/verify_fd003_lr_download.py`) | 22 files: identical, except `grid.py` and `report.py` (line endings only) and `rulkd/__init__.py` (the notebook writes `# empty module`) ✓ |
| Frozen file and runs | `configs_frozen_fd003_lr.json` loads through `fd003_lr.load_lr` (hash, start = §23 settings of the scope, ladder, budget 200 / 20); planned 31 = new on Kaggle 31; names re-derived from cfg; all cuda, FD003, cycle number, models `D`/`B` only, `.pt` present; 0 at the cap; 0 diverged ✓ |
| Restored §23 files | 241 also in `results/`: run JSONs and frozen files byte-identical; the 4 §23 report files equal modulo CRLF (local copies rebuilt on Windows, §8.23) ✓ |
| Independent re-derivation (`scratchpad/check_fd003_lr_independent.py`, no `rulkd` import, §23 runs from `results/`) | scope `D`, `B`; start = §23 settings; all 5 ladder steps and both chosen settings equal the frozen file; 31 new, 0 missing, 0 unplanned, 0 budget problems; decision (`S*` `D`, lead 0.536, margin 0.787, wins 4, I2) equals the report ✓ |
| Import | 67 files copied to `results/` (31 run JSONs, 31 `.pt`, frozen file and hash, 3 report files), none overwritten; log as `results/fd003_lr_kaggle_log.json`; local re-run of `fd003_lr.report` equals Kaggle's three report files ✓ |
### 8.26 §25 harness — checks before the §25 GPU runs (2026-10-25, local CPU)

| Check | Result |
|---|---|
| Code changes | new `rulkd/fewer.py` (selection §25.3 → frozen file per subset with SHA-256 → seeds 6–10; reused-run assertion; §25.5 rules; padding re-score) and `rulkd/fewer_test.py` (the single §25.6 test read: refuses to run without `--confirm-validation-recorded` and if `fewer_test_runs.csv` exists); builder: `fewer` module, `--datasets` in the run arguments. No change to any earlier module |
| Reused runs (local `results/`) | `T` and the four students at their step-2 settings, seeds 0 and 6–10, FD001–FD003: 90 of 90 present ✓ |
| Unit tests 69–77 | constants; fraction engine counts 8/20/40 and 21/52/104, validation windows identical at every fraction; end cycles align with the labels window by window; search trials (14 + full-data setting = 15 names), α/β trials; teacher names equal the reused §20/§23 run names (T_full, S_full) and the T_f run of the same seed; plan 435 confirmation runs and 948 names per subset (§25.4), disjoint from the reused runs and from §23, every teacher planned or reused and of the same seed, T_f before its students; frozen round trip, tamper, wrong full-data settings, a setting not chosen by the search, wrong seeds all refused; every §25.5 rule on synthetic data (helps / hurts / no difference, 0.3 floor and sd margin, 3 of 5 seeds, Q2 / Q3 both directions, recovered share, summary statement needs 12 cells, ≥ 7 helps and 0 hurts, only `T_full` arms); no test file in `fewer.py`; the test read refuses a second read and needs its flag ✓ |
| Full suite (CPU) | "120 passed, 4 skipped in 70.88s"; the 4 skipped are the GPU-only tests ✓ |
| CPU rehearsal (`scratchpad/rehearse_fewer.py`; 1 epoch; reduced plan: fractions 0.1 / 0.25, students `D` / `B`, all three teachers and seven arms; FD001 and FD003, one call per subset, then a combined report; base = the 1-epoch §20 and §23 rehearsals; `results/` untouched) | FD001 "done: 336 new runs in 6.5 min", frozen; FD003 (resumed by name after a 9.5-minute chunk ended) frozen, 237 more runs; new runs 672 = planned 672; restart "done: 0 new runs"; per-subset and combined reports written; the padding re-score reproduced every stored validation RMSE within 1e-3 (asserted) ✓ |
| Independent re-derivation (`scratchpad/check_fewer_independent.py`, no `rulkd` import) on the rehearsal | every search step, full-data comparison and α/β choice equals the frozen files; all 672 new runs used by the re-derivation, 0 unused; 48 effect rows and 32 control rows equal the report (0 mismatches). First pass stopped on a fault in the checker (its run key lacked `age`, so the §23 age runs in the base collided); corrected ✓ |
| Restore simulation | the `results/` of the attached outputs (`rulkd-tage-1`, `rulkd-fd003-1`, both downloaded and verified in §8.21 / §8.23) contain the three frozen files with hashes and all 180 reused files (`.json` + `.pt`); `full_settings` from them equals the local one ✓ |
| Notebooks `code/kaggle/rulkd-fewer-fd001`, `-fd002`, `-fd003` | 24 embedded files identical to local code in each; run cell `python -m rulkd.fewer --out results --datasets FD00x --max-hours 11`; `RUN_TEST = False`; private, GPU, no internet, `behrad3d/nasa-cmaps`, kernel sources `rulkd-tage-1` and `rulkd-fd003-1` ✓ |

Rehearsal numbers come from 1-epoch runs and carry no information about §25's outcome.
### 8.27 Kaggle runs `ashdev07/rulkd-fewer-fd001` / `-fd002` / `-fd003` v1 (Amendment I, 2,844 GPU runs) — downloads and checks (2026-10-26, validation only)

| Check | Result |
|---|---|
| Kernel logs | each: "restored 1370 result files from earlier versions"; Tesla T4; "124 passed"; frozen file written; "done: 948 new runs in 297.2 / 572.1 / 243.8 min"; report printed; no traceback. Concurrency: Kaggle refused a third GPU session ("Maximum batch GPU session count of 2 reached"); FD003 was pushed when FD001 finished ✓ |
| Downloads | foreground, per kernel: code, frozen files, reports and log (`--file-pattern`, `--page-size 200`), then the 948 planned run JSONs in chunks and the 435 confirmation `.pt` (patterns built from the downloaded frozen file). One FD002 chunk ended at the tool time limit; the file written last was deleted and re-downloaded. All 948 + 435 per subset present ✓ |
| Sources (`scratchpad/verify_fewer_download.py`) | 24 files: identical, except `grid.py` and `report.py` (line endings only) and `rulkd/__init__.py` (`# empty module`) ✓ |
| Frozen files and runs | `configs_frozen_fewer_FD00x.json` load through `fewer.load_frozen` (hash, constants, every setting = its search record), full-data settings equal local; planned 948 = new 948 per subset; names re-derived from cfg; all cuda, budget 200 / 20, right subset and fraction, no cycle number, none diverged; restored files present locally byte-identical (100 / 8 / 8) ✓ |
| Import (`scratchpad/import_fewer.py`) | 1,391 files per subset copied into `results/`, none overwritten; logs as `results/fewer_FD00x_kaggle_log.json`; local rebuild of each per-subset report: report text, summary, controls, selection equal Kaggle's; runs and effects CSVs differ only in the padding re-score columns, by at most 3.8e-6 RMSE (CPU vs GPU float arithmetic); every stored value, primary Δ and verdict identical ✓ |
| Combined report | `fewer_*_FD001-FD002-FD003` built locally with `report(..., padding="reuse")` (re-scores taken from the checked per-subset tables; added after the runs, report only, because re-scoring 1,380 checkpoints on CPU exceeds the 10-minute tool limit); every one of its 216 effect, 144 control and 1,380 run rows equals the per-subset rows (re-score columns within 3.6e-15) ✓ |
| Independent re-derivation (`scratchpad/check_fewer_independent.py`, no `rulkd` import; new runs taken from the download folders by cfg: fraction set and budget 200 / 20) | every search step, full-data comparison, α* and β* equals the frozen files; 2,844 new runs, all used by the re-derivation, 0 unused; 216 effect and 144 control rows equal the report (0 mismatches); helps / hurts counts as in F-027. Two checker faults fixed on the way: Windows globs ignore case (`fd003_kaggle_log.json` matched `FD00*.json`), and the new download-folder mode ✓ |
### 8.28 §25.6 test read (2026-10-26, once)

| Check | Result |
|---|---|
| Order | F-027 (validation result) appended to the decision log before the read; `fewer_test_runs.csv` absent before, present after (the code refuses a second read) ✓ |
| Read | `python -m rulkd.fewer_test --out ../results --confirm-validation-recorded`, exit 0, 104 s; stdout saved as `results/fewer_test_stdout.txt`; 1,380 runs scored, 0 NaN. A first call with `-P` failed at module lookup before any import (no output files) ✓ |
| Independent recomputation | the 216 Q1 test verdicts and Δ recomputed from `fewer_test_runs.csv` without `rulkd`: 0 mismatches ✓ |
### 8.29 Review and poster re-checks (2026-12-04)

| Check | Result |
|---|---|
| Data | The local data folder named in the handoff no longer existed. `behrad3d/nasa-cmaps` was downloaded again into the scratchpad; FD003 file sizes equal §23.2 (4,213,862 / 2,826,651 / 428 bytes) ✓ |
| Unit tests | `pytest code/tests/test_protocol.py` with that data: 120 passed, 4 skipped (GPU-only) ✓ |
| Independent test re-score | All 1,380 §25 test runs re-scored from their saved weights. Split, scaling, windowing and scoring were re-implemented from the protocol text, without importing `rulkd.data`. Largest difference from `fewer_test_runs.csv`: 3.5e-6 RMSE; none above 1e-3 ✓. This re-read of the test files changed no choice or verdict; it checks reproducibility only |
| Code read | `model.py`, `train.py`, `data.py`, `fewer.py`, `fewer_test.py`, `teacher_search.py`, `teacher_extend.py`, `fd003.py`, `grid.py`, `report.py` and `costs.py` were read line by line. Parameter and FLOP formulas match the modules; the teacher is frozen during distillation; seed 0 never enters a confirmation run; frozen files are hash-checked. No bug found |
| Poster numbers | `poster/check_poster_numbers.py` recomputes every number in the poster text from `results/`: 0 untraced, 0 problems ✓ |
| Poster file | `validate.py` (pptx skill): all validations passed. Rendered through PowerPoint and inspected after every change; no overlap or overflow in the final render ✓ |
