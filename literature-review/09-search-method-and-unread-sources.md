# Part 9 — How the literature was searched, and sources known only from abstracts

This file replaces `literature-survey.md` (versions 1–3), which was the working map of the field before the full-text reviews existed. Everything in that file that was a conclusion is now in `00-synthesis.md`; everything that was a description of a paper since read in full is now in parts 1–8. What is kept here is what exists nowhere else: the search procedure and its limits, and the sources that could not be read.

## 9.1 Searches run (2026-10-05)

- **Forward citations** of KDnet-RUL (133 citing works) and CAKD (47) from OpenAlex; every title screened.
- **OpenAlex title and abstract searches**: distillation / teacher-student / pruning / quantisation / TinyML / lightweight, each crossed with remaining useful life, prognostics, C-MAPSS. 755 records pooled; 64 matched distillation + prognostics, 59 remained after removing off-topic hits; 40 on-device C-MAPSS papers kept. These 99 are in `literature-pool.csv`.
- **arXiv API**: RUL + distillation (0 hits), RUL + lightweight/edge (10), C-MAPSS + protocol/benchmark (31), distillation + regression (55), N-CMAPSS (12).
- **Cross-check against the one systematic review** of the area (review 1.10; Scopus, IEEE Xplore and Web of Science, 2015–2025, 48 studies of which 9 on RUL). Its nine RUL studies contain none that the searches above had missed. Several of its descriptions of those studies do not match the papers (review 1.10, critical point 4), so it is used here as a census only, never for a figure. The searches above found three RUL-distillation papers that the review does not discuss (CAKD, LiteGKD, Kurnianingsih et al.), the last two published after its search window.

## 9.2 Limits of the search

- Semantic Scholar and Google Scholar were not searched. OpenAlex has no abstract for many IEEE and Elsevier items, so a relevant paper with an uninformative title could have been missed.
- Chinese-language journals were not searched.
- Paywalled papers are at abstract level. Nine open-access papers that refused automated download were supplied by Yash and are reviewed. One paywalled paper, Ren et al. 2023, was also supplied and is reviewed (1.11).
- No arXiv preprint combines RUL and distillation; the direct literature is in journals and conferences.

## 9.3 Verification tags used in `literature-matrix.csv`

| Tag | Meaning |
|---|---|
| F | Full text read; numbers taken from the paper's own tables. The review states which sections were read |
| A | Abstract, repository page or title only. **Nothing tagged A may be cited for a result** |
| M | From memory; bibliographic details unverified |

## 9.4 RUL distillation papers not read (paywalled)

What is written here comes from abstracts and, where marked, from the description in the systematic review (review 1.10). None of it has been checked against the papers.

- **Cao, Ni, Jia, Zhao, Yan. "Online knowledge distillation for machine health prognosis considering edge deployment." IEEE Internet of Things Journal 11(16):27828–27839, 2024. DOI 10.1109/JIOT.2024.3404112.** Online (mutual) distillation with response, feature and relation modules, switching between independent and mutual learning. As described by the review: "12%–24% RMSE improvement for student models". This is a teacher-free scheme, i.e. a published relative of our control arms and of hypothesis H7 (synthesis §7.2). Baseline and runs unknown. **This is the most important unread paper.** A file was added to `past-papers/` on 2026-10-06 in the expectation that it was this paper; it was Ren et al. 2023 (now review 1.11). Cao et al. is still not in the folder.
- **Zheng, Chen, Bao, Zhao, Zhong, Wang. Gas-turbine RUL by transfer learning and simultaneous distillation and pruning. Reliability Engineering & System Safety 253:110562, 2025.** As described by the review: 1.5M → 95k parameters with RMSE rising from 9.23 to 11.28.
- **Chen et al., ICSMD 2023.** Adaptive distillation with a maximum-mean-discrepancy term on the N-CMAPSS 2021 challenge data.
- **Molo, Vadicamo, Carlini, COMPSAC 2026.** Decentralised distillation on turbofan data. Its long form is chapter 5 of the first author's thesis, read in full (review 1.5).
- **Kang and Kang, Engineering Applications of AI, 2024.** Distillation for regression with insufficient data; cites KDnet-RUL.
- **Chen, Chen, Liu, Liu, RESS 264:111359, 2025; Chen, Chen, Pan, Xie, IEEE IoT Journal 12(1), 2025.** Self-supervised mutual distillation and source-free adaptation for bearing RUL under changing conditions. Bearings (PRONOSTIA), not C-MAPSS.

Yash's copies of Reinforced KD and of Ren et al. 2023 carry an institutional IEEE Xplore stamp, so Cao 2024 (IEEE Xplore document for DOI 10.1109/JIOT.2024.3404112) and the ICSMD paper are probably obtainable the same way.

**Read since the previous version of this file:** Ren, Wang, Jia, Li, Han, IEEE Trans. Industrial Informatics 19(8), 2023 — review 1.11. The review's summary of it ("3.68× fewer parameters, 1.59× faster") turned out to describe the re-parameterisation of the student, not teacher-to-student compression; the paper has a student-alone row, a teacher-free baseline row that beats its single-teacher rows, and no runs or variance.

## 9.5 Distillation used for something other than compression

Listed so they are not mistaken for prior work on our question: distillation for domain adaptation, incremental learning, missing data or federated training — multi-source adversarial online distillation (EAAI 2023; RESS 2024); CDDKD (MSSP 2025); source-free adaptation (RESS 2024; IoT Journal 2024); incremental RUL with distillation (several, 2024); RUL with missing data (ICBAR 2023). In "SDDI Informer" (2025) the word "distilled" refers to the Informer's attention-distilling layer.

## 9.6 Small models and deployment, not read (paywalled)

PAOLTransformer (RESS 2023, pruning-adaptive Transformer); GT-MRNet (IEEE TNNLS 2024; abstract: 74.7% fewer parameters); BTCAN and BTFormer (binary networks, 2024); LVDACNN (IEEE TIM 2026); a multiscale broad-learning model (IEEE Trans. Reliability 2024); lightweight architecture search with sensor selection (JETCAS 2023); TinyML for turbofan RUL (ETFA 2022); a TinyML temporal-convolutional Transformer (ISORC 2026); an FPGA deployment (IEEE Access 2026).

## 9.7 RUL predictors and protocol sources, not read

- GCU-Transformer, Mo et al. 2021 [M]; quoted at 11.27 on FD001 in TBiGNet's comparison table.
- TCFT-BED, PSTFormer, dual-channel, Bayesian gated and ProbSparse Transformers [A].
- A preprocessing-impact study (Elsevier, 2026) [A].
- Saxena et al. 2008 (the C-MAPSS dataset paper) and Heimes 2008 (the piecewise label) [M]. These are cited by every paper reviewed; their content as used here comes from those citations and from the N-CMAPSS paper (review 3.7), not from a reading of the originals. They should be obtained and read before our paper cites them. *Update 2026-10-22: Saxena et al. 2008 found inside the dataset download and read in full — review 3.8. Heimes 2008 is still unread.*
- MemKD (2025), distillation for time series [A].

## 9.8 Withdrawn

A "4,081-parameter CNN on N-CMAPSS" figure from the first survey pass was not found in any source read and is withdrawn.

## 9.9 Where the sources came from

OpenAlex API (citations and search) and arXiv API, queried 2026-10-05. Author-hosted copies for KDnet-RUL and CAKD (personal.ntu.edu.sg/xlli). Publisher open-access pages for the rest. Nine PDFs supplied by Yash by browser download. DOIs for every source are in `literature-matrix.csv` and `literature-pool.csv`; PDFs for the 54 reviewed sources are in `past-papers/`.

## 9.10 Reading method for the final pass (2026-10-06)

Each PDF was converted to text and read in full in consecutive chunks; tables or figures that did not survive conversion (vector-drawn tables, tick-mark tables, results given only as plots) were rendered to images page by page and read from the image, and the review says so. Every review was then rewritten to one template. Numbers computed by us (parameter arithmetic, ratios, standard deviations, sign tests) are marked "ours" in the reviews.
