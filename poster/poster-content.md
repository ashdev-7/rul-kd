# Poster content: final, cross-checked (2026-12-03)

> **The finished poster is `poster/RUL-KD-poster.pptx` (with a PDF copy); it is the authoritative version.**
> It keeps the team's format (`poster/old_poster.png`). Its sections are Introduction, Objectives, Methodology,
> System Architecture, Outcomes, Tracking Results, Technologies Used and Conclusion.
>
> Figures:
> - **Outcomes** holds three charts: Fig 2 cost, Fig 3 full data (`fig5_full_data.png`) and Fig 4 fewer engines.
> - The controls chart (`fig3_controls_25pct.png`) was dropped, as the team asked (keep 3 of 4). Its numbers are stated in
>   the Conclusion.
> - **Tracking Results** holds Table 1 (25% of the engines) and Fig 5, the helps counts (`fig6_helps.png`).
>
> Rebuild with `node poster/build_poster.js`, which needs `pptxgenjs`.

Every number below comes from `poster/poster_numbers.json`. That file is written by
`poster/make_poster_figures.py`, which reads only `results/costs.json`, `results/fewer_test_runs.csv` and
`results/fewer_test_summary.csv`. The few numbers not on the figures give their source file next to them.

**One vocabulary, used everywhere on the poster:**

| Term | Meaning |
|---|---|
| teacher `T` | 103,489 weights |
| students `A`, `B`, `C`, `D` | 18,625 / 5,217 / 2,993 / 985 weights |
| student alone | the student trained without distillation |
| output distillation | the teacher's prediction is used as a second target |
| attention distillation | output distillation plus matching the teacher's attention map |
| all engines | all **training** engines, the 80% split |
| a cell | one subset × one student, i.e. 3 × 4 = 12 cells per fraction |

Test RMSE is in engine cycles; lower is better. "[Prior work]" marks a statement from the literature, not from our
results.

---

## Title (registered)

**Optimized Transformer-Based RUL Prediction via Knowledge Distillation**

## Introduction

- Engines are increasingly serviced by their condition rather than on a fixed schedule. The key quantity is the
  remaining useful life (RUL): the operating cycles left before failure.
- Smaller models are cheaper to run on processors installed beside the machine.
- Knowledge distillation (KD) trains a small *student* to imitate a large *teacher*.
- [Prior work] Most published KD results on NASA C-MAPSS do not tune the student-alone baseline, report one or a few
  runs, and rarely include controls. It is therefore unclear when KD actually helps.
- We built a controlled test on C-MAPSS FD001–FD003:
  - the student alone is tuned at least as much as any distilled student;
  - seeds are paired;
  - data and size controls are included;
  - the test set is read once, after the validation results were recorded.

## Objectives (follow the proposal's §6 and Outcomes 1–4)

1. Build and tune a Transformer **teacher** (103,489 weights) for RUL, and benchmark it.
2. Design **lightweight students** (985 to 18,625 weights) by reducing attention heads, encoder layers and embedding
   width.
3. Implement **distillation** through soft targets (output) and attention-map alignment (an intermediate
   representation).
4. Evaluate accuracy (RMSE) and cost (weights, FLOPs, CPU latency), and analyse the **trade-off** across five
   model sizes.
5. Find **when distillation helps**, using paired seeds and a pre-set decision rule, and give design
   recommendations.

## Methodology

- **Data.** C-MAPSS FD001–FD003. 14 sensors; windows of 30 cycles (from cycle 20 on, shorter windows padded).
  RUL capped at 125.
- **Preprocessing.** 80/20 split by engine, redrawn for each seed. Per-regime z-scaling with statistics from the
  training engines only.
- **Models.** One pre-norm Transformer encoder at five sizes (width d, layers L, heads h):

  | Model | d / L / h | Weights |
  |---|---|---|
  | T | 64 / 3 / 4 | 103,489 |
  | A | 32 / 2 / 4 | 18,625 |
  | B | 16 / 2 / 2 | 5,217 |
  | C | 16 / 1 / 2 | 2,993 |
  | D | 8 / 1 / 2 | 985 |

- **Distillation loss.** L = (1−α)·MSE(label) + α·MSE(teacher output) + β·KL(teacher attention ‖ student
  attention). β = 0 gives output distillation.
- **Fewer-engines test.** Students are trained on 10%, 25% or 50% of the training engines. The teacher (`T_full`)
  is trained on all of them.
- **Controls.**
  - Student alone, re-tuned at each fraction.
  - The 103k teacher trained on the same few engines (`T_f`).
  - A teacher of the student's own size trained on all engines (`S_full`).
- **Decision rule (fixed before the runs).** A distilled student **helps** if its mean RMSE is lower than the student
  alone by at least max(0.3, sd of the alone runs) **and** it is better on at least 4 of 5 seeds. **Hurts** is the
  mirror case. A fraction counts as a success if at least 7 of 12 cells help and none is rated "hurts".
- **Evaluation.** Five seeds (6–10), paired. Test RMSE uses the last window of every test engine; the test set was
  read once.
- **Compute.** Kaggle Tesla T4 GPU; 2,844 runs for the fewer-engines study.

## Results (figures and captions)

**Fig 1, System architecture.**
- Title: "Scenario: a fleet-trained teacher guides a small student".
- Boxes:
  - "Fleet history: all training engines (NASA C-MAPSS)";
  - "Teacher T, 103,489 weights (trained on all training engines)";
  - "Small student for edge use, 985 to 18,625 weights (trained on 10–50% of the engines)".
- Arrow label: "distillation".
- Caption: *The teacher's outputs and attention maps guide the student during training. The same pipeline is used
  for every model.*

**Fig 2, Cost** (`fig2_cost.png`).
- Caption: *Teacher T vs students A–D: weights, FLOPs per window, and CPU time per window (Intel Core i5-11400H,
  1 thread, batch 1, median of 21 rounds).*
- D has 105× fewer weights and 100× fewer FLOPs than T, a 44× smaller file (0.405 → 0.009 MB), and runs
  3.2× faster (1.00 → 0.32 ms).

**Fig 5, Full data** (`fig5_full_data.png`).
- Caption: *All training engines: test RMSE by model and subset (mean ± sd over 5 seeds).*

  | Subset | T | Best student |
  |---|---|---|
  | FD001 | 14.52 | C 15.07 |
  | FD002 | 14.69 | B 13.75 |
  | FD003 | 14.01 | B 13.91 |

  The 985-weight D: FD001 15.86, FD002 14.01, FD003 14.18.
- Note: FD001 `B` has a large spread (sd 4.37); one seed is far worse.

**Fig 4, Fewer engines** (`fig4_fractions.png`).
- Caption: *Mean test RMSE over 12 cells: student alone vs attention distillation from the full-data teacher.*
- Alone 23.91 → 20.74 (10%), 19.72 → 15.97 (25%), 16.54 → 15.48 (50%). The student alone on all engines scores
  14.97.

**Fig 6, How often distillation helps** (`fig6_helps.png`).
- Caption: *Test set: cells rated "helps" (of 12). Dashed line = pre-set bar of 7; no cell was rated "hurts".*
- Attention distillation: 7, 11 and 8. Output distillation: 5, 11 and 6.

**Fig 3, Controls at 25% of the engines** (`fig3_controls_25pct.png`).
- Caption: *Attention distillation, mean test RMSE of 12 cells. A 103k teacher trained on the same few engines gives
  no gain; a same-size teacher trained on all engines gives about as much as the 103k teacher.*
- Student alone 19.72; 103k teacher on the same few engines 19.66; same-size teacher on all engines 16.10; 103k
  teacher on all engines 15.97.

**Table 1, Test RMSE at 25% of the engines** (mean of 4 students × 5 seeds).

| Subset | Student alone | + attention distillation | Change |
|---|---|---|---|
| FD001 | 20.62 | 16.59 | −4.03 (−20%) |
| FD002 | 16.64 | 15.01 | −1.63 (−10%) |
| FD003 | 21.89 | 16.30 | −5.59 (−26%) |

## Findings

1. **With all training engines, the small students already reach the teacher's level, so distillation has little to
   add.**
   - On validation, no tuned teacher beat its best student by the pre-set margin (FD001–FD003).
   - On test, the best student is within 0.55 RMSE of the teacher on FD001 and better on FD002 and FD003 (Fig 5).
   - In our first experiment (earlier tuning, 10 seeds), output distillation changed every student by at most
     0.21 RMSE.
2. **When the student has only 10–50% of the engines, distillation from a teacher trained on all engines helps.**
   Attention distillation helped in 7, 11 and 8 of 12 cells, and no cell was rated "hurts" (Fig 6). It recovers
   3.17, 3.75 and 1.06 RMSE on average (Fig 4).
3. **What the teacher was trained on matters more than its size** (Fig 3).
   - A 103k teacher trained on the same few engines gave no gain.
   - A teacher of the student's own size trained on all engines helped about as much as the 103k teacher.

## Outcomes against the proposal (§9.1)

| Proposal deliverable | Delivered |
|---|---|
| 1A Transformer teacher | `T`, 103,489 weights, tuned through repeated searches |
| 1B Benchmark report | Teacher test RMSE 14.52 / 14.69 / 14.01. Equal-tuning baselines: LSTM, MLP, gradient-boosted tree |
| 2A Lightweight student | `D`: 105× fewer weights, 100× fewer FLOPs, 3.2× faster on CPU |
| 2B Efficiency comparison | Fig 2: four students against the teacher |
| 3A Distillation pipeline | Output (soft-target) and attention-map distillation |
| 3B Effectiveness report | Findings 1–3: little gain on full data; clear gain with fewer engines |
| 4A Trade-off study | Five sizes, three subsets (Figs 2 and 5) |
| 4B Recommendations | Below |
| Proposal's LSTM baseline | First experiment, window 30, equal tuning, 10 seeds. LSTM vs best time-attention Transformer: FD001 14.29 vs 15.90; FD002 14.19 vs 14.30 (`results/families_table.csv`) |

## Recommendations (deliverable 4B)

1. **When the whole fleet's data is available, train the small model directly.** The 985-weight `D` is within
   1.34 RMSE of the teacher on FD001 and 0.17 on FD003, and better than it on FD002 (14.01 vs 14.69), at 1/105 of the weights.
2. **When a site has data for only a few engines, distil from a fleet-trained teacher, and prefer attention
   distillation.** It helped in more cells than output distillation: 26 against 22 of 36.
3. **The teacher does not need to be large, but it must have seen more engines.**

## Limitations

- FD001–FD003 only (no FD004); five seeds in the final study.
- CPU latency on a laptop; no embedded board was measured.
- Distillation was tested in one encoder family (time attention, window 30), which is not our most accurate network.
- On FD001–FD002, a gradient-boosted tree beat the best Transformer chosen on validation (`results/families_table.csv`).
- Every student, including those trained on 8 engines, was early-stopped and tuned on the full 20% validation split
  (20 / 52 / 20 engines). This was the same for every method, so the comparisons are fair, but a real site with few
  engines would have fewer labelled engines for checking.
- The student-alone search at each fraction often ended at the edge of its grid: 25 of the 26 settings it chose,
  including 12 with weight decay and noise both at their maximum. A wider search was not run, so a more strongly
  regularised student alone might narrow the distillation gain (untested).

## Tools

Python, PyTorch, NumPy/pandas, scikit-learn (gradient-boosted tree), Matplotlib, pytest, Kaggle Tesla T4 GPU,
Git/GitHub.

---

## Do not put on the poster

- **"NASA score".** It was not computed for the fewer-engines study.
- **"Teacher-free controls".** `T_f` and `S_full` are teachers.
- **"The tree beat every Transformer".** False: on FD001 the sensor-attention `SD` at window 60 scored 12.34,
  against 12.59 and 12.47 for the tree.
- **"Transformers are too large for edge processors".** Never tested.
- **"Never made a student worse".** One cell's mean was slightly worse (FD001, 10%, `C`: 24.61 → 24.81), within
  the margin.
- **Proposal references [1] and [6].** They do not match the papers we read: Cheng et al. was read as *Complex &
  Intelligent Systems* 2025, and Noot et al. as *IJPHM* 2025 (Noot, Martin, Birmelé). Do not cite the proposal's
  reference list on the poster without checking each entry.

## Likely panel questions

- **"Why was the teacher not better than the students?"**
  - We searched its settings repeatedly (§19–§24): wider grids, extended ladders, the cycle-number input, a third
    subset.
  - Under the pre-set margin, it never beat the best student.
  - Small models are enough for C-MAPSS windows of 30 cycles.
- **"If all the data exists, why distil?"**
  - The scenario is a site or operator that has only a few engines of its own, but can use a teacher trained on the
    fleet.
  - With full data, our first recommendation applies: train the small model directly.
- **"How do you know the gain comes from the data and not the teacher's size?"**
  - A teacher of the student's own size, trained on all engines, helps about as much.
  - A 103k teacher trained on the same few engines does not help.
  - Note: that teacher was also less accurate, so this shows that "seeing more engines" matters. It does not
    isolate a single cause.
- **"Is it deployable?"**
  - `D` is 0.009 MB and runs in 0.32 ms per window on one laptop CPU thread.
  - No embedded board was tested; that is listed as a limitation.
- **"Why only five seeds?"** The GPU budget: the fewer-engines study alone took 18.6 GPU-hours. The decision rule
  was fixed before the runs.
- **"Validation scores every window but the test uses only the last window. Does that matter?"**
  - Yes, the two mixes differ. 33–45% of validation windows sit at the 125 cap, against 11–22% of test engines.
  - This is the same for every method, so the comparisons stand.
  - Its effect on which settings were chosen was not tested. Reported as a limitation, not hidden.
- **"Was the student-alone baseline tuned well enough? Distillation might just be extra regularisation."**
  - It was re-tuned at every fraction, with more trials (up to 15) than any distilled arm (8), and it used the
    same settings as the distilled students.
  - But 25 of the 26 settings its search chose ended at the edge of the grid, often at the strongest weight decay
    and noise.
  - So a wider search could narrow the gain. That was not tested and is stated as a limitation.
- **"How do we know the numbers are right?"**
  - 120 unit tests pass.
  - All 1,380 test scores were re-computed from the saved model weights with independently written preprocessing;
    the largest difference was 0.0000035 RMSE.
