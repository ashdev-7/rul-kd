import shutil, sys
p = sys.argv[1]
shutil.copy(p, sys.argv[2])
s = open(p, encoding="utf-8").read()


def r(a, b):
    global s
    assert s.count(a) == 1, a[:70]
    s = s.replace(a, b)


r("while attention distillation moves students by −1.21 to +0.75 and behaves as a regulariser: it helps where the teacher's predictions are worse than the student's, and on FD002",
  "while attention distillation moves students by −1.21 to +0.75, improving four cells even though in three of them the teacher's predictions are worse than the student's, and on FD002")
r("Remaining-useful-life (RUL) models are meant to run near the machine they monitor, often on processors with little memory and no accelerator. Knowledge distillation (KD) — training a small \"student\" network to reproduce the outputs or internal signals of a larger \"teacher\" — is the most common way proposed to obtain such models without losing accuracy, and on",
  "Knowledge distillation (KD) — training a small \"student\" network to reproduce the outputs or internal signals of a larger \"teacher\" — is one proposed way to obtain small remaining-useful-life (RUL) models without losing accuracy, and on")
r("but its teacher led the student by only 0.37 RMSE and was itself worse than a GRU in the same table, so a null was the only possible outcome [r1.6].",
  "but its teacher led the student by only 0.37 RMSE and was itself worse than a GRU in the same table [r1.6], so the test had little room to show a gain from the teacher's predictions.")
r("5. **The general literature predicts exactly this.** The original",
  "5. **The general literature points the same way.** The original")
r("Rather than report \"nothing to distil\" and stop — the design we criticise in [r1.6] — we followed what the literature does when a teacher has nothing to give, and pre-registered",
  "Rather than report \"nothing to distil\" and stop, we pre-registered")
r("(A1) give the teacher what Hinton et al.'s teachers had, an ensemble,",
  "two conditions taken from Hinton et al.'s positive results [r6.5]: (A1) give the teacher an ensemble,")
r("with best epochs between 3 and 16: the teacher's deficit is not a tuning artifact.",
  "with best epochs between 3 and 16: no setting in the tuning grid removes the teacher's deficit.")
r("### 4.2 Accuracy and cost: on these data the smaller Transformer is the better one (Table 1, Figures 1–2)",
  "### 4.2 Accuracy and cost: the smallest Transformer is more accurate than the largest (Table 1, Figures 1–2)")
r("on both subsets (FD001 by 1.11, FD002 by 3.24) and has the smallest seed spread. On FD002, RMSE falls almost monotonically as the model shrinks.",
  "on both subsets (FD001 by 1.11, FD002 by 3.24), and has the smallest seed spread on FD001 (0.65). On FD002, RMSE falls at every step as the model shrinks; on FD001 the order is not monotonic (B, 17.44, is worse than the teacher).")
r("one window takes 1.00 ms on the teacher and 0.32 ms on D (3.2×), because at this scale fixed per-call overhead dominates the arithmetic — exactly what the protocol predicted (§15: 1.5–4×).",
  "one window takes 1.00 ms on the teacher and 0.32 ms on D (3.2×), inside the range the protocol predicted (§15: 1.5–4×). We did not measure where the remaining time goes.")
r("With a scalar output and no temperature, `kd_out` is training on a label blended with a teacher that is no better than the label; it changes nothing.",
  "With a scalar output and no temperature, `kd_out` is equivalent to training on a label blended with the teacher's prediction [r1.6], and here that teacher is less accurate than the students.")
r("Because the teacher's *predictions* are worse than these students', a gain here cannot be the teacher's knowledge of RUL; the attention term acts as a constraint on where the student looks (Section 5).",
  "In three of the four improved cells the teacher's predictions are worse than the student's own; what the attention term transfers in those cells was not tested.")
r("Either way, **the knowledge being transferred is available without the large model**: five copies of the student contain it.",
  "On FD002, five copies of the student are the better teacher; on FD001 the large ensemble is better in 5 of 8 cells.")
r("**Why the large Transformer loses.** On C-MAPSS a window of 30 cycles × 14 sensors carries little information beyond a smoothed trend; the label is a capped piecewise-linear function of time; and the noise is, by construction, a mixture of process and measurement noise [Saxena et al., r3.8]. A 100k-weight attention model fits the 80 training engines within a few epochs and then overfits: in the final runs its best epoch has median 4.5 (FD001) and 3 (FD002), never above 14, and at that epoch its training RMSE (median 11.2 on FD001) is already 4 below its validation RMSE (15.5). Smaller models stop later and generalise better.",
  "**What we observe about the large Transformer.** The label is a capped piecewise-linear function of time, and the simulator's noise is a mixture of process and measurement noise [Saxena et al., r3.8]. The 100k-weight teacher reaches its best validation score within a few epochs: in the final runs its best epoch has median 4.5 (FD001) and 3 (FD002), never above 14, and at that epoch its training RMSE (median 11.2 on FD001) is already 4 below its validation RMSE (15.5). The best epoch rises as the model shrinks (medians on FD001: T 4.5, A 6.5, B 21.5, C 22.5, D 52; on FD002: 3, 9, 12.5, 25.5, 33.5). We have not tested why the larger models stop earlier.")
r("and with the maintainers' remark that the fault onset is not predictable from the data [r3.7].",
  "and with the N-CMAPSS authors' statement, about how their simulator generates faults, that \"the onset of the fault cannot be predicted; only the evolution of the fault can\" [r3.7].")
r("**But the large model is not where the knowledge lives.** In A1, five copies of the *student* teach as well as five copies of the large model (better on FD002), and",
  "**The large model is not the only source of a useful teacher.** In A1, five copies of the *student* are the better teacher on FD002 (7 of 8 cells) and the worse one on FD001 (3 of 8), and")
r(" A practitioner who wants a small, accurate RUL model on C-MAPSS gains more from averaging small models — or distilling from such an average — than from training a large one. Only when the large model has *seen more data* (A2) is it irreplaceable, and then the benefit comes from the data, not from the size.",
  " On these two subsets, an average of five small models was more accurate than the large model (Table 1). In A2 the teacher had both more data and more weights than the student; no run separates the two, so we cannot say which one the gain comes from.")
r("**Attention transfer is a regulariser as much as a channel of knowledge.** Attention distillation helps where output distillation does not, helps even when the teacher's predictions are worse (−0.30 on average in those cells), and narrows the seed spread in 20 of 24 student cells. Matching the teacher's last-block attention constrains how the student pools information over the window — a structural prior, which a teacher can supply even when its regression head is no better than the student's. Its one harmful cell",
  "**Attention distillation behaves differently from output distillation.** It helps where output distillation does not, helps even when the teacher's predictions are worse (−0.30 on average in those cells), and narrows the seed spread in 20 of 24 student cells. Why it does so was not tested. Its one harmful cell")
r("and the teacher-free control usually recovers it.",
  "and where a teacher-free control was run it matched or beat distillation from the teacher in some cells (self-distillation on FD002; the student ensemble in 10 of 16 A1 cells).")
r("Relative latencies are reliable (each ensemble ≈ 5× its member); absolute values will differ on embedded hardware, which we did not have.",
  "The interleaved measurement was run once; in it each ensemble takes about 5× its member. Absolute values will differ on embedded hardware, which we did not have.")
r("- Distillation weights α and β were tuned on the full data and reused at 25% and 50%; the gains at low data may be underestimated.",
  "- Distillation weights α and β were tuned on the full data and reused at 25% and 50%; whether other values would change the gains at low data was not tested.")
r("- [r3.8] Saxena",
  "- [r3.7] Arias Chao, Kulkarni, Goebel, Fink. Aircraft Engine Run-to-Failure Dataset under Real Flight Conditions for Prognostics and Diagnostics. Data 6(1):5, 2021. DOI 10.3390/data6010005.\n- [r3.8] Saxena")
open(p, "w", encoding="utf-8").write(s)
print("ok")
