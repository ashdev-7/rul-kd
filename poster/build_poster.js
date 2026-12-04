// Poster in the team's format (old_poster.png), sized for printing on A3 landscape.
// Canvas = A3 x 2.5 (41.34 x 29.23 in), so it prints at exactly 0.4x on an A3 sheet (420 x 297 mm).
// Printed font sizes = the sizes below x 0.4: body 30 -> 12 pt, captions 24 -> 9.6 pt, card titles 35 -> 14 pt,
// title 50 -> 20 pt; chart text (make_poster_figures.py) 20-23 -> 8-9.2 pt.
// Layout follows old_poster.png (1600 x 1200 px), mapped onto the A3 shape.
// Every text box, card, table cell and diagram box is editable (Canva imports .pptx).
//   node poster/build_poster.js   (needs pptxgenjs)
const pptxgen = require("pptxgenjs");
const path = require("path");
const fs = require("fs");

const DIR = __dirname;
const FIG = (f) => path.join(DIR, f);
const SIZE = (f) => { const b = fs.readFileSync(FIG(f)); return [b.readUInt32BE(16) / 300, b.readUInt32BE(20) / 300]; };
const OUT = path.join(DIR, "RUL-KD-poster.pptx");

const W = 16.535 * 2.5, H = 11.693 * 2.5;          // A3 landscape x 2.5
const X = (p) => p * W / 1600, Y = (p) => p * H / 1200;   // old_poster.png pixels -> inches

const NAVY = "0B2A6F", RED = "C8102E", WHITE = "FFFFFF", INK = "1A1A1A", PILL = "1F57C3";
const BLUE = "257DE0", ORANGE = "F47230", AQUA = "00B894", TINT = "EEF2F8";
const FONT = "Arial";
const BODY = 30, CAP = 24, CARD = 35;

const pres = new pptxgen();
pres.defineLayout({ name: "A3_X2_5", width: W, height: H });
pres.layout = "A3_X2_5";
pres.title = "Knowledge Distillation for Compact Transformer-Based RUL Prediction";
const s = pres.addSlide();
s.background = { color: NAVY };

function text(t, x, y, w, h, o = {}) {
  s.addText(t, Object.assign({ x, y, w, h, fontFace: FONT, fontSize: BODY, color: INK, valign: "top",
    margin: 0.05, isTextBox: true }, o));
}
// every text card: same bullets, size and spacing; a bold lead word on every bullet; centred vertically
function list(items, c) {
  const runs = items.map(([lead, rest], i) => [
    { text: lead, options: { bold: true, bullet: { indent: 32 } } },
    { text: rest, options: { breakLine: i < items.length - 1, paraSpaceAfter: 10 } }]).flat();
  text(runs, c.x, c.y, c.w, c.h, { fontSize: BODY, valign: "middle" });
}
function caption(t, x, y, w, h) {
  text(t, x, y, w, h, { fontSize: CAP, bold: true, color: INK, align: "center", valign: "middle" });
}
// card: rounded navy outline, navy title band, red rule under the band
function card(title, x0, y0, x1, y1) {
  const x = X(x0), y = Y(y0), w = X(x1 - x0), h = Y(y1 - y0), bh = 0.85;
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.15, fill: { color: WHITE },
    line: { color: NAVY, width: 2.5 }, objectName: "Card " + title });
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h: bh, rectRadius: 0.15, fill: { color: NAVY },
    line: { color: NAVY }, objectName: "Band " + title });
  s.addShape(pres.shapes.RECTANGLE, { x, y: y + 0.45, w, h: bh - 0.45, fill: { color: NAVY }, line: { color: NAVY },
    objectName: "Band base " + title });
  s.addShape(pres.shapes.RECTANGLE, { x, y: y + bh, w, h: 0.1, fill: { color: RED }, line: { color: RED },
    objectName: "Rule " + title });
  text(title, x, y, w, bh, { fontSize: CARD, bold: true, color: WHITE, align: "center", valign: "middle",
    charSpacing: 2 });
  return { x: x + 0.3, y: y + bh + 0.3, w: w - 0.6, h: h - bh - 0.55, cx: x, cw: w, bottom: y + h - 0.25 };
}
// stack items top to bottom with equal gaps between them
function stack(top, bottom, heights) {
  const g = (bottom - top - heights.reduce((a, b) => a + b, 0)) / (heights.length - 1);
  const at = []; let y = top; heights.forEach((h) => { at.push(y); y += h + g; });
  return at;
}

// ---------------- body panel and header ----------------
s.addShape(pres.shapes.RECTANGLE, { x: 0.28, y: Y(160), w: W - 0.56, h: H - Y(160) - 0.28,
  fill: { color: WHITE }, line: { color: WHITE }, objectName: "Body panel" });
s.addImage({ path: FIG("logo_from_old_poster.png"), x: X(38), y: Y(28), w: Y(107) * 105 / 107, h: Y(107),
  altText: "Institute logo (replace with the original file in Canva)" });
text("Group No.: 256", X(165), Y(34), X(310), 0.9, { fontSize: 42, bold: true, color: WHITE, valign: "middle" });
text("Mentor: Dr. Manisha Malik", X(165), Y(72), X(310), 0.8, { fontSize: 33, color: WHITE, valign: "middle" });
text("Dept. of CSED, TIET Patiala", X(165), Y(100), X(310), 0.8, { fontSize: 33, color: WHITE, valign: "middle" });
text("KNOWLEDGE DISTILLATION FOR COMPACT\nTRANSFORMER-BASED REMAINING USEFUL LIFE\n(RUL) PREDICTION",
  X(480), Y(14), X(745), Y(132), { fontSize: 50, color: WHITE, align: "center", valign: "middle" });
[["Divyansh Sharma", "102303964"], ["Maurya Kandhari", "102322038"], ["Navya Sharma", "102303850"],
  ["Prakul Bajaj", "102303863"], ["Yash Tyagi", "102303683"]].forEach(([n, r], i) => {
  text(n, X(1228), Y(11 + 28 * i), X(180), 0.72, { fontSize: 33, color: WHITE, valign: "middle" });
  text(r, X(1402), Y(11 + 28 * i), X(170), 0.72, { fontSize: 33, color: WHITE, valign: "middle" });
});

// ================= LEFT COLUMN =================
list([
  ["Maintenance: ", "engines are now serviced by condition; RUL is the number of cycles left before failure."],
  ["Distillation: ", "KD trains a small student model to imitate a large teacher."],
  ["Gap: ", "most published C-MAPSS KD studies use untuned baselines and few runs, and rarely include controls."],
  ["Our study: ", "a controlled test on C-MAPSS FD001–FD003 with tuned baselines, paired seeds, controls and a test set read once."],
], card("INTRODUCTION", 25, 175, 447, 495));

list([
  ["Build ", "a Transformer teacher (103,489 weights) and an LSTM baseline."],
  ["Train ", "four students (985–18,625 weights) with output and attention KD."],
  ["Control ", "each student with itself trained alone and two control teachers."],
  ["Evaluate ", "RMSE, weights, FLOPs and CPU latency."],
  ["Trade off ", "accuracy against size across five sizes."],
  ["Validate ", "each comparison over seeds by a pre-set rule."],
  ["Find ", "when distillation helps."],
], card("OBJECTIVES", 25, 508, 447, 835));

list([
  ["Data: ", "C-MAPSS FD001–FD003, 14 sensors, 30-cycle windows, RUL capped at 125."],
  ["Split: ", "80/20 by engine; per-regime scaling."],
  ["Models: ", "one Transformer at five sizes: T and A–D."],
  ["Loss: ", "(1−α)·MSE(label) + α·MSE(teacher) + β·KL(attention)."],
  ["Fewer engines: ", "students get 10/25/50% of engines; control teachers T_f (same few engines), S_full (student-sized, all engines)."],
  ["Evaluation: ", "5 paired seeds; a cell (subset × student) helps if mean RMSE drops ≥ max(0.3, sd) and is lower on ≥ 4 of 5 seeds."],
], card("METHODOLOGY", 25, 848, 447, 1175));

// ================= MIDDLE COLUMN =================
let c = card("SYSTEM ARCHITECTURE", 465, 175, 1135, 662);
{
  const hs = [0.6, 2.9, 0.55, 0.6, 3.1, 0.55];
  const at = stack(c.y - 0.05, c.bottom, hs);
  text("Scenario: a fleet-trained teacher guides a small edge model", c.cx, at[0], c.cw, hs[0],
    { fontSize: 30, bold: true, color: NAVY, align: "center", valign: "middle" });
  const ax = c.x + 0.2, aw = c.w - 0.4, bw = 4.6, gap = (aw - 3 * bw) / 2;
  [["Fleet history\nall training engines\n(NASA C-MAPSS)", "DCE8F7", BLUE],
   ["Teacher T\n103,489 weights\n(trained on all engines)", "FDE3D6", ORANGE],
   ["Small student\n985–18,625 weights\n(10–50% of the engines)", "D3F2EA", AQUA]].forEach(([t, f, l], i) => {
    const bx = ax + i * (bw + gap);
    s.addText(t, { shape: pres.shapes.ROUNDED_RECTANGLE, x: bx, y: at[1], w: bw, h: hs[1], rectRadius: 0.15,
      fill: { color: f }, line: { color: l, width: 2.5 }, fontFace: FONT, fontSize: 26, bold: true, color: INK,
      align: "center", valign: "middle", margin: 0.08, objectName: "Arch box " + (i + 1) });
    if (i < 2) s.addShape(pres.shapes.LINE, { x: bx + bw + 0.08, y: at[1] + hs[1] / 2, w: gap - 0.16, h: 0,
      line: { color: i === 1 ? RED : INK, width: 3.5, endArrowType: "triangle" }, objectName: "Arch arrow " + (i + 1) });
  });
  text("KD", ax + 2 * bw + gap, at[1] + hs[1] / 2 - 0.62, gap, 0.5, { fontSize: 26, bold: true, color: RED,
    align: "center", margin: 0 });
  text("Teacher outputs + attention maps guide the student during training", c.cx, at[2], c.cw, hs[2],
    { fontSize: 26, italic: true, color: RED, align: "center", valign: "middle" });
  text("System processing pipeline", c.cx, at[3], c.cw, hs[3], { fontSize: 30, bold: true, color: NAVY,
    align: "center", valign: "middle" });
  const pw = 3.0, pg = (aw - 5 * pw) / 4;
  [["Windows\n30 cycles ×\n14 sensors", "ECECEC", "9A9A9A"], ["Train\nteacher T", "FDE3D6", ORANGE],
   ["Students\nA, B, C, D", "FDE3D6", ORANGE], ["Arms: alone,\noutput KD,\nattention KD\n+ controls", "E9E1F7", "8E6AD8"],
   ["Evaluate:\ntest RMSE\n+ cost", "DCE8F7", BLUE]].forEach(([t, f, l], i) => {
    const bx = ax + i * (pw + pg);
    s.addText(t, { shape: pres.shapes.ROUNDED_RECTANGLE, x: bx, y: at[4], w: pw, h: hs[4], rectRadius: 0.12,
      fill: { color: f }, line: { color: l, width: 2 }, fontFace: FONT, fontSize: 25, bold: true, color: INK,
      align: "center", valign: "middle", margin: 0.05, objectName: "Pipeline box " + (i + 1) });
    if (i < 4) s.addShape(pres.shapes.LINE, { x: bx + pw + 0.03, y: at[4] + hs[4] / 2, w: pg - 0.06, h: 0,
      line: { color: INK, width: 3, endArrowType: "triangle" }, objectName: "Pipeline arrow " + (i + 1) });
  });
  caption("Fig 1: The fleet-trained teacher guides a small student; one pipeline for all models.",
    c.x, at[5], c.w, hs[5]);
}

c = card("OUTCOMES", 465, 676, 1135, 1175);
{
  // charts are drawn at exactly these sizes (make_poster_figures.py SIZES)
  const [w2, h2] = SIZE("fig2_cost.png"), [w5, h5] = SIZE("fig5_full_data.png"), [w4, h4] = SIZE("fig4_fractions.png");
  const at = stack(c.y - 0.1, c.bottom, [h2, 0.5, h5, 0.5]);
  s.addImage({ path: FIG("fig2_cost.png"), x: c.x + (c.w - w2) / 2, y: at[0], w: w2, h: h2,
    altText: "Weights, FLOPs and CPU time of teacher T and students A-D" });
  caption("Fig 2: Teacher T vs students A–D. D has 105× fewer weights and runs 3.2× faster.", c.x, at[1], c.w, 0.5);
  const gx = 0.3, lx = c.x + (c.w - w5 - w4 - gx) / 2;
  s.addImage({ path: FIG("fig5_full_data.png"), x: lx, y: at[2], w: w5, h: h5, altText: "Full-data test RMSE" });
  s.addImage({ path: FIG("fig4_fractions.png"), x: lx + w5 + gx, y: at[2], w: w4, h: h4,
    altText: "Test RMSE vs engines given to the student" });
  caption("Fig 3: Full data: test RMSE (mean ± sd, 5 seeds).", lx, at[3], w5, 0.5);
  caption("Fig 4: Fewer engines (mean of 12 cells).", lx + w5 + gx, at[3], w4, 0.5);
}

// ================= RIGHT COLUMN =================
c = card("TRACKING RESULTS", 1152, 175, 1575, 650);
{
  const [w6, h6] = SIZE("fig6_helps.png"), rowH = 0.78;
  const at = stack(c.y - 0.1, c.bottom, [0.85, 4 * rowH, h6, 0.85]);
  caption("Table 1: Test RMSE with 25% of the engines (mean of 4 students)", c.x, at[0], c.w, 0.85);
  // table drawn as fixed boxes (Canva re-flows imported tables)
  const colW = [2.4, 3.4, c.w - 5.8];
  [["Subset", "Alone", "+ attention KD"], ["FD001", "20.62", "16.59 (−4.03)"],
   ["FD002", "16.64", "15.01 (−1.63)"], ["FD003", "21.89", "16.30 (−5.59)"]].forEach((row, r) => {
    let x = c.x;
    row.forEach((t, k) => {
      s.addText(t, { shape: pres.shapes.RECTANGLE, x, y: at[1] + r * rowH, w: colW[k], h: rowH,
        fill: { color: r === 0 ? TINT : WHITE }, line: { color: "C9D6EE", width: 1 }, fontFace: FONT,
        fontSize: 27, bold: r === 0 || k === 0, color: r === 0 ? NAVY : INK, align: "center", valign: "middle",
        margin: 0.03, objectName: "Table cell " + r + "-" + k });
      x += colW[k];
    });
  });
  s.addImage({ path: FIG("fig6_helps.png"), x: c.x + (c.w - w6) / 2, y: at[2], w: w6, h: h6,
    altText: "Cells rated helps out of 12, per fraction" });
  caption("Fig 5: Cells (of 12) where KD helps. Dashed line: pre-set bar. None rated “hurts”.", c.x, at[3], c.w, 0.85);
}

c = card("TECHNOLOGIES USED", 1152, 662, 1575, 885);
{
  const pills = [["Python", "PyTorch", "NumPy / pandas"], ["Scikit-learn", "Matplotlib", "Pytest"],
    ["Kaggle Tesla T4 GPU", "Git/GitHub"]];
  const pillW = [[2.7, 2.9, 4.1], [3.2, 3.1, 2.5], [5.1, 3.1]];
  const ph = 1.0, at = stack(c.y, c.bottom, [ph, ph, ph]);
  pills.forEach((row, r) => {
    const ws = pillW[r], tot = ws.reduce((a, b) => a + b, 0) + 0.35 * (row.length - 1);
    let x = c.cx + (c.cw - tot) / 2;
    row.forEach((t, i) => {
      s.addText(t, { shape: pres.shapes.ROUNDED_RECTANGLE, x, y: at[r], w: ws[i], h: ph,
        rectRadius: 0.5, fill: { color: PILL }, line: { color: PILL }, fontFace: FONT, fontSize: 27, bold: true,
        color: WHITE, align: "center", valign: "middle", margin: 0, objectName: "Pill " + t });
      x += ws[i] + 0.35;
    });
  });
}

list([
  ["Full data: ", "a small Transformer is about as accurate as the teacher, so there is little left for KD to add."],
  ["Fewer engines: ", "attention KD from a fleet-trained teacher helped in 7, 11 and 8 of 12 cells; none rated “hurts”."],
  ["Controls: ", "a teacher trained on the same few engines gave little or no gain."],
  ["Limitations: ", "FD001–FD003, five seeds, CPU only; an LSTM (FD001) and a boosted tree (FD001–FD002) beat our time-attention Transformer."],
], card("CONCLUSION", 1152, 898, 1575, 1175));

pres.writeFile({ fileName: OUT }).then(() => console.log("written " + OUT));
