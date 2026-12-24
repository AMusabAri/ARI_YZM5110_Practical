// Sunumu results/ altındaki kayıtlı sonuçlardan üretir. Kullanım: npm install && node build_presentation.js
const fs = require("fs");
const path = require("path");
const JSZip = require("jszip");
const pptxgen = require("pptxgenjs");

const read = (name) => JSON.parse(fs.readFileSync(path.join(__dirname, "..", "results", name), "utf8"));
const test = read("test_results.json"), unseen = read("e5_dev.json"), failures = read("failure_analysis.json");
const resources = read("resources.json"), audit = { both: 8445, text_only: 4410, image_only: 929, neither: 4298 };
const FILE = path.join(__dirname, "ARI_YZM5110_Presentation.pptx");

const COLORS = { dk1: "191919", lt1: "FFFFFF", dk2: "0F3C48", lt2: "EEF4F6", accent1: "007C99", accent2: "E4572E",
  accent3: "B4BFC3", accent4: "5F6B6F", accent5: "8CC5D3", accent6: "F4B8A6", hlink: "00627A", folHlink: "5F6B6F" };
const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE";
pres.author = "Abdullah Musab ARI";
pres.title = "Relation-Aware Human Deferral for Multimodal Disaster Triage";
pres.theme = { headFontFace: "Cambria", bodyFontFace: "Calibri" };
const C = pres.SchemeColor;
const titleBox = (color, y, h, size) => ({ name: "title", type: "title", x: 0.6, y, w: 12.1, h, fontSize: size, bold: true, color, align: "left", valign: "middle", margin: 0 });
pres.defineSlideMaster({ title: "Dark", background: { color: C.text2 }, objects: [{ placeholder: { options: titleBox(C.background1, 1.5, 2.3, 40), text: "" } }] });
pres.defineSlideMaster({ title: "Closing", background: { color: C.text2 }, objects: [{ placeholder: { options: titleBox(C.background1, 0.4, 0.95, 36), text: "" } }] });
pres.defineSlideMaster({ title: "Content", background: { color: C.background1 },
  objects: [{ placeholder: { options: titleBox(C.text2, 0.4, 0.95, 32), text: "" } },
    { text: { text: "YZM5110 Multimodal Learning  |  Abdullah Musab ARI", options: { x: 0.6, y: 6.98, w: 8, h: 0.3, fontSize: 11, color: C.accent4, margin: 0 } } }],
  slideNumber: { x: 12.1, y: 6.98, w: 0.6, h: 0.3, fontSize: 11, color: C.accent4, align: "right", margin: 0 } });

const slide = (title, notes, master = "Content") => {
  const s = pres.addSlide({ masterName: master });
  s.addText(title, { placeholder: "title" });
  s.addNotes(notes);
  return s;
};
const text = (s, value, x, y, w, h, options = {}) =>
  s.addText(value, { isTextBox: true, x, y, w, h, fontSize: 16, color: C.text1, margin: 0, valign: "top", align: "left", ...options });
const card = (s, x, y, w, h, color = C.background2) => s.addShape(pres.ShapeType.roundRect, { x, y, w, h, rectRadius: 0.08, fill: { color }, line: { color, width: 0 } });
const lines = (items) => items.map((t, i) => ({ text: t, options: { bullet: { indent: 16 }, breakLine: i < items.length - 1, paraSpaceAfter: 9 } }));
const chartStyle = (o) => ({ catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt", dataLabelFontFace: "+mn-lt", legendFontFace: "+mn-lt",
  titleFontFace: "+mn-lt", catAxisLabelFontSize: 14, valAxisLabelFontSize: 12, dataLabelFontSize: 14, catAxisLabelColor: C.text1, valAxisLabelColor: C.accent4,
  dataLabelColor: C.text1, showTitle: true, titleFontSize: 14, titleColor: C.accent4, titleBold: false, showLegend: false, showValue: true, valAxisHidden: true, valGridLine: { style: "none" }, catGridLine: { style: "none" }, ...o });
// Tek seride çubuk renkleri yalnızca hex kabul eder.
const barChart = (s, title, names, values, colors, x, y, w, h, format, max, alt) =>
  s.addChart(pres.charts.BAR, [{ name: title, labels: names, values }], chartStyle({ x, y, w, h, barDir: "bar", catAxisOrientation: "maxMin", chartColors: colors, invertedColors: colors,
    barGapWidthPct: 45, dataLabelPosition: "outEnd", dataLabelFormatCode: format, valAxisMinVal: 0, valAxisMaxVal: max, title, altText: alt }));
const cell = (t, o = {}) => ({ text: t, options: { fontSize: 14, color: C.text1, valign: "middle", border: [{ type: "none" }, { type: "none" }, { type: "solid", pt: 0.75, color: COLORS.accent3 }, { type: "none" }], ...o } });
const head = (t, o = {}) => cell(t, { bold: true, color: C.text2, border: [{ type: "none" }, { type: "none" }, { type: "solid", pt: 1.5, color: COLORS.dk2 }, { type: "none" }], ...o });
const { accent1: BLUE, accent2: RED, accent3: GREY } = COLORS;
const pct = (v) => Math.round(1000 * v) / 10;

let s = slide("Relation-Aware Human Deferral for Multimodal Disaster Triage",
  "Good morning. My project asks which social media posts a disaster operator should check by hand, when there is only time to check one in five.", "Dark");
text(s, "Which posts should a human check when there is time for only one in five?", 0.6, 3.95, 11, 0.6, { fontSize: 22, italic: true, color: C.accent5 });
text(s, [{ text: "Abdullah Musab ARI", options: { bold: true, breakLine: true } }, { text: "M.Sc. in Physics, Graduate School of Science and Engineering, Yıldız Technical University", options: { breakLine: true } },
  { text: "YZM5110 Multimodal Learning, Practical Project" }], 0.6, 5.4, 11.5, 1.2, { fontSize: 18, color: C.background1 });

s = slide("Operators cannot read every post", "The user is an operator in a coordination centre. They see a text and one image. The system gives an evidence state and a route. It does not check whether a post is true.");
[["1", "Input", "One post: its text and one image. Either can be missing or degraded."],
  ["2", "Evidence state", "Which source carries useful information: both, text only, image only, or neither."],
  ["3", "Route", "Decide automatically, or send to a human. Humans can review 20% of posts."]].forEach(([n, h, b], i) => {
  const x = 0.6 + i * 4.1;
  card(s, x, 1.75, 3.85, 2.75);
  s.addText(n, { shape: pres.ShapeType.ellipse, x: x + 0.3, y: 2.0, w: 0.6, h: 0.6, fill: { color: C.accent1 }, color: C.background1, bold: true, fontSize: 20, align: "center", valign: "middle", margin: 0 });
  text(s, h, x + 1.1, 2.0, 2.6, 0.6, { fontSize: 22, bold: true, color: C.text2, valign: "middle" });
  text(s, b, x + 0.3, 2.9, 3.3, 1.6, { fontSize: 18 });
});
text(s, [{ text: "Success measure: ", options: { bold: true } }, { text: "the share of wrong decisions among the posts decided automatically." }], 0.6, 5.25, 12, 0.5, { fontSize: 20, color: C.text2 });
text(s, "The system does not check whether a post is true, and it does not dispatch help.", 0.6, 5.85, 12, 0.5, { fontSize: 16, color: C.accent4 });

s = slide("Text and image disagree in 3 of 10 posts", "CrisisMMD labels text and image separately. In 29.5 percent of posts the labels differ. A single label for the post hides which source is useful.");
barChart(s, "Posts by evidence state (CrisisMMD, 18,082 posts)", ["Both", "Text only", "Image only", "Neither"], Object.values(audit), [GREY, BLUE, BLUE, GREY], 0.5, 1.6, 7.4, 4.9, "#,##0", 9800, "Bar chart: both 8,445, text only 4,410, image only 929, neither 4,298");
text(s, "29.5%", 8.5, 1.9, 4.2, 1.1, { fontSize: 60, bold: true, color: C.accent1, fontFace: "Cambria" });
text(s, "of posts have different labels for text and image", 8.5, 3.05, 4.1, 0.8, { fontSize: 20 });
text(s, "Some earlier studies train only on posts where both labels agree. This project keeps the difficult ones.", 8.5, 4.3, 4.1, 1.6, { fontSize: 16, color: C.accent4 });

s = slide("Earlier work leaves one combination open", "Multimodal systems handle disagreement but always return a decision. Budgeted human review was measured with text only. I combine the two. I do not claim to be first to use disagreement for abstention.");
s.addTable([[head("Closest work"), head("Text + image"), head("Handles disagreement"), head("Human budget tested")],
  ...[["Ofli et al., 2020", "Yes", "No, same-label pairs only", "No"], ["CandidateFusion-MKAN, 2026 (preprint)", "Yes", "Yes, candidate label sets", "No"],
    ["Dela Cruz et al., 2025", "No, text only", "No", "Yes, 20%"], ["Multi-Shield, 2024 †", "Image + class text", "Yes, abstains", "Not found"]].map((r) => r.map((t) => cell(t, { fontSize: 16 }))),
  ["This project", "Yes", "Yes, as a deferral signal", "Yes, 10-30%"].map((t) => cell(t, { fontSize: 16, bold: true, color: C.background1, fill: { color: C.accent1 } }))],
{ x: 0.6, y: 1.7, w: 12.1, colW: [4.3, 2.4, 3.2, 2.2], rowH: 0.62 });
text(s, "† Assessed from the abstract and partial text only.", 0.6, 5.75, 12, 0.35, { fontSize: 12, color: C.accent4 });

s = slide("A small module predicts when the classifier fails", "CLIP is frozen. Two simple heads and one joint classifier are trained. The deferral module uses confidence features plus relation features and learns from out-of-fold errors.");
const box = (t, sub, x, y, w, h, fill, color, border) => s.addText(sub ? [{ text: t, options: { bold: true, breakLine: true } }, { text: sub, options: { fontSize: 13 } }] : [{ text: t, options: { bold: true } }],
  { shape: pres.ShapeType.roundRect, rectRadius: 0.08, x, y, w, h, fill: { color: fill }, line: { color: border || fill, width: 1.25 }, color, fontSize: 16, align: "center", valign: "middle", margin: 4 });
const arrow = (x1, y1, x2, y2) => s.addShape(pres.ShapeType.line, { x: Math.min(x1, x2), y: Math.min(y1, y2), w: Math.abs(x2 - x1), h: Math.abs(y2 - y1), flipV: y2 < y1, line: { color: C.accent4, width: 1.5, endArrowType: "triangle" } });
[[1.95, 2.2, 2.35, 2.2], [1.95, 4.6, 2.35, 4.6], [4.35, 2.2, 4.95, 2.2], [4.35, 4.6, 4.95, 4.6], [4.35, 2.45, 4.95, 3.2], [4.35, 4.35, 4.95, 3.6], [7.05, 2.2, 7.75, 3.05], [7.05, 3.4, 7.75, 3.4], [7.05, 4.6, 7.75, 3.75], [10.05, 3.15, 10.75, 2.4], [10.05, 3.65, 10.75, 4.4]].forEach((a) => arrow(...a));
box("Text", "", 0.6, 1.8, 1.35, 0.8, C.background2, C.text1); box("Image", "", 0.6, 4.2, 1.35, 0.8, C.background2, C.text1);
box("CLIP text", "frozen", 2.35, 1.75, 2.0, 0.9, C.background2, C.text1); box("CLIP image", "frozen", 2.35, 4.15, 2.0, 0.9, C.background2, C.text1);
box("Text head", "", 4.95, 1.8, 2.1, 0.8, C.background1, C.text1, C.accent1); box("Joint classifier", "4 evidence states", 4.95, 2.95, 2.1, 0.9, C.background1, C.text1, C.accent1); box("Image head", "", 4.95, 4.2, 2.1, 0.8, C.background1, C.text1, C.accent1);
box("Deferral module", "predicts error risk", 7.75, 2.85, 2.3, 1.1, C.accent1, C.background1);
box("Automatic", "80% of posts", 10.75, 1.85, 1.95, 0.95, C.background1, C.text1, C.accent3); box("Human", "20%, highest risk", 10.75, 4.0, 1.95, 0.95, C.background1, C.text1, C.accent2);
text(s, [{ text: "Confidence features: ", options: { bold: true } }, { text: "highest probability, entropy, margin, confidence of each head" }], 0.6, 5.55, 12.1, 0.4);
text(s, [{ text: "Relation features: ", options: { bold: true, color: C.accent1 } }, { text: "disagreement between heads, CLIP similarity, state probabilities, joint vs independent prediction" }], 0.6, 6.05, 12.1, 0.4);

s = slide("The test set was opened once, under fixed rules", "All choices were made inside the training set. The development set was used for design decisions. Rules were frozen with a git tag before the test set was opened.");
[["13,001", "training posts", "All settings chosen by grouped five-fold cross-validation"], ["2,165", "development posts", "Design decisions and a full rehearsal of the test script"], ["2,237", "test posts", "Measured once, after code and rules were frozen"]].forEach(([n, l, d], i) => {
  const x = 0.6 + i * 4.1, dark = i === 2;
  card(s, x, 1.7, 3.85, 2.6, dark ? C.accent1 : C.background2);
  text(s, n, x + 0.3, 1.85, 3.3, 0.8, { fontSize: 40, bold: true, fontFace: "Cambria", color: dark ? C.background1 : C.text2 });
  text(s, l, x + 0.3, 2.65, 3.3, 0.4, { fontSize: 18, bold: true, color: dark ? C.background1 : C.text1 });
  text(s, d, x + 0.3, 3.15, 3.3, 1.0, { fontSize: 16, color: dark ? C.background1 : C.text1 });
});
text(s, lines(["676 near-duplicate images were removed from training and development data", "Uncertainty comes from 2,000 paired bootstrap samples, with five seeds for random models", "Main criterion: at least 1 point less error than the confidence-only module, with an interval that excludes zero"]), 0.6, 4.75, 12.1, 1.9, { fontSize: 18 });

s = slide("Using both sources clearly helps", "The joint model beats text only by 0.120 and image only by 0.076 in macro-F1. This hypothesis is supported on the test set. The final classifier uses class weights to find rare states.");
const m = test.models;
barChart(s, "Macro-F1 on 2,237 test posts", ["Majority class", "Text only", "Image only", "Joint MLP", "Final classifier"], ["majority", "mlp_text", "mlp_image", "mlp_joint", "final_base"].map((k) => m[k].macro_f1.mean), [GREY, GREY, GREY, BLUE, BLUE], 0.5, 1.6, 7.6, 4.9, "0.000", 0.75, "Bar chart of macro-F1: majority 0.158, text 0.449, image 0.492, joint MLP 0.568, final classifier 0.633");
[["+0.120", "joint MLP over text only", "95% interval 0.102 to 0.138"], ["+0.076", "joint MLP over image only", "95% interval 0.060 to 0.094"]].forEach(([n, l, c], i) => {
  text(s, n, 8.6, 1.9 + i * 2.2, 4, 0.9, { fontSize: 44, bold: true, fontFace: "Cambria", color: C.accent1 });
  text(s, l, 8.6, 2.8 + i * 2.2, 4, 0.4, { fontSize: 18 });
  text(s, c, 8.6, 3.2 + i * 2.2, 4, 0.35, { fontSize: 14, color: C.accent4 });
});

const d = test.deferral.methods;
s = slide("The main criterion was met, but only just", "At a 20 percent budget, errors fall from 344 to 326 among 1,790 automatic decisions. That is 1.01 points. One more error would have missed the 1-point margin.");
barChart(s, "Wrong automatic decisions at a 20% budget (%)", ["Random", "Lowest confidence (D1)", "Learned, confidence only (D4)", "Learned, with relation (D5)", "Perfect ordering"], ["D0", "D1", "D4", "D5", "D7"].map((k) => pct(d[k].selective_error["0.2"])), [GREY, GREY, GREY, BLUE, GREY], 0.5, 1.6, 7.6, 4.9, "0.0", 30, "Bar chart of error: random 25.5, lowest confidence 19.1, D4 19.2, D5 18.2, perfect ordering 6.9 percent");
text(s, "-1.01 points", 8.6, 1.9, 4.2, 0.9, { fontSize: 40, bold: true, fontFace: "Cambria", color: C.accent1 });
text(s, "D5 compared with D4", 8.6, 2.8, 4, 0.4, { fontSize: 18 });
text(s, "95% interval -1.63 to -0.17", 8.6, 3.2, 4, 0.35, { fontSize: 14, color: C.accent4 });
text(s, lines(["344 errors become 326 in 1,790 automatic decisions", "One more error would have missed the criterion"]), 8.6, 4.1, 4.1, 1.9, { fontSize: 18 });

s = slide("The ablation does not support my explanation", "This is the most important negative result. A control with confidence and class probabilities does equally well. Removing CLIP similarity changes nothing. D5 is also not reliably better than simple lowest confidence.");
const cmp = test.deferral.comparisons, row = (label, key, verdict) => { const v = cmp[key]["0.2"], f = (x) => (100 * x).toFixed(2); return [cell(label, { fontSize: 18 }), cell(f(v.difference), { fontSize: 18, align: "right", bold: true }), cell(`${f(v.ci95[0])} to ${f(v.ci95[1])}`, { fontSize: 18, align: "right" }), cell(`   ${verdict}`, { fontSize: 18 })]; };
s.addTable([[head("D5 compared with", { fontSize: 16 }), head("Points", { fontSize: 16, align: "right" }), head("95% interval", { fontSize: 16, align: "right" }), head("   Reading", { fontSize: 16 })],
  row("Confidence only (D4)", "D5 - D4", "Better"), row("Lowest confidence (D1)", "D5 - D1", "Not clear"), row("Confidence + state probabilities", "D5 - D6_only_R_states", "No difference shown"), row("D5 without CLIP similarity", "D5 - D6_no_R_clip", "No difference shown")],
{ x: 0.6, y: 1.7, w: 12.1, colW: [4.7, 1.5, 2.9, 3.0], rowH: 0.62 });
card(s, 0.6, 5.2, 12.1, 1.3);
text(s, "The gain meets the criterion at this budget, but it cannot be credited to the relation between text and image. Class probabilities explain it equally well.", 0.9, 5.2, 11.5, 1.3, { fontSize: 20, color: C.text2, valign: "middle" });

const st = test.stress.conditions, conds = [["Clean", "clean"], ["Half of the text", "truncate_50"], ["Wrong image, same disaster", "swap_same_event"], ["Strongest JPEG", "jpeg_3"], ["Strongest blur", "blur_3"]];
s = slide("Blurred images make the system confidently wrong", "With strong blur the system should ask for help more often. It asks less often, and 64 percent of its automatic decisions are wrong. It reads an unreadable image as an uninformative one.");
barChart(s, "Sent to a human (%)", conds.map((c) => c[0]), conds.map((c) => pct(st[c[1]].D5.deferral_rate_fixed_threshold)), [GREY, GREY, GREY, GREY, BLUE], 0.5, 1.55, 6.6, 3.7, "0.0", 80, "Bar chart of deferral: clean 19.8, half text 27.0, wrong image 20.9, JPEG 21.6, blur 13.4 percent");
s.addChart(pres.charts.BAR, [{ name: "Wrong", labels: conds.map((c) => c[0]), values: conds.map((c) => pct(st[c[1]].D5.automatic_error_fixed_threshold)) }], chartStyle({ x: 7.3, y: 1.55, w: 5.5, h: 3.7, barDir: "bar", catAxisOrientation: "maxMin", catAxisHidden: true,
  chartColors: [GREY, GREY, GREY, GREY, RED], invertedColors: [GREY, GREY, GREY, GREY, RED], barGapWidthPct: 45, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.0", valAxisMinVal: 0, valAxisMaxVal: 80, title: "Wrong automatic decisions (%)", altText: "Bar chart of error: clean 18.0, half text 37.7, wrong image 20.5, JPEG 25.4, blur 64.0 percent" }));
text(s, lines(["The model treats an unreadable image as an image with no information", "A separate input check caught most damaged inputs, but raised total error at the same budget (development data: 18.0% to 21.5%). I rejected it by a rule written beforehand"]), 0.6, 5.4, 12.1, 1.4, { fontSize: 17 });

const ev = [["California wildfires", "california_wildfires"], ["Hurricane Irma", "hurricane_irma"], ["Iraq-Iran earthquake", "iraq_iran_earthquake"], ["Hurricane Maria", "hurricane_maria"], ["Mexico earthquake", "mexico_earthquake"], ["Hurricane Harvey", "hurricane_harvey"], ["Sri Lanka floods", "srilanka_floods"]];
s = slide("Workload is hard to predict in a new disaster", "Each disaster was left out in turn, using training and development data only. A threshold meant to send 20 percent to humans sent between 9 and 32 percent.");
barChart(s, "Posts sent to a human when the target is 20% (%)", ev.map((e) => e[0]), ev.map((e) => pct(unseen.events[e[1]].methods.D5.deferral_rate_fixed_threshold)), [BLUE, GREY, GREY, GREY, GREY, GREY, BLUE], 0.5, 1.6, 7.6, 4.9, "0.0", 38, "Bar chart of deferral by unseen disaster, from 9.1 percent for Sri Lanka floods to 31.6 percent for California wildfires");
text(s, "9% to 32%", 8.6, 1.9, 4.2, 0.9, { fontSize: 44, bold: true, fontFace: "Cambria", color: C.accent1 });
text(s, "actual human workload, target 20%", 8.6, 2.8, 4.1, 0.4, { fontSize: 18 });
text(s, lines(["Mean accuracy on unseen disasters is 71.7%", "D5 keeps a small advantage over D4: 0.82 points, in six of seven disasters", "A ranked daily budget is safer than a fixed threshold"]), 8.6, 3.75, 4.1, 2.6, { fontSize: 18 });

const fs2 = failures.error_by_true_state;
s = slide("The system almost never finds image-only posts", "When the text mentions a disaster, the model tends to call it informative. The typical case is a damage photo with an opinion or a business story as text. The blind review was done by an AI assistant and needs a human check.");
barChart(s, "Wrong automatic decisions by true state (%)", ["Image only", "Text only", "Neither", "Both"], ["image_only", "text_only", "neither", "both"].map((k) => pct(fs2[k].error)), [RED, GREY, GREY, GREY], 0.5, 1.6, 6.9, 4.3, "0.0", 100, "Bar chart of error: image only 84.2, text only 25.8, neither 24.2, both 6.6 percent");
card(s, 7.8, 1.7, 4.9, 1.95);
text(s, [{ text: "Typical failure", options: { bold: true, color: C.accent2, breakLine: true } }, { text: "The photo shows damage, but the text is opinion, business news or remembrance. The system answers \"both\"." }], 8.1, 1.7, 4.3, 1.95, { fontSize: 17, valign: "middle" });
text(s, lines(["58 of 350 posts called \"neither\" do contain useful information", "In a blind review of the 50 most confident errors, an AI reviewer agreed with the model 35 times, so some labels may be disputable"]), 7.8, 4.0, 4.9, 2.4, { fontSize: 17 });

const full = resources.runs.full[0], step = full.step_median_ms;
s = slide("It runs on a laptop without a GPU", "The full system needs about 170 milliseconds per post and just under one gigabyte of memory. The deferral module itself costs 1.3 milliseconds.");
const stepNames = ["Image encoder (CLIP)", "Text encoder (CLIP)", "Read and prepare image", "Deferral module", "Classifier"], stepKeys = ["image_encoder", "text_encoder", "image_read_and_preprocess", "deferral_module", "classifier"];
barChart(s, "Median time per step, one post (ms)", stepNames, stepKeys.map((k) => step[k]), [GREY, GREY, GREY, BLUE, GREY], 0.5, 1.6, 7.6, 4.6, "0.0", 125, "Bar chart of time per step in milliseconds: image encoder 105.4, text encoder 40.1, image preparation 21.4, deferral module 1.3, classifier 0.5");
[["166-169 ms", "median time per post"], ["0.96 GB", "peak memory"], ["5,140", "trained parameters; CLIP stays frozen"]].forEach(([n, l], i) => {
  text(s, n, 8.6, 1.75 + i * 1.55, 4.1, 0.75, { fontSize: 36, bold: true, fontFace: "Cambria", color: C.accent1 });
  text(s, l, 8.6, 2.5 + i * 1.55, 4.1, 0.4, { fontSize: 18 });
});
text(s, "Intel i7-1165G7, 200 measured posts, two runs. The chart shows the first run.", 0.6, 6.35, 12, 0.35, { fontSize: 12, color: C.accent4 });

s = slide("What the evidence supports", "Two sources help. The deferral gain is small and my explanation for it did not hold. The next work is on damaged inputs and image-only posts. Thank you.", "Closing");
[["Supported", ["Text and image together beat either one alone", "D5 beats the confidence-only module by 1.01 points at a 20% budget"]],
  ["Not supported", ["No added value shown for relation features beyond class probabilities", "No larger gain shown when labels disagree", "The system does not ask for help more often on damaged inputs"]],
  ["Limits and next steps", ["Keep damaged images away from automatic decisions", "Improve image-only recognition", "Have a person check the 50 reviewed errors", "Not built yet: interactive demo and small runnable example"]]].forEach(([h, items], i) => {
  const x = 0.6 + i * 4.1;
  card(s, x, 1.7, 3.85, 4.3, C.background1);
  text(s, h, x + 0.3, 1.9, 3.3, 0.5, { fontSize: 22, bold: true, color: i === 1 ? C.accent2 : C.accent1 });
  text(s, lines(items), x + 0.3, 2.6, 3.3, 3.3, { fontSize: 17 });
});
text(s, "github.com/AMusabAri/ARI_YZM5110_Practical", 0.6, 6.4, 12, 0.4, { fontSize: 18, color: C.background1 });

(async () => {
  await pres.writeFile({ fileName: FILE });
  // pptxgenjs tema renklerini yazmaz; paleti temaya sonradan ekler.
  const zip = await JSZip.loadAsync(fs.readFileSync(FILE));
  const scheme = Object.entries(COLORS).map(([k, v]) => `<a:${k}><a:srgbClr val="${v}"/></a:${k}>`).join("");
  for (const name of Object.keys(zip.files).filter((f) => /^ppt\/theme\/theme\d+\.xml$/.test(f))) {
    const xml = await zip.file(name).async("string");
    zip.file(name, xml.replace(/<a:clrScheme[\s\S]*?<\/a:clrScheme>/, `<a:clrScheme name="Disaster triage">${scheme}</a:clrScheme>`));
  }
  fs.writeFileSync(FILE, await zip.generateAsync({ type: "nodebuffer", compression: "DEFLATE" }));
  console.log("tamamlandı", FILE);
})();
