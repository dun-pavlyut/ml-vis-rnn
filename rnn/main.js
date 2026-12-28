// ============================================================
// main.js — «Рекуррентные сети: числа и блоки»
// ============================================================
// Один экран: слева управление, по центру числовая таблица, справа числа
// и объяснения. Верхних вкладок нет: виды, объяснения и действия собраны
// в меню правой кнопки мыши.

import { MESSAGES, EXPLANATIONS } from "./i18n.js";
import {
  RecurrentEngine,
  DEFAULT_CONFIG,
  TASK_DESCRIPTIONS,
  vocabOf,
  gateLabels,
  memoryChannelLabel,
} from "./engine.js";
import { drawMain, matrixShape, gridLayout } from "./draw.js";

const embedded = document.documentElement.classList.contains("embedded");
const $ = (id) => document.getElementById(id);

let locale = "ru";
let M = { ...MESSAGES.ru, locale: "ru" };
const engine = new RecurrentEngine(DEFAULT_CONFIG);

let mode = "tape";
let selectedStep = 0;
let hoverStep = null;
let playing = false;
let stepsPerFrame = 2;
let inspectorView = "numbers"; // numbers | explanation
let explanationKey = "cellLstm";
let lastPaint = 0;
let lastFrame = 0;
let lastHeaderStep = -1;
// Настройки отображения: что показывать в таблице и в инспекторе.
let showNumbers = true;
let showMemory = true;
let showHighlight = true;

const MODES = [
  { id: "tape", labelKey: "modeTape" },
  { id: "gates", labelKey: "modeGates" },
  { id: "wxh", labelKey: "modeWxh" },
  { id: "whh", labelKey: "modeWhh" },
  { id: "metrics", labelKey: "modeMetrics" },
  { id: "vectors", labelKey: "modeVectors" },
  { id: "curves", labelKey: "modeCurves" },
];

const EXPLANATION_KEYS = [
  "cellRnn", "cellLstm", "cellGru", "bptt", "gates", "cellState", "hiddenState",
  "vanish", "clip", "adam", "forgetBias", "window", "wxh", "whh", "horizon",
  "batch", "decay", "noise", "schedule", "softmax", "mask",
];

const FORMULAS = {
  cellRnn: "hₜ = tanh(W_xh·xₜ + W_hh·hₜ₋₁ + b)",
  cellLstm: "cₜ = fₜ ⊙ cₜ₋₁ + iₜ ⊙ gₜ\nhₜ = oₜ ⊙ tanh(cₜ)",
  cellGru: "hₜ = (1 − zₜ) ⊙ hₜ₋₁ + zₜ ⊙ gₜ\ngₜ = tanh(W_g·xₜ + W_g'·(rₜ ⊙ hₜ₋₁))",
  bptt: "∂hₜ/∂hₜ₋₁ = diag(φ′(hₜ₋₁))·W_hh",
  gates: "fₜ = σ(W_f·[hₜ₋₁, xₜ] + b_f)\niₜ = σ(W_i·[hₜ₋₁, xₜ] + b_i)\noₜ = σ(W_o·[hₜ₋₁, xₜ] + b_o)",
  cellState: "cₜ = fₜ ⊙ cₜ₋₁ + iₜ ⊙ gₜ",
  hiddenState: "hₜ = oₜ ⊙ tanh(cₜ)",
  vanish: "∏ₖ ∂hₜ/∂hₜ₋ₖ ≤ (1 − tanh²h)ᵀ",
  clip: "g ← g · min(1, c / ‖g‖)",
  adam: "m ← β₁m + (1−β₁)g\nv ← β₂v + (1−β₂)g²\nθ ← θ − lr·m̂/(√v̂ + ε)",
  forgetBias: "b_f = 1 ⇒ fₜ ≈ σ(1) ≈ 0,73",
  window: "L = min(T, окно BPTT)",
  wxh: "hₜ = φ(W_xh·xₜ + W_hh·hₜ₋₁ + b)",
  whh: "∂hₜ/∂hₜ₋₁ = diag(φ′)·W_hh",
  horizon: "Iₜ = ‖Δhₜ‖ / ε",
  batch: "g = (1/B)·Σᵢ ∇Lᵢ",
  decay: "g ← g + λ·W",
  noise: "g ← g + σ·ε",
  schedule: "lrₜ = lr₀·½(1 + cos(πt/T))",
  softmax: "p = softmax(W_y·h + b_y)\nL = −ln p(цель)",
  mask: "L = −Σₜ maskₜ·ln pₜ(цельₜ)",
};

const PRESETS = {
  vanish: {
    cell: "rnn", task: "delay", hidden: 12, seqLen: 12, lag: 6, bptt: 12,
    lr: 0.01, clip: 0, optimizer: "sgd", activation: "tanh", forgetBias: 0, seed: 7,
    batch: 1, weightDecay: 0, gradNoise: 0, lrSchedule: "constant",
  },
  lstm: {
    cell: "lstm", task: "delay", hidden: 12, seqLen: 12, lag: 6, bptt: 12,
    lr: 0.01, clip: 1, optimizer: "adam", activation: "tanh", forgetBias: 1, seed: 7,
    batch: 1, weightDecay: 0, gradNoise: 0, lrSchedule: "constant",
  },
  gru: {
    cell: "gru", task: "first", hidden: 12, seqLen: 14, lag: 6, bptt: 14,
    lr: 0.01, clip: 1, optimizer: "adam", activation: "tanh", forgetBias: 0, seed: 7,
    batch: 1, weightDecay: 0, gradNoise: 0, lrSchedule: "constant",
  },
  counter: {
    cell: "lstm", task: "counter", hidden: 12, seqLen: 14, lag: 5, bptt: 14,
    lr: 0.015, clip: 1, optimizer: "adam", activation: "tanh", forgetBias: 1, seed: 7,
    batch: 1, weightDecay: 0, gradNoise: 0, lrSchedule: "constant",
  },
  language: {
    cell: "lstm", task: "language", hidden: 24, seqLen: 24, lag: 5, bptt: 24,
    lr: 0.015, clip: 1, optimizer: "adam", activation: "tanh", forgetBias: 1, seed: 7,
    batch: 1, weightDecay: 0, gradNoise: 0, lrSchedule: "constant",
  },
};
let activePreset = "lstm";

// Описание параметров панели: как показывать и что делать при изменении.
const PARAMS = [
  { key: "hidden", type: "range", min: 2, max: 48, step: 2, digits: 0, rebuild: true },
  { key: "seqLen", type: "range", min: 4, max: 24, step: 1, digits: 0, rebuild: true },
  { key: "lag", type: "range", min: 1, max: 20, step: 1, digits: 0, rebuild: true },
  { key: "bptt", type: "range", min: 1, max: 24, step: 1, digits: 0, rebuild: true },
  { key: "lr", type: "log", min: -4, max: -0.3, step: 0.05, digits: 4 },
  { key: "clip", type: "range", min: 0, max: 5, step: 0.25, digits: 2 },
  { key: "batch", type: "range", min: 1, max: 16, step: 1, digits: 0 },
  { key: "weightDecay", type: "number", min: 0, max: 0.5, step: 0.01, digits: 3 },
  { key: "gradNoise", type: "number", min: 0, max: 0.05, step: 0.001, digits: 4 },
  { key: "scheduleSteps", type: "number", min: 50, max: 3000, step: 50, digits: 0 },
  { key: "forgetBias", type: "number", min: 0, max: 2, step: 0.5, digits: 1 },
  { key: "seed", type: "number", min: 0, max: 99999, step: 1, digits: 0, rebuild: true },
  { key: "optimizer", type: "select", options: ["adam", "sgd"] },
  { key: "activation", type: "select", options: ["tanh", "relu"] },
  { key: "lrSchedule", type: "select", options: ["constant", "cosine"] },
];

// ===================== Локализация =====================

function setLocale(next) {
  locale = next;
  M = { ...MESSAGES[next], locale: next };
  document.documentElement.lang = next;
  document.querySelectorAll("[data-lang]").forEach((b) => b.classList.toggle("active", b.dataset.lang === next));
  document.querySelectorAll("[data-i18n]").forEach((el) => {
    const key = el.dataset.i18n;
    if (M[key]) el.textContent = M[key];
  });
  buildPresets();
  buildSegments();
  buildParams();
  buildDisplayChecks();
  syncRunControls();
  postHeader(true);
  paint();
}

// ===================== Панели =====================

function buildPresets() {
  const box = $("presetList");
  box.innerHTML = "";
  for (const p of M.presets) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "preset-btn" + (activePreset === p.id ? " active" : "");
    btn.textContent = p.label;
    btn.addEventListener("click", () => applyPreset(p.id));
    box.append(btn);
  }
}

function buildSegments() {
  const cells = $("cellChips");
  cells.innerHTML = "";
  for (const key of ["rnn", "lstm", "gru"]) {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "seg-btn" + (engine.config.cell === key ? " active" : "");
    b.textContent = M.cells[key];
    b.addEventListener("click", () => {
      activePreset = null;
      engine.setConfig({ cell: key });
      afterModelChange();
    });
    cells.append(b);
  }
  const tasks = $("taskChips");
  tasks.innerHTML = "";
  for (const key of ["delay", "parity", "first", "counter", "language"]) {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "seg-btn" + (engine.config.task === key ? " active" : "");
    b.textContent = M.tasks[key];
    b.addEventListener("click", () => {
      activePreset = null;
      engine.setConfig({ task: key });
      afterModelChange();
    });
    tasks.append(b);
  }
  $("taskDesc").textContent = TASK_DESCRIPTIONS[engine.config.task][locale];
}

function paramLabel(key) {
  const names = {
    hidden: M.hidden, seqLen: M.seqLen, lag: M.lag, bptt: M.bptt, lr: M.lr,
    clip: M.clip, batch: M.batch, weightDecay: M.weightDecay, gradNoise: M.gradNoise,
    scheduleSteps: M.scheduleSteps, forgetBias: M.forgetBias, seed: M.seed,
    optimizer: M.optimizer, activation: M.activation, lrSchedule: M.schedule,
  };
  return names[key] || key;
}

function paramValue(key, def) {
  const v = engine.config[key];
  if (def.type === "log") return Number(v).toFixed(def.digits);
  if (def.type === "range" || def.type === "number") return Number(v).toFixed(def.digits);
  if (key === "lrSchedule") return v === "cosine" ? M.cosine : M.constant;
  return String(v);
}

function buildParams() {
  const box = $("params");
  box.innerHTML = "";
  for (const def of PARAMS) {    const wrap = document.createElement("div");
    wrap.className = "param";
    const label = document.createElement("label");
    const name = document.createElement("span");
    name.textContent = paramLabel(def.key);
    const value = document.createElement("b");
    value.textContent = paramValue(def.key, def);
    label.append(name, value);
    wrap.append(label);

    if (def.type === "select") {
      const sel = document.createElement("select");
      for (const opt of def.options) {
        const o = document.createElement("option");
        o.value = opt;
        o.textContent = opt === "constant" ? M.constant : opt === "cosine" ? M.cosine : opt;
        sel.append(o);
      }
      sel.value = engine.config[def.key];
      sel.addEventListener("change", () => {
        activePreset = null;
        engine.setConfig({ [def.key]: sel.value });
        afterModelChange();
      });
      wrap.append(sel);
    } else if (def.type === "number") {
      const num = document.createElement("input");
      num.type = "number";
      num.min = String(def.min);
      num.max = String(def.max);
      num.step = String(def.step);
      num.value = String(engine.config[def.key]);
      num.addEventListener("change", () => {
        const v = Math.max(def.min, Math.min(def.max, Number(num.value) || 0));
        activePreset = null;
        engine.setConfig({ [def.key]: v });
        afterModelChange();
      });
      wrap.append(num);
    } else {
      const range = document.createElement("input");
      range.type = "range";
      range.min = String(def.min);
      range.max = String(def.max);
      range.step = String(def.step);
      const current = def.type === "log" ? Math.log10(engine.config[def.key]) : engine.config[def.key];
      range.value = String(current);
      range.addEventListener("input", () => {
        const raw = Number(range.value);
        const v = def.type === "log" ? Math.pow(10, raw) : raw;
        activePreset = null;
        engine.setConfig({ [def.key]: v });
        value.textContent = paramValue(def.key, def);
        if (def.rebuild) afterModelChange();
        else {
          engine.inspect();
          paint();
        }
      });
      wrap.append(range);
    }
    box.append(wrap);
  }
}

/** Переключатели отображения: числа в ячейках, состояние ячейки, выделение шага. */
function buildDisplayChecks() {
  const box = $("displayChecks");
  box.innerHTML = "";
  const items = [
    { key: "showNumbers", label: M.showNumbers },
    { key: "showMemory", label: M.showMemory },
    { key: "showHighlight", label: M.showHighlight },
  ];
  for (const item of items) {
    const label = document.createElement("label");
    label.className = "check";
    const input = document.createElement("input");
    input.type = "checkbox";
    input.checked = item.key === "showNumbers" ? showNumbers : item.key === "showMemory" ? showMemory : showHighlight;
    input.addEventListener("change", () => {
      if (item.key === "showNumbers") showNumbers = input.checked;
      else if (item.key === "showMemory") showMemory = input.checked;
      else showHighlight = input.checked;
      paint();
    });
    const span = document.createElement("span");
    span.textContent = item.label;
    label.append(input, span);
    box.append(label);
  }
}

function syncRunControls() {
  const box = $("runParams");
  box.innerHTML = "";  const wrap = document.createElement("div");
  wrap.className = "param";
  const label = document.createElement("label");
  const name = document.createElement("span");
  name.textContent = M.stepsPerFrame;
  const value = document.createElement("b");
  value.textContent = String(stepsPerFrame);
  label.append(name, value);
  const range = document.createElement("input");
  range.type = "range";
  range.min = "1";
  range.max = "20";
  range.step = "1";
  range.value = String(stepsPerFrame);
  range.addEventListener("input", () => {
    stepsPerFrame = Number(range.value);
    value.textContent = String(stepsPerFrame);
  });
  wrap.append(label, range);
  box.append(wrap);
  $("btnRun").textContent = playing ? M.pause : M.run;
}

function afterModelChange() {
  buildPresets();
  buildSegments();
  buildParams();
  engine.inspect();
  selectedStep = 0;
  paint();
}

function applyPreset(id) {
  activePreset = id;
  Object.assign(engine.config, PRESETS[id]);
  engine.config = { ...engine.config };
  engine.reset();
  selectedStep = 0;
  buildPresets();
  buildSegments();
  buildParams();
  engine.inspect();
  paint();
}

// ===================== Отрисовка =====================

function postHeader(force = false) {
  if (!embedded || (!force && lastHeaderStep === engine.step)) return;
  lastHeaderStep = engine.step;
  window.parent.postMessage(
    {
      type: "ml-vis:header",
      title: M.title,
      badge: `${M.cells[engine.config.cell]} · ${M.statusStep} ${engine.step}`,
    },
    "*",
  );
}

function fmt(v, digits = 3) {
  if (!Number.isFinite(v)) return "—";
  if (v === 0) return "0";
  const a = Math.abs(v);
  if (a < 0.001) return v.toExponential(1);
  return v.toFixed(digits);
}

function paintStatus(last) {
  $("badgeStep").innerHTML = `${M.statusStep} <b>${engine.step}</b>`;
  $("badgeCell").textContent = M.cells[engine.config.cell];
  const modeLabel = MODES.find((m) => m.id === mode);
  $("badgeMode").textContent = modeLabel ? M[modeLabel.labelKey] : "";
  if (!last) {
    $("badgeLoss").textContent = `${M.statusLoss} —`;
    $("badgeAcc").textContent = `${M.statusAcc} —`;
    $("badgeNorm").textContent = `${M.statusNorm} —`;
    $("badgeHorizon").textContent = `${M.statusHorizon} —`;
    $("badgeVanish").textContent = `${M.statusVanish} —`;
    return;
  }
  $("badgeLoss").innerHTML = `${M.statusLoss} <b>${fmt(last.loss)}</b>`;
  $("badgeAcc").innerHTML = `${M.statusAcc} <b>${Math.round(last.acc * 100)}%</b>`;
  $("badgeNorm").innerHTML = `${M.statusNorm} <b>${fmt(last.gradNorm, 4)}</b>`;
  const infl = last.influence;
  const base = infl[0] || 1;
  let horizon = 0;
  for (let t = 0; t < infl.length; t++) if (infl[t] > base * 0.05) horizon = t;
  $("badgeHorizon").innerHTML = `${M.statusHorizon} <b>${horizon}</b>`;
  let vanish = 0;
  for (let t = 0; t < last.dhMag.length; t++) if (last.dhMag[t] < 1e-4) vanish++;
  const pct = Math.round((vanish / Math.max(1, last.dhMag.length)) * 100);
  const vb = $("badgeVanish");
  vb.innerHTML = `${M.statusVanish} <b>${pct}%</b>`;
  vb.classList.toggle("warn", pct > 40);
  vb.classList.toggle("good", pct <= 10);
  postHeader();
}

/** Простое описание текущего шага — без терминов, для понимания происходящего. */
function plainSummary(last, step) {
  const s = last.states[step];
  const parts = [];
  parts.push(`${M.summaryInput}: ${last.sample.inputSymbols[step] ?? "—"}.`);
  if (last.sample.mask[step] > 0) {
    const ok = s.pred === s.target;
    parts.push(`${M.summaryWait}: ${last.sample.targetSymbols[step] ?? "—"}; ${M.summaryAnswer}: ${last.sample.vocab[s.pred] ?? "—"} — ${ok ? M.summaryRight : M.summaryWrong}.`);
  } else {
    parts.push(M.summaryNoTarget);
  }
  const taskText = {
    delay: M.summaryDelay,
    parity: M.summaryParity,
    first: M.summaryFirst,
    counter: M.summaryCounter,
    language: M.summaryLanguage,
  }[engine.config.task];
  if (taskText) parts.push(taskText);
  const base = last.influence[0] || 1;
  const ratio = last.influence[step] / base;
  if (ratio > 0.5) parts.push(M.summaryKeeps);
  else if (ratio < 0.05) parts.push(M.summaryForgets);
  else parts.push(M.summaryWeak);
  return parts.join(" ");
}

/** Числа выбранного шага: векторы h и c, ворота, выход, метрики. */
function paintNumbers() {
  const body = $("inspectorBody");
  body.innerHTML = "";
  const last = engine.last;
  $("inspTitle").textContent = M.inspector;
  if (!last) {
    $("inspBadge").textContent = "—";
    const p = document.createElement("p");
    p.className = "hint";
    p.textContent = M.statusNoData;
    body.append(p);
    return;
  }
  const T = last.states.length;
  const step = Math.max(0, Math.min(T - 1, selectedStep));
  const s = last.states[step];
  $("inspBadge").textContent = `${M.inspectorStep} ${step}`;

  const section = (title) => {
    const sec = document.createElement("div");
    sec.className = "insp-section";
    const h = document.createElement("h3");
    h.textContent = title;
    sec.append(h);
    body.append(sec);
    return sec;
  };

  const kv = (parent, key, value) => {
    const row = document.createElement("div");
    row.className = "kv";
    const a = document.createElement("span");
    a.textContent = key;
    const b = document.createElement("b");
    b.textContent = value;
    row.append(a, b);
    parent.append(row);
  };

  // Простое объяснение текущего шага.
  const plain = section(M.summaryTitle);
  const p = document.createElement("p");
  p.className = "plain";
  p.textContent = plainSummary(last, step);
  plain.append(p);

  // Вектор h.
  const hSec = section(M.vectorH);
  const hGrid = document.createElement("div");
  hGrid.className = "num-grid";
  for (let j = 0; j < s.h.length; j++) {
    const cell = document.createElement("div");
    cell.className = "num-cell";
    cell.textContent = fmt(s.h[j], 3);
    const tag = document.createElement("span");
    tag.textContent = `h${j}`;
    cell.append(tag);
    hGrid.append(cell);
  }
  hSec.append(hGrid);

  // Вектор c.
  const cSec = section(M.vectorC);
  const cGrid = document.createElement("div");
  cGrid.className = "num-grid";
  for (let j = 0; j < s.c.length; j++) {
    const cell = document.createElement("div");
    cell.className = "num-cell";
    cell.textContent = fmt(s.c[j], 3);
    const tag = document.createElement("span");
    tag.textContent = `c${j}`;
    cell.append(tag);
    cGrid.append(cell);
  }
  cSec.append(cGrid);

  // Ворота.
  const gSec = section(M.gates);
  const gl = gateLabels(engine.config.cell, locale);
  for (const [key, arr] of Object.entries(s.gates)) {
    if (key === "c") continue;
    let mean = 0;
    for (let j = 0; j < arr.length; j++) mean += arr[j];
    kv(gSec, gl[key] || key, fmt(mean / arr.length, 3));
  }
  kv(gSec, memoryChannelLabel(engine.config.cell, locale), fmt(Math.sqrt(s.c.reduce((a, v) => a + v * v, 0)), 3));

  // Выход.
  const oSec = section(M.output);
  const vocab = last.sample.vocab;
  const pairs = vocab
    .map((sym, i) => ({ sym, p: s.probs[i], target: s.target === i }))
    .sort((a, b) => b.p - a.p)
    .slice(0, 8);
  for (const item of pairs) {
    const row = document.createElement("div");
    row.className = "prob-row";
    const name = document.createElement("span");
    name.className = "prob-name";
    name.textContent = item.target ? `● ${item.sym}` : item.sym;
    const track = document.createElement("div");
    track.className = "prob-track";
    const fill = document.createElement("div");
    fill.className = "prob-fill";
    fill.style.width = `${Math.round(item.p * 100)}%`;
    track.append(fill);
    const val = document.createElement("span");
    val.className = "prob-val";
    val.textContent = `${Math.round(item.p * 100)}%`;
    row.append(name, track, val);
    oSec.append(row);
  }

  // Метрики шага.
  const mSec = section(`${M.inspectorStep} ${step}`);
  kv(mSec, M.summaryInput, last.sample.inputSymbols[step] ?? "—");
  kv(mSec, M.metricTarget, last.sample.targetSymbols[step] ?? "—");
  kv(mSec, M.metricLoss, fmt(s.loss, 4));
  kv(mSec, M.metricDh, fmt(last.dhMag[step], 5));
  kv(mSec, M.influence, fmt(last.influence[step], 3));
  kv(mSec, M.bptt, last.bpttStart > 0 ? `${last.bpttStart}…${T - 1}` : `${T} (весь)`);
}

/** Объяснение блока: текст, формула и переходы к соседним объяснениям. */
function paintExplanation() {
  const body = $("inspectorBody");
  body.innerHTML = "";
  const dict = EXPLANATIONS[locale];
  $("inspTitle").textContent = M.explanation;
  $("inspBadge").textContent = "";
  const wrap = document.createElement("div");
  wrap.className = "expl";
  const h = document.createElement("h4");
  h.textContent = explanationTitle(explanationKey);
  wrap.append(h);
  const p = document.createElement("div");
  p.textContent = dict[explanationKey] || "";
  wrap.append(p);
  if (FORMULAS[explanationKey]) {
    const f = document.createElement("code");
    f.className = "formula";
    f.textContent = FORMULAS[explanationKey];
    wrap.append(f);
  }
  body.append(wrap);

  const row = document.createElement("div");
  row.className = "expl-row";
  for (const key of EXPLANATION_KEYS) {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "expl-btn" + (key === explanationKey ? " active" : "");
    b.textContent = explanationTitle(key);
    b.addEventListener("click", () => {
      explanationKey = key;
      inspectorView = "explanation";
      paint();
    });
    row.append(b);
  }
  body.append(row);
}

const EXPLANATION_TITLES = {
  ru: {
    cellRnn: "Ячейка РНС", cellLstm: "Ячейка LSTM", cellGru: "Ячейка GRU",
    bptt: "Обратный проход", gates: "Ворота", cellState: "Состояние ячейки",
    hiddenState: "Скрытое состояние", vanish: "Исчезающий градиент", clip: "Отсечение",
    adam: "Adam", forgetBias: "Смещение забывания", window: "Окно BPTT",
    wxh: "Матрица W_xh", whh: "Матрица W_hh", horizon: "Горизонт памяти",
    batch: "Пакет", decay: "Штраф веса", noise: "Шум градиента",
    schedule: "Расписание скорости", softmax: "Выход и потеря", mask: "Маска потери",
  },
  en: {
    cellRnn: "RNN cell", cellLstm: "LSTM cell", cellGru: "GRU cell",
    bptt: "Backward pass", gates: "Gates", cellState: "Cell state",
    hiddenState: "Hidden state", vanish: "Vanishing gradient", clip: "Clipping",
    adam: "Adam", forgetBias: "Forget bias", window: "BPTT window",
    wxh: "Matrix W_xh", whh: "Matrix W_hh", horizon: "Memory horizon",
    batch: "Batch", decay: "Weight decay", noise: "Gradient noise",
    schedule: "Rate schedule", softmax: "Output and loss", mask: "Loss mask",
  },
};

function explanationTitle(key) {
  return (EXPLANATION_TITLES[locale] || EXPLANATION_TITLES.ru)[key] || key;
}

function paint() {
  const last = engine.last;
  paintStatus(last);
  drawMain($("cvMain"), {
    mode,
    engine,
    last,
    step: selectedStep,
    cell: engine.config.cell,
    showMemory,
    showNumbers,
    showHighlight,
    locale,
    M,
  });
  if (inspectorView === "explanation") paintExplanation();
  else paintNumbers();
}

// ===================== Меню правой кнопки =====================

function menuItem(label, onClick, active = false) {
  const b = document.createElement("button");
  b.type = "button";
  b.className = "ctx-item" + (active ? " active" : "");
  b.textContent = label;
  b.addEventListener("click", () => {
    closeMenu();
    onClick();
  });
  return b;
}

function menuGroup(title) {
  const g = document.createElement("div");
  g.className = "ctx-group";
  g.textContent = title;
  return g;
}

function menuSeparator() {
  const sep = document.createElement("div");
  sep.className = "ctx-sep";
  return sep;
}

function openMenu(x, y) {
  const menu = $("ctxMenu");
  menu.innerHTML = "";
  menu.append(menuGroup(M.menuShow));
  for (const m of MODES) {
    menu.append(menuItem(M[m.labelKey], () => setMode(m.id), mode === m.id));
  }
  menu.append(menuSeparator());
  menu.append(menuGroup(M.menuNumbers));
  menu.append(menuItem(M.menuCopyStep, () => copyStepNumbers()));
  menu.append(menuItem(M.menuCopyMatrix, () => copyTable()));
  menu.append(menuSeparator());
  menu.append(menuGroup(M.menuExplain));
  const explGrid = document.createElement("div");
  explGrid.className = "ctx-grid";
  for (const key of EXPLANATION_KEYS) {
    explGrid.append(menuItem(explanationTitle(key), () => {
      explanationKey = key;
      inspectorView = "explanation";
      paint();
    }));
  }
  menu.append(explGrid);
  menu.append(menuSeparator());
  menu.append(menuGroup(M.menuActions));
  if (hoverStep !== null) menu.append(menuItem(M.menuPin, () => { selectedStep = hoverStep; paint(); }));
  menu.append(menuItem(M.menuUnpin, () => { selectedStep = 0; paint(); }));
  menu.append(menuItem(M.menuReset, () => { engine.reset(); engine.inspect(); paint(); }));
  menu.append(menuItem(M.menuExport, () => exportModel()));
  menu.append(menuItem(M.menuImport, () => importModel()));

  menu.hidden = false;
  const wrap = $("canvasWrap").getBoundingClientRect();
  const w = menu.offsetWidth;
  const h = menu.offsetHeight;
  menu.style.left = `${Math.min(Math.max(4, x), wrap.width - w - 4)}px`;
  menu.style.top = `${Math.min(Math.max(4, y), wrap.height - h - 4)}px`;
}

function closeMenu() {
  $("ctxMenu").hidden = true;
}

function copyText(text) {
  if (navigator.clipboard && navigator.clipboard.writeText) {
    navigator.clipboard.writeText(text);
  }
}

function copyStepNumbers() {
  const last = engine.last;
  if (!last) return;
  const s = last.states[Math.max(0, Math.min(last.states.length - 1, selectedStep))];
  const payload = {
    step: s.t,
    input: last.sample.inputSymbols[s.t],
    target: last.sample.targetSymbols[s.t],
    loss: s.loss,
    h: Array.from(s.h),
    c: Array.from(s.c),
    gates: Object.fromEntries(Object.entries(s.gates).map(([k, v]) => [k, Array.from(v)])),
    probabilities: Array.from(s.probs),
    dhNorm: last.dhMag[s.t],
    influence: last.influence[s.t],
  };
  copyText(JSON.stringify(payload, null, 2));
}

function copyTable() {
  const last = engine.last;
  if (!last) return;
  const rows = [];
  if (mode === "tape") {
    rows.push(["нейрон", ...last.states.map((s) => `h@${s.t}`)]);
    for (let j = 0; j < last.states[0].h.length; j++) {
      rows.push([`h${j}`, ...last.states.map((s) => s.h[j].toFixed(6))]);
    }
  } else if (mode === "gates") {
    const keys = Object.keys(last.states[0].gates).filter((k) => k !== "c");
    rows.push(["ворота", ...last.states.map((s) => `t${s.t}`)]);
    for (const key of keys) {
      rows.push([key, ...last.states.map((s) => {
        let mean = 0;
        const arr = s.gates[key];
        for (let j = 0; j < arr.length; j++) mean += arr[j];
        return (mean / arr.length).toFixed(6);
      })]);
    }
  } else if (mode === "wxh" || mode === "whh") {
    const m = engine.matrix(mode === "wxh" ? "Wxh" : "Whh");
    rows.push(["строка", ...Array.from({ length: m.cols }, (_, j) => `c${j}`)]);
    for (let r = 0; r < m.rows; r++) {
      rows.push([`r${r}`, ...Array.from(m.data.slice(r * m.cols, (r + 1) * m.cols)).map((v) => v.toFixed(6))]);
    }
  } else {
    rows.push(["шаг", ...last.states.map((s) => `t${s.t}`)]);
    rows.push(["потеря", ...last.states.map((s) => s.loss.toFixed(6))]);
    rows.push(["предсказание", ...last.states.map((s) => s.pred)]);
    rows.push(["цель", ...last.states.map((s) => s.target)]);
    rows.push(["dL/dh", ...last.dhMag.map((v) => v.toExponential(4))]);
  }
  copyText(rows.map((r) => r.join("\t")).join("\n"));
}

function exportModel() {
  const blob = new Blob([JSON.stringify(engine.exportModel())], { type: "application/json" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `rnn-${engine.config.cell}-${engine.step}.json`;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}

function importModel() {
  const input = document.createElement("input");
  input.type = "file";
  input.accept = ".json,application/json";
  input.addEventListener("change", () => {
    const file = input.files && input.files[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      try {
        engine.importModel(JSON.parse(String(reader.result)));
        buildSegments();
        buildParams();
        engine.inspect();
        paint();
      } catch (err) {
        window.parent.postMessage({ type: "ml-vis:toast", text: String(err) }, "*");
      }
    };
    reader.readAsText(file);
  });
  input.click();
}

// ===================== Режимы и шаги =====================

function setMode(next) {
  mode = next;
  paint();
}

function stepCount() {
  return engine.last ? engine.last.states.length : 0;
}

/** Попадание курсора в таблицу: столбец — шаг, строка — нейрон. */
function hitTest(event) {
  const canvas = $("cvMain");
  const rect = canvas.getBoundingClientRect();
  const view = { mode, engine, last: engine.last, cell: engine.config.cell, showMemory };
  const shape = matrixShape(view);
  if (!shape) return null;
  const layout = gridLayout(canvas, view);
  const x = event.clientX - rect.left;
  const y = event.clientY - rect.top;
  if (x < layout.gridX || y < layout.gridY) return null;
  const col = Math.floor((x - layout.gridX) / layout.cellW);
  const row = Math.floor((y - layout.gridY) / layout.cellH);
  if (col < 0 || col >= shape.cols || row < 0 || row >= shape.rows) return null;
  // Матрицы весов устроены иначе: там столбцы — не шаги.
  const isTime = mode === "tape" || mode === "gates" || mode === "metrics";
  return { col, row, isTime };
}

// ===================== События =====================

$("langSwitch").addEventListener("click", (e) => {
  const btn = e.target.closest("[data-lang]");
  if (btn) setLocale(btn.dataset.lang);
});

$("btnRun").addEventListener("click", () => {
  playing = !playing;
  $("btnRun").textContent = playing ? M.pause : M.run;
  if (playing) lastFrame = performance.now();
});
$("btnStep").addEventListener("click", () => {
  playing = false;
  $("btnRun").textContent = M.run;
  engine.trainOne();
  paint();
});
$("btnReset").addEventListener("click", () => {
  playing = false;
  $("btnRun").textContent = M.run;
  engine.reset();
  engine.inspect();
  paint();
});

const canvas = $("cvMain");
canvas.addEventListener("contextmenu", (e) => {
  e.preventDefault();
  const hit = hitTest(e);
  hoverStep = hit && hit.isTime ? hit.col : null;
  const rect = canvas.getBoundingClientRect();
  openMenu(e.clientX - rect.left, e.clientY - rect.top);
});
canvas.addEventListener("mousemove", (e) => {
  const hit = hitTest(e);
  hoverStep = hit && hit.isTime ? hit.col : null;
});
canvas.addEventListener("mouseleave", () => { hoverStep = null; });
canvas.addEventListener("click", (e) => {
  const hit = hitTest(e);
  if (!hit) return;
  if (hit.isTime) {
    selectedStep = hit.col;
    paint();
  }
});
document.addEventListener("click", (e) => {
  if (!$("ctxMenu").hidden && !e.target.closest(".ctx-menu")) closeMenu();
});
window.addEventListener("keydown", (e) => {
  if (e.target.tagName === "INPUT" || e.target.tagName === "TEXTAREA" || e.target.tagName === "SELECT") return;
  if (e.code === "Space") {
    e.preventDefault();
    playing = !playing;
    $("btnRun").textContent = playing ? M.pause : M.run;
    if (playing) lastFrame = performance.now();
    return;
  }
  const n = Number(e.key);
  if (n >= 1 && n <= MODES.length) {
    setMode(MODES[n - 1].id);
    return;
  }
  if (e.key === "f" || e.key === "F" || e.key === "а" || e.key === "А") {
    inspectorView = inspectorView === "explanation" ? "numbers" : "explanation";
    paint();
    return;
  }
  if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
    const total = stepCount();
    if (!total) return;
    selectedStep = (selectedStep + (e.key === "ArrowRight" ? 1 : -1) + total) % total;
    paint();
  }
});
window.addEventListener("resize", () => paint());

// Каталог может прислать команду вкладки — поддерживаем общий вид.
if (embedded) {
  window.addEventListener("message", (e) => {
    if (e.origin !== location.origin || e.source !== window.parent) return;
    const msg = e.data;
    if (!msg || typeof msg !== "object") return;
    if (msg.type === "ml-vis:tab") {
      const found = MODES.find((m) => m.id === msg.id);
      if (found) setMode(found.id);
    }
  });
}

function loop(now) {
  if (playing) {
    const dt = Math.min(0.1, (now - lastFrame) / 1000);
    lastFrame = now;
    for (let i = 0; i < stepsPerFrame; i++) engine.trainOne();
  }
  if (now - lastPaint > 60) {
    lastPaint = now;
    paint();
  }
  requestAnimationFrame(loop);
}

// Первый кадр: немного обучаем модель, чтобы числа и графики были не пустыми.
setLocale("ru");

// Ссылки на конкретный вид и объяснение: rnn.html?mode=whh&explain=vanish
const query = location.search || "";
const modeParam = /[?&]mode=([a-z]+)/.exec(query);
if (modeParam && MODES.some((m) => m.id === modeParam[1])) mode = modeParam[1];
const explainParam = /[?&]explain=([a-zA-Z]+)/.exec(query);
if (explainParam && EXPLANATION_KEYS.includes(explainParam[1])) {
  explanationKey = explainParam[1];
  inspectorView = "explanation";
}

for (let i = 0; i < 40; i++) engine.trainOne();
engine.inspect();
paint();
requestAnimationFrame(loop);
