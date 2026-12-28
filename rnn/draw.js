// ============================================================
// draw.js — числовые представления сети: матрицы, векторы, таблицы
// ============================================================
// Вместо столбиков и стрелок — плотные таблицы чисел с подсветкой знака:
// скрытое состояние по шагам, матрицы весов, ворота, метрики. Каждая ячейка
// показывает и число, и цвет, поэтому состояние сети можно читать и глазом,
// и посимвольно.

import { rgba, rgbCss, mix, signedColor, tokens } from "./palette.js";
import { gateNames } from "./engine.js";

/** Размеры таблицы для текущего вида: строки и столбцы. */
export function matrixShape(opts) {
  const { mode, engine, last, cell, showMemory } = opts;
  if (!last) return null;
  const T = last.states.length;
  const H = last.states[0].h.length;
  if (mode === "tape") return { rows: showMemory && cell === "lstm" ? H * 2 : H, cols: T };
  if (mode === "gates") {
    return { rows: Object.keys(last.states[0].gates).filter((k) => k !== "c").length, cols: T };
  }
  if (mode === "wxh") return { rows: engine.dims.G * engine.dims.H, cols: engine.inSize };
  if (mode === "whh") return { rows: engine.dims.G * engine.dims.H, cols: engine.dims.H };
  if (mode === "metrics") return { rows: 6, cols: T };
  return null;
}

/** Геометрия таблицы на холсте: та же сетка, что рисует drawMatrixTable. */
export function gridLayout(canvas, opts) {
  const rect = canvas.getBoundingClientRect();
  const area = { x: 10, y: 24, w: rect.width - 20, h: rect.height - 46 };
  const shape = matrixShape(opts);
  if (!shape) return null;
  const labelW = 52;
  const headH = 20;
  const gridW = area.w - labelW;
  const gridH = area.h - headH;
  const cellH = Math.min(gridH / shape.rows, 64);
  return {
    area,
    labelW,
    headH,
    gridX: area.x + labelW,
    gridY: area.y + headH,
    gridW,
    gridH: cellH * shape.rows,
    cellW: gridW / shape.cols,
    cellH,
    cols: shape.cols,
    rows: shape.rows,
  };
}

export function setupCanvas(canvas) {
  const rect = canvas.getBoundingClientRect();
  const w = Math.max(240, Math.round(rect.width || canvas.clientWidth || 800));
  const h = Math.max(120, Math.round(rect.height || canvas.clientHeight || 320));
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  const bw = Math.round(w * dpr);
  const bh = Math.round(h * dpr);
  if (canvas.width !== bw || canvas.height !== bh) {
    canvas.width = bw;
    canvas.height = bh;
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  return { ctx, w, h };
}

function gridH0(h, headH, rows) {
  return Math.max(1, (h - headH) / Math.max(1, rows));
}

function roundRect(ctx, x, y, w, h, r) {
  const rad = Math.min(r, w / 2, h / 2);
  ctx.beginPath();
  ctx.moveTo(x + rad, y);
  ctx.arcTo(x + w, y, x + w, y + h, rad);
  ctx.arcTo(x + w, y + h, x, y + h, rad);
  ctx.arcTo(x, y + h, x, y, rad);
  ctx.arcTo(x, y, x + w, y, rad);
  ctx.closePath();
}

const FONT = '"Inter", system-ui, sans-serif';

function text(ctx, str, x, y, color, size = 11, weight = "500", align = "left") {
  ctx.fillStyle = color;
  ctx.font = `${weight} ${size}px ${FONT}`;
  ctx.textAlign = align;
  ctx.textBaseline = "middle";
  ctx.fillText(str, x, y);
}

function fmt(v, digits = 2) {
  if (!Number.isFinite(v)) return "—";
  if (v === 0) return "0";
  const a = Math.abs(v);
  if (a >= 1000 || a < 0.001) return v.toExponential(1);
  if (a >= 100) return v.toFixed(0);
  if (a >= 10) return v.toFixed(1);
  return v.toFixed(digits);
}

/**
 * Универсальная таблица чисел: строки и столбцы с заголовками, цвет по знаку.
 * matrix — функция (row, col) → число; headers — подписи строк и столбцов.
 */
function drawMatrixTable(ctx, area, { rows, cols, matrix, rowLabels, colLabels, colorOf, digits, highlightCol, highlightRow, showNumbers = true, maxCellH = 64 }) {
  const { x, y, w, h } = area;
  const C = tokens();
  const labelW = 52;
  const headH = 20;
  const gridX = x + labelW;
  const gridY = y + headH;
  const gridW = w - labelW;
  // Строки не растягиваются выше maxCellH: иначе таблица из двух строк
  // занимает весь холст.
  const cellH = Math.min(gridH0(h, headH, rows), maxCellH);
  const gridH = cellH * rows;
  const cellW = gridW / Math.max(1, cols);
  const showDigits = showNumbers && cellW >= 26 && cellH >= 13;

  ctx.fillStyle = rgba(C.surfaceMuted, 0.7);
  ctx.fillRect(x, y, w, headH);
  ctx.strokeStyle = rgba(C.borderStrong, 0.8);
  ctx.lineWidth = 1;
  ctx.strokeRect(x, y, w, headH);

  if (colLabels) {
    const step = Math.ceil((cols / Math.max(1, Math.floor(gridW / 34))) || 1);
    for (let c = 0; c < cols; c += step) {
      text(ctx, String(colLabels[c]), gridX + (c + 0.5) * cellW, y + headH / 2, rgbCss(C.textSecondary), 9, "600", "center");
    }
  }
  if (rowLabels) {
    for (let r = 0; r < rows; r++) {
      text(ctx, String(rowLabels[r]), x + labelW - 6, gridY + (r + 0.5) * cellH, rgbCss(C.textSecondary), 9, "600", "right");
    }
  }

  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      const v = matrix(r, c);
      const cx = gridX + c * cellW;
      const cy = gridY + r * cellH;
      ctx.fillStyle = colorOf(v, r, c);
      ctx.fillRect(cx + 0.5, cy + 0.5, Math.max(1, cellW - 1), Math.max(1, cellH - 1));
      if (showDigits) {
        text(ctx, fmt(v, digits), cx + cellW / 2, cy + cellH / 2, rgbCss(C.text), 9, "600", "center");
      }
    }
  }
  ctx.strokeStyle = rgba(C.border, 1);
  ctx.strokeRect(gridX + 0.5, gridY + 0.5, gridW - 1, gridH - 1);
  if (highlightCol !== null && highlightCol !== undefined && highlightCol >= 0) {
    ctx.strokeStyle = rgba(C.yellowInk, 0.95);
    ctx.lineWidth = 2;
    ctx.strokeRect(gridX + highlightCol * cellW + 0.5, gridY + 0.5, cellW - 1, gridH - 1);
  }
  if (highlightRow !== null && highlightRow !== undefined && highlightRow >= 0) {
    ctx.strokeStyle = rgba(C.yellowInk, 0.95);
    ctx.lineWidth = 2;
    ctx.strokeRect(gridX + 0.5, gridY + highlightRow * cellH + 0.5, gridW - 1, cellH - 1);
  }
  return { cellW, cellH, gridX, gridY, gridW, gridH };
}

/** Лента времени: скрытое состояние как матрица «нейрон × шаг». */
function drawStateTape(ctx, area, last, M, opts) {
  const C = tokens();
  const states = last.states;
  const T = states.length;
  const H = states[0].h.length;
  const hasCell = opts.cell === "lstm";
  const showCell = opts.showMemory && hasCell;
  const rows = showCell ? H * 2 : H;
  const colLabels = states.map((s) => String(s.t));
  const rowLabels = [];
  for (let j = 0; j < H; j++) rowLabels.push(`h${j}`);
  if (showCell) for (let j = 0; j < H; j++) rowLabels.push(`c${j}`);
  const matrix = (r, c) => {
    if (showCell && r >= H) return states[c].c[r - H];
    return states[c].h[r];
  };
  const colorOf = (v) => signedColor(v / 0.6, 0.95);
  const geo = drawMatrixTable(ctx, area, {
    rows,
    cols: T,
    matrix,
    rowLabels,
    colLabels,
    colorOf,
    digits: 2,
    highlightCol: opts.showHighlight === false ? null : opts.step,
    showNumbers: opts.showNumbers !== false,
  });
  text(
    ctx,
    M.tapeLegend,
    area.x + geo.gridX + 4,
    area.y + area.h + 14,
    rgbCss(C.textMuted),
    9,
    "500",
  );
}

/** Ворота как матрица «ворота × шаг» (среднее по нейронам). */
function drawGateMatrix(ctx, area, last, M, opts) {
  const C = tokens();
  const keys = Object.keys(last.states[0].gates).filter((k) => k !== "c");
  const T = last.states.length;
  const colLabels = last.states.map((s) => String(s.t));
  const rowLabels = keys.map((k) => k);
  const values = last.states.map((s) =>
    keys.map((k) => {
      const arr = s.gates[k];
      let mean = 0;
      for (let j = 0; j < arr.length; j++) mean += arr[j];
      return mean / arr.length;
    }),
  );
  const matrix = (r, c) => values[c][r];
  const colorOf = (v, r) => {
    const key = keys[r];
    if (key === "g") return signedColor(v, 0.95);
    const p = 1 / (1 + Math.exp(-v));
    return rgba(C.accent, 0.12 + 0.78 * p);
  };
  drawMatrixTable(ctx, area, { rows: keys.length, cols: T, matrix, rowLabels, colLabels, colorOf, digits: 2, highlightCol: opts.showHighlight === false ? null : opts.step, showNumbers: opts.showNumbers !== false });
}

/** Матрица весов: строка — нейрон (и ворота), столбец — вход или нейрон. */
function drawWeightMatrix(ctx, area, engine, name, M, opts) {
  const C = tokens();
  const m = engine.matrix(name);
  const H = engine.dims.H;
  const G = engine.dims.G;
  const gates = gateNames(engine.config.cell);
  const isRecurrent = name === "Whh";
  const cols = isRecurrent ? m.cols : engine.inSize;
  const colLabels = [];
  if (isRecurrent) {
    for (let j = 0; j < cols; j++) colLabels.push(`h${j}`);
  } else {
    const vocab = engine.last ? engine.last.sample.vocab : [];
    for (let j = 0; j < cols; j++) colLabels.push(vocab[j] ?? String(j));
  }
  const rowLabels = [];
  for (let r = 0; r < m.rows; r++) {
    const unit = r % H;
    const gate = G > 1 ? gates[Math.floor(r / H)] : "";
    rowLabels.push(gate ? `${gate}${unit}` : `h${unit}`);
  }
  const scale = 0.6;
  const geo = drawMatrixTable(ctx, area, {
    rows: m.rows,
    cols,
    matrix: (r, c) => m.data[r * m.cols + c],
    rowLabels,
    colLabels,
    colorOf: (v) => signedColor(v / scale, 0.95),
    digits: 2,
    highlightRow: isRecurrent && opts.showHighlight !== false ? opts.step : null,
    showNumbers: opts.showNumbers !== false,
  });
  // Разделители между блоками ворот: у LSTM четыре блока строк, у GRU три.
  if (G > 1) {
    ctx.strokeStyle = rgba(C.textSecondary, 0.55);
    ctx.lineWidth = 1;
    for (let g = 1; g < G; g++) {
      const y = geo.gridY + g * H * geo.cellH;
      ctx.beginPath();
      ctx.moveTo(geo.gridX, y);
      ctx.lineTo(geo.gridX + geo.gridW, y);
      ctx.stroke();
    }
  }
  text(
    ctx,
    isRecurrent
      ? `строки: ворота ${gates.join(" · ")} и нейрон · столбцы: предыдущее состояние`
      : `строки: ворота ${gates.join(" · ")} и нейрон · столбцы: символ на входе`,
    area.x + 4,
    area.y + area.h + 14,
    rgbCss(C.textMuted),
    9,
    "500",
  );
}

/** Метрики по шагам: строки — величины, столбцы — шаги. */
function drawMetricsMatrix(ctx, area, last, M, opts) {
  const C = tokens();
  const T = last.states.length;
  const colLabels = last.states.map((s) => String(s.t));
  const rowLabels = [M.metricLoss, M.metricPred, M.metricTarget, M.metricDh, M.metricH, M.metricC];
  const rows = rowLabels.length;
  const matrix = (r, c) => {
    const s = last.states[c];
    switch (r) {
      case 0: return s.loss;
      case 1: return s.pred;
      case 2: return s.target;
      case 3: return last.dhMag[c];
      case 4: return normOf(s.h);
      case 5: return normOf(s.c);
      default: return 0;
    }
  };
  const colorOf = (v, r) => {
    if (r === 1 || r === 2) return v >= 0 ? rgba(C.accent, 0.25) : rgba(C.crimson, 0.25);
    if (r === 0) return rgba(C.crimson, 0.15 + 0.5 * Math.min(1, v / 2));
    return rgba(C.accent, 0.12 + 0.5 * Math.min(1, Math.log10(1 + Math.abs(v)) / 2));
  };
  drawMatrixTable(ctx, area, { rows, cols: T, matrix, rowLabels, colLabels, colorOf, digits: 2, highlightCol: opts.showHighlight === false ? null : opts.step, showNumbers: opts.showNumbers !== false });
}

function normOf(a) {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * a[i];
  return Math.sqrt(s);
}

/** Кривые потерь, точности и нормы градиента по шагам обучения. */
function drawTrainingCurves(ctx, area, engine, M) {
  const C = tokens();
  const padL = 52;
  const padR = 46;
  const padT = 14;
  const padB = 22;
  const x = area.x;
  const y = area.y;
  const w = area.w;
  const h = area.h;
  const pw = w - padL - padR;
  const ph = h - padT - padB;
  ctx.strokeStyle = rgba(C.border, 1);
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(x + padL, y + padT);
  ctx.lineTo(x + padL, y + padT + ph);
  ctx.lineTo(x + padL + pw, y + padT + ph);
  ctx.stroke();
  const n = engine.histLoss.length;
  if (!n) {
    text(ctx, M.statusNoData, x + w / 2, y + h / 2, rgbCss(C.textSecondary), 13, "500", "center");
    return;
  }
  const from = Math.max(0, n - 600);
  const lo = Math.min(...engine.histLoss.slice(from));
  const hi = Math.max(...engine.histLoss.slice(from), lo + 0.1);
  const topLog = Math.log10(hi + 0.01);
  const botLog = Math.log10(Math.max(1e-4, lo * 0.8));
  const py = (v) => y + padT + ph * (1 - (Math.log10(Math.max(1e-4, v) + 0.01) - botLog) / Math.max(1e-6, topLog - botLog));
  const px = (i) => x + padL + (i / Math.max(1, n - 1)) * pw;

  const curve = (values, color, width, toY) => {
    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    ctx.beginPath();
    for (let i = from; i < n; i++) {
      const cx = px(i);
      const cy = toY(values[i]);
      if (i === from) ctx.moveTo(cx, cy);
      else ctx.lineTo(cx, cy);
    }
    ctx.stroke();
  };

  // Потеря сглаживается скользящим средним: одиночная точка — это шум одного
  // примера, а не поведение модели.
  const smooth = new Float64Array(n);
  let ema = engine.histLoss[from] ?? 0;
  for (let i = from; i < n; i++) {
    ema = i === from ? engine.histLoss[i] : ema * 0.85 + engine.histLoss[i] * 0.15;
    smooth[i] = ema;
  }
  curve(engine.histLoss, rgba(C.crimson, 0.28), 1, py);
  curve(smooth, rgba(C.crimson, 0.95), 2, py);

  // Норма градиента живёт на своей шкале, иначе всплески сжимают потерю.
  if (engine.histGrad.length === n) {
    const gFrom = Math.max(0, n - 600);
    const gHi = Math.max(1e-6, ...engine.histGrad.slice(gFrom));
    const gLo = Math.max(1e-8, Math.min(...engine.histGrad.slice(gFrom)));
    curve(
      engine.histGrad,
      rgba(C.accentHover, 0.85),
      1.4,
      (v) => y + padT + ph * (1 - (Math.log10(Math.max(1e-8, v)) - Math.log10(gLo)) / Math.max(1e-6, Math.log10(gHi) - Math.log10(gLo))),
    );
  }
  curve(engine.histAcc, rgba(C.green, 0.85), 1.4, (v) => y + padT + ph * (1 - v));

  text(ctx, hi.toFixed(2), x + padL - 6, y + padT + 4, rgbCss(C.textMuted), 9, "400", "right");
  text(ctx, lo.toFixed(3), x + padL - 6, y + padT + ph - 4, rgbCss(C.textMuted), 9, "400", "right");
  text(ctx, M.legendLoss, x + padL + 8, y + padT + 6, rgba(C.crimson, 0.95), 9, "600");
  text(ctx, M.legendGrad, x + padL + 8, y + padT + 19, rgba(C.accentHover, 0.9), 9, "600");
  text(ctx, M.legendAcc, x + padL + pw + 6, y + padT + 6, rgba(C.green, 0.9), 9, "600");
  text(ctx, `${M.statusStep} ${n}`, x + padL + pw, y + h - 6, rgbCss(C.textMuted), 9, "400", "right");
}

/**
 * Главный холст: одна активная таблица чисел + подпись режима.
 * opts: {mode, engine, last, step, cell, showMemory, showNumbers, locale}
 */
export function drawMain(canvas, opts) {
  const { ctx, w, h } = setupCanvas(canvas);
  const C = tokens();
  const M = opts.M;
  const area = { x: 10, y: 24, w: w - 20, h: h - 46 };

  // Заголовок режима и подсказка про правую кнопку.
  const titles = {
    tape: M.modeTape,
    gates: M.modeGates,
    wxh: M.modeWxh,
    whh: M.modeWhh,
    metrics: M.modeMetrics,
    vectors: M.modeVectors,
    curves: M.modeCurves,
  };
  text(ctx, titles[opts.mode] || M.modeTape, 10, 12, rgbCss(C.text), 12, "700");
  text(ctx, M.hintRightClick, w - 10, 12, rgbCss(C.textMuted), 10, "500", "right");

  if (opts.mode === "curves") {
    drawTrainingCurves(ctx, area, opts.engine, M);
    return;
  }
  if (!opts.last) {
    text(ctx, M.statusNoData, w / 2, h / 2, rgbCss(C.textSecondary), 14, "500", "center");
    return;
  }
  if (opts.mode === "tape") drawStateTape(ctx, area, opts.last, M, opts);
  else if (opts.mode === "gates") drawGateMatrix(ctx, area, opts.last, M, opts);
  else if (opts.mode === "wxh") drawWeightMatrix(ctx, area, opts.engine, "Wxh", M, opts);
  else if (opts.mode === "whh") drawWeightMatrix(ctx, area, opts.engine, "Whh", M, opts);
  else if (opts.mode === "metrics") drawMetricsMatrix(ctx, area, opts.last, M, opts);
  else if (opts.mode === "vectors") {
    const s = opts.last.states[Math.max(0, Math.min(opts.last.states.length - 1, opts.step))];
    const H = s.h.length;
    const colLabels = [];
    for (let j = 0; j < H; j++) colLabels.push(`h${j}`);
    drawMatrixTable(ctx, area, {
      rows: 2,
      cols: H,
      matrix: (r, c) => (r === 0 ? s.h[c] : s.c[c]),
      rowLabels: ["h", "c"],
      colLabels,
      colorOf: (v, r) => signedColor(v / 0.6, 0.95),
      digits: 3,
      showNumbers: opts.showNumbers !== false,
    });
    text(
      ctx,
      `${M.modeVectors} · ${M.inspectorStep} ${s.t}`,
      area.x + 4,
      area.y + area.h + 14,
      rgbCss(C.textMuted),
      9,
      "500",
    );
  }
  void mix;
}
