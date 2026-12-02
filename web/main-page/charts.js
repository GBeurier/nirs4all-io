import { state } from "#main-page/state.js";
import { $, $$, esc, fmtInt, fmtNum, fmtValue } from "#main-page/display.js";
import { avg, datasetView } from "#main-page/dataset-view.js";

const PALETTE = ["#0d9488", "#06b6d4", "#4f46e5", "#d97706", "#10b981", "#e11d48", "#7c3aed", "#0891b2"];
const VIZ_LABELS = {
  spectra: "Spectral signal preview",
  heatmap: "Signal heatmap",
  scatter: "Signal level vs. endpoint change scatter plot",
  targets: "Target distribution",
};

export function renderSignalSelect() {
  const view = datasetView();
  const signals = view.signals;
  const sel = $("#signalSelect");
  const old = state.activeSignal;
  sel.innerHTML = signals.map((s) => `<option value="${esc(s)}">${esc(s)}</option>`).join("");
  if (signals.includes(old)) sel.value = old;
  else if (signals[0]) {
    sel.value = signals[0];
    state.activeSignal = signals[0];
  }
}

export function renderTargetSelect() {
  const view = datasetView();
  const keys = view.targetKeys;
  const sel = $("#targetSelect");
  if (!keys.length) {
    sel.innerHTML = `<option value="">no y</option>`;
    sel.disabled = true;
    return;
  }
  sel.disabled = false;
  sel.innerHTML = keys.map((key) => `<option value="${esc(key)}">${esc(key)}</option>`).join("");
  sel.value = keys.includes(state.activeTarget) ? state.activeTarget : keys[0];
}

export function renderVizTabs() {
  $$(".tab", $("#vizTabs")).forEach((tab) => {
    tab.classList.toggle("active", tab.dataset.viz === state.activeViz);
  });
}

export function drawViz() {
  const canvas = $("#vizCanvas");
  const ctx = canvas.getContext("2d");
  const rect = canvas.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  canvas.width = Math.max(1, Math.floor(rect.width * dpr));
  canvas.height = Math.max(1, Math.floor(rect.height * dpr));
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, rect.width, rect.height);
  ctx.fillStyle = "#fff";
  ctx.fillRect(0, 0, rect.width, rect.height);
  const view = datasetView();
  const scatter = state.activeViz === "scatter";
  $("#scatterInfo").hidden = !scatter;
  $("#scatterData").hidden = !scatter;
  canvas.setAttribute("aria-label", VIZ_LABELS[state.activeViz] ?? VIZ_LABELS.spectra);
  canvas.setAttribute("aria-describedby", scatter ? "scatterAxes scatterSummary" : "legend");
  if (!view.rows.length && state.activeViz !== "targets") {
    if (scatter) renderScatterData(view, []);
    drawEmpty(ctx, rect.width, rect.height);
    return;
  }
  if (state.activeViz === "scatter") drawScatter(ctx, rect.width, rect.height, view);
  else if (state.activeViz === "targets") drawTargets(ctx, rect.width, rect.height, view);
  else {
    const complete = { ...view, rows: view.rows.filter((row) => !row.missing) };
    if (state.activeViz === "heatmap") drawHeatmap(ctx, rect.width, rect.height, complete);
    else drawSpectra(ctx, rect.width, rect.height, complete);
    const hidden = view.rows.length - complete.rows.length;
    if (hidden) $("#legend").insertAdjacentHTML("beforeend", `<span>${fmtInt(hidden)} record${hidden > 1 ? "s" : ""} with missing signal values hidden</span>`);
  }
}

function drawEmpty(ctx, w, h) {
  ctx.fillStyle = "#64748b";
  ctx.font = "500 14px Inter, sans-serif";
  ctx.textAlign = "center";
  ctx.fillText("Decoded spectra will appear here.", w / 2, h / 2);
  $("#legend").textContent = "No decoded spectra to display.";
}

function plotBox(w, h) {
  return { x: 54, y: 24, w: Math.max(1, w - 78), h: Math.max(1, h - 64) };
}

function drawAxes(ctx, box, xLabel, yLabel) {
  ctx.strokeStyle = "#cbd5e1";
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(box.x, box.y);
  ctx.lineTo(box.x, box.y + box.h);
  ctx.lineTo(box.x + box.w, box.y + box.h);
  ctx.stroke();
  ctx.fillStyle = "#64748b";
  ctx.font = "11px JetBrains Mono, monospace";
  ctx.textAlign = "center";
  ctx.fillText(xLabel, box.x + box.w / 2, box.y + box.h + 34);
  ctx.save();
  ctx.translate(14, box.y + box.h / 2);
  ctx.rotate(-Math.PI / 2);
  ctx.fillText(yLabel, 0, 0);
  ctx.restore();
}

function drawSpectra(ctx, w, h, view) {
  const rows = view.rows.slice(0, state.sampleLimit);
  if (!rows.length) {
    drawEmpty(ctx, w, h);
    return;
  }
  const box = plotBox(w, h);
  const xvals = view.axis.length ? view.axis : rows[0].values.map((_, i) => i);
  const [ymin, ymax] = rowValueExtent(rows);
  const [xmin, xmax] = valueExtent(xvals);
  const sx = (x) => box.x + ((x - xmin) / (xmax - xmin || 1)) * box.w;
  const sy = (y) => box.y + box.h - ((y - ymin) / (ymax - ymin || 1)) * box.h;
  drawAxes(ctx, box, view.axisUnit ? `axis (${view.axisUnit})` : "feature", "signal");

  const stats = columnStats(rows.map((r) => r.values));
  if (stats.mean.length) {
    ctx.fillStyle = "rgba(13,148,136,.10)";
    ctx.beginPath();
    stats.max.forEach((v, i) => {
      const x = sx(xvals[i] ?? i), y = sy(v);
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    });
    for (let i = stats.min.length - 1; i >= 0; i--) ctx.lineTo(sx(xvals[i] ?? i), sy(stats.min[i]));
    ctx.closePath();
    ctx.fill();
  }
  rows.forEach((row, i) => {
    ctx.strokeStyle = colorFor(row, i);
    ctx.globalAlpha = .18;
    ctx.lineWidth = 1;
    line(ctx, row.values, xvals, sx, sy);
  });
  ctx.globalAlpha = 1;
  if (stats.mean.length) {
    ctx.strokeStyle = "#0f766e";
    ctx.lineWidth = 2.2;
    line(ctx, stats.mean, xvals, sx, sy);
  }
  $("#legend").innerHTML = `<span class="legend-item"><span class="sw" style="background:#0f766e"></span>mean</span><span class="legend-item"><span class="sw" style="background:rgba(13,148,136,.2)"></span>min-max</span><span>${fmtInt(rows.length)} displayed / ${fmtInt(view.rows.length)} records</span>`;
}

function drawHeatmap(ctx, w, h, view) {
  const rows = view.rows.slice(0, Math.min(state.sampleLimit, 260));
  const box = plotBox(w, h);
  drawAxes(ctx, box, "features", "samples");
  const nRows = rows.length;
  const nCols = Math.min(view.maxFeatures, 360);
  const stride = Math.max(1, Math.floor(view.maxFeatures / nCols));
  const vals = rows.flatMap((r) => r.values.filter(Number.isFinite));
  const lo = percentile(vals, .02), hi = percentile(vals, .98);
  for (let r = 0; r < nRows; r++) {
    for (let c = 0; c < nCols; c++) {
      const v = rows[r].values[c * stride];
      ctx.fillStyle = heatColor((v - lo) / (hi - lo || 1));
      ctx.fillRect(box.x + c * box.w / nCols, box.y + r * box.h / nRows, Math.ceil(box.w / nCols), Math.ceil(box.h / nRows));
    }
  }
  $("#legend").innerHTML = `<span class="legend-item"><span class="sw" style="background:#4f46e5"></span>low ${fmtNum(lo)}</span><span class="legend-item"><span class="sw" style="background:#d97706"></span>high ${fmtNum(hi)}</span><span>${fmtInt(nRows)} samples x ${fmtInt(nCols)} displayed bins</span>`;
}

function drawScatter(ctx, w, h, view) {
  const selected = view.rows.slice(0, state.sampleLimit).map((row) => {
    const mean = avg(row.values);
    const endpointChange = row.values.length > 1 ? row.values[row.values.length - 1] - row.values[0] : 0;
    return { ...row, px: mean, py: endpointChange };
  });
  const rows = selected.filter((row) => Number.isFinite(row.px) && Number.isFinite(row.py));
  renderScatterData(view, rows, selected.length - rows.length);
  if (!rows.length) {
    drawEmpty(ctx, w, h);
    return;
  }
  const box = plotBox(w, h);
  const xmin = Math.min(...rows.map((r) => r.px)), xmax = Math.max(...rows.map((r) => r.px));
  const ymin = Math.min(...rows.map((r) => r.py)), ymax = Math.max(...rows.map((r) => r.py));
  const sx = (x) => box.x + ((x - xmin) / (xmax - xmin || 1)) * box.w;
  const sy = (y) => box.y + box.h - ((y - ymin) / (ymax - ymin || 1)) * box.h;
  drawAxes(ctx, box, "mean signal", "last minus first signal");
  rows.forEach((row, i) => {
    ctx.fillStyle = colorFor(row, i);
    ctx.globalAlpha = .82;
    ctx.beginPath();
    ctx.arc(sx(row.px), sy(row.py), 3.5, 0, Math.PI * 2);
    ctx.fill();
  });
  ctx.globalAlpha = 1;
  $("#legend").innerHTML = state.colorBy === "index"
    ? "Colors cycle through record order; repeated colors do not indicate a shared group."
    : legendFor(rows);
}

function renderScatterData(view, rows, omitted = 0) {
  const scope = `Showing ${fmtInt(rows.length)} of ${fmtInt(view.rows.length)} decoded records with finite signal values, from the first ${fmtInt(Math.min(state.sampleLimit, view.rows.length))} records in load order.`;
  const ranges = rows.length
    ? ` Mean signal ranges from ${fmtNum(Math.min(...rows.map((row) => row.px)), 5)} to ${fmtNum(Math.max(...rows.map((row) => row.px)), 5)}; last minus first ranges from ${fmtNum(Math.min(...rows.map((row) => row.py)), 5)} to ${fmtNum(Math.max(...rows.map((row) => row.py)), 5)} (ranges rounded to five significant digits).`
    : " No scatter points are available.";
  const color = state.colorBy === "target" ? `Color uses ${view.targetKey || "the selected target"}; missing target values are labeled none.`
    : state.colorBy === "partition" ? "Color uses the partition; missing partitions are labeled none."
      : "Colors cycle through record order and can repeat.";
  $("#scatterSummary").textContent = `${scope}${ranges}${omitted ? ` ${fmtInt(omitted)} records omitted because their calculated coordinates are not finite.` : ""} ${color}`;
  $("#scatterValues").innerHTML = rows.map((row) => {
    const signal = row.record.signals?.[view.signal] ? view.signal : Object.keys(row.record.signals || {})[0] || "unknown";
    return `<tr><th scope="row">${fmtInt(row.index + 1)}</th><td>${esc(row.file)}</td><td>${esc(signal)}</td><td>${fmtInt(row.values.length)}</td><td>${esc(fmtValue(row.px))}</td><td>${esc(fmtValue(row.py))}</td><td>${esc(row.partition || "none")}</td><td>${esc(row.target == null ? "none" : `${row.targetKey}: ${fmtValue(row.target)}`)}</td></tr>`;
  }).join("");
}

function drawTargets(ctx, w, h, view) {
  const rows = view.rows.filter((r) => r.target != null);
  // Spectrum alignment may cover only part of IO's y values (e.g. one source
  // without sample ids and a different row count); never plot that subset.
  const samples = rows.length && rows.length >= view.targetPreviewValues.length
    ? rows.map((r) => ({ key: r.targetKey, value: r.target, aligned: true }))
    : view.targetPreviewValues.map((item) => ({ key: item.key, value: item.value, aligned: false }));
  const box = plotBox(w, h);
  if (!samples.length) {
    drawAxes(ctx, box, view.targetKey || "target", "count");
    ctx.fillStyle = "#64748b";
    ctx.font = "500 13px Inter, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText("No y values detected for the selected target.", box.x + box.w / 2, box.y + box.h / 2);
    $("#legend").innerHTML = "No target source detected by nirs4all-io.";
    return;
  }
  const numeric = samples.map((r) => Number(r.value)).filter(Number.isFinite);
  const label = view.targetKey || samples.find((r) => r.key)?.key || "y";
  const aligned = samples.some((sample) => sample.aligned);
  const scope = aligned ? "aligned with spectra" : "detected in y source";
  drawAxes(ctx, box, label, "count");
  if (numeric.length >= Math.max(3, samples.length * .7)) {
    const bins = Math.max(3, Math.min(18, Math.ceil(Math.sqrt(numeric.length) * 1.6)));
    const lo = Math.min(...numeric), hi = Math.max(...numeric);
    const counts = Array.from({ length: bins }, () => 0);
    numeric.forEach((v) => {
      const idx = Math.min(bins - 1, Math.max(0, Math.floor(((v - lo) / (hi - lo || 1)) * bins)));
      counts[idx]++;
    });
    const max = Math.max(...counts, 1);
    ctx.strokeStyle = "#e2e8f0";
    ctx.fillStyle = "#64748b";
    ctx.font = "11px JetBrains Mono, monospace";
    ctx.textAlign = "right";
    for (let t = 0; t <= max; t += Math.max(1, Math.ceil(max / 4))) {
      const y = box.y + box.h - (t / max) * box.h;
      ctx.globalAlpha = t === 0 ? 1 : .75;
      ctx.beginPath();
      ctx.moveTo(box.x, y);
      ctx.lineTo(box.x + box.w, y);
      ctx.stroke();
      if (t > 0) ctx.fillText(String(t), box.x - 8, y + 4);
    }
    ctx.globalAlpha = 1;
    counts.forEach((count, i) => {
      const x = box.x + i * box.w / bins;
      const bh = (count / max) * box.h;
      ctx.fillStyle = "#0d9488";
      ctx.fillRect(x + 3, box.y + box.h - bh, Math.max(2, box.w / bins - 6), bh);
      if (count > 0) {
        ctx.fillStyle = "#0f172a";
        ctx.font = "11px JetBrains Mono, monospace";
        ctx.textAlign = "center";
        ctx.fillText(String(count), x + box.w / bins / 2, box.y + box.h - bh - 5);
      }
    });
    ctx.fillStyle = "#64748b";
    ctx.font = "11px JetBrains Mono, monospace";
    ctx.textAlign = "left";
    ctx.fillText(fmtNum(lo, 4), box.x, box.y + box.h + 18);
    ctx.textAlign = "center";
    ctx.fillText(fmtNum((lo + hi) / 2, 4), box.x + box.w / 2, box.y + box.h + 18);
    ctx.textAlign = "right";
    ctx.fillText(fmtNum(hi, 4), box.x + box.w, box.y + box.h + 18);
    const mean = avg(numeric);
    $("#legend").innerHTML = `<span class="legend-item"><span class="sw" style="background:#0d9488"></span>${esc(label)}</span><span>${fmtInt(numeric.length)} values</span><span>${esc(scope)}</span><span>min ${fmtNum(lo, 4)}</span><span>mean ${fmtNum(mean, 4)}</span><span>max ${fmtNum(hi, 4)}</span>`;
  } else {
    const counts = new Map();
    samples.forEach((r) => counts.set(String(r.value), (counts.get(String(r.value)) || 0) + 1));
    const entries = [...counts.entries()].slice(0, 20);
    const max = Math.max(...entries.map((e) => e[1]), 1);
    entries.forEach(([name, count], i) => {
      const y = box.y + i * (box.h / entries.length);
      const bw = (count / max) * box.w;
      ctx.fillStyle = PALETTE[i % PALETTE.length];
      ctx.fillRect(box.x, y + 3, bw, Math.max(3, box.h / entries.length - 6));
      ctx.fillStyle = "#0f172a";
      ctx.font = "11px JetBrains Mono, monospace";
      ctx.textAlign = "left";
      ctx.fillText(name.slice(0, 22), box.x + 6, y + 16);
    });
    const displayedCounts = entries.map(([name, count]) => `<span>${esc(name)}: ${fmtInt(count)}</span>`).join("");
    $("#legend").innerHTML = `<span>${fmtInt(samples.length)} categorical y values from ${esc(label)}</span><span>${esc(scope)}</span>${displayedCounts}`;
  }
}

function line(ctx, values, xvals, sx, sy) {
  ctx.beginPath();
  let started = false;
  values.forEach((v, i) => {
    const x = sx(xvals[i] ?? i), y = sy(v);
    if (!Number.isFinite(x) || !Number.isFinite(y)) {
      started = false;
      return;
    }
    if (!started) {
      ctx.moveTo(x, y);
      started = true;
    } else {
      ctx.lineTo(x, y);
    }
  });
  ctx.stroke();
}

function rowValueExtent(rows) {
  let lo = Infinity;
  let hi = -Infinity;
  for (const row of rows) {
    for (const value of row.values) {
      if (!Number.isFinite(value)) continue;
      if (value < lo) lo = value;
      if (value > hi) hi = value;
    }
  }
  return Number.isFinite(lo) && Number.isFinite(hi) ? [lo, hi] : [0, 1];
}

function valueExtent(values) {
  let lo = Infinity;
  let hi = -Infinity;
  for (const value of values) {
    if (!Number.isFinite(value)) continue;
    if (value < lo) lo = value;
    if (value > hi) hi = value;
  }
  return Number.isFinite(lo) && Number.isFinite(hi) ? [lo, hi] : [0, 1];
}

function columnStats(rows) {
  const n = rows.reduce((m, r) => Math.max(m, r.length), 0);
  const mean = [], min = [], max = [];
  for (let c = 0; c < n; c++) {
    const vals = rows.map((r) => r[c]).filter(Number.isFinite);
    if (!vals.length) continue;
    mean[c] = avg(vals);
    min[c] = Math.min(...vals);
    max[c] = Math.max(...vals);
  }
  return { mean, min, max };
}

function colorFor(row, i) {
  if (state.colorBy === "partition") return colorToken(row.partition || "none");
  if (state.colorBy === "index") return PALETTE[i % PALETTE.length];
  return colorToken(fmtValue(row.target ?? "none"));
}

function colorToken(token) {
  let h = 0;
  for (let i = 0; i < token.length; i++) h = (h * 31 + token.charCodeAt(i)) >>> 0;
  return PALETTE[h % PALETTE.length];
}

function legendFor(rows) {
  const tokens = [...new Set(rows.map((r) => state.colorBy === "partition" ? (r.partition || "none") : fmtValue(r.target ?? "none")))].slice(0, 8);
  return tokens.map((t) => `<span class="legend-item"><span class="sw" style="background:${colorToken(t)}"></span>${esc(t)}</span>`).join("");
}

function heatColor(t) {
  const x = Math.max(0, Math.min(1, t));
  const r = Math.round(79 + x * 138);
  const g = Math.round(70 + x * 49);
  const b = Math.round(229 - x * 210);
  return `rgb(${r},${g},${b})`;
}

function percentile(values, p) {
  if (!values.length) return 0;
  const a = [...values].sort((x, y) => x - y);
  return a[Math.min(a.length - 1, Math.max(0, Math.floor(p * (a.length - 1))))];
}
