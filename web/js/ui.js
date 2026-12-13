// Small UI toolkit: no framework, just functions that return DOM nodes.
import { checkpoints, hasModel, state } from './api.js';

export const html = String.raw;
export const $ = (sel, root = document) => root.querySelector(sel);
export const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];

export function h(markup) {
  const t = document.createElement('template');
  t.innerHTML = markup.trim();
  return t.content.childElementCount === 1 ? t.content.firstElementChild : t.content;
}
export const esc = (s) => String(s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
/** Make whitespace visible inside a token. */
export const vis = (s) => esc(s).replace(/ /g, '·').replace(/\n/g, '↵');

export function renderMath(el) {
  if (window.renderMathInElement) {
    window.renderMathInElement(el, {
      delimiters: [{ left: '$$', right: '$$', display: true }, { left: '$', right: '$', display: false }],
      throwOnError: false, ignoredClasses: ['nomath'],
    });
  } else setTimeout(() => renderMath(el), 100);
}

export function widget(title, sub = '') {
  const el = h(`<div class="widget"><div class="w-title">${title}</div>${sub ? `<div class="w-sub">${sub}</div>` : ''}<div class="w-body"></div></div>`);
  return { el, body: el.querySelector('.w-body') };
}

export function slider({ label, min, max, step = 1, value, fmt = (v) => v, onInput }) {
  const el = h(`<label class="ctl">${label}<input type="range" min="${min}" max="${max}" step="${step}" value="${value}"><output>${fmt(value)}</output></label>`);
  const inp = el.querySelector('input'), out = el.querySelector('output');
  inp.addEventListener('input', () => { out.textContent = fmt(+inp.value); onInput?.(+inp.value); });
  el.set = (v) => { inp.value = v; out.textContent = fmt(+v); };
  el.get = () => +inp.value;
  return el;
}

export function select(options, value, onChange) {
  const el = h(`<select>${options.map(o => `<option value="${esc(o.value)}" ${o.value === value ? 'selected' : ''}>${esc(o.label)}</option>`).join('')}</select>`);
  el.addEventListener('change', () => onChange?.(el.value));
  return el;
}

const STAGE_NAME = { pretrain: 'pretrain', sft: 'SFT', rl: 'RL' };
export const ckptLabel = (c) => `${STAGE_NAME[c.stage]} · step ${c.step}`;

/** A row of checkpoint buttons: "time travel" through training. */
export function ckptTimeline({ stages = null, value = null, onChange }) {
  const cks = checkpoints().filter(c => !stages || stages.includes(c.stage));
  const el = h(`<div class="timeline"></div>`);
  let cur = value || (cks.length ? cks[cks.length - 1].id : null);
  for (const c of cks) {
    const b = h(`<button class="small pill-btn" title="${c.id}"><span class="pill stage-${c.stage}" style="border:0;padding:0">${STAGE_NAME[c.stage]}</span> ${c.step}</button>`);
    if (c.id === cur) b.classList.add('on');
    b.onclick = () => { cur = c.id; el.querySelectorAll('button').forEach(x => x.classList.remove('on')); b.classList.add('on'); onChange?.(c.id, c); };
    el.append(b);
  }
  el.value = () => cur;
  return el;
}

export function needModel() {
  return h(`<div class="empty">No trained model yet. Open the <a href="#/lab">Training Lab</a> and press <b>Train</b> (about 6 minutes on a laptop),
  or run <code>python -m llm.pipeline</code> in a terminal, then reload.</div>`);
}
export const guardModel = (el) => { if (!hasModel()) { el.append(needModel()); return false; } return true; };

export function callout(kind, label, body) {
  return `<div class="callout ${kind}"><span class="callout-label">${label}</span>${body}</div>`;
}
export function deeper(items, title = 'Go deeper') {
  return `<div class="deeper"><h4>${title}</h4><ul>${items.map(([t, url, note]) =>
    `<li><a href="${url}" target="_blank" rel="noopener">${t}</a>${note ? ` <span class="src">— ${note}</span>` : ''}</li>`).join('')}</ul></div>`;
}
export const codeRef = (s) => `<div class="code-ref">${s}</div>`;

// ------------------------------------------------------------------ colors
export function divColor(v, s = 1) {
  // diverging: blue (neg) -> near-black (0) -> orange (pos)
  const t = Math.max(-1, Math.min(1, v / s));
  const a = Math.abs(t);
  const base = [18, 24, 38];
  const tgt = t >= 0 ? [255, 159, 67] : [74, 168, 255];
  return base.map((b, i) => Math.round(b + (tgt[i] - b) * Math.pow(a, 0.75)));
}
export const rgb = (c) => `rgb(${c[0]},${c[1]},${c[2]})`;
export function seqColor(t) {
  // dark -> cyan -> white
  t = Math.max(0, Math.min(1, t));
  const stops = [[12, 18, 32], [30, 90, 160], [92, 200, 255], [240, 250, 255]];
  const x = t * (stops.length - 1), i = Math.min(stops.length - 2, Math.floor(x)), f = x - i;
  return stops[i].map((a, k) => Math.round(a + (stops[i + 1][k] - a) * f));
}
export function tokColor(id) {
  const hue = (id * 137.508) % 360;
  return `hsl(${hue} 55% 72%)`;
}

export function tokenChips(tokens, { onClick, selected = -1, sub = false, colorFn } = {}) {
  const el = h(`<div class="toks"></div>`);
  tokens.forEach((t, i) => {
    const special = t.text.startsWith('<|');
    const c = h(`<span class="tok ${special ? 'special' : ''} ${i === selected ? 'sel' : ''}" title="id ${t.id}">${vis(t.text)}${sub ? `<sub>${t.id}</sub>` : ''}</span>`);
    if (!special) { c.style.background = colorFn ? colorFn(t, i) : tokColor(t.id); c.style.color = '#0b0f17'; }
    if (onClick) { c.style.cursor = 'pointer'; c.onclick = () => onClick(i, t); }
    el.append(c);
  });
  return el;
}

export function probBars(cands, { pKey = 'p', max = null, n = 10, label = (c) => vis(c.text), classFn } = {}) {
  const el = h(`<div class="bars"></div>`);
  const top = cands.slice(0, n);
  const m = max ?? Math.max(...top.map(c => c[pKey]), 1e-9);
  for (const c of top) {
    const row = h(`<div class="bar ${classFn ? classFn(c) : ''}"><div class="lbl">${label(c)}</div><div class="track"><div class="fill" style="width:${(100 * c[pKey] / m).toFixed(1)}%"></div></div><div class="val">${(100 * c[pKey]).toFixed(1)}%</div></div>`);
    el.append(row);
  }
  return el;
}

// ------------------------------------------------------------------ heatmap
export function heatmap(matrix, { labels = null, cell = 22, color = (v) => rgb(seqColor(v)), onHover } = {}) {
  const n = matrix.length, m = matrix[0].length;
  const pad = labels ? 64 : 0;
  const cv = document.createElement('canvas');
  const dpr = window.devicePixelRatio || 1;
  const W = pad + m * cell, H = pad + n * cell;
  cv.width = W * dpr; cv.height = H * dpr; cv.style.width = W + 'px'; cv.style.height = H + 'px';
  const ctx = cv.getContext('2d'); ctx.scale(dpr, dpr);
  ctx.font = '11px ui-monospace, Menlo, monospace';
  for (let i = 0; i < n; i++) for (let j = 0; j < m; j++) {
    ctx.fillStyle = color(matrix[i][j], i, j);
    ctx.fillRect(pad + j * cell + 0.5, pad + i * cell + 0.5, cell - 1, cell - 1);
  }
  if (labels) {
    ctx.fillStyle = '#93a0b6'; ctx.textAlign = 'right'; ctx.textBaseline = 'middle';
    labels.forEach((l, i) => ctx.fillText(l.replace(/ /g, '·').slice(0, 8), pad - 6, pad + i * cell + cell / 2));
    ctx.save(); ctx.textAlign = 'left';
    labels.forEach((l, j) => { ctx.save(); ctx.translate(pad + j * cell + cell / 2, pad - 6); ctx.rotate(-Math.PI / 3); ctx.fillText(l.replace(/ /g, '·').slice(0, 8), 0, 0); ctx.restore(); });
    ctx.restore();
  }
  if (onHover) {
    cv.addEventListener('mousemove', (e) => {
      const r = cv.getBoundingClientRect();
      const j = Math.floor((e.clientX - r.left - pad) / cell), i = Math.floor((e.clientY - r.top - pad) / cell);
      if (i >= 0 && j >= 0 && i < n && j < m) onHover(i, j, matrix[i][j]);
    });
  }
  const wrap = h(`<div class="heat"></div>`); wrap.append(cv);
  return wrap;
}

// ------------------------------------------------------------------ line chart (SVG)
/** "Nice" tick values between a and b: steps of 1, 2 or 5 × 10ⁿ (integer-only when asked). */
export function niceTicks(a, b, n = 5, integer = false) {
  if (!(b > a)) return [a];
  let step = (b - a) / Math.max(1, n);
  const mag = 10 ** Math.floor(Math.log10(step));
  const r = step / mag;
  step = (r <= 1 ? 1 : r <= 2 ? 2 : r <= 5 ? 5 : 10) * mag;
  if (integer) step = Math.max(1, Math.round(step));
  const out = [];
  for (let v = Math.ceil(a / step - 1e-9) * step; v <= b + step * 1e-9; v += step) out.push(Math.abs(v) < step * 1e-9 ? 0 : v);
  return out;
}

/** Format a tick value with just enough precision for its step. */
function tickFmt(v, step) {
  if (v === 0) return '0';
  const a = Math.abs(v);
  if (a >= 1e6 && step >= 1e5) return +(v / 1e6).toFixed(step >= 1e6 ? 0 : 1) + 'M';
  if (a >= 1000 && step >= 100) return +(v / 1000).toFixed(step >= 1000 ? 0 : 1) + 'k';
  const dec = Math.max(0, Math.min(6, -Math.floor(Math.log10(step) + 1e-9)));
  return v.toFixed(dec);
}

/**
 * SVG line chart, drawn at its container's real width (re-drawn on resize, so text and dots never stretch).
 * series: [{x, y, color, name?, width?, dash?, dots?, opacity?}]
 * vlines: [{x, label?, color?}]   hlines: [{y, label?, color?, dash?}]   points: [{x, y, r?, color?}]
 * xinteger / yinteger: force integer ticks (default: automatic when all values are integers).
 */
export function lineChart({ series, height = 240, xlabel = '', ylabel = '', logx = false, logy = false, ymin = null, ymax = null, xmin = null, xmax = null,
  vlines = [], hlines = [], points = [], xinteger = null, yinteger = null }) {
  const H = height, L = 54, R = 14, Tp = 12, B = 36;
  const xs = series.flatMap(s => s.x).filter(v => Number.isFinite(v));
  const ys = series.flatMap(s => s.y).filter(v => Number.isFinite(v)).concat(hlines.map(l => l.y));
  const fx = logx ? (v) => Math.log10(Math.max(v, 1e-12)) : (v) => v;
  const fy = logy ? (v) => Math.log10(Math.max(v, 1e-12)) : (v) => v;
  const xi = xinteger ?? xs.every(Number.isInteger), yi = yinteger ?? (ymin === null && ymax === null && ys.every(Number.isInteger));
  let ry0 = ymin ?? Math.min(...ys), ry1 = ymax ?? Math.max(...ys);
  if (ry0 === ry1) { ry0 -= 1; ry1 += 1; }
  const rx0 = xmin ?? Math.min(...xs), rx1 = xmax ?? Math.max(...xs);
  const x0 = fx(rx0), x1 = fx(rx1), y0 = fy(ry0), y1 = fy(ry1);
  // tick values in data units
  const logTicks = (a, b) => { const out = []; for (let e = Math.ceil(Math.log10(a) - 1e-9); e <= Math.log10(b) + 1e-9; e++) out.push(10 ** e); return out; };
  const stepOf = (t) => t.length > 1 ? Math.min(...t.slice(1).map((v, i) => Math.abs(v - t[i]))) : Math.abs(t[0]) || 1;
  const yt = logy && ry1 / Math.max(ry0, 1e-12) >= 10 ? logTicks(Math.max(ry0, 1e-12), ry1) : niceTicks(ry0, ry1, Math.max(3, Math.round((H - 48) / 40)), yi);
  const ys_ = stepOf(yt);
  let xt = [], xs_ = 1;
  const fmtX = (v) => logx ? (v >= 1 ? tickFmt(v, v) : String(+v.toPrecision(2))) : tickFmt(v, xs_);
  const fmtY = (v) => logy ? (v >= 1 ? tickFmt(v, v) : String(+v.toPrecision(2))) : tickFmt(v, ys_);
  const wrap = h(`<div class="chart-wrap"></div>`);
  const legendItems = series.filter(s => s.name).map(s => `<span><i style="background:${s.color};${s.dash ? 'height:0;border-top:2px dashed ' + s.color + ';background:none' : ''}"></i>${s.name}</span>`)
    .concat(hlines.filter(l => l.label).map(l => `<span><i style="height:0;border-top:2px dashed ${l.color || '#94a3b8'};background:none"></i>${l.label}</span>`));
  const legend = legendItems.length ? h(`<div class="chart-legend">${legendItems.join('')}</div>`) : null;
  const holder = h(`<div></div>`);
  if (legend) wrap.append(legend);
  wrap.append(holder);
  let lastW = 0;
  const draw = (W) => {
    W = Math.max(240, Math.round(W));
    if (Math.abs(W - lastW) < 2) return;
    lastW = W;
    const sx = (v) => L + (fx(v) - x0) / ((x1 - x0) || 1) * (W - L - R);
    const sy = (v) => Tp + (1 - (fy(v) - y0) / ((y1 - y0) || 1)) * (H - Tp - B);
    xt = logx && rx1 / Math.max(rx0, 1e-12) >= 10 ? logTicks(Math.max(rx0, 1e-12), rx1) : niceTicks(rx0, rx1, Math.max(3, Math.floor((W - L - R) / 80)), xi);
    xs_ = stepOf(xt);
    const inX = (v) => fx(v) >= Math.min(x0, x1) - 1e-9 && fx(v) <= Math.max(x0, x1) + 1e-9;
    let svg = `<svg class="chart" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}">`;
    svg += `<g class="grid">`;
    for (const yv of yt) svg += `<line x1="${L}" x2="${W - R}" y1="${sy(yv)}" y2="${sy(yv)}"/><text x="${L - 6}" y="${sy(yv) + 4}" text-anchor="end">${fmtY(yv)}</text>`;
    // thin out x labels if they would collide
    const maxLabels = Math.max(2, Math.floor((W - L - R) / 56));
    const every = Math.ceil(xt.length / maxLabels);
    xt.forEach((xv, i) => { if (inX(xv) && i % every === 0) svg += `<line x1="${sx(xv)}" x2="${sx(xv)}" y1="${H - B}" y2="${H - B + 4}"/><text x="${sx(xv)}" y="${H - B + 16}" text-anchor="middle">${fmtX(xv)}</text>`; });
    svg += `<line x1="${L}" x2="${W - R}" y1="${H - B}" y2="${H - B}" style="stroke:#2e3d59"/></g>`;
    for (const v of vlines) svg += `<line x1="${sx(v.x)}" x2="${sx(v.x)}" y1="${Tp}" y2="${H - B}" stroke="${v.color || '#5cc8ff'}" stroke-dasharray="4 4" opacity=".7"/>${v.label ? `<text x="${sx(v.x) + 4}" y="${Tp + 12}" style="fill:${v.color || '#5cc8ff'}">${v.label}</text>` : ''}`;
    for (const l of hlines) svg += `<line x1="${L}" x2="${W - R}" y1="${sy(l.y)}" y2="${sy(l.y)}" stroke="${l.color || '#94a3b8'}" stroke-dasharray="${l.dash || '5 4'}" opacity=".85"/>${l.label ? `<text x="${W - R - 4}" y="${sy(l.y) - 5}" text-anchor="end" style="fill:${l.color || '#94a3b8'}">${l.label}</text>` : ''}`;
    for (const s of series) {
      const pts = s.x.map((x, i) => [x, s.y[i]]).filter(p => Number.isFinite(p[1]) && Number.isFinite(p[0]));
      if (!pts.length) continue;
      const d = pts.map((p, i) => `${i ? 'L' : 'M'}${sx(p[0]).toFixed(1)},${sy(p[1]).toFixed(1)}`).join('');
      svg += `<path d="${d}" fill="none" stroke="${s.color}" stroke-width="${s.width || 1.8}" opacity="${s.opacity ?? 1}" ${s.dash ? `stroke-dasharray="${s.dash}"` : ''} stroke-linejoin="round"/>`;
      if (s.dots) for (const p of pts) svg += `<circle cx="${sx(p[0])}" cy="${sy(p[1])}" r="3" fill="${s.color}"/>`;
    }
    for (const p of points) svg += `<circle cx="${sx(p.x)}" cy="${sy(p.y)}" r="${p.r || 5}" fill="${p.color || '#fff'}" stroke="#000" />`;
    svg += `<text x="${(L + W - R) / 2}" y="${H - 4}" text-anchor="middle">${xlabel}</text>`;
    svg += `<text transform="translate(12 ${(Tp + H - B) / 2}) rotate(-90)" text-anchor="middle">${ylabel}</text></svg>`;
    holder.innerHTML = svg;
  };
  draw(760);
  if (typeof ResizeObserver !== 'undefined') {
    let raf = 0;  // redraw on the next frame, never inside the observer callback (avoids resize loops)
    const ro = new ResizeObserver((ents) => { const w = ents[0].contentRect.width; if (w > 0) { cancelAnimationFrame(raf); raf = requestAnimationFrame(() => draw(w)); } });
    ro.observe(wrap);
    onDispose(() => ro.disconnect());
  }
  return wrap;
}

export function smooth(arr, k = 0.9) {
  let m = arr[0], out = [];
  for (const v of arr) { m = k * m + (1 - k) * v; out.push(m); }
  return out;
}

export async function withLoading(el, fn) {
  el.innerHTML = `<div class="loading">Running the model</div>`;
  try { await fn(); } catch (e) { el.innerHTML = `<div class="err">${esc(e.message)}</div>`; console.error(e); }
}

export { state };

// ------------------------------------------------------------------ lifecycle
const disposers = [];
/** Register cleanup (e.g. stop a 3D render loop) for when the reader leaves the chapter. */
export const onDispose = (fn) => disposers.push(fn);
export function disposeAll() { while (disposers.length) { try { disposers.pop()(); } catch (e) { console.error(e); } } }

// ------------------------------------------------------------------ chapter skeleton
// Every chapter has the same shape, so a reader always knows where they are:
//   roadmap (where this piece sits)  →  tldr (what you'll learn)  →  sections  →  recap (what to remember)
// Optional depth goes in aside() so the main thread stays short.

/** "In this chapter": three or four plain-language bullets, shown before any detail. */
export function tldr(items, title = 'In this chapter') {
  return `<div class="tldr"><span class="box-label">${title}</span><ul>${items.map(i => `<li>${i}</li>`).join('')}</ul></div>`;
}
/** "Key ideas" at the end, plus one sentence that hands over to the next chapter. */
export function recap(items, next = '') {
  return `<div class="recap"><span class="box-label">Key ideas to keep</span><ol>${items.map(i => `<li>${i}</li>`).join('')}</ol>${next ? `<p class="recap-next"><b>Next:</b> ${next}</p>` : ''}</div>`;
}
/** A fold-away box for optional depth: production details, variants, derivations. Closed by default. */
export function aside(label, title, body, open = false) {
  return `<details class="aside"${open ? ' open' : ''}><summary><span class="box-label">${label}</span><span class="aside-title">${title}</span></summary><div class="aside-body">${body}</div></details>`;
}

const ROADS = {
  machine: {
    label: 'Inside the model',
    steps: [['tokens', 'text → tokens'], ['embeddings', 'tokens → vectors'], ['attention', 'attention', 'block'], ['mlp', 'MLP', 'block'], ['sampling', 'scores → next token']],
    whole: 'forward', blockNote: 'one block, repeated ×4',
  },
  learning: {
    label: 'How it learns',
    steps: [['loss', 'loss & gradients'], ['trainstep', 'one training step'], ['pretrain', 'pretraining'], ['sft', 'fine-tuning (chat)'], ['preferences', 'preferences'], ['rl', 'RL (rewards)']],
  },
};
/** A "you are here" strip. `active` is a chapter id; 'forward' lights up the whole machine. */
export function roadmap(active) {
  const key = ROADS.machine.steps.some(s => s[0] === active) || active === 'forward' ? 'machine' : 'learning';
  const road = ROADS[key];
  let out = `<nav class="roadmap" aria-label="${road.label}"><span class="road-label">${road.label}</span><div class="road-steps">`;
  let inBlock = false;
  road.steps.forEach(([id, name, grp], i) => {
    if (grp === 'block' && !inBlock) { out += `<span class="road-block" title="${road.blockNote}">`; inBlock = true; }
    if (grp !== 'block' && inBlock) { out += `<i class="road-x">×4</i></span>`; inBlock = false; }
    if (i) out += `<i class="road-arrow">→</i>`;
    const on = id === active || active === road.whole;
    out += `<a href="#/${id}" class="${on ? 'on' : ''}"${id === active ? ' aria-current="step"' : ''}>${name}</a>`;
  });
  return out + `</div></nav>`;
}

// ------------------------------------------------------------------ formulas
/**
 * A formula the reader can actually use. Order matters: the plain-language reading comes first,
 * then the symbols, then a key for every symbol, then the line of code that computes it.
 *   say:   one sentence, no symbols
 *   tex:   KaTeX source (write it with html`...` so backslashes survive)
 *   where: [[symbol tex, meaning], ...]
 *   code:  [path, symbol, {from, to}]  → the real lines from the repository
 */
export function formula({ title = '', say, tex, where = [], code = null, note = '' }) {
  return `<div class="formula">${title ? `<div class="f-title">${title}</div>` : ''}
    <div class="f-say"><span class="box-label">In words</span>${say}</div>
    <div class="f-tex">$$${tex}$$</div>
    ${where.length ? `<div class="f-where"><span class="box-label">Reading the symbols</span><dl>${where.map(([s, m]) => `<div><dt>$${s}$</dt><dd>${m}</dd></div>`).join('')}</dl></div>` : ''}
    ${note ? `<div class="f-note">${note}</div>` : ''}
    ${code ? `<div class="f-code"><span class="box-label">The same thing in code</span>${src(code[0], code[1], { ...(code[2] || {}), bare: true })}</div>` : ''}
  </div>`;
}

// ------------------------------------------------------------------ source code, shown in place
let sourcePromise = null;
export function loadSource() {
  if (!sourcePromise) sourcePromise = fetch('/api/source').then(r => { if (!r.ok) throw new Error(r.statusText); return r.json(); }).catch(e => { sourcePromise = null; throw e; });
  return sourcePromise;
}

const PY_KW = new Set(('def class return if elif else for while in not and or is import from as with try except finally raise yield lambda pass break continue assert del global nonlocal async await').split(' '));
const PY_CONST = new Set(['None', 'True', 'False', 'self']);
const pyCache = new Map();
/** Highlight Python and return one HTML string per line (spans never cross a line break). */
export function pyLines(text) {
  if (pyCache.has(text)) return pyCache.get(text);
  const re = /("""[\s\S]*?"""|'''[\s\S]*?'''|"(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*')|(#[^\n]*)|(@[A-Za-z_][\w.]*)|\b(\d[\d_]*(?:\.\d+)?(?:e[+-]?\d+)?)\b|\b([A-Za-z_]\w*)\b/g;
  const wrap = (cls, s) => s.split('\n').map(part => part ? `<span class="${cls}">${esc(part)}</span>` : '').join('\n');
  let out = '', last = 0, prev = '', m;
  while ((m = re.exec(text))) {
    out += esc(text.slice(last, m.index)); last = re.lastIndex;
    if (m[1]) out += wrap('py-s', m[1]);
    else if (m[2]) out += wrap('py-c', m[2]);
    else if (m[3]) out += wrap('py-d', m[3]);
    else if (m[4]) out += wrap('py-n', m[4]);
    else {
      const w = m[5];
      out += prev === 'def' || prev === 'class' ? wrap('py-f', w) : PY_KW.has(w) ? wrap('py-k', w) : PY_CONST.has(w) ? wrap('py-b', w) : esc(w);
      prev = w; continue;
    }
    prev = '';
  }
  out += esc(text.slice(last));
  const lines = out.split('\n');
  pyCache.set(text, lines);
  return lines;
}

/** Numbered, highlighted lines [a, b] of a file (1-based, inclusive); lines in `mark` are emphasised. */
export function codeBlock(file, a, b, mark = null) {
  const lines = pyLines(file.text);
  const raw = file.text.split('\n').slice(a - 1, b);
  const indent = Math.min(...raw.filter(l => l.trim()).map(l => l.match(/^ */)[0].length));
  let out = '';
  for (let n = a; n <= b; n++) {
    // drop the shared indentation so a method body does not start half-way across the box
    let l = lines[n - 1] ?? '';
    if (indent && raw[n - a].trim()) l = l.replace(new RegExp(`^ {${indent}}`), '');
    out += `<span class="ln${mark && n >= mark[0] && n <= mark[1] ? ' hit' : ''}" data-l="${n}"><i>${n}</i>${l || ' '}</span>`;
  }
  return `<pre class="code nomath"><code>${out}</code></pre>`;
}

/**
 * Show real code from the repository in the page.
 *   src('llm/model.py', 'Attention.forward')                         → the whole method, folded
 *   src('llm/model.py', 'Attention.forward', { from: 'scores =', to: 'softmax', open: true })
 * `from` / `to` are text that appears on the first / last line wanted, so the excerpt follows the code if it moves.
 */
export function src(path, symbol = '', { from = '', to = '', open = false, note = '', bare = false } = {}) {
  const a = (v) => esc(v);
  return `<div class="src-slot" data-path="${a(path)}" data-symbol="${a(symbol)}" data-from="${a(from)}" data-to="${a(to)}" data-note="${a(note)}"${open ? ' data-open="1"' : ''}${bare ? ' data-bare="1"' : ''}><span class="src-wait">${a(path)}${symbol ? ` · ${a(symbol)}` : ''}</span></div>`;
}

export function resolveSource(index, path, symbol, from, to) {
  const file = index.files[path];
  if (!file) throw new Error(`no such file: ${path}`);
  const total = file.text.split('\n').length;
  let [a, b] = symbol ? (file.symbols[symbol] || []) : [1, total];
  if (!a) throw new Error(`no ${symbol} in ${path}`);
  const text = file.text.split('\n');
  if (from) {
    const i = text.findIndex((l, k) => k + 1 >= a && k + 1 <= b && l.includes(from));
    if (i < 0) throw new Error(`"${from}" not found in ${symbol || path}`);
    a = i + 1;
  }
  if (to) {
    const i = text.findIndex((l, k) => k + 1 >= a && k + 1 <= b && l.includes(to));
    if (i < 0) throw new Error(`"${to}" not found in ${symbol || path}`);
    b = i + 1;
  }
  return { file, a, b };
}

/** Replace every src() placeholder under `root` with the code it names. */
export async function hydrateSource(root) {
  const slots = $$('.src-slot', root);
  if (!slots.length) return;
  let index;
  try { index = await loadSource(); }
  catch (e) { slots.forEach(s => { s.innerHTML = `<span class="src-wait">Could not load ${esc(s.dataset.path)} (${esc(e.message)})</span>`; }); return; }
  for (const s of slots) {
    const { path, symbol, from, to, note } = s.dataset;
    try {
      const { file, a, b } = resolveSource(index, path, symbol, from, to);
      const gh = `${index.repo}/blob/${index.branch}/${path}#L${a}-L${b}`;
      const here = `#/code/${path.replace(/^llm\//, '')}:${a}-${b}`;
      const whole = !from && !to;
      const name = symbol ? `<b>${esc(symbol)}</b>${whole ? '' : ' <span class="src-part">(excerpt)</span>'}` : '';
      const head = `<span class="src-file">${esc(path)}</span>${name}<span class="src-lines">lines ${a}–${b}</span>`;
      const foot = `<div class="src-foot"><a href="${here}">Open in the full file</a><a href="${gh}" target="_blank" rel="noopener">View on GitHub ↗</a></div>`;
      const body = codeBlock(file, a, b);
      if (s.dataset.bare) s.outerHTML = `<div class="src bare"><div class="src-head">${head}</div>${body}${foot}</div>`;
      else s.outerHTML = `<details class="src"${s.dataset.open ? ' open' : ''}><summary><span class="box-label">Code</span>${head}${note ? `<span class="src-note">${note}</span>` : ''}</summary>${body}${foot}</details>`;
    } catch (e) {
      console.warn('source reference', path, symbol, e.message);
      s.innerHTML = `<span class="src-wait err">${esc(e.message)}</span>`;
    }
  }
}
