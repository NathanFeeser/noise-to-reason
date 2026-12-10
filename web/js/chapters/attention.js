import { T } from '../glossary.js';
import { html, h, callout, deeper, codeRef, widget, heatmap, tokenChips, slider, vis, esc, probBars, rgb, seqColor, onDispose } from '../ui.js';
import { post, hasModel, latest } from '../api.js';

export default {
  async render(root) {
    root.innerHTML = html`
<div class="kicker">Chapter 3 · Part I</div>
<h1>Attention</h1>
<p class="lede">Attention is the only place in a transformer where information moves <i>between</i> positions.
Everything else processes each token on its own.</p>
<div class="prose">
<h2>The idea: every token asks a question</h2>
<p>To predict what follows "<i>Zoe has a pink kite. What color is the kite? The kite is</i>", the last position needs the word "pink" from far back.
${T('attention')} lets each position build a ${T('qkv', 'query')} vector ("I'm looking for a color word attached to <i>kite</i>"),
compare it against a <i>key</i> vector from every earlier position, and its own ("I'm a color word"), and pull in a weighted mix of their <i>value</i> vectors.</p>
<h2>The math, one head</h2>
<p>Stack the ${T('residual')} vectors of all $T$ positions into a matrix $X \in \mathbb{R}^{T\times d}$ (after ${T('rmsnorm')}). Three learned matrices project them:</p>
<div class="mathbox">$$Q = XW_Q,\quad K = XW_K,\quad V = XW_V \qquad (\text{each } T \times d_h,\ d_h = 32)$$
$$\text{scores} = \frac{QK^{\top}}{\sqrt{d_h}} \;\;(T\times T), \qquad A = \operatorname{softmax}_{\text{row}}\!\big(\text{scores} + M\big), \qquad \text{out} = AV$$</div>
<p>$M$ is the ${T('causal')}: $0$ on and below the diagonal, $-\infty$ above, so position $t$ can only attend to positions $\le t$. After the
${T('softmax')} each row of $A$ is a probability distribution: how much position $t$ reads from each earlier position.
The division by $\sqrt{d_h}$ keeps the dot products from growing with dimension and <i>saturating</i> the softmax, that is, putting almost all of the weight on
a single key, where the softmax becomes flat and its gradients vanish.</p>
<p><b>Multi-head.</b> We run 4 ${T('head', 'heads')} in parallel. Each has its own $W_Q$; pairs of heads share $W_K, W_V$
(${T('gqa')}, explained below). Different heads can track different relationships
(previous token, matching noun, the <code>=</code> sign…). Their outputs are concatenated and mixed by $W_O$, and the result is <i>added</i> to the residual stream.</p>
</div>
<div id="w-heat"></div>
<div id="w-walk"></div>
<div class="prose">
<h2>Where is "position"? Rotary embeddings</h2>
<p>Apart from the causal mask, which gives only a weak, implicit sense of order, attention treats the earlier tokens as an unordered <i>set</i>: a weighted sum
does not care where each term came from. ${T('rope')} fixes this by rotating each query and key before the dot product.
Split the 32 dimensions of a head into 16 pairs. Pair $i$ is treated as a 2-D vector and rotated by angle $m\,\theta_i$, where $m$ is the token's position
and $\theta_i = 10000^{-2i/d_h}$ ranges from fast spins to very slow ones:</p>
<div class="mathbox">$$\begin{pmatrix}q'_{2i}\\ q'_{2i+1}\end{pmatrix} = \begin{pmatrix}\cos m\theta_i & -\sin m\theta_i\\ \sin m\theta_i & \cos m\theta_i\end{pmatrix}\begin{pmatrix}q_{2i}\\ q_{2i+1}\end{pmatrix}
\quad\Rightarrow\quad \langle R_m q,\ R_n k\rangle = \langle q,\ R_{n-m}\,k\rangle$$</div>
<p>Rotations compose, so the score between positions $m$ and $n$ depends only on their <b>distance</b> $n-m$. Fast pairs encode fine local order,
slow pairs encode coarse long-range position. Stretching these frequencies (${T('yarn')}) is how models extend from 4K to 128K+ ${T('context')}.</p>
</div>
<div id="w-rope"></div>
<div class="prose">
<h2>Two modern refinements in our model</h2>
<h3>Grouped-query attention</h3>
<p>During generation, every past token's keys and values are stored in the ${T('kv_cache')}. For long contexts that cache, not the weights, dominates memory.
Grouped-query attention lets several query heads share one key/value head. We use 4 query heads and 2 KV heads, which halves the cache. Llama 3 70B uses 64 query heads and 8 KV heads.
DeepSeek and Kimi go further with ${T('mla')}, compressing keys and values into a small latent vector.</p>
<h3>QK-norm</h3>
<p>We apply ${T('rmsnorm')} to queries and keys before ${T('rope')}, which keeps the dot products in a controlled range (up to the norm's learned gain). Without it, attention ${T('logit', 'logits')} can creep upward during long
training runs until the softmax saturates and the loss spikes. OLMo 2/3, Gemma 3/4 and Qwen3 all use ${T('qknorm')}.</p>
</div>
${callout('modern', 'In production · 2026', `Attention cost grows with the square of the sequence length, which is the central engineering problem of long context. Current answers, all covered in
<a href="#/frontier">The frontier</a>: ${T('swa')} interleaved with full layers (Gemma 4, gpt-oss); ${T('hybrid')} with ${T('linear_attn')} such as Gated DeltaNet (a fixed-size memory updated by a gated "delta rule"; Qwen3-Next/3.5, Olmo Hybrid) and its refinement Kimi Delta Attention (Kimi Linear, Kimi K3);
and learned ${T('sparse_attn')} (DeepSeek V3.2/V4, GLM-5). On GPUs, exact attention usually runs as ${T('flashattn')} or a similar fused kernel. (Our tiny model computes it naively, so we can show you the matrix.)`)}
${codeRef('llm/model.py: Attention.forward(), apply_rope(), rope_cache()')}
${deeper([
  ['3Blue1Brown: Attention in transformers, visually explained', 'https://www.3blue1brown.com/lessons/attention', 'the best visual intuition for Q, K and V'],
  ["Let's build GPT: from scratch, in code, spelled out", 'https://www.youtube.com/watch?v=kCc8FmEb1nY', 'Karpathy. You write self-attention by hand'],
  ['Attention Is All You Need', 'https://arxiv.org/abs/1706.03762', 'Vaswani et al. 2017, the original transformer'],
  ['The Illustrated Transformer', 'https://jalammar.github.io/illustrated-transformer/', 'Jay Alammar'],
  ['RoFormer: Rotary Position Embedding', 'https://arxiv.org/abs/2104.09864', 'Su et al. 2021'],
  ['A Mathematical Framework for Transformer Circuits', 'https://transformer-circuits.pub/2021/framework/index.html', 'Anthropic 2021: the residual-stream view of attention'],
  ['In-context learning and induction heads', 'https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html', 'the copying circuit behind in-context learning'],
])}
`;
    ropeWidget(root.querySelector('#w-rope'));
    if (!hasModel()) return;

    // ---------------------------------------------------------------- heatmap explorer
    const w = widget('Attention patterns of the trained model', 'Rows are queries (reading), columns are keys (being read). Brighter = more attention. Hover a cell. Try the chat prompt and look for a head that jumps from the last token back to “pink”.');
    root.querySelector('#w-heat').append(w.el);
    const presets = [
      ['Zoe has a pink kite. What color is the kite?', true],
      ['One day, Mia went to the park. Mia had a red ball. She gave the ball to', false],
      ['23 + 45 = 68. 17 + 21 =', false],
    ];
    const inp = h(`<input type="text" value="${esc(presets[0][0])}" style="flex:1">`);
    const chatBox = h(`<label class="ctl"><input type="checkbox" checked> chat format</label>`);
    const go = h(`<button class="primary">Run</button>`);
    const ctl = h(`<div class="row"></div>`); ctl.append(inp, chatBox, go);
    const pres = h(`<div class="row" style="margin-top:8px"></div>`);
    presets.forEach(([p, c]) => { const b = h(`<button class="small">${esc(p.slice(0, 34))}…</button>`); b.onclick = () => { inp.value = p; chatBox.querySelector('input').checked = c; run(); }; pres.append(b); });
    const pick = h(`<div class="row" style="margin:12px 0"></div>`);
    const out = h(`<div class="row" style="align-items:flex-start;gap:24px"></div>`);
    const hov = h(`<div class="side-panel" style="min-width:240px"><h5>Hover a cell</h5></div>`);
    w.body.append(ctl, pres, pick, out);
    let tr = null, L = 0, H = 0;
    function draw() {
      out.innerHTML = '';
      const A = tr.layers[L].attn[H];
      const labels = tr.tokens.map(t => t.text);
      const n = labels.length;
      const cell = Math.max(10, Math.min(24, Math.floor(560 / n)));
      out.append(heatmap(A, { labels, cell, color: (v, i, j) => j > i ? '#0b0f17' : rgb(seqColor(Math.pow(v, 0.6))), onHover: (i, j, v) => {
        hov.innerHTML = `<h5>Layer ${L + 1} · head ${H + 1}</h5><div>query <b>${vis(labels[i])}</b> (pos ${i})<br>reads key <b>${vis(labels[j])}</b> (pos ${j})<br>weight <b>${(100 * v).toFixed(1)}%</b></div>
        <h5 style="margin-top:12px">Where ${vis(labels[i])} looks</h5>`;
        const row = A[i].map((p, k) => ({ text: `${k}:${labels[k]}`, p })).filter((x, k) => k <= i).sort((a, b) => b.p - a.p);
        hov.append(probBars(row, { n: 6 }));
      } }));
      out.append(hov);
    }
    function buttons() {
      pick.innerHTML = '';
      for (let l = 0; l < tr.layers.length; l++) for (let hh = 0; hh < tr.layers[l].attn.length; hh++) {
        const b = h(`<button class="small ${l === L && hh === H ? 'on' : ''}">L${l + 1}·H${hh + 1}</button>`);
        b.onclick = () => { L = l; H = hh; buttons(); draw(); walk.redraw(); };
        pick.append(b);
      }
    }
    async function run() {
      const chat = chatBox.querySelector('input').checked;
      tr = await post('/api/trace', { text: inp.value, chat, ckpt: chat ? latest() : latest('pretrain'), neurons: false });
      buttons(); draw(); walk.update(tr);
    }
    go.onclick = run;
    inp.addEventListener('change', run);

    // ---------------------------------------------------------------- numeric walkthrough
    const w2 = widget('Do the arithmetic yourself', 'Pick a query position. We take the real query and key vectors from the model, compute q·k/√d_h, mask, and softmax right here in your browser, then compare against PyTorch.');
    root.querySelector('#w-walk').append(w2.el);
    const walk = walkthrough(w2.body, () => ({ L, H }));
    await run();
  },
};

function walkthrough(body, getLH) {
  let tr = null, qpos = null;
  const chips = h(`<div></div>`), tbl = h(`<div style="margin-top:12px;overflow-x:auto"></div>`);
  body.append(chips, tbl);
  function draw() {
    const { L, H } = getLH();
    const ly = tr.layers[L];
    const nH = ly.q.length, nKV = ly.k.length, rep = nH / nKV;
    const kvh = Math.floor(H / rep);
    const T = tr.tokens.length;
    if (qpos === null || qpos >= T) qpos = T - 1;
    const q = ly.q[H][qpos], dh = q.length;
    const rows = [];
    for (let j = 0; j < T; j++) {
      const k = ly.k[kvh][j];
      const dot = q.reduce((a, v, i) => a + v * k[i], 0);
      rows.push({ j, dot, s: dot / Math.sqrt(dh), masked: j > qpos });
    }
    const valid = rows.filter(r => !r.masked);
    const mx = Math.max(...valid.map(r => r.s));
    const Z = valid.reduce((a, r) => a + Math.exp(r.s - mx), 0);
    rows.forEach(r => { r.p = r.masked ? 0 : Math.exp(r.s - mx) / Z; r.torch = ly.attn[H][qpos][r.j]; });
    chips.innerHTML = `<div style="font-size:13px;color:var(--muted);margin-bottom:6px">Layer ${L + 1}, query head ${H + 1} (uses shared KV head ${kvh + 1} because of GQA). Click a token to make it the query.</div>`;
    chips.append(tokenChips(tr.tokens, { selected: qpos, onClick: (i) => { qpos = i; draw(); } }));
    const maxErr = Math.max(...rows.map(r => Math.abs(r.p - r.torch)));
    tbl.innerHTML = `<table class="t"><tr><th>key pos</th><th>token</th><th>q·k</th><th>÷√${dh}</th><th>after mask</th><th>softmax (JS)</th><th>PyTorch</th></tr>
      ${rows.map(r => `<tr style="${r.masked ? 'opacity:.35' : ''}"><td class="num">${r.j}</td><td class="mono">${vis(tr.tokens[r.j].text)}</td><td class="num">${r.dot.toFixed(2)}</td><td class="num">${r.s.toFixed(2)}</td><td class="num">${r.masked ? '−∞' : r.s.toFixed(2)}</td>
      <td class="num"><b>${(100 * r.p).toFixed(1)}%</b></td><td class="num">${(100 * r.torch).toFixed(1)}%</td></tr>`).join('')}</table>
      <div style="margin-top:8px;font-size:13px;color:${maxErr < 0.01 ? 'var(--good)' : 'var(--warn)'}">max difference vs. PyTorch: ${(100 * maxErr).toFixed(2)} percentage points ${maxErr < 0.01 ? '✓ (just float rounding)' : ''}</div>`;
  }
  return { update(t) { tr = t; draw(); }, redraw: () => tr && draw() };
}

function ropeWidget(el) {
  const w = widget('RoPE: rotating query/key pairs by position', 'Each clock is one 2-D pair of a 32-dim head. Moving to a later position rotates every pair; fast pairs spin, slow pairs barely move. Drag the slider.');
  el.append(w.el);
  const cv = document.createElement('canvas');
  const W = 740, Hh = 200, dpr = devicePixelRatio || 1;
  cv.width = W * dpr; cv.height = Hh * dpr; cv.style.width = '100%'; cv.style.maxWidth = W + 'px';
  const ctx = cv.getContext('2d'); ctx.scale(dpr, dpr);
  const pairs = [0, 2, 4, 6, 8, 10, 12, 15];
  let m = 3;
  function draw() {
    ctx.clearRect(0, 0, W, Hh);
    pairs.forEach((i, k) => {
      const cx = 50 + k * 92, cy = 92, r = 36;
      const theta = Math.pow(10000, -2 * i / 32);
      ctx.strokeStyle = '#233047'; ctx.lineWidth = 1; ctx.beginPath(); ctx.arc(cx, cy, r, 0, 2 * Math.PI); ctx.stroke();
      for (let p = 0; p < m; p++) {
        const a = p * theta;
        ctx.strokeStyle = `rgba(92,200,255,${0.08 + 0.12 * p / m})`;
        ctx.beginPath(); ctx.moveTo(cx, cy); ctx.lineTo(cx + r * Math.cos(-a), cy + r * Math.sin(-a)); ctx.stroke();
      }
      const a = m * theta;
      ctx.strokeStyle = '#ff9f43'; ctx.lineWidth = 3; ctx.beginPath(); ctx.moveTo(cx, cy); ctx.lineTo(cx + r * Math.cos(-a), cy + r * Math.sin(-a)); ctx.stroke();
      ctx.fillStyle = '#93a0b6'; ctx.font = '11px ui-monospace, Menlo'; ctx.textAlign = 'center';
      ctx.fillText(`pair ${i}`, cx, cy + r + 18);
      ctx.fillText(`θ=${theta < 0.01 ? theta.toExponential(1) : theta.toFixed(3)}`, cx, cy + r + 32);
    });
  }
  w.body.append(slider({ label: 'position m', min: 0, max: 127, value: m, onInput: (v) => { m = v; draw(); } }), cv);
  draw();
}
