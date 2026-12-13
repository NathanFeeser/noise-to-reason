import { T } from '../glossary.js';
import { html, h, callout, deeper, codeRef, widget, heatmap, tokenChips, slider, vis, esc, probBars, rgb, seqColor, onDispose, tldr, recap, aside, formula, src, roadmap } from '../ui.js';
import { post, hasModel, latest } from '../api.js';

export default {
  async render(root) {
    root.innerHTML = html`
<div class="kicker">Chapter 3 · Part I</div>
<h1>Attention</h1>
<p class="lede">Attention is the only place in a transformer where information moves <i>between</i> positions. Everything else processes each token on its own.</p>
${roadmap('attention')}
${tldr([
  `With ${T('attention')}, each token looks back at the earlier tokens and copies in the information it needs.`,
  'It decides where to look by comparing a <b>query</b> ("what am I looking for?") with every earlier token\'s <b>key</b> ("what do I offer?").',
  'The result is a set of weights that sum to 100%. You can see the real weights of our model below.',
  `Word order comes from rotating queries and keys by an angle that depends on position. This is ${T('rope')}.`,
])}
<div class="prose">
<h2>The idea: every token asks a question</h2>
<p>Take the text "<i>Zoe has a pink kite. What color is the kite? The kite is</i>". To predict the next word, the last position needs the word "pink" from far back.</p>
<p>Attention gives every position three vectors:</p>
<ul>
<li>a <b>${T('qkv', 'query')}</b>: what I'm looking for ("a color word attached to <i>kite</i>")</li>
<li>a <b>key</b>: what I offer to others ("I'm a color word")</li>
<li>a <b>value</b>: the information I hand over if someone picks me</li>
</ul>
<p>Each position compares its query with the key of every earlier position (and its own). Good matches get high weight. It then pulls in a weighted mix of their values.</p>
</div>
<p class="lead-in"><b>See it first.</b> These are the real attention weights of the trained model. Rows are the token doing the reading; columns are the token being read.</p>
<div id="w-heat"></div>
<div class="try"><span class="box-label">Try this</span><ul>
<li>Keep the chat prompt and step through the heads (L1·H1, L1·H2, …). Look for one where the last token reads strongly from "pink".</li>
<li>Notice the black upper triangle: no token can read from a later one.</li>
</ul></div>
<div class="prose">
<h2>The recipe, for one head</h2>
<p>One ${T('head')} does four things. Here they are in words, each with its formula. The code below is the same four steps.</p>
</div>
<ol class="recipe">
<li><b>Make queries, keys and values.</b> Multiply each position's ${T('residual')} vector, after ${T('rmsnorm')}, by three learned matrices.
  <div class="r-math">$Q = XW_Q \qquad K = XW_K \qquad V = XW_V$</div>
  <div class="r-note">$X$ holds one row per position (128 numbers each). Each result has one row per position too, but only 32 numbers per row: the head size.</div></li>
<li><b>Score every pair.</b> Take the ${T('dot')} of each query with each key. A big number means "this key matches what I'm looking for".
  <div class="r-math">$\text{scores} = \dfrac{QK^{\top}}{\sqrt{32}}$</div>
  <div class="r-note">A table with one row per query and one column per key. Dividing by $\sqrt{32}$ keeps the numbers from growing with the head size.</div></li>
<li><b>Hide the future, then turn scores into weights.</b> Set every score for a later position to $-\infty$ (the ${T('causal')}). Then apply ${T('softmax')} to each row.
  <div class="r-math">$A = \operatorname{softmax}(\text{scores} + \text{mask})$</div>
  <div class="r-note">Each row of $A$ is now a set of weights that sum to 1: how much this position reads from each earlier one. This is the heatmap above.</div></li>
<li><b>Mix the values.</b> Each position's output is the weighted average of the value vectors.
  <div class="r-math">$\text{out} = AV$</div>
  <div class="r-note">The output is <i>added</i> to the residual stream. Nothing is overwritten.</div></li>
</ol>
${src('llm/model.py', 'Attention.forward', { open: true, from: 'S = k_full.shape[2]', to: 'out = self.wo(y)', note: 'Steps 2–4. <code>scores</code>, <code>mask</code>, <code>att</code> (the weights) and the weighted mix <code>att @ v_full</code>.' })}
<p class="lead-in"><b>Check the arithmetic.</b> Pick a token. Your browser redoes steps 2 and 3 on the model's real query and key vectors, and compares the result with PyTorch.</p>
<div id="w-walk"></div>
${aside('Why', 'Why divide by √32?', `<p>Dot products get larger as vectors get longer. Without the division, one key would often get a huge score, and softmax would put almost all of its weight on that single key.</p>
<p>That state is called <i>saturated</i>: the softmax becomes flat around it, its gradients vanish, and the head stops learning. Dividing by $\\sqrt{d_h}$ (here $\\sqrt{32}$) keeps the scores in a workable range.</p>`)}
<div class="prose">
<h2>Several heads at once</h2>
<p>We run 4 heads in parallel. Different heads can track different relationships: the previous token, a matching noun, the <code>=</code> sign, and so on.</p>
<p>Their outputs are joined together, mixed by one more matrix ($W_O$), and added to the residual stream.</p>
<p>One saving: each head has its own queries, but pairs of heads <i>share</i> keys and values. That is ${T('gqa')}, explained below.</p>
<h2>Where is "position"? Rotary embeddings</h2>
<p>There is a gap in the recipe. A weighted sum doesn't care what order its terms came in. Apart from the mask, attention sees the earlier tokens as an unordered bag.</p>
<p>RoPE fixes this. Before the dot product, it <b>rotates</b> each query and key by an angle that depends on the token's position.</p>
<ul>
<li>Split the 32 numbers of a head into 16 pairs. Treat each pair as a point on a 2-D plane.</li>
<li>Rotate every pair. A token at position 5 is rotated 5 times as far as a token at position 1.</li>
<li>Each pair spins at its own speed. Fast pairs capture fine local order; slow pairs capture coarse, long-range position.</li>
</ul>
</div>
<div id="w-rope"></div>
<div class="prose">
<p><b>The payoff.</b> When you take the dot product of two rotated vectors, only the <i>difference</i> of their angles matters. So the score between two tokens depends on how far apart they are, not on where they sit in the text.</p>
</div>
${formula({
  title: 'RoPE, precisely',
  say: 'Rotate pair number i of a token at position m by the angle m × θᵢ. Then the score between positions m and n depends only on the distance n − m.',
  tex: html`\begin{pmatrix}q'_{2i}\\ q'_{2i+1}\end{pmatrix} = \begin{pmatrix}\cos m\theta_i & -\sin m\theta_i\\ \sin m\theta_i & \cos m\theta_i\end{pmatrix}\begin{pmatrix}q_{2i}\\ q_{2i+1}\end{pmatrix}`,
  where: [
    [html`m`, 'the token\'s position in the text (0, 1, 2, …)'],
    [html`(q_{2i},\, q_{2i+1})`, 'pair number <i>i</i> of the query: two of its 32 numbers'],
    [html`\theta_i = 10000^{-2i/32}`, 'the spin speed of pair <i>i</i>: 1 for the fastest pair, tiny for the slowest'],
    [html`\text{the } 2\times 2 \text{ matrix}`, 'the standard "rotate a 2-D point by this angle" matrix'],
  ],
  note: html`Because rotations compose, $\langle R_m q,\ R_n k\rangle = \langle q,\ R_{n-m}\,k\rangle$: only the distance $n-m$ survives.`,
  code: ['llm/model.py', 'apply_rope'],
})}
<div class="prose">
<h2>Two refinements our model uses</h2>
<h3>Grouped-query attention: share keys and values</h3>
<p>While generating text, the model stores every past token's keys and values in the ${T('kv_cache')}. For long texts that cache, not the weights, dominates memory.</p>
<p>Grouped-query attention lets several query heads share one key/value head. We use 4 query heads and 2 key/value heads, which halves the cache.</p>
<h3>QK-norm: keep the scores in range</h3>
<p>We apply RMSNorm to queries and keys before RoPE. That keeps the dot products in a controlled range (up to the norm's learned gain).</p>
<p>Without it, attention scores can creep upward during a long training run until the softmax saturates and the loss spikes. This is called ${T('qknorm')}.</p>
</div>
${src('llm/model.py', 'Attention.forward', { note: 'The whole method: projections, QK-norm, RoPE, the KV cache, grouped heads, then the four steps above.' })}
${aside('In production · 2026', 'How large models handle attention', `<p><b>Sharing keys and values.</b> Llama 3 70B uses 64 query heads and 8 KV heads. DeepSeek and Kimi go further with ${T('mla')}, compressing keys and values into a small latent vector. OLMo 2/3, Gemma 3/4 and Qwen3 all use QK-norm.</p>
<p><b>Longer contexts.</b> Stretching RoPE's frequencies, as ${T('yarn')} does, is how models extend from 4K to 128K+ ${T('context')}.</p>
<p><b>The cost problem.</b> Attention cost grows with the square of the sequence length, which is the central engineering problem of long context. Current answers, all covered in <a href="#/frontier">The frontier</a>:</p>
<ul>
<li>${T('swa')} interleaved with full layers (Gemma 4, gpt-oss)</li>
<li>${T('hybrid')} with ${T('linear_attn')} such as Gated DeltaNet (a fixed-size memory updated by a gated "delta rule"; Qwen3-Next/3.5, Olmo Hybrid) and its refinement Kimi Delta Attention (Kimi Linear, Kimi K3)</li>
<li>learned ${T('sparse_attn')} (DeepSeek V3.2/V4, GLM-5)</li>
</ul>
<p>On GPUs, exact attention usually runs as ${T('flashattn')} or a similar fused kernel. Our tiny model computes it naively, so we can show you the matrix.</p>`)}
${recap([
  'Attention is how tokens exchange information. Everything else works on one position at a time.',
  'Query · key gives a score; softmax turns each row of scores into weights; the output is a weighted mix of values.',
  'The causal mask stops any token from reading the future.',
  'RoPE rotates queries and keys by position, so scores depend on the distance between tokens.',
], `attention gathers information. The <a href="#/mlp">MLP</a> then processes what was gathered, one position at a time.`)}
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
    await attentionWidgets(root.querySelector('#w-heat'), root.querySelector('#w-walk'));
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

export function ropeWidget(el) {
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

export async function attentionWidgets(elHeat, elWalk) {
    const w = widget('Attention patterns of the trained model', 'Rows are queries (reading), columns are keys (being read). Brighter = more attention. Hover a cell. Try the chat prompt and look for a head that jumps from the last token back to “pink”.');
    elHeat.append(w.el);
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
    elWalk.append(w2.el);
    const walk = walkthrough(w2.body, () => ({ L, H }));
    await run();
}
