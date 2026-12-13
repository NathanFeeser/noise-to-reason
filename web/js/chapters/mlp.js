import { T } from '../glossary.js';
import { html, h, callout, deeper, codeRef, widget, tokenChips, vis, esc, divColor, rgb, lineChart, tldr, recap, aside, formula, src, roadmap } from '../ui.js';
import { post, get, hasModel, latest } from '../api.js';

export default {
  async render(root) {
    root.innerHTML = html`
<div class="kicker">Chapter 4 · Part I</div>
<h1>MLPs & neurons</h1>
<p class="lede">Attention moves information between tokens. The ${T('mlp')} then works on each token by itself, and it holds most of the model's parameters.</p>
${roadmap('mlp')}
${tldr([
  'After attention, every position is passed through the same small network, the MLP, on its own.',
  `It widens the vector from 128 numbers to 352, applies a ${T('nonlinearity')}, and squeezes it back to 128.`,
  `Each of the 352 middle numbers is a ${T('neuron')}. You can inspect every one of ours below.`,
  'About three-quarters of each block\'s parameters live here.',
])}
<div class="prose">
<h2>Expand, gate, compress</h2>
<p>Each block ends with a per-position ${T('ffn')}. It sees one position's ${T('residual')} vector at a time and never looks at other tokens.</p>
<p>Modern models use a design called ${T('swiglu')}. It has three steps:</p>
</div>
<ol class="recipe">
<li><b>Expand, twice.</b> Multiply the 128-number input by two different matrices. Each gives 352 numbers.
  <div class="r-math">$\text{gate} = \operatorname{silu}(x\,W_{\text{gate}}) \qquad \text{value} = x\,W_{\text{up}}$</div>
  <div class="r-note">${T('silu')} is a smooth on/off switch: close to 0 for negative inputs, close to the input itself for positive ones. Try it in the plot below.</div></li>
<li><b>Gate.</b> Multiply the two results number by number. The gate decides how much of each value gets through.
  <div class="r-math">$h = \text{gate} \odot \text{value}$</div>
  <div class="r-note">$\odot$ means "multiply entry by entry". The 352 numbers in $h$ are the neuron ${T('activation', 'activations')}.</div></li>
<li><b>Compress.</b> Multiply by a third matrix to get back to 128 numbers, and add the result to the residual stream.
  <div class="r-math">$\text{MLP}(x) = h\,W_{\text{down}}$</div>
  <div class="r-note">$W_{\text{gate}}$ and $W_{\text{up}}$ are 128 × 352. $W_{\text{down}}$ is 352 × 128.</div></li>
</ol>
${src('llm/model.py', 'SwiGLU.forward', { open: true, note: 'The same three steps: <code>g</code> is the gate, <code>h</code> the gated neurons, <code>out</code> the compressed result.' })}
<div id="w-act"></div>
<div class="prose">
<h2>What is a neuron doing?</h2>
<p>A useful picture: the MLP is a soft <b>key-value memory</b> with 352 entries per layer.</p>
<ul>
<li>Each neuron has a "key": a pattern it looks for in the input. Its activation is large when the input lines up with that pattern.</li>
<li>Each neuron has a "value": a fixed vector it adds to the residual stream, scaled by how strongly it fired.</li>
</ul>
<p>Matching keys fire and write their stored values.</p>
</div>
<p class="lead-in"><b>Look at real neurons.</b> Pick a token and a layer to see all 352 activations. Click a neuron to see what makes it fire across the corpus.</p>
<div id="w-neurons"></div>
<div id="w-atlas"></div>
<div class="try"><span class="box-label">What to look for</span><ul>
<li>Some neurons fire on digits, some on <code>=</code>, some right after a name.</li>
<li>Many fire on several unrelated things. That is normal: see the note below.</li>
</ul></div>
${aside('Caveat', 'Neurons are rarely clean', `<p>Neurons that respond to several unrelated things are called <i>polysemantic</i>. They are a symptom of ${T('superposition')}.</p>
<p>Modern ${T('interp')} no longer reads neurons one at a time. It decomposes activations into sparser "features" with ${T('sae', 'SAEs')} and ${T('transcoder', 'transcoders')}. See <a href="#/frontier">The frontier</a>.</p>`)}
${aside('Detail', 'Where a neuron\'s key and value live in the weights', `<p>Here $x$ is a row vector, so neuron $j$ reads <b>column $j$</b> of $W_{\\text{gate}}$ and $W_{\\text{up}}$. Those columns are its key: the activation is large when the input lines up with them.</p>
<p>When it fires, it adds <b>row $j$</b> of $W_{\\text{down}}$, scaled by its activation, to the residual stream. That row is its value.</p>`)}
<div class="prose">
<h2>Why the nonlinearity is essential</h2>
<p>Without a nonlinearity, two matrix multiplications in a row collapse into a single one. The whole network would be one big linear map, unable to express "if A and B then C".</p>
<p>In SwiGLU, multiplying two projections together is already nonlinear. SiLU adds a smooth on/off switch on top. The multiplication is the <i>gating</i>: one projection can switch the other on or off.</p>
</div>
${aside('Detail', 'SiLU, ReLU and GELU', `<p>${T('silu')} is $\\operatorname{silu}(x) = x\\,\\sigma(x)$, where $\\sigma$ is the ${T('sigmoid')}. It is a smooth cousin of ${T('relu')}. GPT-2 used the similar ${T('gelu')}.</p>
<p>A plain (older) MLP is $\\text{relu}(xW_{\\text{up}})W_{\\text{down}}$. Remove the relu and $W_{\\text{up}}W_{\\text{down}}$ collapses into one matrix.</p>`)}
<div class="prose">
<h2>Where the parameters live</h2>
<table class="t narrow">
<tr><th>part of one block</th><th>matrices</th><th>parameters</th></tr>
<tr><td>attention</td><td>$W_Q, W_K, W_V, W_O$</td><td class="num">≈ 49k</td></tr>
<tr><td>MLP</td><td>$3 \times 128 \times 352$</td><td class="num">≈ 135k</td></tr>
</table>
<p>The MLP is close to three-quarters of the block. Roughly the same ratio holds in large dense models.</p>
</div>
${aside('In production · 2026', 'Mixture of experts: a sparse MLP', `<p>Because the MLP holds most of the parameters, it is the part worth making sparse. An ${T('moe')} layer replaces the single MLP with $N$ smaller "experts" plus a ${T('router')}: a tiny linear layer that scores the experts for each token and sends the token to the top $k$.</p>
${formula({
  say: 'Score every expert for this token. Run only the top k. Add up their outputs, weighted by their scores.',
  tex: html`\text{MoE}(x) = \sum_{i \in \operatorname{TopK}(g)} g_i\, \text{MLP}_i(x), \qquad g = \operatorname{softmax}(x W_r)`,
  where: [
    [html`g`, 'the router\'s score for each of the $N$ experts, for this token'],
    [html`\operatorname{TopK}(g)`, 'the $k$ experts with the highest scores'],
    [html`\text{MLP}_i`, 'expert number $i$: a small MLP like the one above'],
  ],
  note: `Many designs add one always-on ${T('shared_expert')} to this sum.`,
})}
<p>Total parameters (knowledge capacity) grow with $N$, but compute per token grows only with $k$. DeepSeek-V3 has 671B total and 37B active per token; DeepSeek-V4-Pro has 1.6T total and 49B active.</p>
<p>Models must also keep the load balanced so no expert is idle or swamped. DeepSeek-style models do it with a per-expert bias trick instead of an extra loss term ("auxiliary-loss-free" balancing), while others (e.g. Qwen3) add a small balancing loss.</p>
<p>We don't use MoE in our tiny model: at 800k parameters there is nothing to sparsify.</p>`)}
${recap([
  'The MLP processes each position on its own: expand to 352, gate, compress back to 128.',
  'Each of the 352 middle numbers is a neuron: it fires on a pattern and writes a fixed vector.',
  'The nonlinearity is what lets the network compute anything beyond one big matrix multiply.',
  'Most of a block\'s parameters are in the MLP.',
], `you have now seen every part. <a href="#/forward">Trace a forward pass</a> runs them all together, in 3-D.`)}
${src('llm/model.py', 'SwiGLU', { note: 'The whole class, including the three weight matrices.' })}
${deeper([
  ['GLU Variants Improve Transformer', 'https://arxiv.org/abs/2002.05202', 'Shazeer 2020: the SwiGLU paper (one page of results, one famous line of humor)'],
  ['Transformer Feed-Forward Layers Are Key-Value Memories', 'https://arxiv.org/abs/2012.14913', 'Geva et al. 2021'],
  ['3Blue1Brown: How might LLMs store facts', 'https://www.3blue1brown.com/lessons/mlp', 'MLPs as fact storage, visually'],
  ['Mixture of Experts Explained', 'https://huggingface.co/blog/moe', 'Hugging Face'],
  ['DeepSeek-V3 Technical Report', 'https://arxiv.org/abs/2412.19437', 'fine-grained + shared experts, aux-loss-free balancing'],
  ['Towards Monosemanticity', 'https://transformer-circuits.pub/2023/monosemantic-features', 'Anthropic 2023: dictionary learning on MLP neurons'],
])}
`;
    // activation-function plot (no model needed)
    activationWidget(root.querySelector('#w-act'));
    if (!hasModel()) return;

    // ---------------------------------------------------------------- neuron grid for a prompt
    const w = widget('Every neuron, for every token', 'Each square is one of the 352 MLP neurons (orange = positive, blue = negative). Pick a token and a layer; click a neuron to see what it fires on across the corpus.');
    root.querySelector('#w-neurons').append(w.el);
    const inp = h(`<input type="text" value="The sky is blue. 23 + 45 = 68." style="flex:1">`);
    const go = h(`<button class="primary">Run</button>`);
    const top = h(`<div class="row"></div>`); top.append(inp, go);
    const chipsEl = h(`<div style="margin:10px 0"></div>`);
    const layerRow = h(`<div class="row" style="margin-bottom:10px"></div>`);
    const grid = h(`<div class="row" style="align-items:flex-start;gap:20px"></div>`);
    const detail = h(`<div class="side-panel" style="flex:1;min-width:280px"><h5>Click a neuron</h5></div>`);
    w.body.append(top, chipsEl, layerRow, grid);
    let tr = null, pos = 0, layer = 0;
    const ck = latest('pretrain');
    function drawGrid() {
      grid.innerHTML = '';
      const acts = tr.layers[layer].neurons[pos];
      const mx = Math.max(...acts.map(Math.abs)) || 1;
      const cols = 22, cell = 15;
      const cv = document.createElement('canvas');
      const rows = Math.ceil(acts.length / cols), dpr = devicePixelRatio || 1;
      cv.width = cols * cell * dpr; cv.height = rows * cell * dpr; cv.style.width = cols * cell + 'px'; cv.style.height = rows * cell + 'px'; cv.style.cursor = 'pointer';
      const c = cv.getContext('2d'); c.scale(dpr, dpr);
      acts.forEach((a, i) => { c.fillStyle = rgb(divColor(a, mx * 0.6)); c.fillRect((i % cols) * cell + 1, Math.floor(i / cols) * cell + 1, cell - 2, cell - 2); });
      cv.onclick = (e) => { const r = cv.getBoundingClientRect(); const i = Math.floor((e.clientY - r.top) / cell) * cols + Math.floor((e.clientX - r.left) / cell); if (i < acts.length) showNeuron(layer, i, acts[i]); };
      const wrap = h(`<div><div style="font-size:12.5px;color:var(--muted);margin-bottom:6px">layer ${layer + 1}, token “${vis(tr.tokens[pos].text)}”: strongest neuron #${acts.indexOf(Math.max(...acts))}</div></div>`);
      wrap.append(cv); grid.append(wrap, detail);
    }
    async function showNeuron(l, i, a) {
      detail.innerHTML = `<h5>Layer ${l + 1} · neuron ${i}</h5><div class="loading">Scanning ${64 * 96} corpus tokens</div>`;
      const r = await get('/api/neuron', { layer: l, idx: i, ckpt: ck });
      detail.innerHTML = `<h5>Layer ${l + 1} · neuron ${i}${a !== undefined ? ` · here: ${a.toFixed(2)}` : ''}</h5><div style="font-size:12.5px;color:var(--muted);margin-bottom:6px">Top activations in held-out text (focus token highlighted):</div>`;
      for (const t of r.top) {
        const line = t.tokens.map((s, k) => k === t.focus ? `<b style="background:#ff9f43;color:#000;border-radius:3px;padding:0 2px">${esc(s)}</b>` : esc(s)).join('');
        detail.append(h(`<div style="font-family:var(--mono);font-size:12.5px;padding:3px 0;border-bottom:1px solid var(--line);white-space:pre-wrap"><span style="color:var(--accent);display:inline-block;width:44px">${t.act.toFixed(2)}</span>${line}</div>`));
      }
    }
    function drawChips() {
      chipsEl.innerHTML = '';
      chipsEl.append(tokenChips(tr.tokens, { selected: pos, onClick: (i) => { pos = i; drawChips(); drawGrid(); } }));
      layerRow.innerHTML = '';
      tr.layers.forEach((_, l) => { const b = h(`<button class="small ${l === layer ? 'on' : ''}">layer ${l + 1}</button>`); b.onclick = () => { layer = l; drawChips(); drawGrid(); }; layerRow.append(b); });
    }
    async function run() {
      tr = await post('/api/trace', { text: inp.value, ckpt: ck, chat: false });
      pos = Math.min(pos, tr.tokens.length - 1) || tr.tokens.length - 1;
      drawChips(); drawGrid();
    }
    go.onclick = run; inp.addEventListener('change', run);
    await run();

    // ---------------------------------------------------------------- neuron atlas
    const w2 = widget('Neuron atlas', 'For every neuron in a layer: the single corpus token where it fires hardest. Scan for families (digits, names, punctuation). Click to inspect.');
    root.querySelector('#w-atlas').append(w2.el);
    const lr = h(`<div class="row" style="margin-bottom:10px"></div>`), atlas = h(`<div style="display:grid;grid-template-columns:repeat(auto-fill,minmax(92px,1fr));gap:3px;font-family:var(--mono);font-size:11.5px;max-height:320px;overflow:auto"></div>`);
    w2.body.append(lr, atlas);
    async function loadAtlas(l) {
      lr.innerHTML = '';
      for (let k = 0; k < tr.layers.length; k++) { const b = h(`<button class="small ${k === l ? 'on' : ''}">layer ${k + 1}</button>`); b.onclick = () => loadAtlas(k); lr.append(b); }
      atlas.innerHTML = '<div class="loading">Scanning</div>';
      const r = await get('/api/neuron_summary', { layer: l, ckpt: ck });
      atlas.innerHTML = '';
      for (const n of r.neurons) {
        const d = h(`<div style="padding:3px 5px;background:#0d1320;border:1px solid var(--line);border-radius:5px;cursor:pointer" title="max activation ${n.max}"><span style="color:var(--faint)">${n.idx}</span> ${vis(n.token)}</div>`);
        d.onclick = () => {
          layer = l; drawChips(); drawGrid();  // keep the grid and layer buttons in sync with the inspected neuron
          showNeuron(l, n.idx, tr.layers[l].neurons[pos][n.idx]);
          detail.scrollIntoView({ behavior: 'smooth', block: 'center' });
        };
        atlas.append(d);
      }
    }
    loadAtlas(0);
  },
};

export function activationWidget(el) {
    const wa = widget('Nonlinearities', 'ReLU (2010s default), GELU (GPT-2/BERT), SiLU (the gate in SwiGLU, used by most current LLMs; Gemma gates with GELU instead).');
    el.append(wa.el);
    const xs = Array.from({ length: 121 }, (_, i) => -6 + i * 0.1);
    const sig = (x) => 1 / (1 + Math.exp(-x));
    wa.body.append(lineChart({ height: 200, xlabel: 'x', series: [
      { name: 'ReLU', x: xs, y: xs.map(x => Math.max(0, x)), color: '#93a0b6' },
      { name: 'GELU', x: xs, y: xs.map(x => 0.5 * x * (1 + Math.tanh(0.7978845608 * (x + 0.044715 * x ** 3)))), color: '#9b8cff', dash: '5 4' },
      { name: 'SiLU = x·σ(x)', x: xs, y: xs.map(x => x * sig(x)), color: '#5cc8ff', width: 2.5 },
    ], ymin: -1, ymax: 6 }));
}
