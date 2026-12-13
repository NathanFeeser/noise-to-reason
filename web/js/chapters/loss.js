import { T } from '../glossary.js';
import { html, h, callout, deeper, codeRef, widget, slider, lineChart, select, tldr, recap, aside, formula, src, roadmap } from '../ui.js';
import { landscape3d, SURFACES, OPTIMIZERS, STEP_SCALE } from '../viz/landscape3d.js';

export default {
  async render(root) {
    root.innerHTML = html`
<div class="kicker">Chapter 7 · Part II</div>
<h1>Loss & gradient descent</h1>
<p class="lede">Part I took apart a model whose ~800,000 ${T('param', 'parameters')} were already set. Where did those numbers come from?</p>
${roadmap('loss')}
${tldr([
  'Training is a loop: start random, measure how wrong you are, nudge every number to be slightly less wrong, repeat.',
  `"How wrong" is one number called the ${T('loss')}.`,
  `The ${T('gradient')} says, for every parameter, which way to nudge it. ${T('backprop')} computes all 800,000 of them at once.`,
  `An ${T('optimizer')} decides how big each nudge is.`,
])}
<div class="prose">
<h2>1 · Measuring wrongness</h2>
<p>At each position the model gives a probability to every possible next token. We know which token actually came next. So ask: <b>how much probability did the model give to the right answer?</b></p>
<p>The loss is the negative log of that probability. It is called ${T('ce')}.</p>
<table class="t narrow">
<tr><th>probability on the right token</th><th>loss</th><th></th></tr>
<tr><td class="num">100%</td><td class="num">0</td><td>perfect</td></tr>
<tr><td class="num">50%</td><td class="num">0.69</td><td></td></tr>
<tr><td class="num">1%</td><td class="num">4.6</td><td>confident and wrong is expensive</td></tr>
<tr><td class="num">1 in 516</td><td class="num">6.25</td><td>a pure guess over our vocabulary</td></tr>
</table>
</div>
${formula({
  say: 'At every position, take the log of the probability the model gave to the token that really came next. Average over all positions and flip the sign.',
  tex: html`\mathcal{L} = -\frac{1}{N}\sum_{t=1}^{N} \log p_\theta(x_{t+1} \mid x_{\le t})`,
  where: [
    [html`\mathcal{L}`, 'the loss: one number for the whole piece of text. Lower is better'],
    [html`N`, 'how many positions we are averaging over'],
    [html`x_{t+1}`, 'the token that actually came next after position <i>t</i>'],
    [html`x_{\le t}`, 'all the tokens up to and including position <i>t</i>: what the model was allowed to see'],
    [html`p_\theta(\dots)`, 'the probability the model gave that token. $\\theta$ stands for all the model\'s parameters'],
    [html`\log`, `the natural logarithm, so the loss is measured in ${T('nat', 'nats')}`],
  ],
  code: ['llm/model.py', 'GPT.forward', { from: 'per_tok = F.cross_entropy', to: 'loss = per_tok.mean()' }],
})}
<div id="w-ce"></div>
<div class="prose">
<p><b>A number to remember: 6.25.</b> A completely random model spreads its probability evenly over 516 tokens, so its loss is $\ln 516 \approx 6.25$. Our model's loss at step 0 really is ≈6.28. You'll see it in the <a href="#/pretrain">pretraining</a> curves.</p>
<p><b>Perplexity</b> is the same information in friendlier units. ${T('perplexity')} is $e^{\text{loss}}$: "the model is as unsure as if it were choosing evenly among this many tokens."</p>

<h2>2 · Which way is downhill?</h2>
<p>Imagine the loss as a landscape. Every possible setting of the parameters is a location, and the loss is the height there. Training means walking downhill.</p>
<p>The gradient is the direction of steepest <i>uphill</i>. It has one number per parameter: how much the loss would rise if you increased that parameter slightly. ${T('gd')} steps the other way.</p>
</div>
${formula({
  say: 'Move every parameter a small step in the direction that lowers the loss.',
  tex: html`\theta \leftarrow \theta - \eta\, \nabla_\theta \mathcal{L}(\theta)`,
  where: [
    [html`\theta`, 'all the parameters, lined up as one long list of 800,000 numbers'],
    [html`\nabla_\theta \mathcal{L}`, 'the gradient: for each parameter, how fast the loss rises if you increase it'],
    [html`\eta`, `the ${T('lr')}: how big a step to take`],
    [html`\leftarrow`, '"replace the left side with the right side"'],
  ],
})}
<div class="prose">
<p>The learning rate matters a lot. Too small and training crawls. Too large and you overshoot the valley and diverge.</p>
<p>In practice each step uses a random ${T('batch')} of data, not the whole dataset. That is ${T('sgd')}. The noise turns out to help.</p>
</div>
<p class="lead-in"><b>Race four optimizers.</b> This toy landscape has only 2 parameters, so it can be drawn. All four start from the same point.</p>
<div id="w-land"></div>
<div class="try"><span class="box-label">What to watch in the ravine</span><ul>
<li><b>Plain SGD</b> steps in proportion to the slope. It rushes down the steep walls, then crawls along the nearly flat floor.</li>
<li>Raise the learning rate above about 0.23 and SGD zig-zags across the ravine: each step overshoots the far wall. Above about 0.45 it diverges.</li>
<li><b>${T('momentum')}</b> builds up speed along the direction that stays consistent.</li>
<li><b>${T('adam')}</b> rescales each coordinate separately, so the flat direction gets a full-size step too.</li>
<li><b>${T('muon')}</b>-style moves both coordinates by exactly the same amount every step. Because that step never shrinks, it ends up hopping back and forth across the minimum. Real training fixes this by decaying the learning rate (section 4).</li>
</ul></div>
<div class="prose">
<h2>3 · Getting 800,000 slopes at once: backpropagation</h2>
<p>We could measure each slope by nudging one parameter and re-running the model. That would take 800,000 forward passes per step.</p>
<p>Backpropagation gets <i>all</i> of them for about the cost of two forward passes. It works backwards through the calculation:</p>
<ol class="flow-steps">
<li><b>${T('forward')}.</b> Run the model. Every operation remembers its inputs.</li>
<li><b>${T('backward')}.</b> Start at the loss and walk back. Each operation is told "this is how much the loss cares about your output". It multiplies that by its own local slope and passes the result to its inputs.</li>
</ol>
<p>That multiplication of local slopes is the ${T('chain_rule')} from calculus.</p>
</div>
${formula({
  say: 'How much the loss changes when a weight changes = the product of the local slopes along the path from that weight to the loss.',
  tex: html`\frac{\partial \mathcal{L}}{\partial w} = \frac{\partial \mathcal{L}}{\partial y}\cdot\frac{\partial y}{\partial z}\cdot\frac{\partial z}{\partial w}`,
  where: [
    [html`\frac{\partial a}{\partial b}`, '"how much <i>a</i> changes when <i>b</i> changes a little"'],
    [html`w \to z \to y \to \mathcal{L}`, 'a path through the calculation: the weight $w$ feeds $z$, which feeds $y$, which feeds the loss'],
  ],
  note: `PyTorch's ${T('autograd')} does this automatically when you call <code>loss.backward()</code>.`,
})}
<p class="lead-in"><b>Do it by hand.</b> One neuron, $y = \tanh(w_1x_1 + w_2x_2 + b)$, with loss $(y - \text{target})^2$. Press Backward to send the slopes right-to-left.</p>
<div id="w-graph"></div>
<div class="prose">
<h3>The most important gradient in this guide</h3>
<p>For softmax followed by cross-entropy, the chain rule collapses into something very simple.</p>
</div>
${formula({
  say: 'The gradient on each logit is: predicted probability minus the truth (1 for the right token, 0 for every other).',
  tex: html`\frac{\partial \mathcal{L}}{\partial z_i} = p_i - \mathbb{1}[i = \text{target}]`,
  where: [
    [html`z_i`, 'the logit (raw score) of token <i>i</i>'],
    [html`p_i`, 'the probability the model gave token <i>i</i>'],
    [html`\mathbb{1}[i = \text{target}]`, '1 if token <i>i</i> is the right answer, otherwise 0'],
  ],
})}
<div class="prose">
<p>Every wrong token is pushed down in proportion to the probability it stole. The right token is pushed up by $1 - p$.</p>
<p>That one line is the learning signal that flows backward into every attention head and every neuron. You'll see real values in the <a href="#/trainstep">next chapter</a>.</p>

<h2>4 · Modern optimizers</h2>
<p>Plain gradient descent uses the same step size for everything. Modern optimizers adapt the step.</p>
<h3>AdamW: a step size per parameter</h3>
<p>${T('adamw')} keeps two running averages for every parameter:</p>
<ul>
<li>the average recent gradient (this is momentum), and</li>
<li>the average recent <i>squared</i> gradient (how big the gradients usually are).</li>
</ul>
<p>It steps by the first divided by the square root of the second. The effect: every parameter takes a step of roughly the same size, whatever the scale of its gradient. A tiny but consistent gradient gets a full step. A noisy gradient that keeps flipping sign averages out and gets a small one.</p>
</div>
${aside('The math', 'AdamW\'s update rule', `${formula({
  say: 'Update the two running averages. Step by their ratio. Separately, shrink every weight a little.',
  tex: html`m \leftarrow \beta_1 m + (1-\beta_1) g,\quad v \leftarrow \beta_2 v + (1-\beta_2) g^2,\quad \theta \leftarrow \theta - \eta\Big(\tfrac{\hat m}{\sqrt{\hat v}+\epsilon} + \lambda\theta\Big)`,
  where: [
    [html`g`, 'the gradient for this parameter at this step'],
    [html`m`, 'the running average of recent gradients (momentum). $\\beta_1 \\approx 0.9$ sets how fast it forgets'],
    [html`v`, 'the running average of recent squared gradients. $\\beta_2 \\approx 0.95$–$0.999$'],
    [html`\hat m,\ \hat v`, '$m$ and $v$ with a "bias correction" for the first few steps (both start at 0)'],
    [html`\epsilon \approx 10^{-8}`, 'a tiny number that avoids dividing by zero'],
    [html`\lambda`, `the ${T('weight_decay')} strength, applied directly to the weights ("decoupled")`],
  ],
})}`)}
<div class="prose">
<h3>Muon: treat each weight matrix as a whole</h3>
<p>${T('muon')} (2024) looks at a whole weight <i>matrix</i> instead of single numbers. A matrix update usually has a few dominant directions that swamp the rest. Muon evens them out, so every direction of the matrix gets the same step size.</p>
<p>During pretraining our model trains its matrices with Muon and its embeddings and norms with AdamW. That is the same split used by nanochat, Kimi K2 and DeepSeek-V4. (Our fine-tuning and RL stages use AdamW for everything.)</p>
</div>
${src('llm/optim.py', 'Muon.step', { note: 'Momentum, then <code>newton_schulz</code> evens out the directions, then the step.' })}
${aside('The math', 'What "evens out the directions" means', `<p>Take the momentum matrix $M$ and write it with the ${T('svd', 'singular value decomposition (SVD)')}: $M = U\\Sigma V^\\top$.</p>
<ul>
<li>$U$ and $V$ hold the matrix's input and output directions (its "singular directions").</li>
<li>The diagonal matrix $\\Sigma$ holds how strongly $M$ acts along each direction.</li>
</ul>
<p>Muon's update is $UV^\\top$: the same directions, with $\\Sigma$ replaced by all ones. This is the nearest orthogonal matrix to $M$.</p>
<p>Computing an SVD every step would be slow, so Muon approximates $UV^\\top$ with five cheap Newton–Schulz matrix polynomials.</p>
${src('llm/optim.py', 'newton_schulz', { open: true })}`)}
<div class="prose">
<h3>Schedules: the learning rate changes over time</h3>
<ul>
<li><b>${T('warmup')}.</b> Start small and ramp up, while the optimizer's running averages are still noisy.</li>
<li><b>${T('cosine')}.</b> The classic: decay smoothly for the whole run.</li>
<li><b>${T('wsd')}.</b> Now popular: hold flat, decay only at the end. You can fork a decayed checkpoint off the flat phase at any time.</li>
</ul>
</div>
<div id="w-sched"></div>
${src('llm/optim.py', 'wsd_lr', { note: 'Our schedule in nine lines: ramp up, hold at 1.0, decay linearly at the end.' })}
<div class="prose">
<h3>Gradient clipping: a safety belt</h3>
<p>If one unlucky batch produces a huge gradient, a single step can wreck the model. ${T('clip')} rescales the whole gradient whenever its norm exceeds 1.0.</p>
<p>Our pipeline logs the pre-clip norm at every step. You can see it in the <a href="#/lab">Training Lab</a>.</p>
</div>
${recap([
  'Loss = −log(probability given to the right token). 0 is perfect; 6.25 is a random guess for our model.',
  'The gradient points uphill. Training steps the other way, scaled by the learning rate.',
  'Backpropagation computes every parameter\'s slope in one backward sweep, using the chain rule.',
  'For softmax + cross-entropy the gradient on the logits is just "prediction minus truth".',
  'AdamW and Muon adapt the step size; a schedule and clipping keep training stable.',
], `enough theory. <a href="#/trainstep">Trace one training step</a> runs this loop once on the real model.`)}
${src('llm/optim.py', 'make_optimizers', { note: 'The split: matrices go to Muon, everything else (embeddings, norms) to AdamW.' })}
${deeper([
  ['The spelled-out intro to neural networks and backpropagation: building micrograd', 'https://www.youtube.com/watch?v=VMj-3S1tku0', 'Karpathy. Build autograd from scratch in 2.5 hours'],
  ['3Blue1Brown: Backpropagation calculus', 'https://www.3blue1brown.com/lessons/backpropagation-calculus', 'the visual version'],
  ['Why Momentum Really Works', 'https://distill.pub/2017/momentum/', 'Goh 2017: interactive and gorgeous'],
  ['Adam: A Method for Stochastic Optimization', 'https://arxiv.org/abs/1412.6980', 'Kingma & Ba 2014'],
  ['Muon: An optimizer for hidden layers', 'https://kellerjordan.github.io/posts/muon/', 'Keller Jordan 2024'],
  ['Muon is Scalable for LLM Training', 'https://arxiv.org/abs/2502.16982', 'Moonshot AI 2025'],
  ['Understanding Deep Learning, ch. 6–7', 'https://udlbook.github.io/udlbook/', 'Prince 2023, free PDF: fitting models and gradients'],
])}
`;
    // ---------------------------------------------------------------- cross-entropy curve
    const wc = widget('Cross-entropy as a function of confidence', 'Drag p(correct token). Loss explodes as the probability on the right answer approaches 0.');
    root.querySelector('#w-ce').append(wc.el);
    // start exactly at the uniform guess 1/516, spaced geometrically so the steep left end is smooth
    const x0 = 1 / 516, xs = Array.from({ length: 240 }, (_, i) => x0 * Math.pow(1 / x0, i / 239));
    const ceOut = h(`<div></div>`), ceInfo = h(`<div style="font-family:var(--mono);font-size:14px;margin-top:6px"></div>`);
    const drawCE = (p) => {
      ceOut.innerHTML = '';
      ceOut.append(lineChart({ height: 200, xlabel: 'probability given to the correct token', ylabel: 'loss', series: [{ x: xs, y: xs.map(x => -Math.log(x)), color: '#5cc8ff', width: 2.5 }], points: [{ x: p, y: -Math.log(p), color: '#ff9f43' }],
        vlines: [{ x: 1 / 516, label: 'uniform (1/516)', color: '#93a0b6' }], ymin: 0, ymax: 6.5 }));
      ceInfo.innerHTML = `p = ${p.toFixed(3)} → loss = −ln p = <b>${(-Math.log(p)).toFixed(3)}</b> · perplexity = ${(1 / p).toFixed(1)}`;
    };
    wc.body.append(slider({ label: 'p(correct)', min: 0.002, max: 1, step: 0.001, value: 0.25, fmt: v => v.toFixed(3), onInput: drawCE }), ceOut, ceInfo);
    drawCE(0.25);

    // ---------------------------------------------------------------- loss landscape 3D
    optimizerRaceWidget(root.querySelector('#w-land'));

    // ---------------------------------------------------------------- backprop graph
    graphWidget(root.querySelector('#w-graph'));

    // ---------------------------------------------------------------- schedules
    const ws = widget('Learning-rate schedules', 'Multiplier on the peak learning rate over a run. Our pretraining uses WSD (warmup 50 steps, decay over the last 25%).');
    root.querySelector('#w-sched').append(ws.el);
    const N = 2500, st = Array.from({ length: N }, (_, i) => i);
    const wsd = (s) => s < 50 ? (s + 1) / 50 : s < N * 0.75 ? 1 : 1 - 0.95 * (s - N * 0.75) / (N * 0.25);
    const cos = (s) => s < 50 ? (s + 1) / 50 : 0.05 + 0.95 * 0.5 * (1 + Math.cos(Math.PI * (s - 50) / (N - 50)));
    ws.body.append(lineChart({ height: 200, xlabel: 'step', ylabel: 'lr multiplier', series: [
      { name: 'WSD (warmup–stable–decay)', x: st, y: st.map(wsd), color: '#5cc8ff', width: 2.5 },
      { name: 'warmup + cosine', x: st, y: st.map(cos), color: '#9b8cff', dash: '5 4' },
      { name: 'constant', x: st, y: st.map(() => 1), color: '#66738a' },
    ], ymin: 0, ymax: 1.1 }));
  },
};

// A tiny computation graph with live forward values and backward gradients.
function graphWidget(el) {
  const w = widget('Backprop by hand: one neuron', 'Press Backward to send gradients right-to-left through the graph (each edge multiplies by a local derivative). Then press Update to take one gradient-descent step and watch the loss fall.');
  el.append(w.el);
  const S = { x1: 2.0, x2: -1.0, w1: -0.5, w2: 0.8, b: 0.3, target: 0.8, lr: 0.3 };
  let phase = 0; // 0 = forward only, 1..n backward reveal
  const svgWrap = h(`<div style="overflow-x:auto"></div>`), info = h(`<div style="font-family:var(--mono);font-size:13px;margin-top:8px"></div>`);
  const ctl = h(`<div class="row"></div>`);
  const bwd = h(`<button>◀ Backward</button>`), upd = h(`<button class="primary">Update (θ ← θ − η∇)</button>`), rst = h(`<button>Reset</button>`);
  ctl.append(bwd, upd, rst, slider({ label: 'η', min: 0.05, max: 1.5, step: 0.05, value: S.lr, fmt: v => v.toFixed(2), onInput: v => { S.lr = v; } }));
  w.body.append(ctl, svgWrap, info);
  const hist = [];
  function compute() {
    const a1 = S.w1 * S.x1, a2 = S.w2 * S.x2, z = a1 + a2 + S.b, y = Math.tanh(z), d = y - S.target, L = d * d;
    const gL = 1, gd = 2 * d, gy = gd, gz = gy * (1 - y * y), ga1 = gz, ga2 = gz, gb = gz, gw1 = ga1 * S.x1, gw2 = ga2 * S.x2;
    return { a1, a2, z, y, d, L, g: { L: gL, d: gd, y: gy, z: gz, a1: ga1, a2: ga2, b: gb, w1: gw1, w2: gw2, x1: ga1 * S.w1, x2: ga2 * S.w2 } };
  }
  const nodes = [
    // id, label, x, y, valueKey, backward order (when its grad appears)
    ['x1', 'x₁', 40, 40, 6], ['w1', 'w₁', 40, 110, 6], ['x2', 'x₂', 40, 190, 6], ['w2', 'w₂', 40, 260, 6], ['b', 'b', 260, 300, 5],
    ['a1', '×', 200, 75, 5], ['a2', '×', 200, 225, 5], ['z', '+', 340, 150, 4], ['y', 'tanh', 470, 150, 3], ['d', '− target', 600, 150, 2], ['L', '(·)²', 730, 150, 1],
  ];
  const edges = [['x1', 'a1'], ['w1', 'a1'], ['x2', 'a2'], ['w2', 'a2'], ['a1', 'z'], ['a2', 'z'], ['b', 'z'], ['z', 'y'], ['y', 'd'], ['d', 'L']];
  function draw() {
    const c = compute();
    const val = { x1: S.x1, x2: S.x2, w1: S.w1, w2: S.w2, b: S.b, a1: c.a1, a2: c.a2, z: c.z, y: c.y, d: c.d, L: c.L };
    const P = Object.fromEntries(nodes.map(n => [n[0], n]));
    let s = `<svg viewBox="0 0 800 340" style="width:100%;max-width:800px;min-width:640px">`;
    for (const [a, b] of edges) {
      const A = P[a], B = P[b]; const active = phase >= B[4] + 0 && phase >= A[4];
      s += `<line x1="${A[2] + 34}" y1="${A[3]}" x2="${B[2] - 34}" y2="${B[3]}" stroke="${active ? '#ff9f43' : '#2e3d59'}" stroke-width="${active ? 2 : 1.5}" marker-end="url(#arr)"/>`;
    }
    s += `<defs><marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#4a5d80"/></marker></defs>`;
    for (const [id, lab, x, y, ord] of nodes) {
      const isParam = ['w1', 'w2', 'b'].includes(id);
      const showG = phase >= ord;
      s += `<g><rect x="${x - 34}" y="${y - 26}" width="68" height="52" rx="9" fill="${isParam ? '#1c2a48' : '#131a28'}" stroke="${isParam ? '#5cc8ff' : '#2e3d59'}"/>
        <text x="${x}" y="${y - 9}" text-anchor="middle" fill="#93a0b6" font-size="11" font-family="ui-monospace,Menlo">${lab}</text>
        <text x="${x}" y="${y + 7}" text-anchor="middle" fill="#e6ebf3" font-size="13" font-family="ui-monospace,Menlo">${val[id].toFixed(3)}</text>
        ${showG ? `<text x="${x}" y="${y + 21}" text-anchor="middle" fill="#ff9f43" font-size="11" font-family="ui-monospace,Menlo">∂L ${c.g[id].toFixed(3)}</text>` : ''}</g>`;
    }
    s += `<text x="730" y="210" text-anchor="middle" fill="#93a0b6" font-size="11">target = ${S.target}</text></svg>`;
    svgWrap.innerHTML = s;
    info.innerHTML = phase >= 6
      ? `∂L/∂w₁ = ${c.g.w1.toFixed(4)}, ∂L/∂w₂ = ${c.g.w2.toFixed(4)}, ∂L/∂b = ${c.g.b.toFixed(4)}. Update moves each opposite its gradient.`
      : `forward: L = ${c.L.toFixed(5)}. Orange numbers are gradients ∂L/∂(node), filled in right-to-left. Blue boxes are the learnable parameters.`;
    if (hist.length) info.innerHTML += `<br>loss history: ${hist.map(v => v.toFixed(4)).join(' → ')}`;
  }
  bwd.onclick = () => { phase = Math.min(6, phase + 1); draw(); };
  upd.onclick = () => {
    const c = compute();
    if (!hist.length) hist.push(c.L);
    S.w1 -= S.lr * c.g.w1; S.w2 -= S.lr * c.g.w2; S.b -= S.lr * c.g.b;
    hist.push(compute().L); phase = 0; draw();
  };
  rst.onclick = () => { Object.assign(S, { w1: -0.5, w2: 0.8, b: 0.3 }); hist.length = 0; phase = 0; draw(); };
  draw();
}

export function optimizerRaceWidget(el) {
    const wl = widget('Optimizers racing down a loss surface', 'Press Play. Change the surface and learning rate. Double-click the surface to drop all optimizers at a new start point.');
    el.append(wl.el);
    const v3 = h(`<div class="viz3d" style="height:520px"><div class="hud" style="max-width:75%">Height = √(loss), normalized, so the valley floor stays visible. Adam and Muon-style steps are scaled ×${STEP_SCALE} so all four start at a similar speed. The step readout below shows the true loss.</div><div class="legend chart-legend"></div></div>`);
    const stats = h(`<div class="side-panel" style="font-family:var(--mono);font-size:13px"></div>`);
    const ctl = h(`<div class="row" style="margin-bottom:10px"></div>`);
    wl.body.append(ctl, v3, h(`<div style="margin-top:10px"></div>`));
    wl.body.lastChild.append(stats);
    const L = landscape3d(v3, {
      onStats: (s, n) => {
        stats.innerHTML = `step ${n} &nbsp; ` + Object.entries(s).map(([k, v]) => `<span style="margin-right:18px;color:#${OPTIMIZERS[k].color.toString(16).padStart(6, '0')};opacity:${v.on ? 1 : 0.35}">${OPTIMIZERS[k].name}: ${v.loss.toFixed(4)}</span>`).join('');
      },
    });
    v3.querySelector('.legend').innerHTML = Object.values(OPTIMIZERS).map(o => `<span><i style="background:#${o.color.toString(16).padStart(6, '0')}"></i>${o.name}</span>`).join('');
    const play = h(`<button class="primary">▶ Play</button>`), pause = h(`<button>Pause</button>`), reset = h(`<button>Reset</button>`), step = h(`<button>Step</button>`);
    play.onclick = () => L.play(); pause.onclick = () => L.pause(); reset.onclick = () => { L.pause(); L.reset(); }; step.onclick = () => L.step();
    ctl.append(select(Object.entries(SURFACES).map(([k, s]) => ({ value: k, label: s.name })), 'ravine', (k) => L.setSurface(k)), play, pause, step, reset,
      slider({ label: 'learning rate η', min: 0.005, max: 0.5, step: 0.005, value: 0.05, fmt: v => v.toFixed(3), onInput: v => { L.hp.lr = v; } }),
      slider({ label: 'momentum β', min: 0, max: 0.99, step: 0.01, value: 0.9, fmt: v => v.toFixed(2), onInput: v => { L.hp.beta = v; } }));
    const tg = h(`<div class="row" style="margin-top:8px"></div>`);
    for (const k of Object.keys(OPTIMIZERS)) { const cb = h(`<label class="ctl"><input type="checkbox" checked> ${OPTIMIZERS[k].name}</label>`); cb.querySelector('input').onchange = (e) => L.toggle(k, e.target.checked); tg.append(cb); }
    ctl.after(tg);
}
