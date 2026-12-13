import { T } from '../glossary.js';
import { html, h, callout, deeper, codeRef, widget, ckptTimeline, slider, vis, esc, rgb, seqColor, probBars, tldr, recap, aside, formula, src, roadmap } from '../ui.js';
import { post, hasModel, checkpoints } from '../api.js';
import { createScene, THREE } from '../viz/scene3d.js';

export default {
  async render(root) {
    root.innerHTML = html`
<div class="kicker">Chapter 8 · Part II</div>
<h1>Trace one training step</h1>
<p class="lede">Here is the loop from the last chapter, run for real on our ${T('transformer')}: one sequence in, one loss out, ~800k gradients back, one update.</p>
${roadmap('trainstep')}
${tldr([
  'One training step has five parts: sample text, predict, measure the loss, compute gradients, update.',
  'You can run a real step below and see whether the loss went down.',
  'Some tokens are easy to predict and some are impossible. The loss shows which.',
  'The real training loop is about ten lines of code.',
])}
<div class="prose">
<h2>The step, in order</h2>
<ol class="flow-steps">
<li><b>Sample</b> a window of 32 tokens from held-out text. The inputs are tokens 0–31. The targets are the same text shifted by one: tokens 1–32.</li>
<li><b>Forward.</b> Run the transformer and get a next-token distribution at every position.</li>
<li><b>Loss.</b> The ${T('ce')} at each position, averaged into one number.</li>
<li><b>Backward.</b> <code>loss.backward()</code> runs ${T('backprop')}. Every parameter tensor gets a <code>.grad</code> of the same shape.</li>
<li><b>Update.</b> Move each parameter against its gradient, scaled by the ${T('lr')}.</li>
<li><b>Re-measure</b> the same sequence. Did each position's loss go down?</li>
</ol>
<p>To keep this page readable, step 5 here uses plain ${T('sgd')}. The real pipeline uses ${T('muon')} + ${T('adamw')}.</p>
</div>
<div id="w-step"></div>
<div class="try"><span class="box-label">Try this</span><ul>
<li>Choose an <b>early checkpoint</b> (step 25–100): large losses, large gradients.</li>
<li>Choose the <b>final</b> one: a model with little left to learn on this text.</li>
<li>Set the learning rate to 0.5. The step overshoots and the loss usually goes <i>up</i>: "too large and you diverge" from the last chapter, on a real model.</li>
</ul></div>
<div class="prose">
<h2>The real loop</h2>
<p>This is what pretraining runs 2,500 times. Steps 1–5 above are the lines below, in the same order.</p>
</div>
${src('llm/pipeline.py', 'Run.pretrain', { open: true, from: 'ix = torch.randint', to: 'o.step()', note: '<code>x</code> is the input, <code>y</code> is the same text shifted by one. Then forward, backward, clip, update.' })}
<div class="prose">
<h2>What to notice</h2>
<h3>Easy tokens and hard tokens</h3>
<p>After training, some tokens cost almost nothing: <code>moo</code> after "A cow says", or the answer to a two-number sum.</p>
<p>Others stay expensive: the next name in a story, or the randomly chosen numbers in a sum. Nothing in the context determines them, so no model could predict them. That uncertainty is real.</p>
<h3>One step helps this sequence, and slightly changes everything</h3>
<p>We just moved all the parameters to fit 32 tokens. Real training averages the gradients over a ${T('batch')} of many sequences (ours: 32 × 128 tokens; frontier runs: tens of millions). Each step then improves the average instead of overfitting one example.</p>
<h3>The gradient doesn't vanish with depth</h3>
<p>The 3-D bars show how strongly the loss depends on the ${T('residual')} at each layer and position (log scale).</p>
<p>In old networks without residual connections and normalization, the gradient shrank layer by layer on its way down: the "vanishing gradient" problem. In our model it does the opposite and <i>grows</i> toward the embedding. That is not a bug.</p>
</div>
${aside('Why', 'Why the gradient grows toward the bottom', `<p>The bars plot $\\lVert\\partial\\mathcal{L}/\\partial x\\rVert$: the size of the gradient with respect to the residual vector $x$.</p>
<p>The residual stream grows as it goes up. At step 40 its size $\\lVert x\\rVert$ rises from about 0.5 at the embedding to 2 at the top. In the final model it rises from under 2 to about 5,000.</p>
<p>Each block normalizes its input before using it. So nudging a small vector changes the normalized result much more than nudging a big one, and the small vectors at the bottom get the larger gradients.</p>
<p>The widget lists $\\lVert x\\rVert$ for each row under the bars so you can see this.</p>`)}
${aside('In production · 2026', 'The same loop on thousands of GPUs', `<p>Frontier runs compute this exact loop in ${T('mixed_precision', 'mixed precision')}: most math in low-precision ${T('bf16')} or ${T('fp8')} numbers, with a higher-precision copy of the weights for the update.</p>
<p>They run across thousands of ${T('gpu', 'GPUs')}, using several kinds of ${T('parallelism')}:</p>
<ul>
<li>the batch is split across GPUs (data parallelism)</li>
<li>each matrix is split across several GPUs (tensor parallelism)</li>
<li>groups of layers sit on different GPUs (pipeline parallelism)</li>
<li>${T('moe')} experts sit on different GPUs (expert parallelism)</li>
</ul>
<p>Their gradients are averaged over a high-speed network before every update. The math on this page doesn't change; the plumbing is the whole <a href="https://huggingface.co/spaces/nanotron/ultrascale-playbook" target="_blank">Ultra-Scale Playbook</a>.</p>`)}
${recap([
  'A training step is: sample, forward, loss, backward, update.',
  'The targets are simply the input text shifted by one token.',
  'Loss is high where the next token is truly unpredictable, and that is fine.',
  'Batches make each step improve the average, not one example.',
], `one step barely changes the model. <a href="#/pretrain">Pretraining</a> runs it 2,500 times and shows what emerges.`)}
${src('llm/server.py', 'train_step', { note: 'The code behind the widget on this page: one plain-SGD step on a copy of the model.' })}
${deeper([
  ["Let's reproduce GPT-2 (124M)", 'https://www.youtube.com/watch?v=l8pRSuU81PU', 'Karpathy. A full training loop, then all the speed tricks'],
  ['nanoGPT train.py', 'https://github.com/karpathy/nanoGPT/blob/master/train.py', '~300 lines: the canonical minimal pretraining loop'],
  ['The Ultra-Scale Playbook', 'https://huggingface.co/spaces/nanotron/ultrascale-playbook', 'Hugging Face: how this loop runs on 1,000+ GPUs'],
])}
`;
    if (!hasModel()) return;
    const w = widget('One real training step', 'Pick a checkpoint, then press “Take a step”. Hover tokens for details.');
    root.querySelector('#w-step').append(w.el);
    const pre = checkpoints('pretrain');
    let ck = (pre.find(c => c.step >= 40) || pre[0]).id;
    const tl = ckptTimeline({ stages: ['pretrain'], value: ck, onChange: (id) => { ck = id; run(); } });
    let lr = 0.05, seed = 1;
    const go = h(`<button class="primary">Take a step</button>`), nxt = h(`<button>New sequence</button>`);
    const ctl = h(`<div class="row" style="margin-top:8px"></div>`);
    ctl.append(go, nxt, slider({ label: 'learning rate η (SGD)', min: 0.05, max: 3, step: 0.05, value: lr, fmt: v => v.toFixed(2), onInput: v => { lr = v; } }));
    const summary = h(`<div style="margin:14px 0;font-size:15px"></div>`);
    const toks = h(`<div class="toks" style="font-size:14.5px;gap:4px"></div>`);
    const posInfo = h(`<div class="side-panel" style="margin-top:10px;min-height:90px"><h5>Hover a token</h5></div>`);
    const grid = h(`<div class="grid2" style="margin-top:14px"></div>`);
    const v3 = h(`<div class="viz3d" style="height:380px"><div class="hud">‖∂L/∂residual‖ by depth (rows) and position (columns). Height and color: log scale, one scale for all bars.
      Rows light up back to front, final layer first, the same order as the backward pass.</div><div class="legend chart-legend" style="right:12px;line-height:1.45"></div></div>`);
    const right = h(`<div class="side-panel" style="max-height:380px;overflow:auto"></div>`);
    grid.append(v3, right);
    const params = h(`<div style="margin-top:14px"></div>`);
    w.body.append(tl, ctl, summary, toks, posInfo, grid, params);
    let bars = null;
    async function run() {
      const r = await post('/api/train_step', { ckpt: ck, lr, seed });
      const better = r.loss_after < r.loss;
      summary.innerHTML = `loss before <b>${r.loss.toFixed(3)}</b> → after one step <b style="color:${better ? 'var(--good)' : 'var(--bad)'}">${r.loss_after.toFixed(3)}</b>
        <span style="color:var(--muted);font-size:13px">(${better ? '−' : '+'}${Math.abs(r.loss - r.loss_after).toFixed(3)}; ${T('perplexity')} ${Math.exp(r.loss).toFixed(1)} → ${Math.exp(r.loss_after).toFixed(1)})</span>
        ${better ? '' : `<div style="font-size:13px;color:var(--bad)">The loss went up: this step overshot. Try a smaller learning rate.</div>`}`;
      toks.innerHTML = '';
      const mx = Math.max(...r.positions.map(p => p.loss), 0.01);
      r.positions.forEach((p, i) => {
        const c = h(`<span class="tok" style="background:${rgb(seqColor(0.12 + 0.88 * Math.min(1, p.loss / Math.max(4, mx))))};color:#000">${vis(p.target)}</span>`);
        c.onmouseenter = () => {
          posInfo.innerHTML = `<h5>Position ${i}: after “${vis(p.input)}”, predict “${vis(p.target)}”</h5>
            <div>p(target) = <b>${(100 * p.p_target).toFixed(1)}%</b> · loss = −ln p = <b>${p.loss.toFixed(3)}</b> → after step <b>${p.loss_after.toFixed(3)}</b></div>`;
          posInfo.append(h(`<div style="font-size:12px;color:var(--muted);margin:6px 0 2px">model's top guesses before the step:</div>`), probBars(p.top, { n: 3, classFn: c => c.text === p.target ? 'hit' : '' }));
        };
        toks.append(c);
      });
      toks.prepend(h(`<span style="font-size:12px;color:var(--muted);align-self:center;margin-right:6px">targets, colored by loss →</span>`));
      // logit gradient
      right.innerHTML = `<h5>∂L/∂logits at the last position</h5><div style="font-size:12.5px;color:var(--muted);margin-bottom:6px">= (p − one-hot) / N. Target “${vis(r.logit_grad.target)}” gets a negative gradient (it will be pushed <i>up</i>); every other token gets a positive one (pushed down).</div>`;
      right.append(h(`<table class="t">${r.logit_grad.top.map(g => `<tr><td class="mono">${vis(g.text)}</td><td class="num">p=${g.p.toFixed(3)}</td><td class="num" style="color:${g.grad < 0 ? 'var(--good)' : 'var(--bad)'}">${g.grad > 0 ? '+' : ''}${g.grad.toFixed(4)}</td></tr>`).join('')}</table>`));
      // 3D gradient bars
      bars?.dispose();
      v3.querySelectorAll(':scope > canvas, :scope > div:not(.hud):not(.legend)').forEach(c => c.remove());
      bars = gradBars(v3, r.resid_grad_norms, r.resid_norms);
      // params
      params.innerHTML = `<h3 style="margin:8px 0">Every parameter tensor: weight norm, gradient norm, and the update it received</h3>`;
      const maxG = Math.max(...r.params.map(p => p.g_norm));
      const tbl = h(`<table class="t"><tr><th>tensor</th><th>shape</th><th style="text-align:right">‖W‖</th><th>‖∂L/∂W‖</th><th style="text-align:right">‖ΔW‖/‖W‖</th></tr></table>`);
      for (const p of r.params) {
        tbl.append(h(`<tr><td class="mono">${esc(p.name)}</td><td class="mono" style="color:var(--muted)">${p.shape.join('×')}</td><td class="num">${p.w_norm.toFixed(2)}</td>
          <td><div style="display:flex;align-items:center;gap:6px"><div style="height:8px;width:${Math.max(2, 160 * p.g_norm / maxG)}px;background:var(--pos);border-radius:3px"></div><span class="mono" style="font-size:12px">${p.g_norm.toExponential(2)}</span></div></td>
          <td class="num">${(p.update_norm / Math.max(p.w_norm, 1e-9)).toExponential(1)}</td></tr>`));
      }
      params.append(tbl);
    }
    go.onclick = run; nxt.onclick = () => { seed++; run(); };
    await run();
  },
};

function gradBars(container, norms, residNorms = null) {
  // norms: rows [embedding output (= input to L1), into L2, into L3, into L4, final residual] x positions.
  // Values span several orders of magnitude, so height and color use log10 on ONE shared scale.
  const S = createScene(container);
  const { scene, camera, controls } = S;
  const D = norms.length, P = norms[0].length;
  const flat = norms.flat().filter(v => v > 0);
  const lmax = Math.log10(Math.max(...flat)), lmin = Math.max(Math.log10(Math.min(...flat)), lmax - 4);
  const frac = (v) => (v > 0 ? Math.max(0, (Math.log10(v) - lmin) / (lmax - lmin || 1)) : 0);
  const geo = new THREE.BoxGeometry(0.7, 1, 0.7);
  const bars = [];
  const zOf = (d) => ((D - 1 - d) - (D - 1) / 2) * 1.8;
  norms.forEach((row, d) => row.forEach((v, t) => {
    const f = frac(v);
    const hgt = 0.05 + 4 * f;
    const c = new THREE.Color().setHSL(0.58 - 0.5 * f, 0.8, 0.35 + 0.3 * f);
    const m = new THREE.Mesh(geo, new THREE.MeshLambertMaterial({ color: c }));
    m.scale.y = 0.001; m.position.set(t - P / 2, 0, zOf(d));
    m.userData = { hgt, order: D - 1 - d };
    scene.add(m); bars.push(m);
  }));
  const names = ['embedding', 'into L2', 'into L3', 'into L4', 'final'];
  const fmt = (x) => x.toExponential(1);
  const fmtX = (x) => (x >= 10 ? x.toFixed(0) : x.toFixed(2));
  norms.forEach((row, d) => scene.add(S.label(names[d] || `d${d}`, 'stage', [-P / 2 - 2.2, 0.2, zOf(d)])));
  const lg = container.querySelector('.legend');
  if (lg) {
    const means = norms.map(row => row.reduce((a, b) => a + b, 0) / row.length);
    lg.innerHTML = `<span style="display:block">bar height ∝ log₁₀ ‖∂L/∂x‖ (tallest ${fmt(10 ** lmax)}, flat ≤ ${fmt(10 ** lmin)}).
      Row means, ‖∂L/∂x‖ with the stream's own size ‖x‖: ${means.map((m, d) => `<b>${names[d]}</b> ${fmt(m)}${residNorms ? ` (‖x‖ ${fmtX(residNorms[d])})` : ''}`).join(' · ')}</span>`;
  }
  let tt = 0;
  S.onFrame((dt) => {
    tt += dt;
    for (const b of bars) {
      const k = Math.max(0, Math.min(1, (tt - b.userData.order * 0.45) / 0.6));
      b.scale.y = Math.max(0.001, b.userData.hgt * k);
      b.position.y = b.scale.y / 2;
    }
  });
  // fit the camera to the scene (labels sit left of the bars) for this container's aspect ratio
  const x0 = -P / 2 - 6, x1 = P / 2 + 0.5;
  const cx = (x0 + x1) / 2, cz = 0;
  const tanV = Math.tan(THREE.MathUtils.degToRad(camera.fov / 2));
  const halfW = (x1 - x0) / 2, halfH = 4.5;
  const dist = 1.0 * Math.max(halfH / tanV, halfW / (tanV * camera.aspect));
  const dir = new THREE.Vector3(0.1, 0.8, 0.6).normalize();
  camera.position.set(cx + dir.x * dist, 1.5 + dir.y * dist, cz + dir.z * dist);
  controls.target.set(cx, 1.5, cz);
  return S;
}
