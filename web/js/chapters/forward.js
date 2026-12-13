import { T } from '../glossary.js';
import { html, h, callout, deeper, codeRef, widget, ckptTimeline, probBars, vis, esc, tokenChips, tldr, recap, aside, formula, src, roadmap } from '../ui.js';
import { post, hasModel, latest, checkpoints, state } from '../api.js';
import { stack3d, HEAD_COLORS, BEAM_COLORS } from '../viz/stack3d.js';

const hex = (n) => `#${n.toString(16).padStart(6, '0')}`;

export default {
  async render(root) {
    const c = state.status?.config || { d_model: 128, n_layer: 4, n_head: 4, n_kv_head: 2, d_ff: 352, vocab_size: 516 };
    root.innerHTML = html`
<div class="kicker">Chapter 5 · Part I</div>
<h1>Trace a forward pass, in 3D</h1>
<p class="lede">You've seen the parts. Now follow one call all the way through: text goes in at the bottom, and a probability for every possible next token comes out the top.</p>
${roadmap('forward')}
${tldr([
  `A ${T('forward')} is one run of the model: tokens in, a prediction out.`,
  `Each token's vector travels upward through ${c.n_layer} ${T('block', 'blocks')}. Every block <b>adds</b> to it and never overwrites it.`,
  'The whole thing is about a dozen lines of code, shown below.',
  'Every number in the 3-D scene was computed by the model a moment ago.',
])}
<div id="w-3d"></div>
<div class="prose">
<h2>How to read the scene</h2>
<table class="t">
<tr><th>you see</th><th>it means</th></tr>
<tr><td><b>Columns</b></td><td>Token positions, left to right.</td></tr>
<tr><td><b>Rows</b></td><td>Depth, bottom to top: the ${T('embedding')}, then two rows per block (after attention, after the MLP).</td></tr>
<tr><td><b>Plates</b></td><td>One ${T('residual')} vector: 128 numbers drawn as a 16×8 grid. Orange is positive, blue is negative, taller means larger.</td></tr>
<tr><td><b>Arcs</b></td><td>${T('attention')}. An arc from column $j$ (below) to column $i$ (above) means position $i$ read from position $j$. Brighter means more weight. Each head has its own color (legend below the scene).</td></tr>
<tr><td><b>Beams</b></td><td>How much was written into the stream at that step: cyan for the attention sub-layer, violet for the ${T('mlp')}.</td></tr>
<tr><td><b>Yellow labels</b></td><td>The ${T('logit_lens')}: the token each layer would predict if we stopped there. Shown for the last position and any column you click.</td></tr>
<tr><td><b>Boxed labels on top</b></td><td>The model's actual predictions.</td></tr>
</table>
</div>
<div class="try"><span class="box-label">Try this</span><ul>
<li>Press ▶ and watch the pass flow upward.</li>
<li>Read the yellow labels from bottom to top. The guess sharpens as depth increases.</li>
<li>Switch to an early checkpoint and compare.</li>
</ul></div>
${aside('Detail', 'How heights and beam widths are scaled', `<p><b>Plate heights are relative to their own row.</b> The stream grows enormously with depth: in the final model its size $\\lVert x\\rVert$ grows more than a thousandfold from the embedding to the top. So each row is scaled separately and its average size is printed in the row label. Read heights within a row; read the labels to compare rows.</p>
<p><b>Beams share one scale.</b> A beam shows the size of the write, $\\lVert\\Delta x\\rVert$. All beams use one logarithmic scale, so a thicker beam really is a bigger write anywhere in the stack. The later MLPs write the most.</p>`)}
<div class="prose">
<h2>The same thing, as a list of steps</h2>
<ol class="flow-steps">
<li><b>Tokenize.</b> Text becomes $T$ integer IDs, with a leading <code>&lt;|bos|&gt;</code>.</li>
<li><b>Embed.</b> Look up each ID's row in the embedding table. Now there are $T$ vectors of ${c.d_model} numbers. This is the bottom row of plates.</li>
<li><b>Run ${c.n_layer} blocks.</b> Each block does two things:
  <ol type="a">
  <li><b>Attention.</b> Normalize the stream with ${T('rmsnorm')}, let each position read from earlier ones, and <b>add</b> the result to the stream.</li>
  <li><b>MLP.</b> Normalize again, run the ${T('swiglu')} MLP ($${c.d_model} \to ${c.d_ff} \to ${c.d_model}$) on each position, and <b>add</b> the result to the stream.</li>
  </ol></li>
<li><b>Unembed.</b> Normalize one last time, then score the final vector against every row of the embedding table. That gives ${c.vocab_size} ${T('logit', 'logits')} per position.</li>
<li><b>Predict.</b> ${T('softmax')} over the <i>last</i> position's logits gives the next-token probabilities. Sample one token, append it, repeat (<a href="#/sampling">next chapter</a>).</li>
</ol>
<p>Here is that list as the real code. First the whole model, then one block.</p>
</div>
${src('llm/model.py', 'GPT.forward', { open: true, from: 'x = self.embed(idx)', to: 'logits = self.unembed(h)', note: 'Steps 2–4. Ignore the <code>trace</code> and <code>rec</code> lines: they only record numbers for the pictures on this site.' })}
${src('llm/model.py', 'Block.forward', { open: true, note: 'Step 3. The two <code>x = x + …</code> lines are the whole idea: each sub-layer adds to the stream.' })}
${aside('Detail', 'Tensor shapes at each step', `<table class="t">
<tr><th>after</th><th>shape</th></tr>
<tr><td>tokenize</td><td class="mono">[T]</td></tr>
<tr><td>embed, and after every block</td><td class="mono">[T, ${c.d_model}]</td></tr>
<tr><td>queries inside attention</td><td class="mono">[${c.n_head} heads, T, 32]</td></tr>
<tr><td>keys and values, shared between heads by ${T('gqa')}</td><td class="mono">[${c.n_kv_head} heads, T, 32]</td></tr>
<tr><td>attention weights</td><td class="mono">[${c.n_head} heads, T, T]</td></tr>
<tr><td>logits</td><td class="mono">[T, ${c.vocab_size}]</td></tr>
</table>
<p>Inside attention the order is: project to queries, keys and values; apply ${T('qknorm')} and ${T('rope')}; then scores $QK^\\top/\\sqrt{32}$ → causal mask → softmax → weighted sum of $V$ → join the heads → $W_O$.</p>`)}
<div class="prose">
<h2>Why "residual"?</h2>
<p>Each sub-layer computes a <i>change</i> and adds it to the stream. Nothing is overwritten. Two things follow:</p>
<ul>
<li>Information from the embedding can travel untouched all the way to the top.</li>
<li>During training, gradients flow straight back down the same path.</li>
</ul>
<p>Deep networks without these skip connections (He et al., 2015) were notoriously hard to train.</p>
<h2>Every position predicts, not only the last</h2>
<p>Look at the top row of the scene: every column has a prediction for <i>its</i> next token.</p>
<ul>
<li>At ${T('inference')} time we only use the last one.</li>
<li>In training, all $T$ predictions are scored at once. One forward pass on a 128-token sequence gives 128 training examples, computed in parallel.</li>
</ul>
<p>A ${T('rnn', 'recurrent neural network (RNN)')} also predicts at every position, but it must step through the positions one after another. That parallelism is a large part of why transformers replaced RNNs.</p>
</div>
${aside('In production · 2026', 'The same pass, at frontier scale', `<p>A frontier forward pass has the same shape with bigger numbers: ~36–120 blocks, a width of roughly 3,000–16,000 (${T('moe')} models are often comparatively narrow), vocabularies of ~130k–260k, and MoE MLPs.</p>
<p>DeepSeek-V4 also widens the single residual stream into 4 parallel streams mixed by learned constrained matrices ("manifold-constrained hyper-connections").</p>`)}
${recap([
  'A forward pass is: embed → (attention, then MLP) × 4 → unembed.',
  'The residual stream is a running sum. Each sub-layer adds a change; none overwrites.',
  'The logit lens shows the prediction forming layer by layer.',
  'Every position produces a prediction, which is what makes training efficient.',
], `the model's output is a score for each of 516 tokens. <a href="#/sampling">Logits, softmax & sampling</a> shows how one token gets picked.`)}
${src('llm/model.py', 'GPT.logit_lens', { note: 'The logit lens is one line: apply the final norm and unembedding to an intermediate vector.' })}
${deeper([
  ['A Mathematical Framework for Transformer Circuits', 'https://transformer-circuits.pub/2021/framework/index.html', 'where the "residual stream" view comes from'],
  ['interpreting GPT: the logit lens', 'https://www.lesswrong.com/posts/AcKRB8wDpdaN6v6ru/interpreting-gpt-the-logit-lens', 'nostalgebraist 2020'],
  ['LLM Visualization (bbycroft.net)', 'https://bbycroft.net/llm', 'a stunning 3-D walk through nanoGPT, a great companion to this chapter'],
  ['Transformer Explainer', 'https://poloclub.github.io/transformer-explainer/', 'interactive GPT-2 in the browser (Georgia Tech)'],
  ['Deep Residual Learning', 'https://arxiv.org/abs/1512.03385', 'He et al. 2015'],
])}
`;
    if (!hasModel()) { root.querySelector('#w-3d').append(h(`<div class="empty">Train a model in the <a href="#/lab">Training Lab</a> to see this.</div>`)); return; }
    await forwardWidget(root.querySelector('#w-3d'));
  },
};

export async function forwardWidget(el) {
    const w = widget('The model, live', 'Type a prompt, pick a checkpoint, press ▶ to watch the forward pass flow upward. Click any plate to inspect that vector.');
    el.append(w.el);
    const inp = h(`<input type="text" value="Mia had a red ball. She gave the" style="flex:1">`);
    const chat = h(`<label class="ctl"><input type="checkbox"> chat format</label>`);
    const go = h(`<button class="primary">Run ▶</button>`);
    const headSel = h(`<select><option value="all">all heads</option>${[0, 1, 2, 3].map(i => `<option value="${i}">head ${i + 1}</option>`).join('')}</select>`);
    const lens = h(`<label class="ctl"><input type="checkbox" checked> logit lens</label>`);
    const row = h(`<div class="row"></div>`); row.append(inp, chat, go, headSel, lens);
    const pre = checkpoints('pretrain');
    let ck = latest('pretrain');
    const tl = ckptTimeline({ value: ck, onChange: (id, cc) => { ck = id; chat.querySelector('input').checked = cc.stage !== 'pretrain'; run(); } });
    const area = h(`<div class="grid2" style="grid-template-columns:1fr 300px;margin-top:12px"></div>`);
    const v3 = h(`<div class="viz3d" style="height:620px"><div class="legend chart-legend"><span><i style="background:#ff9f43"></i>positive</span><span><i style="background:#4aa8ff"></i>negative</span><span><i style="background:${hex(BEAM_COLORS.attn)};height:8px"></i>attn write</span><span><i style="background:${hex(BEAM_COLORS.mlp)};height:8px"></i>MLP write</span>${[0, 1, 2, 3].map(i => `<span><i style="background:${hex(HEAD_COLORS[i])}"></i>head ${i + 1}</span>`).join('')}</div>
      <div class="hud" style="max-width:70%">Each row is scaled separately (its average ‖x‖ is in the row label). Beam width: log ‖Δx‖, one scale for all layers.</div></div>`);
    const side = h(`<div class="side-panel" style="max-height:620px;overflow:auto"><h5>Next-token prediction</h5><div class="pred"></div><h5 style="margin-top:14px">Inspector</h5><div class="insp" style="color:var(--muted)">Click a plate.</div></div>`);
    area.append(v3, side);
    w.body.append(row, h(`<div style="margin-top:8px"></div>`), tl, area);
    let viz = null, tr = null;
    function inspect({ t, level, info }) {
      const el = side.querySelector('.insp');
      const vec = info.vec[t];
      const norm = Math.sqrt(vec.reduce((a, v) => a + v * v, 0));
      el.innerHTML = `<div style="color:var(--text)"><b>${esc(info.name)}</b> at position ${t} (“${vis(tr.tokens[t].text)}”)</div>
        <div style="margin:4px 0 8px">‖x‖ = ${norm.toFixed(2)} · max ${Math.max(...vec).toFixed(2)} · min ${Math.min(...vec).toFixed(2)}</div>
        <div style="font-size:12px;margin-bottom:4px">${level === 0 ? 'Logit lens on the raw embedding. With tied embeddings each token’s vector points at itself, so this mostly just “predicts” the current token:' : 'Logit lens: if the model stopped here, it would predict'}</div>`;
      el.append(probBars(info.lens[t], { n: 5 }));
      if (info.kind === 'attn') {
        const ly = tr.layers[info.layer];
        const avg = ly.attn[0][t].map((_, j) => ly.attn.reduce((a, hh) => a + hh[t][j], 0) / ly.attn.length);
        el.append(h(`<div style="font-size:12px;margin:10px 0 4px">Attention from this position in layer ${info.layer + 1} (mean over heads). The scene now shows only this layer's arcs into this position; click a non-attention plate to show all arcs again.</div>`));
        el.append(probBars(avg.map((p, j) => ({ text: `${j}:${tr.tokens[j].text}`, p })).filter((_, j) => j <= t).sort((a, b) => b.p - a.p), { n: 5 }));
        viz.setQuery(t, info.layer);
      } else viz.setQuery(null);
    }
    async function run() {
      tr = await post('/api/trace', { text: inp.value, ckpt: ck, chat: chat.querySelector('input').checked, neurons: false });
      viz?.dispose();
      v3.querySelectorAll(':scope > canvas, :scope > div:not(.legend):not(.hud)').forEach(n => n.remove());
      viz = stack3d(v3, tr, { onSelect: inspect, showLens: lens.querySelector('input').checked, showPredictions: true });
      viz.setHead(headSel.value === 'all' ? 'all' : +headSel.value);
      viz.play();
      const last = tr.next[tr.next.length - 1];
      const p = side.querySelector('.pred'); p.innerHTML = `<div style="font-size:12px;margin-bottom:4px">after “${vis(tr.tokens[tr.tokens.length - 1].text)}”:</div>`;
      p.append(probBars(last, { n: 8 }));
    }
    go.onclick = run; inp.addEventListener('change', run);
    headSel.onchange = () => viz?.setHead(headSel.value === 'all' ? 'all' : +headSel.value);
    lens.querySelector('input').onchange = (e) => viz?.setLens(e.target.checked);
    await run();
}
