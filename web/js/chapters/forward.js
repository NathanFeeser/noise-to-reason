import { T } from '../glossary.js';
import { html, h, callout, deeper, codeRef, widget, ckptTimeline, probBars, vis, esc, tokenChips } from '../ui.js';
import { post, hasModel, latest, checkpoints, state } from '../api.js';
import { stack3d, HEAD_COLORS, BEAM_COLORS } from '../viz/stack3d.js';

const hex = (n) => `#${n.toString(16).padStart(6, '0')}`;

export default {
  async render(root) {
    const c = state.status?.config || { d_model: 128, n_layer: 4, n_head: 4, n_kv_head: 2, d_ff: 352, vocab_size: 516 };
    root.innerHTML = html`
<div class="kicker">Chapter 5 · Part I</div>
<h1>Trace a forward pass, in 3D</h1>
<p class="lede">Now that you've seen the parts, follow one call all the way through: text goes in at the bottom, a probability for every possible next token comes out the top.
Every number in this scene was computed by the model a moment ago.</p>
<div id="w-3d"></div>
<div class="prose">
<h2>Reading the picture</h2>
<ul>
<li><b>Columns</b> are token positions. <b>Rows</b> go up through depth: the ${T('embedding')}, then two rows per ${T('block')} (after attention, after MLP).</li>
<li>Each <b>plate</b> is one ${T('residual')} vector: 128 numbers drawn as a 16×8 grid. Orange is positive, blue is negative, and taller means larger in magnitude
<i>compared with the other numbers in the same row</i>. The stream grows enormously with depth (in the final model its size $\lVert x\rVert$ grows more than a thousandfold from the embedding to the top),
so each row is scaled separately and its average size is printed in the row label. Read heights within a row; read the labels to compare rows.</li>
<li><b>Arcs</b> are ${T('attention')}: an arc from column $j$ (below) to column $i$ (above) means position $i$ read from position $j$. Brightness is the attention weight, and each head has its own color (legend below the scene).</li>
<li><b>Beams</b> on the left of each plate show how much the attention sub-layer (cyan) or the ${T('mlp')} (violet) wrote into the stream at that step, $\lVert\Delta x\rVert$.
All beams share one logarithmic scale, so a thicker beam really is a bigger write, anywhere in the stack (the later MLPs write the most).</li>
<li><b>Yellow labels</b> are the ${T('logit_lens')}: the token each layer would predict if we stopped there. They're shown for the last position and for any column you click. Watch the guess sharpen as depth increases.
The <b>boxed labels on top</b> are the model's actual predictions.</li>
</ul>
<h2>The same thing, as a list of operations</h2>
<ol class="flow-steps">
<li><b>Tokenize:</b> text → $T$ integer IDs (with a leading <code>&lt;|bos|&gt;</code>). Shape: $[T]$.</li>
<li><b>Embed:</b> look up each ID's row in $E$. Shape: $[T, ${c.d_model}]$. This is the bottom row of plates.</li>
<li><b>For each of ${c.n_layer} blocks:</b>
  <ol type="a">
  <li>${T('rmsnorm')} the stream, then project to queries $[${c.n_head}\text{ heads}, T, 32]$ and keys/values $[${c.n_kv_head}\text{ heads}, T, 32]$ (${T('gqa')}); apply ${T('qknorm')} and ${T('rope')}.</li>
  <li>Scores $QK^\top/\sqrt{32}$ → causal mask → softmax → weighted sum of $V$ → concat heads → $W_O$. <b>Add</b> to the stream.</li>
  <li>RMSNorm again → ${T('swiglu')} MLP ($128 \to ${c.d_ff} \to 128$). <b>Add</b> to the stream.</li>
  </ol></li>
<li><b>Final norm + unembed:</b> $h_t E^\top$ gives ${c.vocab_size} ${T('logit', 'logits')} per position. Shape: $[T, ${c.vocab_size}]$.</li>
<li><b>Predict:</b> ${T('softmax')} over the <i>last</i> position's logits gives the next-token distribution. Sample one token, append it, and repeat (next chapter).</li>
</ol>
<p>Notice that every position gets a prediction, not only the last. At ${T('inference')} time we use only the last one. In training, all $T$ predictions are scored at once, so
one ${T('forward')} on a 128-token sequence produces 128 training examples, all computed in parallel in one pass. A ${T('rnn', 'recurrent neural network (RNN)')}
also makes a prediction at every position, but it must step through the positions one after another. That parallelism is a large part of why transformers replaced RNNs.</p>
</div>
<pre><code># llm/model.py, GPT.forward (trimmed)
x = self.embed(idx)                              # [B, T, d]
for blk in self.blocks:
    x = x + blk.attn(blk.attn_norm(x), cos, sin) # attention writes into the stream
    x = x + blk.mlp(blk.mlp_norm(x))             # MLP writes into the stream
logits = self.norm(x) @ self.embed.weight.T      # tied unembedding: [B, T, vocab]</code></pre>
${callout('', 'Why “residual”?', `Each sub-layer computes a <i>change</i> $\\Delta x$ and adds it: $x \\leftarrow x + f(x)$. Nothing is overwritten, so information from the embedding can
travel untouched to the top, and gradients flow straight down the same path during training. Deep networks without these skip connections (He et al., 2015) were notoriously hard to train.`)}
${callout('modern', 'In production · 2026', `A frontier forward pass has the same shape with bigger numbers: ~36–120 blocks, $d \\approx 3{,}000$–$16{,}000$ (${T('moe')} models are often comparatively narrow), vocabularies of ~130k–260k, and MoE MLPs.
DeepSeek-V4 also widens the single residual stream into 4 parallel streams mixed by learned constrained matrices ("manifold-constrained hyper-connections").`)}
${codeRef('llm/model.py: GPT.forward(trace=True), GPT.logit_lens() · llm/server.py: /api/trace')}
${deeper([
  ['A Mathematical Framework for Transformer Circuits', 'https://transformer-circuits.pub/2021/framework/index.html', 'where the "residual stream" view comes from'],
  ['interpreting GPT: the logit lens', 'https://www.lesswrong.com/posts/AcKRB8wDpdaN6v6ru/interpreting-gpt-the-logit-lens', 'nostalgebraist 2020'],
  ['LLM Visualization (bbycroft.net)', 'https://bbycroft.net/llm', 'a stunning 3-D walk through nanoGPT, a great companion to this chapter'],
  ['Transformer Explainer', 'https://poloclub.github.io/transformer-explainer/', 'interactive GPT-2 in the browser (Georgia Tech)'],
  ['Deep Residual Learning', 'https://arxiv.org/abs/1512.03385', 'He et al. 2015'],
])}
`;
    if (!hasModel()) { root.querySelector('#w-3d').append(h(`<div class="empty">Train a model in the <a href="#/lab">Training Lab</a> to see this.</div>`)); return; }
    const w = widget('The model, live', 'Type a prompt, pick a checkpoint, press ▶ to watch the forward pass flow upward. Click any plate to inspect that vector.');
    root.querySelector('#w-3d').append(w.el);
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
  },
};
