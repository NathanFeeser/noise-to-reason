import { T } from '../glossary.js';
import { html, h, callout, deeper, codeRef, widget, ckptTimeline, esc, vis, tldr, recap, aside, formula, src, roadmap, onDispose } from '../ui.js';
import { get, hasModel, checkpoints } from '../api.js';
import { embed3d, KIND_COLORS } from '../viz/embed3d.js';

export default {
  async render(root) {
    root.innerHTML = html`
<div class="kicker">Chapter 2 · Part I</div>
<h1>Tokens → vectors</h1>
<p class="lede">Token 412 means nothing on its own. The model's first move is to swap each ID for a learned list of 128 numbers.</p>
${roadmap('embeddings')}
${tldr([
  `Each token ID is replaced by a vector of 128 numbers, its ${T('embedding')}. It is a simple table lookup.`,
  'The numbers start random. Training moves them so that tokens used in similar ways end up close together.',
  `That vector is the start of the ${T('residual')}, the running "scratchpad" every later layer reads and writes.`,
  'The same table is reused at the very end to turn the final vector back into a score for every token.',
])}
<div class="prose">
<h2>The embedding table</h2>
<p>Picture a spreadsheet with one row per token and 128 columns. That is the embedding table. Ours has 516 rows × 128 columns = 66,048 ${T('param', 'parameters')}.</p>
<p>To embed a token, read its row. Nothing more.</p>
</div>
${formula({
  say: 'The vector for a token is the row of the table at that token\'s ID.',
  tex: html`x_t = E[\,\text{id}_t\,]`,
  where: [
    [html`E`, 'the embedding table: 516 rows (one per token), 128 columns'],
    [html`\text{id}_t`, 'the integer ID of the token at position <i>t</i> in the text'],
    [html`x_t`, `the 128 numbers that now stand for that token. 128 is our ${T('d_model')}`],
  ],
  code: ['llm/model.py', 'GPT.forward', { from: 'x = self.embed(idx)', to: 'x = self.embed(idx)' }],
})}
<div class="prose">
<p>The rows start as small random numbers. ${T('gd')} then adjusts them like any other weight. Nobody tells the model what "cow" means: its row simply drifts to wherever it helps predict the next token.</p>
<h2>Geometry is meaning</h2>
<p>After training, tokens used in similar contexts have vectors that point in similar directions. We measure "points the same way" with <b>cosine similarity</b>: 1 means the same direction, 0 means unrelated, −1 means opposite.</p>
</div>
${formula({
  say: 'Multiply the two vectors entry by entry and add up. Then divide by both lengths, so only direction counts, not size.',
  tex: html`\cos(a,b) = \frac{a\cdot b}{\lVert a\rVert\,\lVert b\rVert}`,
  where: [
    [html`a \cdot b`, `the ${T('dot')}: $a_1b_1 + a_2b_2 + \\dots + a_{128}b_{128}$`],
    [html`\lVert a\rVert`, 'the length of $a$: the square root of the sum of its squared entries'],
  ],
})}
<p class="lead-in"><b>Watch meaning appear.</b> Each dot is one token. Scrub the timeline through ${T('pretraining')}, from random noise at step 0 to the final model.</p>
<div id="w-embed"></div>
<div class="try"><span class="box-label">Try this</span><ul>
<li>Start at step 0: a tight ball with no structure. (Each vector is about 7× shorter than at the end; tick "auto-zoom" to enlarge it.)</li>
<li>Step forward a few hundred ${T('step', 'steps')}. Digits, colors, names and animals pull into their own neighborhoods.</li>
<li>Press <b>cow</b>, <b>red</b>, <b>7</b> or <b>Mia</b> beside the picture (or click any point) and read the neighbor list. Click the point again, click empty space, or press Esc to clear.</li>
</ul></div>
<div class="prose">
<p><b>Why do neighborhoods form?</b> Tokens that appear in the same contexts receive the same gradient pushes, so they move together.</p>
<p><b>How to read the picture honestly.</b> The plot squashes 128 dimensions down to 3 using ${T('pca')}. The three axes are the directions along which the <i>final pretraining checkpoint's</i> embeddings vary most. Every other checkpoint is drawn on those same fixed axes, so any motion you see is the table changing, not the camera. The origin is the average embedding, and the faint box marks the extent of the final cloud.</p>
</div>
${aside('Caveat', 'The 3-D picture shows only 3 of 128 dimensions', `<p>PCA keeps the 3 directions of greatest variance and throws the rest away. Here those 3 axes capture only about 16% of the variance (the percentages are printed on the axes). So distances in the picture are only a hint: two points that look close may not be.</p>
<p>The neighbor list on the right uses all 128 dimensions. It is the trustworthy view.</p>
<p>Real models also use ${T('superposition')}: they pack many more "features" than they have dimensions into nearly-orthogonal directions.</p>`)}
${aside('Curiosity', 'The tokens that never appear', `<p>Our vocabulary has 516 tokens, but about 130 of the plotted ones <b>never occur</b> in the training text: capital letters the stories never use, symbols like <code>#</code> or <code>~</code>, three of the special tokens, and BPE pieces that are always swallowed by a longer merge (e.g. <code>·sai</code> inside <code>·said</code>).</p>
<p>These rows never get the "be more likely here" signal. With ${T('tied')} embeddings they only ever get "be less likely here" from every ${T('softmax')}, the same push for all of them, and the optimizer's normalized steps move them in near-lockstep. They end up collapsed onto one spot, with cosine similarity ≈ 1 to each other.</p>
<p>They are hidden by default. Tick the box to see them in grey: at step 0 they sit inside the cloud, and by the end they have drifted together to one labeled spot well outside the box (the view zooms out to show it).</p>
<p>Real LLMs have the same problem: so-called under-trained or "glitch" tokens such as <code>SolidGoldMagikarp</code>, which made early GPT models behave bizarrely.</p>`)}
<div class="prose">
<h2>Where does position come in?</h2>
<p>Not here. The vector $x_t$ says <i>what</i> the token is, not <i>where</i> it is.</p>
<p>GPT-2 added a second learned table of position vectors at this point. Modern models don't. Ours, like Llama, Qwen, Gemma and DeepSeek, injects position inside attention with ${T('rope')}. You'll see that in the next chapter.</p>
<h2>The same table, used backwards at the end</h2>
<p>The vector $x_t$ is the first value of the residual stream: the 128-number scratchpad for position $t$ that every layer reads from and adds to.</p>
<p>At the top of the network, the final vector has to become a score for each of the 516 tokens. We reuse the embedding table for that (this reuse is what "tied embeddings" means).</p>
</div>
${formula({
  say: 'A token\'s score is the dot product of the final vector with that token\'s embedding. Pointing toward a token\'s row means predicting it.',
  tex: html`\text{score of token } j \;=\; h_t \cdot E[j]`,
  where: [
    [html`h_t`, 'the final 128-number vector at position <i>t</i>, after all the layers'],
    [html`E[j]`, 'row <i>j</i> of the same embedding table used at the start'],
  ],
  note: `Doing this for all 516 rows at once is the matrix product $h_t E^\\top$. The 516 scores are called ${T('logit', 'logits')}.`,
  code: ['llm/model.py', 'GPT.unembed'],
})}
<div class="prose">
<p>So "predict cow" literally means "end with a vector that points toward cow's embedding."</p>
</div>
${recap([
  'An embedding is a learned row of 128 numbers per token. Looking it up is the model\'s first step.',
  'Training arranges the rows so that similar tokens point in similar directions.',
  'The embedding carries no position. That is added inside attention.',
  'The same table turns the final vector back into scores: predicting a token means pointing at its row.',
], `each vector so far knows only about its own token. <a href="#/attention">Attention</a> is how tokens share information with each other.`)}
${deeper([
  ['3Blue1Brown: Transformers, the tech behind LLMs', 'https://www.3blue1brown.com/lessons/gpt', 'the word-embedding section is beautiful'],
  ['The Illustrated Word2vec', 'https://jalammar.github.io/illustrated-word2vec/', 'Jay Alammar, on where the idea of learned word vectors came from'],
  ['Efficient Estimation of Word Representations (word2vec)', 'https://arxiv.org/abs/1301.3781', 'Mikolov et al. 2013'],
  ['Fishing for Magikarp: Automatically Detecting Under-trained Tokens', 'https://arxiv.org/abs/2405.05417', 'Land & Bartolo 2024: never-seen tokens in real LLMs'],
  ['Toy Models of Superposition', 'https://transformer-circuits.pub/2022/toy_model/index.html', 'Anthropic 2022: how networks fit more features than dimensions'],
])}
`;
    if (!hasModel()) return;
    await embeddingsWidget(root.querySelector('#w-embed'));
  },
};

export async function embeddingsWidget(el) {
    const w = widget('Token embeddings in 3-D, through pretraining', 'Pick a checkpoint. Drag to orbit, scroll to zoom. Click a point to list its nearest neighbors (cosine similarity in all 128 dimensions); click it again, or click empty space, to clear.');
    el.append(w.el);
    const legend = Object.entries(KIND_COLORS).map(([k, c]) => `<span><i style="background:${c};width:9px;height:9px;border-radius:50%"></i>${k}</span>`).join('');
    const pre = checkpoints('pretrain');
    let cur = pre[pre.length - 1]?.id, picked = null, viz = null, last = null;
    const tl = ckptTimeline({ stages: ['pretrain'], value: cur, onChange: (id) => load(id) });
    const opts = h(`<div class="row" style="margin-top:8px;font-size:13px">
      <label class="ctl"><input type="checkbox" class="unused"> <span class="unused-lbl">show never-seen tokens</span></label>
      <label class="ctl"><input type="checkbox" class="zoom"> <span class="zoom-lbl">auto-zoom to this checkpoint's size</span></label></div>`);
    const box = h(`<div class="grid2" style="grid-template-columns: 1fr 260px"></div>`);
    const hudOut = h(`<div class="embed-hud" style="font-size:13px;color:var(--muted);margin:2px 0 8px;line-height:1.5"></div>`);
    const v3 = h(`<div class="viz3d" style="height:520px"><div class="legend chart-legend">${legend}<span><i style="background:#475569;width:9px;height:9px;border-radius:50%"></i>never seen</span></div></div>`);
    const side = h(`<div class="side-panel"><h5>Nearest neighbors</h5>
      <div class="row quick" style="gap:6px;margin-bottom:8px">${['cow', 'red', '7', 'Mia'].map(t => `<button class="small" data-word="${t}">${t}</button>`).join('')}<button class="small clear" style="margin-left:auto" hidden>✕ clear</button></div>
      <div class="nb" style="font-family:var(--mono);font-size:13px"></div><input type="text" style="min-width:0;width:100%;margin-top:8px" placeholder="or type a word, then Enter"></div>`);
    box.append(v3, side);
    w.body.append(tl, opts, hudOut, box);
    const nb = side.querySelector('.nb'), hud = hudOut;
    const clearBtn = side.querySelector('.clear'), wordBox = side.querySelector('input');
    const NB_HINT = 'Click a point in the picture, or one of the tokens above.';
    function clearPick() {
      picked = null; viz?.highlight([]);
      nb.textContent = NB_HINT; clearBtn.hidden = true; wordBox.value = '';
      side.querySelectorAll('.quick [data-word]').forEach(b => b.classList.remove('on'));
    }
    nb.textContent = NB_HINT;
    clearBtn.onclick = clearPick;
    side.querySelectorAll('.quick [data-word]').forEach(b => { b.onclick = () => neighbors({ word: b.dataset.word }); });
    const onKey = (e) => { if (e.key === 'Escape' && picked != null) clearPick(); };
    document.addEventListener('keydown', onKey);
    onDispose(() => document.removeEventListener('keydown', onKey));  // explanation sits above the canvas so it never covers the axes
    const zoomBox = opts.querySelector('.zoom'), unusedBox = opts.querySelector('.unused');
    async function neighbors(q) {
      try {
        const r = await get('/api/neighbors', { ...q, ckpt: cur, k: 12 });
        picked = r.id;
        nb.innerHTML = `<div style="margin-bottom:6px">token <b>${vis(r.token)}</b>${r.seen_in_training ? '' : ' <span style="color:var(--bad)">(never seen in training)</span>'}</div>` +
          r.neighbors.map(n => `<div style="display:flex;justify-content:space-between"><span>${vis(n.text)}</span><span style="color:var(--muted)">${n.cos.toFixed(2)}</span></div>`).join('');
        viz?.highlight([r.id, ...r.neighbors.map(n => n.id)], r.id);
        clearBtn.hidden = false;
        side.querySelectorAll('.quick [data-word]').forEach(b => b.classList.toggle('on', b.dataset.word === r.token.trim()));
      } catch (e) {
        picked = null; clearBtn.hidden = true;
        nb.innerHTML = `<div style="color:var(--bad);font-family:var(--sans)">${esc(e.message)}</div>`;
        viz?.highlight([]);
      }
    }
    side.querySelector('input').addEventListener('change', (e) => { const v = e.target.value.trim(); if (v) neighbors({ word: v }); else clearPick(); });
    // auto-zoom: center on THIS checkpoint's average (seen tokens) and scale its cloud to fill the box
    function viewOf(r) {
      if (!zoomBox.checked && !r._force) return { zoom: 1, center: [0, 0, 0] };
      const used = r.points.filter(p => p.used);
      const c = [0, 1, 2].map(a => used.reduce((s, p) => s + p.xyz[a], 0) / used.length);
      const ext = Math.max(...used.flatMap(p => p.xyz.map((v, a) => Math.abs(v - c[a])))) || 1;
      return { zoom: 1 / ext, center: c };
    }
    function drawHud(r) {
      const pct = r.explained_var.reduce((a, b) => a + b, 0) * 100;
      const v = viewOf(r);
      hud.innerHTML = `Origin = average embedding of the final checkpoint · axes = its top-3 PCA directions (together ${pct.toFixed(0)}% of the variance) · units are relative.<br>
        This checkpoint: mean ‖embedding‖ = ${r.mean_norm.toFixed(2)}; its cloud reaches ${(100 * r.spread).toFixed(0)}% as far as the final one.` +
        (zoomBox.checked ? `<br><b>Auto-zoom on:</b> re-centered on this checkpoint's own average and enlarged ${v.zoom.toFixed(1)}×, so positions are not comparable across checkpoints.` : '');
      opts.querySelector('.unused-lbl').textContent = `show ${r.n_unused} never-seen tokens (grey)`;
      // the reference is the final checkpoint, so the enlargement shrinks toward 1× as training spreads the cloud out
      const zf = viewOf({ ...r, _force: true }).zoom;
      opts.querySelector('.zoom-lbl').textContent = zf < 1.05
        ? `auto-zoom (×${zf.toFixed(1)} here: this checkpoint's cloud is already about full size)`
        : `auto-zoom to this checkpoint's size (×${zf.toFixed(1)} here)`;
      const spot = unusedBox.checked && viz?.unusedSpot();
      if (spot) {
        const dist = Math.hypot(...spot);
        const a = spot.map(Math.abs).indexOf(Math.max(...spot.map(Math.abs)));
        hud.innerHTML += `<br><b>Never-seen tokens:</b> ` + (dist > 1
          ? `all ${r.n_unused} sit on one labeled spot ${dist.toFixed(1)}× the box's half-width from the origin, out along ${spot[a] < 0 ? '−' : '+'}PC${a + 1}; the view zoomed out to include it.`
          : `still mixed into the cloud (grey). Step forward and watch them drift off together.`);
      }
    }
    async function load(id) {
      cur = id;
      const r = await get('/api/embeddings', { ckpt: id });
      last = r;
      if (!viz) {
        viz = embed3d(v3, r.points, { onPick: (p) => neighbors({ id: p.id }), onClear: clearPick, explainedVar: r.explained_var });
        viz.update(r.points, viewOf(r));
        viz.setShowUnused(unusedBox.checked);
      } else viz.update(r.points, viewOf(r));
      drawHud(r);
      if (picked != null) neighbors({ id: picked });
    }
    zoomBox.addEventListener('change', () => { if (last) { viz.setView(viewOf(last)); drawHud(last); } });
    unusedBox.addEventListener('change', () => { viz?.setShowUnused(unusedBox.checked); if (last) drawHud(last); });
    await load(cur);
}
