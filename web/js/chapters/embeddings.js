import { T } from '../glossary.js';
import { html, h, callout, deeper, codeRef, widget, ckptTimeline, esc, vis } from '../ui.js';
import { get, hasModel, checkpoints } from '../api.js';
import { embed3d, KIND_COLORS } from '../viz/embed3d.js';

export default {
  async render(root) {
    root.innerHTML = html`
<div class="kicker">Chapter 2 · Part I</div>
<h1>Tokens → vectors</h1>
<p class="lede">Token 412 means nothing on its own. The model's first move is to swap each ID for a learned list of 128 numbers,
and training arranges those lists so that similar tokens end up near each other.</p>
<div class="prose">
<h2>The embedding table</h2>
<p>An ${T('embedding')} table is a matrix $E$ with one row per vocabulary token and ${T('d_model')} columns. For us that is $516 \times 128 = 66{,}048$
${T('param', 'parameters')}. Embedding token $i$ simply reads row $i$:</p>
<div class="mathbox">$$x_t = E[\,\text{id}_t\,] \in \mathbb{R}^{d}, \qquad d = 128$$</div>
<p>Mathematically this is a one-hot vector (all zeros except a 1 at position $\text{id}_t$) times $E$, but nobody computes it that way: it's an array lookup. The rows start as small random numbers,
and ${T('gd')} adjusts them like any other weight. Nobody tells the model what "cow" means. Its row drifts wherever it helps predict the next token.</p>
<h2>Geometry is meaning</h2>
<p>Two vectors are "similar" when they point the same way, measured by cosine similarity (a normalized ${T('dot')}):</p>
<div class="mathbox">$$\cos(a,b) = \frac{a\cdot b}{\lVert a\rVert\,\lVert b\rVert} = \frac{\sum_i a_i b_i}{\sqrt{\sum_i a_i^2}\sqrt{\sum_i b_i^2}}$$</div>
<p>Below, every token's 128-D vector is squashed to 3-D with ${T('pca')}. The three axes are the three directions along which the <i>final pretraining checkpoint's</i>
embeddings vary most, and every other checkpoint is projected onto those same fixed axes, so motion you see is the table changing, not the camera.
The origin is the average embedding, and the faint box is the extent of the final checkpoint's cloud. Scrub through ${T('pretraining')} with the timeline.
At step 0 the rows are small random numbers: a tight ball with no structure (each vector is about 7× shorter than at the end; tick "auto-zoom" to enlarge it).
Within a few hundred ${T('step', 'steps')} the digits, colors, names and animals pull into their own neighborhoods,
because tokens that appear in the same contexts get the same gradient pushes.</p>
</div>
<div id="w-embed"></div>
${callout('', 'Only 3 of 128 dimensions', `PCA keeps the 3 directions of greatest variance and throws the rest away. Here those 3 axes capture only about 16% of the variance
(the percentages are printed on the axes), so distances in the picture are only a hint, and two points that look close may not be.
The neighbor list on the right uses all 128 dimensions, and is the trustworthy view: try <code>cow</code>, <code>red</code>, <code>7</code> or <code>Mia</code>. Real models also use ${T('superposition')}: they pack many more "features" than they have dimensions into nearly-orthogonal directions.`)}
${callout('', 'The tokens that never appear', `Our vocabulary has 516 tokens, but about 130 of the plotted ones <b>never occur</b> in the training text: capital letters the stories never use,
symbols like <code>#</code> or <code>~</code>, three of the special tokens, and BPE pieces that are always swallowed by a longer merge (e.g. <code>·sai</code> inside <code>·said</code>).
These rows never get the "be more likely here" signal. With ${T('tied')} embeddings they only ever get "be less likely here" from every ${T('softmax')}, the same push for all of them,
and the optimizer's normalized steps move them in near-lockstep. They end up collapsed onto one spot, with cosine similarity ≈ 1 to each other.
They are hidden by default. Tick the box to see them in grey: at step 0 they sit inside the cloud, and by the end they have drifted together to one labeled spot well outside the box (the view zooms out to show it). Real LLMs have the same problem: so-called under-trained or "glitch" tokens such as <code>SolidGoldMagikarp</code>,
which made early GPT models behave bizarrely.`)}
<div class="prose">
<h2>Where does position come in?</h2>
<p>GPT-2 added a second learned table of <i>position</i> vectors to each token embedding. Modern models don't. Our model, like Llama, Qwen, Gemma and DeepSeek,
injects position inside attention with ${T('rope')}, which you'll see in the next chapter. So the vector $x_t$ that starts up the network
carries only <i>what</i> the token is, not <i>where</i> it is.</p>
<h2>The residual stream starts here</h2>
<p>That vector $x_t$ is the first value of the ${T('residual')}: the 128-number "scratchpad" for position $t$ that every layer reads from and adds to.
At the very end, the same table $E$ is reused (${T('tied')}) to turn the final vector back into scores over the vocabulary:</p>
<div class="mathbox">$$\text{logits}_t = h_t\, E^{\top} \quad\Rightarrow\quad \text{score of token } j = h_t \cdot E[j]$$</div>
<p>So "predict cow" literally means "end with a vector that points toward cow's embedding."</p>
</div>
${codeRef('llm/model.py: GPT.embed, GPT.unembed() · llm/server.py: /api/embeddings')}
${deeper([
  ['3Blue1Brown: Transformers, the tech behind LLMs', 'https://www.3blue1brown.com/lessons/gpt', 'the word-embedding section is beautiful'],
  ['The Illustrated Word2vec', 'https://jalammar.github.io/illustrated-word2vec/', 'Jay Alammar, on where the idea of learned word vectors came from'],
  ['Efficient Estimation of Word Representations (word2vec)', 'https://arxiv.org/abs/1301.3781', 'Mikolov et al. 2013'],
  ['Fishing for Magikarp: Automatically Detecting Under-trained Tokens', 'https://arxiv.org/abs/2405.05417', 'Land & Bartolo 2024: never-seen tokens in real LLMs'],
  ['Toy Models of Superposition', 'https://transformer-circuits.pub/2022/toy_model/index.html', 'Anthropic 2022: how networks fit more features than dimensions'],
])}
`;
    if (!hasModel()) return;
    const w = widget('Token embeddings in 3-D, through pretraining', 'Pick a checkpoint. Drag to orbit, scroll to zoom, click a point to list its nearest neighbors (cosine similarity in all 128 dimensions).');
    root.querySelector('#w-embed').append(w.el);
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
    const side = h(`<div class="side-panel"><h5>Nearest neighbors</h5><div class="nb" style="font-family:var(--mono);font-size:13px">Click a point, or type a word from the stories:</div><input type="text" style="min-width:0;width:100%;margin-top:8px" placeholder="e.g. cow, red, 7, Mia, then Enter"></div>`);
    box.append(v3, side);
    w.body.append(tl, opts, hudOut, box);
    const nb = side.querySelector('.nb'), hud = hudOut;  // explanation sits above the canvas so it never covers the axes
    const zoomBox = opts.querySelector('.zoom'), unusedBox = opts.querySelector('.unused');
    async function neighbors(q) {
      try {
        const r = await get('/api/neighbors', { ...q, ckpt: cur, k: 12 });
        picked = r.id;
        nb.innerHTML = `<div style="margin-bottom:6px">token <b>${vis(r.token)}</b>${r.seen_in_training ? '' : ' <span style="color:var(--bad)">(never seen in training)</span>'}</div>` +
          r.neighbors.map(n => `<div style="display:flex;justify-content:space-between"><span>${vis(n.text)}</span><span style="color:var(--muted)">${n.cos.toFixed(2)}</span></div>`).join('');
        viz?.highlight([r.id, ...r.neighbors.map(n => n.id)], r.id);
      } catch (e) {
        nb.innerHTML = `<div style="color:var(--bad);font-family:var(--sans)">${esc(e.message)}</div>`;
        viz?.highlight([]);
      }
    }
    side.querySelector('input').addEventListener('change', (e) => { const v = e.target.value.trim(); if (v) neighbors({ word: v }); else { picked = null; viz?.highlight([]); } });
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
        viz = embed3d(v3, r.points, { onPick: (p) => neighbors({ id: p.id }), explainedVar: r.explained_var });
        viz.update(r.points, viewOf(r));
        viz.setShowUnused(unusedBox.checked);
      } else viz.update(r.points, viewOf(r));
      drawHud(r);
      if (picked != null) neighbors({ id: picked });
    }
    zoomBox.addEventListener('change', () => { if (last) { viz.setView(viewOf(last)); drawHud(last); } });
    unusedBox.addEventListener('change', () => { viz?.setShowUnused(unusedBox.checked); if (last) drawHud(last); });
    await load(cur);
  },
};
