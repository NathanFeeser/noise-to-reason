import { T } from '../glossary.js';
import { html, h, callout, deeper, codeRef, widget, lineChart, smooth, esc, vis, slider } from '../ui.js';
import { get, post, hasModel, checkpoints, state } from '../api.js';

// Centered moving average whose window grows with the step, so the fast early drop isn't smeared (an
// exponential moving average lags far behind there and would plot train loss above validation loss).
function centered(y) {
  return y.map((_, i) => {
    const w = Math.min(25, Math.floor(i / 4));
    let s = 0, n = 0;
    for (let j = Math.max(0, i - w); j <= Math.min(y.length - 1, i + w); j++) { s += y[j]; n++; }
    return s / n;
  });
}

export default {
  async render(root) {
    root.innerHTML = html`
<div class="kicker">Chapter 9 · Part II</div>
<h1>Pretraining: from gibberish to fluency</h1>
<p class="lede">Run the training step from the last chapter 2,500 times on 10 million ${T('token', 'tokens')}. This chapter shows what changes along the way, and how the same recipe scales to the trillions of tokens behind frontier models.</p>
<div class="prose">
<h2>The objective is just next-token prediction</h2>
<p>${T('pretraining')} minimizes ${T('ce')} on raw text, nothing more. No labels, no instructions, no notion of "question" or "answer". Yet to predict well, a model has to pick up spelling,
grammar, facts, ${T('icl')} and some reasoning, because all of those make the next token more predictable. The result is a ${T('base_model')}: an excellent continuer of text.</p>
<h2>Our data: TinyWorld</h2>
<p>We generate 60,000 tiny documents from templates: stories ("Mia had a red ball…"), facts ("A cow says moo."), and sums ("23 + 45 = 68."), about 2.2M tokens in total.
The world is small but consistent, so a model this size can actually learn it in a few minutes. Every ${T('step')} trains on 32 random 128-token windows (4,096 tokens).</p>
</div>
<div id="w-corpus"></div>
<div id="w-curves"></div>
<div id="w-time"></div>
<div id="w-compare"></div>
<div class="prose">
<h2>What gets learned, and in what order</h2>
<p>Scrub the checkpoints above and you'll see roughly this sequence (exact steps vary from run to run):</p>
<ol>
<li><b>Step 0:</b> random tokens. The loss ≈ $\ln 516 \approx 6.25$ ${T('nat', 'nats')}, the uniform-guess baseline (every one of the 516 tokens equally likely).</li>
<li><b>~10–25 steps:</b> token frequencies. Spaces, "the" and periods become likely, but there is no word order yet.</li>
<li><b>~40–60 steps:</b> local grammar. "went to the park" appears, but facts get mixed up ("The frog said quack").</li>
<li><b>~100–300 steps:</b> facts and consistent stories (a cow says moo, the sky is blue).</li>
<li><b>~800–2,500 steps:</b> arithmetic. Some sums come out right around step 800, but "23 + 45 =" is still wrong at step 1,200 (69) and first right at 1,800.
Sums need actual computation, not just recall.</li>
</ol>
<p>Easy statistics come first and hard computation comes last. Large models show the same broad pattern over trillions of tokens.</p>

<h2>Scaling laws: planning a real run</h2>
<p>Pretraining is expensive, so labs predict results before spending the money. ${T('scaling_laws')} find that loss falls as a smooth power law in model size $N$ (parameters),
data $D$ (tokens) and compute $C$. A forward + backward pass costs about 6 ${T('flops')} per parameter per token:</p>
<div class="mathbox">$$C \approx 6\,N\,D \qquad\qquad \mathcal{L}(N, D) \approx E + \frac{A}{N^{\alpha}} + \frac{B}{D^{\beta}}\quad(\text{Hoffmann et al. 2022})$$</div>
<p>${T('chinchilla')} showed that, for a fixed compute budget, $N$ and $D$ should grow together at roughly <b>20 tokens per parameter</b>. Modern models deliberately "overtrain" far past that
(Llama 3 8B saw ~15T tokens, almost 2,000 per parameter), because a smaller model trained longer is cheaper to <i>serve</i> to millions of users.</p>
</div>
<div id="w-scale"></div>
<div class="prose">
<h2>How the frontier does it (2025–2026)</h2>
<ul>
<li><b>Data is most of the work.</b> Web crawls (Common Crawl) are extracted, language-filtered, ${T('dedup', 'deduplicated')} and quality-filtered by small classifier models
(FineWeb-Edu, ${T('dclm')}). A growing share is ${T('synthetic')}: web pages rephrased by other ${T('llm', 'LLMs')} into cleaner Q&A or textbook style (Nemotron-CC). Frontier token budgets in 2026 are around <b>15–45 trillion</b>
(Qwen3: 36T; DeepSeek-V4: 32–33T; DeepSeek-V4.1-Flash: 45T).</li>
<li><b>Curricula.</b> Training ends with ${T('midtraining')}: as the learning rate decays, the mix shifts toward high-quality math, code, reasoning and agent transcripts. Context length is
extended in stages (DeepSeek-V4: 4K → 16K → 64K → 1M tokens), with ${T('rope')} rescaling such as ${T('yarn')}.</li>
<li><b>Optimizers & precision.</b> ${T('adamw')} is still common, and ${T('muon')} has spread since Kimi K2 (2025) showed it stable at trillion-parameter scale. ${T('fp8')} matrix multiplies are increasingly common, and ${T('fp4')} training has begun.</li>
<li><b>Schedules.</b> ${T('wsd')} or warmup + constant + short decay, so checkpoints can be branched and data mixes tested cheaply.</li>
</ul>
</div>
${callout('modern', 'Want to try a real (small) run?', `Karpathy's <a href="https://github.com/karpathy/nanochat" target="_blank">nanochat</a> trains a GPT-2-grade chat model end to end on one node of eight NVIDIA H100 ${T('gpu', 'GPUs')} in about 2 hours (roughly 50 USD),
using Muon and the 2026 ClimbMix data mix, and keeps a leaderboard of "time to GPT-2". Hugging Face's <a href="https://huggingface.co/spaces/HuggingFaceTB/smol-training-playbook" target="_blank">Smol Training Playbook</a>
documents every decision behind training SmolLM3, including the failures.`)}
${codeRef('llm/data.py: pretrain_corpus() · llm/pipeline.py: Run.pretrain()')}
${deeper([
  ['FineWeb: decanting the web for the finest text data', 'https://huggingface.co/spaces/HuggingFaceFW/blogpost-fineweb-v1', 'how a 15T-token web dataset is built'],
  ['Training Compute-Optimal LLMs (Chinchilla)', 'https://arxiv.org/abs/2203.15556', 'Hoffmann et al. 2022'],
  ['Scaling Laws for Neural Language Models', 'https://arxiv.org/abs/2001.08361', 'Kaplan et al. 2020'],
  ['The Smol Training Playbook', 'https://huggingface.co/spaces/HuggingFaceTB/smol-training-playbook', 'Hugging Face 2025: a full, honest account of a modern pretraining run'],
  ['OLMo 3 / Dolma 3', 'https://arxiv.org/abs/2512.13961', 'AI2: a fully open model with open data, code and checkpoints'],
  ['Nemotron-CC: synthetic rephrasing at scale', 'https://arxiv.org/abs/2412.02595', 'NVIDIA 2024'],
  ['Stanford CS336', 'https://cs336.stanford.edu/', 'lectures on data, scaling and systems'],
])}
`;
    scaleWidget(root.querySelector('#w-scale'));
    if (!hasModel()) return;
    const hist = (await get('/api/history')).pretrain;
    // corpus
    const wc = widget('A peek at the training corpus', 'The first documents of TinyWorld, exactly as the tokenizer and model see them (each starts with <|bos|>).');
    root.querySelector('#w-corpus').append(wc.el);
    const docs = (await get('/api/corpus_sample', { n: 8 })).docs;
    wc.body.append(h(`<div class="samples">${docs.map(d => `<div class="sample"><span class="p">&lt;|bos|&gt;</span>${esc(d)}</div>`).join('')}</div>`));
    // curves
    if (hist) {
      const dev = hist.device === 'mps' ? 'the Apple GPU (MPS, Metal Performance Shaders)' : 'the CPU (the computer\'s main processor)';
      const wl = widget('Loss curves', `Training loss (centered moving average, with the raw per-step values faint behind it) and validation loss on held-out text the model never trains on, over ${hist.step.length} steps. Trained on ${dev}.`);
      root.querySelector('#w-curves').append(wl.el);
      const u = Math.log(516);
      const train = centered(hist.loss);
      wl.body.append(lineChart({ height: 280, xlabel: 'step', ylabel: 'cross-entropy (nats)', ymin: 0, ymax: 6.6, series: [
        { name: 'train (raw)', x: hist.step, y: hist.loss, color: '#5cc8ff', opacity: 0.18, width: 1 },
        { name: 'train loss', x: hist.step, y: train, color: '#5cc8ff', width: 2 },
        { name: 'validation', x: hist.val_step, y: hist.val, color: '#ff9f43', dots: true },
      ], hlines: [{ y: u, label: 'uniform guess: ln 516 ≈ 6.25', color: '#93a0b6', dash: '2 5' }] }));
      wl.body.append(h(`<div style="font-size:13px;color:var(--muted);margin-top:10px">Learning-rate multiplier (${T('wsd')} schedule): warmup, a long constant phase, then a decay over the last 25%:</div>`));
      wl.body.append(lineChart({ height: 130, xlabel: 'step', ylabel: 'lr ÷ peak', ymin: 0, ymax: 1.05, series: [{ name: 'lr ÷ peak', x: hist.step, y: hist.lr, color: '#9b8cff', width: 1.6 }] }));
      wl.body.append(h(`<div style="font-size:13px;color:var(--muted);margin-top:10px">Log-scale step axis (most learning happens in the first few % of steps):</div>`));
      wl.body.append(lineChart({ height: 200, logx: true, xlabel: 'step + 1 (log scale)', ylabel: 'train loss', ymin: 0, series: [{ name: 'train loss', x: hist.step.map(s => s + 1), y: train, color: '#5cc8ff', width: 2 }] }));
    }
    // time travel
    const wt = widget('Time travel: the same prompts at every checkpoint', 'Sampled at temperature 0.8 (see Logits & sampling) with a fixed random seed, so differences come from the weights alone.');
    root.querySelector('#w-time').append(wt.el);
    const cks = checkpoints('pretrain');
    let idx = 0;
    const out = h(`<div class="samples" style="margin-top:12px"></div>`);
    const lab = h(`<div style="font-family:var(--mono);font-size:13px;color:var(--muted)"></div>`);
    const draw = () => {
      const c = cks[idx];
      lab.innerHTML = `checkpoint <b style="color:var(--text)">step ${c.step}</b> · ${(c.tokens_seen / 1e6).toFixed(2)}M tokens seen · validation loss ${c.val_loss.toFixed(3)}`;
      out.innerHTML = c.samples.map(s => `<div class="sample"><span class="p">${esc(s.prompt)}</span><span class="c">${esc(s.completion)}</span></div>`).join('');
    };
    const sl = slider({ label: 'checkpoint', min: 0, max: cks.length - 1, value: 0, fmt: (v) => `step ${cks[v].step}`, onInput: (v) => { idx = v; draw(); } });
    const play = h(`<button class="small">▶ animate</button>`);
    play.onclick = async () => { for (let i = 0; i < cks.length; i++) { idx = i; sl.set(i); draw(); await new Promise(r => setTimeout(r, 900)); } };
    const r1 = h(`<div class="row"></div>`); r1.append(sl, play, lab);
    wt.body.append(r1, out); draw();
    // compare
    const wq = widget('Your prompt, through all of pretraining', 'Greedy decoding (always pick the most likely next token) at every pretraining checkpoint.');
    root.querySelector('#w-compare').append(wq.el);
    const inp = h(`<input type="text" value="Ben lost his blue kite." style="flex:1">`), go = h(`<button class="primary">Compare</button>`);
    const res = h(`<div style="margin-top:12px"></div>`);
    const rr = h(`<div class="row"></div>`); rr.append(inp, go); wq.body.append(rr, res);
    go.onclick = async () => {
      res.innerHTML = '<div class="loading">Running every checkpoint</div>';
      const r = await post('/api/compare', { prompt: inp.value, stage: 'pretrain', temperature: 0 });
      res.innerHTML = `<table class="t">${r.results.map(x => `<tr><td class="num" style="width:70px">${x.step}</td><td class="mono"><span style="color:var(--muted)">${esc(inp.value)}</span>${esc(x.text)}</td></tr>`).join('')}</table>`;
    };
  },
};

function scaleWidget(el) {
  const w = widget('Compute calculator', 'C ≈ 6·N·D. Drag N and D, or pick a preset. GPU time assumes one NVIDIA H100 GPU doing ~400 TFLOP/s (trillion floating-point operations per second) of useful work in BF16 (16-bit “brain float”) precision, about 40% of its peak.');
  el.append(w.el);
  const presets = [
    ['our model', 0.8e6, 10.2e6], ['GPT-2 small (124M)', 124e6, 10e9], ['nanochat d20', 561e6, 11e9],
    ['Llama 3 8B', 8e9, 15e12], ['Llama 3 70B', 70e9, 15e12], ['DeepSeek-V3 (37B active)', 37e9, 14.8e12],
  ];
  let N = 0.8e6, D = 10.2e6;
  const out = h(`<div style="font-family:var(--mono);font-size:14px;margin-top:12px;line-height:1.9"></div>`);
  const fmt = (x) => x >= 1e12 ? (x / 1e12).toFixed(1) + 'T' : x >= 1e9 ? (x / 1e9).toFixed(1) + 'B' : x >= 1e6 ? (x / 1e6).toFixed(1) + 'M' : x.toFixed(0);
  const sN = slider({ label: 'params N', min: 5, max: 12, step: 0.05, value: Math.log10(N), fmt: v => fmt(10 ** v), onInput: v => { N = 10 ** v; draw(); } });
  const sD = slider({ label: 'tokens D', min: 6, max: 13.5, step: 0.05, value: Math.log10(D), fmt: v => fmt(10 ** v), onInput: v => { D = 10 ** v; draw(); } });
  const pr = h(`<div class="row" style="margin-top:8px"></div>`);
  presets.forEach(([n, a, b]) => { const bt = h(`<button class="small">${n}</button>`); bt.onclick = () => { N = a; D = b; sN.set(Math.log10(a)); sD.set(Math.log10(b)); draw(); }; pr.append(bt); });
  function draw() {
    const C = 6 * N * D, gpuS = C / 400e12;
    const dur = gpuS < 120 ? `${gpuS.toFixed(1)} GPU-seconds` : gpuS < 7200 ? `${(gpuS / 60).toFixed(1)} GPU-minutes` : gpuS < 86400 * 2 ? `${(gpuS / 3600).toFixed(1)} GPU-hours` : `${(gpuS / 86400).toFixed(0)} GPU-days`;
    out.innerHTML = `compute C = 6·N·D = <b>${C.toExponential(2)}</b> FLOPs<br>≈ <b>${dur}</b> on one H100 ${gpuS > 86400 * 30 ? `(≈ ${(gpuS / 86400 / 10000).toFixed(1)} days on 10,000 GPUs)` : ''}<br>
      tokens per parameter = <b>${(D / N).toFixed(1)}</b> ${D / N < 15 ? '(under Chinchilla-optimal ≈ 20)' : D / N < 40 ? '(≈ Chinchilla-optimal)' : '(“overtrained” for cheaper inference)'}`;
  }
  const r = h(`<div class="row"></div>`); r.append(sN, sD);
  w.body.append(r, pr, out); draw();
}
