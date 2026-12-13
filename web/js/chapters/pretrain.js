import { T } from '../glossary.js';
import { html, h, callout, deeper, codeRef, widget, lineChart, smooth, esc, vis, slider, tldr, recap, aside, formula, src, roadmap } from '../ui.js';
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
<p class="lede">Run the training step from the last chapter 2,500 times on 10 million ${T('token', 'tokens')}. This chapter shows what changes along the way.</p>
${roadmap('pretrain')}
${tldr([
  `${T('pretraining')} has one goal: predict the next token of ordinary text. No labels, no instructions.`,
  'To predict well, the model has to pick up spelling, grammar, facts and some reasoning.',
  'Easy patterns are learned first and real computation last. You can scrub through it below.',
  'The same recipe, scaled up by many orders of magnitude, produces frontier models.',
])}
<div class="prose">
<h2>The objective is just next-token prediction</h2>
<p>Pretraining minimizes ${T('ce')} on raw text, nothing more. There is no notion of "question" or "answer".</p>
<p>Yet spelling, grammar, facts, ${T('icl')} and some reasoning all make the next token more predictable. So the model picks them up as a side effect.</p>
<p>The result is a ${T('base_model')}: an excellent continuer of text.</p>
<h2>Our data: TinyWorld</h2>
<p>We generate 60,000 tiny documents from templates, about 2.2M tokens in total:</p>
<ul>
<li><b>stories:</b> "Mia had a red ball…"</li>
<li><b>facts:</b> "A cow says moo."</li>
<li><b>sums:</b> "23 + 45 = 68."</li>
</ul>
<p>The world is small but consistent, so a model this size can learn it in a few minutes. Every ${T('step')} trains on 32 random 128-token windows (4,096 tokens).</p>
</div>
<div id="w-corpus"></div>
${src('llm/data.py', 'pretrain_doc', { note: 'How one document is generated: pick a story, some facts, or some sums.' })}
<div class="prose">
<h2>Watching it learn</h2>
<p>First the loss curve. It starts at the random-guess value of about 6.25 ${T('nat', 'nats')} and falls quickly.</p>
</div>
<div id="w-curves"></div>
<p class="lead-in"><b>Now read what the model writes</b> at each saved checkpoint. Same prompts, same random seed, so every difference comes from the weights.</p>
<div id="w-time"></div>
<div id="w-compare"></div>
<div class="prose">
<h2>What gets learned, and in what order</h2>
<p>Scrub the checkpoints above and you'll see roughly this sequence. Exact steps vary from run to run.</p>
<table class="t">
<tr><th>steps</th><th>what appears</th><th>what it looks like</th></tr>
<tr><td class="mono">0</td><td>nothing</td><td>Random tokens. Loss ≈ $\ln 516 \approx 6.25$: every one of the 516 tokens equally likely.</td></tr>
<tr><td class="mono">~10–25</td><td>token frequencies</td><td>Spaces, "the" and periods become likely. No word order yet.</td></tr>
<tr><td class="mono">~40–60</td><td>local grammar</td><td>"went to the park" appears, but facts get mixed up ("The frog said quack").</td></tr>
<tr><td class="mono">~100–300</td><td>facts and consistent stories</td><td>A cow says moo. The sky is blue.</td></tr>
<tr><td class="mono">~800–2,500</td><td>arithmetic</td><td>Some sums come out right around step 800. "23 + 45 =" is still wrong at step 1,200 (69) and first right at 1,800.</td></tr>
</table>
<p><b>The pattern:</b> easy statistics first, hard computation last. Sums need actual computation, not just recall. Large models show the same broad pattern over trillions of tokens.</p>
</div>
${src('llm/pipeline.py', 'Run.pretrain', { note: 'The whole pretraining stage: build the model, loop 2,500 times, save a checkpoint at the steps you just scrubbed through.' })}
<div class="prose">
<h2>Planning a real run: scaling laws</h2>
<p>Pretraining a large model is expensive, so labs predict the result before spending the money. Two rules of thumb do most of the work.</p>
<h3>Rule 1: what a run costs</h3>
</div>
${formula({
  say: 'Compute ≈ 6 × (number of parameters) × (number of training tokens).',
  tex: html`C \approx 6\,N\,D`,
  where: [
    [html`C`, `total compute, in ${T('flops')}`],
    [html`N`, 'the number of parameters in the model'],
    [html`D`, 'the number of tokens it trains on'],
    [html`6`, 'a forward plus backward pass costs about 6 floating-point operations per parameter per token'],
  ],
})}
<div id="w-scale"></div>
<div class="prose">
<h3>Rule 2: how good it will be</h3>
<p>${T('scaling_laws')} find that the loss falls smoothly and predictably as you add parameters and data. Each one gives diminishing returns, and there is a floor you can't get below.</p>
</div>
${aside('The math', 'The scaling-law formula', `${formula({
  say: 'Loss = a floor you can\'t beat, plus a penalty for being too small, plus a penalty for too little data. Both penalties shrink as a power law.',
  tex: html`\mathcal{L}(N, D) \approx E + \frac{A}{N^{\alpha}} + \frac{B}{D^{\beta}}`,
  where: [
    [html`E`, 'the irreducible loss: the true unpredictability of text'],
    [html`A / N^{\alpha}`, 'the penalty for limited model size. It shrinks as parameters $N$ grow'],
    [html`B / D^{\beta}`, 'the penalty for limited data. It shrinks as tokens $D$ grow'],
    [html`A, B, \alpha, \beta`, 'constants fitted from many small training runs'],
  ],
  note: 'From Hoffmann et al. 2022 (the Chinchilla paper).',
})}`)}
<div class="prose">
<p><b>How to split a budget.</b> ${T('chinchilla')} showed that, for a fixed compute budget, parameters and data should grow together at roughly <b>20 tokens per parameter</b>.</p>
<p><b>Why labs ignore that on purpose.</b> Modern models deliberately "overtrain" far past it. Llama 3 8B saw ~15T tokens, almost 2,000 per parameter. A smaller model trained longer is cheaper to <i>serve</i> to millions of users.</p>
</div>
${aside('In production · 2026', 'How the frontier pretrains (2025–2026)', `<p><b>Data is most of the work.</b> Web crawls (Common Crawl) are extracted, language-filtered, ${T('dedup', 'deduplicated')} and quality-filtered by small classifier models (FineWeb-Edu, ${T('dclm')}). A growing share is ${T('synthetic')}: web pages rephrased by other ${T('llm', 'LLMs')} into cleaner Q&A or textbook style (Nemotron-CC). Frontier token budgets in 2026 are around <b>15–45 trillion</b> (Qwen3: 36T; DeepSeek-V4: 32–33T; DeepSeek-V4.1-Flash: 45T).</p>
<p><b>Curricula.</b> Training ends with ${T('midtraining')}: as the learning rate decays, the mix shifts toward high-quality math, code, reasoning and agent transcripts. Context length is extended in stages (DeepSeek-V4: 4K → 16K → 64K → 1M tokens), with ${T('rope')} rescaling such as ${T('yarn')}.</p>
<p><b>Optimizers & precision.</b> ${T('adamw')} is still common, and ${T('muon')} has spread since Kimi K2 (2025) showed it stable at trillion-parameter scale. ${T('fp8')} matrix multiplies are increasingly common, and ${T('fp4')} training has begun.</p>
<p><b>Schedules.</b> ${T('wsd')} or warmup + constant + short decay, so checkpoints can be branched and data mixes tested cheaply.</p>`)}
${aside('Hands-on', 'Want to try a real (small) run?', `<p>Karpathy's <a href="https://github.com/karpathy/nanochat" target="_blank">nanochat</a> trains a GPT-2-grade chat model end to end on one node of eight NVIDIA H100 ${T('gpu', 'GPUs')} in about 2 hours (roughly 50 USD), using Muon and the 2026 ClimbMix data mix, and keeps a leaderboard of "time to GPT-2".</p>
<p>Hugging Face's <a href="https://huggingface.co/spaces/HuggingFaceTB/smol-training-playbook" target="_blank">Smol Training Playbook</a> documents every decision behind training SmolLM3, including the failures.</p>`)}
${recap([
  'Pretraining is next-token prediction on plain text, repeated many times.',
  'Skills appear in order of difficulty: frequencies, grammar, facts, then computation.',
  'The result is a base model: it continues text, but it doesn\'t know it is supposed to answer you.',
  'Cost is about 6 × parameters × tokens, and loss falls predictably as both grow.',
], `a base model completes text. <a href="#/sft">Supervised fine-tuning</a> teaches it to hold a conversation.`)}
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
    timeTravelWidget(root.querySelector('#w-time'));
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

export function scaleWidget(el) {
  // every figure below is arithmetic on the three sliders: nothing here is a measured price
  const w = widget('Compute calculator', 'C ≈ 6·N·D. Drag N and D, or pick a preset, and set the hourly price you pay for a GPU. GPU time assumes one NVIDIA H100 GPU doing ~400 TFLOP/s (trillion floating-point operations per second) of useful work in BF16 (16-bit “brain float”) precision, about 40% of its peak.');
  el.append(w.el);
  const presets = [
    ['our model', 0.8e6, 10.2e6], ['GPT-2 small (124M)', 124e6, 10e9], ['nanochat d20', 561e6, 11e9],
    ['Llama 3 8B', 8e9, 15e12], ['Llama 3 70B', 70e9, 15e12], ['DeepSeek-V3 (37B active)', 37e9, 14.8e12],
  ];
  let N = 0.8e6, D = 10.2e6, price = 2.5;
  const out = h(`<div style="font-family:var(--mono);font-size:14px;margin-top:12px;line-height:1.9"></div>`);
  const fmt = (x) => x >= 1e12 ? (x / 1e12).toFixed(1) + 'T' : x >= 1e9 ? (x / 1e9).toFixed(1) + 'B' : x >= 1e6 ? (x / 1e6).toFixed(1) + 'M' : x.toFixed(0);
  const sN = slider({ label: 'params N', min: 5, max: 12, step: 0.05, value: Math.log10(N), fmt: v => fmt(10 ** v), onInput: v => { N = 10 ** v; draw(); } });
  const sD = slider({ label: 'tokens D', min: 6, max: 13.5, step: 0.05, value: Math.log10(D), fmt: v => fmt(10 ** v), onInput: v => { D = 10 ** v; draw(); } });
  const pr = h(`<div class="row" style="margin-top:8px"></div>`);
  presets.forEach(([n, a, b]) => { const bt = h(`<button class="small">${n}</button>`); bt.onclick = () => { N = a; D = b; sN.set(Math.log10(a)); sD.set(Math.log10(b)); draw(); }; pr.append(bt); });
  function draw() {
    const C = 6 * N * D, gpuS = C / 400e12;
    const dur = gpuS < 120 ? `${gpuS.toFixed(1)} GPU-seconds` : gpuS < 7200 ? `${(gpuS / 60).toFixed(1)} GPU-minutes` : gpuS < 86400 * 2 ? `${(gpuS / 3600).toFixed(1)} GPU-hours` : `${(gpuS / 86400).toFixed(0)} GPU-days`;
    const usd = gpuS / 3600 * price;
    const money = usd < 0.01 ? 'under 0.01 USD' : usd < 100 ? `${usd.toFixed(2)} USD` : usd < 1e6 ? `${Math.round(usd).toLocaleString()} USD` : usd < 1e9 ? `${(usd / 1e6).toFixed(1)} million USD` : `${(usd / 1e9).toFixed(1)} billion USD`;
    out.innerHTML = `compute C = 6·N·D = <b>${C.toExponential(2)}</b> FLOPs<br>≈ <b>${dur}</b> on one H100 ${gpuS > 86400 * 30 ? `(≈ ${(gpuS / 86400 / 10000).toFixed(1)} days on 10,000 GPUs)` : ''}<br>
      GPU rental at ${price.toFixed(2)} USD per GPU-hour ≈ <b>${money}</b> <span style="color:var(--muted)">(compute for one run only: no failed runs, experiments, data, storage or staff)</span><br>
      tokens per parameter = <b>${(D / N).toFixed(1)}</b> ${D / N < 15 ? '(under Chinchilla-optimal ≈ 20)' : D / N < 40 ? '(≈ Chinchilla-optimal)' : '(“overtrained” for cheaper inference)'}`;
  }
  const sP = slider({ label: 'your price per GPU-hour (USD)', min: 0.5, max: 8, step: 0.1, value: price, fmt: v => v.toFixed(2), onInput: v => { price = v; draw(); } });
  const r = h(`<div class="row"></div>`); r.append(sN, sD, sP);
  w.body.append(r, pr, out); draw();
}

export function timeTravelWidget(el) {
    const wt = widget('Time travel: the same prompts at every checkpoint', 'Sampled at temperature 0.8 (see Logits & sampling) with a fixed random seed, so differences come from the weights alone.');
    el.append(wt.el);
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
}
