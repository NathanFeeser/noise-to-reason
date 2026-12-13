import { T } from '../glossary.js';
import { html, h, callout, deeper, codeRef, widget, slider, select, lineChart, onDispose, tldr, recap, aside, formula, src, roadmap } from '../ui.js';
import { post, hasModel, latest } from '../api.js';

export default {
  async render(root) {
    root.innerHTML = html`
<div class="kicker">Chapter 13 · Part IV</div>
<h1>Inference &amp; serving</h1>
<p class="lede">Training happens once. ${T('inference')} happens billions of times a day, and nearly every modern architecture change is partly about making it cheaper.</p>
${tldr([
  'Answering a request has two phases: read the whole prompt at once, then write one token at a time.',
  `The ${T('kv_cache')} stores work from earlier tokens so it is never redone. Its size is the main memory cost of long contexts.`,
  'Serving many users together is cheap, because the expensive part (reading the weights) is shared.',
  'Two more tricks: guess several tokens and verify them at once, and store numbers in fewer bits.',
])}
<div class="prose">
<h2>Two phases: prefill and decode</h2>
<p>Generation is ${T('autoregressive')}: one token at a time, each depending on all the previous ones. A request runs in two very different phases.</p>
<table class="t">
<tr><th>phase</th><th>what happens</th><th>the bottleneck</th><th>what users feel</th></tr>
<tr><td>${T('prefill')}</td><td>The whole prompt goes through the model in one parallel pass.</td><td><b>Compute.</b> Lots of ${T('matmul', 'matrix-multiply')} work per byte of weights loaded.</td><td>${T('ttft')}</td></tr>
<tr><td>${T('decode')}</td><td>Each new token is a forward pass over just one position.</td><td><b>Memory bandwidth.</b> The ${T('gpu')} must stream <i>all</i> the weights (and the cache) from memory to do very little arithmetic.</td><td>${T('tpot')}</td></tr>
</table>
<h2>The KV cache</h2>
<p>At each decode step, the new token's query has to attend to the keys and values of every earlier token.</p>
<p>Those keys and values never change. The causal mask means old tokens never see new ones. So we compute them once and keep them. That store is the KV cache.</p>
<ul>
<li><b>With the cache:</b> each step computes keys and values for one new token and appends them.</li>
<li><b>Without it:</b> each step recomputes every earlier position. Total work grows with the square of the length.</li>
</ul>
</div>
<div id="w-kv"></div>
${src('llm/model.py', 'Attention.forward', { open: true, from: 'if kv_cache is not None', to: 'kv_cache["k"], kv_cache["v"] = k, v', note: 'The whole cache: glue the new token\'s keys and values onto the stored ones.' })}
${src('llm/infer.py', 'generate', { note: 'Prefill (one call on the whole prompt), then decode (one call per new token, passing the caches).' })}
<p class="lead-in"><b>Measure it.</b> Prefill and per-token decode time for our model, on the machine running the server.</p>
<div id="w-live"></div>
<div class="prose">
<h3>The cache is the main memory cost of long contexts</h3>
</div>
${formula({
  say: 'Two things stored (keys and values) × every layer × every key/value head × the head size × every token in the context × every user in the batch × the bytes per number.',
  tex: html`\text{KV bytes} = 2 \times n_{\text{layers}} \times n_{\text{kv heads}} \times d_{\text{head}} \times \text{context} \times \text{batch} \times \text{bytes per value}`,
  where: [
    [html`2`, 'one key vector and one value vector per token'],
    [html`n_{\text{layers}}`, 'every layer keeps its own cache'],
    [html`n_{\text{kv heads}} \times d_{\text{head}}`, 'how many numbers one layer stores per token'],
    [html`\text{context} \times \text{batch}`, 'how many tokens are being held in total'],
    [html`\text{bytes per value}`, 'how precisely each number is stored (2 bytes for 16-bit)'],
  ],
})}
<div class="prose">
<p>This one formula explains the architecture trends of 2023–2026. Each trend attacks one factor:</p>
<table class="t">
<tr><th>idea</th><th>what it shrinks</th></tr>
<tr><td>${T('gqa')}</td><td>the number of KV heads</td></tr>
<tr><td>${T('mla')}</td><td>caches one small latent vector instead of full keys and values</td></tr>
<tr><td>${T('swa')}</td><td>the effective context, for most layers</td></tr>
<tr><td>${T('linear_attn')}</td><td>replaces the growing cache with a fixed-size state</td></tr>
<tr><td>${T('quant', 'quantizing')} the cache</td><td>the bytes per value. ${T('fp8')} halves it (and DeepSeek-V4.1-Flash now stores most of it in 4 bits)</td></tr>
</table>
</div>
<div id="w-calc"></div>
<div class="prose">
<h2>Serving many users at once</h2>
<ul>
<li><b>${T('batching')}.</b> Decode is limited by reading the weights from memory. Processing 64 users' next tokens together costs barely more than one, because the weights are read once. Requests are added and removed every step instead of waiting for a whole batch to finish.</li>
<li><b>${T('paged')}.</b> Store the cache in fixed-size blocks, like virtual memory, so memory isn't wasted on fragmentation. It's the core idea of vLLM.</li>
<li><b>${T('prefix_cache')}.</b> Reuse the cache of a shared system prompt across requests.</li>
<li><b>${T('disagg')}.</b> Prefill and decode want different hardware tradeoffs, so large deployments run them on separate GPU pools and ship the KV cache between them.</li>
</ul>
<h2>Speculative decoding: guess, then verify</h2>
<p>Here is a useful asymmetry. <i>Checking</i> several proposed tokens costs the big model about the same as <i>generating</i> one, because one forward pass scores all positions in parallel, just like prefill.</p>
<p>${T('specdec')} uses that:</p>
<ol class="flow-steps">
<li>A cheap drafter proposes several tokens.</li>
<li>The big model checks them all in one pass.</li>
<li>Keep the longest run it agrees with, plus one token of its own.</li>
</ol>
<p>With the right acceptance rule, the output distribution is <b>exactly</b> the big model's. Quality is unchanged; only speed improves.</p>
</div>
<div id="w-spec"></div>
<div class="prose">
<h2>Quantization: fewer bits per number</h2>
<p>A 70B-parameter model in ${T('bf16')} is 140 GB of weights. ${T('quant')} stores them in fewer bits. 8-bit (FP8) is now the default for serving, and 4-bit formats (${T('fp4')}, ${T('int4')}) are common.</p>
<p><b>The trick that makes 4 bits work is block scaling.</b> Every block of 16–32 numbers shares one scale factor. An outlier then only hurts its own block.</p>
</div>
<div id="w-quant"></div>
${aside('Detail', 'The two common 4-bit float formats', `<p>${T('mxfp4')} and ${T('nvfp4')} both store each number as "E2M1": 1 sign bit, 2 exponent bits, 1 mantissa bit. So the only representable values are ±0, 0.5, 1, 1.5, 2, 3, 4 and 6 times the block's scale.</p>
<ul>
<li>MXFP4 uses blocks of 32 with a power-of-two scale.</li>
<li>NVFP4 uses blocks of 16 with a finer 8-bit (FP8) scale.</li>
</ul>`)}
${aside('In production · 2026', 'A typical high-end deployment', `<p><b>The stack:</b> FP8 or FP4 weights, an FP8 (or now FP4) KV cache, paged attention + continuous batching (vLLM or SGLang), prefix caching, a drafter, and prefill/decode disaggregation across nodes.</p>
<p><b>Drafters:</b> ${T('eagle')}, or the model's own ${T('mtp')} heads (DeepSeek-V3/V4, Qwen3-Next, Qwen3.8), and DeepSeek-V4.1-Flash's “DSpark”, which drafts several tokens at once.</p>
<p><b>Inputs got long.</b> Agentic workloads made contexts very long: most tokens served are <i>input</i> (about 15 prompt tokens per generated token on OpenRouter in late 2025). So prefix caching and cheap prefill matter.</p>
<p><b>Outputs got long too.</b> With reasoning models, a single answer can involve tens of thousands of reasoning tokens.</p>
<p>Together that's why KV-cache size and decode speed now drive architecture choices.</p>`)}
${recap([
  'Prefill reads the prompt in parallel and is limited by compute. Decode writes one token at a time and is limited by memory speed.',
  'The KV cache trades memory for time. Its size scales with layers × heads × context × users.',
  'Batching users together is nearly free during decode.',
  'Speculative decoding and quantization buy speed and memory without (or with little) loss in quality.',
], `<a href="#/frontier">The frontier</a> maps how today's largest open models differ from the one you just built.`)}
${deeper([
  ['Efficient Memory Management for LLM Serving with PagedAttention (vLLM)', 'https://arxiv.org/abs/2309.06180', 'Kwon et al. 2023'],
  ['Fast Inference from Transformers via Speculative Decoding', 'https://arxiv.org/abs/2211.17192', 'Leviathan et al. 2022'],
  ['EAGLE-3', 'https://arxiv.org/abs/2503.01840', 'Li et al. 2025'],
  ['FlashAttention', 'https://arxiv.org/abs/2205.14135', 'Dao et al. 2022: exact attention, IO-aware'],
  ['Introducing NVFP4', 'https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference', 'NVIDIA on 4-bit block-scaled formats'],
  ['vLLM disaggregated serving guide', 'https://vllm.ai/blog/2026-09-29-disaggregated-serving-guide', 'vLLM blog, Sep 2026'],
  ['AI Engineering', 'https://huyenchip.com/', 'Chip Huyen, O’Reilly 2025: the inference-optimization chapter'],
])}
`;
    kvWidget(root.querySelector('#w-kv'));
    calcWidget(root.querySelector('#w-calc'));
    specWidget(root.querySelector('#w-spec'));
    quantWidget(root.querySelector('#w-quant'));
    if (!hasModel()) return;
    const w = widget('Measure our model', 'Prefill vs. per-token decode time on the machine running the server (on the CPU, the computer’s main processor, with the KV cache). Our model is tiny, so Python overhead dominates, but the two phases are already visible.');
    root.querySelector('#w-live').append(w.el);
    const out = h(`<div style="font-family:var(--mono);font-size:13.5px"></div>`), go = h(`<button class="primary">Run 3 generations</button>`);
    w.body.append(go, out);
    go.onclick = async () => {
      out.innerHTML = '';
      for (const p of ['A cow says', 'One day, Mia went to the park. Mia had a red ball. She gave the ball to Sam. Sam was happy. Then', 'The sky is']) {
        const r = await post('/api/generate', { prompt: p, ckpt: latest('pretrain'), chat: false, temperature: 0.8, max_new: 40, record: false });
        const dec = (r.total_ms - r.prefill_ms) / Math.max(1, r.ids.length);
        out.append(h(`<div>prompt ${String(r.prompt_len).padStart(3)} tokens · prefill ${r.prefill_ms.toFixed(1).padStart(6)} ms · ${r.ids.length} decode steps @ ${dec.toFixed(2)} ms/token</div>`));
      }
    };
  },
};

export function kvWidget(el) {
  const w = widget('With and without a KV cache', 'Each cell is a key/value vector that must be computed. Press play: with the cache only the newest column is new work; without it, everything is recomputed each step.');
  el.append(w.el);
  const N = 16;
  const cv = document.createElement('canvas'); const W = 760, Hh = 230, dpr = devicePixelRatio || 1;
  cv.width = W * dpr; cv.height = Hh * dpr; cv.style.width = '100%'; cv.style.maxWidth = W + 'px';
  const ctx = cv.getContext('2d'); ctx.scale(dpr, dpr);
  let t = 4, work = { cache: 0, nocache: 0 }, timer = null;
  const prompt = 4;
  function draw() {
    ctx.clearRect(0, 0, W, Hh);
    ctx.font = '12px ui-monospace, Menlo'; ctx.fillStyle = '#93a0b6';
    [['with KV cache', 10, 'cache'], ['without cache', 120, 'nocache']].forEach(([lab, y0, mode]) => {
      ctx.fillStyle = '#93a0b6'; ctx.fillText(`${lab}: total K/V computations so far = ${work[mode]}`, 10, y0 + 12);
      for (let i = 0; i < N; i++) {
        const x = 10 + i * 46, y = y0 + 22;
        let fill = '#131a28';
        if (i < t) fill = mode === 'cache' ? (i === t - 1 && t > prompt ? '#ff9f43' : '#2a5a80') : (t > prompt ? '#ff9f43' : '#2a5a80');
        ctx.fillStyle = fill; ctx.fillRect(x, y, 40, 26); ctx.fillRect(x, y + 32, 40, 26);
        ctx.fillStyle = i < t ? '#0b0f17' : '#3a4a68'; ctx.fillText('K' + i, x + 10, y + 17); ctx.fillText('V' + i, x + 10, y + 49);
      }
    });
    ctx.fillStyle = '#66738a'; ctx.fillText(`step: ${t - prompt} generated · orange = computed this step · blue = cached/reused`, 10, Hh - 4);
  }
  const play = h(`<button class="primary">▶ Generate</button>`), reset = h(`<button>Reset</button>`);
  play.onclick = () => {
    clearInterval(timer);
    timer = setInterval(() => { if (t >= N) { clearInterval(timer); return; } t++; work.cache += 1; work.nocache += t; draw(); }, 500);
  };
  reset.onclick = () => { clearInterval(timer); t = prompt; work = { cache: prompt, nocache: prompt }; draw(); };
  onDispose(() => clearInterval(timer));
  const r = h(`<div class="row"></div>`); r.append(play, reset);
  w.body.append(r, cv); reset.onclick();
}

export function calcWidget(el) {
  const w = widget('KV-cache memory calculator', 'Architecture numbers are from public configs. MHA = multi-head attention, where every head has its own keys and values. MLA caches, per layer, one compressed 512-dim latent plus a 64-dim key for the rotary position part (576 numbers) instead of per-head keys and values.');
  el.append(w.el);
  const presets = {
    ours: { name: 'our model', L: 4, kv: 2, hd: 32 },
    l8: { name: 'Llama 3 8B (GQA 8 KV heads)', L: 32, kv: 8, hd: 128 },
    l70: { name: 'Llama 3 70B (GQA 8 KV heads)', L: 80, kv: 8, hd: 128 },
    mha70: { name: 'hypothetical 70B with full MHA (64 KV heads)', L: 80, kv: 64, hd: 128 },
    dsv3: { name: 'DeepSeek-V3 (MLA, 576-dim latent)', L: 61, kv: 1, hd: 576, mla: true },
  };
  let p = presets.l8, ctxLen = 32768, batch = 8, bytes = 2;
  const out = h(`<div style="font-family:var(--mono);font-size:14px;margin-top:12px"></div>`);
  function draw() {
    const per = (p.mla ? 1 : 2) * p.L * p.kv * p.hd * bytes;
    const total = per * ctxLen * batch;
    const fmt = (b) => b > 1e9 ? (b / 1e9).toFixed(1) + ' GB' : b > 1e6 ? (b / 1e6).toFixed(1) + ' MB' : (b / 1e3).toFixed(1) + ' KB';
    out.innerHTML = `per token: <b>${fmt(per)}</b> &nbsp;·&nbsp; for ${ctxLen.toLocaleString()} tokens × ${batch} sequences: <b style="color:var(--pos)">${fmt(total)}</b>
      <div style="color:var(--muted);font-size:12.5px;margin-top:4px">${p.mla ? '1 latent' : '2 (K and V)'} × ${p.L} layers × ${p.kv} KV heads × ${p.hd} dims × ${bytes} bytes</div>`;
  }
  const r = h(`<div class="row"></div>`);
  r.append(select(Object.entries(presets).map(([k, v]) => ({ value: k, label: v.name })), 'l8', (k) => { p = presets[k]; draw(); }),
    slider({ label: 'context', min: 9, max: 20, step: 1, value: 15, fmt: v => (2 ** v).toLocaleString(), onInput: v => { ctxLen = 2 ** v; draw(); } }),
    slider({ label: 'batch', min: 1, max: 128, step: 1, value: batch, onInput: v => { batch = v; draw(); } }),
    select([{ value: '2', label: 'BF16 (2 bytes)' }, { value: '1', label: 'FP8 (1 byte)' }, { value: '0.5', label: '4-bit (0.5 byte)' }], '2', (v) => { bytes = +v; draw(); }));
  w.body.append(r, out); draw();
}

export function specWidget(el) {
  const w = widget('Speculative decoding: expected speed-up', 'α = probability the big model accepts each drafted token; k = tokens drafted per round. Every round yields the accepted prefix plus one token from the big model.');
  el.append(w.el);
  let a = 0.75, k = 4, c = 0.1;
  const out = h(`<div style="margin-top:10px"></div>`);
  function draw() {
    const exp = (1 - a ** (k + 1)) / (1 - a);
    const cost = 1 + k * c; // big-model pass + k draft passes (relative)
    const ks = Array.from({ length: 12 }, (_, i) => i + 1);
    out.innerHTML = `<div style="font-family:var(--mono);font-size:14px">tokens per big-model pass = (1 − α^(k+1)) / (1 − α) = <b>${exp.toFixed(2)}</b> · speed-up ≈ <b style="color:var(--good)">${(exp / cost).toFixed(2)}×</b> <span style="color:var(--muted)">(drafter costs ${(c * 100).toFixed(0)}% of the big model per token; assumes each token is accepted independently with probability α)</span></div>`;
    out.append(lineChart({ height: 180, xlabel: 'k (draft length)', ylabel: 'speed-up', ymin: 0, series: [0.5, 0.7, 0.85, 0.95].map((aa, i) => ({ name: `α=${aa}`, x: ks, y: ks.map(kk => ((1 - aa ** (kk + 1)) / (1 - aa)) / (1 + kk * c)), color: ['#66738a', '#9b8cff', '#5cc8ff', '#4ade80'][i] })) }));
  }
  const r = h(`<div class="row"></div>`);
  r.append(slider({ label: 'acceptance α', min: 0.1, max: 0.98, step: 0.01, value: a, fmt: v => v.toFixed(2), onInput: v => { a = v; draw(); } }),
    slider({ label: 'draft length k', min: 1, max: 12, step: 1, value: k, onInput: v => { k = v; draw(); } }),
    slider({ label: 'drafter cost', min: 0.01, max: 0.5, step: 0.01, value: c, fmt: v => (v * 100).toFixed(0) + '%', onInput: v => { c = v; draw(); } }));
  w.body.append(r, out); draw();
}

const E2M1 = [0, 0.5, 1, 1.5, 2, 3, 4, 6]; // every non-negative value a 4-bit E2M1 float can hold

export function quantWidget(el) {
  const w = widget('Block-scaled quantization', 'Gaussian “weights” with a few outliers, quantized with one shared scale per block. INT = evenly spaced integer levels (scale = block absmax ÷ largest level). MXFP4 and NVFP4 use the uneven E2M1 grid (±0, 0.5, 1, 1.5, 2, 3, 4, 6) times the block scale. Smaller blocks isolate outliers.');
  el.append(w.el);
  let seed = 7; const rand = () => { seed = (seed * 16807) % 2147483647; return seed / 2147483647; };
  const gauss = () => Math.sqrt(-2 * Math.log(rand() + 1e-9)) * Math.cos(2 * Math.PI * rand());
  const x = Array.from({ length: 256 }, (_, i) => gauss() * 0.02 * (i % 61 === 7 ? 12 : 1));
  let fmtName = 'int', bits = 4, block = 32;
  const out = h(`<div style="margin-top:10px"></div>`);
  const nearest = (v) => { const a = Math.abs(v); let best = 0; for (const g of E2M1) if (Math.abs(g - a) < Math.abs(best - a)) best = g; return Math.sign(v) * best; };
  // round a positive number to FP8 E4M3 (3 mantissa bits), as NVFP4 stores its block scales
  const e4m3 = (s) => { const e = Math.floor(Math.log2(s)); const m = s / 2 ** e; return Math.round(m * 8) / 8 * 2 ** e; };
  function draw() {
    const fp4 = fmtName !== 'int';
    const B = fmtName === 'mxfp4' ? 32 : fmtName === 'nvfp4' ? 16 : block;
    const b = fp4 ? 4 : bits;
    const q = [];
    for (let s = 0; s < x.length; s += B) {
      const blk = x.slice(s, s + B), amax = Math.max(...blk.map(Math.abs)) || 1e-9;
      if (!fp4) {
        const levels = 2 ** (b - 1) - 1, scale = amax / levels;
        for (const v of blk) q.push(Math.round(v / scale) * scale);
      } else {
        // MXFP4: power-of-two scale (E8M0), rounded up so the largest value still fits; NVFP4: FP8 E4M3 scale
        const scale = fmtName === 'mxfp4' ? 2 ** Math.ceil(Math.log2(amax / 6)) : e4m3(amax / 6);
        for (const v of blk) q.push(nearest(v / scale) * scale);
      }
    }
    const err = Math.sqrt(x.reduce((a, v, i) => a + (v - q[i]) ** 2, 0) / x.length);
    const rms = Math.sqrt(x.reduce((a, v) => a + v * v, 0) / x.length);
    const idx = x.map((_, i) => i);
    const mem = (b + 8 / B) / 16 * 100; // 8-bit scale per block (the tensor-level scale of NVFP4 is negligible)
    const label = fmtName === 'int' ? `INT${b}, block ${B}` : fmtName === 'mxfp4' ? 'MXFP4 (E2M1, block 32, power-of-two scale)' : 'NVFP4 (E2M1, block 16, FP8 scale)';
    out.innerHTML = `<div style="font-family:var(--mono);font-size:13.5px">${label}: relative root-mean-square error <b>${(100 * err / rms).toFixed(1)}%</b> · memory ${mem.toFixed(0)}% of BF16, including one 8-bit scale per block</div>`;
    out.append(lineChart({ height: 180, xlabel: 'weight index', ylabel: 'value', series: [{ name: 'original', x: idx, y: x, color: '#66738a' }, { name: 'quantized', x: idx, y: q, color: '#ff9f43', width: 1.2 }] }));
    bitsCtl.style.opacity = blockCtl.style.opacity = fp4 ? 0.35 : 1;
    bitsCtl.querySelector('input').disabled = fp4; blockCtl.disabled = fp4;
  }
  const r = h(`<div class="row"></div>`);
  const fmtCtl = select([{ value: 'int', label: 'integer grid (INT)' }, { value: 'mxfp4', label: 'MXFP4' }, { value: 'nvfp4', label: 'NVFP4' }], 'int', (v) => { fmtName = v; draw(); });
  const bitsCtl = slider({ label: 'bits (INT)', min: 2, max: 8, step: 1, value: bits, onInput: v => { bits = v; draw(); } });
  const blockCtl = select([16, 32, 64, 256].map(b => ({ value: String(b), label: `block ${b}${b === 256 ? ' (one scale for all)' : ''}` })), '32', (v) => { block = +v; draw(); });
  r.append(fmtCtl, bitsCtl, blockCtl);
  w.body.append(r, out); draw();
}
