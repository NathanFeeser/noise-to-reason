import { T } from '../glossary.js';
import { html, h, callout, deeper, codeRef, widget, slider, probBars, vis, esc, tokenChips, seqColor, rgb, tldr, recap, aside, formula, src, roadmap } from '../ui.js';
import { post, hasModel, latest } from '../api.js';

export default {
  async render(root) {
    root.innerHTML = html`
<div class="kicker">Chapter 6 · Part I</div>
<h1>Logits, softmax & sampling</h1>
<p class="lede">The network outputs one raw score per token. Turning those scores into text involves a choice, and that choice is why the same prompt can give different answers.</p>
${roadmap('sampling')}
${tldr([
  `The model's raw scores are called ${T('logit', 'logits')}. ${T('softmax')} turns them into probabilities that sum to 100%.`,
  `${T('temperature')} is a dial: low makes the model predictable, high makes it adventurous.`,
  'Filters such as top-k and top-p cut off the long tail of unlikely tokens before sampling.',
  'Generating text is this step in a loop: pick a token, append it, run the model again.',
])}
<div class="prose">
<h2>From scores to probabilities</h2>
<p>The last layer gives one logit for each of the 516 tokens in the ${T('vocab')}. A logit can be any number, positive or negative. Softmax turns the list into probabilities.</p>
</div>
${formula({
  say: 'Divide every score by the temperature. Raise e to each result, which makes everything positive. Then divide by the total so they sum to 1.',
  tex: html`p_i = \frac{e^{z_i / \tau}}{\sum_{j=1}^{V} e^{z_j / \tau}}`,
  where: [
    [html`z_i`, 'the logit (raw score) of token <i>i</i>'],
    [html`\tau`, 'the temperature. 1 leaves the scores as the model learned them'],
    [html`V`, 'the vocabulary size, 516 for us. The bottom sums over every token'],
    [html`p_i`, 'the probability of token <i>i</i>'],
  ],
  code: ['llm/infer.py', 'filter_logits', { from: 'logits = logits / temperature', to: 'probs = logits.masked_fill' }],
})}
<div class="prose">
<p>Two facts worth remembering:</p>
<ul>
<li><b>Differences become ratios.</b> At temperature 1, a logit that is 2.3 higher means 10× more likely.</li>
<li><b>Only differences matter.</b> Adding the same constant to every logit changes nothing.</li>
</ul>
<h2>Temperature: one dial for randomness</h2>
<table class="t">
<tr><th>temperature</th><th>what happens</th></tr>
<tr><td>near 0</td><td>All probability goes to the top token. This is ${T('greedy')}: deterministic and safe, but prone to loops.</td></tr>
<tr><td>1</td><td>The model's actual learned distribution.</td></tr>
<tr><td>above 1</td><td>Flatter. More surprising choices, and more mistakes.</td></tr>
</table>
</div>
<p class="lead-in"><b>Try the dial.</b> The bars are the model's real next-token probabilities for your prompt.</p>
<div id="w-dist"></div>
<div class="try"><span class="box-label">Try this</span><ul>
<li>A confident prompt ("A cow says") versus an open one ("One day,"). Watch the entropy number.</li>
<li>Drag temperature to 0.2, then to 1.5.</li>
<li>Turn on top-k or top-p and see which bars get struck through.</li>
</ul></div>
<div class="prose">
<h2>Cutting off the long tail</h2>
<p>Even a good model puts a little probability on thousands of bad tokens. Over a long generation you will eventually sample one. Truncation filters remove the tail, then rescale what is left to sum to 1.</p>
<table class="t">
<tr><th>filter</th><th>keeps</th><th>note</th></tr>
<tr><td>${T('topk')}</td><td>the $k$ most likely tokens</td><td>Fixed size, whether the model is sure or not.</td></tr>
<tr><td>${T('topp')}</td><td>the smallest set whose probabilities add up to $p$</td><td>Adapts: few tokens when confident, many when uncertain.</td></tr>
<tr><td>${T('minp')}</td><td>tokens at least $p_{\min}$ times as likely as the top token</td><td>Also adaptive. Appeared in llama.cpp in late 2023 and spread to vLLM and Hugging Face in 2024.</td></tr>
</table>
<p>When several are on, our server applies them in this order: temperature, top-k, top-p, min-p, rescaling after each. Serving libraries differ slightly in the order.</p>
</div>
${src('llm/infer.py', 'filter_logits', { note: 'All four knobs in 25 lines. Each <code>keep &amp;=</code> line is one filter.' })}
<div class="prose">
<h2>How unsure is the model? Entropy</h2>
<p>${T('entropy')} is one number for how spread out a distribution is. It is 0 when the model is certain and largest when every token is equally likely.</p>
</div>
${formula({
  say: 'For every token, multiply its probability by the log of its probability. Add them all up and flip the sign.',
  tex: html`H = -\sum_i p_i \ln p_i`,
  where: [
    [html`p_i`, 'the probability of token <i>i</i>'],
    [html`\ln`, `the natural logarithm, so the answer is in ${T('nat')}`],
  ],
  note: html`For our model: 0 means certain, and $\ln 516 \approx 6.25$ is a uniform guess over the whole vocabulary.`,
})}
<div class="prose">
<h2>Generation is this, in a loop</h2>
<p>To write text the model picks one token, appends it to the input, and runs again. Each token is colored below by the probability it had when it was picked.</p>
</div>
<div id="w-gen"></div>
${src('llm/infer.py', 'generate', { from: 'for _ in range(max_new)', to: 'c["len"] += 1', note: 'The loop: filter the last position\'s logits, sample one token, feed it back in.' })}
${aside('In production · 2026', 'Reasoning models and temperature', `<p>${T('rl')}-trained ${T('reasoning_model', 'reasoning models')} are usually sampled at a temperature of about 0.6–1.0, not greedily (DeepSeek-R1 and Qwen3's thinking mode recommend about 0.6).</p>
<p>That is close to the temperature of their RL rollouts, the samples they learned from. And greedy decoding can get stuck repeating itself in a long ${T('cot')}.</p>`)}
${recap([
  'Softmax turns logits into probabilities. Only the differences between logits matter.',
  'Temperature rescales the logits before softmax: low is sharp, high is flat.',
  'Top-k, top-p and min-p remove unlikely tokens so a long generation doesn\'t derail.',
  'Text generation is "predict, pick, append" repeated.',
], `that completes Part I, the machine. Part II asks where its 800,000 numbers came from, starting with <a href="#/loss">loss & gradient descent</a>.`)}
${deeper([
  ['The Curious Case of Neural Text Degeneration', 'https://arxiv.org/abs/1904.09751', 'Holtzman et al. 2019, which introduced nucleus (top-p) sampling'],
  ['Min-p sampling', 'https://arxiv.org/abs/2407.01082', 'Nguyen et al. 2024'],
  ['3Blue1Brown: softmax & temperature', 'https://www.3blue1brown.com/lessons/gpt', 'in the GPT chapter'],
])}
`;
    if (!hasModel()) return;
    // ---------------------------------------------------------------- distribution explorer
    samplingWidgets(root.querySelector('#w-dist'), root.querySelector('#w-gen'));
  },
};

export function samplingWidgets(elDist, elGen) {
    const w = widget('The next-token distribution, live', 'Bars show probabilities after temperature; struck-through tokens were removed by a filter. Try a confident prompt (“A cow says”) and an open one (“One day,”).');
    elDist.append(w.el);
    const inp = h(`<input type="text" value="One day, Mia saw a" style="flex:1">`);
    const ctl = h(`<div class="row" style="margin-top:10px"></div>`);
    const knobs = { temperature: 1, top_k: 0, top_p: 1, min_p: 0 };
    const mk = (k, o) => slider({ ...o, value: knobs[k], onInput: (v) => { knobs[k] = v; refresh(); } });
    ctl.append(
      mk('temperature', { label: 'temperature τ', min: 0.05, max: 2.5, step: 0.05, fmt: v => v.toFixed(2) }),
      mk('top_k', { label: 'top-k', min: 0, max: 40, step: 1, fmt: v => v || 'off' }),
      mk('top_p', { label: 'top-p', min: 0.05, max: 1, step: 0.05, fmt: v => v >= 1 ? 'off' : v.toFixed(2) }),
      mk('min_p', { label: 'min-p', min: 0, max: 0.5, step: 0.01, fmt: v => v ? v.toFixed(2) : 'off' }),
    );
    const presets = h(`<div class="row" style="margin-top:8px"></div>`);
    for (const p of ['A cow says', 'One day,', 'The sky is', '12 + 30 =', 'Sam was very']) { const b = h(`<button class="small">${p}</button>`); b.onclick = () => { inp.value = p; refresh(); }; presets.append(b); }
    const out = h(`<div class="grid2" style="margin-top:14px"></div>`);
    w.body.append(h(`<div class="row"></div>`), presets, ctl, out);
    w.body.firstChild.append(inp);
    let t0;
    async function refresh() {
      clearTimeout(t0);
      t0 = setTimeout(async () => {
        const r = await post('/api/next', { prompt: inp.value, ckpt: latest('pretrain'), chat: false, ...knobs });
        out.innerHTML = '';
        const left = h(`<div><div style="font-size:12.5px;color:var(--muted);margin-bottom:6px">after filters & temperature: ${r.kept} tokens kept · entropy (τ=1) ${r.entropy.toFixed(2)} nats</div></div>`);
        left.append(probBars(r.candidates.filter(c => c.kept).concat(r.candidates.filter(c => !c.kept)), { n: 14, pKey: 'p', max: Math.max(...r.candidates.map(c => c.p)), classFn: c => c.kept ? '' : 'dim' }));
        const right = h(`<div><div style="font-size:12.5px;color:var(--muted);margin-bottom:6px">raw logits (higher = more likely before softmax)</div></div>`);
        const mx = Math.max(...r.candidates.map(c => c.logit)), mn = Math.min(...r.candidates.slice(0, 14).map(c => c.logit));
        right.append(probBars(r.candidates.map(c => ({ ...c, lg: (c.logit - mn + 0.5) / (mx - mn + 0.5) })), { n: 14, pKey: 'lg', max: 1, label: c => vis(c.text) }));
        right.querySelectorAll('.val').forEach((v, i) => v.textContent = r.candidates[i].logit.toFixed(2));
        out.append(left, right);
      }, 80);
    }
    inp.addEventListener('input', refresh);
    refresh();

    // ---------------------------------------------------------------- autoregressive generation
    const w2 = widget(`${T('autoregressive')}, step by step`, 'Each generated token is colored by the probability it had in the distribution it was actually sampled from, after temperature and filters (bright = likely). Click a token to compare the model\'s raw distribution with the filtered one at that step.');
    elGen.append(w2.el);
    const gin = h(`<input type="text" value="Once upon a time," style="flex:1">`);
    const gbtn = h(`<button class="primary">Generate</button>`), greedy = h(`<button>Greedy (τ→0)</button>`);
    const seedNote = h(`<span style="font-size:12.5px;color:var(--muted)">uses the sliders above</span>`);
    const grow = h(`<div class="row"></div>`); grow.append(gin, gbtn, greedy, seedNote);
    const text = h(`<div class="sample" style="margin-top:12px;min-height:48px"></div>`);
    const stepView = h(`<div style="margin-top:12px"></div>`);
    w2.body.append(grow, text, stepView);
    async function gen(tau) {
      const r = await post('/api/generate', { prompt: gin.value, ckpt: latest('pretrain'), chat: false, max_new: 50, ...knobs, temperature: tau ?? knobs.temperature });
      text.innerHTML = `<span class="p">${esc(gin.value)}</span>`;
      r.steps.forEach((s, i) => {
        const sp = h(`<span style="background:${rgb(seqColor(0.15 + 0.85 * s.p_sampled))};color:#000;border-radius:3px;cursor:pointer;margin:0 1px" title="sampled with p=${(100 * s.p_sampled).toFixed(1)}% (raw, τ=1: ${(100 * s.p_raw).toFixed(1)}%)">${esc(s.text)}</span>`);
        sp.onclick = () => {
          stepView.innerHTML = `<div style="font-size:13px;color:var(--muted);margin-bottom:6px">Step ${i + 1}: sampled <b style="color:var(--text)">${vis(s.text)}</b>
            with p = ${(100 * s.p_sampled).toFixed(1)}% after temperature and filters (raw τ=1 probability ${(100 * s.p_raw).toFixed(1)}%; raw entropy ${s.entropy.toFixed(2)} nats; ${s.kept} tokens kept)</div>`;
          const g = h(`<div class="grid2"></div>`);
          const a = h(`<div><div style="font-size:12px;color:var(--muted);margin-bottom:4px">raw distribution (τ = 1): top 8 tokens</div></div>`);
          const b = h(`<div><div style="font-size:12px;color:var(--muted);margin-bottom:4px">what was sampled from (after τ and filters), same 8 tokens</div></div>`);
          a.append(probBars(s.top, { n: 8, classFn: c => c.id === s.token ? 'hit' : '' }));
          b.append(probBars(s.top, { n: 8, pKey: 'p_filtered', max: Math.max(...s.top.map(c => c.p_filtered), 1e-9), classFn: c => (c.id === s.token ? 'hit' : '') + (c.p_filtered > 0 ? '' : ' dim') }));
          g.append(a, b); stepView.append(g);
        };
        text.append(sp);
      });
      text.append(h(`<div style="font-size:12px;color:var(--faint);margin-top:6px">${T('prefill')} ${r.prefill_ms.toFixed(1)} ms · ${r.steps.length} ${T('decode')} steps · total ${r.total_ms.toFixed(0)} ms (${T('kv_cache')} on; see <a href="#/inference">Inference</a>)</div>`));
    }
    gbtn.onclick = () => gen(); greedy.onclick = () => gen(0);
    gen();
}
