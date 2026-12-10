import { T } from '../glossary.js';
import { html, h, callout, deeper, codeRef, widget, slider, probBars, vis, esc, tokenChips, seqColor, rgb } from '../ui.js';
import { post, hasModel, latest } from '../api.js';

export default {
  async render(root) {
    root.innerHTML = html`
<div class="kicker">Chapter 6 · Part I</div>
<h1>Logits, softmax & sampling</h1>
<p class="lede">The network outputs one raw score per vocabulary token. Turning those scores into text involves a choice, and that choice is why the same prompt can give different answers.</p>
<div class="prose">
<h2>From logits to probabilities</h2>
<p>The last layer produces a vector $z \in \mathbb{R}^{V}$ of ${T('logit', 'logits')}, one per token in the ${T('vocab')}. ${T('softmax')} turns them into a probability distribution:</p>
<div class="mathbox">$$p_i = \frac{e^{z_i / \tau}}{\sum_{j=1}^{V} e^{z_j / \tau}}$$</div>
<p>Exponentiating makes everything positive and turns <i>differences</i> in logits into <i>ratios</i> of probability: at $\tau = 1$, a logit 2.3 higher means 10× more likely (in general the ratio is $e^{\Delta z/\tau}$).
Adding a constant to every logit changes nothing. $\tau$ is the ${T('temperature')}:</p>
<ul>
<li>$\tau \to 0$: all mass goes to the top token (${T('greedy')}). Deterministic, safe, and prone to loops.</li>
<li>$\tau = 1$: the model's actual learned distribution.</li>
<li>$\tau > 1$: flatter, so more surprising choices and more mistakes.</li>
</ul>
<h2>Truncation: cutting off the long tail</h2>
<p>Even a good model puts a little probability on thousands of bad tokens, and over a long generation you will eventually sample one. Truncation samplers zero out the tail and renormalize:</p>
<ul>
<li>${T('topk')}: keep the $k$ most likely tokens.</li>
<li>${T('topp')}: keep the smallest set whose cumulative probability reaches $p$. It adapts: few tokens when confident, many when uncertain.</li>
<li>${T('minp')}: keep tokens with $p_i \ge p_{\min} \cdot p_{\max}$. Also adaptive; it appeared in llama.cpp in late 2023 and spread to vLLM and Hugging Face in 2024.</li>
</ul>
<p>When several are switched on, our server applies them in that order (temperature, then top-k, then top-p, then min-p), renormalizing after each step.
Serving libraries differ slightly in the order they use.</p>
<p>The ${T('entropy')} $H = -\sum_i p_i \ln p_i$ measures how unsure the model is. With the natural log it is measured in ${T('nat')}: 0 means certain, and $\ln 516 \approx 6.25$ is a uniform guess over our vocabulary.</p>
</div>
<div id="w-dist"></div>
<div id="w-gen"></div>
${callout('', 'Reasoning models and temperature', `${T('rl')}-trained ${T('reasoning_model', 'reasoning models')} are usually sampled at $\\tau \\approx 0.6$–$1.0$, not greedily (DeepSeek-R1 and Qwen3's thinking mode recommend about 0.6).
That is close to the temperature of their RL rollouts, the samples they learned from, and greedy decoding can get stuck repeating itself in a long ${T('cot')}.`)}
${codeRef('llm/infer.py: filter_logits(), generate() · llm/server.py: /api/next, /api/generate')}
${deeper([
  ['The Curious Case of Neural Text Degeneration', 'https://arxiv.org/abs/1904.09751', 'Holtzman et al. 2019, which introduced nucleus (top-p) sampling'],
  ['Min-p sampling', 'https://arxiv.org/abs/2407.01082', 'Nguyen et al. 2024'],
  ['3Blue1Brown: softmax & temperature', 'https://www.3blue1brown.com/lessons/gpt', 'in the GPT chapter'],
])}
`;
    if (!hasModel()) return;
    // ---------------------------------------------------------------- distribution explorer
    const w = widget('The next-token distribution, live', 'Bars show probabilities after temperature; struck-through tokens were removed by a filter. Try a confident prompt (“A cow says”) and an open one (“One day,”).');
    root.querySelector('#w-dist').append(w.el);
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
    root.querySelector('#w-gen').append(w2.el);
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
  },
};
