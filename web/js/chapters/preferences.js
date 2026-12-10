import { T } from '../glossary.js';
import { html, h, callout, deeper, widget, slider, probBars, lineChart } from '../ui.js';

const RESP = [
  { text: 'A duck says quack.', r: 2.0, note: 'correct, concise' },
  { text: 'Ducks say quack! Quack quack quack quack quack.', r: 0.8, note: 'correct, rambling' },
  { text: 'Quack.', r: 1.2, note: 'correct, terse' },
  { text: 'A duck says moo.', r: -2.0, note: 'wrong' },
  { text: 'I don\'t know.', r: -0.5, note: 'unhelpful' },
];

export default {
  async render(root) {
    root.innerHTML = html`
<div class="kicker">Chapter 11 · Part III</div>
<h1>Preferences: RLHF &amp; DPO</h1>
<p class="lede">For "What is 27 + 18 + 36?" there is one right answer. For "Explain this bug" or "Write a kinder email" there isn't, but people can still easily say which of two answers is
<i>better</i>. Preference learning turns those comparisons into a training signal.</p>
<div class="prose">
<h2>The classic recipe: RLHF</h2>
<p>${T('rlhf')} (InstructGPT, 2022; the method behind the original ChatGPT) has three stages:</p>
<ol class="flow-steps">
<li><b>${T('sft')}</b> on a base model (previous chapter).</li>
<li><b>Train a ${T('rm')}.</b> Sample two responses to a prompt, ask a human which is better, repeat hundreds of thousands of times. Train a model $r_\phi(x, y)$ that outputs one number,
so that preferred responses score higher. The standard loss comes from the ${T('bt')} model of pairwise comparisons, where $y_w$ is the preferred ("winning") response, $y_l$ the other one,
and $\sigma(z) = 1/(1+e^{-z})$ is the ${T('sigmoid')}, which squashes any score difference into a probability:
$$P(y_w \succ y_l) = \sigma\big(r_\phi(x,y_w) - r_\phi(x,y_l)\big), \qquad \mathcal{L}_{\text{RM}} = -\log \sigma\big(r_\phi(x,y_w) - r_\phi(x,y_l)\big)$$</li>
<li><b>Optimize the ${T('llm')} against the reward model with ${T('rl')}</b>, while staying close to the SFT model $\pi_{\text{ref}}$:
$$\max_{\pi_\theta}\ \mathbb{E}_{y\sim\pi_\theta(\cdot\mid x)}\big[r_\phi(x,y)\big] \;-\; \beta\, \mathrm{KL}\big(\pi_\theta(\cdot\mid x)\,\|\,\pi_{\text{ref}}(\cdot\mid x)\big)$$
Here $\pi_\theta$ is the model being trained (the policy) and $\beta > 0$ sets how strongly it is held near the reference. Classically this is optimized with ${T('ppo')}.</li>
</ol>
<p>Why the ${T('kl')} term? The reward model is only an imperfect stand-in for human judgment. Push too hard against it and the ${T('policy')} finds its blind spots
(${T('reward_hacking')}): longer answers, flattery, confident-sounding nonsense. Staying near the ${T('ref_model')} limits the damage.</p>
</div>
<div id="w-bt"></div>
<div class="prose">
<h2>What the KL-regularized optimum looks like</h2>
<p>The objective above has a closed-form solution. The best possible policy reweights the reference model by the exponentiated reward, where $Z(x)$ is just the normalizing constant
that makes the probabilities over all responses sum to 1:</p>
<div class="mathbox">$$\pi^*(y\mid x) = \frac{1}{Z(x)}\,\pi_{\text{ref}}(y\mid x)\,\exp\!\big(r(x,y)/\beta\big)$$</div>
<p>Large $\beta$: barely move from the reference. Small $\beta$: put everything on the highest-reward answer. Here is a toy with five candidate answers to "What does a duck say?":</p>
</div>
<div id="w-opt"></div>
<div class="prose">
<h2>PPO in one paragraph</h2>
<p>PPO samples responses from the current policy, scores them with the reward model, and estimates each token's ${T('advantage')} with a learned ${T('value_fn')}.
It then takes a few gradient steps on the same batch. $\pi_{\text{old}}$ is the policy as it was when the batch was sampled, and $\rho = \pi_\theta/\pi_{\text{old}}$ is each token's ${T('ratio', 'probability ratio')}.
The clipped objective stops rewarding any change that pushes $\rho$ beyond $[1-\epsilon, 1+\epsilon]$ in the direction the advantage favors: past that point the gradient for that token is zero.
(The ratio itself can still end up outside the interval; it just gets no further push.)</p>
<div class="mathbox">$$\mathcal{L}_{\text{PPO}} = -\,\mathbb{E}_t\Big[\min\big(\rho_t A_t,\ \operatorname{clip}(\rho_t, 1-\epsilon, 1+\epsilon)\,A_t\big)\Big]$$</div>
<p>It works, but it's heavy. During training you hold <b>four</b> large models in memory (policy, reference, reward model, value model; the value model is often comparable in size to the policy
and is commonly initialized from the reward model), and it's notoriously sensitive to ${T('hyperparam', 'hyperparameters')}.
Two simplifications took over: ${T('dpo')}, which drops RL entirely, and ${T('grpo')}, which drops the value model (<a href="#/rl">next chapter</a>).</p>

<h2>DPO: preference learning without RL</h2>
<p>DPO (2023) inverts the optimal-policy formula. If $\pi^*$ is optimal for reward $r$, then $r(x,y) = \beta \log \frac{\pi^*(y|x)}{\pi_{\text{ref}}(y|x)} + \beta\log Z(x)$.
Plug that into the Bradley–Terry loss. $Z$ cancels in the difference, leaving a loss on the policy itself:</p>
<div class="mathbox">$$\mathcal{L}_{\text{DPO}} = -\log\sigma\Big(\beta \log\frac{\pi_\theta(y_w\mid x)}{\pi_{\text{ref}}(y_w\mid x)} \;-\; \beta\log\frac{\pi_\theta(y_l\mid x)}{\pi_{\text{ref}}(y_l\mid x)}\Big)$$</div>
<p>No reward model, no sampling, no value network: just a classification-style loss on a fixed dataset of (prompt, chosen, rejected) triples. The policy's own log-probability ratio acts as an
"implicit reward". Below, DPO runs live in your browser on the five-answer toy, using three preference pairs:</p>
</div>
<div id="w-dpo"></div>
${callout('modern', 'In production · 2026', `Preference optimization is still used for style, helpfulness and safety, but rarely alone. Typical modern stacks: SFT → preference tuning (DPO or online variants, often with
AI-generated labels via ${T('rlaif')} / ${T('constitutional')}) → large-scale ${T('rlvr')} for reasoning → ${T('agentic_rl')} → a general RL pass using ${T('rubric', 'rubric rewards')}
and ${T('grm', 'generative reward models')}: LLM judges that write a critique before scoring. DeepSeek-V4, for example, trains its judge with RL as well.`)}
${deeper([
  ['RLHF Book', 'https://rlhfbook.com/', 'Nathan Lambert: the reference text on RLHF, reward models, DPO and RLVR (free online)'],
  ['Training language models to follow instructions (InstructGPT)', 'https://arxiv.org/abs/2203.02155', 'Ouyang et al. 2022'],
  ['Direct Preference Optimization', 'https://arxiv.org/abs/2305.18290', 'Rafailov et al. 2023'],
  ['Proximal Policy Optimization', 'https://arxiv.org/abs/1707.06347', 'Schulman et al. 2017'],
  ['Constitutional AI', 'https://arxiv.org/abs/2212.08073', 'Bai et al. 2022 (Anthropic)'],
  ['Scaling Laws for Reward Model Overoptimization', 'https://arxiv.org/abs/2210.10760', 'Gao et al. 2022: reward hacking, measured'],
  ['Illustrating RLHF', 'https://huggingface.co/blog/rlhf', 'Hugging Face'],
])}
`;
    // ---------------------------------------------------------------- Bradley-Terry
    const wb = widget('The Bradley–Terry model', 'A reward model only has to get the ordering right. Drag the two scores and watch the predicted preference and the loss when A is the human-chosen answer. σ is the sigmoid.');
    root.querySelector('#w-bt').append(wb.el);
    let ra = 1, rb = 0;
    const out = h(`<div style="font-family:var(--mono);font-size:14px;margin-top:10px"></div>`);
    const draw = () => { const p = 1 / (1 + Math.exp(-(ra - rb))); out.innerHTML = `P(A ≻ B) = σ(${ra.toFixed(1)} − ${rb.toFixed(1)}) = <b>${(100 * p).toFixed(1)}%</b> &nbsp;·&nbsp; loss if A was chosen = −log σ(r_A − r_B) = <b>${(-Math.log(p)).toFixed(3)}</b>`; };
    const r = h(`<div class="row"></div>`);
    r.append(slider({ label: 'r(A)', min: -4, max: 4, step: 0.1, value: ra, fmt: v => v.toFixed(1), onInput: v => { ra = v; draw(); } }),
      slider({ label: 'r(B)', min: -4, max: 4, step: 0.1, value: rb, fmt: v => v.toFixed(1), onInput: v => { rb = v; draw(); } }));
    wb.body.append(r, out); draw();

    // ---------------------------------------------------------------- optimal policy vs beta
    const wo = widget('π* ∝ π_ref · exp(r/β)', 'Bars: probability of each answer under the KL-regularized optimal policy. The reference (SFT) policy is shown in the labels.');
    root.querySelector('#w-opt').append(wo.el);
    const ref = [0.30, 0.25, 0.10, 0.20, 0.15];
    const bars = h(`<div style="margin-top:10px"></div>`), info = h(`<div style="font-size:13px;color:var(--muted);margin-top:8px"></div>`);
    function drawOpt(beta) {
      const w = RESP.map((x, i) => ref[i] * Math.exp(x.r / beta)); const Z = w.reduce((a, b) => a + b, 0);
      const pi = w.map(v => v / Z);
      const kl = pi.reduce((a, p, i) => a + p * Math.log(p / ref[i]), 0), er = pi.reduce((a, p, i) => a + p * RESP[i].r, 0);
      bars.innerHTML = '';
      bars.append(probBars(RESP.map((x, i) => ({ text: `${x.text}  (r=${x.r}, ref ${(ref[i] * 100).toFixed(0)}%)`, p: pi[i] })), { n: 5, max: 1, label: c => c.text }));
      bars.querySelectorAll('.bar').forEach(b => b.style.gridTemplateColumns = '420px 1fr 64px');
      info.innerHTML = `expected reward <b style="color:var(--text)">${er.toFixed(2)}</b> · KL from reference <b style="color:var(--text)">${kl.toFixed(3)}</b> ${T('nat', 'nats')}`;
    }
    wo.body.append(slider({ label: 'β (KL strength)', min: 0.05, max: 5, step: 0.05, value: 1, fmt: v => v.toFixed(2), onInput: drawOpt }), bars, info);
    drawOpt(1);

    // ---------------------------------------------------------------- DPO live
    const wd = widget('DPO, running in your browser', 'Preferences: answer 1 ≻ answer 4 (wrong), 1 ≻ 2 (rambling), 3 ≻ 5 (unhelpful). Each step is one gradient step on the DPO loss over these pairs, applied directly to the policy’s logits (one raw score per answer).');
    root.querySelector('#w-dpo').append(wd.el);
    const pairs = [[0, 3], [0, 1], [2, 4]];
    let logits, beta = 0.5, step = 0, hist = [];
    const refLog = ref.map(Math.log);
    const reset = () => { logits = [...refLog]; step = 0; hist = []; drawD(); };
    const sm = (z) => { const m = Math.max(...z); const e = z.map(v => Math.exp(v - m)); const s = e.reduce((a, b) => a + b, 0); return e.map(v => v / s); };
    function dpoStep(lr = 0.5) {
      const lp = sm(logits).map(Math.log);
      const g = new Array(5).fill(0);
      let loss = 0;
      for (const [w, l] of pairs) {
        const u = beta * ((lp[w] - refLog[w]) - (lp[l] - refLog[l]));
        const s = 1 / (1 + Math.exp(-u)); loss += -Math.log(s);
        const coef = -(1 - s) * beta; // dL/du * du/d(lp_w - lp_l)
        const p = sm(logits);
        for (let k = 0; k < 5; k++) { const dw = (k === w ? 1 : 0) - p[k], dl = (k === l ? 1 : 0) - p[k]; g[k] += coef * (dw - dl); }
      }
      logits = logits.map((z, k) => z - lr * g[k]);
      step++; hist.push(loss / pairs.length);
    }
    const dBars = h(`<div style="margin-top:10px"></div>`), dInfo = h(`<div style="margin-top:8px"></div>`);
    function drawD() {
      const p = sm(logits);
      dBars.innerHTML = '';
      dBars.append(probBars(RESP.map((x, i) => ({ text: `${i + 1}. ${x.text}`, p: p[i] })), { n: 5, max: 1 }));
      dBars.querySelectorAll('.bar').forEach(b => b.style.gridTemplateColumns = '340px 1fr 64px');
      const implicit = p.map((pi, i) => beta * Math.log(pi / ref[i]));
      dInfo.innerHTML = `<div style="font-size:13px;color:var(--muted)">step ${step} · implicit rewards β·log(π/π_ref): ${implicit.map((v, i) => `<span style="color:var(--text)">${i + 1}: ${v.toFixed(2)}</span>`).join(' · ')}</div>`;
      if (hist.length > 1) dInfo.append(lineChart({ height: 150, xlabel: 'step', ylabel: 'DPO loss', series: [{ x: hist.map((_, i) => i + 1), y: hist, color: '#c9b8ff' }], ymin: 0 }));
    }
    const b1 = h(`<button class="primary">Step ×10</button>`), b2 = h(`<button>Reset</button>`);
    b1.onclick = () => { for (let i = 0; i < 10; i++) dpoStep(); drawD(); };
    b2.onclick = reset;
    const rr = h(`<div class="row"></div>`);
    rr.append(b1, b2, slider({ label: 'β', min: 0.1, max: 2, step: 0.05, value: beta, fmt: v => v.toFixed(2), onInput: v => { beta = v; } }));
    wd.body.append(rr, dBars, dInfo, h(`<div style="font-size:13px;color:var(--muted);margin-top:6px">Press “Step ×10” a few times. Almost all the probability flows to answer 1, the only answer that wins every pair it is in.
    Answer 2 (correct, just rambling) is pushed down as hard as answer 4 (plain wrong): DPO only knows “rejected”, not “how bad”. Answer 3 rises only through its own pair (3 ≻ 5), and later
    drifts down again because nothing says how it compares with answer 1. DPO enforces the <i>orderings</i> it is given and keeps pushing them, with no target probability to stop at.
    That's both its simplicity and a known weakness.</div>`));
    reset();
  },
};
