import { T } from '../glossary.js';
import { html, h, callout, deeper, widget, slider, probBars, lineChart, tldr, recap, aside, formula, src, roadmap } from '../ui.js';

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
<p class="lede">For "What is 27 + 18 + 36?" there is one right answer. For "Explain this bug" or "Write a kinder email" there isn't, but people can still easily say which of two answers is <i>better</i>.</p>
${roadmap('preferences')}
${tldr([
  'Preference learning turns "A is better than B" judgments into a training signal.',
  `The classic recipe, ${T('rlhf')}, first trains a second model to score answers, then pushes the language model toward high scores.`,
  'A leash keeps the model close to where it started, because the scorer is imperfect and can be fooled.',
  `${T('dpo')} gets a similar result with one simple loss and no scorer.`,
  'This chapter is concept-only: our tiny model doesn\'t run these methods, but three small demos do, in your browser.',
])}
<div class="prose">
<h2>The classic recipe: RLHF</h2>
<p>RLHF comes from InstructGPT (2022) and is the method behind the original ChatGPT. It has three stages.</p>
<ol class="flow-steps">
<li><b>${T('sft')}</b> on a base model. That was the previous chapter.</li>
<li><b>Train a ${T('rm')}.</b> Sample two responses to a prompt and ask a person which is better. Repeat hundreds of thousands of times. Then train a model that gives any response one number, so that preferred responses score higher.</li>
<li><b>Improve the ${T('llm')} against the reward model</b> with ${T('rl')}, while keeping it close to the SFT model.</li>
</ol>
<h3>Stage 2 in detail: learning a score from comparisons</h3>
<p>The reward model never sees a "correct" score. It only sees pairs with a winner. The standard way to learn from pairs is the ${T('bt')}: the bigger the score gap, the more confident the prediction that the higher one wins.</p>
</div>
${formula({
  say: 'The chance that answer W beats answer L depends only on the gap between their scores. Train the scores so the real winners get a high chance.',
  tex: html`P(y_w \succ y_l) = \sigma\big(r_\phi(x,y_w) - r_\phi(x,y_l)\big), \qquad \mathcal{L}_{\text{RM}} = -\log P(y_w \succ y_l)`,
  where: [
    [html`x`, 'the prompt'],
    [html`y_w,\ y_l`, 'the response the person preferred (the "winner") and the other one (the "loser")'],
    [html`r_\phi(x, y)`, 'the reward model: one number for how good response $y$ is. $\\phi$ stands for its parameters'],
    [html`\sigma(z) = \frac{1}{1+e^{-z}}`, `the ${T('sigmoid')}: squashes any score gap into a probability between 0 and 1`],
    [html`\succ`, '"is preferred to"'],
  ],
})}
<div id="w-bt"></div>
<div class="prose">
<h3>Stage 3 in detail: reward, with a leash</h3>
<p>Now the language model is trained to write responses the reward model scores highly. But there is a catch.</p>
<p>The reward model is only an imperfect stand-in for human judgment. Push too hard and the model finds its blind spots: longer answers, flattery, confident-sounding nonsense. This is ${T('reward_hacking')}.</p>
<p>The fix is a leash. A penalty grows the further the model drifts from the SFT model it started as, called the ${T('ref_model')}.</p>
</div>
${formula({
  say: 'Maximize the average reward of the model\'s own responses, minus a penalty for drifting away from the reference model.',
  tex: html`\max_{\pi_\theta}\ \mathbb{E}_{y\sim\pi_\theta(\cdot\mid x)}\big[r_\phi(x,y)\big] \;-\; \beta\, \mathrm{KL}\big(\pi_\theta(\cdot\mid x)\,\|\,\pi_{\text{ref}}(\cdot\mid x)\big)`,
  where: [
    [html`\pi_\theta`, `the model being trained. In RL it is called the ${T('policy')}`],
    [html`\mathbb{E}_{y\sim\pi_\theta}[\dots]`, 'the average over responses $y$ sampled from the model itself'],
    [html`\pi_{\text{ref}}`, 'the reference model: a frozen copy of the SFT model'],
    [html`\mathrm{KL}(\dots\|\dots)`, `the ${T('kl')}: a measure of how different two probability distributions are. 0 means identical`],
    [html`\beta`, 'the length of the leash. Larger means stay closer to the reference'],
  ],
})}
<div class="prose">
<h2>What the best possible answer looks like</h2>
<p>That objective has an exact solution. The best policy takes the reference model's probabilities and boosts each response according to its reward.</p>
</div>
${formula({
  say: 'New probability of a response = its old probability × a boost that grows with its reward, then rescaled so everything sums to 1.',
  tex: html`\pi^*(y\mid x) = \frac{1}{Z(x)}\,\pi_{\text{ref}}(y\mid x)\,\exp\!\big(r(x,y)/\beta\big)`,
  where: [
    [html`\pi^*`, 'the best possible policy for this objective'],
    [html`\exp(r/\beta)`, 'the boost: bigger reward, bigger boost. A small $\\beta$ makes the boost more extreme'],
    [html`Z(x)`, 'a normalizing constant: whatever number makes the probabilities sum to 1'],
  ],
})}
<p class="lead-in"><b>Try the leash.</b> Five candidate answers to "What does a duck say?". Large β: barely move from the reference. Small β: put everything on the highest-reward answer.</p>
<div id="w-opt"></div>
<div class="prose">
<h2>How stage 3 is actually optimized: PPO</h2>
<p>Classically the objective is optimized with ${T('ppo')}. In outline:</p>
<ol class="flow-steps">
<li>Sample responses from the current policy.</li>
<li>Score them with the reward model.</li>
<li>For each token, estimate its ${T('advantage')}: did things go better or worse than expected from here? The "expected" part comes from a separately trained ${T('value_fn')}.</li>
<li>Take a few gradient steps that make good tokens more likely and bad tokens less likely, but stop pushing any token whose probability has already moved far enough. That limit is the "clip".</li>
</ol>
<p><b>It works, but it's heavy.</b> During training you hold <b>four</b> large models in memory: policy, reference, reward model and value model. The value model is often comparable in size to the policy and is commonly initialized from the reward model. PPO is also notoriously sensitive to ${T('hyperparam', 'hyperparameters')}.</p>
<p>Two simplifications took over:</p>
<ul>
<li><b>DPO</b> drops RL entirely (below).</li>
<li><b>${T('grpo')}</b> drops the value model (<a href="#/rl">next chapter</a>).</li>
</ul>
</div>
${aside('The math', 'PPO\'s clipped objective', `${formula({
  say: 'Reward each token in proportion to its advantage times how much more likely it has become, but stop giving credit once that change passes a limit.',
  tex: html`\mathcal{L}_{\text{PPO}} = -\,\mathbb{E}_t\Big[\min\big(\rho_t A_t,\ \operatorname{clip}(\rho_t, 1-\epsilon, 1+\epsilon)\,A_t\big)\Big]`,
  where: [
    [html`\rho_t = \pi_\theta / \pi_{\text{old}}`, `the ${T('ratio', 'probability ratio')}: how much more (or less) likely the updated model makes this token than $\\pi_{\\text{old}}$, the policy as it was when the batch was sampled`],
    [html`A_t`, 'the advantage of token <i>t</i>: positive if things went better than expected'],
    [html`\operatorname{clip}(\rho, 1-\epsilon, 1+\epsilon)`, 'the ratio forced into the range $[1-\\epsilon,\\ 1+\\epsilon]$'],
    [html`\min(\dots)`, 'take the more pessimistic of the two versions'],
  ],
  note: 'Once $\\rho$ moves beyond the interval in the direction the advantage favors, the gradient for that token is zero. (The ratio itself can still end up outside the interval; it just gets no further push.)',
})}`)}
<div class="prose">
<h2>DPO: preference learning without RL</h2>
<p>DPO (2023) starts from a neat observation. The "best possible answer" formula above links rewards and policies. So you can run it backwards: any policy implies a reward.</p>
<p>That means the reward model is unnecessary. Train the policy directly on the comparison data, using how much it has moved from the reference as the score.</p>
</div>
${formula({
  say: 'Make the model raise the probability of the preferred answer, relative to the reference model, by more than it raises the rejected one.',
  tex: html`\mathcal{L}_{\text{DPO}} = -\log\sigma\Big(\beta \log\frac{\pi_\theta(y_w\mid x)}{\pi_{\text{ref}}(y_w\mid x)} \;-\; \beta\log\frac{\pi_\theta(y_l\mid x)}{\pi_{\text{ref}}(y_l\mid x)}\Big)`,
  where: [
    [html`\log\frac{\pi_\theta(y\mid x)}{\pi_{\text{ref}}(y\mid x)}`, 'how much more likely the model now makes response $y$ than the reference did. This plays the role of the reward ("implicit reward")'],
    [html`y_w,\ y_l`, 'the preferred and the rejected response'],
    [html`\sigma,\ \beta`, 'the same sigmoid and leash strength as before'],
  ],
  note: 'It is the Bradley–Terry loss from stage 2, with the implicit reward plugged in.',
})}
<div class="prose">
<p><b>What you no longer need:</b> a reward model, sampling, a value network. It is a classification-style loss on a fixed dataset of (prompt, chosen, rejected) triples.</p>
</div>
<p class="lead-in"><b>Run DPO in your browser</b> on the five-answer toy, with three preference pairs.</p>
<div id="w-dpo"></div>
${aside('The math', 'Where the DPO loss comes from', `<p>Take the optimal-policy formula and solve it for the reward:</p>
<p>$$r(x,y) = \\beta \\log \\frac{\\pi^*(y\\mid x)}{\\pi_{\\text{ref}}(y\\mid x)} + \\beta\\log Z(x)$$</p>
<p>Plug that into the Bradley–Terry loss. The loss only uses the <i>difference</i> of two rewards for the same prompt, so the $Z(x)$ terms cancel. What is left is a loss on the policy itself: the formula above.</p>`)}
${aside('In production · 2026', 'Where preference tuning sits today', `<p>Preference optimization is still used for style, helpfulness and safety, but rarely alone. A typical modern stack:</p>
<ol>
<li>SFT</li>
<li>preference tuning (DPO or online variants, often with AI-generated labels via ${T('rlaif')} / ${T('constitutional')})</li>
<li>large-scale ${T('rlvr')} for reasoning</li>
<li>${T('agentic_rl')}</li>
<li>a general RL pass using ${T('rubric', 'rubric rewards')} and ${T('grm', 'generative reward models')}: LLM judges that write a critique before scoring</li>
</ol>
<p>DeepSeek-V4, for example, trains its judge with RL as well.</p>`)}
${recap([
  'When there is no single right answer, comparisons ("A is better than B") can still train a model.',
  'RLHF: learn a reward model from comparisons, then optimize the language model against it.',
  'A KL leash to a reference model limits reward hacking.',
  'DPO skips the reward model and RL: one loss on (prompt, chosen, rejected) triples.',
], `preferences are fuzzy. When a program can <i>check</i> the answer, something stronger is possible: <a href="#/rl">RL with verifiable rewards</a>.`)}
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
