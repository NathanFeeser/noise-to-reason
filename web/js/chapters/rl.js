import { T } from '../glossary.js';
import { html, h, callout, deeper, codeRef, widget, lineChart, smooth, esc, slider, select, tldr, recap, aside, formula, src, roadmap } from '../ui.js';
import { get, post, hasModel, checkpoints, latest } from '../api.js';

const pct = (x) => `${Math.round(100 * x)}%`;
const workMark = (v) => v === undefined || v === null ? '' : `<span title="${v ? 'the written equation is correct' : 'the written equation is wrong (miscopied or does not add up)'}" style="font-size:11px;padding:1px 6px;border-radius:8px;margin-left:6px;background:${v ? '#1f3d2b' : '#4a1f24'};color:${v ? 'var(--good)' : 'var(--bad)'}">work ${v ? '✓' : '✗'}</span>`;

export default {
  async render(root) {
    root.innerHTML = html`
<div class="kicker">Chapter 12 · Part III</div>
<h1>RL with verifiable rewards: GRPO</h1>
<p class="lede">After ${T('sft')} our model answers in the right format, but on three-number sums it's right only about half the time. We won't show it more examples. We'll let it <b>try</b>, check its answers with a program, and reinforce whatever worked.</p>
${roadmap('rl')}
${tldr([
  `${T('rl')} trains on the model's <i>own</i> attempts: sample answers, score them, make the good ones more likely.`,
  'Here the score comes from a program that checks the answer, so nobody has to label anything.',
  `${T('grpo')} samples a group of answers per question and rewards each one for beating its siblings.`,
  'It works: accuracy rises a lot. It also backfires in an instructive way.',
  '<b>The lesson:</b> the model optimizes exactly what you check, not what you meant.',
])}
<div class="prose">
<p>The starting point, precisely: with ${T('greedy')} the SFT model gets about half of the three-number sums right. Sampled at ${T('temperature')} 0.8 it gets about 1 in 5. This is the core recipe behind today's ${T('reasoning_model', 'reasoning models')}, at a scale you can watch.</p>
<h2>From imitation to trial and error</h2>
<p>RL has its own vocabulary. Here is the whole loop with the terms in place:</p>
<ol class="flow-steps">
<li>The model is called the ${T('policy')}.</li>
<li>Given a prompt, it samples a response. One sampled response is a ${T('rollout')}.</li>
<li>The response gets a number, the ${T('reward')}. Higher is better.</li>
<li>The policy is updated so that high-reward responses become more likely.</li>
</ol>
<p>The basic tool for step 4 is the ${T('policy_gradient')}.</p>
</div>
${formula({
  say: 'Push up the probability of every token in a response, in proportion to how much better than expected that response did.',
  tex: html`\nabla_\theta J = \mathbb{E}_{y\sim\pi_\theta}\Big[\,A(x,y)\ \nabla_\theta \log \pi_\theta(y\mid x)\Big]`,
  where: [
    [html`J`, 'the goal: the average reward the policy earns. We want it as high as possible'],
    [html`\nabla_\theta J`, 'the direction to move the parameters to raise that average'],
    [html`\mathbb{E}_{y\sim\pi_\theta}[\dots]`, 'the average over responses $y$ sampled from the policy itself'],
    [html`\log \pi_\theta(y\mid x)`, 'the log-probability of the whole response: the sum of the log-probabilities of its tokens'],
    [html`A(x,y)`, `the ${T('advantage')}: reward minus a ${T('baseline')} (what was expected)`],
  ],
})}
<div class="prose">
<p><b>Why subtract a baseline?</b> So that "fine, as usual" gets no push. Only surprises teach.</p>
<p><b>Compare with SFT.</b> There, the gradient raised the probability of a <i>given</i> answer, always with weight 1. RL uses the model's <i>own</i> answers, weighted by how they turned out.</p>

<h2>Verifiable rewards</h2>
<p>Where does the reward come from?</p>
<ul>
<li>In ${T('rlhf')} it came from a learned reward model, which can be gamed.</li>
<li>In ${T('rlvr')} it comes from a program that checks correctness: unit tests for code, exact match for math, a schema validator for tool calls.</li>
</ul>
<p>Ours is a few lines. Read it closely: it only looks at the number after the last "=".</p>
</div>
${src('llm/data.py', 'parse_answer', { open: true, note: 'The verifier. Reward is 1 if this number equals the true sum, otherwise 0.' })}
<div class="prose">
<p><b>Keep that in mind.</b> The model's answers look like <code>27 + 18 + 36 = 81.</code> They restate the problem, then give the total. The reward checks the total and ignores the restated equation. We'll see what that does.</p>

<h2>GRPO: let the group be the baseline</h2>
<p>The advantage needs a baseline: what reward was "expected"? ${T('ppo')} trains a separate value network to estimate it. That network is usually comparable in size to the policy (InstructGPT initialized it from the reward model), so it roughly doubles memory and compute.</p>
<p>GRPO (DeepSeekMath, 2024; popularized by DeepSeek-R1, 2025) throws it away. For each prompt it samples a <b>group</b> of responses and compares them with each other.</p>
</div>
${formula({
  say: 'A response\'s advantage is its reward minus the group\'s average reward, divided by how spread out the group\'s rewards are.',
  tex: html`A_i = \frac{R_i - \operatorname{mean}(R_1,\dots,R_G)}{\operatorname{std}(R_1,\dots,R_G) + \varepsilon}`,
  where: [
    [html`G`, 'the group size: how many responses we sample for one prompt. Ours is 8'],
    [html`R_i`, 'the reward of response number <i>i</i>: 1 if its final number is right, otherwise 0'],
    [html`\operatorname{mean},\ \operatorname{std}`, 'the average and the standard deviation of the 8 rewards (our code uses the sample standard deviation, dividing by $G-1$)'],
    [html`\varepsilon`, 'a tiny number that avoids dividing by zero'],
  ],
  code: ['llm/pipeline.py', 'Run.rl', { from: 'r = torch.tensor([1.0 if', to: 'adv = (r - r.mean())' }],
})}
<div class="prose">
<p>Two worked cases:</p>
<ul>
<li><b>3 of 8 right.</b> The right ones get about +1.2, the wrong ones about −0.7.</li>
<li><b>All 8 right, or all 8 wrong.</b> Every advantage is <b>zero</b>. The prompt teaches nothing.</li>
</ul>
<p>The second case matters. RL can only learn from problems at the edge of the model's ability.</p>
</div>
<p class="lead-in"><b>Look inside real groups</b> from our run: one prompt, 8 sampled answers, their rewards and advantages.</p>
<div id="w-groups"></div>
<div class="prose">
<h3>The update: push, but not too far</h3>
<p>Each batch of rollouts is used for a couple of gradient steps. Every token of a response with positive advantage is pushed up; every token of one with negative advantage is pushed down.</p>
<p>There is one safeguard, borrowed from PPO. Once a token's probability has already changed enough in the helpful direction, it gets no more push. This "clip" stops one batch from dragging the policy too far.</p>
</div>
${src('llm/pipeline.py', 'Run.rl', { open: true, from: 'lp = self._token_logprobs(policy', to: 'loss = (loss_tok * M).sum()', note: '<code>ratio</code> is how much more likely each sampled token has become. <code>surr2</code> is the clipped version. The loss takes the more cautious of the two.' })}
${aside('The math', 'The clipped GRPO objective', `${formula({
  say: 'For every token of every response: advantage × how much more likely the token has become, with that change capped. Average over all tokens.',
  tex: html`\mathcal{L} = -\frac{1}{\sum_i |y_i|}\sum_{i=1}^{G}\sum_{t=1}^{|y_i|} \min\Big(\rho_{i,t}A_i,\ \operatorname{clip}(\rho_{i,t},\,1-\epsilon_{\text{lo}},\,1+\epsilon_{\text{hi}})\,A_i\Big)`,
  where: [
    [html`\rho_{i,t} = \frac{\pi_\theta(y_{i,t}\mid\cdot)}{\pi_{\text{old}}(y_{i,t}\mid\cdot)}`, `the ${T('ratio')}: how much more (or less) likely the updated model makes token <i>t</i> of response <i>i</i>. In the code: <code>ratio</code>`],
    [html`\pi_{\text{old}}`, 'the policy that generated this batch of rollouts, frozen while we take a few gradient steps on it'],
    [html`A_i`, 'the group-relative advantage of response <i>i</i>, from the formula above'],
    [html`\operatorname{clip}(\dots)`, 'the ratio forced into $[1-\\epsilon_{\\text{lo}},\\ 1+\\epsilon_{\\text{hi}}]$. Ours: $\\epsilon_{\\text{lo}}=0.2$, $\\epsilon_{\\text{hi}}=0.28$'],
    [html`|y_i|`, 'the number of tokens in response <i>i</i>'],
  ],
  note: 'Once $\\rho$ leaves the interval in the helpful direction, the gradient becomes zero there. Both $\\pi_\\theta$ and $\\pi_{\\text{old}}$ are evaluated at the sampling temperature, so $\\pi_{\\text{old}}$ really is the distribution the rollouts came from.',
})}`)}
${aside('Detail', 'The exact settings of our run', `<p>Each step: 16 problems × 8 samples = 128 rollouts at temperature 0.8, then 2 gradient passes.</p>
<p>Our implementation follows the 2025 consensus fixes from ${T('dapo')}:</p>
<ul>
<li>average over all tokens in the batch, not per response</li>
<li>asymmetric "clip-higher" ($\\epsilon_{\\text{lo}}=0.2$, $\\epsilon_{\\text{hi}}=0.28$), so unlikely-but-good tokens can grow faster</li>
<li>no ${T('kl')} penalty. We still measure KL to the SFT model so you can see the drift.</li>
</ul>`)}
<div class="prose">
<h2>Our run</h2>
<p>Four curves. The two on top are the story of this chapter: the reward, and the thing the reward doesn't check.</p>
</div>
<div id="w-curves"></div>
<p class="lead-in"><b>Follow three fixed prompts</b> through training, then sample the before-and-after models yourself.</p>
<div id="w-tracked"></div>
<div id="w-live"></div>
<div class="prose">
<h2>What did RL actually change?</h2>
<p id="rl-summary">Two things, and only one of them is what we wanted.</p>
<h3>1. The final number got much more reliable</h3>
<p>Before RL, most wrong answers came from miscopying one of the numbers (often off by 10) and then adding the miscopied numbers correctly. GRPO pushed probability onto responses whose <i>final total</i> matched the true sum.</p>
<h3>2. The written equation stopped meaning anything</h3>
<p>The reward only reads the number after the last "=". Nothing penalizes a restated equation that is wrong.</p>
<p>So after RL the model often writes things like <code>45 + 29 + 17 = 101.</code> for the question 45 + 39 + 17. The total is right, because it's computed from the <i>question</i>. But the equation on the page doesn't add up.</p>
<p>The "Work is valid" curve measures exactly this: the fraction of answers that copy the question correctly <i>and</i> whose every "=" is true.</p>
</div>
${src('llm/data.py', 'work_is_valid', { note: 'The check the reward does <i>not</i> make. We only measure it.' })}
<div class="prose">
<h2>The lesson: reward hacking</h2>
<p>This is ${T('reward_hacking')} in miniature. It is the same failure frontier labs fight at scale.</p>
<p>A ${T('cot', 'chain of thought')} (CoT) that <i>looks</i> like reasoning but isn't what actually produced the answer is called <b>unfaithful</b>. The fix is never "trust the model". It is one of:</p>
<ul>
<li>check more of what you care about (here: also verify the restated equation), or</li>
<li>reward the process, not only the outcome.</li>
</ul>
</div>
${callout('warn', 'Try fixing it', `In <code>llm/pipeline.py</code> (inside <code>Run.rl()</code>), change the reward to also require valid work:
<code>1.0 if D.parse_answer(t) == ans and D.work_is_valid(t, q) else 0.0</code>, then rerun only the RL stage with <code>python -m llm.pipeline --stage rl</code>.
Does the "work is valid" curve go up now? Does accuracy still improve?<br><br>You can also try breaking it in the <a href="#/lab">Training Lab</a>. With a group size of 2,
most groups are all-right or all-wrong, so the advantage is zero and nothing is learned. With a learning rate 10× higher the KL explodes and accuracy collapses.`)}
${aside('Research', 'Does RL teach new skills, or sharpen old ones?', `<p>Our result matches a 2025 finding at much larger scale: RLVR mostly improves ${T('pass_at_k', 'pass@1')} by <b>sharpening</b> behavior the base model already has, rather than teaching new abilities. It can even shrink the set of problems solvable with many tries (Yue et al. 2025).</p>
<p><b>What happened to "showing the work"?</b> Our SFT data sometimes showed the work (<code>27 + 18 + 36 = 45 + 36 = 81.</code>). For this tiny model the step-by-step path wasn't more reliable, and the reward doesn't care how the answer is reached, so RL let it die out.</p>
<p>DeepSeek-R1-Zero (RL applied directly to a base model, with no SFT first) went the other way: longer CoTs <i>did</i> raise accuracy, so responses grew longer and "aha moments" of self-correction appeared without being demonstrated. Later work found such self-reflection was already latent in base models, and attributed part of the length growth to a bias in GRPO's loss (Liu et al. 2025, the ${T('drgrpo')} paper).</p>
<p>Either way, RL finds whatever strategy the reward pays for, given what the model can already do.</p>`)}
${aside('In production · 2026', 'The GRPO family, and RL beyond math', `<table class="t">
<tr><th>variant</th><th>what it changes</th><th>why</th></tr>
<tr><td>${T('drgrpo')}</td><td>drops per-response length normalization and std scaling</td><td>both bias updates, e.g. long wrong answers get penalized less per token</td></tr>
<tr><td>${T('dapo')}</td><td>clip-higher, dynamic sampling (skip all-same groups), token-level loss, overlong penalties</td><td>stability and efficiency in long-CoT RL</td></tr>
<tr><td>${T('gspo')}</td><td>importance ratio and clipping per <i>sequence</i>, not per token</td><td>less noise; much more stable for ${T('moe')} models (used for Qwen3)</td></tr>
<tr><td>${T('cispo')}</td><td>clips the importance weight but keeps every token's gradient</td><td>rare "fork" tokens (like "Wait,") still learn (MiniMax-M1)</td></tr>
</table>
<p><b>Code:</b> reward = unit tests pass.</p>
<p><b>Agents:</b> ${T('agentic_rl')} in sandboxes with tools, rewarded on task completion (GLM-5 runs reasoning RL → agentic RL → general RL; Kimi trains parallel sub-agents).</p>
<p><b>Fuzzy tasks:</b> ${T('rubric', 'rubric rewards')} and ${T('grm', 'generative reward models')} extend RL to writing, advice and analysis.</p>
<p><b>Merging specialists:</b> DeepSeek-V4 trains separate expert models with SFT + GRPO, then merges them into one with ${T('opd')}.</p>
<p><b>Reward hacking never goes away.</b> You just watched a 800k-parameter model do it in 200 steps. Large models learn to special-case unit tests, or to print the answer format without doing the work. Verifiers have to check what you actually care about, and be adversarially robust.</p>`)}
${recap([
  'RL learns from the model\'s own sampled answers, weighted by reward.',
  'A verifiable reward is a program that checks the answer. No labels needed.',
  'GRPO\'s baseline is the group: you are rewarded for beating your siblings. Groups that are all right or all wrong teach nothing.',
  'The model optimizes exactly what the reward checks. Ours checked only the final number, so the written work became meaningless.',
], `training is finished. <a href="#/inference">Inference & serving</a> covers what it takes to run a model for real users.`)}
${src('llm/pipeline.py', 'Run.rl', { note: 'The whole GRPO stage, about 100 lines: rollouts, advantages, clipped updates, and all the measurements plotted above.' })}
${deeper([
  ['DeepSeekMath (introduces GRPO)', 'https://arxiv.org/abs/2402.03300', 'Shao et al. 2024'],
  ['DeepSeek-R1', 'https://arxiv.org/abs/2501.12948', 'RL alone (R1-Zero) produces long chain-of-thought reasoning'],
  ['DAPO', 'https://arxiv.org/abs/2503.14476', 'open large-scale RL recipe; the tweaks we use'],
  ['Understanding R1-Zero-Like Training: A Critical Perspective (Dr. GRPO)', 'https://arxiv.org/abs/2503.20783', 'Liu et al. 2025'],
  ['GSPO', 'https://arxiv.org/abs/2507.18071', 'Qwen team 2025'],
  ['Does Reinforcement Learning Really Incentivize Reasoning Capacity in LLMs Beyond the Base Model?', 'https://arxiv.org/abs/2504.13837', 'Yue et al. 2025: the sharpening finding'],
  ['Build a Reasoning Model (From Scratch)', 'https://github.com/rasbt/reasoning-from-scratch', 'Sebastian Raschka (Manning, 2026): GRPO and inference-time scaling in code'],
  ['RLHF Book: RL with verifiable rewards', 'https://rlhfbook.com/', 'Nathan Lambert'],
  ['Spinning Up in Deep RL', 'https://spinningup.openai.com/en/latest/spinningup/rl_intro.html', 'OpenAI: RL fundamentals and policy gradients'],
])}
`;
    if (!hasModel()) return;
    const hist = (await get('/api/history')).rl;
    if (!hist) { root.querySelector('#w-curves').append(h(`<div class="empty">No RL run yet. Run the RL stage in the <a href="#/lab">Training Lab</a>.</div>`)); return; }
    const hasValid = Array.isArray(hist.eval_work_valid) && hist.eval_work_valid.length === hist.eval_step.length;
    // ---------------------------------------------------------------- summary numbers from this run
    {
      const e0 = hist.eval_acc[0], e1 = hist.eval_acc[hist.eval_acc.length - 1];
      const mean = (a) => a.reduce((x, y) => x + y, 0) / Math.max(1, a.length);
      const r0 = mean(hist.reward.slice(0, 10)), r1 = mean(hist.reward.slice(-10));
      let s = `In this run, greedy accuracy on the fixed test set went from <b>${pct(e0)}</b> to <b>${pct(e1)}</b>, and the sampled reward from about ${pct(r0)} to ${pct(r1)}.`;
      if (hasValid) s += ` Over the same steps, the share of greedy answers whose written work is valid went from <b>${pct(hist.eval_work_valid[0])}</b> to <b>${pct(hist.eval_work_valid[hist.eval_work_valid.length - 1])}</b>.`;
      root.querySelector('#rl-summary').innerHTML = s + ' Two things changed, and only one of them is what we wanted:';
    }
    // ---------------------------------------------------------------- curves
    rlCurvesWidget(root.querySelector('#w-curves'), hist);


    // ---------------------------------------------------------------- groups
    rlGroupsWidget(root.querySelector('#w-groups'), hist);

    // ---------------------------------------------------------------- tracked prompts
    const wt = widget('Three prompts, followed through RL', 'Each dot is a pass rate estimated from only 16 samples at temperature 0.8, so expect noise of about ±12 percentage points. Pick a prompt to compare its samples before and after RL.');
    root.querySelector('#w-tracked').append(wt.el);
    const tr = hist.tracked;
    const colors = ['#4ade80', '#5cc8ff', '#ff9f43'];
    wt.body.append(lineChart({ height: 220, xlabel: 'RL step', ylabel: 'pass rate (16 samples)', ymin: 0, ymax: 1, series: tr[0].tracked.map((p, k) => ({ name: p.prompt, x: tr.map(s => s.step), y: tr.map(s => s.tracked[k].pass_rate), color: colors[k], dots: true })) }));
    const first = tr[0], last = tr[tr.length - 1];
    const gains = first.tracked.map((p, k) => last.tracked[k].pass_rate - p.pass_rate);
    let pk = gains.indexOf(Math.max(...gains));
    const cmp = h(`<div class="grid2" style="margin-top:12px"></div>`);
    const drawCmp = () => {
      cmp.innerHTML = '';
      for (const [lab, s] of [['before RL (SFT model)', first], [`after ${last.step} GRPO steps`, last]]) {
        const col = h(`<div><div class="pill ${s === first ? 'stage-sft' : 'stage-rl'}">${lab}</div></div>`);
        const p = s.tracked[pk];
        const vr = p.valid_rate !== undefined ? ` · valid work ${(100 * p.valid_rate).toFixed(0)}%` : '';
        col.append(h(`<div style="font-family:var(--mono);font-size:13px;margin:8px 0">${esc(p.prompt)} (= ${p.answer}) · pass rate ${(100 * p.pass_rate).toFixed(0)}%${vr}</div>`));
        col.append(h(`<div class="samples">${p.samples.map(x => `<div class="sample ${x.correct ? 'good' : 'bad'}" style="padding:5px 10px">${x.correct ? '✓' : '✗'} ${esc(x.text)}${workMark(x.valid)}</div>`).join('')}</div>`));
        cmp.append(col);
      }
    };
    const pick = select(first.tracked.map((p, k) => ({ value: String(k), label: p.prompt })), String(pk), (v) => { pk = +v; drawCmp(); });
    const pickRow = h(`<div class="row" style="margin-top:10px"><span style="font-size:13px;color:var(--muted)">compare samples for</span></div>`);
    pickRow.append(pick);
    wt.body.append(pickRow, cmp);
    drawCmp();

    // ---------------------------------------------------------------- live rollouts
    rlLiveWidget(root.querySelector('#w-live'));
  },
};

export function rlCurvesWidget(el, hist) {
  const hasValid = Array.isArray(hist.eval_work_valid) && hist.eval_work_valid.length === hist.eval_step.length;
    const wc = widget('Our GRPO run', `${hist.step.length} steps. Reward = fraction of the 128 sampled answers (temperature 0.8) whose final number was right.
      Test accuracy = greedy accuracy on a fixed set of 200 problems (a few may also appear among the random training problems).`);
    el.append(wc.el);
    const g = h(`<div class="grid2"></div>`); wc.body.append(g);
    const a = h(`<div></div>`), b = h(`<div></div>`), c = h(`<div></div>`), d = h(`<div></div>`);
    g.append(a, d, b, c);  // reward next to what the reward misses
    a.append(h(`<h5 style="margin:0 0 4px">What the reward sees</h5>`), lineChart({ height: 220, xlabel: 'RL step', ylabel: 'fraction correct', ymin: 0, ymax: 1, series: [
      { name: 'train reward (smoothed)', x: hist.step, y: smooth(hist.reward, 0.85), color: '#ffd08a', width: 2 },
      { name: 'train reward (raw)', x: hist.step, y: hist.reward, color: '#ffd08a', opacity: 0.2, width: 1 },
      { name: 'test accuracy (greedy)', x: hist.eval_step, y: hist.eval_acc, color: '#4ade80', dots: true },
    ] }));
    d.append(h(`<h5 style="margin:0 0 4px">What the reward doesn't see</h5>`), lineChart({ height: 220, xlabel: 'RL step', ylabel: 'fraction of answers', ymin: 0, ymax: 1, series: [
      ...(hasValid ? [
        { name: 'work is valid (greedy test set)', x: hist.eval_step, y: hist.eval_work_valid, color: '#f87171', dots: true },
        { name: 'work is valid (training samples, smoothed)', x: hist.step, y: smooth(hist.work_valid, 0.85), color: '#f87171', opacity: 0.45 },
      ] : []),
      { name: '“shows steps” (has an intermediate sum)', x: hist.step, y: smooth(hist.steps_frac, 0.85), color: '#ff9f43' },
    ] }));
    b.append(h(`<h5 style="margin:0 0 4px">Is there a learning signal?</h5>`), lineChart({ height: 200, xlabel: 'RL step', ylabel: 'fraction of groups', ymin: 0, ymax: 1, series: [
      { name: 'groups with ≥1 correct', x: hist.step, y: smooth(hist.solved_groups, 0.85), color: '#5cc8ff' },
      { name: 'groups with zero advantage (no signal)', x: hist.step, y: smooth(hist.zero_adv_frac, 0.85), color: '#9b8cff' },
    ] }));
    c.append(h(`<h5 style="margin:0 0 4px">How far has the policy drifted?</h5>`), lineChart({ height: 200, xlabel: 'RL step', ylabel: 'KL to SFT model (nats/token)', ymin: 0, series: [{ name: 'KL(π ‖ π_ref) per token', x: hist.step, y: smooth(hist.kl, 0.8), color: '#c9b8ff' }] }));
}

export function rlGroupsWidget(el, hist) {
    const wg = widget('Inside a GRPO group', 'One prompt, 8 sampled answers, their rewards, and the group-relative advantage each receives. Green bars are reinforced, red ones suppressed. The “work” tag is NOT part of the reward; it shows whether the written equation is correct.');
    el.append(wg.el);
    const ex = hist.examples;
    const gv = h(`<div style="margin-top:10px"></div>`);
    const drawG = (i) => {
      const e = ex[i];
      gv.innerHTML = `<div style="font-family:var(--mono);margin-bottom:8px">step ${e.step} · <b>${esc(e.prompt)}</b> <span style="color:var(--muted)">(answer ${e.answer}; group mean reward ${(e.rewards.reduce((x, y) => x + y, 0) / e.rewards.length).toFixed(2)})</span></div>`;
      const t = h(`<table class="t"><tr><th>#</th><th>response</th><th style="text-align:right">reward</th><th>advantage</th></tr></table>`);
      const amax = Math.max(1, ...e.advantages.map(Math.abs));
      e.responses.forEach((r, k) => {
        const A = e.advantages[k], w = 58 * Math.abs(A) / amax;
        t.append(h(`<tr><td class="num">${k + 1}</td><td class="mono">${esc(r)}${workMark(e.valid?.[k])}</td><td class="num">${e.rewards[k]}</td>
          <td><div style="display:flex;align-items:center;gap:8px"><div style="width:120px;height:10px;position:relative;background:#0c1220;border-radius:3px">
          <div style="position:absolute;left:60px;top:-2px;width:1px;height:14px;background:var(--line2)"></div>
          <div style="position:absolute;left:${A >= 0 ? 60 : 60 - w}px;width:${w}px;height:10px;background:${A >= 0 ? 'var(--good)' : 'var(--bad)'};border-radius:3px"></div></div>
          <span class="mono" style="font-size:12px">${A > 0 ? '+' : ''}${A.toFixed(2)}</span></div></td></tr>`));
      });
      gv.append(t);
    };
    wg.body.append(slider({ label: 'example', min: 0, max: ex.length - 1, value: 0, fmt: v => `step ${ex[v].step}`, onInput: drawG }), gv);
    drawG(0);
}

export function rlLiveWidget(el) {
    const wl = widget('Sample it yourself', 'Draw 16 rollouts from the SFT model and the final RL model for the same problem (temperature 0.8). Each “New problem” is random, so you can test generalization. ✓/✗ is the reward; the “work” tag checks the written equation.');
    el.append(wl.el);
    const rnd = () => { const r = () => 10 + Math.floor(Math.random() * 40); return `What is ${r()} + ${r()} + ${r()}?`; };
    const inp = h(`<input type="text" value="What is 33 + 28 + 19?" style="flex:1">`);
    const newP = h(`<button>New problem</button>`), go = h(`<button class="primary">Sample 16 × 2</button>`);
    const rr = h(`<div class="row"></div>`); rr.append(inp, newP, go);
    const out = h(`<div class="grid2" style="margin-top:12px"></div>`);
    wl.body.append(rr, out);
    const run = async () => {
      out.innerHTML = '<div class="loading">Sampling</div>';
      const [s, r] = await Promise.all([latest('sft'), latest('rl')].map(ck => post('/api/rollouts', { prompt: inp.value, ckpt: ck, n: 16, temperature: 0.8 })));
      out.innerHTML = '';
      for (const [lab, res, cls] of [['SFT model', s, 'stage-sft'], ['after GRPO', r, 'stage-rl']]) {
        const ok = res.rewards.filter(x => x === 1).length;
        const okValid = res.valid ? res.rewards.filter((x, k) => x === 1 && res.valid[k]).length : null;
        const col = h(`<div><div><span class="pill ${cls}">${lab}</span> <b style="margin-left:8px">${ok}/16 correct</b>${okValid !== null ? ` <span style="color:var(--muted)">(${okValid} with valid work)</span>` : ''} <span style="color:var(--muted)">· answer ${res.truth}</span></div></div>`);
        col.append(h(`<div class="samples" style="margin-top:8px">${res.responses.map((x, k) => `<div class="sample ${res.rewards[k] ? 'good' : 'bad'}" style="padding:4px 10px;font-size:12.5px">${res.rewards[k] ? '✓' : '✗'} ${esc(x)}${workMark(res.valid?.[k])}</div>`).join('')}</div>`));
        out.append(col);
      }
    };
    newP.onclick = () => { inp.value = rnd(); run(); };
    go.onclick = run;
    run();
}
