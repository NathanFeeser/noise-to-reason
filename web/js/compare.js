// Comparison pages (/compare/<slug>): two or three things people confuse, side by side, with something live.
// Same fields as web/js/tools.js. Facts come from the chapters and glossary; numbers from our own runs are
// read from generated data modules (web/js/data/), never typed here.
import { T } from './glossary.js';
import { html, h, src, lineChart, widget } from './ui.js';
import { get } from './api.js';
import { RUN } from './data/run.js';
import { MUON_VS_ADAMW as MVA } from './data/muon-vs-adamw.js';

const pct = (x) => `${Math.round(100 * x)}%`;
const last = (a) => a[a.length - 1];
const rl = async () => ({ m: await import('./chapters/rl.js'), hist: (await get('/api/history')).rl });

/** Muon + AdamW against AdamW only: the two measured loss curves. No model needed: the data ships with the page. */
function muonChart(el) {
  const w = widget('Two pretraining runs of the same model', `Same data, model, seed, schedule and ${MVA.muon.steps.toLocaleString()} steps. Blue: matrices on Muon, the rest on AdamW (the guide's default). Orange: everything on AdamW. Dots are validation loss on held-out text; faint lines are training loss.`);
  el.append(w.el);
  const series = (d, color, name) => [
    { name: `${name}: training loss`, x: d.step, y: d.loss, color, opacity: 0.3, width: 1 },
    { name: `${name}: validation loss`, x: d.val_step, y: d.val, color, dots: true, width: 2 },
  ];
  w.body.append(lineChart({ height: 280, xlabel: 'step', ylabel: 'cross-entropy (nats)', ymin: 0, ymax: 6.6, series: [...series(MVA.muon, '#5cc8ff', 'Muon + AdamW'), ...series(MVA.adamw, '#ff9f43', 'AdamW only')] }));
  w.body.append(h(`<div style="font-size:13px;color:var(--muted);margin-top:10px">The same curves on a log-scale step axis, where the early difference is visible:</div>`));
  w.body.append(lineChart({ height: 220, logx: true, xlabel: 'step + 1 (log scale)', ylabel: 'validation loss', ymin: 0, series: [
    { name: 'Muon + AdamW', x: MVA.muon.val_step.map(s => s + 1), y: MVA.muon.val, color: '#5cc8ff', dots: true, width: 2 },
    { name: 'AdamW only', x: MVA.adamw.val_step.map(s => s + 1), y: MVA.adamw.val, color: '#ff9f43', dots: true, width: 2 },
  ] }));
}
/** The measured result, in words and a table, computed from the data. */
function muonResult() {
  const a = MVA.muon, b = MVA.adamw, fa = last(a.val), fb = last(b.val);
  const lead = fa < fb ? 'Muon + AdamW' : 'AdamW only';
  const gap = Math.abs(fa - fb);
  const rows = a.val_step.map((s, i) => `<tr><td class="num">${s.toLocaleString()}</td><td class="num">${a.val[i].toFixed(3)}</td><td class="num">${b.val[i].toFixed(3)}</td><td>${Math.abs(a.val[i] - b.val[i]) < 0.005 ? 'level' : a.val[i] < b.val[i] ? 'Muon + AdamW' : 'AdamW only'}</td></tr>`).join('');
  const wins = a.val_step.filter((_, i) => a.val[i] < b.val[i] - 0.005).length;
  return `<p><b>Final validation loss:</b> ${fa.toFixed(3)} with Muon + AdamW, ${fb.toFixed(3)} with AdamW only. ${gap < 0.005 ? 'The two finished level.' : `${lead} finished lower, by ${gap.toFixed(3)} nats.`}
Muon + AdamW was ahead at ${wins} of the ${a.val_step.length} checkpoints.</p>
<table class="t narrow"><tr><th>step</th><th>Muon + AdamW</th><th>AdamW only</th><th>lower</th></tr>${rows}</table>`;
}

export const COMPARES = [
  // ---------------------------------------------------------------------------------------------- GRPO / PPO / DPO
  {
    slug: 'grpo-vs-ppo-vs-dpo', chapter: 'rl', model: true, slots: 1,
    title: 'GRPO vs PPO vs DPO',
    seo: 'GRPO vs PPO vs DPO: three ways to post-train a language model, compared',
    desc: 'PPO, GRPO and DPO all push a language model toward better answers, but they need different things: a value network, a group of samples, or a fixed set of preference pairs. A side-by-side table, plus real GRPO groups from a live run.',
    lede: 'All three improve a language model after it has learned to chat. <b>PPO and GRPO</b> learn from the model\'s own sampled answers and a score for each. <b>DPO</b> learns from a fixed list of "this answer is better than that one". GRPO is PPO without its most expensive part.',
    mount: async (a) => { const { m, hist } = await rl(); m.rlGroupsWidget(a, hist); },
    body: () => html`
<h2>Side by side</h2>
<table class="t">
<tr><th></th><th>${T('ppo')}</th><th>${T('grpo')}</th><th>${T('dpo')}</th></tr>
<tr><td><b>Learns from</b></td><td>its own sampled answers, each with a score</td><td>its own sampled answers, each with a score</td><td>a fixed dataset of (prompt, chosen answer, rejected answer)</td></tr>
<tr><td><b>Samples during training?</b></td><td>yes</td><td>yes, a group of answers per prompt</td><td>no</td></tr>
<tr><td><b>How it knows what was "expected"</b></td><td>a separately trained ${T('value_fn')}</td><td>the average score of the group</td><td>not needed</td></tr>
<tr><td><b>Models held in memory</b></td><td>four: the model, a frozen reference, a reward model and a value model</td><td>the model, plus whatever produces the score</td><td>the model and a frozen reference</td></tr>
<tr><td><b>Where it came from</b></td><td>the classic recipe behind the original ChatGPT (InstructGPT, 2022)</td><td>DeepSeekMath (2024), popularized by DeepSeek-R1 (2025)</td><td>2023</td></tr>
<tr><td><b>Typical use today</b></td><td>largely replaced by the other two</td><td>training reasoning on math and code, where a program can check answers</td><td>style, helpfulness and safety, from preference data</td></tr>
</table>
<h2>What they share</h2>
<p>PPO and GRPO use the same safeguard. Each batch of sampled answers is reused for a few gradient steps, and once a token's probability has already moved far enough in the helpful direction it gets no more push. That "clip" stops one batch from dragging the model too far.</p>
<p>All three also care about the model staying near where it started. Classic PPO-based training penalizes drifting from a frozen ${T('ref_model')}, and DPO builds the same reference into its loss. This guide's GRPO run uses no such penalty, following the 2025 ${T('dapo')} recipe, and only measures the drift.</p>
<h2>What GRPO removes from PPO</h2>
<p>PPO's value network estimates what reward was "expected" at each point, so that only surprises teach. It is usually comparable in size to the model being trained, so it roughly doubles memory and compute.</p>
<p>GRPO throws it away. For each prompt it samples a group of answers and compares them with each other: an answer's ${T('advantage')} is its reward minus the group average, divided by the group's spread. The table above shows real groups from our run.</p>
${src('llm/pipeline.py', 'Run.rl', { open: true, from: 'r = torch.tensor([1.0 if', to: 'adv = (r - r.mean())', note: 'GRPO\'s whole replacement for the value network.' })}
<h2>What DPO removes from both</h2>
<p>DPO drops the sampling, the reward model and the value network. It needs only pairs of answers where one was preferred, and trains with a single classification-style loss: raise the probability of the chosen answer, relative to the reference model, by more than the rejected one.</p>
<p>The price is that it can only learn from the pairs it is given. PPO and GRPO can discover answers nobody wrote down, because they score whatever the model tries.</p>
<h2>How to choose</h2>
<ul>
<li><b>You have pairs of better and worse answers, and no way to score new ones:</b> DPO.</li>
<li><b>You can score any answer automatically</b> (tests pass, the number matches): GRPO.</li>
<li><b>PPO</b> works, but it is heavy and notoriously sensitive to ${T('hyperparam', 'hyperparameters')}, which is why the other two took over.</li>
</ul>
<p>Real pipelines use more than one. A typical modern stack runs ${T('sft')}, then preference tuning with DPO or a variant, then large-scale RL with a GRPO-family algorithm.</p>`,
    faq: () => [
      ['Is GRPO better than PPO?', 'It is cheaper: it needs no value network, which roughly halves memory and compute, and it has become the usual choice for reinforcement learning on language models. It also has a weakness PPO lacks: when every answer in a group gets the same reward, that prompt teaches nothing.'],
      ['Is DPO reinforcement learning?', 'Not in the usual sense. It does not sample answers or score them during training. It is a supervised loss on a fixed dataset of preferred and rejected answers, derived from the same objective that reinforcement learning from human feedback optimizes.'],
      ['Can GRPO and DPO be used together?', 'Yes, and they usually are, at different stages: preference tuning for style and helpfulness, then reinforcement learning with a GRPO-family method for reasoning on tasks whose answers can be checked.'],
    ],
  },
  // ---------------------------------------------------------------------------------------------- RLHF / RLVR / RLAIF
  {
    slug: 'rlhf-vs-rlvr-vs-rlaif', chapter: 'rl', model: true, slots: 1,
    title: 'RLHF vs RLVR vs RLAIF',
    seo: 'RLHF vs RLVR vs RLAIF: where the reward comes from',
    desc: 'RLHF, RLAIF and RLVR all train a language model by rewarding good answers. They differ in who decides what "good" is: people, another AI, or a program that checks the answer. A comparison table and a real RLVR run.',
    lede: 'All three train a language model by trial and error. The difference is <b>who decides which answers are good</b>: in RLHF, people; in RLAIF, another AI model; in RLVR, a program that checks the answer.',
    mount: async (a) => { const { m, hist } = await rl(); m.rlCurvesWidget(a, hist); },
    body: () => html`
<h2>Side by side</h2>
<table class="t">
<tr><th></th><th>${T('rlhf')}</th><th>${T('rlaif')}</th><th>${T('rlvr')}</th></tr>
<tr><td><b>Who judges</b></td><td>people compare pairs of answers</td><td>an AI model compares them, often guided by a written constitution or rubric</td><td>a program checks correctness</td></tr>
<tr><td><b>What the model is trained against</b></td><td>a ${T('rm')} that learned to predict the human choices</td><td>the same, trained on the AI's choices</td><td>the program's verdict directly</td></tr>
<tr><td><b>Works for</b></td><td>anything people can judge: tone, helpfulness, safety</td><td>the same, without the labelling cost</td><td>only what can be checked: math answers, code that passes tests, valid tool calls</td></tr>
<tr><td><b>Main weakness</b></td><td>the learned judge has blind spots the model can exploit</td><td>the same, plus the AI judge's own biases</td><td>the model optimizes exactly what the checker looks at, and nothing else</td></tr>
<tr><td><b>Scales with</b></td><td>human labelling</td><td>compute</td><td>compute</td></tr>
</table>
<h2>RLHF in one paragraph</h2>
<p>Sample two answers to a prompt and ask a person which is better. Repeat hundreds of thousands of times. Train a reward model to predict those choices, then push the language model toward answers the reward model scores highly, while holding it near its starting point so it can't wander into the reward model's blind spots. This is the method behind the original ChatGPT.</p>
<h2>RLAIF: the same, with an AI labeller</h2>
<p>The comparisons come from an AI model instead of people. ${T('constitutional')} is one well-known form: a written set of principles guides the model that produces the labels.</p>
<h2>RLVR: replace the judge with a checker</h2>
<p>Where a program can decide whether an answer is right, no learned judge is needed. This is what drives today's ${T('reasoning_model', 'reasoning models')}. The run above is a complete small example: a few lines of code check the final number of a sum, and that verdict is the whole reward.</p>
${src('llm/data.py', 'parse_answer', { open: true, note: 'An entire verifier.' })}
<p>In that run, accuracy on a fixed test set went from ${pct(RUN.rl.eval_acc[0])} to ${pct(last(RUN.rl.eval_acc))}. The share of answers whose written equation is actually correct went from ${pct(RUN.rl.eval_work_valid[0])} to ${pct(last(RUN.rl.eval_work_valid))}, because the checker never looked at it. That is ${T('reward_hacking')}, and no method here is immune to it.</p>
<h2>They are stages, not rivals</h2>
<p>Modern post-training uses several in sequence. A typical stack: ${T('sft')}; then preference tuning, often with AI-generated labels; then large-scale RLVR for reasoning; then RL in tool-using sandboxes; then a general pass where language-model judges score answers against a rubric.</p>`,
    faq: () => [
      ['What is the difference between RLHF and RLVR?', 'In RLHF the reward comes from a model trained to predict human preferences. In RLVR it comes from a program that checks whether the answer is correct. RLHF can cover subjective qualities; RLVR only covers what can be verified automatically.'],
      ['What is RLAIF?', 'Reinforcement learning from AI feedback: the same recipe as RLHF, but the preference labels come from an AI model, often guided by a written constitution or rubric, instead of from people.'],
      ['Has RLVR replaced RLHF?', 'No. RLVR drives reasoning on tasks with checkable answers, such as math and code. Preference-based methods are still used for style, helpfulness and safety, where no program can say what is correct.'],
    ],
  },
  // ---------------------------------------------------------------------------------------------- AdamW / Muon
  {
    slug: 'adamw-vs-muon', chapter: 'loss', model: false, slots: 2,
    title: 'AdamW vs Muon',
    seo: 'AdamW vs Muon: the two optimizers compared, with a measured run of each',
    desc: 'AdamW adapts a step size for every parameter; Muon evens out the update of each whole weight matrix. How they differ, why real models use both, and the loss curves from training the same small language model each way.',
    lede: '<b>AdamW</b> gives every single parameter its own step size. <b>Muon</b> looks at each weight matrix as a whole and makes its update equally strong in every direction. They are not rivals so much as partners: models that use Muon still use AdamW for the parts Muon can\'t handle.',
    mount: async (a, b) => { muonChart(a); (await import('./chapters/loss.js')).optimizerRaceWidget(b); },
    body: () => html`
<h2>What we measured</h2>
<p>We pretrained this guide's model twice. Everything was identical (data, tokenizer, model seed, learning-rate schedule, step count) except the ${T('optimizer')}.</p>
${muonResult()}
<p><b>How much to read into it.</b> This is one run of each, on a model of about 800,000 parameters, with each optimizer at its default learning rate and no tuning. A well-tuned AdamW might do better than it did here. Treat it as an illustration you can reproduce, not a benchmark.</p>
${src('llm/optim.py', 'make_optimizers', { open: true, note: 'The only thing that differed between the two runs: <code>use_muon</code>.' })}
<h2>Side by side</h2>
<table class="t">
<tr><th></th><th>${T('adamw')}</th><th>${T('muon')}</th></tr>
<tr><td><b>Looks at</b></td><td>each parameter separately</td><td>each weight matrix as a whole</td></tr>
<tr><td><b>Remembers</b></td><td>two running averages per parameter: the recent gradient, and the recent squared gradient</td><td>one: the recent gradient (${T('momentum')})</td></tr>
<tr><td><b>Sizes the step by</b></td><td>dividing the first average by the square root of the second, so every parameter moves about the same amount</td><td>replacing the momentum matrix with the nearest orthogonal matrix, so every direction of the matrix moves the same amount</td></tr>
<tr><td><b>Works on</b></td><td>any parameter</td><td>2-D weight matrices only</td></tr>
<tr><td><b>Since</b></td><td>2018; the long-time default</td><td>2024; at frontier scale since 2025</td></tr>
</table>
<h2>Why they are used together</h2>
<p>Muon only applies to 2-D weight matrices. Embeddings and normalization weights stay on AdamW. So "training with Muon" in practice means the split shown in the code above: the same one used by nanochat, Kimi K2 and DeepSeek-V4.</p>
<h2>See the behaviour, not just the result</h2>
<p>The second box is a toy with two parameters. The Muon-style optimizer moves both by exactly the same amount each step, where Adam rescales each one separately. Neither picture says which is better on a real network; it shows <i>how</i> they differ.</p>
${src('llm/optim.py', 'Muon.step', { note: 'Muon in full: momentum, even out the directions, step.' })}
<h2>Run it yourself</h2>
<p><code>python scripts/exp_muon_vs_adamw.py</code> repeats the AdamW-only run and rebuilds the data behind this page. Or turn Muon off in the <a href="#/lab">Training Lab</a>.</p>`,
    faq: () => [
      ['Is Muon better than AdamW?', 'Several large open models are now trained with Muon for their weight matrices, which is evidence it works at scale. But results depend on tuning, and Muon does not replace AdamW entirely: embeddings and normalization weights are still trained with AdamW.'],
      ['What is the difference between Adam and AdamW?', 'AdamW applies weight decay directly to the weights instead of mixing it into the gradient. That "decoupled" weight decay is the only difference, and it is the version used to train language models.'],
      ['Can I use Muon for every parameter?', 'No. It is defined for 2-D weight matrices. One-dimensional parameters such as normalization gains, and embedding tables, are normally left on AdamW.'],
    ],
  },
  // ---------------------------------------------------------------------------------------------- pretraining / fine-tuning / post-training
  {
    slug: 'pretraining-vs-fine-tuning-vs-post-training', chapter: 'sft', model: true, slots: 1,
    title: 'Pretraining vs fine-tuning vs post-training',
    seo: 'Pretraining vs fine-tuning vs post-training: what each stage does to a language model',
    desc: 'Pretraining teaches a model language from raw text. Fine-tuning continues training on a narrower set of examples. Post-training is everything after pretraining that turns a text-completer into an assistant. One real model shown at each stage.',
    lede: '<b>Pretraining</b> teaches a model language by having it predict the next word of a huge pile of text. <b>Fine-tuning</b> is any further training on a smaller, more specific dataset. <b>Post-training</b> is the umbrella term for everything done after pretraining to turn the result into a useful assistant.',
    mount: async (a) => (await import('./chapters/sft.js')).beforeAfterWidget(a),
    body: () => html`
<h2>How the terms relate</h2>
<ul>
<li><b>${T('pretraining')}</b> is the first and by far the largest stage. Its product is a ${T('base_model')}: fluent, but it only continues text.</li>
<li><b>Fine-tuning</b> describes a <i>method</i>: keep training an already-trained model on new data. The commonest kind is ${T('sft')}, on example conversations.</li>
<li><b>${T('posttraining')}</b> describes a <i>phase</i>: all the fine-tuning, preference tuning and reinforcement learning that follows pretraining.</li>
</ul>
<p>So fine-tuning is one of the tools used during post-training.</p>
<h2>The stages, on one real model</h2>
<p>This guide trains a single small model through all of them. The numbers are from that run.</p>
<table class="t">
<tr><th>stage</th><th>learns from</th><th>objective</th><th>in our run</th><th>what changed</th></tr>
<tr><td><b>Pretraining</b></td><td>raw text: ${RUN.corpus.docs.toLocaleString()} generated stories, facts and sums</td><td>predict the next token</td><td>${RUN.pretrain.steps.toLocaleString()} steps</td><td>validation loss ${RUN.pretrain.ckpts[0].val_loss.toFixed(2)} → ${last(RUN.pretrain.ckpts).val_loss.toFixed(2)}: gibberish to fluent text</td></tr>
<tr><td><b>Supervised fine-tuning</b></td><td>example conversations</td><td>predict the next token, counted only on the assistant's reply</td><td>${RUN.sft.steps} steps</td><td>fact questions ${pct(RUN.sft.ckpts[0].fact_acc)} → ${pct(last(RUN.sft.ckpts).fact_acc)} correct; two-number sums ${pct(RUN.sft.ckpts[0].arith_acc)} → ${pct(last(RUN.sft.ckpts).arith_acc)}</td></tr>
<tr><td><b>Reinforcement learning</b></td><td>its own answers, scored by a program</td><td>make high-scoring answers more likely</td><td>${RUN.rl.steps} steps</td><td>three-number sums ${pct(RUN.rl.eval_acc[0])} → ${pct(last(RUN.rl.eval_acc))} correct</td></tr>
</table>
<p>The box above shows the first hand-over: the same questions put to the pretrained model and to the fine-tuned one.</p>
<h2>What each stage can and can't do</h2>
<ul>
<li><b>Pretraining</b> is where nearly all knowledge comes from. It teaches no notion of "question" and "answer".</li>
<li><b>Supervised fine-tuning</b> teaches format and behavior: answer briefly, use this template, stop when done. It is imitation, so it is only as good as its examples.</li>
<li><b>Reinforcement learning</b> improves on the examples where answers can be scored, at the risk of the model gaming the score.</li>
</ul>
<h2>At real scale</h2>
<p>Pretraining a frontier model uses around 15 to 45 trillion tokens. Post-training uses far less data but several stages: supervised fine-tuning, preference tuning, large-scale RL on checkable tasks, RL in tool-using sandboxes, and distillation.</p>`,
    faq: () => [
      ['Is fine-tuning the same as post-training?', 'No. Fine-tuning is a method: continuing to train an existing model on new data. Post-training is a phase: everything done to a model after pretraining, which includes fine-tuning along with preference tuning and reinforcement learning.'],
      ['What is a base model?', 'The model straight out of pretraining. It continues text fluently but does not reliably follow instructions or hold a conversation until it has been post-trained.'],
      ['Which stage teaches a model facts?', 'Pretraining, almost entirely. Fine-tuning covers only a tiny fraction of what a model knows; it mostly teaches the model to state that knowledge when asked, in the expected format.'],
    ],
  },
  // ---------------------------------------------------------------------------------------------- SFT / RL
  {
    slug: 'sft-vs-rl', chapter: 'rl', model: true, slots: 1,
    title: 'Supervised fine-tuning vs reinforcement learning',
    seo: 'Fine-tuning vs reinforcement learning for LLMs: imitation vs trial and error',
    desc: 'Supervised fine-tuning teaches a language model by showing it good answers. Reinforcement learning lets it try, and rewards what works. Sample the same model before and after RL on the same problem and compare.',
    lede: '<b>Supervised fine-tuning</b> is imitation: show the model good answers and train it to reproduce them. <b>Reinforcement learning</b> is trial and error: let the model answer, score the attempts, and make the good ones more likely.',
    mount: async (a) => (await import('./chapters/rl.js')).rlLiveWidget(a),
    body: () => html`
<h2>Try it</h2>
<p>The box above samples 16 answers to the same sum from two versions of one model: after ${T('sft')} only, and after ${T('rl')} on top of it. Press "New problem" a few times. No new example answers were shown to the model between the two versions.</p>
<p>On a fixed test set, accuracy on these three-number sums went from ${pct(RUN.rl.eval_acc[0])} after fine-tuning to ${pct(last(RUN.rl.eval_acc))} after RL.</p>
<h2>Side by side</h2>
<table class="t">
<tr><th></th><th>Supervised fine-tuning</th><th>Reinforcement learning</th></tr>
<tr><td><b>Learns from</b></td><td>example answers written in advance</td><td>its own attempts, each with a score</td></tr>
<tr><td><b>You must provide</b></td><td>good demonstrations</td><td>a way to score any answer</td></tr>
<tr><td><b>The update says</b></td><td>"make this given answer more likely"</td><td>"make your better-than-expected answers more likely, and the worse ones less"</td></tr>
<tr><td><b>Sees its own mistakes?</b></td><td>no: every training example is a perfect answer</td><td>yes: it trains on what it actually produces</td></tr>
<tr><td><b>Ceiling</b></td><td>as good as the demonstrations</td><td>as good as the score can recognize</td></tr>
<tr><td><b>Typical failure</b></td><td>imitating mediocre examples</td><td>gaming the score (${T('reward_hacking')})</td></tr>
</table>
<h2>Why fine-tuning isn't enough</h2>
<ul>
<li><b>It can only be as good as the demonstrations.</b> Imitating a mediocre answer teaches mediocrity.</li>
<li><b>It never sees its own mistakes.</b> In training, every next token follows a perfect prefix. In use, the model continues from its own, possibly wrong, earlier tokens. This mismatch is called exposure bias.</li>
</ul>
<h2>Why RL isn't enough either</h2>
<ul>
<li><b>It needs a starting point.</b> A group of answers that are all wrong teaches nothing, so the model must already get some right. Fine-tuning usually provides that.</li>
<li><b>It optimizes the score, not your intent.</b> In our run the score read only the final number, and the share of answers with a correct written equation fell from ${pct(RUN.rl.eval_work_valid[0])} to ${pct(last(RUN.rl.eval_work_valid))}.</li>
</ul>
<p>So real pipelines do both, in that order: fine-tune to get the format and a reasonable start, then use RL where answers can be scored.</p>
${src('llm/pipeline.py', 'Run.sft', { from: 'x, y, m = next(batches)', to: 'opt.step()', open: true, note: 'One supervised fine-tuning step: a batch of example chats, the usual next-token loss on the assistant\'s tokens.' })}
${src('llm/pipeline.py', 'Run.rl', { from: 'toks, mask = sample_batch(policy, prompt, group', to: 'adv = (r - r.mean())', open: true, note: 'The heart of an RL step: sample answers, score them, compare them with each other.' })}`,
    faq: () => [
      ['When should I use fine-tuning and when reinforcement learning?', 'Use supervised fine-tuning when you have good example answers and want the model to follow a format or behavior. Use reinforcement learning when you can score answers automatically and want the model to improve beyond the examples. Most pipelines do the first, then the second.'],
      ['Can reinforcement learning replace fine-tuning?', 'Rarely on its own. Reinforcement learning needs the model to get some answers right already, or there is nothing to reinforce. Fine-tuning on examples is the usual way to reach that starting point.'],
      ['Does reinforcement learning teach a model new skills?', 'Research at large scale suggests it mostly sharpens behavior the model already has, making its first attempt more reliable, rather than adding abilities that were not there.'],
    ],
  },
];
