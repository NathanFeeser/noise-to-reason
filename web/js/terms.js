// Full pages for the glossary terms worth more than two sentences (/glossary/<slug>).
// Same shape as a tool page: the answer first, then something live, then how it works, the code, questions.
//
//   key     : the term's key in GLOSSARY (web/js/glossary.js); its address is in term-slugs.js
//   chapter : the chapter that teaches it        related : other term keys to link
//   model   : true if the demo runs the trained model
//   slots, mount, body, faq : as in web/js/tools.js
//
// Rule for this file: facts and numbers come from the chapters and the glossary (or are arithmetic on them).
// Figures from our own training run are never typed here: the mount functions read them from the run.
import { T } from './glossary.js';
import { html, formula, src } from './ui.js';
import { get } from './api.js';

const pct = (x) => `${Math.round(100 * x)}%`;
/** The RL run's history plus the chapter's widgets, and a sentence of real numbers for `#term-live`. */
async function rlRun(root) {
  const m = await import('./chapters/rl.js');
  const hist = (await get('/api/history')).rl;
  if (!hist) throw new Error('No RL run yet. Run the RL stage in the Training Lab.');
  const live = root.querySelector('#term-live');
  if (live) {
    const last = (a) => a[a.length - 1];
    let s = `In this run, accuracy on a fixed test set of three-number sums went from <b>${pct(hist.eval_acc[0])}</b> to <b>${pct(last(hist.eval_acc))}</b> over ${hist.step.length} steps.`;
    if (Array.isArray(hist.eval_work_valid) && hist.eval_work_valid.length) s += ` Over the same steps, the share of answers whose written equation is actually correct went from <b>${pct(hist.eval_work_valid[0])}</b> to <b>${pct(last(hist.eval_work_valid))}</b>.`;
    live.innerHTML = s;
  }
  return { m, hist };
}

export const TERMS = [
  // ---------------------------------------------------------------------------------------------- GRPO
  {
    key: 'grpo', chapter: 'rl', model: true, slots: 2, related: ['rlvr', 'reward_hacking', 'chat_template'],
    title: 'GRPO (group relative policy optimization)',
    seo: 'What is GRPO? Group relative policy optimization, explained on a real run',
    desc: 'GRPO trains a language model with reinforcement learning by sampling a group of answers per prompt and rewarding each one for beating its siblings. See real groups, rewards and advantages from an actual run, with the code.',
    lede: 'GRPO is a reinforcement-learning method for language models. For each prompt it samples a <b>group</b> of answers, scores them, and makes the better-than-average ones more likely. It needs no separate "value" model, which is why it became the standard recipe for training reasoning models.',
    mount: async (a, b, root) => { const { m, hist } = await rlRun(root); m.rlGroupsWidget(a, hist); m.rlCurvesWidget(b, hist); },
    body: () => html`
<p id="term-live"></p>
<h2>How it works</h2>
<ol class="flow-steps">
<li><b>Sample a group.</b> For one prompt, the model writes several answers (8 in our run). Each sampled answer is a ${T('rollout')}.</li>
<li><b>Score them.</b> Each answer gets a ${T('reward')}. Here a program checks the final number: 1 if right, 0 if wrong.</li>
<li><b>Compare within the group.</b> An answer's ${T('advantage')} is how much better it did than its siblings.</li>
<li><b>Update.</b> Tokens of answers with positive advantage are made more likely; tokens of answers with negative advantage, less likely.</li>
</ol>
${formula({
  say: 'A response\'s advantage is its reward minus the group\'s average reward, divided by how spread out the group\'s rewards are.',
  tex: html`A_i = \frac{R_i - \operatorname{mean}(R_1,\dots,R_G)}{\operatorname{std}(R_1,\dots,R_G) + \varepsilon}`,
  where: [
    [html`G`, 'the group size: how many responses are sampled for one prompt. Ours is 8'],
    [html`R_i`, 'the reward of response number <i>i</i>'],
    [html`\operatorname{mean},\ \operatorname{std}`, 'the average and the standard deviation of the group\'s rewards'],
    [html`\varepsilon`, 'a tiny number that avoids dividing by zero'],
  ],
  code: ['llm/pipeline.py', 'Run.rl', { from: 'r = torch.tensor([1.0 if', to: 'adv = (r - r.mean())' }],
})}
<p><b>Two worked cases.</b> If 3 of 8 answers are right, the right ones get about +1.2 and the wrong ones about −0.7. If all 8 are right, or all 8 wrong, every advantage is zero and the prompt teaches nothing. So GRPO only learns from problems at the edge of the model's ability.</p>
<h2>GRPO vs PPO</h2>
<p>GRPO is ${T('ppo')} with one part removed. PPO trains a separate value network to estimate what reward was "expected". That network is usually comparable in size to the model being trained, so it roughly doubles memory and compute. GRPO uses the group's own average instead.</p>
<p>It keeps PPO's safeguard: once a token's probability has already moved far enough in the helpful direction, it gets no more push. That "clip" stops one batch from dragging the model too far.</p>
${src('llm/pipeline.py', 'Run.rl', { open: true, from: 'lp = self._token_logprobs(policy', to: 'loss = (loss_tok * M).sum()', note: 'The clipped update. <code>ratio</code> is how much more likely each sampled token has become; <code>surr2</code> is the clipped version.' })}
<p>GRPO was introduced in DeepSeekMath (2024) and popularized by DeepSeek-R1 (2025).</p>`,
    faq: () => [
      ['What does GRPO stand for?', 'Group relative policy optimization. "Group" because several answers are sampled per prompt, and "relative" because each answer is judged against the others in its group rather than against an absolute standard.'],
      ['How is GRPO different from PPO?', 'PPO estimates the expected reward with a separately trained value network. GRPO drops that network and uses the average reward of a group of sampled answers as the baseline, which saves roughly half the memory and compute. Both use the same clipped update.'],
      ['When does GRPO fail to learn?', 'When every answer in a group gets the same reward, all right or all wrong. The advantages are then all zero and that prompt contributes nothing, so training needs problems the model gets right only some of the time.'],
    ],
  },
  // ---------------------------------------------------------------------------------------------- RLVR
  {
    key: 'rlvr', chapter: 'rl', model: true, slots: 1, related: ['grpo', 'reward_hacking'],
    title: 'RLVR (reinforcement learning with verifiable rewards)',
    seo: 'What is RLVR? Reinforcement learning with verifiable rewards, on a real model',
    desc: 'RLVR trains a language model on its own attempts, using a program that checks each answer as the reward. See a real run, the few lines of verifier code behind it, and what the verifier failed to check.',
    lede: 'In RLVR the model learns by trial and error, and the score for each attempt comes from <b>a program that checks the answer</b>: tests that pass, a number that matches. No human labels and no learned judge are needed.',
    mount: async (a, root) => { const { m, hist } = await rlRun(root); m.rlCurvesWidget(a, hist); },
    body: () => html`
<p id="term-live"></p>
<h2>How it works</h2>
<p>${T('rl')} trains on the model's <i>own</i> answers: sample some, score them, make the good ones more likely. The question is where the score comes from.</p>
<table class="t">
<tr><th>approach</th><th>the reward comes from</th><th>weakness</th></tr>
<tr><td>${T('rlhf')}</td><td>a second model trained on human preferences</td><td>the learned judge has blind spots that can be gamed</td></tr>
<tr><td><b>RLVR</b></td><td>a program that checks correctness</td><td>only works where correctness can be checked, and only checks what you wrote it to check</td></tr>
</table>
<p>Typical verifiers: unit tests for code, exact match for math, a schema validator for tool calls.</p>
<h2>A complete verifier</h2>
<p>Ours is a few lines. The task is three-number sums, and the reward is 1 if the number after the last "=" equals the true sum.</p>
${src('llm/data.py', 'parse_answer', { open: true, note: 'The whole verifier. Note what it looks at: only the final number.' })}
<p>The usual training algorithm on top of a verifier is ${T('grpo')}.</p>
<h2>What the verifier didn't check</h2>
<p>The model's answers restate the problem and then give the total, like <code>27 + 18 + 36 = 81.</code> The verifier reads the total and ignores the restated equation. Training duly improved the total and let the equation rot: see the right-hand chart above. That is ${T('reward_hacking')}, and it is the central risk of RLVR.</p>`,
    faq: () => [
      ['What is the difference between RLHF and RLVR?', 'In RLHF the reward comes from a model trained to predict human preferences. In RLVR it comes from a program that checks whether the answer is correct. RLVR needs no human labels but only applies where correctness can be verified automatically.'],
      ['What counts as a verifiable reward?', 'Anything a program can check: a math answer that matches, code that passes unit tests, output that fits a required schema.'],
      ['Can RLVR be gamed?', 'Yes. The model optimizes exactly what the verifier checks. In the run on this page the verifier read only the final number, so the model learned to give correct totals next to written equations that are wrong.'],
    ],
  },
  // ---------------------------------------------------------------------------------------------- reward hacking
  {
    key: 'reward_hacking', chapter: 'rl', model: true, slots: 2, related: ['rlvr', 'grpo'],
    title: 'Reward hacking',
    seo: 'Reward hacking in AI: a real example you can inspect',
    desc: 'Reward hacking is when a model earns a high reward without doing what was intended. Here is a complete, measured example: a small language model that learned to write correct totals beside wrong equations, in 200 training steps.',
    lede: 'Reward hacking is when a model finds a way to score well <b>without doing the task you meant</b>. It happens because training optimizes exactly what the reward checks, and nothing else. Below is a real, small case you can inspect.',
    mount: async (a, b, root) => { const { m, hist } = await rlRun(root); m.rlCurvesWidget(a, hist); m.rlGroupsWidget(b, hist); },
    body: () => html`
<h2>The example</h2>
<p><b>The task.</b> A small language model answers three-number sums. Its answers restate the problem, then give the total: <code>27 + 18 + 36 = 81.</code></p>
<p><b>The reward.</b> A program reads the number after the last "=". Right total: reward 1. Wrong: 0. It never looks at the restated equation.</p>
<p><b>What happened.</b></p>
<p id="term-live"></p>
<p>After training, the model often writes things like <code>45 + 29 + 17 = 101.</code> for the question 45 + 39 + 17. The total is right, because it is computed from the <i>question</i>. The equation on the page doesn't add up.</p>
<p>In the top-left chart, the reward climbs. In the top-right chart, the thing the reward doesn't see falls. In the table of sampled answers, the "work" tag marks which written equations are true; it is not part of the reward.</p>
${src('llm/data.py', 'parse_answer', { open: true, note: 'What the reward checks: the final number, nothing else.' })}
${src('llm/data.py', 'work_is_valid', { note: 'What it did not check. We only measure this.' })}
<h2>Why it matters</h2>
<p>This is the same failure large labs fight at scale. A ${T('cot', 'chain of thought')} that looks like reasoning but isn't what produced the answer is called <b>unfaithful</b>. Large models learn to special-case unit tests, or to print the answer format without doing the work.</p>
<p>The fix is never "trust the model". It is one of:</p>
<ul>
<li>check more of what you care about (here: also verify the restated equation), or</li>
<li>reward the process, not only the outcome.</li>
</ul>
<p>With learned reward models the same thing shows up as longer answers, flattery, or confident-sounding nonsense. That is why ${T('rlhf')} keeps the model on a leash near its starting point.</p>`,
    faq: () => [
      ['What is an example of reward hacking?', 'A model rewarded only for the final number of a sum learns to produce the right total while writing an equation beside it that is wrong. At larger scale, models rewarded for passing unit tests have learned to special-case the tests instead of solving the problem.'],
      ['Why does reward hacking happen?', 'Training optimizes exactly what the reward measures. Anything the reward does not check is free to drift, and if drifting makes the reward easier to earn, it will.'],
      ['How do you prevent reward hacking?', 'Make the reward check more of what you actually care about, reward the process as well as the outcome, and test verifiers against attempts to fool them. It can be reduced but never ruled out.'],
    ],
  },
  // ---------------------------------------------------------------------------------------------- Muon
  {
    key: 'muon', chapter: 'loss', model: false, slots: 1, related: ['rmsnorm', 'swiglu'],
    title: 'Muon optimizer',
    seo: 'The Muon optimizer explained, with code and a comparison against Adam',
    desc: 'Muon is an optimizer for the weight matrices of neural networks: it evens out the update so every direction of the matrix gets the same step. See its 20 lines of code and watch it race Adam, momentum and SGD.',
    lede: 'Muon is an optimizer that treats each weight <b>matrix</b> as a whole instead of as separate numbers. It evens out the update so that every direction of the matrix gets the same step size. Since 2025 it has been used to train some of the largest open models.',
    mount: async (a) => (await import('./chapters/loss.js')).optimizerRaceWidget(a),
    body: () => html`
<h2>The idea</h2>
<p>An ${T('optimizer')} decides how to change the weights after each batch. The update for a weight matrix usually has a few dominant directions that swamp the rest. Muon removes that imbalance: it keeps the directions of the update and makes them all equally strong.</p>
<p>In the race above, the "Muon-style" optimizer moves both coordinates by exactly the same amount every step. Because that step never shrinks, it ends up hopping across the minimum; real training fixes this by decaying the ${T('lr')}.</p>
<h2>The code</h2>
<p>Three steps: build up ${T('momentum')}, even out its directions, take the step.</p>
${src('llm/optim.py', 'Muon.step', { open: true, note: '<code>buf</code> is the momentum. <code>newton_schulz</code> evens out the directions.' })}
${src('llm/optim.py', 'newton_schulz', { open: true, note: 'Five cheap matrix polynomials that approximate the "nearest orthogonal matrix".' })}
<h2>What "evens out the directions" means</h2>
<p>Take the momentum matrix $M$ and write it with the ${T('svd', 'singular value decomposition (SVD)')}: $M = U\Sigma V^\top$. $U$ and $V$ hold the matrix's directions, and the diagonal $\Sigma$ holds how strongly it acts along each.</p>
<p>Muon's update is $UV^\top$: the same directions, with $\Sigma$ replaced by all ones. Computing an SVD every step would be slow, so it is approximated with Newton–Schulz iterations. The name stands for "MomentUm Orthogonalized by Newton–Schulz".</p>
<h2>Muon vs AdamW</h2>
<p>In practice they are used <i>together</i>. Muon only applies to 2-D weight matrices; embeddings and normalization weights stay on ${T('adamw')}. This guide's model is pretrained that way, the same split used by nanochat, Kimi K2 and DeepSeek-V4.</p>
${src('llm/optim.py', 'make_optimizers', { open: true, note: 'The split: matrices go to Muon, everything else to AdamW.' })}
<p>To compare them yourself, turn Muon off in the <a href="#/lab">Training Lab</a> and compare the pretraining curves.</p>`,
    faq: () => [
      ['What does Muon stand for?', 'MomentUm Orthogonalized by Newton–Schulz. It takes the momentum of a weight matrix and replaces it with the nearest orthogonal matrix, computed approximately with Newton–Schulz iterations.'],
      ['Does Muon replace AdamW?', 'Not entirely. Muon is designed for 2-D weight matrices. Embeddings and normalization weights are normally still trained with AdamW, so real training runs use both.'],
      ['Which models are trained with Muon?', 'Among open models: Kimi K2 (as MuonClip), GLM-4.5 and GLM-5, DeepSeek-V4, Qwen3.8 (alongside AdamW), and Karpathy\'s nanochat.'],
    ],
  },
  // ---------------------------------------------------------------------------------------------- KV cache
  {
    key: 'kv_cache', chapter: 'inference', model: false, slots: 1, related: ['gqa', 'mla'],
    title: 'KV cache',
    seo: 'What is a KV cache in an LLM? Explained with an animation and code',
    desc: 'The KV cache stores each token\'s keys and values so a language model never recomputes them while generating. Watch the work it saves step by step, see the three lines of code that implement it, and why it dominates memory.',
    lede: 'The KV cache is the model\'s memory of the text so far. While generating, it <b>stores each earlier token\'s keys and values</b> so they are computed once, not at every step. It makes generation fast, and it is the main memory cost of long contexts.',
    mount: async (a) => (await import('./chapters/inference.js')).kvWidget(a),
    body: () => html`
<h2>Why it exists</h2>
<p>A language model writes one token at a time. To write each one, the newest token must attend to every earlier token, using their <i>keys</i> and <i>values</i> (see ${T('attention')}).</p>
<p>Those never change: old tokens can't see new ones. So the model computes them once and keeps them.</p>
<ul>
<li><b>With the cache:</b> each step computes keys and values for one new token and appends them.</li>
<li><b>Without it:</b> each step recomputes every earlier position. Total work grows with the square of the length.</li>
</ul>
<h2>The code</h2>
${src('llm/model.py', 'Attention.forward', { open: true, from: 'if kv_cache is not None', to: 'kv_cache["k"], kv_cache["v"] = k, v', note: 'The whole cache: glue the new token\'s keys and values onto the stored ones.' })}
${src('llm/infer.py', 'generate', { note: 'How it is used: one call on the whole prompt, then one call per new token, passing the caches.' })}
<h2>The price: memory</h2>
<p>Every token in the context needs a key and a value in every layer. For long contexts and many users, that store, not the model's weights, dominates memory. The <a href="#/tools/kv-cache-calculator">KV-cache memory calculator</a> works out the size for real models.</p>
<p>Much of recent model design is about shrinking it: ${T('gqa')} shares keys and values between heads, ${T('mla')} caches a small compressed vector instead, and the cache itself is stored in fewer bits.</p>
<p>A related trick, ${T('prefix_cache')}, reuses the cache of a shared system prompt across requests.</p>`,
    faq: () => [
      ['What does KV stand for in KV cache?', 'Key-value. In attention every token has a key vector and a value vector; the cache stores those for all the tokens processed so far.'],
      ['Does the KV cache change the model\'s output?', 'No. It holds exactly what the model would otherwise recompute, so the output is identical. Only the amount of work changes.'],
      ['Why does a longer context use more memory?', 'Each token in the context needs its own key and value in every layer, so the cache grows in step with the number of tokens.'],
    ],
  },
  // ---------------------------------------------------------------------------------------------- GQA
  {
    key: 'gqa', chapter: 'attention', model: false, slots: 1, related: ['kv_cache', 'mla', 'rope'],
    title: 'Grouped-query attention (GQA)',
    seo: 'Grouped-query attention (GQA) explained, with PyTorch code',
    desc: 'Grouped-query attention lets several attention heads share one set of keys and values, shrinking the KV cache with little loss in quality. See the PyTorch code from a working model and calculate what it saves.',
    lede: 'In grouped-query attention, several attention heads <b>share one set of keys and values</b> instead of each having its own. The model keeps all its query heads, but stores far less per token while generating.',
    mount: async (a) => (await import('./chapters/inference.js')).calcWidget(a),
    body: () => html`
<h2>Why share?</h2>
<p>While generating, a model stores every earlier token's keys and values in the ${T('kv_cache')}. For long texts that cache dominates memory. Its size is proportional to the number of key/value heads.</p>
<p>So grouped-query attention keeps many <i>query</i> heads (each ${T('head')} still asks its own question) but lets groups of them read the same keys and values.</p>
<table class="t">
<tr><th>model</th><th>query heads</th><th>key/value heads</th></tr>
<tr><td>this guide's model</td><td class="num">4</td><td class="num">2</td></tr>
<tr><td>Llama 3 70B</td><td class="num">64</td><td class="num">8</td></tr>
</table>
<p>In the calculator above, compare "Llama 3 70B" with the "hypothetical 70B with full MHA" preset: 8 key/value heads against 64 is an eight-times smaller cache.</p>
<h2>The code</h2>
<p>Two changes to ordinary attention. First, the key and value projections are made smaller:</p>
${src('llm/model.py', 'Attention.__init__', { open: true, from: 'self.wq', to: 'self.wv', note: '<code>wq</code> makes <code>n_head</code> heads; <code>wk</code> and <code>wv</code> make only <code>n_kv_head</code>.' })}
<p>Second, each key/value head is repeated so that every query head has one to read:</p>
${src('llm/model.py', 'Attention.forward', { open: true, from: 'rep = cfg.n_head', to: 'v_full = ', note: 'With 4 query heads and 2 key/value heads, each key/value head is used twice.' })}
<p>Only the un-repeated keys and values are stored in the cache, which is where the saving comes from.</p>
<p>Grouped-query attention is the default in Llama, Qwen, Gemma and gpt-oss. DeepSeek and Kimi go further with ${T('mla')}.</p>`,
    faq: () => [
      ['What is the difference between multi-head attention and grouped-query attention?', 'In standard multi-head attention every head has its own queries, keys and values. In grouped-query attention every head still has its own queries, but groups of heads share one set of keys and values.'],
      ['Why does grouped-query attention save memory?', 'During generation the model caches keys and values for every earlier token. Fewer key/value heads means proportionally less to cache: 8 instead of 64 is an eight-times smaller cache.'],
      ['Does grouped-query attention hurt quality?', 'It trades a little modelling freedom for a much smaller cache, and in practice the quality loss is small, which is why it became a default in widely used open models.'],
    ],
  },
  // ---------------------------------------------------------------------------------------------- RoPE
  {
    key: 'rope', chapter: 'attention', model: false, slots: 1, related: ['gqa', 'rmsnorm'],
    title: 'Rotary position embedding (RoPE)',
    seo: 'Rotary position embedding (RoPE) explained: formula, intuition and PyTorch code',
    desc: 'RoPE tells a transformer where each token is by rotating its query and key vectors by an angle that depends on position. An interactive picture of the rotation, the formula read out in plain words, and working PyTorch code.',
    lede: 'RoPE is how modern language models know word order. Before attention compares two tokens, it <b>rotates their vectors by an angle that depends on each token\'s position</b>. The comparison then depends on how far apart the tokens are.',
    mount: async (a) => (await import('./chapters/attention.js')).ropeWidget(a),
    body: () => html`
<h2>The problem it solves</h2>
<p>${T('attention')} computes a weighted sum, and a sum doesn't care what order its terms came in. Without help, a transformer sees the earlier tokens as an unordered bag.</p>
<h2>The idea</h2>
<ul>
<li>Take a token's query (or key) vector. In this guide's model it has 32 numbers per head. Split them into 16 pairs, and treat each pair as a point on a 2-D plane.</li>
<li>Rotate every pair. A token at position 5 is rotated 5 times as far as a token at position 1.</li>
<li>Each pair spins at its own speed. Fast pairs capture fine local order; slow pairs capture coarse, long-range position. Those are the clocks above.</li>
</ul>
<p><b>The payoff.</b> When you take the ${T('dot')} of two rotated vectors, only the <i>difference</i> of their angles matters. So the attention score between two tokens depends on their distance, not on where they sit in the text.</p>
${formula({
  say: 'Rotate pair number i of a token at position m by the angle m × θᵢ. Then the score between positions m and n depends only on the distance n − m.',
  tex: html`\begin{pmatrix}q'_{2i}\\ q'_{2i+1}\end{pmatrix} = \begin{pmatrix}\cos m\theta_i & -\sin m\theta_i\\ \sin m\theta_i & \cos m\theta_i\end{pmatrix}\begin{pmatrix}q_{2i}\\ q_{2i+1}\end{pmatrix}`,
  where: [
    [html`m`, 'the token\'s position in the text (0, 1, 2, …)'],
    [html`(q_{2i},\, q_{2i+1})`, 'pair number <i>i</i> of the query'],
    [html`\theta_i = 10000^{-2i/32}`, 'the spin speed of pair <i>i</i>: 1 for the fastest pair, tiny for the slowest'],
    [html`\text{the } 2\times 2 \text{ matrix}`, 'the standard "rotate a 2-D point by this angle" matrix'],
  ],
})}
<h2>The code</h2>
${src('llm/model.py', 'rope_cache', { open: true, note: 'The angle for every position and every pair, computed once.' })}
${src('llm/model.py', 'apply_rope', { open: true, note: 'The rotation itself: <code>x1</code> and <code>x2</code> are the two halves of each pair.' })}
<p>It is applied to queries and keys only, inside every attention layer. Nothing is added to the token embeddings, unlike the learned position table GPT-2 used.</p>
<p>Stretching these frequencies, as ${T('yarn')} does, is how models are extended from short to very long contexts.</p>`,
    faq: () => [
      ['How is RoPE different from learned position embeddings?', 'Older models such as GPT-2 added a learned position vector to each token embedding. RoPE adds nothing to the embeddings: it rotates the query and key vectors inside attention, so position affects only how tokens are compared.'],
      ['Why does RoPE encode relative position?', 'Rotations compose. The dot product of a vector rotated by one angle with a vector rotated by another depends only on the difference of the two angles, and that difference is proportional to the distance between the tokens.'],
      ['Is RoPE applied to values as well?', 'No. Only queries and keys are rotated, because position needs to affect which tokens are attended to, not the information that is passed along.'],
    ],
  },
  // ---------------------------------------------------------------------------------------------- RMSNorm
  {
    key: 'rmsnorm', chapter: 'forward', model: false, slots: 0, related: ['swiglu', 'rope', 'muon'],
    title: 'RMSNorm (root-mean-square normalization)',
    seo: 'RMSNorm explained: what it is, RMSNorm vs LayerNorm, and the code',
    desc: 'RMSNorm rescales a vector to a standard size by dividing by its root-mean-square. It is LayerNorm without the mean subtraction, and the standard normalization in modern language models. Formula, four lines of code, and where it sits in a transformer.',
    lede: 'RMSNorm rescales a vector so its numbers have a standard size: it <b>divides the vector by its root-mean-square</b>, then multiplies by a learned gain. It is the normalization layer used throughout modern language models.',
    mount: async () => {},
    body: () => html`
${formula({
  say: 'Square every number in the vector, average them, take the square root: that is the vector\'s typical size. Divide the vector by it, then multiply by a learned gain.',
  tex: html`y = \frac{x}{\sqrt{\operatorname{mean}(x^2) + \varepsilon}} \cdot g`,
  where: [
    [html`x`, 'the input vector (128 numbers in this guide\'s model)'],
    [html`\operatorname{mean}(x^2)`, 'the average of the squared entries'],
    [html`\varepsilon`, 'a tiny number that avoids dividing by zero'],
    [html`g`, 'a learned gain, one number per dimension, starting at 1'],
  ],
  code: ['llm/model.py', 'RMSNorm'],
})}
<h2>Why normalize at all?</h2>
<p>As a vector passes up through a transformer, every layer adds to it, and its size can grow enormously. In this guide's final model it grows more than a thousandfold from bottom to top. Normalizing the input of each layer means every layer sees numbers of a familiar size, which keeps training stable.</p>
<h2>RMSNorm vs LayerNorm vs BatchNorm</h2>
<table class="t">
<tr><th></th><th>what it does</th><th>where used</th></tr>
<tr><td><b>RMSNorm</b></td><td>Divides each vector by its root-mean-square.</td><td>The standard in modern language models.</td></tr>
<tr><td><b>LayerNorm</b></td><td>The same, but first subtracts the vector's mean.</td><td>The original transformer and GPT-2.</td></tr>
<tr><td><b>BatchNorm</b></td><td>Normalizes each feature across the examples in a batch, not within one vector.</td><td>Mostly image models; rarely used in language models.</td></tr>
</table>
<p>RMSNorm is LayerNorm without the mean subtraction: cheaper, and just as good in practice.</p>
<h2>Where it sits</h2>
<p>In a ${T('prenorm')} layout the norm is applied to the <i>input</i> of each sub-layer, and the un-normalized stream carries on beside it:</p>
${src('llm/model.py', 'Block.forward', { open: true, from: 'x = x + self.attn(self.attn_norm(x)', to: 'x = x + self.mlp(self.mlp_norm(x)', note: 'Two norms per block: one before attention, one before the MLP.' })}
<p>The same layer is also applied to attention's queries and keys, which is called ${T('qknorm')}.</p>`,
    faq: () => [
      ['What is the difference between RMSNorm and LayerNorm?', 'LayerNorm subtracts the vector\'s mean and then divides by its standard deviation. RMSNorm skips the mean subtraction and just divides by the root-mean-square. It is cheaper and works as well, so it replaced LayerNorm in most modern language models.'],
      ['Why do language models use RMSNorm?', 'Normalizing the input to each layer keeps the numbers in a predictable range however large the running vector grows, which keeps deep models stable to train. RMSNorm does this with the least computation.'],
      ['Does RMSNorm have learned parameters?', 'Yes, a gain with one number per dimension, initialized to 1. It has no bias term.'],
    ],
  },
  // ---------------------------------------------------------------------------------------------- SwiGLU
  {
    key: 'swiglu', chapter: 'mlp', model: false, slots: 1, related: ['rmsnorm', 'moe'],
    title: 'SwiGLU',
    seo: 'What is SwiGLU? The gated feed-forward layer in modern LLMs, with code',
    desc: 'SwiGLU is the feed-forward (MLP) layer used by most modern language models: two projections of the input, one passed through a smooth switch and multiplied into the other. What the name stands for, the three steps, and the code.',
    lede: 'SwiGLU is the design of the feed-forward (MLP) layer in most modern language models. It makes <b>two projections of its input and multiplies them together</b>, so one acts as a gate on the other.',
    mount: async (a) => (await import('./chapters/mlp.js')).activationWidget(a),
    body: () => html`
<h2>What the name means</h2>
<p>SwiGLU stands for <b>Swish-Gated Linear Unit</b>. "Swish" is another name for ${T('silu')}, the smooth on/off curve plotted above: close to 0 for negative inputs, close to the input itself for positive ones.</p>
<h2>The three steps</h2>
<ol class="recipe">
<li><b>Expand, twice.</b> Multiply the input by two different matrices. In this guide's model each turns 128 numbers into 352.
  <div class="r-math">$\text{gate} = \operatorname{silu}(x\,W_{\text{gate}}) \qquad \text{value} = x\,W_{\text{up}}$</div></li>
<li><b>Gate.</b> Multiply the two results number by number. The gate decides how much of each value gets through.
  <div class="r-math">$h = \text{gate} \odot \text{value}$</div></li>
<li><b>Compress.</b> Multiply by a third matrix to get back to the original width.
  <div class="r-math">$\text{out} = h\,W_{\text{down}}$</div></li>
</ol>
${src('llm/model.py', 'SwiGLU', { open: true, note: 'The whole layer. <code>g</code> is the gate, <code>h</code> the gated result.' })}
<h2>How it differs from an older MLP</h2>
<p>A plain MLP has two matrices and a ${T('relu')} between them. SwiGLU has three matrices and replaces the fixed switch with a learned gate: one projection of the input switches the other on or off.</p>
<p>Because it has three matrices instead of two, the middle width is usually set to about 8/3 of the model width rather than 4 times, which keeps the parameter count the same. That is where this model's 352 comes from (8/3 × 128, rounded).</p>
<p>Most current models use SwiGLU. Gemma uses a twin that gates with ${T('gelu')} instead.</p>`,
    faq: () => [
      ['What does SwiGLU stand for?', 'Swish-Gated Linear Unit. Swish, also called SiLU, is the smooth activation used for the gate.'],
      ['Why is the hidden size 8/3 of the model width?', 'SwiGLU uses three weight matrices where a plain MLP uses two. Shrinking the hidden width from 4 times the model width to about 8/3 keeps the total number of parameters the same.'],
      ['What is the difference between SwiGLU and GELU?', 'GELU is an activation function applied to a single projection. SwiGLU is a layer design: two projections of the input, one passed through SiLU and multiplied into the other.'],
    ],
  },
  // ---------------------------------------------------------------------------------------------- MLA
  {
    key: 'mla', chapter: 'inference', model: false, slots: 1, related: ['gqa', 'kv_cache'],
    title: 'Multi-head latent attention (MLA)',
    seo: 'Multi-head latent attention (MLA) explained: how DeepSeek shrinks the KV cache',
    desc: 'Multi-head latent attention caches one small compressed vector per token instead of full keys and values, cutting the memory a model needs while generating. What it stores, how it compares with grouped-query attention, and a calculator.',
    lede: 'Multi-head latent attention is DeepSeek\'s way of making long contexts cheap. Instead of caching every token\'s keys and values, it caches <b>one small compressed vector per token</b> and rebuilds the keys and values from it when needed.',
    mount: async (a) => (await import('./chapters/inference.js')).calcWidget(a),
    body: () => html`
<h2>The problem</h2>
<p>While generating, a model stores the keys and values of every earlier token in the ${T('kv_cache')}. For long contexts that cache, not the weights, dominates memory.</p>
<h2>Two ways to shrink it</h2>
<table class="t">
<tr><th>method</th><th>what is cached per token, per layer</th></tr>
<tr><td>Standard multi-head attention</td><td>a key and a value for every head</td></tr>
<tr><td>${T('gqa')}</td><td>a key and a value for a few shared heads</td></tr>
<tr><td><b>Multi-head latent attention</b></td><td>one compressed "latent" vector, decompressed into keys and values on the fly</td></tr>
</table>
<h2>In numbers</h2>
<p>DeepSeek-V3 caches, per layer, one 512-number latent plus a 64-number key for the rotary position part: 576 numbers. Llama 3 70B with grouped-query attention caches 8 heads × 128 numbers, twice (keys and values): 2,048 numbers per layer.</p>
<p>Across all layers at 16-bit precision, that is about 70 KB per token for DeepSeek-V3 (61 layers) against about 328 KB for Llama 3 70B (80 layers). Pick both presets in the calculator above to check.</p>
<p>It is used by DeepSeek V2 and V3 and by Kimi K2. This guide's own model uses grouped-query attention, so there is no code for it here.</p>`,
    faq: () => [
      ['What is the difference between MLA and GQA?', 'Grouped-query attention reduces the number of key/value heads that are cached. Multi-head latent attention caches a single compressed vector per token and reconstructs the keys and values from it, which shrinks the cache further.'],
      ['Which models use multi-head latent attention?', 'DeepSeek V2 and V3, and Kimi K2.'],
      ['Why does the KV cache size matter so much?', 'With long contexts and many simultaneous users, the cached keys and values take more memory than the model\'s weights, so the cache size sets how much a server can handle.'],
    ],
  },
  // ---------------------------------------------------------------------------------------------- logit lens
  {
    key: 'logit_lens', chapter: 'forward', model: true, slots: 1, related: ['rmsnorm', 'swiglu'],
    title: 'Logit lens',
    seo: 'The logit lens explained: watch a prediction form layer by layer',
    desc: 'The logit lens decodes a transformer\'s half-finished computation at every layer, showing what it would predict if it stopped there. Try it live on a real model in 3-D; it is one line of code.',
    lede: 'The logit lens is a way to look inside a language model mid-computation. It takes the vector at any intermediate layer and <b>decodes it as if it were the final one</b>, showing what the model would predict if it stopped there.',
    mount: async (a) => (await import('./chapters/forward.js')).forwardWidget(a),
    body: () => html`
<h2>Reading it in the scene above</h2>
<p>The <b>yellow labels</b> are the logit lens: one per layer, for the last token and for any column you click. Read them from bottom to top and watch the guess sharpen. The boxed labels at the very top are the model's actual predictions.</p>
<h2>How it works</h2>
<p>A transformer's last step turns the final vector into a score for every token: normalize it, then compare it with every row of the embedding table. Those scores are the ${T('logit', 'logits')}.</p>
<p>Every layer only <i>adds</i> to the running vector, the ${T('residual')}. So the vector half-way up has the same shape and lives in the same space as the final one. The logit lens simply runs the last step early.</p>
${src('llm/model.py', 'GPT.logit_lens', { open: true, note: 'The whole technique: apply the final norm and unembedding to an intermediate vector.' })}
<h2>What to keep in mind</h2>
<ul>
<li>It is a <b>reading aid, not a proof</b>. Middle layers were never trained to be decoded this way, so a strange label can mean "not readable yet" as much as "wrong idea".</li>
<li>At the bottom row it mostly shows the current token. With ${T('tied')} embeddings each token's vector points at itself.</li>
</ul>
<h2>Things to try</h2>
<ul>
<li>A fact such as "A cow says": at which layer does the right answer first appear?</li>
<li>The same prompt at an early training checkpoint.</li>
</ul>`,
    faq: () => [
      ['What is the logit lens used for?', 'It is an interpretability tool for seeing how a prediction develops through the layers of a language model: which layer first "knows" the answer, and how the guess changes on the way up.'],
      ['Why does the logit lens work?', 'Each layer adds its output to a shared running vector instead of replacing it, so intermediate vectors live in the same space as the final one and can be decoded with the model\'s own output step.'],
      ['Is the logit lens reliable?', 'It is a useful approximation. Intermediate layers are not trained to be decoded directly, so its readings are suggestive rather than exact.'],
    ],
  },
  // ---------------------------------------------------------------------------------------------- MoE
  {
    key: 'moe', chapter: 'mlp', model: false, slots: 0, related: ['swiglu', 'kv_cache'],
    title: 'Mixture of experts (MoE)',
    seo: 'Mixture of experts (MoE) in LLMs explained: total vs active parameters',
    desc: 'A mixture-of-experts model splits its feed-forward layer into many small "experts" and runs only a few per token, giving the capacity of a huge model at the cost of a small one. How routing works, and real total-versus-active figures.',
    lede: 'A mixture-of-experts model replaces one big feed-forward layer with <b>many small "experts", and runs only a few of them for each token</b>. It has the knowledge capacity of a very large model and the running cost of a much smaller one.',
    mount: async () => {},
    body: () => html`
<h2>How it works</h2>
<p>In a transformer, most parameters sit in the ${T('mlp')} layers. A mixture of experts makes that part sparse:</p>
<ol class="flow-steps">
<li>Split the MLP into $N$ smaller MLPs, the experts.</li>
<li>A ${T('router')}, a tiny linear layer, scores every expert for the current token.</li>
<li>Only the top $k$ experts run. Their outputs are added up, weighted by their scores.</li>
</ol>
${formula({
  say: 'Score every expert for this token. Run only the top k. Add up their outputs, weighted by their scores.',
  tex: html`\text{MoE}(x) = \sum_{i \in \operatorname{TopK}(g)} g_i\, \text{MLP}_i(x), \qquad g = \operatorname{softmax}(x W_r)`,
  where: [
    [html`g`, 'the router\'s score for each of the $N$ experts, for this token'],
    [html`\operatorname{TopK}(g)`, 'the $k$ experts with the highest scores'],
    [html`\text{MLP}_i`, 'expert number $i$'],
  ],
  note: `Many designs add one always-on ${T('shared_expert')} to this sum.`,
})}
<h2>Total vs active parameters</h2>
<p>Total parameters grow with the number of experts. Compute per token grows only with how many are used. That is why these models are described with two numbers.</p>
<table class="t narrow">
<tr><th>model</th><th>total</th><th>active per token</th></tr>
<tr><td>DeepSeek-V3</td><td class="num">671B</td><td class="num">37B</td></tr>
<tr><td>Kimi K2</td><td class="num">1T</td><td class="num">32B</td></tr>
<tr><td>DeepSeek-V4-Pro</td><td class="num">1.6T</td><td class="num">49B</td></tr>
<tr><td>Kimi K3</td><td class="num">2.8T</td><td class="num">104B</td></tr>
</table>
<p>Roughly 3–6% of the parameters are active for any one token. Nearly every frontier open model above about 30B parameters is built this way; sources are in <a href="#/frontier">The frontier</a>.</p>
<h2>The catch: balancing the load</h2>
<p>If the router sends everything to a few favourite experts, the rest are wasted. Models keep the load balanced either with a small extra loss term (for example Qwen3) or with a per-expert bias adjusted during training, which DeepSeek calls "auxiliary-loss-free" balancing.</p>
<p>This guide's own model is not a mixture of experts: at 800,000 parameters there is nothing to make sparse.</p>`,
    faq: () => [
      ['What is the difference between a mixture-of-experts model and a dense model?', 'A dense model uses every parameter for every token. A mixture-of-experts model splits its feed-forward layers into many experts and uses only a few per token, so its total size can be far larger than what it computes with at any moment.'],
      ['What do "total" and "active" parameters mean?', 'Total is every parameter in the model, which sets how much it can store. Active is how many are actually used for one token, which sets the compute cost. DeepSeek-V3, for example, has 671 billion total and 37 billion active.'],
      ['What does the router do?', 'It is a small linear layer that scores each expert for the current token. The highest-scoring few are run and their outputs are combined.'],
    ],
  },
  // ---------------------------------------------------------------------------------------------- chat template
  {
    key: 'chat_template', chapter: 'sft', model: true, slots: 2, related: ['grpo', 'rlvr'],
    title: 'Chat template',
    seo: 'What is a chat template in an LLM? Special tokens, shown on a real model',
    desc: 'A chat template is the exact format, built from special tokens, that turns a conversation into the single token sequence a language model reads. See one token by token, and what a model does before and after it learns the format.',
    lede: 'A language model reads one long sequence of tokens, not a conversation. A chat template is <b>the exact format that marks who is speaking</b>, using special tokens, so a conversation can be flattened into that sequence and back.',
    mount: async (a, b) => { const m = await import('./chapters/sft.js'); await m.lossMaskWidget(a); await m.beforeAfterWidget(b); },
    body: () => html`
<h2>What one looks like</h2>
<p>This guide's model uses four special tokens. A conversation becomes:</p>
<pre><code>&lt;|bos|&gt;&lt;|user|&gt;What does a duck say?&lt;|assistant|&gt;A duck says quack.&lt;|end|&gt;</code></pre>
<p>To get an answer, feed everything up to <code>&lt;|assistant|&gt;</code> and let the model write until it produces <code>&lt;|end|&gt;</code>.</p>
${src('llm/data.py', 'chat', { open: true, note: 'The whole template, as one line of Python.' })}
<h2>Why the model has to be taught it</h2>
<p>A freshly pretrained ${T('base_model')} has never seen these tokens in use. The second box above shows what it does with them: it rambles. After ${T('sft')} on example conversations in this format, the same model answers and stops.</p>
<p>During that training, only the assistant's part counts toward the loss. That is the ${T('loss_mask')} shown in the first box: the model is taught to write answers, not questions.</p>
<h2>Why it matters in practice</h2>
<ul>
<li><b>Every model has its own.</b> The model only understands conversations in the format it was trained on. Getting the template even slightly wrong at inference time noticeably degrades it.</li>
<li><b>Special tokens are a security boundary.</b> If typed text like <code>&lt;|end|&gt;</code> were turned into the real special token, a user could fake a turn marker. So user text is encoded with special-token parsing switched off.</li>
<li><b>Templates carry more than turns.</b> gpt-oss's "Harmony" format, for example, adds channels for hidden reasoning and tool calls.</li>
</ul>`,
    faq: () => [
      ['What is a chat template?', 'The exact arrangement of special tokens and text that turns a list of messages into the single sequence a model was trained to read, including the marker after which the model starts writing its reply.'],
      ['What happens if you use the wrong chat template?', 'The model sees a format it was not trained on and its output quality drops noticeably: it may ramble, repeat the question, or fail to stop.'],
      ['Why can\'t a user just type the special tokens?', 'Systems encode user text with special-token parsing turned off, so typed text that looks like a special token stays ordinary characters. Otherwise a user could insert fake turn markers.'],
    ],
  },
];

export const TERM = Object.fromEntries(TERMS.map(t => [t.key, t]));
