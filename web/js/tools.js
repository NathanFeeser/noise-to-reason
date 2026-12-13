// Standalone tool pages (/tools/<slug>). Each one is a widget that already lives in a chapter, on its own
// page with a short explanation, so it can be linked, shared and found by search on its own.
//
//   title / seo / desc : sidebar-style name, the <title>, and the meta description
//   chapter            : the chapter that teaches the idea (every tool page sends the reader there)
//   model              : true if the tool runs the trained model (needs checkpoints)
//   slots, mount       : how many boxes the tool needs, and the function that fills them
//   body, faq          : functions, so glossary terms (T) expand per page, not once at load
//
// Rule for this file: facts and numbers come from the chapter the tool belongs to (or are arithmetic on
// them), so the two can never disagree.
import { T } from './glossary.js';
import { html, formula, src } from './ui.js';

export const TOOLS = [
  // ---------------------------------------------------------------------------------------------- cost
  {
    slug: 'llm-training-cost-calculator', chapter: 'pretrain', model: false, slots: 1,
    title: 'LLM training cost calculator',
    seo: 'LLM training cost and compute calculator (FLOPs, GPU-hours, tokens per parameter)',
    desc: 'Estimate what it takes to pretrain a language model: pick a parameter count and a token budget, and get the compute in FLOPs, GPU time on an H100, rental cost at your price, and how the run compares with the Chinchilla ratio.',
    lede: 'Pretraining compute is about <b>6 × parameters × training tokens</b>. Set the two sliders (or pick a real model) to see the compute, the GPU time and the rental cost.',
    mount: async (a) => (await import('./chapters/pretrain.js')).scaleWidget(a),
    body: () => html`
<h2>How the estimate works</h2>
<p>Training cost is driven by two numbers: how big the model is, and how much text it reads.</p>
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
<p><b>From compute to GPU time.</b> The calculator assumes one NVIDIA H100 doing about 400 trillion useful operations per second in 16-bit precision, roughly 40% of its peak.</p>
<p><b>From GPU time to money.</b> GPU-hours times the hourly price you enter. That figure is the compute for one clean run only. Real projects also pay for failed runs, experiments, data, storage and people.</p>
<p><b>Tokens per parameter.</b> ${T('chinchilla')} found that, for a fixed compute budget, a model should see roughly 20 tokens per parameter. Modern models deliberately go far past that (Llama 3 8B saw about 15 trillion tokens, almost 2,000 per parameter), because a smaller model trained longer is cheaper to serve.</p>
<p><b>For ${T('moe')} models</b>, use the parameters <i>active</i> per token, not the total. That is why the DeepSeek-V3 preset uses 37B.</p>`,
    faq: () => [
      ['How much does it cost to train an LLM from scratch?', 'It depends almost entirely on model size and token count: compute is about 6 × parameters × tokens. The tiny model in this guide (about 800,000 parameters, 10 million tokens) needs a fraction of a GPU-second. A model the size of Llama 3 8B trained on 15 trillion tokens needs on the order of tens of thousands of GPU-days on H100-class hardware. Use the sliders for your own case.'],
      ['Why 6 × parameters × tokens?', 'Each parameter is used in about two floating-point operations per token on the forward pass and about four on the backward pass, six in total. It is a rule of thumb that ignores attention over long contexts and other overheads, but it is the standard first estimate.'],
      ['What does "Chinchilla-optimal" mean?', 'A 2022 DeepMind paper (Hoffmann et al.) showed that for a fixed compute budget the best results come from growing parameters and data together, at roughly 20 training tokens per parameter. Labs now often train well past that ratio on purpose, because a smaller, longer-trained model is cheaper to run for users.'],
    ],
  },
  // ---------------------------------------------------------------------------------------------- kv
  {
    slug: 'kv-cache-calculator', chapter: 'inference', model: false, slots: 2,
    title: 'KV-cache memory calculator',
    seo: 'KV cache memory calculator: how much memory does an LLM context need?',
    desc: 'Work out the KV-cache memory for a language model from its layers, key/value heads, head size, context length, batch size and precision. Compare Llama-style GQA, full multi-head attention and DeepSeek-style MLA.',
    lede: `While it writes, a language model keeps the keys and values of every earlier token in memory: the KV cache. Pick a model, a context length and a batch size to see how big that gets.`,
    mount: async (a, b) => { const m = await import('./chapters/inference.js'); m.calcWidget(a); m.kvWidget(b); },
    body: () => html`
<h2>What the KV cache is</h2>
<p>At each step of generation, the newest token has to attend to every earlier token. Their keys and values never change, so the model computes them once and stores them. That store is the ${T('kv_cache')}. The animation above shows the work it saves.</p>
<h2>The formula behind the calculator</h2>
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
<h2>How models shrink it</h2>
<table class="t">
<tr><th>idea</th><th>what it shrinks</th></tr>
<tr><td>${T('gqa')}</td><td>the number of KV heads: several query heads share one key/value head</td></tr>
<tr><td>${T('mla')}</td><td>caches one small latent vector instead of full keys and values</td></tr>
<tr><td>${T('swa')}</td><td>the effective context, for most layers</td></tr>
<tr><td>${T('quant', 'Quantizing')} the cache</td><td>the bytes per value: 8-bit halves it, 4-bit halves it again</td></tr>
</table>
<p>Try the "hypothetical 70B with full MHA" preset against "Llama 3 70B" to see what grouped-query attention saves: 64 key/value heads against 8.</p>
${src('llm/model.py', 'Attention.forward', { from: 'if kv_cache is not None', to: 'kv_cache["k"], kv_cache["v"] = k, v', open: true, note: 'The whole cache in our model: glue the new token\'s keys and values onto the stored ones.' })}`,
    faq: () => [
      ['How much memory does the KV cache use?', 'Per token it is 2 × layers × key/value heads × head size × bytes per number. For a Llama 3 8B-style model (32 layers, 8 key/value heads of 128 numbers, 16-bit) that is about 131 KB per token, so a 32,768-token context needs about 4.3 GB per sequence.'],
      ['Why does the KV cache grow with context length?', 'Every token in the context needs its own key and value vector in every layer, because any later token may attend to it. Double the context and the cache doubles.'],
      ['Does the KV cache change the model\'s output?', 'No. It stores exactly the keys and values the model would otherwise recompute at every step, so the result is the same and only the amount of work changes.'],
    ],
  },
  // ---------------------------------------------------------------------------------------------- tokenizer
  {
    slug: 'tokenizer-playground', chapter: 'tokens', model: true, slots: 3,
    title: 'Tokenizer playground',
    seo: 'Tokenizer playground: watch byte-pair encoding (BPE) split text into tokens',
    desc: 'Type any text and see how a byte-pair-encoding tokenizer splits it into tokens, step by step: raw bytes first, then each learned merge. Runs a real 516-token tokenizer trained from scratch.',
    lede: 'A language model never sees letters. It sees <b>tokens</b>: pieces of text with integer IDs. Type below to see the pieces, then watch them being built from raw bytes.',
    mount: async (a, b, c) => { const m = await import('./chapters/tokens.js'); m.tokenizerWidget(a); m.bpeStepsWidget(b); await m.mergesWidget(c); },
    body: () => html`
<h2>How byte-pair encoding works</h2>
<p>${T('bpe')} learns its vocabulary from data, before the model is trained.</p>
<ol class="flow-steps">
<li><b>Split into chunks.</b> Words, single digits and runs of punctuation, each with its leading space if it has one.</li>
<li><b>Start from bytes.</b> Every chunk becomes raw ${T('utf8')} bytes: 256 starting tokens, so any text can be encoded.</li>
<li><b>Merge the most frequent pair</b> of neighbouring tokens into one new token, and record the merge.</li>
<li><b>Repeat</b> until the ${T('vocab')} is the size you want. This one: 256 bytes + 256 merges + 4 special tokens = 516.</li>
</ol>
<p>To encode new text, replay the recorded merges in the order they were learned. The slider in the second box does exactly that.</p>
${src('llm/tokenizer.py', 'BPETokenizer.train', { open: true, from: 'for m in range(n_merges)', to: 'seqs[w] = _merge', note: 'The whole learning loop: count neighbouring pairs, pick the most frequent, merge it everywhere.' })}
<h2>Things to try</h2>
<ul>
<li><code>12345 + 678</code>: every digit is its own token, so arithmetic doesn't depend on arbitrary splits.</li>
<li>A word the tokenizer has never seen, such as <code>Zoeville</code>: it is spelled out from smaller pieces.</li>
<li><code>the</code> with and without a leading space: two different tokens.</li>
</ul>
<p>This tokenizer was trained on a small corpus of generated stories, facts and sums, so common story words are single tokens and almost everything else is spelled from pieces. Production tokenizers work the same way with roughly 100,000 to 260,000 tokens.</p>`,
    faq: () => [
      ['Why can\'t language models count the letters in a word?', 'Because they see tokens, not letters. A word like "strawberry" arrives as a few multi-letter pieces, so counting its letters means recalling how each piece is spelled rather than looking at the letters.'],
      ['What is a token?', 'The unit of text a model reads and writes: a word, a piece of a word, a digit, a punctuation mark or a raw byte. A tokenizer maps text to a list of integer token IDs and back.'],
      ['Why do tokenizers start from bytes?', 'Any text in any language is a sequence of bytes, so a byte-level tokenizer can always encode it. Words it has never seen are simply spelled from smaller pieces instead of becoming an "unknown" token.'],
    ],
  },
  // ---------------------------------------------------------------------------------------------- sampling
  {
    slug: 'sampling-playground', chapter: 'sampling', model: true, slots: 2,
    title: 'Sampling playground',
    seo: 'Temperature, top-k, top-p and min-p playground on a real model',
    desc: 'Drag temperature, top-k, top-p and min-p and watch a real language model\'s next-token probabilities change. Then generate text and inspect the distribution behind every token.',
    lede: 'A language model outputs a probability for every possible next token. <b>Temperature</b> reshapes those probabilities; <b>top-k</b>, <b>top-p</b> and <b>min-p</b> cut off the unlikely tail. Drag the sliders and watch.',
    mount: async (a, b) => (await import('./chapters/sampling.js')).samplingWidgets(a, b),
    body: () => html`
<h2>What each setting does</h2>
<table class="t">
<tr><th>setting</th><th>what it does</th><th>note</th></tr>
<tr><td>${T('temperature')}</td><td>Divides every raw score (${T('logit')}) before they are turned into probabilities.</td><td>Near 0: always the top token. 1: the model's learned distribution. Above 1: flatter, more surprising.</td></tr>
<tr><td>${T('topk')}</td><td>Keeps the $k$ most likely tokens.</td><td>Fixed size, whether the model is sure or not.</td></tr>
<tr><td>${T('topp')}</td><td>Keeps the smallest set whose probabilities add up to $p$.</td><td>Adapts: few tokens when confident, many when uncertain.</td></tr>
<tr><td>${T('minp')}</td><td>Keeps tokens at least $p_{\min}$ times as likely as the top token.</td><td>Also adaptive.</td></tr>
</table>
<p>When several are on, this server applies them in the order temperature, top-k, top-p, min-p, rescaling after each. Serving libraries differ slightly in the order.</p>
${formula({
  say: 'Divide every score by the temperature. Raise e to each result, which makes everything positive. Then divide by the total so they sum to 1.',
  tex: html`p_i = \frac{e^{z_i / \tau}}{\sum_{j=1}^{V} e^{z_j / \tau}}`,
  where: [
    [html`z_i`, 'the logit (raw score) of token <i>i</i>'],
    [html`\tau`, 'the temperature'],
    [html`V`, 'the vocabulary size, 516 for this model'],
    [html`p_i`, 'the probability of token <i>i</i>'],
  ],
})}
${src('llm/infer.py', 'filter_logits', { open: true, note: 'All four settings in 25 lines. Each <code>keep &amp;=</code> line is one filter.' })}
<h2>Things to try</h2>
<ul>
<li>A confident prompt ("A cow says") against an open one ("One day,"). Watch the ${T('entropy')} number.</li>
<li>Temperature 0.2, then 1.5.</li>
<li>Top-p at 0.9 on both prompts: it keeps very different numbers of tokens.</li>
</ul>`,
    faq: () => [
      ['What is the difference between top-k and top-p?', 'Top-k keeps a fixed number of the most likely tokens. Top-p keeps the smallest set of tokens whose probabilities add up to p, so it keeps few tokens when the model is confident and many when it is unsure.'],
      ['What does temperature 0 mean?', 'All the probability goes to the single most likely token, so the model always picks it. This is called greedy decoding: deterministic and safe, but prone to repetitive loops.'],
      ['Does temperature change which tokens top-k keeps?', 'No. Dividing every score by the same positive number does not change their order, so the same k tokens are kept. It does change what top-p and min-p keep, because those depend on the probabilities themselves.'],
    ],
  },
  // ---------------------------------------------------------------------------------------------- attention
  {
    slug: 'attention-visualizer', chapter: 'attention', model: true, slots: 2,
    title: 'Attention visualizer',
    seo: 'Attention visualizer: real attention maps from a trained transformer',
    desc: 'See the actual attention weights of a trained transformer for any prompt, head by head and layer by layer, then recompute one row yourself: dot products, the causal mask and softmax, checked against PyTorch.',
    lede: 'Attention is how each token decides which earlier tokens to read from. Below are the <b>real attention weights</b> of a trained model for your prompt: rows are the token doing the reading, columns the token being read.',
    mount: async (a, b) => (await import('./chapters/attention.js')).attentionWidgets(a, b),
    body: () => html`
<h2>How to read the map</h2>
<ul>
<li><b>Each row sums to 100%.</b> It shows how one token spreads its attention over the tokens before it (and itself).</li>
<li><b>The upper triangle is black</b> because no token may read from a later one. That is the ${T('causal')}.</li>
<li><b>Each button is one ${T('head')}.</b> This model has 4 layers of 4 heads, and different heads track different things: the previous token, a matching noun, the <code>=</code> sign.</li>
</ul>
<h2>Where the weights come from</h2>
<ol class="recipe">
<li><b>Make queries, keys and values.</b> Each position's vector is multiplied by three learned matrices.
  <div class="r-math">$Q = XW_Q \qquad K = XW_K \qquad V = XW_V$</div></li>
<li><b>Score every pair.</b> The ${T('dot')} of each query with each key: a big number means "this key matches what I'm looking for".
  <div class="r-math">$\text{scores} = \dfrac{QK^{\top}}{\sqrt{32}}$</div></li>
<li><b>Hide the future, then turn scores into weights.</b> Later positions get a score of $-\infty$, then ${T('softmax')} is applied to each row.
  <div class="r-math">$A = \operatorname{softmax}(\text{scores} + \text{mask})$</div></li>
<li><b>Mix the values.</b> Each position's output is the weighted average of the value vectors.
  <div class="r-math">$\text{out} = AV$</div></li>
</ol>
<p>The second box redoes steps 2 and 3 in your browser on the model's real vectors, and compares the result with what PyTorch computed.</p>
${src('llm/model.py', 'Attention.forward', { open: true, from: 'S = k_full.shape[2]', to: 'out = self.wo(y)', note: 'Steps 2–4 in the model\'s code.' })}
<h2>Things to try</h2>
<ul>
<li>Keep the chat prompt and step through the heads. Look for one where the last token reads strongly from "pink".</li>
<li>Try the sum preset and step through the heads to see what each one attends to.</li>
</ul>`,
    faq: () => [
      ['What do attention weights mean?', 'For one token, the weights say how much of each earlier token\'s information is mixed into its own representation in that head. They sum to 100% across the tokens it is allowed to see.'],
      ['Why is the attention map a triangle?', 'A language model predicts the next token, so a token must not see anything after it. The causal mask sets those scores to minus infinity before softmax, which leaves the upper triangle at zero.'],
      ['What are queries, keys and values?', 'Three vectors made from each token. The query says what the token is looking for, the key says what it offers to others, and the value is the information it hands over when it is chosen.'],
    ],
  },
  // ---------------------------------------------------------------------------------------------- forward
  {
    slug: 'transformer-3d', chapter: 'forward', model: true, slots: 1,
    title: '3-D transformer forward pass',
    seo: 'Transformer visualization in 3-D: a live forward pass through a real LLM',
    desc: 'Type a prompt and watch it flow through a real transformer in 3-D: embeddings, attention arcs between tokens, what each layer writes, and the prediction forming layer by layer. Works at every training checkpoint.',
    lede: 'Type a prompt and press ▶. Text goes in at the bottom; a prediction for the next token comes out the top. Every number in the scene was computed by the model a moment ago.',
    mount: async (a) => (await import('./chapters/forward.js')).forwardWidget(a),
    body: () => html`
<h2>How to read the scene</h2>
<table class="t">
<tr><th>you see</th><th>it means</th></tr>
<tr><td><b>Columns</b></td><td>Token positions, left to right.</td></tr>
<tr><td><b>Rows</b></td><td>Depth, bottom to top: the ${T('embedding')}, then two rows per ${T('block')} (after attention, after the MLP).</td></tr>
<tr><td><b>Plates</b></td><td>One ${T('residual')} vector: 128 numbers drawn as a 16×8 grid. Orange is positive, blue is negative, taller means larger.</td></tr>
<tr><td><b>Arcs</b></td><td>${T('attention')}: an arc into a column means that position read from the column the arc comes from. Each head has its own color.</td></tr>
<tr><td><b>Beams</b></td><td>How much was written into the stream at that step: cyan for attention, violet for the ${T('mlp')}.</td></tr>
<tr><td><b>Yellow labels</b></td><td>The ${T('logit_lens')}: the token each layer would predict if we stopped there.</td></tr>
</table>
<h2>What makes this one different</h2>
<p>The model is not a frozen demo. It is one small model that you can follow through its whole life: pick any checkpoint in the timeline, from random weights through ${T('pretraining')} to the fine-tuned and reinforcement-trained versions, and run the same prompt.</p>
<p>The whole pass is a dozen lines of code:</p>
${src('llm/model.py', 'GPT.forward', { open: true, from: 'x = self.embed(idx)', to: 'logits = self.unembed(h)', note: 'Embed, run the blocks, normalize, score against the vocabulary. The <code>trace</code> lines only record numbers for the picture.' })}
<h2>Things to try</h2>
<ul>
<li>Read the yellow labels from bottom to top: the guess sharpens with depth.</li>
<li>Switch to the step-0 checkpoint: the same machinery, with random numbers in it.</li>
<li>Click an attention plate to see only that position's arcs.</li>
</ul>`,
    faq: () => [
      ['What is a forward pass?', 'One run of the model: tokens go in, each is turned into a vector, the vectors pass through the layers, and the model outputs a score for every possible next token.'],
      ['What is the residual stream?', 'The running vector for each token position. Every attention layer and MLP adds its result to it instead of replacing it, so information from early layers can travel unchanged to the top.'],
      ['What is the logit lens?', 'A way to peek at a half-finished computation: take the vector at an intermediate layer and decode it as if it were the final one. It shows the prediction forming layer by layer.'],
    ],
  },
  // ---------------------------------------------------------------------------------------------- specdec
  {
    slug: 'speculative-decoding-calculator', chapter: 'inference', model: false, slots: 1,
    title: 'Speculative decoding calculator',
    seo: 'Speculative decoding explained, with a speed-up calculator',
    desc: 'Estimate the speed-up from speculative decoding from three numbers: how often the big model accepts a drafted token, how many tokens are drafted per round, and how cheap the draft model is.',
    lede: 'Speculative decoding lets a cheap model guess several tokens and the big model check them all in one pass. The speed-up depends on <b>how often the guesses are accepted</b>, <b>how many are drafted</b>, and <b>how cheap the drafter is</b>.',
    mount: async (a) => (await import('./chapters/inference.js')).specWidget(a),
    body: () => html`
<h2>Why it works</h2>
<p><i>Checking</i> several proposed tokens costs a large model about the same as <i>generating</i> one, because one forward pass scores all positions in parallel.</p>
<p>${T('specdec')} uses that:</p>
<ol class="flow-steps">
<li>A cheap drafter proposes $k$ tokens.</li>
<li>The big model checks them all in one pass.</li>
<li>Keep the longest run it agrees with, plus one token of its own.</li>
</ol>
<p>With the right acceptance rule, the output distribution is <b>exactly</b> the big model's. Quality is unchanged; only speed improves.</p>
<h2>The formula behind the calculator</h2>
${formula({
  say: 'Tokens gained per round ÷ the cost of a round, where a round is one big-model pass plus k draft passes.',
  tex: html`\text{speed-up} \approx \frac{(1-\alpha^{k+1})\,/\,(1-\alpha)}{1 + k\,c}`,
  where: [
    [html`\alpha`, 'the chance the big model accepts each drafted token'],
    [html`k`, 'how many tokens are drafted per round'],
    [html`c`, 'the cost of one draft token as a fraction of one big-model pass'],
    [html`(1-\alpha^{k+1})/(1-\alpha)`, 'the expected number of tokens produced per round: the accepted run plus one from the big model'],
  ],
  note: 'This assumes each token is accepted independently with the same probability. Real acceptance varies with the text, so treat the result as a guide.',
})}
<h2>What to notice</h2>
<ul>
<li>With a low acceptance rate, drafting more tokens makes things <i>slower</i>: the draft work is wasted.</li>
<li>With a high acceptance rate, the best draft length is longer.</li>
<li>A drafter that is too expensive eats the gain.</li>
</ul>`,
    faq: () => [
      ['Does speculative decoding change the output?', 'With the standard acceptance rule the output distribution is exactly the large model\'s, so quality is unchanged. Only the speed changes.'],
      ['What is a draft model?', 'A much cheaper predictor that guesses the next few tokens. It can be a small separate model, a lightweight head trained on the large model\'s internals, or extra prediction heads built into the large model itself.'],
      ['When does speculative decoding not help?', 'When the large model rejects most drafted tokens, or when the drafter is not much cheaper than the large model. In both cases the drafting work costs more than it saves.'],
    ],
  },
  // ---------------------------------------------------------------------------------------------- optimizers
  {
    slug: 'optimizer-race', chapter: 'loss', model: false, slots: 1,
    title: 'Optimizer race',
    seo: 'Optimizer race: SGD vs momentum vs Adam vs Muon on a 3-D loss surface',
    desc: 'Watch SGD, momentum, Adam and a Muon-style optimizer race down a 3-D loss surface from the same starting point. Change the surface, the learning rate and the momentum, and see who overshoots, crawls or wins.',
    lede: 'Four optimizers start from the same point on a loss surface and try to reach the bottom. Press <b>Play</b>, then change the learning rate and the surface.',
    mount: async (a) => (await import('./chapters/loss.js')).optimizerRaceWidget(a),
    body: () => html`
<h2>What you are looking at</h2>
<p>Training a model means walking downhill on a "loss landscape": every setting of the parameters is a location, and the ${T('loss')} is the height there. This toy landscape has only 2 parameters, so it can be drawn.</p>
<p>The ${T('gradient')} points uphill. Every ${T('optimizer')} here steps the other way; they differ in how big a step they take in each direction.</p>
<h2>What to watch in the ravine</h2>
<ul>
<li><b>Plain SGD</b> steps in proportion to the slope. It rushes down the steep walls, then crawls along the nearly flat floor.</li>
<li>Raise the ${T('lr')} above about 0.23 and SGD zig-zags across the ravine: each step overshoots the far wall. Above about 0.45 it diverges.</li>
<li><b>${T('momentum')}</b> builds up speed along the direction that stays consistent.</li>
<li><b>${T('adam')}</b> rescales each coordinate separately, so the flat direction gets a full-size step too.</li>
<li><b>${T('muon')}</b>-style moves both coordinates by exactly the same amount every step. Because that step never shrinks, it ends up hopping back and forth across the minimum. Real training fixes this by decaying the learning rate.</li>
</ul>
${formula({
  say: 'Move every parameter a small step in the direction that lowers the loss.',
  tex: html`\theta \leftarrow \theta - \eta\, \nabla_\theta \mathcal{L}(\theta)`,
  where: [
    [html`\theta`, 'the parameters (two of them here; about 800,000 in the guide\'s model)'],
    [html`\nabla_\theta \mathcal{L}`, 'the gradient: for each parameter, how fast the loss rises if you increase it'],
    [html`\eta`, 'the learning rate: how big a step to take'],
  ],
})}
<p>A caution: a 2-parameter surface is a picture, not a benchmark. It shows <i>why</i> the optimizers behave differently, not which is best for a real network.</p>`,
    faq: () => [
      ['Why does plain gradient descent zig-zag?', 'In a narrow valley the slope across the valley is much steeper than the slope along it. A step sized for the gentle direction overshoots the steep one, so the path bounces from wall to wall.'],
      ['What does momentum do?', 'It keeps a running average of recent gradients and steps along that. Directions that keep flipping sign cancel out, and directions that stay consistent build up speed.'],
      ['How is Adam different from SGD?', 'Adam keeps a running average of each parameter\'s gradient and of its squared gradient, and steps by their ratio. Every parameter then takes a step of roughly the same size, whatever the scale of its gradient.'],
    ],
  },
  // ---------------------------------------------------------------------------------------------- quantization
  {
    slug: 'quantization-explorer', chapter: 'inference', model: false, slots: 1,
    title: 'Quantization explorer',
    seo: 'Quantization explorer: INT4, MXFP4 and NVFP4 block scaling, visually',
    desc: 'See what storing model weights in 2 to 8 bits does to them. Compare integer grids with the MXFP4 and NVFP4 4-bit float formats, change the block size, and watch how outliers set the error.',
    lede: 'Quantization stores a model\'s numbers in fewer bits. Pick a format and a block size, and compare the original weights (grey) with what survives (orange).',
    mount: async (a) => (await import('./chapters/inference.js')).quantWidget(a),
    body: () => html`
<h2>Why quantize</h2>
<p>A 70B-parameter model in ${T('bf16')} is 140 GB of weights. ${T('quant')} stores them in fewer bits: 8-bit is now the default for serving, and 4-bit formats are common.</p>
<h2>The trick that makes 4 bits work: block scaling</h2>
<p>With only 16 possible values per number, one large outlier would force a coarse grid on everything. So every block of 16–32 numbers shares its own scale factor. An outlier then only hurts its own block.</p>
<p>Try it: choose the integer grid at 4 bits and switch the block size from 256 (one scale for everything) down to 16. The error drops.</p>
<h2>The formats</h2>
<table class="t">
<tr><th>format</th><th>values per number</th><th>block</th><th>scale</th></tr>
<tr><td>integer grid</td><td>evenly spaced levels</td><td>your choice</td><td>block maximum ÷ largest level</td></tr>
<tr><td>${T('mxfp4')}</td><td>±0, 0.5, 1, 1.5, 2, 3, 4, 6</td><td>32</td><td>a power of two</td></tr>
<tr><td>${T('nvfp4')}</td><td>±0, 0.5, 1, 1.5, 2, 3, 4, 6</td><td>16</td><td>a finer 8-bit scale</td></tr>
</table>
<p>The two 4-bit float formats store each number as "E2M1": 1 sign bit, 2 exponent bits and 1 mantissa bit. Their levels are uneven: finely spaced near zero, where most weights are, and coarse further out.</p>
<p>The "weights" in this demo are random numbers drawn from a bell curve with a few outliers added, not weights from a real model.</p>`,
    faq: () => [
      ['What is quantization in an LLM?', 'Storing the model\'s weights (and sometimes its activations and KV cache) in fewer bits per number, for example 8 or 4 instead of 16. It shrinks memory and speeds up inference, at the cost of a small rounding error.'],
      ['Why does block size matter?', 'Each block shares one scale factor, set by its largest value. In a big block one outlier stretches the grid for every number in it. Smaller blocks contain the damage, at the cost of storing more scale factors.'],
      ['What is the difference between MXFP4 and NVFP4?', 'Both store each number in the same 4-bit float layout. MXFP4 uses blocks of 32 with a power-of-two scale. NVFP4 uses blocks of 16 with a finer 8-bit scale.'],
    ],
  },
  // ---------------------------------------------------------------------------------------------- embeddings
  {
    slug: 'embedding-explorer', chapter: 'embeddings', model: true, slots: 1,
    title: 'Embedding explorer',
    seo: 'Embedding explorer: watch token embeddings organize during training, in 3-D',
    desc: 'A 3-D view of a real model\'s token embeddings at every training checkpoint. Start from random noise and watch digits, colors, names and animals pull into neighborhoods; click any token for its nearest neighbors.',
    lede: 'An embedding is the list of numbers a model uses to represent a token. Each dot below is one token. <b>Scrub the timeline</b> from step 0 to watch a random cloud organize itself.',
    mount: async (a) => (await import('./chapters/embeddings.js')).embeddingsWidget(a),
    body: () => html`
<h2>What you are looking at</h2>
<p>This model gives each of its 516 tokens an ${T('embedding')}: a row of 128 numbers. The rows start as small random numbers. Training moves them so that tokens used in similar ways end up pointing in similar directions.</p>
<p>Nobody tells the model what "cow" means. Tokens that appear in the same contexts receive the same pushes during training, so they move together.</p>
<h2>How to read it honestly</h2>
<ul>
<li><b>The picture shows 3 of 128 dimensions.</b> It is squashed with ${T('pca')}, and those 3 axes capture only about 16% of the variation. Two dots that look close may not be.</li>
<li><b>The neighbor list is the trustworthy view.</b> It uses all 128 dimensions and cosine similarity: 1 means the same direction, 0 unrelated.</li>
<li><b>The axes are fixed.</b> They come from the final pretraining checkpoint, and every other checkpoint is drawn on the same axes. Motion you see is the embeddings changing, not the camera.</li>
</ul>
${formula({
  say: 'Multiply the two vectors entry by entry and add up. Then divide by both lengths, so only direction counts, not size.',
  tex: html`\cos(a,b) = \frac{a\cdot b}{\lVert a\rVert\,\lVert b\rVert}`,
  where: [
    [html`a \cdot b`, `the ${T('dot')} of the two embeddings`],
    [html`\lVert a\rVert`, 'the length of $a$: the square root of the sum of its squared entries'],
  ],
})}
<h2>Things to try</h2>
<ul>
<li>Press <b>cow</b>, <b>red</b>, <b>7</b> or <b>Mia</b> and read the neighbors.</li>
<li>Go to step 0 and tick "auto-zoom": a ball with no structure.</li>
<li>Tick "show never-seen tokens": tokens that never occur in training collapse onto a single spot.</li>
</ul>`,
    faq: () => [
      ['What is an embedding?', 'A learned list of numbers that represents a token. The model keeps a table with one row per token; looking up a token\'s row is its very first step.'],
      ['Why do similar words end up close together?', 'Tokens that appear in the same contexts get the same adjustments during training, so their vectors move in the same directions. Nothing labels them as similar; it falls out of predicting the next token.'],
      ['Can I trust distances in a 3-D embedding plot?', 'Only loosely. The plot keeps 3 directions out of 128 and discards the rest, so points can look close when they are not. Similarity computed in the full space is the reliable measure.'],
    ],
  },
];

export const TOOL = Object.fromEntries(TOOLS.map(t => [t.slug, t]));
