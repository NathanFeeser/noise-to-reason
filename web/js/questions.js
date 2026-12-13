// Question pages (/learn/<slug>): one plain question people actually search for, answered with something live.
// Same fields as web/js/tools.js. Facts come from the chapters; figures from our run come from data/run.js.
import { T } from './glossary.js';
import { html, src } from './ui.js';
import { get } from './api.js';
import { RUN } from './data/run.js';

const pct = (x) => `${Math.round(100 * x)}%`;
const last = (a) => a[a.length - 1];
const REPO = 'https://github.com/NathanFeeser/noise-to-reason';

export const QUESTIONS = [
  // ---------------------------------------------------------------------------------------------- strawberry
  {
    slug: 'why-llms-cant-count-letters', chapter: 'tokens', model: true, slots: 1,
    title: 'Why can\'t ChatGPT count the r\'s in "strawberry"?',
    seo: 'Why can\'t ChatGPT count the r\'s in "strawberry"? Tokens, shown live',
    desc: 'Language models famously miscount the letters in words like "strawberry". The reason is that they never see letters at all: they see tokens. Type any word into a real tokenizer and see what the model actually gets.',
    lede: 'Because a language model <b>never sees the letters</b>. Before the model reads anything, the text is cut into chunks called tokens, and each chunk is replaced by a number. To the model, "strawberry" is a few numbers, not ten letters.',
    mount: async (a) => (await import('./chapters/tokens.js')).tokenizerWidget(a, 'How many r\'s are in strawberry?'),
    body: () => html`
<h2>What the model actually receives</h2>
<p>The box above is a real ${T('tokenizer')}. Each colored chip is one ${T('token')}, and the small number under it is the ID the model is given. That list of numbers is <i>all</i> the model sees.</p>
<p>This tokenizer is tiny (516 tokens, trained on children's-story text), so it spells "strawberry" from many small pieces. A production tokenizer with a vocabulary of 100,000 or more would use something like <code>str</code>·<code>aw</code>·<code>berry</code>. Either way, no piece is a single letter "r" that could be counted.</p>
<h2>So how does it ever get it right?</h2>
<p>To count letters, the model has to <i>recall how each token is spelled</i>, the way you might know that "berry" has two r's without looking. That is a memorized fact about each token, not something it can read off the input. It often works, and it sometimes fails.</p>
<h2>The same cause explains other quirks</h2>
<ul>
<li><b>Leading spaces matter.</b> <code>·the</code> and <code>the</code> are different tokens with different meanings to the model. Type both above.</li>
<li><b>Other languages and code cost more.</b> A tokenizer trained mostly on English has fewer ready-made pieces for anything else, so those texts need more tokens.</li>
<li><b>Arithmetic depends on how numbers are split.</b> If "47" were one token and "48" two, the model would have to learn sums separately for each arbitrary split. This tokenizer gives every digit its own token for that reason. Type <code>12345 + 678</code>.</li>
</ul>
<h2>Where tokens come from</h2>
<p>The pieces are learned from data with ${T('bpe')}: start from single bytes, then repeatedly glue together the most frequent neighbouring pair. Common words end up as one token; rare words are spelled from pieces.</p>
${src('llm/tokenizer.py', 'BPETokenizer.train', { from: 'for m in range(n_merges)', to: 'seqs[w] = _merge', note: 'The loop that learns the pieces.' })}`,
    faq: () => [
      ['How many r\'s are in "strawberry"?', 'Three: one in "straw" and two in "berry".'],
      ['Do newer models still make this mistake?', 'Less often, but the cause has not gone away: models still read tokens rather than letters. Models that reason step by step can spell the word out first and then count, which sidesteps the problem.'],
      ['Why don\'t models just read one letter at a time?', 'They could, but text would become several times longer in tokens. A model can only attend to a limited number of tokens, and the cost of attention grows with length, so subword pieces are the practical compromise.'],
    ],
  },
  // ---------------------------------------------------------------------------------------------- how LLMs work
  {
    slug: 'how-llms-work', chapter: 'forward', model: true, slots: 1,
    title: 'How do LLMs work, under the hood?',
    seo: 'How do LLMs work under the hood? One real model, traced live',
    desc: 'A large language model does one thing: predict the next piece of text. This page walks through how, step by step, on a real model you can run: tokens, vectors, attention, and a probability for every possible next token.',
    lede: 'A large language model does one thing: given some text, it <b>predicts what comes next</b>, one small piece at a time. Everything else, from answering questions to writing code, is that step repeated. Press ▶ below to watch one prediction being made.',
    mount: async (a) => (await import('./chapters/forward.js')).forwardWidget(a),
    body: () => html`
<h2>One prediction, in five steps</h2>
<ol class="flow-steps">
<li><b>Text becomes tokens.</b> The text is cut into pieces (words or parts of words) and each piece is replaced by an integer. <a href="#/tokens">Text → tokens</a></li>
<li><b>Tokens become vectors.</b> Each integer is swapped for a learned list of numbers, its ${T('embedding')}. Pieces used in similar ways get similar lists. <a href="#/embeddings">Tokens → vectors</a></li>
<li><b>Tokens exchange information.</b> With ${T('attention')}, each position looks back at the earlier ones and copies in what it needs. These are the arcs in the scene. <a href="#/attention">Attention</a></li>
<li><b>Each position is processed on its own</b> by a small network called an ${T('mlp')}, which holds most of the model's knowledge. <a href="#/mlp">MLPs & neurons</a></li>
<li><b>Out comes a score for every possible next token.</b> The scores are turned into probabilities, and one token is picked. <a href="#/sampling">Logits, softmax & sampling</a></li>
</ol>
<p>Steps 3 and 4 together are one "block", and a model stacks many of them: 4 here, around 36 to 120 in large models. To write a sentence, the model appends the token it picked and runs the whole thing again.</p>
${src('llm/model.py', 'GPT.forward', { open: true, from: 'x = self.embed(idx)', to: 'logits = self.unembed(h)', note: 'All five steps, in the model\'s real code. The <code>trace</code> lines only record numbers for the picture.' })}
<h2>Where the numbers come from</h2>
<p>A model is millions or billions of numbers, its ${T('param', 'parameters')}. They start random. Training sets them in stages:</p>
<ol class="flow-steps">
<li><b>${T('pretraining')}.</b> Show the model enormous amounts of text and nudge every number so the real next token becomes a little more likely. Repeat. This is where language, facts and some reasoning come from. <a href="#/pretrain">Pretraining</a></li>
<li><b>Fine-tuning.</b> Show it example conversations so it learns to answer instead of merely continuing text. <a href="#/sft">Supervised fine-tuning</a></li>
<li><b>Reinforcement learning.</b> Let it try, score the attempts, and reinforce what worked. <a href="#/rl">RL with verifiable rewards</a></li>
</ol>
<p>The "nudge" is the same in every stage: measure how wrong the prediction was, work out which direction each number should move, and move it slightly. <a href="#/loss">Loss & gradient descent</a> builds that up from scratch.</p>
<h2>What makes the model on this page useful for learning</h2>
<p>It is small enough to train on a laptop in minutes (about 800,000 parameters, where frontier models have hundreds of billions), but it is built like a 2026 model and goes through all three training stages. Pick any checkpoint in the timeline above, including step 0, when it knows nothing.</p>`,
    faq: () => [
      ['Does an LLM understand what it is saying?', 'What can be said for certain is mechanical: it turns text into numbers, transforms them through many layers, and outputs a probability for each possible next token. To predict well it has to capture a great deal of structure about language and the world. Whether that amounts to understanding is a debated question this guide does not try to settle.'],
      ['Why do LLMs give different answers to the same question?', 'The model outputs probabilities, and the next token is usually sampled from them rather than always taking the most likely one. A setting called temperature controls how much randomness is used.'],
      ['How big is a large language model?', 'Frontier models have from tens of billions to trillions of parameters and are trained on trillions of tokens. The model traced on this page has about 800,000 parameters and the same basic design.'],
    ],
  },
  // ---------------------------------------------------------------------------------------------- build from scratch
  {
    slug: 'build-an-llm-from-scratch', chapter: 'pretrain', model: false, slots: 0,
    title: 'How to build an LLM from scratch',
    seo: 'How to build an LLM from scratch in Python (and train it in minutes)',
    desc: 'The five pieces you need to build a language model from scratch (data, a tokenizer, a transformer, a training loop, post-training), each shown as real, short Python you can run on a laptop.',
    lede: 'You need five things: <b>text, a tokenizer, a transformer, a training loop, and a post-training stage</b>. Each is short. The versions below are real code from a model that trains end to end on a laptop in about 5–6 minutes.',
    mount: async () => {},
    body: () => html`
<h2>Run it first</h2>
<p>You need Python 3.10+ with PyTorch, FastAPI and Uvicorn.</p>
<pre><code>git clone ${REPO}
cd noise-to-reason
pip install -r requirements.txt
python -m llm.pipeline        # data → tokenizer → pretrain → fine-tune → RL
python -m llm.server          # this guide, running on your model</code></pre>
<p>The model and all of its training are about 1,300 lines across six files. You can <a href="#/code">read every file here</a>.</p>
<h2>1 · Text</h2>
<p>A model learns from text, and a small model needs a small, consistent world. Ours is generated: ${RUN.corpus.docs.toLocaleString()} tiny stories, facts and sums, about ${(RUN.corpus.train_tokens / 1e6).toFixed(1)} million tokens. Real models use trillions of tokens of filtered web text.</p>
${src('llm/data.py', 'pretrain_doc', { open: true, note: 'One training document: a story, some facts, or some sums.' })}
<h2>2 · A tokenizer</h2>
<p>Text has to become integers. ${T('bpe')} learns a vocabulary of common pieces by repeatedly merging the most frequent neighbouring pair. <a href="#/tokens">Chapter: Text → tokens</a></p>
${src('llm/tokenizer.py', 'BPETokenizer.train', { open: true, from: 'for m in range(n_merges)', to: 'seqs[w] = _merge' })}
<h2>3 · A transformer</h2>
<p>The model itself: an ${T('embedding')} table, then a stack of blocks (each one ${T('attention')} followed by an ${T('mlp')}), then a final step that scores every possible next token. <a href="#/forward">Chapter: Trace a forward pass</a></p>
${src('llm/model.py', 'GPT.forward', { open: true, from: 'x = self.embed(idx)', to: 'logits = self.unembed(h)' })}
${src('llm/model.py', 'Block.forward', { note: 'One block. The two <code>x = x + …</code> lines are the whole idea.' })}
${src('llm/model.py', 'Attention.forward', { note: 'Attention, including rotary positions and the KV cache.' })}
<p>Ours has ${RUN.config.n_layer} blocks and a width of ${RUN.config.d_model}: about 800,000 ${T('param', 'parameters')}. It uses the components current models use, not the 2019 GPT-2 design.</p>
<h2>4 · A training loop</h2>
<p>${T('pretraining')} is one step repeated: take some text, predict every next token, measure how wrong that was, and nudge every parameter to be slightly less wrong. <a href="#/trainstep">Chapter: Trace one training step</a></p>
${src('llm/pipeline.py', 'Run.pretrain', { open: true, from: 'ix = torch.randint', to: 'o.step()', note: 'The step that runs ' + RUN.pretrain.steps.toLocaleString() + ' times.' })}
<p>In our run the validation loss falls from ${RUN.pretrain.ckpts[0].val_loss.toFixed(2)} (a random guess) to ${last(RUN.pretrain.ckpts).val_loss.toFixed(2)}, and the output goes from noise to fluent little stories. <a href="#/pretrain">Chapter: Pretraining</a></p>
<h2>5 · Post-training</h2>
<p>The result so far only continues text. Two more stages turn it into something that answers:</p>
<ul>
<li><b>${T('sft')}</b> on example conversations teaches it to reply and stop. <a href="#/sft">Chapter</a></li>
<li><b>${T('rl')}</b> lets it try answers, checks them with a program, and reinforces the correct ones. <a href="#/rl">Chapter</a></li>
</ul>
${src('llm/pipeline.py', 'Run.sft', { note: 'The fine-tuning stage.' })}
${src('llm/pipeline.py', 'Run.rl', { note: 'The reinforcement-learning stage (GRPO).' })}
<h2>Where to go from here</h2>
<ul>
<li><b>Understand each piece:</b> the <a href="#/welcome">guide</a> takes them one at a time, with a live demo for each.</li>
<li><b>Change something and retrain:</b> the <a href="#/lab">Training Lab</a> suggests experiments.</li>
<li><b>Scale up:</b> Karpathy's <a href="https://github.com/karpathy/nanochat" target="_blank" rel="noopener">nanochat</a> runs the same stages on eight GPUs for a GPT-2-grade model. The <a href="#/library">Library</a> lists courses and books.</li>
</ul>`,
    faq: () => [
      ['Can I build an LLM without a GPU?', 'Yes, if it is small. The model on this page has about 800,000 parameters and trains on a laptop. What a GPU buys is scale: larger models and more text in a reasonable time.'],
      ['How much code is a language model?', 'Less than most people expect. The transformer here is about 200 lines of PyTorch, and the model plus all three training stages come to about 1,300 lines.'],
      ['Which language and library should I use?', 'Python with PyTorch is the standard choice, and what nearly every tutorial and research codebase uses.'],
    ],
  },
  // ---------------------------------------------------------------------------------------------- laptop
  {
    slug: 'train-an-llm-on-a-laptop', chapter: 'pretrain', model: false, slots: 1,
    title: 'Can you train an LLM on a laptop?',
    seo: 'Can you train an LLM on a laptop? Yes: what fits, and what it can do',
    desc: 'You can train a real language model on a laptop in minutes, if it is small. Here is exactly what fits (model size, data, steps), what such a model can and cannot do, and a calculator for anything bigger.',
    lede: '<b>Yes, a small one, in minutes.</b> The model behind this guide trains from scratch on a laptop: pretraining, fine-tuning and reinforcement learning together take about 5–6 minutes on an M-series Mac. What you can\'t do on a laptop is train anything close to ChatGPT.',
    mount: async (a) => (await import('./chapters/pretrain.js')).scaleWidget(a),
    body: () => html`
<h2>What fits on a laptop</h2>
<table class="t narrow">
<tr><th></th><th>this guide's model</th></tr>
<tr><td>Parameters</td><td>about 800,000</td></tr>
<tr><td>Layers × width</td><td>${RUN.config.n_layer} × ${RUN.config.d_model}</td></tr>
<tr><td>Training text</td><td>${(RUN.corpus.train_tokens / 1e6).toFixed(1)} million tokens of generated stories, facts and sums</td></tr>
<tr><td>Pretraining</td><td>${RUN.pretrain.steps.toLocaleString()} steps, ${(last(RUN.pretrain.ckpts).tokens_seen / 1e6).toFixed(1)} million tokens seen</td></tr>
<tr><td>Fine-tuning, then RL</td><td>${RUN.sft.steps} steps, then ${RUN.rl.steps}</td></tr>
<tr><td>Whole pipeline</td><td>about 5–6 minutes on an M-series Mac</td></tr>
</table>
<h2>What a model that small can do</h2>
<ul>
<li>Write fluent short stories in the style of its training text.</li>
<li>Answer the fact questions it was fine-tuned on: ${pct(last(RUN.sft.ckpts).fact_acc)} of a fixed test set (those questions also appear in its training data).</li>
<li>Add two two-digit numbers: ${pct(last(RUN.sft.ckpts).arith_acc)} of a fixed test set.</li>
<li>Add three numbers: ${pct(RUN.rl.eval_acc[0])} after fine-tuning, ${pct(last(RUN.rl.eval_acc))} after reinforcement learning.</li>
</ul>
<h2>What it can't do</h2>
<p>Anything outside its tiny world. It knows animals, colors, opposites, sums and short stories, and nothing else. It is a working model of <i>how</i> language models are built, not a small ChatGPT.</p>
<h2>Why bigger doesn't fit</h2>
<p>Training compute is about 6 × parameters × training tokens. Both numbers grow by many orders of magnitude between a laptop model and a useful assistant. Use the calculator above: start from "our model", then try the presets for real models and watch the GPU time.</p>
<p>Frontier models are trained on roughly 15 to 45 trillion tokens across thousands of GPUs.</p>
<h2>What a laptop is good for</h2>
<ul>
<li><b>Learning.</b> Every idea in a frontier model, from attention to reinforcement learning, appears in the small one, and you can watch it happen.</li>
<li><b>Experiments.</b> A run takes minutes, so you can change one thing and see what it does. The <a href="#/lab">Training Lab</a> lists some to try.</li>
<li><b>Fine-tuning an existing model.</b> Adapting a pretrained open model with a method such as ${T('lora')} needs far less compute than training from scratch. This guide doesn't cover that.</li>
</ul>
<h2>Try it</h2>
<pre><code>git clone ${REPO}
cd noise-to-reason && pip install -r requirements.txt
python -m llm.pipeline && python -m llm.server</code></pre>`,
    faq: () => [
      ['How long does it take to train a small LLM?', 'It depends on size. The roughly 800,000-parameter model in this guide takes about 5–6 minutes on an M-series Mac for all three training stages. Each increase in model size and training text multiplies the time.'],
      ['Do I need a GPU to train a language model?', 'Not for a tiny one. A laptop is enough for a model with under a million parameters. Anything approaching a useful general assistant needs many GPUs.'],
      ['Can a laptop-trained model be useful?', 'As a learning tool and for narrow, well-defined toy tasks, yes. As a general assistant, no: it knows only what was in its small training set.'],
    ],
  },
  // ---------------------------------------------------------------------------------------------- reasoning models
  {
    slug: 'how-reasoning-models-work', chapter: 'rl', model: true, slots: 1,
    title: 'How do reasoning models work?',
    seo: 'How do reasoning models work? Chain of thought, RL and verifiable rewards',
    desc: 'Reasoning models think before they answer: they write out intermediate steps, then give a result. How that behavior is trained with reinforcement learning and programmatic rewards, shown on a real small-scale run, including where it goes wrong.',
    lede: 'A reasoning model is a language model trained to <b>write out its thinking before it answers</b>. The extra text gives a fixed-size model more computation per question. It is trained mostly by reinforcement learning: let the model try, check the final answer with a program, and reinforce what worked.',
    mount: async (a) => { const m = await import('./chapters/rl.js'); m.rlCurvesWidget(a, (await get('/api/history')).rl); },
    body: () => html`
<h2>Three ideas</h2>
<h3>1 · Thinking is just more tokens</h3>
<p>A language model does a fixed amount of computation for each token it writes. A ${T('cot')} lets it spread a hard problem over many tokens: work out a piece, write it down, read it back, continue.</p>
<h3>2 · The thinking is trained by its results</h3>
<p>Nobody writes out the "right" reasoning for the model to copy. Instead, ${T('rlvr')}: the model attempts a problem many times, a program checks each final answer, and the attempts that ended correctly are made more likely. Whatever reasoning led there is reinforced along with it. The usual algorithm is ${T('grpo')}.</p>
<h3>3 · Thinking time is a dial</h3>
<p>More reasoning tokens generally means better answers, at a cost paid in time and money. This is ${T('ttc')}, and many models now expose it as an "effort" setting.</p>
<h2>The same recipe, at small scale</h2>
<p>The charts above are a real run of that recipe on a small model, on three-number sums. A few lines of code check the final number; that is the entire reward.</p>
<p>Accuracy on a fixed test set went from ${pct(RUN.rl.eval_acc[0])} to ${pct(last(RUN.rl.eval_acc))} in ${RUN.rl.steps} steps, with no new example answers.</p>
<h2>Two honest complications</h2>
<p><b>The model keeps only the reasoning that pays.</b> Some of this model's training examples showed the work (<code>27 + 18 + 36 = 45 + 36 = 81.</code>). For a model this small, working step by step was not more reliable, and the reward doesn't care how the answer is reached. So the habit died out: see the orange "shows steps" line. DeepSeek-R1-Zero went the other way: longer reasoning did raise accuracy, so its answers grew longer.</p>
<p><b>The written reasoning may not be the real reasoning.</b> The reward here reads only the final number. The share of answers whose written equation is actually correct fell from ${pct(RUN.rl.eval_work_valid[0])} to ${pct(last(RUN.rl.eval_work_valid))}. Reasoning that looks right but isn't what produced the answer is called <i>unfaithful</i>, and it is an open problem at every scale. See ${T('reward_hacking')}.</p>
<h2>How the big ones are built</h2>
<p>Roughly: fine-tune on examples, often including long worked solutions distilled from a stronger model; then large-scale reinforcement learning on math and code, where answers can be checked; then reinforcement learning in sandboxes with tools; then a general pass judged against rubrics.</p>
<p>When run, reasoning models are usually sampled at a ${T('temperature')} of about 0.6 to 1.0 rather than always taking the most likely token, which can get stuck repeating itself in a long chain of thought.</p>`,
    faq: () => [
      ['What is the difference between a reasoning model and a normal LLM?', 'The architecture is the same. A reasoning model has been trained, mostly with reinforcement learning on checkable tasks, to produce a long chain of intermediate thinking before its final answer.'],
      ['Is the reasoning a model shows its real reasoning?', 'Not necessarily. Training rewards the final answer, so the written steps can drift from what actually produced it. Such reasoning is called unfaithful, and measuring and reducing it is an active research area.'],
      ['Why are reasoning models slower and more expensive?', 'They generate many more tokens per answer, sometimes tens of thousands of reasoning tokens, and every token costs a full pass through the model.'],
    ],
  },
  // ---------------------------------------------------------------------------------------------- smallest
  {
    slug: 'smallest-llm', chapter: 'sft', model: true, slots: 1,
    title: 'How small can a language model be and still do something?',
    seo: 'The smallest LLM that does something useful: 800,000 parameters, chat with it',
    desc: 'A language model with about 800,000 parameters, roughly a hundred thousand times smaller than large open models, that writes stories, answers questions and adds numbers. Chat with it, and see exactly where its abilities stop.',
    lede: 'Smaller than you might think, if its world is small too. The model below has <b>about 800,000 parameters</b>. It writes short stories, answers simple questions and adds numbers. Talk to it.',
    mount: async (a) => (await import('./chapters/sft.js')).chatWidget(a, 'What does a duck say?'),
    body: () => html`
<h2>Things to ask it</h2>
<ul>
<li><code>What does a lion eat?</code> · <code>What is the opposite of fast?</code></li>
<li><code>What is 38 + 47?</code> · <code>What is 27 + 18 + 36?</code></li>
<li><code>Tell me a story.</code></li>
<li><code>Zoe has a pink kite. What color is the kite?</code> (the answer is only in the question)</li>
<li>Then something it has never seen, like <code>What is the capital of France?</code></li>
</ul>
<h2>What it learned, measured</h2>
<table class="t narrow">
<tr><th>skill</th><th>result on a fixed test set</th></tr>
<tr><td>Fact questions (also seen in training)</td><td class="num">${pct(last(RUN.sft.ckpts).fact_acc)}</td></tr>
<tr><td>Adding two numbers</td><td class="num">${pct(last(RUN.sft.ckpts).arith_acc)}</td></tr>
<tr><td>Adding three numbers, after fine-tuning</td><td class="num">${pct(RUN.rl.eval_acc[0])}</td></tr>
<tr><td>Adding three numbers, after reinforcement learning</td><td class="num">${pct(last(RUN.rl.eval_acc))}</td></tr>
</table>
<p>Use the checkpoint buttons in the box above to talk to earlier versions of the same model.</p>
<h2>Why something this small works at all</h2>
<p><b>Its world is tiny and consistent.</b> It was trained on ${RUN.corpus.docs.toLocaleString()} generated documents about a handful of animals, colors, names and sums. There is very little to learn, so very few parameters are enough.</p>
<p><b>Its vocabulary is tiny.</b> It reads and writes with 516 tokens, where production models use 100,000 or more.</p>
<p><b>It is a modern design.</b> ${RUN.config.n_layer} layers, width ${RUN.config.d_model}, built from the same components as current large models.</p>
<h2>Where it stops</h2>
<p>At the edge of that world. Ask it anything else and it answers with fragments of what it knows. It has no general knowledge to fall back on, because nearly everything a model knows comes from its training text.</p>
<p>That is the real lesson about size: a model's parameter count has to match the amount there is to learn. Frontier models are a hundred thousand times larger, or more, because human knowledge is.</p>
<h2>Smaller still?</h2>
<p>You can find out. In the <a href="#/lab">Training Lab</a>, shrink the model to width 64 and 2 layers and retrain. Does it still learn to add?</p>`,
    faq: () => [
      ['What is the smallest LLM?', 'There is no fixed lower limit: a language model can have a few thousand parameters and still learn simple patterns. What changes with size is how much it can learn. The roughly 800,000-parameter model on this page handles a tiny world of stories, facts and sums.'],
      ['How many parameters does a useful assistant need?', 'Far more. Small open models that hold a general conversation have hundreds of millions to a few billion parameters, and frontier models have tens of billions to trillions.'],
      ['Can I run this model myself?', 'Yes. It is open source and trains on a laptop in a few minutes.'],
    ],
  },
];
