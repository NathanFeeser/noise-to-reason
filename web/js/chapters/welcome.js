import { T } from '../glossary.js';
import { html, h, callout, deeper, guardModel, tldr, recap, aside, formula, src, roadmap } from '../ui.js';
import { post, hasModel, state } from '../api.js';
import { stack3d } from '../viz/stack3d.js';
import { navigate } from '../router.js';

export default {
  async render(root) {
    const s = state.status || {};
    const REPO = s.source_url || 'https://github.com/NathanFeeser/noise-to-reason';
    root.innerHTML = html`
<div class="kicker">Noise to Reason · a visual, runnable guide</div>
<h1>Build a language model,<br>from random noise to reasoning.</h1>
<p class="lede">Take apart a real (tiny) ${T('llm')}, watch it go from gibberish to fluent text, teach it to chat, then use reinforcement learning to make its answers <i>more correct</i>.</p>

<div id="hero" class="viz3d" style="height:460px"><div class="hud">A real forward pass through your model. Drag to orbit, scroll to zoom.</div></div>

${tldr([
  'The model is small enough to train on a laptop in about 6 minutes, and built like a 2026 model.',
  'Every picture is drawn from that model\'s actual numbers. Most are interactive.',
  'Every formula comes with a plain-language reading, a key to its symbols, and the line of code that computes it.',
  'The code is shown in place. It is the code that is running, not a copy.',
], 'What this guide is')}

<h2>The journey, in six steps</h2>
<div class="prose">
<p>Frontier models are trained by thousands of engineers on tens of thousands of ${T('gpu', 'GPUs')}. The <i>ideas</i>, though, fit on a laptop. We shrink everything about 100,000× and keep the recipe. Click a step to jump in.</p>
</div>
<div class="pipeline">
  <div class="stage" data-go="tokens"><span class="n">01 · DATA</span><b>TinyWorld corpus</b><span>60k generated stories, facts and sums (2.2M tokens)</span></div>
  <div class="stage" data-go="tokens"><span class="n">02 · TOKENIZE</span><b>Byte-level ${T('bpe')}</b><span>Train a 516-token vocabulary from scratch</span></div>
  <div class="stage" data-go="pretrain"><span class="n">03 · PRETRAIN</span><b>Next-token prediction</b><span>~800k-parameter modern transformer, 10M tokens</span></div>
  <div class="stage" data-go="sft"><span class="n">04 · FINE-TUNE</span><b>Learn to chat</b><span>${T('sft')}: imitate example conversations</span></div>
  <div class="stage" data-go="rl"><span class="n">05 · REWARD</span><b>Learn to be right</b><span>${T('rl')} with ${T('grpo')}; a math checker gives the reward</span></div>
  <div class="stage" data-go="inference"><span class="n">06 · SERVE</span><b>Inference</b><span>${T('kv_cache')}, sampling, ${T('specdec')}</span></div>
</div>
<div class="prose">
<p>Step 03 is called ${T('pretraining')}. Step 05 uses the algorithm popularized by DeepSeek-R1-style ${T('reasoning_model', 'reasoning models')}.</p>
<p><b>Don't know a word?</b> Hover any underlined term for a definition, or click it to open the ${'<a href="#/glossary">glossary</a>'}.</p>

<h2>How to read this guide</h2>
<table class="t">
<tr><th>part</th><th>the question it answers</th><th>chapters</th></tr>
<tr><td><b>I · The machine</b></td><td>What does a trained model actually compute? We take one apart, one piece at a time, and run each piece live.</td><td class="mono">1–6</td></tr>
<tr><td><b>II · Learning</b></td><td>How did its numbers get their values?</td><td class="mono">7–9</td></tr>
<tr><td><b>III · Post-training</b></td><td>How does a text-continuer become an assistant that answers correctly?</td><td class="mono">10–12</td></tr>
<tr><td><b>IV · Serving & the frontier</b></td><td>How is it run for real users, and how do the biggest models differ?</td><td class="mono">13–14</td></tr>
</table>
<p>Every chapter has the same shape:</p>
<ol>
<li><b>In this chapter:</b> the main points in plain words. If you read nothing else, read this.</li>
<li><b>The idea, then a live picture of it.</b> Green "Try this" boxes suggest what to poke at.</li>
<li><b>Formulas</b> appear only after the idea, each with its reading, its symbols and its code.</li>
<li><b>Fold-away boxes</b> (marked +) hold optional depth: derivations, caveats, and what production models do. Skip them on a first read.</li>
<li><b>Key ideas to keep,</b> and a pointer to what comes next.</li>
</ol>
<p>The chapters build on each other, so the first time through, read them in order. The sidebar ticks off the ones you've visited.</p>
<p>Just want to play? The calculators and playgrounds are also collected on their own <a href="#/tools">Tools</a> page.</p>

<h2>What you need to know first</h2>
<p>Comfort with Python, and a rough memory of vectors, matrices and derivatives. You don't need prior ${T('ml')} experience: the <a href="#/loss">gradient descent chapter</a> builds ${T('backprop')} from scratch.</p>
<p>If linear algebra is rusty, 3Blue1Brown's <i>Essence of Linear Algebra</i> is the best refresher there is.</p>
</div>

${aside('The model', 'Small, and also modern: what is inside', `<p>Many tutorials still teach the 2019 GPT-2 design. Our model uses components found across 2025–2026 open-weight models (Qwen3, Gemma 4, OLMo 3, DeepSeek, Kimi…):</p>
<ul>
  <li>a ${T('decoder')} (${T('transformer')}), 4 ${T('block', 'blocks')}, width ${T('d_model')} = 128</li>
  <li>${T('rmsnorm')} in a ${T('prenorm')} arrangement, plus ${T('qknorm')}</li>
  <li>${T('rope')} for positions, and ${T('gqa')}: 4 query heads sharing 2 key/value heads</li>
  <li>${T('swiglu')} ${T('mlp', 'MLPs')}, and ${T('tied')}</li>
  <li>trained with ${T('muon')} + ${T('adamw')} on a ${T('wsd')}</li>
</ul>
<p>You don't need to know any of these yet. Each is introduced in its own chapter.</p>
<p><b>No single model uses exactly this set.</b> DeepSeek and Kimi use ${T('mla')} instead of GQA, Gemma gates its MLP with ${T('gelu')} instead of ${T('silu')}, and large models rarely tie embeddings. The chapters note the variations as they come up.</p>
<p><b>What we leave out</b> (and explain in <a href="#/frontier">The frontier</a>): ${T('moe')}, MLA, ${T('hybrid')}, ${T('fp8')} training, and the thousand-GPU plumbing.</p>`)}

<h2>Running it yourself</h2>
<div class="prose">
${s.public ? `<p><b>You are reading the hosted copy.</b> The model is already trained, and every chapter runs it live on a small shared server.
Training your own runs is turned off here. To train, <a href="${REPO}" target="_blank" rel="noopener">download the code</a> and run it on your own computer as described below.</p>` : ''}
<p>Everything runs locally: a Python server (PyTorch + FastAPI) and this web page. If the sidebar says <b>No model yet</b>, open the <a href="#/lab">Training Lab</a> and press Train. The full pipeline takes about 5–6 minutes on an M-series Mac. Or from a terminal:</p>
<pre><code>python -m llm.pipeline        # data → tokenizer → pretrain → SFT → GRPO
python -m llm.server          # http://localhost:8000</code></pre>
<h2>The code</h2>
<p>Eight Python files. The model and all of its training come to about 1,300 lines; the rest is the small web server. The chapters show the relevant pieces as you go. You can also <a href="#/code">read every file here</a>, or on <a href="${REPO}" target="_blank" rel="noopener">GitHub</a>.</p>
<table class="t">
<tr><th>file</th><th>what it holds</th></tr>
<tr><td><a href="#/code/data.py"><code>llm/data.py</code></a></td><td>the TinyWorld generator, chat data, and the arithmetic verifier used as the RL reward</td></tr>
<tr><td><a href="#/code/tokenizer.py"><code>llm/tokenizer.py</code></a></td><td>byte-level BPE: training, encoding, decoding</td></tr>
<tr><td><a href="#/code/model.py"><code>llm/model.py</code></a></td><td>the transformer (about 200 lines), with tracing hooks for every intermediate tensor</td></tr>
<tr><td><a href="#/code/optim.py"><code>llm/optim.py</code></a></td><td>Muon, AdamW groups, and the WSD learning-rate schedule</td></tr>
<tr><td><a href="#/code/infer.py"><code>llm/infer.py</code></a></td><td>KV-cache generation and the temperature / top-k / top-p / min-p filters</td></tr>
<tr><td><a href="#/code/pipeline.py"><code>llm/pipeline.py</code></a></td><td>pretraining, SFT and GRPO loops; checkpoints and metrics</td></tr>
<tr><td><a href="#/code/server.py"><code>llm/server.py</code></a></td><td>the local ${T('api')} this page calls</td></tr>
</table>
</div>

${deeper([
  ['Neural Networks: Zero to Hero', 'https://karpathy.ai/zero-to-hero.html', 'Karpathy. The video course this guide complements; code-first'],
  ['nanochat', 'https://github.com/karpathy/nanochat', 'Karpathy (2025–26). A full ChatGPT-style pipeline (tokenizer → pretrain → SFT → RL → chat in a command-line interface) that reaches GPT-2-grade capability for about 50 USD (~2 hours on 8×H100 GPUs); our pipeline mirrors its stages'],
  ['3Blue1Brown: Neural networks & transformers', 'https://www.3blue1brown.com/topics/neural-networks', 'the best visual intuition for the math'],
  ['Essence of Linear Algebra', 'https://www.3blue1brown.com/topics/linear-algebra', '3Blue1Brown. Prerequisite refresher'],
  ['Stanford CS336: Language Modeling from Scratch', 'https://cs336.stanford.edu/', 'a university course going much deeper into systems and scaling'],
], 'Companions')}
`;
    root.querySelectorAll('[data-go]').forEach(el => el.onclick = (e) => { if (e.target.closest('a')) return; navigate(el.dataset.go); });
    const hero = root.querySelector('#hero');
    if (!hasModel()) { hero.innerHTML = ''; hero.style.height = 'auto'; guardModel(hero); return; }
    try {
      const tr = await post('/api/trace', { text: 'One day, Mia went to the park.', ckpt: s.checkpoints.find(c => c.stage === 'pretrain' && c.step >= 2000)?.id || null, chat: false, neurons: false });
      const v = stack3d(hero, tr, { autoRotate: true, showLens: false });
      setTimeout(() => v.play(), 300);
    } catch (e) { hero.append(h(`<div class="err">${e.message}</div>`)); }
  },
};
