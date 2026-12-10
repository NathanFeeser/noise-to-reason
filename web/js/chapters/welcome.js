import { T } from '../glossary.js';
import { html, h, callout, deeper, guardModel } from '../ui.js';
import { post, hasModel, state } from '../api.js';
import { stack3d } from '../viz/stack3d.js';

export default {
  async render(root) {
    const s = state.status || {};
    root.innerHTML = html`
<div class="kicker">Noise to Reason · a visual, runnable guide</div>
<h1>Build a language model,<br>from random noise to reasoning.</h1>
<p class="lede">You will take apart a real (tiny) ${T('llm')}, small enough to train on a laptop, watch it go from gibberish to fluent text,
teach it to chat, and then use reinforcement learning to make its answers <i>more correct</i>.
Every picture in this guide is drawn from that model's actual numbers.</p>

<div id="hero" class="viz3d" style="height:460px"><div class="hud">A real forward pass through your model. Drag to orbit, scroll to zoom.</div></div>

<h2>What you'll build</h2>
<div class="prose">
<p>Frontier models are trained by thousands of engineers on tens of thousands of ${T('gpu', 'GPUs')}. The <i>ideas</i>, though,
fit on a laptop. We shrink everything about 100,000× and keep the recipe:</p>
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
<p>Step 03 is ${T('pretraining')}. Step 04 is ${T('sft')}. Step 05 is ${T('rl')} using ${T('grpo')}, the algorithm
popularized by DeepSeek-R1-style ${T('reasoning_model', 'reasoning models')}. Hover any underlined term for a definition, or click it for the full ${'<a href="#/glossary">glossary</a>'}.</p>

<h2>The model is small, and also modern</h2>
<p>Many tutorials still teach the 2019 GPT-2 design. Our model uses components found across 2025–2026 open-weight models
(Qwen3, Gemma 4, OLMo 3, DeepSeek, Kimi…). No single model uses exactly this set (DeepSeek and Kimi use ${T('mla')} instead of ${T('gqa')},
Gemma gates its ${T('mlp')} with ${T('gelu')} instead of ${T('silu')}, large models rarely tie embeddings), and the chapters note the variations as they come up:</p>
<ul>
  <li>a ${T('decoder')} (${T('transformer')}), 4 ${T('block', 'blocks')}, width ${T('d_model')} = 128</li>
  <li>${T('rmsnorm')} in a ${T('prenorm')} arrangement, plus ${T('qknorm')}</li>
  <li>${T('rope')} for positions, and ${T('gqa')} (4 query heads sharing 2 key/value heads)</li>
  <li>${T('swiglu')} ${T('mlp', 'MLPs')}, and ${T('tied')}</li>
  <li>trained with ${T('muon')} + ${T('adamw')} on a ${T('wsd')}</li>
</ul>
<p>What we leave out (and explain in <a href="#/frontier">The frontier</a>): ${T('moe')}, MLA, ${T('hybrid')}, ${T('fp8')} training,
and the thousand-GPU plumbing.</p>
</div>

${callout('tip', 'How to read this guide', `Part I takes a trained model apart, one piece at a time, and runs each piece live. Part II shows how the
parameters got their values (gradients and pretraining). Part III turns a text-continuer into an assistant. Part IV covers serving and the current frontier.
Each chapter ends with links for going deeper: Karpathy, 3Blue1Brown, papers and books.`)}

<h2>Running it</h2>
<div class="prose">
${s.public ? `<p><b>You are reading the hosted copy.</b> The model is already trained, and every chapter runs it live on a small shared server.
Training your own runs is turned off here. To train, download the code${s.source_url ? ` (<a href="${s.source_url}" target="_blank" rel="noopener">repository</a>)` : ''} and run it on your own computer as described below.</p>` : ''}
<p>Everything runs locally: a Python server (<code>llm/server.py</code>, PyTorch + FastAPI) and this web page. If the sidebar says <b>No model yet</b>,
open the <a href="#/lab">Training Lab</a> and press Train. The full pipeline takes about 5–6 minutes on an M-series Mac.
You can also run it from a terminal:</p>
<pre><code>python -m llm.pipeline        # data → tokenizer → pretrain → SFT → GRPO
python -m llm.server          # http://localhost:8000</code></pre>
<p>The code is meant to be read alongside the guide. Each file is short and heavily commented:</p>
<table class="t">
<tr><th>file</th><th>what it holds</th></tr>
<tr><td><code>llm/data.py</code></td><td>the TinyWorld generator, chat data, and the arithmetic verifier used as the RL reward</td></tr>
<tr><td><code>llm/tokenizer.py</code></td><td>byte-level BPE: training, encoding, decoding</td></tr>
<tr><td><code>llm/model.py</code></td><td>the transformer (about 200 lines), with tracing hooks for every intermediate tensor</td></tr>
<tr><td><code>llm/optim.py</code></td><td>Muon, AdamW groups, and the WSD learning-rate schedule</td></tr>
<tr><td><code>llm/infer.py</code></td><td>KV-cache generation and the temperature / top-k / top-p / min-p filters</td></tr>
<tr><td><code>llm/pipeline.py</code></td><td>pretraining, SFT and GRPO loops; checkpoints and metrics</td></tr>
<tr><td><code>llm/server.py</code></td><td>the local ${T('api')} this page calls</td></tr>
</table>

<h2>Prerequisites</h2>
<p>You should be comfortable with Python and with vectors, matrices and derivatives. You don't need prior ${T('ml')} experience:
the <a href="#/loss">gradient descent chapter</a> builds ${T('backprop')} from scratch.
If linear algebra is rusty, 3Blue1Brown's <i>Essence of Linear Algebra</i> is the best refresher there is.</p>
</div>

${deeper([
  ['Neural Networks: Zero to Hero', 'https://karpathy.ai/zero-to-hero.html', 'Karpathy. The video course this guide complements; code-first'],
  ['nanochat', 'https://github.com/karpathy/nanochat', 'Karpathy (2025–26). A full ChatGPT-style pipeline (tokenizer → pretrain → SFT → RL → chat in a command-line interface) that reaches GPT-2-grade capability for about 50 USD (~2 hours on 8×H100 GPUs); our pipeline mirrors its stages'],
  ['3Blue1Brown: Neural networks & transformers', 'https://www.3blue1brown.com/topics/neural-networks', 'the best visual intuition for the math'],
  ['Essence of Linear Algebra', 'https://www.3blue1brown.com/topics/linear-algebra', '3Blue1Brown. Prerequisite refresher'],
  ['Stanford CS336: Language Modeling from Scratch', 'https://cs336.stanford.edu/', 'a university course going much deeper into systems and scaling'],
], 'Companions')}
`;
    root.querySelectorAll('[data-go]').forEach(el => el.onclick = (e) => { if (e.target.closest('a')) return; location.hash = `#/${el.dataset.go}`; });
    const hero = root.querySelector('#hero');
    if (!hasModel()) { hero.innerHTML = ''; hero.style.height = 'auto'; guardModel(hero); return; }
    try {
      const tr = await post('/api/trace', { text: 'One day, Mia went to the park.', ckpt: s.checkpoints.find(c => c.stage === 'pretrain' && c.step >= 2000)?.id || null, chat: false, neurons: false });
      const v = stack3d(hero, tr, { autoRotate: true, showLens: false });
      setTimeout(() => v.play(), 300);
    } catch (e) { hero.append(h(`<div class="err">${e.message}</div>`)); }
  },
};
