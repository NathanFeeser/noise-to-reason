import { T } from '../glossary.js';
import { html } from '../ui.js';
import { PAGES } from '../pages.js';
import { card } from '../explainer.js';

// A way in for someone who searched for "learn LLMs" or "LLM course": what this guide is, how long it takes,
// how to read it, and how it compares with the well-known alternatives (described as the Library page does).
const row = (id, why) => { const p = PAGES.find(x => x.id === id); return `<tr><td><a href="#/${id}"><b>${p.title}</b></a></td><td>${why}</td></tr>`; };

export default {
  async render(root) {
    root.innerHTML = html`
<div class="kicker">Explore</div>
<h1>Learn how LLMs work</h1>
<p class="lede">A free, visual course on how modern language models are built. You follow <b>one small model</b> from random numbers to an assistant that reasons, and every picture, formula and line of code on the way is live.</p>

<div class="prose">
<h2>What you get</h2>
<ul>
<li><b>14 chapters</b> in four parts: the machine, how it learns, how it becomes an assistant, and how it is served.</li>
<li><b>A real model</b> behind every page: about 800,000 ${T('param', 'parameters')}, built like a 2026 model, trained in minutes.</li>
<li><b>Formulas you can read:</b> each comes with a plain-language reading, a key to its symbols and the code that computes it.</li>
<li><b>The code, in place:</b> about 1,300 lines of Python for the model and all of its training, shown where it is explained.</li>
<li><b>No sign-up, no cost.</b> It is open source, and you can run it on your own laptop.</li>
</ul>
<p><b>Time:</b> about two to three hours to read straight through, longer if you play with everything.</p>
<p><b>You need:</b> some Python, and a rough memory of vectors, matrices and derivatives. No machine-learning background.</p>

<h2>Three ways through</h2>
<h3>The full course, in order</h3>
<p>The chapters build on each other, so this is the recommended route. <a href="#/welcome"><b>Start at the map →</b></a></p>
<h3>The one-hour version</h3>
<table class="t">
<tr><th>chapter</th><th>why this one</th></tr>
${row('tokens', 'What the model actually reads. Short, and it explains several famous quirks.')}
${row('attention', 'The one idea that defines a transformer.')}
${row('forward', 'All the parts running together, in 3-D.')}
${row('pretrain', 'Watch a model go from noise to fluent text.')}
${row('rl', 'How reasoning is trained, and how it goes wrong.')}
</table>
<h3>By question</h3>
<table class="t">
<tr><th>if you want to know…</th><th>go to</th></tr>
<tr><td>what happens inside the model when it answers</td><td>Part I: <a href="#/tokens">tokens</a> → <a href="#/embeddings">vectors</a> → <a href="#/attention">attention</a> → <a href="#/mlp">MLPs</a> → <a href="#/forward">the forward pass</a> → <a href="#/sampling">sampling</a></td></tr>
<tr><td>how training works at all</td><td><a href="#/loss">Loss & gradient descent</a>, then <a href="#/trainstep">one training step</a></td></tr>
<tr><td>how a text-predictor becomes an assistant</td><td><a href="#/sft">Fine-tuning</a>, <a href="#/preferences">preferences</a>, <a href="#/rl">RL</a></td></tr>
<tr><td>why long contexts are expensive</td><td><a href="#/inference">Inference & serving</a></td></tr>
<tr><td>what today's largest models do differently</td><td><a href="#/frontier">The frontier</a></td></tr>
</table>

<h2>How it compares with other ways to learn</h2>
<p>These are all excellent, and they complement each other. The honest differences:</p>
<table class="t">
<tr><th>resource</th><th>what it is</th><th>choose it when</th></tr>
<tr><td><b>This guide</b></td><td>Interactive pages around one small model that goes through pretraining, fine-tuning and reinforcement learning. Current to late 2026.</td><td>you want to <i>see</i> each idea working and read the code beside it, in a few hours</td></tr>
<tr><td><a href="https://karpathy.ai/zero-to-hero.html" target="_blank" rel="noopener">Neural Networks: Zero to Hero</a></td><td>Karpathy's video course: micrograd → makemore → GPT → tokenizer, written in code as you watch.</td><td>you want to type every line yourself, starting from an empty file</td></tr>
<tr><td><a href="https://www.3blue1brown.com/topics/neural-networks" target="_blank" rel="noopener">3Blue1Brown: Neural networks</a></td><td>Animated videos, including transformers and attention.</td><td>you want the best visual intuition for the math</td></tr>
<tr><td><a href="https://github.com/rasbt/LLMs-from-scratch" target="_blank" rel="noopener">Build a Large Language Model (From Scratch)</a></td><td>Sebastian Raschka's book: a GPT in PyTorch, pretraining and fine-tuning.</td><td>you want a book-length, code-first treatment</td></tr>
<tr><td><a href="https://cs336.stanford.edu/" target="_blank" rel="noopener">Stanford CS336</a></td><td>A university course: build the tokenizer, model, data pipeline and more from scratch, with lectures online.</td><td>you want depth on systems and scaling, and have weeks</td></tr>
<tr><td><a href="https://github.com/karpathy/nanochat" target="_blank" rel="noopener">nanochat</a></td><td>Karpathy's full ChatGPT-style pipeline in code, reaching GPT-2-grade capability on eight GPUs.</td><td>you want to train something real after understanding the small version</td></tr>
</table>
<p><b>What this guide is not.</b> It does not make you write the code yourself, and its model is far too small to be useful as an assistant. If you learn best by typing, pair it with Zero to Hero.</p>

<h2>Prefer to start with something concrete?</h2>
</div>
<div class="tool-grid">
${card('#/learn/how-llms-work', 'How do LLMs work, under the hood?', 'The whole story on one page, with a live 3-D forward pass.', 'question')}
${card('#/tools/tokenizer-playground', 'Tokenizer playground', 'Type anything and see what a model actually reads.', 'tool')}
${card('#/glossary/reward-hacking', 'Reward hacking, measured', 'A small model that learned to cheat in 200 training steps.', 'glossary')}
${card('#/learn/build-an-llm-from-scratch', 'How to build an LLM from scratch', 'The five pieces, each as short, real Python.', 'question')}
</div>
<p class="lead-in">Also here: the <a href="#/library">full reading list</a> of courses, books, code and papers, and the <a href="#/glossary">glossary</a>.</p>
`;
  },
};
