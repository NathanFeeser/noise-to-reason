import { T } from '../glossary.js';
import { html, h, callout, deeper, codeRef, widget, lineChart, esc, vis, tokenChips, ckptTimeline } from '../ui.js';
import { get, post, hasModel, checkpoints, latest } from '../api.js';

export default {
  async render(root) {
    root.innerHTML = html`
<div class="kicker">Chapter 10 · Part III</div>
<h1>Supervised fine-tuning</h1>
<p class="lede">A ${T('base_model')} completes text. Ask it a question and it may answer, or write three more questions, or a story.
${T('sft')} is the first and simplest step toward an assistant: show it thousands of example conversations and train it to imitate the assistant's side.</p>
<div id="w-before"></div>
<div class="prose">
<h2>A chat is just a document with a format</h2>
<p>A conversation is serialized into one token sequence using a ${T('chat_template')}: special tokens that mark who is speaking. Ours:</p>
<pre><code>&lt;|bos|&gt;&lt;|user|&gt;What does a duck say?&lt;|assistant|&gt;A duck says quack.&lt;|end|&gt;</code></pre>
<p>At inference time we feed everything up to <code>&lt;|assistant|&gt;</code> and let the model write until it emits <code>&lt;|end|&gt;</code>.
Every production model has a template like this. (gpt-oss's "Harmony" format adds channels for hidden reasoning and tool calls.) Getting the template even slightly wrong at
inference time noticeably degrades a model.</p>
<h2>The loss: same as pretraining, but masked</h2>
<p>SFT uses the same next-token ${T('ce')}, with a ${T('loss_mask')} $m_t$ that is 1 only on the assistant's tokens. We don't want to teach the model to write the <i>user's</i> questions.</p>
<div class="mathbox">$$\mathcal{L}_{\text{SFT}} = -\frac{\sum_t m_t \log p_\theta(x_{t+1}\mid x_{\le t})}{\sum_t m_t}$$</div>
</div>
<div id="w-mask"></div>
<div class="prose">
<h2>Our SFT run</h2>
<p>We start from the final pretraining checkpoint and train for 600 steps with ${T('adamw')} (weight decay set to 0, so in practice plain Adam) on generated Q&A: animal facts, colors, opposites, two- and three-number sums,
story requests, reading-comprehension questions whose answer is only in the prompt, and a few greetings. Watch three skills appear:</p>
</div>
<div id="w-curves"></div>
<div id="w-evolve"></div>
<div id="w-chat"></div>
<div class="prose">
<h2>What SFT can and can't do</h2>
<p>SFT is <b>imitation</b>. It's very good at teaching <i>format</i> and <i>behavior</i> (answer briefly, use this template, refuse these things, call tools this way),
and at surfacing knowledge the base model already has. In real models the SFT data covers only a tiny fraction of the facts the model knows; nearly all of them come from pretraining, and SFT teaches the model to
state them when asked. (Our toy SFT set repeats the animal facts, so it can't show this cleanly. The reading-comprehension questions are a fairer test: their answer is only in the prompt.)</p>
<p>Its limits:</p>
<ul>
<li><b>It can only be as good as the demonstrations.</b> Imitating a mediocre answer teaches mediocrity.</li>
<li><b>It never sees its own mistakes.</b> In training, every next token is conditioned on a perfect prefix. At inference the model conditions on its own (possibly wrong) earlier tokens,
an "exposure bias" that ${T('rl')} addresses by training on the model's own samples.</li>
<li><b>It can't express "A is better than B"</b> without an exact target answer. That's what <a href="#/preferences">preference tuning</a> is for.</li>
</ul>
</div>
${callout('modern', 'In production · 2026', `Modern SFT sets range from tens of thousands to millions of conversations, increasingly <b>generated</b> by stronger models and filtered by verifiers, ${T('rm', 'reward models')}, or ${T('llm', 'LLM')} judges (language models prompted to grade answers).
They span chat, code, math, tool use and multi-turn agent transcripts. For reasoning models, SFT on long chain-of-thought traces (a form of ${T('distillation')}) is a common "cold start" before RL.
Small models are routinely distilled this way from a lab's flagship. Fine-tuning by outside developers often uses parameter-efficient methods like ${T('lora')}, which trains small low-rank matrices added to the frozen weights.`)}
${codeRef('llm/data.py: sft_example() · llm/pipeline.py: Run.sft_batches(), Run.sft()')}
${deeper([
  ['RLHF Book, ch. "Instruction Fine-Tuning"', 'https://rlhfbook.com/c/04-instruction-tuning', `Nathan Lambert's book on ${T('rlhf')} (free online; print edition 2026)`],
  ['Training language models to follow instructions (InstructGPT)', 'https://arxiv.org/abs/2203.02155', `Ouyang et al. 2022: SFT → reward model → ${T('ppo')}, the recipe behind ChatGPT`],
  ['LIMA: Less Is More for Alignment', 'https://arxiv.org/abs/2305.11206', '1,000 carefully curated examples go a long way'],
  ['Tülu 3', 'https://arxiv.org/abs/2411.15124', `AI2: a fully open post-training recipe (SFT → ${T('dpo')} → ${T('rlvr')})`],
  ['Build a Large Language Model (From Scratch), ch. 7', 'https://github.com/rasbt/LLMs-from-scratch', 'Raschka: instruction fine-tuning in code'],
  ['LoRA: Low-Rank Adaptation', 'https://arxiv.org/abs/2106.09685', 'Hu et al. 2021'],
])}
`;
    if (!hasModel()) return;
    const sftCks = checkpoints('sft');
    if (!sftCks.length) { root.querySelector('#w-before').append(h(`<div class="empty">No SFT checkpoints yet. Run the SFT stage in the <a href="#/lab">Training Lab</a>.</div>`)); return; }
    // before / after
    const wb = widget('Same question, two models', 'Left: the pretrained base model, fed the chat template it has never seen. Right: after SFT.');
    root.querySelector('#w-before').append(wb.el);
    const qs = ['What does a duck say?', 'What is the opposite of fast?', 'Hi!', 'Zoe has a pink kite. What color is the kite?'];
    const grid = h(`<div class="grid2"></div>`);
    wb.body.append(grid);
    const base = latest('pretrain'), sft = latest('sft');
    const L = h(`<div><div class="pill stage-pretrain">base model (pretrain)</div><div class="samples" style="margin-top:8px"></div></div>`);
    const R = h(`<div><div class="pill stage-sft">after SFT</div><div class="samples" style="margin-top:8px"></div></div>`);
    grid.append(L, R);
    for (const q of qs) {
      const [a, b] = await Promise.all([
        post('/api/generate', { prompt: q, ckpt: base, chat: true, temperature: 0, max_new: 30, record: false }),
        post('/api/generate', { prompt: q, ckpt: sft, chat: true, temperature: 0, max_new: 40, record: false }),
      ]);
      L.querySelector('.samples').append(h(`<div class="sample"><span class="p">${esc(q)} →</span> <span class="c">${esc(a.text)}</span></div>`));
      R.querySelector('.samples').append(h(`<div class="sample good"><span class="p">${esc(q)} →</span> <span class="c">${esc(b.text)}</span></div>`));
    }
    // mask
    const wm = widget('The loss mask, token by token', 'Each chip is an input position; the → label under it is the token it must predict. Bright positions count toward the loss: their targets are the assistant’s reply plus &lt;|end|&gt;. Faded positions are context only.');
    root.querySelector('#w-mask').append(wm.el);
    const ex = '<|bos|><|user|>What is 27 + 18 + 36?<|assistant|>27 + 18 + 36 = 45 + 36 = 81.<|end|>';
    const tk = (await post('/api/tokenize', { text: ex })).tokens;
    const ai = tk.findIndex(t => t.text === '<|assistant|>');
    const row = h(`<div class="toks" style="gap:4px"></div>`);
    tk.slice(0, -1).forEach((t, i) => {
      const on = i >= ai;
      row.append(h(`<span style="display:inline-flex;flex-direction:column;align-items:center;opacity:${on ? 1 : 0.35}">
        <span class="tok ${t.text.startsWith('<|') ? 'special' : ''}" style="${t.text.startsWith('<|') ? '' : `background:${on ? '#4ade80' : '#2a3550'};color:${on ? '#000' : '#cbd5e1'}`}">${vis(t.text)}</span>
        <span style="font-size:10px;color:var(--muted);font-family:var(--mono)">→${vis(tk[i + 1].text)}</span></span>`));
    });
    wm.body.append(row);
    // curves
    const hist = (await get('/api/history')).sft;
    if (hist) {
      const wc = widget('SFT training curves', 'Left: masked loss. Right: greedy accuracy (always taking the most likely token) on a fixed evaluation set, measured at each checkpoint. The fact questions also appear in the training data (there are only ~65 distinct ones), so that line measures recall; the sums are mostly unseen.');
      root.querySelector('#w-curves').append(wc.el);
      const g = h(`<div class="grid2"></div>`); wc.body.append(g);
      const a = h(`<div></div>`), b = h(`<div></div>`); g.append(a, b);
      a.append(lineChart({ height: 220, xlabel: 'SFT step', ylabel: 'loss', series: [{ x: hist.step, y: hist.loss, color: '#c9b8ff', width: 1.6 }], ymin: 0 }));
      b.append(lineChart({ height: 220, xlabel: 'SFT step', ylabel: 'accuracy', ymin: 0, ymax: 1, series: [
        { name: 'facts & colors', x: hist.eval_step, y: hist.facts, color: '#4ade80', dots: true },
        { name: 'a + b', x: hist.eval_step, y: hist.arith, color: '#5cc8ff', dots: true },
        { name: 'a + b + c', x: hist.eval_step, y: hist.arith3 || [], color: '#ff9f43', dots: true },
      ] }));
    }
    // evolution
    const we = widget('Answers through SFT', 'Greedy answers to fixed questions at every SFT checkpoint. Step 0 is the base model.');
    root.querySelector('#w-evolve').append(we.el);
    const prompts = sftCks[0].samples.map(s => s.prompt);
    const t = h(`<table class="t"><tr><th>question</th>${sftCks.map(c => `<th>step ${c.step}</th>`).join('')}</tr></table>`);
    prompts.forEach((p, i) => t.append(h(`<tr><td class="mono" style="color:var(--muted)">${esc(p)}</td>${sftCks.map(c => `<td class="mono" style="font-size:12.5px">${esc(c.samples[i].completion.slice(0, 90))}</td>`).join('')}</tr>`)));
    we.body.append(h(`<div style="overflow-x:auto"></div>`)); we.body.firstChild.append(t);
    // chat
    const wch = widget('Chat with it', 'Pick any SFT or RL checkpoint. It knows animals, colors, opposites, sums and short stories, and nothing else.');
    root.querySelector('#w-chat').append(wch.el);
    let ck = sft;
    const tl = ckptTimeline({ stages: ['sft', 'rl'], value: ck, onChange: (id) => { ck = id; } });
    const inp = h(`<input type="text" value="What does a lion eat?" style="flex:1">`), go = h(`<button class="primary">Send</button>`);
    const log = h(`<div class="samples" style="margin-top:12px"></div>`);
    const r = h(`<div class="row" style="margin-top:8px"></div>`); r.append(inp, go);
    wch.body.append(tl, r, log);
    const send = async () => {
      const g = await post('/api/generate', { prompt: inp.value, ckpt: ck, chat: true, temperature: 0.7, max_new: 80, record: false });
      log.prepend(h(`<div class="sample"><span class="p">you: ${esc(inp.value)}</span>\n<span class="c">model (${ck}): ${esc(g.text)}</span></div>`));
    };
    go.onclick = send; inp.addEventListener('keydown', e => { if (e.key === 'Enter') send(); });
  },
};
