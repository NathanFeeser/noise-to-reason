import { T } from '../glossary.js';
import { html, h, callout, deeper, codeRef, widget, tokenChips, slider, esc, vis, tokColor } from '../ui.js';
import { post, get, hasModel } from '../api.js';

export default {
  async render(root) {
    root.innerHTML = html`
<div class="kicker">Chapter 1 · Part I</div>
<h1>Text → tokens</h1>
<p class="lede">A neural network can only do arithmetic on numbers. Step zero is turning text into a sequence of integers,
and the way you do it quietly shapes everything the model can and can't do.</p>
<div class="prose">
<h2>Characters, words, or something in between?</h2>
<p>A ${T('tokenizer')} splits text into ${T('token', 'tokens')} and maps each to an integer ID from a fixed ${T('vocab')}.
There are three obvious designs:</p>
<ul>
<li><b>Characters (or bytes).</b> Tiny vocabulary (256 bytes covers any text), but sequences are long. A model with a fixed ${T('context')} sees less text, and ${T('attention')} cost grows with length.</li>
<li><b>Whole words.</b> Short sequences, but the vocabulary explodes. A word never seen in training ("Zoeville") becomes an unknown token.</li>
<li><b>Subwords.</b> Common words get one token, rare words are spelled from pieces. This is what every modern ${T('llm')} uses, built with ${T('bpe')}.</li>
</ul>
<h2>Byte-pair encoding, the algorithm</h2>
<p>BPE is learned from data, before the model is trained:</p>
<ol class="flow-steps">
<li>Pre-split text with a regular expression into chunks: words, single digits and punctuation runs, each optionally with its leading space. Merges never cross chunk boundaries.</li>
<li>Write every chunk as raw ${T('utf8')} bytes: 256 starting tokens, so <i>any</i> string is encodable.</li>
<li>Count every adjacent pair of tokens across the corpus. Merge the most frequent pair into a new token, and record the merge.</li>
<li>Repeat until the vocabulary reaches its target size (ours: 256 bytes + 256 merges + 4 special tokens = 516).</li>
</ol>
<p>To encode new text, replay the recorded merges in order. Decoding just concatenates each token's bytes.</p>
</div>
<div id="w-live"></div>
<div id="w-steps"></div>
<div id="w-merges"></div>
<div class="prose">
<h2>Design choices that matter</h2>
<h3>Numbers are split into single digits</h3>
<p>Our pre-split regex sends every digit to its own chunk, so "<code>47</code>" is always two tokens, one per digit. (After a space, the first digit
carries the space: " 47" is <code>·4</code>, <code>7</code>, and <code>·4</code> is a different token from <code>4</code>.) If BPE were allowed to merge digits freely,
"47" might be one token and "48" two, and the model would have to learn arithmetic separately for every arbitrary chunking.
Llama 3 and DeepSeek-V3 cap digit groups at 3; Qwen and Gemma split numbers into single digits.
Try typing <code>12345 + 678</code> above to see.</p>
<h3>Special tokens</h3>
<p>We reserve <code>&lt;|bos|&gt;</code> (beginning of sequence) plus <code>&lt;|user|&gt;</code>, <code>&lt;|assistant|&gt;</code>, <code>&lt;|end|&gt;</code>
for the ${T('chat_template')} used in <a href="#/sft">fine-tuning</a>. BPE merges never produce them. But a tokenizer that parses the literal string
<code>&lt;|end|&gt;</code> into the special token would let a user fake a turn marker just by typing it. So real systems encode user text with special-token parsing
switched off. Our server does the same: the live tokenizer above shows special tokens (so you can see them), but text you send to the chat model is always
encoded as plain characters.</p>
<h3>Tokenization explains many LLM quirks</h3>
<ul>
<li><b>"How many r's in strawberry?"</b> The model sees something like <code>str</code>·<code>aw</code>·<code>berry</code>, not letters. Counting letters means recalling how each token is spelled.</li>
<li><b>Non-English text costs more.</b> A tokenizer trained mostly on English gives other languages, and code, fewer merges. Those texts use more tokens, so they cost more and fit less into the context.</li>
<li><b>Leading spaces matter.</b> <code>·the</code> and <code>the</code> are different tokens with different embeddings.</li>
</ul>
</div>
${callout('modern', 'In production · 2026', `Frontier tokenizers are still BPE-based (byte-level, or SentencePiece BPE with byte fallback as in Gemma), with roughly 100k–260k tokens: OpenAI's <code>o200k</code> family (GPT-4o, gpt-oss), Llama 3's 128k, Qwen3's ~151k (Qwen3.5: ~248k), Gemma's 262k.
Bigger vocabularies compress text better (fewer tokens per word), at the cost of a larger ${T('embedding')} table. The tokenizer is frozen before pretraining
and essentially never changed afterwards. That is why tokenizer design gets a lot of up-front scrutiny.`)}
${codeRef('llm/tokenizer.py: BPETokenizer.train(), encode(), encode_steps()')}
${deeper([
  ["Let's build the GPT Tokenizer (video)", 'https://www.youtube.com/watch?v=zduSFxRajkE', 'Karpathy. Two hours that demystify everything above'],
  ['minbpe', 'https://github.com/karpathy/minbpe', 'minimal, readable BPE in Python. Our tokenizer.py follows the same structure'],
  ['Neural Machine Translation of Rare Words with Subword Units', 'https://arxiv.org/abs/1508.07909', 'Sennrich et al. 2016, the paper that brought BPE to natural language processing'],
  ['tiktoken', 'https://github.com/openai/tiktoken', "OpenAI's fast BPE library. Try o200k_base on your own text"],
  ['Tokenizer playground', 'https://tiktokenizer.vercel.app/', 'compare how different production tokenizers split the same text'],
])}
`;
    if (!hasModel()) return;
    // ---------------------------------------------------------------- live tokenizer
    const w1 = widget('Live tokenizer', 'Type anything. Each colored chip is one token; the small number is its ID. · marks a space.');
    root.querySelector('#w-live').append(w1.el);
    const ta = h(`<textarea rows="3">One day, Mia went to the park. A cow says moo. 38 + 47 = 85.</textarea>`);
    const out = h(`<div style="margin-top:12px"></div>`), stats = h(`<div class="row" style="margin-top:10px;font-size:13px;color:var(--muted)"></div>`);
    w1.body.append(ta, out, stats);
    let t0;
    const run = async () => {
      const r = await post('/api/tokenize', { text: ta.value });
      out.innerHTML = ''; out.append(tokenChips(r.tokens, { sub: true }));
      stats.innerHTML = `<span><b style="color:var(--text)">${r.tokens.length}</b> tokens</span><span><b style="color:var(--text)">${r.n_chars}</b> characters</span><span><b style="color:var(--text)">${r.n_bytes}</b> bytes</span><span><b style="color:var(--text)">${(r.n_bytes / Math.max(1, r.tokens.length)).toFixed(2)}</b> bytes / token</span><span>vocabulary: ${r.vocab_size}</span>`;
    };
    ta.addEventListener('input', () => { clearTimeout(t0); t0 = setTimeout(run, 150); });
    run();

    // ---------------------------------------------------------------- BPE stepper
    const w2 = widget('Watch BPE encode a sentence', 'Start from raw bytes, then apply the learned merges in rank order. Drag the slider.');
    root.querySelector('#w-steps').append(w2.el);
    const inp = h(`<input type="text" value="Ella lost her yellow kite near the lake.">`);
    const view = h(`<div style="margin-top:14px"></div>`), info = h(`<div style="margin-top:10px;font-size:13.5px;color:var(--muted)"></div>`);
    let steps = null, vocab = {};
    const sl = slider({ label: 'merge step', min: 0, max: 1, value: 0, onInput: (v) => draw(v) });
    w2.body.append(h(`<div class="row"></div>`)); w2.body.firstChild.append(inp, sl);
    w2.body.append(view, info);
    const tokText = (id) => vocab[id] ?? String.fromCharCode(id);
    function draw(k) {
      const st = steps[k];
      view.innerHTML = '';
      const n = st.chunks.reduce((a, c) => a + c.length, 0);
      const row = h(`<div class="toks" style="gap:10px"></div>`);
      for (const ch of st.chunks) {
        const g = h(`<span style="display:inline-flex;gap:2px;padding:3px;border:1px dashed var(--line2);border-radius:7px"></span>`);
        for (const id of ch) {
          const isNew = st.merge && id === st.merge[2];
          g.append(h(`<span class="tok" style="background:${id < 256 ? '#2a3550' : tokColor(id)};color:${id < 256 ? '#cbd5e1' : '#0b0f17'};${isNew ? 'outline:2px solid #fff' : ''}">${vis(tokText(id))}</span>`));
        }
        row.append(g);
      }
      view.append(row);
      info.innerHTML = st.merge
        ? `Step ${k}: merge <code>${vis(tokText(st.merge[0]))}</code> + <code>${vis(tokText(st.merge[1]))}</code> → <code>${vis(tokText(st.merge[2]))}</code> (token ${st.merge[2]}). Now <b>${n}</b> tokens.`
        : `Step 0: raw UTF-8 bytes, <b>${n}</b> tokens. Dashed boxes are the regex pre-split chunks.`;
    }
    async function load() {
      const r = await post('/api/tokenize', { text: inp.value, steps: true });
      steps = r.steps; vocab = r.vocab;
      sl.querySelector('input').max = steps.length - 1;
      sl.set(0); draw(0);
    }
    inp.addEventListener('change', load);
    load();

    // ---------------------------------------------------------------- merges table
    const w3 = widget('The first merges our tokenizer learned', 'Rank = order learned = how frequent the pair was. The top merges are spaces + common letters, then whole words from the TinyWorld corpus.');
    root.querySelector('#w-merges').append(w3.el);
    const m = await get('/api/merges', { n: 96 });
    const grid = h(`<div style="display:grid;grid-template-columns:repeat(auto-fill,minmax(150px,1fr));gap:4px 14px;font-family:var(--mono);font-size:12.5px"></div>`);
    for (const x of m.merges) grid.append(h(`<div><span style="color:var(--faint)">${String(x.rank).padStart(3, ' ')}</span> ${vis(x.a)}+${vis(x.b)} → <b style="color:${tokColor(256 + x.rank)}">${vis(x.new)}</b></div>`));
    w3.body.append(grid);
  },
};
