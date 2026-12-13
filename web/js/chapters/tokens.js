import { T } from '../glossary.js';
import { html, h, callout, deeper, codeRef, widget, tokenChips, slider, esc, vis, tokColor, tldr, recap, aside, formula, src, roadmap } from '../ui.js';
import { post, get, hasModel } from '../api.js';

export default {
  async render(root) {
    root.innerHTML = html`
<div class="kicker">Chapter 1 · Part I</div>
<h1>Text → tokens</h1>
<p class="lede">A neural network can only do arithmetic on numbers. So the first step is to turn text into a list of integers.</p>
${roadmap('tokens')}
${tldr([
  `A ${T('tokenizer')} cuts text into pieces called ${T('token', 'tokens')} and gives each piece an integer ID.`,
  `Modern models use <b>subword</b> pieces, learned from data with ${T('bpe')}.`,
  `Ours has a ${T('vocab')} of 516 tokens. You can run it live below.`,
  `How text is split explains several odd things ${T('llm', 'LLMs')} do.`,
])}
<div class="prose">
<h2>What should one token be?</h2>
<p>There are three obvious choices.</p>
<table class="t">
<tr><th>one token is…</th><th>good</th><th>bad</th></tr>
<tr><td><b>a character</b> (or byte)</td><td>Tiny vocabulary: 256 bytes cover any text.</td><td>Sequences get long. The model has a fixed ${T('context')}, so it sees less text, and ${T('attention')} cost grows with length.</td></tr>
<tr><td><b>a whole word</b></td><td>Short sequences.</td><td>The vocabulary explodes, and a word never seen in training ("Zoeville") becomes an unknown token.</td></tr>
<tr><td><b>a subword</b></td><td>Common words get one token. Rare words are spelled from pieces.</td><td>You have to learn the pieces first.</td></tr>
</table>
<p>Every modern LLM uses subwords. The standard way to learn them is byte-pair encoding.</p>
</div>
<p class="lead-in"><b>See it first.</b> Type anything and watch it become tokens.</p>
<div id="w-live"></div>
<div class="prose">
<h2>How byte-pair encoding learns its pieces</h2>
<p>BPE runs once, on the training text, before the model exists. The idea: start from single bytes and keep gluing together the pair that appears most often.</p>
<ol class="flow-steps">
<li><b>Split into chunks.</b> A regular expression cuts the text into words, single digits and runs of punctuation, each with its leading space if it has one. Merges never cross a chunk boundary.</li>
<li><b>Start from bytes.</b> Write every chunk as raw ${T('utf8')} bytes. That gives 256 starting tokens, so <i>any</i> string can be encoded.</li>
<li><b>Merge the most frequent pair.</b> Count every pair of neighbouring tokens across the corpus. Turn the most frequent pair into one new token and record the merge.</li>
<li><b>Repeat</b> until the vocabulary is the size you want. Ours: 256 bytes + 256 merges + 4 special tokens = 516.</li>
</ol>
<p>To <b>encode</b> new text, replay the recorded merges in the order they were learned. To <b>decode</b>, join each token's bytes back together.</p>
</div>
${src('llm/tokenizer.py', 'BPETokenizer.train', { open: true, from: 'for m in range(n_merges)', to: 'seqs[w] = _merge', note: 'Step 3 and 4: the whole learning loop. <code>pairs</code> counts neighbours, <code>best</code> is the winner, <code>_merge</code> glues it everywhere.' })}
<p class="lead-in"><b>Watch it encode.</b> Drag the slider to apply the learned merges one at a time, then look at which merges were learned first.</p>
<div id="w-steps"></div>
<div id="w-merges"></div>
${src('llm/tokenizer.py', 'BPETokenizer._encode_chunk', { note: 'Encoding one chunk: keep applying the earliest-learned merge that fits.' })}
<div class="prose">
<h2>Two design choices worth knowing</h2>
<h3>Numbers are split into single digits</h3>
<p>Our chunking rule gives every digit its own chunk, so <code>47</code> is always two tokens.</p>
<p>Why? If BPE could merge digits freely, "47" might be one token and "48" two. The model would then have to learn arithmetic separately for every arbitrary split.</p>
<p>One detail: after a space, the first digit carries the space. So " 47" is <code>·4</code>, <code>7</code>, and <code>·4</code> is a different token from <code>4</code>. Type <code>12345 + 678</code> in the live tokenizer to see it.</p>
<h3>Special tokens</h3>
<p>We reserve four tokens that BPE merges can never produce: <code>&lt;|bos|&gt;</code> (beginning of sequence), plus <code>&lt;|user|&gt;</code>, <code>&lt;|assistant|&gt;</code> and <code>&lt;|end|&gt;</code>. The last three mark who is speaking in the ${T('chat_template')} used for <a href="#/sft">fine-tuning</a>.</p>
<p>There is a safety catch. If the tokenizer turned the typed text <code>&lt;|end|&gt;</code> into the real special token, a user could fake a turn marker just by typing it. So real systems encode user text with special-token parsing switched off, and our server does the same. (The live tokenizer above does show special tokens, so you can see them.)</p>
<h2>Tokenization explains some LLM quirks</h2>
<ul>
<li><b>"How many r's in strawberry?"</b> The model sees something like <code>str</code>·<code>aw</code>·<code>berry</code>, not letters. To count letters it has to recall how each token is spelled.</li>
<li><b>Non-English text costs more.</b> A tokenizer trained mostly on English has fewer merges for other languages and for code. Those texts need more tokens, so they cost more and less of them fits in the context.</li>
<li><b>Leading spaces matter.</b> <code>·the</code> and <code>the</code> are different tokens with different ${T('embedding', 'embeddings')}.</li>
</ul>
</div>
${aside('In production · 2026', 'What real tokenizers look like', `<p>Frontier tokenizers are still BPE-based: either byte-level, or SentencePiece BPE with byte fallback as in Gemma. They have roughly 100k–260k tokens: OpenAI's <code>o200k</code> family (GPT-4o, gpt-oss), Llama 3's 128k, Qwen3's ~151k (Qwen3.5: ~248k), Gemma's 262k.</p>
<p>A bigger vocabulary compresses text better (fewer tokens per word) but needs a larger embedding table.</p>
<p>Digit handling varies: Llama 3 and DeepSeek-V3 cap digit groups at 3, while Qwen and Gemma split numbers into single digits like we do.</p>
<p>The tokenizer is frozen before pretraining and essentially never changed afterwards. That is why its design gets so much scrutiny up front.</p>`)}
${recap([
  'Text becomes a list of integer token IDs before the model sees it.',
  'BPE learns subword tokens by repeatedly merging the most frequent neighbouring pair.',
  'Starting from bytes means any text can be encoded, even words never seen before.',
  'The model never sees letters, only tokens. Many quirks follow from that.',
], `an ID like 412 carries no meaning. <a href="#/embeddings">Tokens → vectors</a> shows how each ID becomes a list of numbers the model can work with.`)}
${src('llm/tokenizer.py', 'BPETokenizer.encode', { note: 'The full encoder, including the <code>allow_special</code> switch described above.' })}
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
    tokenizerWidget(root.querySelector('#w-live'));

    // ---------------------------------------------------------------- BPE stepper
    bpeStepsWidget(root.querySelector('#w-steps'));

    // ---------------------------------------------------------------- merges table
    await mergesWidget(root.querySelector('#w-merges'));
  },
};

export function tokenizerWidget(el, text = 'One day, Mia went to the park. A cow says moo. 38 + 47 = 85.') {
    const w1 = widget('Live tokenizer', 'Type anything. Each colored chip is one token; the small number is its ID. · marks a space.');
    el.append(w1.el);
    const ta = h(`<textarea rows="3">${esc(text)}</textarea>`);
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
}

export function bpeStepsWidget(el) {
    const w2 = widget('Watch BPE encode a sentence', 'Start from raw bytes, then apply the learned merges in rank order. Drag the slider.');
    el.append(w2.el);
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
}

export async function mergesWidget(el) {
    const w3 = widget('The first merges our tokenizer learned', 'Rank = order learned = how frequent the pair was. The top merges are spaces + common letters, then whole words from the TinyWorld corpus.');
    el.append(w3.el);
    const m = await get('/api/merges', { n: 96 });
    const grid = h(`<div style="display:grid;grid-template-columns:repeat(auto-fill,minmax(150px,1fr));gap:4px 14px;font-family:var(--mono);font-size:12.5px"></div>`);
    for (const x of m.merges) grid.append(h(`<div><span style="color:var(--faint)">${String(x.rank).padStart(3, ' ')}</span> ${vis(x.a)}+${vis(x.b)} → <b style="color:${tokColor(256 + x.rank)}">${vis(x.new)}</b></div>`));
    w3.body.append(grid);
}
