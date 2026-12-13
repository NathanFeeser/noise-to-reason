import { h, esc, loadSource, codeBlock } from '../ui.js';

// What each file is for, in reading order.
const FILES = [
  ['model.py', 'The transformer itself: normalization, rotary positions, attention, the MLP, and the forward pass.', ['attention', 'mlp', 'forward']],
  ['tokenizer.py', 'Byte-pair encoding: learning the merges, then encoding and decoding text.', ['tokens']],
  ['data.py', 'The TinyWorld text generator, the chat examples, and the arithmetic checker used as the RL reward.', ['pretrain', 'sft', 'rl']],
  ['optim.py', 'The Muon optimizer, the optimizer split, and the learning-rate schedule.', ['loss']],
  ['pipeline.py', 'The three training loops (pretraining, fine-tuning, RL) plus checkpoints and metrics.', ['pretrain', 'sft', 'rl']],
  ['infer.py', 'Generation with a KV cache, and the temperature / top-k / top-p / min-p filters.', ['sampling', 'inference']],
  ['server.py', 'The small web API this page calls to run the model.', []],
  ['source.py', 'Finds the code shown on these pages: every function and class in llm/, with its line range.', []],
];
const CH = { tokens: 'Text → tokens', attention: 'Attention', mlp: 'MLPs & neurons', forward: 'Trace a forward pass', sampling: 'Logits, softmax & sampling',
  loss: 'Loss & gradient descent', pretrain: 'Pretraining', sft: 'Supervised fine-tuning', rl: 'RL with verifiable rewards', inference: 'Inference & serving' };

export default {
  // arg looks like "model.py" or "model.py:89-123"
  async render(root, arg = '') {
    const [name, range] = arg.split(':');
    const cur = FILES.find(f => f[0] === name) || FILES[0];
    const mark = range ? range.split('-').map(Number) : null;
    if (mark && mark.length === 1) mark.push(mark[0]);
    root.innerHTML = `<div class="kicker">Workbench</div><h1>Read the code</h1>
<p class="lede">The whole model and its training are about 1,300 lines of Python. This is the code the server is running right now, not a copy.</p>
<div class="code-tabs">${FILES.map(f => `<a href="#/code/${f[0]}" class="${f === cur ? 'on' : ''}">${f[0]}</a>`).join('')}</div>
<div id="code-view"><div class="loading">Loading the source</div></div>`;
    const view = root.querySelector('#code-view');
    let index;
    try { index = await loadSource(); }
    catch (e) { view.innerHTML = `<div class="err">Could not load the source: ${esc(e.message)}</div>`; return; }
    const path = `llm/${cur[0]}`, file = index.files[path];
    if (!file) { view.innerHTML = `<div class="err">${esc(path)} is not available.</div>`; return; }
    const total = file.text.split('\n').length;
    const outline = Object.entries(file.symbols).sort((a, b) => a[1][0] - b[1][0])
      .map(([sym, [a, b]]) => `<a href="#/code/${cur[0]}:${a}-${b}" class="${sym.includes('.') ? 'sub' : ''}" title="${esc(sym)} · lines ${a}–${b}">${esc(sym.split('.').pop())}</a>`).join('');
    const used = cur[2].map(c => `<a href="#/${c}">${CH[c]}</a>`).join(', ');
    view.innerHTML = `<p class="code-what"><b>${esc(path)}</b> · ${total} lines. ${cur[1]}${used ? ` Explained in: ${used}.` : ''}
      <a href="${index.repo}/blob/${index.branch}/${path}${mark ? `#L${mark[0]}-L${mark[1]}` : ''}" target="_blank" rel="noopener">View on GitHub ↗</a></p>
      <div class="code-layout"><nav class="code-outline">${outline}</nav><div class="code-full">${codeBlock(file, 1, total, mark)}</div></div>`;
  },
  focus(root, arg) {
    const line = (arg.split(':')[1] || '').split('-')[0];
    const el = line && root.querySelector(`[data-l="${CSS.escape(line)}"]`);
    if (el) el.scrollIntoView({ block: 'center', behavior: 'instant' });
  },
};
