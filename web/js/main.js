import { refreshStatus, state, get } from './api.js';
import { installTooltips, resetTerms, capitalizeTerms } from './glossary.js';
import { disposeAll, renderMath, esc, hydrateSource } from './ui.js';

// Chapter order = reading order. Each module exports { title, part, render(root, arg) }.
const CHAPTERS = [
  ['welcome', 'Start here'],
  ['tokens', 'Part I · The machine'],
  ['embeddings', 'Part I · The machine'],
  ['attention', 'Part I · The machine'],
  ['mlp', 'Part I · The machine'],
  ['forward', 'Part I · The machine'],
  ['sampling', 'Part I · The machine'],
  ['loss', 'Part II · Learning'],
  ['trainstep', 'Part II · Learning'],
  ['pretrain', 'Part II · Learning'],
  ['sft', 'Part III · Post-training'],
  ['preferences', 'Part III · Post-training'],
  ['rl', 'Part III · Post-training'],
  ['inference', 'Part IV · Serving & the frontier'],
  ['frontier', 'Part IV · Serving & the frontier'],
  ['lab', 'Workbench'],
  ['code', 'Workbench'],
  ['glossary', 'Workbench'],
  ['library', 'Workbench'],
];
const TITLES = {
  welcome: 'The map', tokens: 'Text → tokens', embeddings: 'Tokens → vectors', attention: 'Attention',
  mlp: 'MLPs & neurons', forward: 'Trace a forward pass (3D)', sampling: 'Logits, softmax & sampling',
  loss: 'Loss & gradient descent', trainstep: 'Trace one training step', pretrain: 'Pretraining: gibberish → fluency',
  sft: 'Supervised fine-tuning', preferences: 'Preferences: RLHF & DPO', rl: 'RL with verifiable rewards (GRPO)',
  inference: 'Inference & serving', frontier: 'The frontier (Dec 2026)', lab: 'Training Lab', code: 'Read the code', glossary: 'Glossary', library: 'Library & books',
};
const NUMBERED = CHAPTERS.filter(([, p]) => p.startsWith('Part') || p === 'Start here').map(([id]) => id);

// chapters the reader has opened, so the sidebar shows progress through the guide
const seen = new Set(JSON.parse(localStorage.getItem('atlas.seen') || '[]'));
function markSeen(id) {
  if (!NUMBERED.includes(id) || seen.has(id)) return;
  seen.add(id); localStorage.setItem('atlas.seen', JSON.stringify([...seen]));
}

function buildToc(active) {
  const toc = document.getElementById('toc');
  let part = null, out = '';
  for (const [id, p] of CHAPTERS) {
    if (p !== part) { out += `<div class="part">${p}</div>`; part = p; }
    const n = NUMBERED.indexOf(id);
    out += `<a href="#/${id}" class="${id === active ? 'active' : ''}"><span class="num">${n >= 0 ? String(n).padStart(2, '0') : '·'}</span><span>${TITLES[id]}</span>${seen.has(id) && id !== active ? '<span class="seen" title="visited">✓</span>' : ''}</a>`;
  }
  toc.innerHTML = out;
}

async function updateLabStatus() {
  const s = await refreshStatus();
  const el = document.getElementById('lab-status');
  if (s.error) { el.innerHTML = `<span class="dot"></span><b>Server offline</b><br>Start it with <code>python -m llm.server</code>`; return s; }
  const t = s.training || {};
  const cks = s.checkpoints || [];
  const runs = (s.runs || []).map(r => `<option ${r === state.run ? 'selected' : ''}>${esc(r)}</option>`).join('');
  el.innerHTML = `${t.running ? `<span class="dot run"></span><b>Training “${esc(t.run)}”…</b>` :
    cks.length ? `<span class="dot ok"></span><b>Model ready</b>` : `<span class="dot"></span><b>No model yet</b>`}
    <div style="margin-top:4px">${cks.length ? `${cks.length} checkpoints · ${(s.params || 0).toLocaleString()} params` : `<a href="#/lab">Train one in the Lab →</a>`}</div>
    ${(s.runs || []).length > 1 ? `<div style="margin-top:6px">run <select id="run-sel" style="padding:2px 6px;font-size:12px">${runs}</select></div>` : ''}`;
  el.querySelector('#run-sel')?.addEventListener('change', (e) => { import('./api.js').then(m => { m.setRun(e.target.value); route(); }); });
  return s;
}

let current = null, routeGen = 0;
async function route() {
  const gen = ++routeGen;  // a slow chapter that is still rendering must not touch the page after we navigate away
  const hash = location.hash.replace(/^#\/?/, '') || 'welcome';
  const [id, ...rest] = hash.split('/');
  const arg = rest.join('/') || undefined;
  const known = TITLES[id] ? id : 'welcome';
  disposeAll();
  document.getElementById('sidebar').classList.remove('open');
  buildToc(known);
  const root = document.getElementById('chapter');
  root.innerHTML = '';
  // instant, not smooth: a smooth reset would still be animating when a chapter wants to scroll to an anchor
  document.getElementById('main').scrollTo({ top: 0, behavior: 'instant' }); window.scrollTo(0, 0);
  await updateLabStatus();
  if (gen !== routeGen) return;
  resetTerms();
  const page = document.createElement('div');  // each render gets its own container; leaving the chapter detaches it
  root.append(page);
  let mod = null;
  try {
    mod = await import(`./chapters/${known}.js`);
    current = known;
    await mod.default.render(page, arg);
  } catch (e) {
    if (gen !== routeGen) return;
    console.error(e);
    page.innerHTML = `<div class="err">Failed to render chapter “${known}”: ${esc(e.message)}</div>`;
  }
  if (gen !== routeGen) return;
  // prev / next
  const i = CHAPTERS.findIndex(([c]) => c === known);
  const prev = CHAPTERS[i - 1], next = CHAPTERS[i + 1];
  const nav = document.createElement('div');
  nav.className = 'chapter-nav';
  nav.innerHTML = `${prev ? `<a href="#/${prev[0]}"><small>← previous</small>${TITLES[prev[0]]}</a>` : '<span></span>'}${next ? `<a href="#/${next[0]}" style="text-align:right"><small>next →</small>${TITLES[next[0]]}</a>` : ''}`;
  root.append(nav);
  capitalizeTerms(root);
  renderMath(root);
  hydrateSource(root);  // fills every src() placeholder with the real code from llm/
  markSeen(known);
  document.title = `${TITLES[known]} — Noise to Reason`;
  if (arg && mod?.default.focus) requestAnimationFrame(() => { if (gen === routeGen) mod.default.focus(page, arg); });
}

installTooltips();
document.getElementById('menu-btn').onclick = () => document.getElementById('sidebar').classList.toggle('open');
window.addEventListener('hashchange', route);
route();
setInterval(() => { if (state.status?.training?.running) updateLabStatus(); }, 4000);
