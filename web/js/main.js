import { refreshStatus, state } from './api.js';
import { installTooltips, resetTerms, capitalizeTerms } from './glossary.js';
import { disposeAll, renderMath, esc, hydrateSource } from './ui.js';
import { PAGES, PAGE, SITE, toPath, subPage } from './pages.js';
import { TOOLS } from './tools.js';
import { navigate, onRoute } from './router.js';

// Page order = reading order (web/js/pages.js). Each chapter module exports { render(root, arg), focus? }.
const NUMBERED = PAGES.filter(p => p.part.startsWith('Part') || p.part === 'Start here').map(p => p.id);

// chapters the reader has opened, so the sidebar shows progress through the guide
const seen = new Set(JSON.parse(localStorage.getItem('atlas.seen') || '[]'));
function markSeen(id) {
  if (!NUMBERED.includes(id) || seen.has(id)) return;
  seen.add(id); localStorage.setItem('atlas.seen', JSON.stringify([...seen]));
}

function buildToc(active) {
  const toc = document.getElementById('toc');
  let part = null, out = '';
  for (const { id, part: p, title } of PAGES) {
    if (p !== part) { out += `<div class="part">${p}</div>`; part = p; }
    const n = NUMBERED.indexOf(id);
    out += `<a href="${toPath(id)}" class="${id === active ? 'active' : ''}"><span class="num">${n >= 0 ? String(n).padStart(2, '0') : '·'}</span><span>${title}</span>${seen.has(id) && id !== active ? '<span class="seen" title="visited">✓</span>' : ''}</a>`;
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
    <div style="margin-top:4px">${cks.length ? `${cks.length} checkpoints · ${(s.params || 0).toLocaleString()} params` : `<a href="/lab">Train one in the Lab →</a>`}</div>
    ${(s.runs || []).length > 1 ? `<div style="margin-top:6px">run <select id="run-sel" style="padding:2px 6px;font-size:12px">${runs}</select></div>` : ''}`;
  el.querySelector('#run-sel')?.addEventListener('change', (e) => { import('./api.js').then(m => { m.setRun(e.target.value); route(); }); });
  return s;
}

/** The address bar → [page id, the rest]: "/glossary/kv_cache" → ['glossary', 'kv_cache'], "/" → ['welcome']. */
function whereAmI() {
  let path = location.pathname;
  try { path = decodeURIComponent(path); } catch {}
  const [id, ...rest] = path.replace(/^\/+|\/+$/g, '').split('/');
  return [PAGE[id] ? id : 'welcome', rest.join('/') || undefined];
}

/** Chapter text is written with short "#/attention" links; give them their real address. */
function realLinks(root) {
  for (const a of root.querySelectorAll('a[href^="#/"]')) a.setAttribute('href', toPath(a.getAttribute('href')));
}

function setHead(id, arg) {
  const sub = subPage(id, arg), p = sub || PAGE[id];
  document.title = id === 'welcome' ? `${SITE.name}: ${p.seo}` : `${p.seo} | ${SITE.name}`;
  document.querySelector('meta[name="description"]')?.setAttribute('content', p.desc);
  document.querySelector('link[rel="canonical"]')?.setAttribute('href', SITE.url + toPath(sub ? `${id}/${sub.slug}` : id));
}

/** A chapter whose widgets also exist as standalone tools says so, just above its recap. */
function toolLinks(root, id) {
  const mine = TOOLS.filter(t => t.chapter === id);
  const at = root.querySelector('.recap');
  if (!mine.length || !at) return;
  at.insertAdjacentHTML('beforebegin', `<p class="tools-from"><span class="box-label">Standalone tools from this chapter</span>${mine.map(t => `<a href="${toPath('tools/' + t.slug)}">${t.title}</a>`).join(' · ')}</p>`);
}

let routeGen = 0;
async function route() {
  const gen = ++routeGen;  // a slow chapter that is still rendering must not touch the page after we navigate away
  const [known, arg] = whereAmI();
  disposeAll();
  document.getElementById('sidebar').classList.remove('open');
  buildToc(known);
  setHead(known, arg);
  const root = document.getElementById('chapter');
  root.innerHTML = '';  // this also removes the pre-rendered text the server sent for crawlers and first paint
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
    await mod.default.render(page, arg);
  } catch (e) {
    if (gen !== routeGen) return;
    console.error(e);
    page.innerHTML = `<div class="err">Failed to render chapter “${known}”: ${esc(e.message)}</div>`;
  }
  if (gen !== routeGen) return;
  // prev / next
  const i = PAGES.findIndex(p => p.id === known);
  const prev = PAGES[i - 1], next = PAGES[i + 1];
  const nav = document.createElement('div');
  nav.className = 'chapter-nav';
  nav.innerHTML = `${prev ? `<a href="${toPath(prev.id)}"><small>← previous</small>${prev.title}</a>` : '<span></span>'}${next ? `<a href="${toPath(next.id)}" style="text-align:right"><small>next →</small>${next.title}</a>` : ''}`;
  root.append(nav);
  toolLinks(root, known);
  capitalizeTerms(root);
  realLinks(root);
  renderMath(root);
  hydrateSource(root).then(() => { if (gen === routeGen) realLinks(root); });  // fills every src() placeholder with the real code from llm/
  markSeen(known);
  if (arg && mod?.default.focus) requestAnimationFrame(() => { if (gen === routeGen) mod.default.focus(page, arg); });
}

// Old links looked like noisetoreason.com/#/attention. Send them to the real address.
if (location.hash.startsWith('#/')) history.replaceState(null, '', toPath(location.hash));

// A click on a link to another page of the guide swaps the chapter instead of reloading the site.
document.addEventListener('click', (e) => {
  if (e.defaultPrevented || e.button !== 0 || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return;
  const a = e.target.closest?.('a[href]');
  if (!a || a.target === '_blank' || a.hasAttribute('download')) return;
  const href = a.getAttribute('href');
  let path = null;
  if (href.startsWith('#/')) path = toPath(href);
  else if (href.startsWith('/') && !href.startsWith('//')) {
    const first = href.split(/[/?#]/)[1] || 'welcome';
    if (PAGE[first]) path = href;
  }
  if (path === null) return;
  e.preventDefault();
  navigate(path);
});

onRoute(route);
installTooltips();
document.getElementById('menu-btn').onclick = () => document.getElementById('sidebar').classList.toggle('open');
window.addEventListener('popstate', route);
route();
setInterval(() => { if (state.status?.training?.running) updateLabStatus(); }, 4000);
