import { GLOSSARY } from '../glossary.js';
import { TERMS, TERM } from '../terms.js';
import { TOOLS } from '../tools.js';
import { TERM_SLUG, TERM_TOOL, termPath } from '../term-slugs.js';
import { PAGE } from '../pages.js';
import { h, esc } from '../ui.js';
import { explainerPage } from '../explainer.js';
import { toolCard } from './tools.js';

const KEY_OF = Object.fromEntries(Object.entries(TERM_SLUG).map(([k, s]) => [s, k]));
const termCard = (t) => `<a class="tool-card" href="#/${termPath(t.key)}"><b>${t.title}</b><span>${esc(GLOSSARY[t.key].def)}</span><small>glossary · from “${PAGE[t.chapter].title}”</small></a>`;

async function termPage(root, t) {
  const related = t.related.map(k => TERM[k]).filter(Boolean);
  const tools = TOOLS.filter(o => o.chapter === t.chapter).slice(0, 2);
  await explainerPage(root, t, {
    kicker: `<a href="#/glossary">Glossary</a> · from the chapter “${PAGE[t.chapter].title}”`,
    more: ['Related', `<div class="tool-grid">${related.map(termCard).join('')}${tools.map(toolCard).join('')}</div>`],
  });
}

export default {
  // arg: a term page's slug ("kv-cache"), a term's key to scroll to ("kv_cache"), or nothing
  async render(root, arg = '') {
    if (TERM_SLUG[arg] && TERM_SLUG[arg] !== arg) { history.replaceState(null, '', `/glossary/${TERM_SLUG[arg]}`); arg = TERM_SLUG[arg]; }  // old address of a term that now has a page
    if (KEY_OF[arg]) return termPage(root, TERM[KEY_OF[arg]]);
    const entries = Object.entries(GLOSSARY).sort((a, b) => a[1].short.toLowerCase().localeCompare(b[1].short.toLowerCase()));
    root.innerHTML = `<div class="kicker">Workbench</div><h1>Glossary</h1>
<p class="lede">Every acronym and term used in this guide. Underlined terms anywhere in the text link here. ${entries.length} entries; ${TERMS.length} have a full page with a live demo.</p>
<input type="text" id="gq" placeholder="Filter… (e.g. KV, reward, attention)" style="width:100%;max-width:480px">
<div id="gl"></div>`;
    const list = root.querySelector('#gl');
    function draw(q = '') {
      list.innerHTML = '';
      let letter = '';
      for (const [k, g] of entries) {
        const hay = `${g.short} ${g.full} ${g.def}`.toLowerCase();
        if (q && !hay.includes(q.toLowerCase())) continue;
        const L = g.short[0].toUpperCase();
        if (L !== letter) { letter = L; list.append(h(`<div class="letter">${esc(L)}</div>`)); }
        const showFull = g.full && g.full.toLowerCase() !== g.short.toLowerCase();
        const more = TERM_SLUG[k] ? `<a href="/${termPath(k)}"><b>Full page with a live demo →</b></a>` : TERM_TOOL[k] ? `<a href="/${termPath(k)}"><b>Explained on its tool page →</b></a>` : '';
        list.append(h(`<div class="glossary-entry" id="g-${k}"><h3>${esc(g.short)}${showFull ? `<small>${esc(g.full)}</small>` : ''}</h3>
          <p>${esc(g.def)}</p>${more || g.link ? `<p>${more}${more && g.link ? ' · ' : ''}${g.link ? `<a href="${g.link}" target="_blank" rel="noopener">Learn more ↗</a>` : ''}</p>` : ''}</div>`));
      }
    }
    draw();
    root.querySelector('#gq').addEventListener('input', (e) => draw(e.target.value));
  },
  // called by the router once the page (including math and the prev/next bar) is in place
  focus(root, focus) {
    if (KEY_OF[focus] || TERM_SLUG[focus]) return;
    const el = focus && root.querySelector(`#g-${CSS.escape(focus)}`);
    if (!el) return;
    el.scrollIntoView({ block: 'start', behavior: 'instant' });
    el.classList.remove('flash'); void el.offsetWidth; el.classList.add('flash');
  },
};
