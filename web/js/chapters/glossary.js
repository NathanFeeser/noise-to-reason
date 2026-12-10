import { GLOSSARY } from '../glossary.js';
import { h, esc } from '../ui.js';

export default {
  async render(root, focus) {
    const entries = Object.entries(GLOSSARY).sort((a, b) => a[1].short.toLowerCase().localeCompare(b[1].short.toLowerCase()));
    root.innerHTML = `<div class="kicker">Workbench</div><h1>Glossary</h1>
<p class="lede">Every acronym and term used in this guide. Underlined terms anywhere in the text link here. ${entries.length} entries.</p>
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
        list.append(h(`<div class="glossary-entry" id="g-${k}"><h3>${esc(g.short)}${showFull ? `<small>${esc(g.full)}</small>` : ''}</h3>
          <p>${esc(g.def)}</p>${g.link ? `<p><a href="${g.link}" target="_blank" rel="noopener">Learn more →</a></p>` : ''}</div>`));
      }
    }
    draw();
    root.querySelector('#gq').addEventListener('input', (e) => draw(e.target.value));
  },
  // called by the router once the page (including math and the prev/next bar) is in place
  focus(root, focus) {
    const el = focus && root.querySelector(`#g-${CSS.escape(focus)}`);
    if (!el) return;
    el.scrollIntoView({ block: 'start', behavior: 'instant' });
    el.classList.remove('flash'); void el.offsetWidth; el.classList.add('flash');
  },
};
