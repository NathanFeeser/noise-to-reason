import { TOOLS, TOOL } from '../tools.js';
import { PAGE } from '../pages.js';
import { html, esc, needModel, callout } from '../ui.js';
import { hasModel } from '../api.js';

const card = (t) => `<a class="tool-card" href="#/tools/${t.slug}"><b>${t.title}</b><span>${t.desc}</span><small>${t.model ? 'runs the trained model' : 'runs in your browser'} · from “${PAGE[t.chapter].title}”</small></a>`;

function hub(root) {
  root.innerHTML = html`
<div class="kicker">Workbench</div>
<h1>Tools</h1>
<p class="lede">The guide's calculators and playgrounds, each on its own page. Every one comes from a chapter, which explains the idea behind it.</p>
<div class="tool-grid">${TOOLS.map(card).join('')}</div>
`;
}

export default {
  // arg is a tool's slug, or nothing for the list of tools
  async render(root, arg = '') {
    const t = TOOL[arg];
    if (!t) return hub(root);
    const slots = Array.from({ length: t.slots }, (_, i) => `<div id="tool-${i}"></div>`).join('');
    const others = TOOLS.filter(o => o !== t && (o.chapter === t.chapter)).concat(TOOLS.filter(o => o !== t && o.chapter !== t.chapter)).slice(0, 4);
    root.innerHTML = html`
<div class="kicker"><a href="#/tools">Tools</a> · from the chapter “${PAGE[t.chapter].title}”</div>
<h1>${t.title}</h1>
<p class="lede">${t.lede}</p>
${slots}
<div class="prose">
${t.body()}
<h2>Common questions</h2>
<dl class="faq">${t.faq().map(([q, a]) => `<dt>${q}</dt><dd>${a}</dd>`).join('')}</dl>
</div>
${callout('tip', 'Go deeper', `This tool is one piece of the chapter <a href="#/${t.chapter}"><b>${PAGE[t.chapter].title}</b></a>, which builds the idea up step by step and shows it running inside a complete model.
New here? <a href="#/welcome">Start from the beginning</a>: the guide takes one small language model from random noise to reasoning.`)}
<h2>More tools</h2>
<div class="tool-grid">${others.map(card).join('')}</div>
`;
    const els = Array.from({ length: t.slots }, (_, i) => root.querySelector(`#tool-${i}`));
    if (t.model && !hasModel()) { els[0].append(needModel()); return; }
    try { await t.mount(...els); }
    catch (e) { console.error(e); els[0].insertAdjacentHTML('beforeend', `<div class="err">${esc(e.message)}</div>`); }
  },
};
