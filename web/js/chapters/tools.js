import { TOOLS, TOOL } from '../tools.js';
import { PAGE } from '../pages.js';
import { html } from '../ui.js';
import { explainerPage } from '../explainer.js';

export const toolCard = (t) => `<a class="tool-card" href="#/tools/${t.slug}"><b>${t.title}</b><span>${t.desc}</span><small>${t.model ? 'runs the trained model' : 'runs in your browser'} · from “${PAGE[t.chapter].title}”</small></a>`;

export default {
  // arg is a tool's slug, or nothing for the list of tools
  async render(root, arg = '') {
    const t = TOOL[arg];
    if (!t) {
      root.innerHTML = html`
<div class="kicker">Workbench</div>
<h1>Tools</h1>
<p class="lede">The guide's calculators and playgrounds, each on its own page. Every one comes from a chapter, which explains the idea behind it.</p>
<div class="tool-grid">${TOOLS.map(toolCard).join('')}</div>
`;
      return;
    }
    const others = TOOLS.filter(o => o !== t && o.chapter === t.chapter).concat(TOOLS.filter(o => o !== t && o.chapter !== t.chapter)).slice(0, 4);
    await explainerPage(root, t, {
      kicker: `<a href="#/tools">Tools</a> · from the chapter “${PAGE[t.chapter].title}”`,
      more: ['More tools', `<div class="tool-grid">${others.map(toolCard).join('')}</div>`],
    });
  },
};
