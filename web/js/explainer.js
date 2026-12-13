// One layout for every standalone explainer (tool pages and glossary term pages):
// the answer, something live, how it works, common questions, then the way into the guide.
import { PAGE } from './pages.js';
import { html, esc, needModel, callout } from './ui.js';
import { hasModel } from './api.js';

/** item: { title, lede, slots, mount, body, faq, chapter, model }.  opts: { kicker, more: [title, html] } */
export async function explainerPage(root, item, { kicker, more }) {
  const slots = Array.from({ length: item.slots }, (_, i) => `<div id="tool-${i}"></div>`).join('');
  root.innerHTML = html`
<div class="kicker">${kicker}</div>
<h1>${item.title}</h1>
<p class="lede">${item.lede}</p>
${slots}
<div class="prose">
${item.body()}
<h2>Common questions</h2>
<dl class="faq">${item.faq().map(([q, a]) => `<dt>${q}</dt><dd>${a}</dd>`).join('')}</dl>
</div>
${callout('tip', 'Go deeper', `This is one piece of the chapter <a href="#/${item.chapter}"><b>${PAGE[item.chapter].title}</b></a>, which builds the idea up step by step and shows it running inside a complete model.
New here? <a href="#/welcome">Start from the beginning</a>: the guide takes one small language model from random noise to reasoning.`)}
<h2>${more[0]}</h2>
${more[1]}
`;
  const els = Array.from({ length: item.slots }, (_, i) => root.querySelector(`#tool-${i}`));
  if (item.model && !hasModel()) { (els[0] || root.querySelector('.prose')).prepend(needModel()); return; }
  try { await item.mount(...els, root); }
  catch (e) { console.error(e); (els[0] || root).insertAdjacentHTML('beforeend', `<div class="err">${esc(e.message)}</div>`); }
}
