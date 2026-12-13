#!/usr/bin/env node
// Pre-render every page of the guide to plain HTML, so search engines (and people, before the JavaScript
// loads) get the real text at a real address.
//
//     node scripts/prerender.mjs            # writes web/prerender.json
//     node scripts/prerender.mjs --check    # exit 1 if web/prerender.json is out of date
//
// How: each chapter module builds its text as one template string and assigns it to root.innerHTML.
// We import the module in Node, hand it a fake root that captures that string, then finish it the way the
// browser would: KaTeX for the math, the real source code for every src() placeholder, real links.
// Widgets are left as empty boxes; the browser fills them in.
// The server (llm/server.py) reads web/prerender.json and wraps each page in web/index.html.
import { register, createRequire } from 'node:module';
import { execFileSync } from 'node:child_process';
import { readFileSync, writeFileSync, existsSync } from 'node:fs';
import { fileURLToPath, pathToFileURL } from 'node:url';
import path from 'node:path';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const WEB = path.join(ROOT, 'web');
const OUT = path.join(WEB, 'prerender.json');
const url = (p) => pathToFileURL(path.join(WEB, p)).href;

// The browser resolves "three" through the import map in index.html; give Node the same mapping.
register('data:text/javascript,' + encodeURIComponent(`
  export async function resolve(spec, ctx, next) {
    if (spec === 'three') return { url: ${JSON.stringify(url('vendor/three/three.module.js'))}, shortCircuit: true };
    if (spec.startsWith('three/addons/')) return { url: ${JSON.stringify(url('vendor/three/addons/'))} + spec.slice(13), shortCircuit: true };
    return next(spec, ctx);
  }`));

// just enough of a browser for the modules to load; nothing is drawn
globalThis.localStorage = { getItem: () => null, setItem() {} };
globalThis.window = globalThis;
globalThis.document = { compatMode: 'CSS1Compat', createElement: () => ({ style: {}, getContext: () => null }), querySelector: () => null, addEventListener() {} };

const katex = createRequire(import.meta.url)(path.join(WEB, 'vendor/katex/katex.min.js'));
const { PAGES, SITE, toPath } = await import(url('js/pages.js'));
const { GLOSSARY, resetTerms } = await import(url('js/glossary.js'));
const { TERM_SLUG, TERM_TOOL, termPath } = await import(url('js/term-slugs.js'));
const { state } = await import(url('js/api.js'));
const { resolveSource, codeBlock, esc } = await import(url('js/ui.js'));

// what the hosted site's /api/status would say, as far as the chapter text needs it
const manifest = JSON.parse(readFileSync(path.join(ROOT, 'runs/default/manifest.json'), 'utf8'));
state.status = { config: manifest.config, checkpoints: manifest.checkpoints, public: true, source_url: 'https://github.com/NathanFeeser/noise-to-reason' };

const sources = JSON.parse(execFileSync('python3', ['-m', 'llm.source'], { cwd: ROOT, maxBuffer: 1 << 26 }).toString());

const unesc = (s) => s.replace(/&lt;/g, '<').replace(/&gt;/g, '>').replace(/&quot;/g, '"').replace(/&#39;/g, "'").replace(/&amp;/g, '&');

function math(html) {
  const tex = (src, displayMode) => katex.renderToString(unesc(src), { displayMode, throwOnError: false });
  return html.replace(/\$\$([\s\S]+?)\$\$/g, (_, t) => tex(t, true)).replace(/\$([^$]+?)\$/g, (_, t) => tex(t, false));
}

function code(html) {
  return html.replace(/<div class="src-slot"([^>]*)>[\s\S]*?<\/div>/g, (_, attrs) => {
    const a = Object.fromEntries([...attrs.matchAll(/data-([a-z]+)="([^"]*)"/g)].map(m => [m[1], unesc(m[2])]));
    const { file, a: from, b: to } = resolveSource(sources, a.path, a.symbol, a.from, a.to);  // throws on a bad reference
    const gh = `${sources.repo}/blob/${sources.branch}/${a.path}#L${from}-L${to}`;
    return `<div class="src bare"><div class="src-head"><span class="src-file">${esc(a.path)}</span>${a.symbol ? `<b>${esc(a.symbol)}</b>` : ''}<span class="src-lines">lines ${from}–${to}</span>${a.note ? `<span class="src-note">${a.note}</span>` : ''}</div>${codeBlock(file, from, to)}<div class="src-foot"><a href="${gh}" rel="noopener">View on GitHub</a></div></div>`;
  });
}

const text = (h) => unesc(h.replace(/<[^>]+>/g, '')).replace(/\s+/g, ' ').trim();
const links = (html) => html.replace(/href="#\/([^"]*)"/g, (_, p) => `href="${toPath(p)}"`);

const STOP = Symbol('captured');
async function chapter(id, arg = '') {
  let captured = null;
  const root = { set innerHTML(v) { captured = v; throw STOP; }, querySelector: () => null, querySelectorAll: () => [], append() {} };
  resetTerms();
  const mod = await import(url(`js/chapters/${id}.js`));
  try { await mod.default.render(root, arg); } catch (e) { if (e !== STOP) throw e; }
  if (captured === null) throw new Error(`${id}: the chapter never set root.innerHTML`);
  return captured;
}

function glossaryPage() {
  const entries = Object.entries(GLOSSARY).sort((a, b) => a[1].short.toLowerCase().localeCompare(b[1].short.toLowerCase()));
  return `<div class="kicker">Workbench</div><h1>Glossary</h1>
<p class="lede">Every acronym and term used in this guide. ${entries.length} entries.</p>
${entries.map(([k, g]) => `<div class="glossary-entry" id="g-${k}"><h3>${esc(g.short)}${g.full && g.full.toLowerCase() !== g.short.toLowerCase() ? `<small>${esc(g.full)}</small>` : ''}</h3><p>${esc(g.def)}</p>${TERM_SLUG[k] || TERM_TOOL[k] ? `<p><a href="/${termPath(k)}">Full page with a live demo →</a></p>` : ''}${g.link ? `<p><a href="${g.link}" rel="noopener">Learn more →</a></p>` : ''}</div>`).join('\n')}`;
}

function codePage() {
  return `<div class="kicker">Workbench</div><h1>Read the code</h1>
<p class="lede">The whole model and its training are about 1,300 lines of Python. This is the code the server is running, not a copy.</p>
<ul>${Object.keys(sources.files).map(f => `<li><a href="/code/${f.replace('llm/', '')}"><code>${f}</code></a> · <a href="${sources.repo}/blob/${sources.branch}/${f}" rel="noopener">on GitHub</a></li>`).join('')}</ul>`;
}

const pages = {};
for (const p of PAGES) {
  const raw = p.id === 'glossary' ? glossaryPage() : p.id === 'code' ? codePage() : await chapter(p.id);
  const html = links(code(math(raw)));
  if (/class="src-slot"/.test(html)) throw new Error(`${p.id}: an unfilled code placeholder is left`);
  pages[p.id] = { path: toPath(p.id), part: p.part, title: p.title, seo: p.seo, desc: p.desc, html };
  if (p.subs) {
    pages[p.id].subs = {};
    for (const s of p.subs) {
      const subHtml = links(code(math(await chapter(p.id, s.slug))));
      const faqHtml = (subHtml.match(/<dl class="faq">([\s\S]*?)<\/dl>/) || [])[1] || '';
      const faq = [...faqHtml.matchAll(/<dt>([\s\S]*?)<\/dt><dd>([\s\S]*?)<\/dd>/g)].map(m => [text(m[1]), text(m[2])]);
      pages[p.id].subs[s.slug] = { path: toPath(`${p.id}/${s.slug}`), title: s.title, seo: s.seo, desc: s.desc, html: subHtml, faq };
    }
  }
}
const glossary = Object.fromEntries(Object.entries(GLOSSARY).map(([k, g]) => [k, { short: g.short, full: g.full, def: g.def }]));
const moved = Object.fromEntries(Object.keys(GLOSSARY).filter(k => (TERM_SLUG[k] || TERM_TOOL[k]) && termPath(k) !== `glossary/${k}`).map(k => [k, '/' + termPath(k)]));  // old /glossary/<key> addresses
const out = JSON.stringify({ site: SITE, order: PAGES.map(p => p.id), pages, glossary, moved }, null, 1) + '\n';

if (process.argv.includes('--check')) {
  const ok = existsSync(OUT) && readFileSync(OUT, 'utf8') === out;
  console.log(ok ? 'web/prerender.json is up to date' : 'web/prerender.json is OUT OF DATE: run  node scripts/prerender.mjs');
  process.exit(ok ? 0 : 1);
}
writeFileSync(OUT, out);
for (const [id, p] of Object.entries(pages).flatMap(([id, p]) => [[id, p], ...Object.entries(p.subs || {}).map(([s, q]) => [`  /${s}`, q])])) console.log(id.padEnd(12), String(Math.round(p.html.length / 1024)).padStart(4), 'KB ', p.html.replace(/<[^>]+>/g, ' ').split(/\s+/).length, 'words');
console.log('wrote', path.relative(ROOT, OUT), Math.round(out.length / 1024), 'KB');
