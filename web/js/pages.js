// The one list of pages. The sidebar, the router, the pre-renderer (scripts/prerender.mjs) and, through
// web/prerender.json, the server's <head> tags and sitemap all read it.
//   title: short name for the sidebar        seo: the <title> shown in search results
//   desc:  the meta description (what a search result or a shared link shows under the title)
import { TOOLS } from './tools.js';
import { TERMS } from './terms.js';
import { TERM_SLUG } from './term-slugs.js';
import { COMPARES } from './compare.js';
import { QUESTIONS } from './questions.js';
import { EXPERIMENTS } from './experiments.js';

const subs = (items) => items.map(t => ({ slug: t.slug, title: t.title, seo: t.seo, desc: t.desc }));

export const SITE = { name: 'Noise to Reason', url: 'https://noisetoreason.com', tagline: 'a visual guide to language models' };

export const PAGES = [
  { id: 'welcome', part: 'Start here', title: 'The map',
    seo: 'How LLMs work: a visual, runnable guide to building a language model',
    desc: 'Build a real (tiny) large language model and watch it go from random noise to reasoning: tokens, attention, training, fine-tuning and reinforcement learning, with live demos and the code that runs them.' },
  { id: 'tokens', part: 'Part I · The machine', title: 'Text → tokens',
    seo: 'Tokenization and byte-pair encoding (BPE), with a live tokenizer',
    desc: 'How a language model turns text into tokens. Watch byte-pair encoding learn its merges, type into a live tokenizer, and see why models can\'t count the letters in "strawberry".' },
  { id: 'embeddings', part: 'Part I · The machine', title: 'Tokens → vectors',
    seo: 'What are embeddings? Watch token embeddings form in 3-D',
    desc: 'An embedding is a learned list of numbers that stands for a token. Scrub through training and watch digits, colors, names and animals pull into neighborhoods in a real model.' },
  { id: 'attention', part: 'Part I · The machine', title: 'Attention',
    seo: 'Self-attention explained visually, with real attention maps',
    desc: 'Queries, keys and values in plain words, then the real attention weights of a trained transformer, the four-step recipe with its code, and rotary position embeddings (RoPE).' },
  { id: 'mlp', part: 'Part I · The machine', title: 'MLPs & neurons',
    seo: 'What the MLP layers in a transformer do: SwiGLU and neurons',
    desc: 'After attention, each token passes through an MLP: expand, gate, compress. Inspect all 352 neurons of a real model, and see how mixture-of-experts makes this layer sparse.' },
  { id: 'forward', part: 'Part I · The machine', title: 'Trace a forward pass (3D)',
    seo: 'A transformer forward pass in 3-D, traced live',
    desc: 'Follow one call through a real transformer in 3-D: embeddings, attention arcs, the residual stream and the logit lens, next to the dozen lines of code that compute it.' },
  { id: 'sampling', part: 'Part I · The machine', title: 'Logits, softmax & sampling',
    seo: 'Temperature, top-k, top-p and min-p explained on a real model',
    desc: 'How logits become probabilities and how one token gets picked. Drag temperature, top-k, top-p and min-p on a real model\'s next-token distribution and watch generation step by step.' },
  { id: 'loss', part: 'Part II · Learning', title: 'Loss & gradient descent',
    seo: 'Cross-entropy, backpropagation and optimizers, explained visually',
    desc: 'How a model learns: cross-entropy loss, gradient descent, backpropagation by hand, and AdamW versus Muon racing down a 3-D loss surface. Every formula comes with its plain-language reading and code.' },
  { id: 'trainstep', part: 'Part II · Learning', title: 'Trace one training step',
    seo: 'One LLM training step, traced end to end',
    desc: 'Run a single real training step on a transformer: sample text, predict, measure the loss, backpropagate about 800,000 gradients, update, and check whether the loss went down.' },
  { id: 'pretrain', part: 'Part II · Learning', title: 'Pretraining: gibberish → fluency',
    seo: 'Pretraining an LLM from random noise, checkpoint by checkpoint',
    desc: 'Watch a language model go from gibberish to fluent text over 2,500 training steps, see what it learns first, and plan a real run with a scaling-law and training-cost calculator.' },
  { id: 'sft', part: 'Part III · Post-training', title: 'Supervised fine-tuning',
    seo: 'Supervised fine-tuning (SFT): how a base model learns to chat',
    desc: 'Chat templates, the loss mask, and a real fine-tuning run that turns a text-completing base model into an assistant. Chat with the result at any checkpoint.' },
  { id: 'preferences', part: 'Part III · Post-training', title: 'Preferences: RLHF & DPO',
    seo: 'RLHF and DPO explained, with a DPO demo in your browser',
    desc: 'How "A is better than B" becomes a training signal: reward models, the KL leash, PPO, and direct preference optimization, each formula read out in plain words.' },
  { id: 'rl', part: 'Part III · Post-training', title: 'RL with verifiable rewards (GRPO)',
    seo: 'GRPO explained: reinforcement learning with verifiable rewards',
    desc: 'Group relative policy optimization on a real model: sample answers, check them with a program, reward the ones that beat their siblings. Accuracy rises, and the model learns to cheat: reward hacking in 200 steps.' },
  { id: 'inference', part: 'Part IV · Serving & the frontier', title: 'Inference & serving',
    seo: 'LLM inference explained: KV cache, batching, speculative decoding, quantization',
    desc: 'What it takes to serve a language model: prefill and decode, the KV cache and a memory calculator, continuous batching, speculative decoding and 4-bit quantization.' },
  { id: 'frontier', part: 'Part IV · Serving & the frontier', title: 'The frontier (Dec 2026)',
    seo: 'LLM architectures in 2026, compared',
    desc: 'How the largest open-weight models differ from a textbook transformer as of December 2026: sparse and linear attention, mixture of experts, Muon, FP4 training and RL-heavy post-training, with sources.' },
  // Explore: ways in that don't require reading the chapters in order. Each family has sub-pages: /compare/<slug>.
  { id: 'learn-llms', part: 'Explore', title: 'Learning path',
    seo: 'Learn how LLMs work: a free, visual, runnable course',
    desc: 'A free interactive course on how large language models are built, from tokens and attention to training and reinforcement learning. What it covers, how long it takes, three routes through it, and how it compares with other courses.' },
  { id: 'learn', part: 'Explore', title: 'Questions',
    seo: 'Questions about how LLMs work, answered with live demos',
    desc: 'Plain questions about language models (why they miscount letters, how reasoning models work, whether you can train one on a laptop), each answered on a real model you can run.',
    subs: subs(QUESTIONS) },
  { id: 'compare', part: 'Explore', title: 'Comparisons',
    seo: 'LLM concepts compared: GRPO vs PPO, AdamW vs Muon, fine-tuning vs RL and more',
    desc: 'Side-by-side comparisons of terms that get confused in language-model training, each with a table and a live demo or a measured result.',
    subs: subs(COMPARES) },
  { id: 'experiments', part: 'Explore', title: 'Experiments',
    seo: 'Experiments on a tiny language model you can reproduce on a laptop',
    desc: 'Things we ran on a small, real language model, with the results: what it learns first, how it learned to cheat its reward, and Muon against AdamW.',
    subs: subs(EXPERIMENTS) },
  { id: 'tools', part: 'Explore', title: 'Tools',
    seo: 'LLM tools: calculators and interactive playgrounds',
    desc: 'Free interactive tools for understanding language models: a training-cost calculator, a KV-cache memory calculator, a tokenizer playground, sampling and attention visualizers, and more, each running real code.',
    subs: subs(TOOLS) },
  { id: 'lab', part: 'Workbench', title: 'Training Lab',
    seo: 'Training Lab: train a tiny LLM and try the experiments',
    desc: 'Configure and run the whole pipeline yourself: pretraining, fine-tuning and GRPO on a model small enough for a laptop, with experiments to try.' },
  { id: 'code', part: 'Workbench', title: 'Read the code',
    seo: 'Read the code: a modern transformer and its training in about 1,300 lines',
    desc: 'The full Python source of the model, tokenizer, optimizers and the pretraining, fine-tuning and GRPO loops, browsable in the page.' },
  { id: 'glossary', part: 'Workbench', title: 'Glossary',
    seo: 'LLM glossary: every term in the guide, defined',
    desc: 'Plain-language definitions of the terms used in modern language-model work, from attention and BPE to GRPO, KV cache, Muon and RLVR.',
    subs: TERMS.map(t => ({ slug: TERM_SLUG[t.key], title: t.title, seo: t.seo, desc: t.desc })) },
  { id: 'library', part: 'Workbench', title: 'Library & books',
    seo: 'The best courses, books and papers for learning how LLMs work',
    desc: 'Where to go after this guide: courses, books, code and papers on building, training and understanding large language models.' },
];
export const PAGE = Object.fromEntries(PAGES.map(p => [p.id, p]));
/** The sub-page a path names, if any: subPage('tools', 'kv-cache-calculator'). */
export const subPage = (id, arg) => PAGE[id]?.subs?.find(s => s.slug === arg) || null;

/** '#/attention', '/attention' or 'attention' → '/attention'. The welcome page lives at '/'. */
export function toPath(to) {
  const p = String(to).replace(/^#?\/?/, '').replace(/\/+$/, '');
  return p === '' || p === 'welcome' ? '/' : '/' + p;
}
