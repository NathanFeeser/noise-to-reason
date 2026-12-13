import { T } from '../glossary.js';
import { html, h, callout, deeper, tldr, recap, aside, formula, src, roadmap } from '../ui.js';

const MODELS = [
  ['Dec 2024', 'DeepSeek-V3', '671B / 37B', 'MLA', 'Fine-grained + shared experts, aux-loss-free balancing, MTP, FP8 training', 'https://arxiv.org/abs/2412.19437'],
  ['Jan 2025', 'DeepSeek-R1', '(V3 base)', 'MLA', 'Reasoning from large-scale GRPO; R1-Zero learned long CoT with RL alone', 'https://arxiv.org/abs/2501.12948'],
  ['Jul 2025', 'Kimi K2', '1T / 32B', 'MLA', 'Trained with MuonClip (Muon + QK-clip) on 15.5T tokens without loss spikes', 'https://arxiv.org/abs/2507.20534'],
  ['Aug 2025', 'gpt-oss', '117B / 5.1B (120b)', 'GQA; full ↔ 128-token sliding window', 'Learned attention sinks; MoE weights in MXFP4; “Harmony” chat format', 'https://arxiv.org/abs/2508.10925'],
  ['Sep 2025', 'Qwen3-Next 80B-A3B', '80B / 3B', 'Gated DeltaNet : gated attention = 3:1', '512 experts + shared; MTP', 'https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct'],
  ['Oct 2025', 'Kimi Linear', '48B / 3B', 'Kimi Delta Attention : MLA = 3:1', 'Up to 75% less KV cache, up to 6× decode at 1M context', 'https://arxiv.org/abs/2510.26692'],
  ['Dec 2025', 'DeepSeek-V3.2', '671B / 37B', 'MLA + DeepSeek Sparse Attention', 'A “lightning indexer” picks the top-k past tokens per query', 'https://arxiv.org/abs/2512.02556'],
  ['Feb 2026', 'GLM-5', '744B / 40B', 'MLA + DSA (sparse)', '28.5T tokens; Muon (“Muon Split” for MLA); reasoning → agentic → general RL stages', 'https://arxiv.org/abs/2602.15763'],
  ['Feb 2026', 'Qwen3.5', '397B / 17B', 'Gated DeltaNet hybrid', 'Qwen3-Next design at flagship scale; natively multimodal; 262K native context; ~248k vocabulary', 'https://huggingface.co/Qwen/Qwen3.5-397B-A17B'],
  ['Mar 2026', 'Olmo Hybrid', '7B dense', 'Gated DeltaNet : attention = 3:1', 'Fully open, controlled comparison against Olmo 3', 'https://allenai.org/blog/olmohybrid'],
  ['Apr 2026', 'Gemma 4', 'up to 31B; 26B-A4B MoE', 'sliding window (1,024) : global = 5:1', '256K context; QK-norm; pre+post norms; thinking mode', 'https://arxiv.org/abs/2607.02770'],
  ['Apr 2026', 'DeepSeek-V4', 'Pro 1.6T / 49B · Flash 284B / 13B', 'compressed + sparse attention', '1M context; mHC residual streams; Muon; FP4 experts; ~10% of V3.2’s KV cache at 1M', 'https://arxiv.org/abs/2606.19348'],
  ['Jun 2026', 'Kimi K3', '2.8T / 104B', 'Kimi Delta Attention : gated MLA = 69 : 24 layers', '896 experts (16 active + 2 shared); “Attention Residuals”; 1M context; MXFP4 weights via quantization-aware training; Kimi K3 License', 'https://huggingface.co/moonshotai/Kimi-K3'],
  ['Aug 2026', 'Qwen3.8-Flash-Next', '125B / 6B (+51B n-gram embedding)', 'Gated DeltaNet : Qwen Sparse Attention = 3:1', 'Preview of the Qwen4 architecture: “Gated Residual” (4 widened residual streams), n-gram embeddings, Muon + AdamW by weight type, MTP', 'https://huggingface.co/Qwen/Qwen3.8-Flash-Next'],
  ['Sep 2026', 'DeepSeek-V4.1-Flash', '552B / 8B prefill, 16B decode', 'causal encoder–decoder; compressed sparse attention 2', 'FP4 KV cache (890 bytes/token, ~¼ of V4-Flash); 45T training tokens; MIT license', 'https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash'],
  ['Nov 2026', 'Kimi K3.1 Pro', '2.8T / 104B', 'Kimi Delta Attention : gated DSA = 69 : 24 layers', 'K3 post-trained with large-scale RL; swaps K3’s gated MLA layers for sparse attention', 'https://huggingface.co/moonshotai/Kimi-K3.1-Pro'],
];

export default {
  async render(root) {
    root.innerHTML = html`
<div class="kicker">Chapter 14 · Part IV · as of December 2026</div>
<h1>The frontier</h1>
<p class="lede">Our tiny model shares its skeleton with every model below. This chapter maps what changes at scale, and what has changed in the last two years.</p>
${tldr([
  'This is a reference chapter. Skim the six headings, then dip into whichever interests you.',
  'The skeleton you learned (tokens → embeddings → attention + MLP blocks → logits) is unchanged at every scale.',
  'What changes: attention is made cheaper for long contexts, MLPs are made sparse, training uses new optimizers and fewer bits, and post-training is mostly RL.',
])}
${aside('About sources', 'Where these facts come from', `<p>Everything here comes from public technical reports, model cards and papers, checked in December 2026 (links in the table).</p>
<p>Architectures of closed models (Claude, GPT, Gemini) are not public, so they appear only where their makers have published details. Where reports conflict or only secondary sources exist, the text says so.</p>`)}
<h2>Notable open-weight models, 2024–2026</h2>
<div style="overflow-x:auto"><table class="t">
<tr><th>released</th><th>model</th><th>params (total / active)</th><th>attention</th><th>notable</th></tr>
${MODELS.map(m => `<tr><td class="mono" style="white-space:nowrap">${m[0]}</td><td><a href="${m[5]}" target="_blank">${m[1]}</a></td><td class="mono">${m[2]}</td><td>${m[3]}</td><td>${m[4]}</td></tr>`).join('')}
</table></div>
${aside('Key', 'How to read the table', `<p><b>Parameters</b> are <i>total / active per token</i>: almost all of these are a ${T('moe')}.</p>
<p><b>The attention column</b> uses ${T('gqa')}, ${T('mla')}, ${T('swa')}, ${T('linear_attn')} layers (Gated DeltaNet, Kimi Delta Attention), and ${T('sparse_attn')} such as ${T('dsa')}, usually mixed in ${T('hybrid')} stacks.</p>
<p><b>Other abbreviations:</b> ${T('mtp')}, ${T('fp8')} and ${T('fp4')} (including ${T('mxfp4')}), ${T('rl')}, ${T('grpo')}, ${T('cot')}, ${T('qknorm')}, ${T('mhc')}, and ${T('kv_cache')}. MuonClip is ${T('muon')} plus “QK-clip”, which rescales the query and key weights whenever attention scores grow too large.</p>`, true)}
${aside('Also notable', 'Models not in the table, and one unusual design', `<p>Kimi K2.5 (Jan 2026, natively multimodal) and MiniMax-M3 (Jun 2026, “MiniMax Sparse Attention” for 1M context).</p>
<p>DeepSeek retired V4-Pro from its API on 14 Sep 2026 in favor of V4.1-Flash. V4.1-Flash's “causal encoder–decoder” runs a 20-layer encoder over the input and builds the decoder's global KV cache from the encoder's output, so prefill activates only 8B parameters. It is a rare break from the decoder-only layout.</p>`)}

<div class="prose">
<h2>1 · Long context is an attention problem</h2>
<p><b>The short version:</b> full attention costs $O(T^2)$ compute and an $O(T)$ KV cache per sequence. At 1M tokens that dominates everything. There are three families of fixes, often combined.</p>
<table class="t">
<tr><th>strategy</th><th>how</th><th>who</th></tr>
<tr><td><b>Look less far</b></td><td>Sliding-window attention on most layers, with a few global layers.</td><td>Gemma 4 (five local to one global); gpt-oss (alternates)</td></tr>
<tr><td><b>Look at fewer tokens</b></td><td>Sparse attention: a cheap scorer picks which past tokens each query attends to.</td><td>DeepSeek's ${T('nsa')} → DSA (V3.2, GLM-5, Kimi K3.1) → V4's compressed sparse attention → V4.1's CSA2, which also reuses one layer's selection in later layers. Qwen3.8's “Qwen Sparse Attention” picks small blocks of tokens rather than single tokens.</td></tr>
<tr><td><b>Don't keep a growing cache</b></td><td>Linear-attention layers carry a fixed-size state updated by a learned "delta rule", mixed roughly 3:1 with full or sparse attention in hybrid stacks.</td><td>Gated DeltaNet, Kimi Delta Attention (Qwen3.5, Qwen3.8, Olmo Hybrid, Kimi K3)</td></tr>
</table>
<p>Alongside these:</p>
<ul>
<li><b>Shrink what you cache</b> (GQA, MLA) and <b>quantize it</b> (FP8 KV, and now FP4: V4.1-Flash stores 890 bytes per token).</li>
<li><b>Stretch positions</b> with ${T('yarn')}, or drop them in some layers (${T('nope')}).</li>
<li><b>Gated attention</b> multiplies the attention output by a learned ${T('sigmoid')} gate, which removes "attention sinks". It spread through 2025–2026 (Qwen3-Next/3.5; Kimi K3's gated MLA and K3.1's gated DSA), though Qwen3.8 replaced its gated-attention layers with sparse attention.</li>
</ul>

<h2>2 · Sparse is the default at scale</h2>
<p><b>The short version:</b> nearly every frontier open model above ~30B parameters is a mixture of experts.</p>
<ul>
<li><b>Shape:</b> hundreds of fine-grained experts, usually one or two ${T('shared_expert', 'shared experts')}. Qwen3, gpt-oss and MiniMax-M2 drop the shared expert.</li>
<li><b>How sparse:</b> roughly 3–6% of parameters active per token (Kimi K2 3.2%, DeepSeek-V4-Pro 3.1%, Kimi K3 3.7%, Qwen3.8 4.8%).</li>
<li><b>Balancing:</b> bias-based ("auxiliary-loss-free") load balancing from DeepSeek-V3.</li>
<li><b>MTP heads</b> are increasingly trained alongside, both for a denser learning signal and as built-in drafters for ${T('specdec')}.</li>
</ul>

<h2>3 · Training: Muon, FP8→FP4, longer and staged</h2>
<ul>
<li><b>Muon</b> went from a speedrun trick (2024) to frontier use: Kimi K2 (MuonClip), GLM-4.5 and GLM-5 (“Muon Split”), DeepSeek-V4 (Muon for most matrices, ${T('adamw')} for embeddings, head and norms), and Qwen3.8 (Muon and AdamW, each for specific weight types).</li>
<li><b>Fewer bits.</b> FP8 training is increasingly common. NVIDIA trained a 12B model on 10T tokens in ${T('nvfp4')} matching FP8 quality. DeepSeek-V4 uses FP4 quantization-aware training for its experts, and Kimi K3 ships MXFP4 weights trained that way.</li>
<li><b>More tokens.</b> Budgets of ~15–45T (Qwen3: 36T; DeepSeek-V4: 32–33T; DeepSeek-V4.1-Flash: 45T). Data work shifted from filtering to <b>rephrasing</b>: ${T('synthetic')} rewrites of seed documents.</li>
<li><b>Staged context.</b> Long context is extended in stages near the end (V4: 4K → 16K → 64K → 1M), with ${T('midtraining')} on agentic, code and math data.</li>
<li><b>Residual-stream variants are back.</b> DeepSeek-V4's manifold-constrained hyper-connections (mHC) run 4 parallel residual streams mixed by learned constrained matrices; Qwen3.8's “Gated Residual” gates 4 widened streams; Kimi K3 uses “Attention Residuals”.</li>
</ul>

<h2>4 · Post-training is mostly RL now</h2>
<p><b>The 2026 recipe, roughly:</b></p>
<ol class="flow-steps">
<li>${T('sft')}, often on distilled long chain-of-thought data</li>
<li>${T('rlvr')} on math and code with GRPO-family algorithms</li>
<li>${T('agentic_rl')} in tool-use sandboxes</li>
<li>general RL with ${T('rubric', 'rubrics')} and ${T('grm', 'generative judges')}</li>
<li>${T('opd')} to merge or shrink</li>
</ol>
<ul>
<li>DeepSeek-V4 trains domain specialists with SFT + GRPO, then distills them into one model on-policy.</li>
<li>DeepSeek-V4.1-Flash keeps the SFT → RL → on-policy distillation recipe unchanged and puts its effort into automatically synthesizing agent tasks and environments.</li>
<li>Small models are routinely distilled from a lab's flagship.</li>
</ul>
<p><b>Thinking became a dial.</b> ${T('ttc')} is now a product knob: hybrid models expose effort levels (e.g. DeepSeek-V4's non-think / think-high / think-max; V4.1-Flash's effort dial from 1 to 100; Gemma 4's thinking mode). More reasoning tokens means better answers, at a cost paid in decode.</p>

<h2>5 · Serving</h2>
<p><b>The standard stack:</b> vLLM / SGLang with ${T('paged')}, continuous batching, ${T('prefix_cache', 'prefix')} (and on-disk) KV caching, ${T('eagle')} or MTP drafting, FP8/FP4 weights, and ${T('disagg')}.</p>
<ul>
<li><b>KV-cache size is now a first-class architecture objective.</b> Agentic transcripts (often 100K+ tokens of input per request) and long reasoning outputs both push on it.</li>
<li><b>The same pressure, twice.</b> Memory cost drove MLA from 2024 on (DeepSeek-V2, before reasoning models), and now drives hybrid and sparse attention.</li>
<li><b>Most tokens served are input, not output.</b> On OpenRouter, the <a href="https://arxiv.org/abs/2601.10088" target="_blank">100-trillion-token study</a> measured about 6K prompt tokens against about 400 generated tokens per request by late 2025.</li>
</ul>

<h2>6 · Interpretability</h2>
<p><b>The short version:</b> ${T('interp')} moved from single neurons to features and circuits, and got more self-critical.</p>
<ul>
<li><b>Tracing circuits.</b> Anthropic's ${T('attribution_graph', 'attribution graphs')} (2025) trace, on a specific prompt, which features (from ${T('transcoder', 'transcoders')}) caused which, through a "replacement model". The tools are open (circuit-tracer, Neuronpedia), though the authors report satisfying explanations for only about a quarter of prompts tried.</li>
<li><b>Skepticism about ${T('sae', 'sparse autoencoders (SAEs)')}.</b> Google DeepMind deprioritized fundamental SAE work after simple linear probes beat them on downstream tasks, and a 2026 paper found randomly initialized SAEs nearly matching trained ones on common metrics. Others argue SAEs remain useful for <i>discovering</i> unknown concepts.</li>
<li><b>Recent directions.</b> Anthropic's 2025–2026 publications include work on introspection, emotion-concept representations, and a "global workspace" of verbalizable representations.</li>
</ul>
</div>
${callout('tip', 'How to keep up', `The highest signal-to-noise sources are the technical reports themselves (DeepSeek's are unusually detailed), Sebastian Raschka's
<a href="https://magazine.sebastianraschka.com/p/the-big-llm-architecture-comparison" target="_blank">Big LLM Architecture Comparison</a> and <a href="https://www.sebastianraschka.com/llm-architecture-gallery/" target="_blank">Architecture Gallery</a>
(updated through 2026), Nathan Lambert's <a href="https://www.interconnects.ai/" target="_blank">Interconnects</a>, and <a href="https://transformer-circuits.pub/" target="_blank">transformer-circuits.pub</a>.`)}
${recap([
  'Every frontier model still has the skeleton you built: tokens, embeddings, attention + MLP blocks, logits.',
  'Long context is handled by looking less far, looking at fewer tokens, or keeping a fixed-size memory.',
  'Big models are sparse: only a few percent of the parameters run for each token.',
  'Post-training is a pipeline of RL stages, and reward design is the hard part, just as in our toy.',
], `go and break things in the <a href="#/lab">Training Lab</a>, or <a href="#/code">read the code</a> end to end.`)}
${deeper([
  ['The Big LLM Architecture Comparison', 'https://magazine.sebastianraschka.com/p/the-big-llm-architecture-comparison', 'Raschka (updated Apr 2026)'],
  ['Gated Delta Networks', 'https://arxiv.org/abs/2412.06464', 'Yang et al.: the linear-attention layer behind Qwen3-Next/3.5/3.8 and Olmo Hybrid'],
  ['DeepSeek-V4.1-Flash model card', 'https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash', 'causal encoder–decoder, CSA2, FP4 KV cache'],
  ['Kimi K3 model card', 'https://huggingface.co/moonshotai/Kimi-K3', 'Moonshot: KDA + Attention Residuals at 2.8T'],
  ['Native Sparse Attention', 'https://arxiv.org/abs/2502.11089', 'DeepSeek 2025'],
  ['Gated Attention for LLMs', 'https://arxiv.org/abs/2505.06708', 'Qwen 2025: output gating removes attention sinks'],
  ['Pretraining LLMs with NVFP4', 'https://arxiv.org/abs/2509.25149', 'NVIDIA 2025'],
  ['On-Policy Distillation', 'https://thinkingmachines.ai/blog/on-policy-distillation/', 'Thinking Machines 2025'],
  ['Rubrics as Rewards', 'https://arxiv.org/abs/2507.17746', 'RL beyond verifiable domains'],
  ['Circuit tracing: attribution graphs (methods)', 'https://transformer-circuits.pub/2025/attribution-graphs/methods.html', 'Anthropic 2025'],
  ['Hyper-connections with manifold constraints (mHC)', 'https://arxiv.org/abs/2512.24880', 'used in DeepSeek-V4'],
])}
`;
  },
};
