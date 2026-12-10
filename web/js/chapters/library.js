import { T } from '../glossary.js';
import { html, deeper } from '../ui.js';

export default {
  async render(root) {
    root.innerHTML = html`
<div class="kicker">Workbench</div>
<h1>Library &amp; books</h1>
<p class="lede">Where to go after this guide, roughly in the order you'd want them. Links checked December 2026.</p>
<div class="prose"><p style="font-size:14px">Abbreviations used below (hover or click for definitions): ${T('llm')}, ${T('gpu')}, ${T('bpe')}, ${T('sft')}, ${T('rl')}, ${T('rlhf')}, ${T('rlvr')},
${T('dpo')}, ${T('grpo')}, ${T('moe')}, ${T('mla')}, ${T('mtp')}, ${T('fp8')}, and ${T('sae')}.</p></div>
${deeper([
  ['Neural Networks: Zero to Hero', 'https://karpathy.ai/zero-to-hero.html', 'Karpathy. Micrograd → makemore → GPT → tokenizer, in code. Start here'],
  ['3Blue1Brown: Neural networks (incl. transformers & attention)', 'https://www.3blue1brown.com/topics/neural-networks', 'the visual intuition, best in class'],
  ["Let's reproduce GPT-2 (124M)", 'https://www.youtube.com/watch?v=l8pRSuU81PU', 'Karpathy. A real pretraining run with every speed trick'],
  ['Stanford CS336: Language Modeling from Scratch', 'https://cs336.stanford.edu/', 'build everything (tokenizer, model, data, scaling, alignment) from scratch; full lectures online'],
  ['Spinning Up in Deep RL', 'https://spinningup.openai.com/', 'OpenAI: RL foundations before the LLM-specific material'],
], 'Courses & video series')}
${deeper([
  ['Build a Large Language Model (From Scratch)', 'https://github.com/rasbt/LLMs-from-scratch', 'Sebastian Raschka, Manning 2024: GPT in PyTorch, pretraining, fine-tuning'],
  ['Build a Reasoning Model (From Scratch)', 'https://github.com/rasbt/reasoning-from-scratch', 'Sebastian Raschka, Manning 2026: inference-time scaling, GRPO, distillation'],
  ['Reinforcement Learning from Human Feedback (the RLHF Book)', 'https://rlhfbook.com/', 'Nathan Lambert, free online; Manning print 2026: SFT, reward models, DPO, RLVR'],
  ['Understanding Deep Learning', 'https://udlbook.github.io/udlbook/', 'Simon Prince, MIT Press 2023, free PDF: the clearest modern textbook'],
  ['Hands-On Large Language Models', 'https://www.llm-book.com/', 'Jay Alammar & Maarten Grootendorst, O’Reilly 2024: very visual'],
  ['AI Engineering', 'https://huyenchip.com/', 'Chip Huyen, O’Reilly 2025: building applications on top of models; evaluation and inference'],
  ['Reinforcement Learning: An Introduction (2nd ed.)', 'http://incompleteideas.net/book/the-book-2nd.html', 'Sutton & Barto, free: the RL textbook'],
  ['Deep Learning', 'https://www.deeplearningbook.org/', 'Goodfellow, Bengio & Courville 2016: foundations (pre-transformer)'],
], 'Books')}
${deeper([
  ['nanochat', 'https://github.com/karpathy/nanochat', 'Karpathy: the full ChatGPT-style pipeline (tokenizer → pretrain → SFT → RL → chat in the terminal); GPT-2-grade for about 50 USD, ~2 hours on 8 H100 GPUs'],
  ['nanoGPT / build-nanogpt', 'https://github.com/karpathy/build-nanogpt', 'minimal, readable GPT training'],
  ['minbpe', 'https://github.com/karpathy/minbpe', 'BPE tokenizers in ~100 lines'],
  ['Hugging Face TRL', 'https://github.com/huggingface/trl', 'Transformer Reinforcement Learning: production SFT / DPO / GRPO trainers'],
  ['vLLM', 'https://github.com/vllm-project/vllm', 'the reference open-source inference server'],
  ['circuit-tracer', 'https://github.com/decoderesearch/circuit-tracer', 'attribution graphs on open models'],
], 'Code to read')}
${deeper([
  ['LLM Visualization', 'https://bbycroft.net/llm', 'Brendan Bycroft: a 3-D walk through nanoGPT'],
  ['Transformer Explainer', 'https://poloclub.github.io/transformer-explainer/', 'GPT-2 running live in the browser'],
  ['The Illustrated Transformer', 'https://jalammar.github.io/illustrated-transformer/', 'Jay Alammar'],
  ['Neuronpedia', 'https://www.neuronpedia.org/', 'browse SAE features and attribution graphs of real models'],
  ['Tiktokenizer', 'https://tiktokenizer.vercel.app/', 'compare production tokenizers'],
], 'Interactive visualizations')}
${deeper([
  ['Attention Is All You Need (2017)', 'https://arxiv.org/abs/1706.03762', 'the transformer'],
  ['Language Models are Few-Shot Learners: GPT-3 (2020)', 'https://arxiv.org/abs/2005.14165', 'scale and in-context learning'],
  ['Training Compute-Optimal LLMs: Chinchilla (2022)', 'https://arxiv.org/abs/2203.15556', 'scaling laws you can plan with'],
  ['InstructGPT (2022)', 'https://arxiv.org/abs/2203.02155', 'SFT + RLHF'],
  ['Direct Preference Optimization (2023)', 'https://arxiv.org/abs/2305.18290', 'preference learning without RL'],
  ['DeepSeekMath: GRPO (2024)', 'https://arxiv.org/abs/2402.03300', 'group-relative policy optimization'],
  ['DeepSeek-V3 Technical Report (2024)', 'https://arxiv.org/abs/2412.19437', 'MLA, fine-grained MoE, MTP, FP8, at frontier scale'],
  ['DeepSeek-R1 (2025)', 'https://arxiv.org/abs/2501.12948', 'reasoning from RL'],
  ['Kimi K2 (2025)', 'https://arxiv.org/abs/2507.20534', 'MuonClip at trillion-parameter scale'],
  ['DeepSeek-V4 (2026)', 'https://arxiv.org/abs/2606.19348', 'the most detailed frontier report of 2026'],
], 'A ten-paper reading path')}
${deeper([
  ['Sebastian Raschka: Ahead of AI', 'https://magazine.sebastianraschka.com/', 'architecture comparisons and paper roundups'],
  ['Nathan Lambert: Interconnects', 'https://www.interconnects.ai/', 'post-training and open models'],
  ['Lilian Weng', 'https://lilianweng.github.io/', 'long, rigorous surveys'],
  ['Transformer Circuits Thread', 'https://transformer-circuits.pub/', 'Anthropic interpretability research'],
  ['The Smol Training Playbook', 'https://huggingface.co/spaces/HuggingFaceTB/smol-training-playbook', 'Hugging Face: an honest diary of a real pretraining run'],
  ['The Ultra-Scale Playbook', 'https://huggingface.co/spaces/nanotron/ultrascale-playbook', 'Hugging Face: parallelism for 1,000+ GPUs'],
], 'Blogs & playbooks to follow')}
<div class="prose"><p style="color:var(--muted);font-size:14px">Every term used across these resources should also be in this guide's <a href="#/glossary">glossary</a>. If you find one that isn't, add it to <code>web/js/glossary.js</code>.</p></div>
`;
  },
};
