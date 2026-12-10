# Research notes: state of LLM building, as of 4 Dec 2026

The "Frontier" chapter is based on these notes. arXiv IDs were checked against the arXiv API, and resource URLs were checked with HTTP requests.
**[secondary]** means the claim comes from a blog or aggregator only. **[unverified]** means a single source or conflicting sources.

## Architecture
- **The baseline every model shares:** decoder-only, pre-norm RMSNorm, SwiGLU, RoPE, and MoE at scale.
  - QK-norm is standard: OLMo 2/3, Gemma 3/4, Qwen3, Qwen3-Next, MiniMax-M2.
  - Reference: https://magazine.sebastianraschka.com/p/the-big-llm-architecture-comparison
- **GQA is the default:** Llama 4, Qwen3, gpt-oss, Gemma 3/4, OLMo 3.
- **MLA** (https://arxiv.org/abs/2405.04434): DeepSeek V3/V3.2, Kimi K2, Kimi Linear.
- **Gemma 4** (Apr 2026)
  - 5:1 sliding-window (1024) to global attention, 256K context.
  - 26B-A4B MoE: 8 of 128 experts plus 1 shared expert.
  - Sources: https://sebastianraschka.com/blog/2026/gemma-4-release-notes.html and https://arxiv.org/abs/2607.02770
- **gpt-oss** (Aug 2025): alternating full and 128-token sliding-window attention, attention sinks, MXFP4 experts. https://arxiv.org/abs/2508.10925
- **Long context:** YaRN (https://arxiv.org/abs/2309.00071). Some models use NoPE layers (SmolLM3, Kimi Linear).
- **Hybrid linear attention**
  - Gated DeltaNet: https://arxiv.org/abs/2412.06464
  - Qwen3-Next 80B-A3B (Sep 2025): 3:1 GDN:attention, 512 experts.
  - Qwen3.5 (Feb 2026): same design at 397B-A17B.
  - Kimi Linear: https://arxiv.org/abs/2510.26692. KDA:MLA at 3:1, 75% less KV cache, up to 6× decode at 1M context.
  - Olmo Hybrid: https://allenai.org/blog/olmohybrid
  - Gated attention: https://arxiv.org/abs/2505.06708
- **Sparse attention**
  - NSA: https://arxiv.org/abs/2502.11089
  - DeepSeek Sparse Attention (V3.2, https://arxiv.org/abs/2512.02556): a "lightning indexer" picks the top-k tokens.
  - GLM-5 (744B / 40B active, Feb 2026, https://arxiv.org/abs/2602.15763) uses MLA + DSA, trained with Muon ("Muon Split" for MLA).
- **DeepSeek-V4** (Apr 2026, https://arxiv.org/abs/2606.19348)
  - Pro is 1.6T total / 49B active. Flash is 284B / 13B active. 1M context.
  - Compressed sparse attention.
  - mHC hyper-connections (https://arxiv.org/abs/2512.24880).
  - Muon, MTP, and FP4 experts.
  - About 10% of V3.2's KV cache at 1M tokens.
- **MoE**
  - Fine-grained plus shared expert: DeepSeek V3, Kimi K2, GLM-5, Qwen3-Next.
  - Aux-loss-free balancing and MTP: DeepSeek-V3, https://arxiv.org/abs/2412.19437
- **Kimi K2** (https://arxiv.org/abs/2507.20534): 1T / 32B active, MuonClip.
- **Kimi K3** (HF repo created 13 Jun 2026, https://huggingface.co/moonshotai/Kimi-K3, model card checked 2026-12-04):
  - 2.8T total / 104B active; 93 layers = 69 Kimi Delta Attention + 24 Gated MLA; Attention Residuals (AttnRes).
  - 896 experts, 16 selected + 2 shared; 1M context; 160K vocab; MXFP4 weights / MXFP8 activations via QAT; "Kimi K3 License".
- **Kimi K3.1 Pro** (2 Nov 2026, https://huggingface.co/moonshotai/Kimi-K3.1-Pro): K3 post-trained with large-scale joint RL; 69 KDA + 24 Gated DSA layers.
- **Qwen3.8-Flash-Next** (24 Aug 2026, https://huggingface.co/Qwen/Qwen3.8-Flash-Next): "experimental preview of the architecture that will underpin Qwen4".
  - 125B / 6B active, plus 51B n-gram embedding and 4B MTP; 48 layers = 12 × (3 Gated DeltaNet + 1 Qwen Sparse Attention), MoE 512 experts (10 routed + 1 shared).
  - Gated Residual (4 widened residual streams); Muon and AdamW applied to specific weight categories; 262K native context.
- **DeepSeek-V4.1-Flash** (10 Sep 2026, https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash, API news https://api-docs.deepseek.com/news/news260910; V4-Pro retired from the API 14 Sep 2026):
  - 552B MoE, Causal Encoder-Decoder (20-layer encoder + 20-layer decoder): 8B active in prefill, 16B in decode.
  - CSA2 attention, FP4 main KV cache (E2M1, one E4M3 scale per 16 channels): 890 bytes/token, ~1/4 of V4-Flash.
  - Single-Pass mHC, Engram conditional memory, DSpark speculative decoding; 45T training tokens; SFT -> RL -> OPD; MIT license.
- **Serving traffic:** OpenRouter "State of AI" 100T-token study (https://arxiv.org/abs/2601.10088): ~6K prompt vs ~400 completion tokens per request by late 2025 (input-heavy).
- **Meta:** nothing after Llama 4 **[unverified details]**.

## Pretraining
- **Data**
  - FineWeb: https://arxiv.org/abs/2406.17557
  - DCLM: https://arxiv.org/abs/2406.11794
  - Nemotron-CC (synthetic rephrasing): https://arxiv.org/abs/2412.02595
  - ClimbMix: https://arxiv.org/abs/2504.13161. nanochat switched to it in Mar 2026.
- **Frontier token budgets:** about 15–45T (Llama 3 15T, GLM-5 28.5T, DeepSeek-V4 32–33T, Qwen3 36T, DeepSeek-V4.1-Flash 45T).
- **Tokenizers:** byte-level BPE with roughly 150–200K vocab, e.g. o200k_harmony.
- **Scaling:** Chinchilla (https://arxiv.org/abs/2203.15556). Models are now heavily "overtrained" past compute-optimal for cheaper inference.
- **Muon**
  - Post: https://kellerjordan.github.io/posts/muon/
  - "Muon is Scalable": https://arxiv.org/abs/2502.16982
  - Users: Kimi K2 (MuonClip), GLM-4.5 / GLM-5 (Muon Split, per the GLM-5 paper), DeepSeek-V4 (Muon for matrices, AdamW for embeddings, head and norms), Qwen3.8 (Muon + AdamW by weight category, per its model card), nanochat.
- **WSD schedule**
  - MiniCPM: https://arxiv.org/abs/2404.06395
  - Analysis: https://arxiv.org/abs/2410.05192
- **Mid-training / annealing:** high-quality math, code and agentic data near the end. Long context is extended in stages (V4: 4K → 16K → 64K → 1M).
- **Low precision**
  - FP8 is increasingly common since DeepSeek-V3; FP4 KV cache in DeepSeek-V4.1-Flash.
  - NVFP4 12B trained on 10T tokens: https://arxiv.org/abs/2509.25149

## Post-training
- **Foundations**
  - InstructGPT: https://arxiv.org/abs/2203.02155
  - DPO: https://arxiv.org/abs/2305.18290
- **GRPO and RLVR**
  - GRPO: https://arxiv.org/abs/2402.03300
  - R1: https://arxiv.org/abs/2501.12948
- **GRPO variants**
  - Dr. GRPO: https://arxiv.org/abs/2503.20783
  - DAPO: https://arxiv.org/abs/2503.14476
  - GSPO: https://arxiv.org/abs/2507.18071
  - CISPO: https://arxiv.org/abs/2506.13585
- **Rubrics as Rewards:** https://arxiv.org/abs/2507.17746
- **DeepSeek-V4 post-training:** generative reward model, then specialist SFT and GRPO, then on-policy distillation to merge them.
- **On-policy distillation:** https://thinkingmachines.ai/blog/on-policy-distillation/
- **Agentic RL stages:** GLM-5 (reasoning RL → agentic RL → general RL), Kimi K2.5 agent swarms.

## Inference
- **Serving stack**
  - PagedAttention / vLLM: https://arxiv.org/abs/2309.06180
  - Continuous batching.
  - Prefix caching.
- **Speculative decoding**
  - EAGLE-3: https://arxiv.org/abs/2503.01840
  - MTP heads as drafters.
  - Medusa: https://arxiv.org/abs/2401.10774
- **Quantization**
  - FP8 is the default.
  - MXFP4: 32-element blocks.
  - NVFP4: 16-element blocks, two-level scales.
  - INT4 for Kimi K2-Thinking.
- **Disaggregated prefill/decode:** https://vllm.ai/blog/2026-09-29-disaggregated-serving-guide

## Interpretability
- **Attribution graphs:** https://transformer-circuits.pub/2025/attribution-graphs/methods.html
- **Tools:** https://github.com/safety-research/circuit-tracer and https://www.neuronpedia.org/
- **SAE skepticism:** GDM deprioritized SAEs, and https://arxiv.org/abs/2602.14111 reports SAE sanity-check failures.

## Resources
- **Karpathy**
  - Zero to Hero: https://karpathy.ai/zero-to-hero.html
  - nanoGPT: https://github.com/karpathy/nanoGPT
  - build-nanogpt: https://github.com/karpathy/build-nanogpt
  - minbpe: https://github.com/karpathy/minbpe
  - nanochat: https://github.com/karpathy/nanochat
- **3Blue1Brown:** https://www.3blue1brown.com/topics/neural-networks
- **Raschka**
  - LLMs-from-scratch: https://github.com/rasbt/LLMs-from-scratch
  - reasoning-from-scratch: https://github.com/rasbt/reasoning-from-scratch
  - Architecture gallery: https://www.sebastianraschka.com/llm-architecture-gallery/
- **Courses and playbooks**
  - Stanford CS336: https://cs336.stanford.edu/
  - HF Smol Training Playbook: https://huggingface.co/spaces/HuggingFaceTB/smol-training-playbook
  - Ultra-Scale Playbook: https://huggingface.co/spaces/nanotron/ultrascale-playbook
  - RLHF book: https://rlhfbook.com/
- **Blogs**
  - Lilian Weng: https://lilianweng.github.io/
  - Chip Huyen: https://huyenchip.com/
  - Illustrated Transformer: https://jalammar.github.io/illustrated-transformer/
  - Hands-On LLMs: https://www.llm-book.com/
- **Textbooks**
  - Prince, *Understanding Deep Learning*: https://udlbook.github.io/udlbook/
  - Goodfellow et al., *Deep Learning*: https://www.deeplearningbook.org/
