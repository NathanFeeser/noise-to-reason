// Every acronym and piece of jargon used anywhere in the guide lives here.
// In chapter text, write ${T('sft')} : the first use in a chapter renders the full name
// ("supervised fine-tuning (SFT)"), later uses render the short form; all show a hover
// definition and link to the Glossary page.

import { termPath, TERM_SLUG, TERM_TOOL } from './term-slugs.js';

export const GLOSSARY = {
  // ---------------------------------------------------------------- basics
  llm: { short: 'LLM', full: 'large language model', def: 'A neural network, almost always a decoder-only transformer, trained to predict the next token of text. "Large" usually means billions of parameters trained on trillions of tokens.', link: 'https://www.3blue1brown.com/lessons/gpt' },
  token: { short: 'token', full: 'token', def: 'The unit of text a model reads and writes: a word, piece of a word, digit, punctuation mark or raw byte. A tokenizer converts text to a list of integer token IDs.' },
  tokenizer: { short: 'tokenizer', full: 'tokenizer', def: 'The fixed program that splits text into tokens and maps them to integer IDs (and back). It is trained separately, before the model.', link: 'https://github.com/karpathy/minbpe' },
  bpe: { short: 'BPE', full: 'byte-pair encoding', def: 'A tokenizer-training algorithm: start from single bytes, then repeatedly merge the most frequent adjacent pair into a new token until the vocabulary reaches a target size. Used by GPT, Llama, Qwen, DeepSeek and most others.', link: 'https://www.youtube.com/watch?v=zduSFxRajkE' },
  vocab: { short: 'vocabulary', full: 'vocabulary', def: 'The set of all tokens a tokenizer can produce. Frontier models use roughly 100k–260k tokens; our tiny model uses 516.' },
  embedding: { short: 'embedding', full: 'embedding', def: 'A learned vector (list of numbers) that represents a token. The embedding table is a matrix with one row per vocabulary entry; looking up a row is the model\'s first step.' },
  d_model: { short: 'd_model', full: 'model width (d_model)', def: 'The length of the vector that represents each token as it flows through the network: the width of the residual stream. Ours is 128; frontier models use 4,096–16,384+.' },
  param: { short: 'parameter', full: 'parameter (weight)', def: 'A single learnable number in the model. Training adjusts parameters to reduce the loss. "7B" means seven billion parameters.' },
  tensor: { short: 'tensor', full: 'tensor', def: 'A multi-dimensional array of numbers: a scalar (0-D), vector (1-D), matrix (2-D) or higher. PyTorch\'s basic data type.' },
  matmul: { short: 'matmul', full: 'matrix multiplication (matmul)', def: 'The core operation of neural networks: each output is a weighted sum (dot product) of inputs. Nearly all of an LLM\'s compute is matmuls.' },
  dot: { short: 'dot product', full: 'dot product', def: 'Multiply two vectors element by element and sum: a·b = Σ aᵢbᵢ. Large when the vectors point the same way; it is how attention measures "relevance".' },
  transformer: { short: 'transformer', full: 'transformer', def: 'The neural-network architecture behind modern LLMs (Vaswani et al., 2017): a stack of blocks, each with an attention layer (tokens exchange information) and an MLP (each token is processed on its own), joined by residual connections.', link: 'https://arxiv.org/abs/1706.03762' },
  decoder: { short: 'decoder-only', full: 'decoder-only transformer', def: 'A transformer that uses causal (left-to-right) attention so each position only sees earlier tokens. GPT-style; used by nearly all current LLMs.' },
  block: { short: 'block', full: 'transformer block (layer)', def: 'One repeated unit of the transformer: norm → attention → add, then norm → MLP → add. Our model has 4; frontier models have about 30–120.' },
  residual: { short: 'residual stream', full: 'residual stream', def: 'The running vector for each token that every block reads from and adds its output back into (x ← x + f(x)). Think of it as a shared scratchpad, or communication bus, that runs the full height of the model.', link: 'https://transformer-circuits.pub/2021/framework/index.html' },
  attention: { short: 'attention', full: 'self-attention', def: 'The layer where tokens exchange information. Each token emits a query; every earlier-or-current token emits a key and a value; the output is a weighted average of the values, with weights softmax(q·k/√d_h), where d_h is the head dimension.', link: 'https://www.3blue1brown.com/lessons/attention' },
  qkv: { short: 'Q/K/V', full: 'query, key, value', def: 'Three linear projections of each token used by attention. Query = "what am I looking for", key = "what do I contain", value = "what I hand over if chosen".' },
  head: { short: 'head', full: 'attention head', def: 'One independent attention computation with its own query projection. Its key/value projections may be shared with other heads (see GQA). Multi-head attention runs several in parallel so different heads can track different relationships.' },
  causal: { short: 'causal mask', full: 'causal mask', def: 'Blocks attention to future positions (sets their scores to −∞ before the softmax) so the model cannot cheat by peeking at the token it must predict.' },
  mlp: { short: 'MLP', full: 'multi-layer perceptron', def: 'Also called the feed-forward network (FFN). The per-token sub-layer in each block: expand the vector to a wider hidden size, apply a nonlinearity, project back. Most parameters live here; it acts like a big key-value memory of patterns.' },
  ffn: { short: 'FFN', full: 'feed-forward network', def: 'Another name for the MLP sub-layer of a transformer block.' },
  neuron: { short: 'neuron', full: 'neuron (hidden unit)', def: 'One dimension of the MLP\'s hidden layer. Its activation is a learned feature detector: it fires when the input matches some pattern.' },
  activation: { short: 'activation', full: 'activation', def: 'The value a neuron or vector component takes for a particular input. "Activations" are the intermediate numbers computed in a forward pass, as opposed to the parameters.' },
  nonlinearity: { short: 'nonlinearity', full: 'nonlinearity (activation function)', def: 'A non-linear function such as ReLU, GELU or SiLU applied element-wise. Without it, stacked linear layers would collapse into a single linear map.' },
  swiglu: { short: 'SwiGLU', full: 'Swish-Gated Linear Unit', def: 'The MLP variant used by most modern LLMs (Gemma uses the GELU-based twin, GeGLU): silu(x·W_gate) ⊙ (x·W_up), then ·W_down. One projection "gates" the other element-wise.', link: 'https://arxiv.org/abs/2002.05202' },
  silu: { short: 'SiLU', full: 'Sigmoid Linear Unit', def: 'silu(x) = x · σ(x), where σ is the sigmoid 1/(1+e⁻ˣ). A smooth ReLU-like nonlinearity, also called Swish.' },
  relu: { short: 'ReLU', full: 'Rectified Linear Unit', def: 'relu(x) = max(0, x). The classic nonlinearity.' },
  norm: { short: 'normalization', full: 'normalization layer', def: 'Rescales a vector to a standard size before a sub-layer, keeping numbers in a healthy range so deep networks train stably.' },
  rmsnorm: { short: 'RMSNorm', full: 'root-mean-square normalization', def: 'x / sqrt(mean(x²) + ε) · g. Like LayerNorm but without subtracting the mean: cheaper and just as good. Standard in modern LLMs.', link: 'https://arxiv.org/abs/1910.07467' },
  layernorm: { short: 'LayerNorm', full: 'layer normalization', def: 'Normalizes a vector to zero mean and unit variance, then applies a learned scale and shift. Used in the original transformer and GPT-2.' },
  prenorm: { short: 'pre-norm', full: 'pre-normalization', def: 'Putting the norm at the input of each sub-layer (x + f(norm(x))) rather than after the residual add. Much more stable for deep models.' },
  qknorm: { short: 'QK-norm', full: 'query-key normalization', def: 'Applying RMSNorm to the queries and keys before their dot product. Stops attention logits from blowing up; used by OLMo 2/3, Gemma 3/4 and Qwen3.' },
  rope: { short: 'RoPE', full: 'rotary position embedding', def: 'Encodes position by rotating pairs of query/key dimensions by an angle proportional to the token\'s position. Their dot product then depends on relative distance. The standard position method in modern LLMs.', link: 'https://arxiv.org/abs/2104.09864' },
  yarn: { short: 'YaRN', full: 'Yet another RoPE extensioN', def: 'A method to stretch RoPE frequencies so a model trained on short context works on much longer context after brief fine-tuning.', link: 'https://arxiv.org/abs/2309.00071' },
  nope: { short: 'NoPE', full: 'no positional encoding', def: 'Layers with no explicit position signal; the causal mask alone gives implicit order. Mixed into some models (SmolLM3, Kimi Linear).' },
  mha: { short: 'MHA', full: 'multi-head attention', def: 'Standard attention in which every query head has its own key and value head.' },
  gqa: { short: 'GQA', full: 'grouped-query attention', def: 'Several query heads share one key/value head. It shrinks the KV cache (and memory bandwidth) with little quality loss. The default in Llama, Qwen, Gemma and gpt-oss. Our model: 4 query heads, 2 KV heads.', link: 'https://arxiv.org/abs/2305.13245' },
  mqa: { short: 'MQA', full: 'multi-query attention', def: 'The extreme case of GQA: all query heads share a single key/value head.' },
  mla: { short: 'MLA', full: 'multi-head latent attention', def: 'DeepSeek\'s attention variant: keys and values are compressed into a small shared latent vector that is cached and decompressed on the fly. A much smaller KV cache. Used by DeepSeek V2/V3 and Kimi K2.', link: 'https://arxiv.org/abs/2405.04434' },
  swa: { short: 'SWA', full: 'sliding-window attention', def: 'Each token attends only to the last W tokens (e.g. 1,024) instead of the whole context. Usually interleaved with some global-attention layers (Gemma, gpt-oss).' },
  linear_attn: { short: 'linear attention', full: 'linear attention', def: 'A family of attention replacements that keep a fixed-size running state instead of a growing KV cache, so cost grows linearly with length. Modern variants include Gated DeltaNet and Kimi Delta Attention.', link: 'https://arxiv.org/abs/2412.06464' },
  ssm: { short: 'SSM', full: 'state-space model', def: 'A recurrent-style sequence layer (e.g. Mamba) that carries a fixed-size state through time. A cousin of linear attention.' },
  hybrid: { short: 'hybrid attention', full: 'hybrid attention architecture', def: 'A stack mixing cheap layers (linear attention or sliding-window) with a few full-attention layers, often 3:1. Qwen3-Next/3.5/3.8, Kimi Linear, Kimi K3 and Olmo Hybrid work this way.' },
  sparse_attn: { short: 'sparse attention', full: 'sparse attention', def: 'Attention where each query looks at only a selected subset of past tokens, chosen by a cheap scoring step (e.g. DeepSeek Sparse Attention\'s "lightning indexer").', link: 'https://arxiv.org/abs/2502.11089' },
  moe: { short: 'MoE', full: 'mixture of experts', def: 'The MLP is split into many "expert" MLPs; a small router picks a few experts per token. You get the knowledge capacity of a huge model at the compute cost of a small one. DeepSeek-V3 has 671B total parameters but 37B active per token.', link: 'https://huggingface.co/blog/moe' },
  router: { short: 'router', full: 'MoE router (gate)', def: 'A tiny linear layer that scores each expert for each token; the top-k scoring experts process that token.' },
  shared_expert: { short: 'shared expert', full: 'shared expert', def: 'An MoE expert that processes every token in addition to the routed ones, capturing common knowledge.' },
  mtp: { short: 'MTP', full: 'multi-token prediction', def: 'An extra training objective: predict several future tokens, not just the next one. Gives a denser learning signal, and the extra heads can draft tokens for speculative decoding (DeepSeek-V3, Qwen3-Next).', link: 'https://arxiv.org/abs/2404.19737' },
  tied: { short: 'tied embeddings', full: 'tied input/output embeddings', def: 'Reusing the token-embedding matrix as the output (unembedding) matrix. Saves parameters; common in small models.' },
  unembed: { short: 'unembedding', full: 'unembedding (language-model head, "LM head")', def: 'The final linear layer that maps the last hidden vector to one score per vocabulary token: the logits.' },
  context: { short: 'context window', full: 'context window', def: 'The maximum number of tokens the model can attend over at once. Ours: 128. Frontier: 128K to 1M+.' },
  // ---------------------------------------------------------------- outputs & sampling
  logit: { short: 'logit', full: 'logit', def: 'A raw, unnormalized score the model outputs for each possible next token. Softmax turns the vector of logits into probabilities. Higher logit means more likely.' },
  softmax: { short: 'softmax', full: 'softmax', def: 'softmax(z)ᵢ = exp(zᵢ) / Σⱼ exp(zⱼ). Converts any vector of scores into positive probabilities that sum to 1, exaggerating the differences between scores.' },
  temperature: { short: 'temperature', full: 'sampling temperature', def: 'Divide the logits by τ before the softmax. τ<1 sharpens the distribution (more deterministic), τ>1 flattens it (more random), and τ→0 is greedy decoding.' },
  greedy: { short: 'greedy decoding', full: 'greedy decoding', def: 'Always pick the single most likely next token (argmax). Deterministic.' },
  topk: { short: 'top-k', full: 'top-k sampling', def: 'Sample only from the k highest-probability tokens.' },
  topp: { short: 'top-p', full: 'top-p (nucleus) sampling', def: 'Sample only from the smallest set of tokens whose probabilities add up to at least p (e.g. 0.9).', link: 'https://arxiv.org/abs/1904.09751' },
  minp: { short: 'min-p', full: 'min-p sampling', def: 'Keep only tokens whose probability is at least p × (the top token\'s probability). Adapts to how confident the model is.', link: 'https://arxiv.org/abs/2407.01082' },
  entropy: { short: 'entropy', full: 'entropy', def: 'H = −Σ p log p: how uncertain a distribution is. 0 = certain; log(V) = uniform over V options. Measured in nats when the log is natural (base e).' },
  logit_lens: { short: 'logit lens', full: 'logit lens', def: 'An interpretability trick: apply the final norm + unembedding to an intermediate layer\'s residual stream to see what the model would predict "so far".', link: 'https://www.lesswrong.com/posts/AcKRB8wDpdaN6v6ru/interpreting-gpt-the-logit-lens' },
  // ---------------------------------------------------------------- training
  loss: { short: 'loss', full: 'loss (objective)', def: 'A single number measuring how wrong the model is on some data. Training minimizes it.' },
  ce: { short: 'cross-entropy', full: 'cross-entropy loss', def: 'For next-token prediction: −log p(correct token). 0 if the model is certain and right; large if it gave the right token low probability. Averaged over all positions.' },
  nll: { short: 'NLL', full: 'negative log-likelihood', def: 'Same as cross-entropy against the true token: −log p(data).' },
  perplexity: { short: 'perplexity', full: 'perplexity', def: 'exp(cross-entropy loss): the effective number of tokens the model is choosing between. A uniform guess over V tokens has perplexity V.' },
  gradient: { short: 'gradient', full: 'gradient', def: 'The vector of partial derivatives ∂loss/∂θ: for each parameter, how much the loss would change if you nudged it. It points uphill; we step the opposite way.' },
  gd: { short: 'gradient descent', full: 'gradient descent', def: 'Repeatedly update parameters θ ← θ − η·∇L(θ): take small steps downhill on the loss surface.' },
  sgd: { short: 'SGD', full: 'stochastic gradient descent', def: 'Gradient descent where each step uses the gradient from a small random batch of data instead of the full dataset: noisy but cheap.' },
  backprop: { short: 'backprop', full: 'backpropagation', def: 'The algorithm that computes all gradients efficiently by applying the chain rule backwards through the computation graph, from the loss to every parameter.', link: 'https://www.youtube.com/watch?v=VMj-3S1tku0' },
  autograd: { short: 'autograd', full: 'automatic differentiation', def: 'Library machinery (PyTorch\'s autograd) that records operations during the forward pass and runs backprop automatically.' },
  chain_rule: { short: 'chain rule', full: 'chain rule', def: 'd/dx f(g(x)) = f\'(g(x))·g\'(x). Backprop is just the chain rule applied systematically.' },
  forward: { short: 'forward pass', full: 'forward pass', def: 'Running inputs through the network to compute outputs (and, in training, the loss).' },
  backward: { short: 'backward pass', full: 'backward pass', def: 'Running backprop from the loss to compute the gradient for every parameter.' },
  lr: { short: 'learning rate', full: 'learning rate (η)', def: 'How big a step the optimizer takes along the (adjusted) gradient. The most important hyperparameter.' },
  hyperparam: { short: 'hyperparameter', full: 'hyperparameter', def: 'A setting chosen by people rather than learned, such as learning rate, batch size, number of layers or warmup steps.' },
  batch: { short: 'batch', full: 'batch', def: 'The group of training sequences processed together in one optimizer step. Frontier pretraining batches are tens of millions of tokens.' },
  step: { short: 'step', full: 'optimizer step', def: 'One update of the parameters: forward pass, backward pass, optimizer update.' },
  epoch: { short: 'epoch', full: 'epoch', def: 'One full pass over the training dataset. LLM pretraining usually sees most data about once.' },
  optimizer: { short: 'optimizer', full: 'optimizer', def: 'The rule that turns gradients into parameter updates: SGD, Adam/AdamW, Muon…' },
  momentum: { short: 'momentum', full: 'momentum', def: 'Keep a running average of past gradients and step along it. It smooths noise and speeds travel along consistent directions, like a ball rolling downhill.' },
  adam: { short: 'Adam', full: 'Adam (adaptive moment estimation)', def: 'Optimizer that keeps running averages of each parameter\'s gradient (momentum) and squared gradient, and divides one by the square root of the other. Every parameter gets its own adaptive step size.', link: 'https://arxiv.org/abs/1412.6980' },
  adamw: { short: 'AdamW', full: 'Adam with decoupled weight decay', def: 'Adam plus weight decay applied directly to the weights rather than through the gradient. The default LLM optimizer since about 2018.', link: 'https://arxiv.org/abs/1711.05101' },
  muon: { short: 'Muon', full: 'MomentUm Orthogonalized by Newton–Schulz', def: 'An optimizer for 2-D weight matrices: take the momentum matrix and replace it with the nearest orthogonal matrix (via Newton–Schulz iterations), so the update is equally strong in every direction. Used by Kimi K2, DeepSeek-V4, GLM-4.5/GLM-5, Qwen3.8 (alongside AdamW) and nanochat; embeddings and norms stay on AdamW.', link: 'https://kellerjordan.github.io/posts/muon/' },
  weight_decay: { short: 'weight decay', full: 'weight decay', def: 'Shrink every weight slightly each step (θ ← θ(1−ηλ)). A regularizer that keeps weights from growing without bound.' },
  clip: { short: 'gradient clipping', full: 'gradient-norm clipping', def: 'If the total gradient norm exceeds a threshold (often 1.0), scale it down. Prevents occasional huge updates from destabilizing training.' },
  warmup: { short: 'warmup', full: 'learning-rate warmup', def: 'Ramp the learning rate up from ~0 over the first few hundred or thousand steps, while optimizer statistics are still unreliable.' },
  wsd: { short: 'WSD', full: 'warmup–stable–decay schedule', def: 'Learning-rate schedule: warm up, hold constant for most of training, then decay quickly at the end. You can branch a decay from any stable checkpoint. Popular since MiniCPM (2024).', link: 'https://arxiv.org/abs/2404.06395' },
  cosine: { short: 'cosine schedule', full: 'cosine learning-rate schedule', def: 'Learning rate follows half a cosine wave from peak to near zero over the whole run. The classic choice before WSD.' },
  checkpoint: { short: 'checkpoint', full: 'checkpoint', def: 'A saved snapshot of all parameters (and optionally optimizer state) at some step. This guide lets you time-travel between checkpoints.' },
  overfit: { short: 'overfitting', full: 'overfitting', def: 'When a model memorizes its training data and does worse on new data. Measured with a held-out validation set.' },
  val: { short: 'validation loss', full: 'validation loss', def: 'Loss measured on held-out data the model never trains on: the honest measure of learning.' },
  flops: { short: 'FLOPs', full: 'floating-point operations', def: 'A count of arithmetic operations. Training compute ≈ 6 × parameters × tokens FLOPs (2 for the forward pass, 4 for the backward pass).' },
  scaling_laws: { short: 'scaling laws', full: 'neural scaling laws', def: 'Empirical power laws: loss falls predictably as you scale parameters, data and compute. Used to plan training runs before spending the money.', link: 'https://arxiv.org/abs/2203.15556' },
  chinchilla: { short: 'Chinchilla', full: 'Chinchilla scaling (Hoffmann et al. 2022)', def: 'The finding that compute-optimal training uses about 20 tokens per parameter. Modern models train far longer ("overtrain") because a smaller model is cheaper to serve.', link: 'https://arxiv.org/abs/2203.15556' },
  pretraining: { short: 'pretraining', full: 'pretraining', def: 'Stage 1: train a randomly initialized model to predict the next token on a massive general text corpus (trillions of tokens). Produces a base model.' },
  base_model: { short: 'base model', full: 'base model (pretrained model)', def: 'The model straight out of pretraining. It continues text fluently but does not reliably follow instructions or hold a conversation.' },
  midtraining: { short: 'mid-training', full: 'mid-training (annealing)', def: 'A late phase of pretraining that shifts the data mix toward high-quality, math, code, long-context or agentic data while the learning rate decays.' },
  synthetic: { short: 'synthetic data', full: 'synthetic data', def: 'Training data generated by programs or other models (e.g. rephrased web pages, generated Q&A). Our whole TinyWorld corpus is synthetic.' },
  dedup: { short: 'deduplication', full: 'deduplication', def: 'Removing repeated or near-identical documents from a corpus. One of the highest-value data-cleaning steps.' },
  fp8: { short: 'FP8', full: '8-bit floating point', def: 'A low-precision number format (vs 16-bit BF16 or 32-bit FP32). Halves memory and doubles throughput on modern GPUs; increasingly common for frontier training since DeepSeek-V3 (many runs still train mainly in BF16).' },
  bf16: { short: 'BF16', full: 'bfloat16', def: '16-bit floating point with the same exponent range as FP32. The default training precision for years.' },
  fp4: { short: 'FP4', full: '4-bit floating point', def: 'Block-scaled 4-bit formats (MXFP4, NVFP4): each number is an E2M1 value (one of ±0, 0.5, 1, 1.5, 2, 3, 4, 6) and groups of 16–32 numbers share a scale factor. Used for inference and increasingly for training (gpt-oss MoE weights, DeepSeek-V4 experts).', link: 'https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference' },
  // ---------------------------------------------------------------- post-training
  posttraining: { short: 'post-training', full: 'post-training', def: 'Everything after pretraining that turns a base model into a useful assistant: SFT, preference tuning, RL, distillation, safety training.' },
  sft: { short: 'SFT', full: 'supervised fine-tuning', def: 'Continue training the pretrained model on curated example conversations (prompt → ideal response), with the loss computed only on the response tokens. Teaches format and behavior by imitation.', link: 'https://rlhfbook.com/c/04-instruction-tuning' },
  chat_template: { short: 'chat template', full: 'chat template', def: 'The exact special-token format that marks who is speaking (e.g. <|user|> … <|assistant|> … <|end|>). The model only understands conversations in the format it was trained on.' },
  loss_mask: { short: 'loss mask', full: 'loss mask', def: 'A 0/1 mask that selects which positions count toward the loss. In SFT we mask out the prompt so the model learns to write answers, not questions.' },
  rl: { short: 'RL', full: 'reinforcement learning', def: 'Learning from trial and error: the model generates outputs, receives a reward, and is updated to make high-reward outputs more likely.', link: 'https://spinningup.openai.com/en/latest/spinningup/rl_intro.html' },
  policy: { short: 'policy', full: 'policy (π)', def: 'In RL, the thing that chooses actions. For LLMs the policy is the model itself: π(token | context).' },
  reward: { short: 'reward', full: 'reward', def: 'The scalar score an RL episode receives: from a verifier (correct/incorrect), a reward model, or a rubric.' },
  rollout: { short: 'rollout', full: 'rollout', def: 'One sampled response (episode) generated by the current policy during RL.' },
  advantage: { short: 'advantage', full: 'advantage', def: 'How much better a response did than expected: reward minus a baseline. Positive advantage pushes its tokens up; negative pushes them down.' },
  baseline: { short: 'baseline', full: 'baseline', def: 'An estimate of expected reward subtracted from actual reward to reduce gradient noise. PPO learns one (a value network); GRPO uses the group mean.' },
  policy_gradient: { short: 'policy gradient', full: 'policy gradient', def: 'The basic RL update: ∇J = E[A · ∇ log π(action)]. Increase the log-probability of actions in proportion to their advantage.', link: 'https://lilianweng.github.io/posts/2018-04-08-policy-gradient/' },
  reinforce: { short: 'REINFORCE', full: 'REINFORCE', def: 'The original Monte-Carlo policy-gradient algorithm (Williams, 1992).' },
  rlhf: { short: 'RLHF', full: 'reinforcement learning from human feedback', def: 'Collect human preferences between pairs of responses, train a reward model to predict them, then optimize the LLM against that reward model with RL (classically PPO). The InstructGPT/ChatGPT recipe.', link: 'https://rlhfbook.com/' },
  rlaif: { short: 'RLAIF', full: 'reinforcement learning from AI feedback', def: 'RLHF where the preference labels come from an AI model (often guided by a written constitution or rubric) instead of humans.', link: 'https://arxiv.org/abs/2212.08073' },
  rm: { short: 'RM', full: 'reward model', def: 'A model (usually an LLM with a scalar output head) trained to score responses the way human raters would. RLHF optimizes against it.' },
  grm: { short: 'generative reward model', full: 'generative reward model', def: 'An LLM judge that writes its reasoning and a verdict instead of outputting a single scalar. DeepSeek-V4 trains one with RL.' },
  bt: { short: 'Bradley–Terry', full: 'Bradley–Terry model', def: 'P(A preferred over B) = σ(r_A − r_B), where σ is the sigmoid. The standard way to turn pairwise preferences into a reward model\'s training loss.' },
  ppo: { short: 'PPO', full: 'proximal policy optimization', def: 'The workhorse RL algorithm of classic RLHF: policy gradient with a learned value baseline and a clipped probability ratio: tokens whose ratio has already moved past [1−ε, 1+ε] in the helpful direction stop contributing gradient, which limits how far one update moves the policy.', link: 'https://arxiv.org/abs/1707.06347' },
  value_fn: { short: 'value model', full: 'value function / critic', def: 'A network that predicts expected future reward, used by PPO as a baseline. Often comparable in size to the policy (commonly initialized from the reward model), so it roughly doubles memory and compute, which is why GRPO drops it.' },
  kl: { short: 'KL', full: 'Kullback–Leibler divergence', def: 'A measure of how different two probability distributions are. RL often penalizes KL(policy ‖ reference) to keep the model close to where it started.' },
  ref_model: { short: 'reference model', full: 'reference model', def: 'A frozen copy of the model from before RL, used to measure (and limit) drift via KL.' },
  ratio: { short: 'importance ratio', full: 'probability (importance) ratio', def: 'π_new(token)/π_old(token). PPO/GRPO clip it: once a token\'s ratio passes 1+ε (for a good response) or 1−ε (for a bad one), its gradient becomes zero, so a single batch cannot push the policy much further. The ratio itself can still end up outside [1−ε, 1+ε].' },
  dpo: { short: 'DPO', full: 'direct preference optimization', def: 'Skip the reward model and RL loop: a closed-form loss on (chosen, rejected) response pairs pushes up the chosen response\'s log-probability relative to the rejected one, measured against a reference model.', link: 'https://arxiv.org/abs/2305.18290' },
  rlvr: { short: 'RLVR', full: 'reinforcement learning with verifiable rewards', def: 'RL where the reward comes from a program that checks correctness (math answer matches, code passes tests) instead of a learned reward model. Harder to game than a learned reward model, though not immune (our own run learned to write wrong working beside right answers), and it drives reasoning models like DeepSeek-R1.', link: 'https://arxiv.org/abs/2411.15124' },
  grpo: { short: 'GRPO', full: 'group relative policy optimization', def: 'PPO without the value network: sample a group of G responses per prompt, score them, and use each response\'s reward relative to its group (z-score) as the advantage. Introduced in DeepSeekMath (2024) and made famous by DeepSeek-R1.', link: 'https://arxiv.org/abs/2402.03300' },
  dapo: { short: 'DAPO', full: 'decoupled clip and dynamic sampling policy optimization', def: 'GRPO refinements from ByteDance/Tsinghua (2025): asymmetric "clip-higher", dropping groups with zero advantage, token-level loss averaging, and overlong-response shaping.', link: 'https://arxiv.org/abs/2503.14476' },
  drgrpo: { short: 'Dr. GRPO', full: 'GRPO done right', def: 'A GRPO fix that removes the per-response length normalization and the std normalization, both of which bias the update (e.g. toward long wrong answers).', link: 'https://arxiv.org/abs/2503.20783' },
  gspo: { short: 'GSPO', full: 'group sequence policy optimization', def: 'Qwen\'s variant: compute and clip the importance ratio per whole sequence rather than per token. More stable, especially for MoE models.', link: 'https://arxiv.org/abs/2507.18071' },
  cispo: { short: 'CISPO', full: 'Clipped IS-weight Policy Optimization', def: 'MiniMax\'s variant (IS = importance sampling): clip the importance weights instead of dropping the gradients of clipped tokens, so rare but important tokens still learn.', link: 'https://arxiv.org/abs/2506.13585' },
  pass_at_k: { short: 'pass@k', full: 'pass@k', def: 'The probability that at least one of k sampled answers is correct. pass@1 is plain accuracy.' },
  reward_hacking: { short: 'reward hacking', full: 'reward hacking', def: 'When the policy finds a way to get high reward without doing the intended task, e.g. exploiting a flawed verifier or a reward model\'s blind spots.' },
  cot: { short: 'chain of thought', full: 'chain of thought (CoT)', def: 'Intermediate reasoning written out before the final answer. Spending more tokens on reasoning lets a fixed-size model do more computation per question.', link: 'https://arxiv.org/abs/2201.11903' },
  reasoning_model: { short: 'reasoning model', full: 'reasoning model', def: 'An LLM trained (mostly via RLVR) to produce long chains of thought before answering: OpenAI o-series, DeepSeek-R1, Qwen3 thinking mode, Claude extended thinking.' },
  ttc: { short: 'test-time compute', full: 'test-time compute', def: 'Spending more computation at inference time (longer reasoning, multiple samples, search) to get better answers, instead of only a bigger model.' },
  rubric: { short: 'rubric reward', full: 'rubric-based reward', def: 'For tasks with no single right answer, a written checklist of criteria scored by an LLM judge serves as the reward ("Rubrics as Rewards").', link: 'https://arxiv.org/abs/2507.17746' },
  agentic_rl: { short: 'agentic RL', full: 'agentic reinforcement learning', def: 'RL on multi-step tasks where the model calls tools (code execution, search, browsers) inside an environment, and is rewarded on the final outcome.' },
  distillation: { short: 'distillation', full: 'knowledge distillation', def: 'Train a smaller "student" model to imitate a larger "teacher": on the teacher\'s outputs (sequence-level) or its full probability distributions (logit-level).', link: 'https://arxiv.org/abs/1503.02531' },
  opd: { short: 'on-policy distillation', full: 'on-policy distillation', def: 'The student generates its own responses, and the teacher scores every token of them (reverse KL). You get dense per-token feedback on the student\'s actual mistakes. Popular since late 2025.', link: 'https://thinkingmachines.ai/blog/on-policy-distillation/' },
  constitutional: { short: 'Constitutional AI', full: 'Constitutional AI', def: 'Anthropic\'s method of using a written set of principles to have models critique and revise outputs and to generate AI preference labels.', link: 'https://arxiv.org/abs/2212.08073' },
  // ---------------------------------------------------------------- inference
  inference: { short: 'inference', full: 'inference', def: 'Running a trained model to generate outputs (as opposed to training it).' },
  prefill: { short: 'prefill', full: 'prefill', def: 'The first inference phase: process the whole prompt in one parallel forward pass and fill the KV cache. Compute-bound.' },
  decode: { short: 'decode', full: 'decode', def: 'The second inference phase: generate one token per forward pass, reusing the KV cache. Memory-bandwidth-bound.' },
  kv_cache: { short: 'KV cache', full: 'key-value cache', def: 'Stored keys and values from all previous tokens, so each new token only computes its own and attends over the cache. Without it, every step would recompute the whole prefix.' },
  autoregressive: { short: 'autoregressive', full: 'autoregressive generation', def: 'Generate one token, append it to the input, and repeat. Each output depends on all previous ones.' },
  ttft: { short: 'TTFT', full: 'time to first token', def: 'Latency from sending a request to receiving the first output token. Dominated by prefill.' },
  tpot: { short: 'TPOT', full: 'time per output token', def: 'Average latency between output tokens during decode.' },
  batching: { short: 'continuous batching', full: 'continuous (in-flight) batching', def: 'Serving trick: add new requests to, and remove finished ones from, the running batch at every decode step instead of waiting for a whole batch to finish.' },
  paged: { short: 'PagedAttention', full: 'PagedAttention', def: 'vLLM\'s technique of storing the KV cache in fixed-size pages, like OS virtual memory, which eliminates fragmentation and enables sharing.', link: 'https://arxiv.org/abs/2309.06180' },
  prefix_cache: { short: 'prefix caching', full: 'prefix caching', def: 'Reusing the KV cache of a shared prompt prefix (such as a system prompt) across requests.' },
  specdec: { short: 'speculative decoding', full: 'speculative decoding', def: 'A cheap draft model (or extra heads) proposes several tokens; the big model verifies them all in one forward pass and keeps the longest correct prefix. Faster output with identical quality.', link: 'https://arxiv.org/abs/2211.17192' },
  eagle: { short: 'EAGLE-3', full: 'EAGLE-3', def: 'A state-of-the-art speculative-decoding drafter that predicts from the target model\'s own hidden features.', link: 'https://arxiv.org/abs/2503.01840' },
  quant: { short: 'quantization', full: 'quantization', def: 'Storing weights (and/or activations and the KV cache) in fewer bits, e.g. 8 or 4 instead of 16. Less memory and faster inference, with a small quality cost.' },
  disagg: { short: 'disaggregated serving', full: 'prefill/decode disaggregation', def: 'Running prefill and decode on separate GPU pools, because they stress hardware differently (compute vs memory bandwidth).' },
  flashattn: { short: 'FlashAttention', full: 'FlashAttention', def: 'An exact attention algorithm that tiles the computation to stay in fast on-chip memory and never materializes the full T×T matrix. On GPUs it (or a similar fused kernel) is the standard way to compute exact attention.', link: 'https://arxiv.org/abs/2205.14135' },
  // ---------------------------------------------------------------- interpretability & misc
  interp: { short: 'interpretability', full: 'mechanistic interpretability', def: 'Reverse-engineering what a trained network computes internally, down to features and circuits.', link: 'https://transformer-circuits.pub/' },
  sae: { short: 'SAE', full: 'sparse autoencoder', def: 'A wide autoencoder trained to rewrite a layer\'s activations as a sparse combination of many interpretable "features".', link: 'https://transformer-circuits.pub/2023/monosemantic-features' },
  transcoder: { short: 'transcoder', full: 'transcoder', def: 'Like an SAE, but trained to reproduce an MLP\'s output from its input through sparse features. Building block of attribution graphs.' },
  attribution_graph: { short: 'attribution graph', full: 'attribution graph (circuit tracing)', def: 'A graph of which interpretable features caused which others on a specific prompt, built from a transcoder "replacement model".', link: 'https://transformer-circuits.pub/2025/attribution-graphs/methods.html' },
  superposition: { short: 'superposition', full: 'superposition', def: 'Networks represent more features than they have dimensions by using nearly-orthogonal directions, so single neurons are often polysemantic (respond to several unrelated things).', link: 'https://transformer-circuits.pub/2022/toy_model/index.html' },
  induction: { short: 'induction head', full: 'induction head', def: 'A two-head attention circuit that completes patterns like "A B … A → B" by finding the previous occurrence of the current token and copying what came after it. A key mechanism of in-context learning.', link: 'https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html' },
  icl: { short: 'in-context learning', full: 'in-context learning', def: 'The ability to pick up a task from examples or information in the prompt, with no weight updates.' },
  pca: { short: 'PCA', full: 'principal component analysis', def: 'Find the directions of greatest variance in high-dimensional data and project onto the top few, here to draw 128-D vectors in 3-D.' },
  gpu: { short: 'GPU', full: 'graphics processing unit', def: 'Massively parallel processor used for neural-network matmuls. Frontier runs use tens of thousands.' },
  mps: { short: 'MPS', full: 'Metal Performance Shaders', def: 'Apple\'s GPU backend; PyTorch uses it to train on Apple-silicon Macs.' },
  api: { short: 'API', full: 'application programming interface', def: 'A defined way for programs to talk to each other. Here, the local Python server the web page calls.' },
  lora: { short: 'LoRA', full: 'low-rank adaptation', def: 'Parameter-efficient fine-tuning: freeze the model and train a small low-rank update W + B·A (A and B are thin matrices) for some weight matrices. Far less memory than full fine-tuning.', link: 'https://arxiv.org/abs/2106.09685' },
  svd: { short: 'SVD', full: 'singular value decomposition', def: 'Factorizes any matrix as W = U·Σ·Vᵀ: U and V are orthogonal (rotations) and Σ is diagonal (the singular values, the stretch along each "singular direction"). Muon effectively replaces Σ with all ones.', link: 'https://www.youtube.com/watch?v=vSczTbgc8Rc' },
  gelu: { short: 'GELU', full: 'Gaussian Error Linear Unit', def: 'gelu(x) = x · Φ(x), where Φ is the standard normal CDF. A smooth ReLU-like nonlinearity used by GPT-2, BERT and (as GeGLU) Gemma.', link: 'https://arxiv.org/abs/1606.08415' },
  rnn: { short: 'RNN', full: 'recurrent neural network', def: 'A network that reads a sequence one step at a time, carrying a hidden state forward (LSTMs, GRUs). It cannot process all positions in parallel, which is a big reason transformers replaced it.', link: 'https://karpathy.github.io/2015/05/21/rnn-effectiveness/' },
  nat: { short: 'nats', full: 'nats (natural units of information)', def: 'The unit of entropy or cross-entropy when the logarithm is natural (base e). 1 nat ≈ 1.44 bits.', link: 'https://en.wikipedia.org/wiki/Nat_(unit)' },
  utf8: { short: 'UTF-8', full: 'Unicode Transformation Format, 8-bit', def: 'The standard way to store text as bytes: ASCII characters take 1 byte, other characters 2–4 bytes. Byte-level tokenizers start from these 256 possible byte values.', link: 'https://en.wikipedia.org/wiki/UTF-8' },
  nlp: { short: 'NLP', full: 'natural language processing', def: 'The field of computing with human language: translation, parsing, question answering and, now, LLMs.' },
  ml: { short: 'ML', full: 'machine learning', def: 'Building systems that learn behaviour from data rather than being explicitly programmed. Deep learning (large neural networks) is the branch LLMs come from.' },
  cpu: { short: 'CPU', full: 'central processing unit', def: 'The computer\'s general-purpose processor. Fine for small experiments and evaluation; far slower than a GPU for big matrix multiplications.' },
  int4: { short: 'INT4', full: '4-bit integer', def: 'A quantization format with 16 evenly spaced levels (−8…7), scaled per group of weights. Popular for running models locally (GPTQ, AWQ, GGUF Q4).' },
  dsa: { short: 'DSA', full: 'DeepSeek Sparse Attention', def: 'DeepSeek\'s sparse attention (V3.2, GLM-5): a small, fast "lightning indexer" scores all past tokens, and each query attends only to the top-scoring few thousand.', link: 'https://github.com/deepseek-ai/DeepSeek-V3.2-Exp' },
  nsa: { short: 'NSA', full: 'Native Sparse Attention', def: 'A trainable sparse-attention design from DeepSeek (2025) that mixes compressed, selected and sliding-window attention branches.', link: 'https://arxiv.org/abs/2502.11089' },
  mxfp4: { short: 'MXFP4', full: 'microscaling FP4', def: 'The Open Compute Project\'s 4-bit format: E2M1 values in blocks of 32 that share a power-of-two (E8M0) scale. Used for gpt-oss\'s MoE weights.', link: 'https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf' },
  nvfp4: { short: 'NVFP4', full: 'NVIDIA FP4', def: 'NVIDIA\'s 4-bit format: E2M1 values in blocks of 16 with an FP8 (E4M3) scale per block plus one FP32 scale per tensor. Finer scaling than MXFP4, so less accuracy loss.', link: 'https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference' },
  mhc: { short: 'mHC', full: 'manifold-constrained hyper-connections', def: 'DeepSeek-V4\'s replacement for the single residual stream: several parallel residual streams mixed by learned matrices that are constrained so signals stay well-scaled through depth.', link: 'https://arxiv.org/abs/2512.24880' },
  dclm: { short: 'DCLM', full: 'DataComp for Language Models', def: 'An open benchmark and dataset project for pretraining data curation; its classifier-filtered web corpus (DCLM-Baseline) and CORE evaluation score are widely used.', link: 'https://arxiv.org/abs/2406.11794' },
  one_hot: { short: 'one-hot vector', full: 'one-hot vector', def: 'A vector of all zeros except a single 1 at one index, e.g. the token\'s ID. Multiplying a one-hot vector by the embedding matrix just selects that token\'s row.' },
  parallelism: { short: 'parallelism', full: 'data / tensor / pipeline / expert parallelism', def: 'Ways to split training across many GPUs. Data parallelism: each GPU gets different sequences and gradients are averaged. Tensor parallelism: each matrix is split across GPUs. Pipeline parallelism: different layers live on different GPUs. Expert parallelism: different MoE experts live on different GPUs.', link: 'https://huggingface.co/spaces/nanotron/ultrascale-playbook' },
  mixed_precision: { short: 'mixed precision', full: 'mixed-precision training', def: 'Doing most of the arithmetic in a low-precision format (BF16 or FP8) for speed, while keeping master weights and sensitive sums in FP32 for accuracy.', link: 'https://arxiv.org/abs/1710.03740' },
  sigmoid: { short: 'sigmoid', full: 'sigmoid (σ)', def: 'σ(x) = 1/(1+e⁻ˣ). Squashes any number into (0, 1); used for probabilities of yes/no events and inside SiLU.' },
};

const seen = new Set();
export function resetTerms() { seen.clear(); }

/** Render a glossary term. First use in a chapter expands the full name. */
export function T(key, label) {
  const g = GLOSSARY[key];
  if (!g) { console.warn('missing glossary term', key); return label || key; }
  let text = label;
  if (!text) {
    if (!seen.has(key) && g.full && g.full.toLowerCase() !== g.short.toLowerCase()) {
      text = g.full.toLowerCase().includes(g.short.toLowerCase()) ? g.full : `${g.full} (${g.short})`;
    } else text = g.short;
  }
  seen.add(key);
  return `<a class="term" href="#/${termPath(key)}" data-term="${key}">${text}</a>`;
}

export function installTooltips() {
  const tip = document.getElementById('tooltip');
  let cur = null;
  // Clicking a term navigates away, which removes the link before any mouseout fires, so hide explicitly.
  const hide = () => { cur = null; tip.classList.remove('show'); };
  document.addEventListener('click', (e) => { if (e.target.closest?.('.term')) hide(); }, true);
  window.addEventListener('popstate', hide);
  document.getElementById('main')?.addEventListener('scroll', hide, { passive: true });
  window.addEventListener('blur', hide);
  document.addEventListener('mouseover', (e) => {
    const a = e.target.closest?.('.term');
    if (!a || a === cur) return;
    cur = a;
    const g = GLOSSARY[a.dataset.term];
    if (!g) return;
    const title = g.full && g.full.toLowerCase() !== g.short.toLowerCase() ? `${g.short} — ${g.full}` : g.full;
    tip.innerHTML = `<b>${title}</b>${g.def}<div class="tt-more">${TERM_SLUG[a.dataset.term] ? 'Click for the full page, with a live demo' : TERM_TOOL[a.dataset.term] ? 'Click for its tool page' : `Click for the glossary${g.link ? ' · has a deeper link' : ''}`}</div>`;
    const r = a.getBoundingClientRect();
    tip.classList.add('show');
    const tw = tip.offsetWidth, th = tip.offsetHeight;
    let x = Math.min(window.innerWidth - tw - 12, Math.max(12, r.left + r.width / 2 - tw / 2));
    let y = r.top - th - 10;
    if (y < 8) y = r.bottom + 10;
    tip.style.left = x + 'px'; tip.style.top = y + 'px';
  });
  document.addEventListener('mouseout', (e) => {
    const a = e.target.closest?.('.term');
    if (a && !a.contains(e.relatedTarget)) { cur = null; tip.classList.remove('show'); }
  });
}

/** A term that opens a sentence, list item or table cell gets a capital letter ("Backpropagation computes…"). */
export function capitalizeTerms(root) {
  for (const a of root.querySelectorAll('a.term')) {
    const first = a.textContent[0];
    if (!first || first === first.toUpperCase()) continue;
    const block = a.closest('p, li, td, th, dd, dt, summary, h1, h2, h3, h4, h5, div');
    if (!block) continue;
    const r = document.createRange();
    r.setStart(block, 0); r.setEndBefore(a);
    const before = r.toString().replace(/\s+$/, '');
    if (before === '' || (/[.!?]$/.test(before) && !/\b(e\.g|i\.e|vs|etc|al)\.$/.test(before))) a.textContent = first.toUpperCase() + a.textContent.slice(1);
  }
}
