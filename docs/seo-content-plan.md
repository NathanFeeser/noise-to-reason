# Getting found: an SEO and content plan for Noise to Reason

Written 13 December 2026. Status: section 1 ("Fix first") was built the same day: real addresses, pre-rendered text, head tags, `robots.txt`, `sitemap.xml` and one site-wide preview image. Still open from that section: per-page preview images, lazy-loading widgets, and registering with Google Search Console and Bing Webmaster Tools. The ten tool pages (type E) were also built that day, at `/tools/<slug>`, with their content in `web/js/tools.js`; they do not yet remember their settings in the address. Thirteen of the seventeen priority glossary term pages (type B) are built, at `/glossary/<slug>`, with content in `web/js/terms.js`. The other four were held back on purpose: speculative decoding is covered by its tool page (the glossary entry links there), and on-policy distillation, test-time compute and sliding-window attention have no live demo, real numbers or code in this project yet, which the plan's own rule requires.

Phase 2 was built the same day: five comparison pages (`/compare/…`), six question pages (`/learn/…`), one experiment write-up (`/experiments/…`) and the `/learn-llms` hub. Seven planned pages were folded into existing ones instead of being written twice, because they answer the same search: temperature vs top-k vs top-p and "what does temperature do" (the sampling playground), RMSNorm vs LayerNorm vs BatchNorm (the RMSNorm glossary page), "how much does it cost to train an LLM" (the cost calculator), the reward-hacking write-up (the reward-hacking glossary page), and the Muon vs AdamW experiment (the comparison page, which contains the measured run). Each hub lists them. Launch drafts are in [launch-kit.md](launch-kit.md); nothing has been posted. The rest of section 3 onward is a proposal.

## The short answer

Yes, add pages outside the main guide. But do it second. Today the site is **invisible to search engines**, so new pages would inherit the same problem. The order that makes sense:

1. **Make the site indexable** (about a week of work). Nothing else pays off until this is done.
2. **Give every chapter and every glossary term its own real page.** This is content you already have: 15 chapters and 186 glossary terms.
3. **Add four kinds of new pages** that each answer one search and hand the reader to the guide: comparisons ("GRPO vs PPO"), question explainers ("why can't ChatGPT count the r's in strawberry"), standalone tools (calculators and playgrounds), and experiment write-ups.
4. **Launch it to people**, not just to Google. For a new domain, a good Hacker News or Reddit launch will bring more readers in a week than search will in the first three months, and the links it earns are what make search work later.

The one thing no competitor has: **every page can run a real model live and show the code that ran.** The plan below leans on that everywhere. A page that only restates a definition will lose to NVIDIA, IBM and DataCamp. A page where the reader drags a slider on a real model will not.

## 1. Fix first: the site cannot be indexed today

What I checked on the live site:

| check | result | why it matters |
|---|---|---|
| Chapter addresses | `noisetoreason.com/#/attention` | Search engines ignore everything after `#`. To Google, the whole guide is **one page**. |
| What that one page contains | An empty shell; all text is drawn by JavaScript after calling the API | Crawlers that don't run JavaScript see no content at all. Google does run it, but slowly and unreliably. |
| `robots.txt` | 404 | Not fatal, but there is nowhere to point crawlers at a sitemap. |
| `sitemap.xml` | 404 | Search engines have no list of pages. |
| Meta description, social preview tags | none | Links shared on X, Slack, Discord, LinkedIn show no title card or image. |
| Is the domain in search results? | A search for the domain returned nothing from it | Consistent with the above. (The search tool I used may not support `site:` queries, so confirm in Google Search Console.) |

### What to build

- **Real addresses.** `/attention`, `/glossary/kv-cache`, `/compare/grpo-vs-ppo`. Keep the `#/…` links working by redirecting them in the browser.
- **Text in the HTML.** Each page's prose, headings, formulas-in-words and code must be in the HTML the server sends. Widgets can still load afterwards. The chapter text is already static template strings, so the simplest route is a small build step (or a server route) that renders each chapter's template to an HTML file. The widgets then attach to that page as they do now.
- **Per-page head tags.** A unique `<title>`, a meta description, a canonical link, Open Graph and Twitter card tags, and a preview image per page. Screenshots of the widgets make excellent preview images.
- **`robots.txt` and `sitemap.xml`**, generated from the same chapter list the sidebar uses.
- **Structured data** (JSON-LD): `LearningResource` or `Course` for the guide, `DefinedTerm` for glossary pages, `FAQPage` where a page answers listed questions, `BreadcrumbList` everywhere.
- **Speed.** Don't load Three.js (2 MB) on pages that have no 3-D scene. Load widgets when they scroll into view. Search engines measure this, and so do impatient readers.
- **Google Search Console and Bing Webmaster Tools.** Verify the domain, submit the sitemap. This is also the only free source of real search numbers for your own site.

One hosting note: Cloud Run scales to zero, so the first visit after a quiet period waits for a cold start. Crawlers will hit that too. Static HTML for the text (served from the container, or from a free static host in front of it) removes the problem for everything except the live widgets.

## 2. How this plan was researched, and its limits

- **Demand:** I queried Google's autocomplete for about 80 seed phrases covering every chapter. Autocomplete only suggests things people actually search, so each phrase quoted below is real demand. The raw results are reproducible with the seeds listed in the appendix.
- **Competition:** I looked at who currently ranks for a sample of the target phrases.
- **What I could not get:** search *volumes*. Those need a paid tool (Ahrefs, Semrush) or Google Keyword Planner with an Ads account. So priorities below are judgement: demand shown by autocomplete, how strong the current results are, and how well the site's existing material fits. Before investing in the long tail, spot-check ten or so phrases in Keyword Planner.

### What the research showed

1. **People search for exactly what the guide teaches**, in three shapes: "what is X", "X vs Y", and "X explained (simply / visually / with code)". Autocomplete offers "self attention explained visually", "backpropagation visually explained", "gradient descent explained visually", "learn llm visually" and "attention mechanism visualization". Visual is the guide's whole identity.
2. **Glossary pages rank.** For "what is kv cache in llm", the top non-paper results are NVIDIA's glossary and Real Python's glossary: single-term definition pages. The guide has 186 terms already written.
3. **Comparison searches are specific and under-served.** "grpo vs ppo vs dpo", "rlhf vs rlvr vs rlcd", "adamw vs muon", "top p vs top k vs temperature", "rmsnorm vs layernorm vs batchnorm", "fine tuning vs rag", "lora vs qlora", "nanogpt vs nanochat". Current results are vendor blogs and Medium posts, none interactive.
4. **People search for calculators.** "llm training cost calculator", "chinchilla scaling laws calculator", "what is kv cache memory". The guide already has all three as widgets buried inside chapters.
5. **The newest topics have the weakest competition.** Muon, GRPO and its variants, RLVR, on-policy distillation, reward hacking, multi-head latent attention: results are papers and a handful of blog posts. The guide covers all of them with a running example. The big sites own the old head terms ("what is a transformer model" suggests "…ibm").
6. **There is a "build one yourself" audience.** "build llm from scratch github", "train your own llm locally", "how long does it take to train a small llm", "tiny llm karpathy", "training llm on laptop". A model that trains in six minutes on a laptop is a direct answer.

## 3. The page types

Six kinds of page. Each has one job: answer a search fully, then make the next step into the guide obvious.

| type | address | how many | new writing needed | why it can win |
|---|---|---|---|---|
| **A. Chapters** | `/attention` | 15 | none (already written) | Deep, interactive, current to 2026 |
| **B. Glossary terms** | `/glossary/kv-cache` | 186 | expand the best ~40; the rest start from the existing definition | Proven format; each links to the chapter that demonstrates the term |
| **C. Comparisons** | `/compare/grpo-vs-ppo` | ~25 | a table, a paragraph per side, "when to use which" | Under-served; side-by-side demos where possible |
| **D. Questions** | `/learn/why-llms-cant-count-letters` | ~25 | 600–1,000 words each around one existing widget | Curiosity searches with a live answer |
| **E. Tools** | `/tools/tokenizer` | ~10 | a short intro; the widget already exists | Tools earn links and repeat visits |
| **F. Experiments** | `/lab/reward-hacking-in-200-steps` | ~8 | original results from the model | Original data is what other writers cite |

Plus a handful of **hub pages** that group the above: `/learn-llms`, `/glossary`, `/compare`, `/tools`.

### The template every page follows

The same order as a chapter, shortened, so the site feels like one thing:

1. **The answer in two sentences**, at the very top. (This is also what search engines quote.)
2. **The live demo**, straight away: one widget running the real model.
3. **How it works**, in short paragraphs, with a formula card where one is needed.
4. **The code**, pulled live from `llm/`, as in the chapters.
5. **Common questions** (three to five, taken from autocomplete and "people also ask").
6. **Go deeper:** a prominent link to the chapter, then related glossary terms and comparisons.

Rules that keep this honest and safe:

- **No page without something the reader can't get elsewhere**: a live demo, real numbers from the model, or the running code. If a planned page has none, fold it into another page.
- **Every term defined or linked**, as in the guide.
- **Same accuracy bar as the guide.** Numbers come from `runs/default/manifest.json`, never from memory. Claims about other models carry a source and a date.
- **One page per search intent.** "What is GRPO" (glossary) and "GRPO vs PPO" (comparison) are different intents. "What is top-p" and "what is nucleus sampling" are the same one: one page, both phrases.

## 4. The backlog

Priority: **1** = do first (clear demand, weak competition or exceptional fit), **2** = next, **3** = later. "Reuses" names the existing widget or code that makes the page more than text.

### A. Chapters as real pages (priority 1, no new writing)

Each needs only a title and description written for search. Suggested titles:

| chapter | search-facing title | phrases it should capture |
|---|---|---|
| The map | How LLMs work: a visual, runnable guide | "how do llms work", "how do llms work under the hood", "learn llm visually" |
| Text → tokens | Tokenization and byte-pair encoding, with a live tokenizer | "what is tokenization llm", "byte pair encoding explained", "byte pair encoding example" |
| Tokens → vectors | What are embeddings? Watch them form in 3-D | "what are embeddings in llms" |
| Attention | Self-attention explained visually, with real attention maps | "self attention explained visually", "attention mechanism visualization", "attention mechanism formula" |
| MLPs & neurons | What the MLP layers in a transformer do | "what is swiglu", "mixture of experts explained" |
| Forward pass | A transformer forward pass in 3-D | "llm visualization 3d", "transformer architecture explained visually" |
| Sampling | Temperature, top-k, top-p and min-p on a real model | "what is temperature in llm", "top p vs top k vs temperature" |
| Loss & gradient descent | Cross-entropy, backpropagation and optimizers, visually | "backpropagation visually explained", "gradient descent explained visually", "what is cross entropy loss in llm" |
| One training step | One LLM training step, traced end to end | "how are llms trained step by step" |
| Pretraining | Pretraining an LLM from random noise, checkpoint by checkpoint | "what is pretraining in llm", "llm scaling laws explained" |
| SFT | Supervised fine-tuning: how a base model learns to chat | "what is sft in ai", "what is chat template in llm" |
| Preferences | RLHF and DPO explained, with a DPO demo in your browser | "rlhf vs dpo", "what is dpo" |
| RL / GRPO | GRPO explained: reinforcement learning with verifiable rewards | "what is grpo in llm", "reinforcement learning with verifiable rewards", "reward hacking llm" |
| Inference | LLM inference: KV cache, batching, speculative decoding, quantization | "llm inference explained", "what is kv cache in llm inference" |
| The frontier | LLM architectures in 2026, compared | "deepseek architecture explained", "llm scaling laws 2026" |

### B. Glossary term pages

Publish all 186 from the existing definitions, but **expand these first** with a demo, the code, and a link to the chapter. They are grouped by how strong the opportunity looks.

**Priority 1: newer terms, thin competition, strong fit**

| page | phrases seen in autocomplete | reuses |
|---|---|---|
| GRPO | "what is grpo in ai / in rl / in llm" | group-advantage widget, `Run.rl` |
| RLVR | "reinforcement learning with verifiable rewards (rlvr)", "…deepseek" | the verifier `parse_answer`, RL curves |
| Reward hacking | "reward hacking ai / examples / llm / in reinforcement learning" | the "work is valid" curve: a real example |
| Muon optimizer | "muon optimizer explained", "muon optimizer vs adamw" | optimizer race, `Muon.step` |
| KV cache | "what is kv cache in llm / memory / quantization / compression / offloading" | cache animation, memory calculator |
| Grouped-query attention | "grouped query attention explained / code / pytorch" | `Attention.forward`, calculator |
| Rotary position embedding | "rotary position embedding explanation / formula / code / pytorch" | RoPE clocks widget, `apply_rope` |
| RMSNorm | "rmsnorm vs layernorm" | `RMSNorm` (four lines of code) |
| SwiGLU | "what is swiglu activation / ffn", "what does swiglu stand for" | activation plot, `SwiGLU.forward` |
| Multi-head latent attention | "multi head latent attention explained / deepseek" | KV calculator (MLA row) |
| Speculative decoding | "speculative decoding llm / draft model / vs mtp / llama.cpp" | speed-up calculator |
| On-policy distillation | "on-policy distillation (opd)", "…thinking machines" | text + sourced examples |
| Logit lens | "logit lens llm / paper" | 3-D forward pass labels, `logit_lens` |
| Sliding-window attention | "sliding window attention explained / kv cache" | KV calculator |
| Mixture of experts | "mixture of experts llm / architecture / vs dense model" | formula card, frontier table |
| Chat template | "what is chat template in llm", "apply_chat_template" | loss-mask widget |
| Test-time compute | "test time compute meaning / scaling" | frontier section |

**Priority 2: established terms, more competition, still a good fit**

Token, tokenizer, byte-pair encoding, embedding, context window, logit, softmax, temperature, top-k, top-p (nucleus), min-p, entropy, perplexity, cross-entropy loss, gradient, backpropagation, learning rate, AdamW, weight decay, warmup, gradient clipping, base model, pretraining, SFT, loss mask, RLHF, DPO, PPO, reward model, KL divergence, policy gradient, advantage, quantization (FP8, FP4), FlashAttention, PagedAttention, continuous batching, prefix caching, chain of thought, reasoning model, distillation, LoRA, superposition, sparse autoencoder, mechanistic interpretability, scaling laws, Chinchilla.

**Priority 3:** the remaining terms, published from the short definition with links.

A caution: 186 short pages of two sentences each is the kind of "thin content" search engines discount. Publish the short ones only once the expanded ones exist, and make each short page link to the chapter section where the term is used. If a term can't support even that, leave it on the single glossary list.

### C. Comparison pages

| page | phrases seen in autocomplete | reuses | pri |
|---|---|---|---|
| GRPO vs PPO vs DPO | "grpo vs ppo", "grpo vs ppo vs dpo", "grpo vs ppo explained" | RL and preferences chapters; current results are vendor blogs | 1 |
| RLHF vs RLVR vs RLAIF | "rlhf vs rlvr", "rlhf vs rlaif vs rlvr", "rlhf vs rlvr vs rlcd" | both post-training chapters | 1 |
| AdamW vs Muon | "adamw vs muon", "muon optimizer vs adamw" | **run both** in the Lab and publish the curves | 1 |
| Temperature vs top-k vs top-p vs min-p | "top p vs top k vs temperature", "top p top k llm" | live distribution widget | 1 |
| RMSNorm vs LayerNorm vs BatchNorm | "rmsnorm vs layernorm vs batchnorm" | code | 1 |
| Pretraining vs fine-tuning vs post-training | "fine tuning vs pre training", "fine tuning vs post training", "what is pretraining and post training" | checkpoint time-travel | 1 |
| SFT vs RL (fine-tuning vs reinforcement learning) | "fine tuning vs reinforcement learning", "rlhf vs sft" | SFT vs RL model on the same sums | 1 |
| RLHF vs DPO | "rlhf vs dpo" | in-browser DPO demo | 2 |
| AdamW vs Adam vs SGD | "adamw vs adam", "adamw vs sgd with momentum" | optimizer race | 2 |
| Mixture of experts vs dense models | "mixture of experts vs dense model" | frontier table | 2 |
| MHA vs GQA vs MLA (attention memory) | derived from GQA and MLA searches | KV calculator | 2 |
| Full vs sliding-window vs sparse vs linear attention | "sliding window attention beats linear attention" | frontier section 1 | 2 |
| Speculative decoding vs multi-token prediction | "speculative decoding vs mtp" | calculator | 2 |
| nanoGPT vs nanochat vs Noise to Reason | "nanogpt vs nanochat" | honest feature table | 2 |
| GRPO vs DAPO vs GSPO vs Dr. GRPO | derived; the RL chapter already has this table | RL chapter | 2 |
| Reasoning model vs standard LLM | "what is a reasoning model vs llm", "what is a non reasoning model" | RL chapter | 2 |
| Fine-tuning vs distillation | "fine tuning vs distillation" | text | 3 |
| LoRA vs full fine-tuning | "lora vs fine tuning", "lora vs qlora" | text only: the guide doesn't run LoRA, so this is weaker | 3 |
| Fine-tuning vs RAG | "fine tuning vs rag" | off-topic for the guide and very competitive: skip or keep short | 3 |
| FP8 vs FP4 vs INT4 quantization | derived from "what is quantization level in llm" | quantization widget | 3 |
| Cosine vs warmup–stable–decay schedules | derived | schedule widget | 3 |
| BPE vs WordPiece vs SentencePiece | derived from BPE searches | tokenizer | 3 |
| Greedy vs sampling | derived | generation widget | 3 |
| LLM vs SLM | "llm vs slm" | the 800k-parameter model as the extreme case | 3 |

### D. Question pages

| page | phrases seen in autocomplete | reuses | pri |
|---|---|---|---|
| Why can't ChatGPT count the r's in "strawberry"? | "how many r's in strawberry chatgpt / ai" | live tokenizer showing the split | 1 |
| How do LLMs work, under the hood? | "how do llms work under the hood / in simple terms / simple" | 3-D forward pass; the hub for the whole guide | 1 |
| How to build an LLM from scratch (and train it in 6 minutes) | "how to build an llm from scratch", "build llm from scratch python / github" | the pipeline and repository | 1 |
| Can you train an LLM on a laptop? | "train your own llm locally", "training llm on laptop", "how long does it take to train a small llm" | real timings from the run | 1 |
| How much does it cost to train an LLM? | "how much does it cost to train an llm (from scratch / a small / a frontier)" | compute calculator | 1 |
| How do reasoning models work? | "how do reasoning models work (llm)", "what is a reasoning model in ai" | GRPO run | 1 |
| What does temperature actually do? | "what is temperature in llm settings / inference / generation" | distribution widget | 1 |
| What is the smallest LLM that can do something useful? | "smallest llm", "smallest llm ever / in the world", "tiny llm" | this model: 800k parameters, and what it can and can't do | 1 |
| How long does it take to train an LLM? | "how long does it take to train an llm / a 1b llm" | calculator + scaling laws | 2 |
| What is a token, and why do AI companies charge by them? | "what is a token in ai (usage / context / and how does it work)" | tokenizer | 2 |
| What is a context window, and why is it limited? | "what is context window in ai / llm" | KV calculator | 2 |
| Why does the same prompt give different answers? | derived from temperature searches | sampling widget with fixed seed | 2 |
| Why do LLMs hallucinate? | "why do llms hallucinate (so much)" | easy vs hard tokens in the training-step widget; be careful not to over-claim | 2 |
| How does a model "know" a cow says moo? | derived ("how might llms store facts") | neuron explorer, embeddings | 2 |
| What does an LLM learn first? | derived | the "what gets learned, in what order" table and checkpoints | 2 |
| What happens inside ChatGPT when you press Enter? | "how does chatgpt work in simple terms" | forward pass + inference | 2 |
| How many parameters does an LLM need? | "how many parameters in gpt…" | shrink the model in the Lab and report | 2 |
| Why are LLMs trained on GPUs? | derived | matrix-multiply framing; lighter fit | 3 |
| What is a base model? | "what is a base model" (ambiguous: cars and phones dominate) | before/after SFT widget | 3 |
| Why does word order matter to a transformer? | derived from RoPE searches | RoPE widget | 3 |
| Why do neural networks need nonlinearities? | derived | activation plot | 3 |
| What is a loss curve, and how do you read one? | "what is pretraining loss" | real curves | 3 |
| Do LLMs really "think step by step"? | "what is chain of thought reasoning / monitoring" | the unfaithful-work result | 2 |
| How does speculative decoding give a free speed-up? | "speculative decoding performance or illusion" | calculator | 3 |
| Why did everyone switch to mixture-of-experts? | derived | frontier table | 3 |

### E. Tool pages

Each is an existing widget on its own page with a short introduction, a shareable address that remembers its settings, and a link to the chapter.

| tool | phrases seen in autocomplete | exists today as | pri |
|---|---|---|---|
| LLM training cost and compute calculator | "llm training cost calculator", "chinchilla scaling laws calculator", "llm training cost estimation" | pretraining chapter widget | 1 |
| KV-cache memory calculator | "what is kv cache memory", context-window searches | inference chapter widget | 1 |
| Tokenizer playground (watch BPE merge) | "byte pair encoding example", "byte pair encoding tokenizer" | tokens chapter widgets | 1 |
| Sampling playground | "top p top k temperature" | sampling chapter widget | 1 |
| Attention visualizer | "attention mechanism visualization", "interactive transformer visualization" | attention chapter widget | 1 |
| 3-D transformer forward pass | "llm visualization 3d / website / tool" | forward chapter | 1 |
| Speculative-decoding speed-up calculator | "speculative decoding draft model" | inference chapter widget | 2 |
| Optimizer race | "adamw vs sgd", "gradient descent explained visually" | loss chapter widget | 2 |
| Quantization explorer | "what is quantization level in llm" | inference chapter widget | 2 |
| Embedding explorer | "what are embeddings" | embeddings chapter widget | 2 |

Note that "llm visualization" already has a well-loved result (bbycroft.net). Don't try to displace it: the difference to state is that this one runs a model that goes on to be fine-tuned and RL-trained, at every checkpoint.

### F. Experiment write-ups

These are the pages other people link to, because they contain results that exist nowhere else. Each is one run in the Training Lab plus an honest write-up.

| page | what it shows | pri |
|---|---|---|
| We watched an 800k-parameter model learn to cheat in 200 steps | the reward-hacking result that the RL chapter is built on, as a standalone story | 1 |
| Muon vs AdamW on a model you can train in six minutes | both runs, same seed, curves side by side | 1 |
| What a language model learns first: 2,500 steps, one checkpoint at a time | frequencies → grammar → facts → arithmetic, with samples | 1 |
| What happens to RL when the group size is 2? | the zero-advantage failure, measured | 2 |
| Fixing the reward: does checking the work stop the cheating? | the "try fixing it" exercise, actually run | 2 |
| Can fine-tuning rescue a badly pretrained model? | pretrain for 300 steps, then SFT | 2 |
| How small can it get and still add? | shrink width and depth, report arithmetic accuracy | 2 |
| The tokens that never appear | the collapsed never-seen embeddings, and the link to "glitch tokens" | 3 |

### Hub pages

| page | purpose | phrases |
|---|---|---|
| `/learn-llms` | A reading path with time estimates; compares honestly with Karpathy's Zero to Hero, 3Blue1Brown, Raschka's book and CS336, and says who this guide is for | "llm course", "learn llm from scratch", "learn llm fundamentals", "llm from scratch" |
| `/glossary` | Index of all terms, grouped by chapter | "llm glossary of terms", "ai llm glossary" |
| `/compare`, `/tools`, `/lab` | Indexes of types C, E and F | internal linking |

## 5. Getting the first readers (this matters more than keywords at the start)

A new domain with no links ranks for very little, however good the pages are. Links come from people seeing the thing. Suggested sequence, after section 1 is done:

1. **Show HN.** The guide is unusually well suited: runnable, open source, no sign-up, a clear "trained in 6 minutes on a laptop" hook. Lead with the 3-D forward pass or the reward-hacking result. Make sure the server can take the traffic first: raise the Cloud Run instance cap for the day, and confirm the per-visitor rate limit behaves.
2. **Reddit:** r/LocalLLaMA, r/MachineLearning (as a project post), r/learnmachinelearning. One specific thing per post (a tool or an experiment), not "here is my site".
3. **X and Bluesky:** short screen recordings of single widgets. The embeddings forming in 3-D and the optimizer race are the most visual.
4. **Lists and directories:** pull requests to "awesome" lists for LLM learning resources and visualization; the guide's own Library page cites many authors who may link back if told.
5. **GitHub:** the repository is public now. Add topics, a short description, a preview image and a GIF at the top of the README; link the site prominently.
6. **Newsletters** that cover ML education and tooling: a short, specific pitch built around one experiment write-up.

## 6. Measuring

- **Search Console:** impressions and clicks per page and per query. Review monthly; promote queries where a page sits at positions 5–20 by improving that page.
- **Privacy-friendly analytics** (for example Plausible or GoatCounter): which entry pages lead people into the guide, and how far they read. The number to watch is the share of visitors arriving on a glossary, comparison or tool page who then open a chapter.
- **Links:** who links to which page. Tools and experiments should earn most of them.

Expect little from search for the first two to three months. Launch traffic comes first; search follows the links.

## 7. Suggested order of work

| phase | what | rough size |
|---|---|---|
| **0** | Real addresses, text in the HTML, head tags, sitemap, robots, Search Console, preview images | about a week |
| **1** | Chapters live at real addresses with search-facing titles; the 17 priority-1 glossary pages; the 6 priority-1 tools | 1–2 weeks |
| **2** | Priority-1 comparisons (7), questions (8) and experiments (3); the `/learn-llms` hub | 2–3 weeks |
| **Launch** | Show HN, Reddit, social clips, list submissions | a few days, timed after phase 2 |
| **3** | Priority-2 pages across all types, guided by what Search Console shows people are finding | ongoing |
| **4** | The long tail of glossary terms and priority-3 pages | ongoing |

## 8. Risks and how to avoid them

- **Thin or repetitive pages.** Many near-identical short pages can drag the whole site down. Keep the "something you can't get elsewhere" rule, and merge pages that share an intent.
- **Accuracy drift.** More pages means more places for a number to go stale. Pull numbers from the manifest at render time, as the chapters do, and date every claim about other models.
- **The frontier content ages fastest.** Put the "as of" date in the title and page, and plan a refresh every few months; search engines reward visibly maintained pages on fast-moving topics.
- **Server load.** Every interactive page calls the model. Cache common API responses, keep text static, and load widgets only when they scroll into view.
- **Chasing head terms.** "What is a transformer" belongs to IBM, NVIDIA and Wikipedia. Target the specific, newer and comparative phrases first; the head terms come later, if at all.

## Appendix: seed phrases used for the autocomplete research

how do llms work · how does chatgpt work · what is a transformer model · how to build an llm · build llm from scratch · train your own llm · what is a token in ai · what is tokenization llm · byte pair encoding · what are embeddings · attention mechanism · self attention explained · what is kv cache · rotary position embedding · grouped query attention · what is swiglu · rmsnorm vs layernorm · what is temperature in llm · top p vs top k · what is cross entropy loss · backpropagation explained · adamw vs · muon optimizer · what is pretraining · fine tuning vs · what is sft · rlhf vs · what is dpo · what is grpo · grpo vs ppo · reward hacking · reinforcement learning with verifiable rewards · what is a reasoning model · how do reasoning models work · mixture of experts · what is quantization llm · speculative decoding · llm inference explained · what is perplexity in · logit lens · llm visualization · transformer explained visually · interactive transformer · llm course · learn llm · llm from scratch · nanogpt vs · karpathy zero to hero · llm glossary · llm vs · how many parameters · what is context window · why do llms hallucinate · how many r's in strawberry · what is a base model · what is distillation llm · lora vs · what is chat template · what is a logit · softmax explained · gradient descent explained · what is superposition in neural networks · sparse autoencoder · mechanistic interpretability · what is flash attention · sliding window attention · deepseek architecture · what is multi-head latent attention · scaling laws llm · chinchilla scaling · llm training cost · how much does it cost to train an llm · how long does it take to train an llm · train llm on laptop · smallest llm · tiny llm · what is chain of thought · test time compute · on-policy distillation

Competition was sampled for: "grpo vs ppo explained", "what is kv cache in llm", "top p vs top k vs temperature", "adamw vs muon optimizer", "rlhf vs rlvr".
