# Launch kit

Drafts for announcing Noise to Reason. Nothing here has been posted: these need your accounts and your voice,
so edit freely. Written 13 December 2026, after phases 0–2 of [seo-content-plan.md](seo-content-plan.md).

## Before you post

- [ ] **Decide about traffic.** The site runs on one small Cloud Run instance (`--max-instances 1`, 20 requests
      at a time) to stay inside the free tier. A Hacker News front page can send hundreds of people at once, and
      most pages call the model. With the current cap, many of them would see errors or a slow site. Raising the cap
      for a day (`gcloud run services update llm-atlas --region us-central1 --max-instances 5`) fixes that but can
      cost money. Text and code are in the HTML either way, so pages stay readable even when the widgets are busy.
- [ ] **Check the rate limit.** `ATLAS_RATE_PER_MIN` is 240 requests per visitor per minute. Many people behind
      one office or university address share that allowance.
- [ ] **Open the site in a private window** and click through the page you are going to link.
- [ ] **Put the link and a short GIF at the top of the GitHub README.** People who arrive from a post look there next.
- [ ] **Be around for a few hours** after posting to answer questions. That matters more than the wording.

## What to lead with

One specific, checkable thing per post beats "here is my site". The strongest candidates:

| hook | link |
|---|---|
| A tiny model that learned to cheat its reward in 200 steps, with the curves | `/glossary/reward-hacking` |
| The whole lifecycle (pretrain → fine-tune → RL) on one model that trains in minutes | `/` |
| A 3-D forward pass you can run at any training checkpoint | `/tools/transformer-3d` |
| Muon vs AdamW, measured on the same model | `/compare/adamw-vs-muon` |
| What a model learns first, checkpoint by checkpoint | `/experiments/what-a-model-learns-first` |

## Hacker News (Show HN)

**Title options** (HN strips hype; plain is better):

- Show HN: Noise to Reason – a visual, runnable guide to how LLMs are built
- Show HN: I trained an 800k-parameter LLM through pretraining, SFT and GRPO, and made every step interactive
- Show HN: A tiny LLM that learns to cheat its reward in 200 steps (interactive)

**Link:** https://noisetoreason.com

**First comment (draft):**

> I wanted a guide to modern LLMs where nothing is a static diagram, so I built one around a single small model
> (about 800k parameters) that goes through the same stages as a real one: BPE tokenizer, pretraining, supervised
> fine-tuning, then RL with GRPO and a programmatic reward. It trains end to end on a laptop in a few minutes.
>
> Every chart and 3-D scene is drawn from that model's actual weights and activations. Each formula comes with a
> plain-language reading and the lines of code that compute it, and the code shown is the code that is running.
>
> The part I found most interesting to build: the RL reward only checks the final number of a sum, and you can watch
> the model's accuracy rise while its written working gets *less* correct: https://noisetoreason.com/glossary/reward-hacking
>
> The architecture is 2025–26 style rather than GPT-2 (RMSNorm, RoPE, grouped-query attention, SwiGLU, Muon + AdamW).
> Code: https://github.com/NathanFeeser/noise-to-reason
>
> It's a small shared server, so the live widgets may be slow if many people are on at once. Feedback on what is
> unclear or wrong is very welcome.

## Reddit

**r/LocalLLaMA** (likes concrete, runnable things; lead with a tool or the experiment):

> **I made every stage of LLM training interactive on a model small enough for a laptop**
>
> One 800k-parameter model, taken from random weights through pretraining, fine-tuning and GRPO. You can scrub
> through checkpoints, inspect attention heads and neurons, and see the RL run reward-hack its verifier.
> Trains in a few minutes; code is open. [link]

**r/MachineLearning** (use the [P] project tag; be precise, mention limits):

> **[P] Noise to Reason: an interactive guide built on one small model through pretraining, SFT and GRPO**
>
> A teaching resource, not a result. Modern components (RoPE, GQA, QK-norm, SwiGLU, Muon), every figure drawn from
> real checkpoints, formulas paired with the code that implements them. Includes a small measured Muon vs AdamW
> comparison and a reward-hacking case under RLVR. Corrections welcome. [link]

**r/learnmachinelearning** (beginners; lead with the learning path):

> **A free visual course on how LLMs work, where you can run everything** [link to /learn-llms]

## Short clips for X / Bluesky / LinkedIn

Screen recordings of 10–20 seconds, one idea each, with one line of text and the link to that page:

1. Embeddings organizing themselves in 3-D as the timeline is scrubbed (`/tools/embedding-explorer`).
2. The optimizer race (`/tools/optimizer-race`).
3. The 3-D forward pass with the logit-lens labels sharpening (`/tools/transformer-3d`).
4. Typing into the tokenizer, then "How many r's are in strawberry?" (`/learn/why-llms-cant-count-letters`).
5. The reward curve rising while "work is valid" falls (`/glossary/reward-hacking`).

## Lists and people

- Pull requests to "awesome" lists for LLM learning resources and for ML visualization.
- A short note to authors whose work the Library page recommends, where the guide builds directly on it.
- Newsletters covering ML education: pitch one experiment, not the whole site.

## Afterwards

- Note which page people land on and where they go next (Search Console shows queries; server logs show paths).
- Fix whatever confused people first. Launch comments are the best review the guide will get.
