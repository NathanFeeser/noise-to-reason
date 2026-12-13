# Noise to Reason

Live at **https://noisetoreason.com**.

An interactive, visual guide to how modern large language models (LLMs) are built. You train a real (tiny) model on your laptop, and every chart and 3D scene in the guide is drawn from that model's actual weights and activations.

The model goes through the same stages a frontier model does:

| stage | what happens | in our run |
|---|---|---|
| data | generate the TinyWorld corpus (stories, facts, sums) | 60k docs, 2.2M tokens |
| tokenizer | train byte-level BPE (byte-pair encoding) | 512 tokens + 4 special |
| pretraining | next-token prediction | ~800k params, 2,500 steps, 10M tokens; validation loss 6.28 → 0.65 |
| SFT (supervised fine-tuning) | imitate example chat transcripts | facts and 2-number sums 100% on a fixed eval set (the fact questions also appear in training) |
| RL (reinforcement learning) with GRPO (group relative policy optimization) | sample answers, reward the correct ones (checked by a program) | 3-number sums 49% → 78% (greedy); but the written equation becomes *less* faithful (valid work 44% → 22%), a small case of reward hacking that the RL chapter explains |

The model architecture is current (2025–2026 style), not GPT-2:
- RMSNorm (root-mean-square normalization) in a pre-norm layout
- RoPE (rotary position embeddings)
- GQA (grouped-query attention)
- QK-norm (normalizing queries and keys)
- SwiGLU MLPs (the gated feed-forward layer used by most current models)
- tied embeddings
- Muon + AdamW optimizers on a warmup–stable–decay learning-rate schedule

## Run it

You need Python 3.10+ with PyTorch, FastAPI and Uvicorn.

```bash
pip install -r requirements.txt
python -m llm.pipeline        # trains everything into runs/default (about 5–6 min on an M-series Mac)
python -m llm.server          # opens http://localhost:8000
```

You can also start the server first and press **Train** in the Training Lab page.

## Host it

The guide can be hosted read-only so others can use it: a container (`Dockerfile`) in public mode, on Google Cloud Run's
free tier. Full steps, settings, costs and how to take it down are in [docs/DEPLOY.md](docs/DEPLOY.md). In short:

```bash
brew install --cask gcloud-cli && gcloud auth login
scripts/deploy_cloudrun.sh YOUR-PROJECT-ID      # a Google Cloud project with billing turned on
```

## Chapters

0. The map
1. Text → tokens
2. Tokens → vectors (3D embedding space through training)
3. Attention (live heatmaps, a step-by-step softmax that matches PyTorch, RoPE)
4. MLPs & neurons (neuron grid, top-activating contexts, mixture of experts)
5. Trace a forward pass, in 3D
6. Logits, softmax & sampling (temperature / top-k / top-p / min-p on real distributions)
7. Loss & gradient descent (3D optimizer race, backprop by hand, Muon)
8. Trace one training step (real gradients, 3D gradient flow)
9. Pretraining (curves, checkpoint time travel, scaling-law calculator)
10. Supervised fine-tuning (loss masking, before/after)
11. Preferences: RLHF & DPO (in-browser DPO toy)
12. RL with verifiable rewards: GRPO (group advantages, pass rates, live rollouts)
13. Inference & serving (KV cache, speculative decoding, quantization)
14. The frontier, December 2026 (sourced; see `docs/research-2026-12.md`)

The guide also has a Training Lab, ten standalone tool pages (`/tools/…`: calculators and playgrounds lifted out of the chapters, defined in `web/js/tools.js`), thirteen full glossary term pages (`/glossary/…`, in `web/js/terms.js`), comparison pages (`/compare/…`), question pages (`/learn/…`), experiment write-ups (`/experiments/…`), a learning-path page (`/learn-llms`), a code browser ("Read the code"), a Glossary (every acronym is defined and hover-linked) and a Library of courses, books, code and papers.

### How a chapter is laid out

Every chapter follows the same order, so a reader always knows where they are:

1. a "you are here" strip and an **In this chapter** box with the main points in plain words
2. each idea in short paragraphs, followed straight away by the live widget that shows it
3. **formula cards**: the plain-language reading first, then the formula, a key to every symbol, and the lines of code that compute it
4. **code shown in place**, pulled from `llm/` by the server (`/api/source`), so it can never drift from what is running; each block links to the full file in the guide and to GitHub
5. fold-away boxes for optional depth (derivations, caveats, what production models do)
6. **Key ideas to keep**, and a pointer to the next chapter

The helpers for all of this (`tldr`, `recap`, `aside`, `formula`, `src`, `roadmap`) are at the bottom of `web/js/ui.js`.

## Code map

```
llm/data.py        TinyWorld generator, chat data, the arithmetic verifier (RL reward)
llm/tokenizer.py   byte-level BPE
llm/model.py       the transformer, with trace=True hooks for every intermediate tensor
llm/optim.py       Muon, AdamW groups, WSD schedule
llm/infer.py       KV-cache generation, sampling filters, batched group sampling
llm/pipeline.py    pretrain → SFT → GRPO, checkpoints + metrics in runs/<name>/
llm/server.py      local API used by the web app; also serves each page at a real address with its own <head> tags
llm/source.py      finds the code the guide shows in place (functions and classes with their line ranges)
web/               static front end (vanilla JS modules, Three.js, KaTeX; vendored, no build step)
```

## Being found by search engines

Every page has a real address (`/attention`, `/glossary/kv_cache`); old `/#/attention` links still work. So that search
engines and link previews see real text without running JavaScript, the server sends each page with its own title,
description and social tags, and with the chapter's text already in the HTML. That text lives in `web/prerender.json`:

```bash
node scripts/prerender.mjs            # rebuild it after editing any chapter (the deploy script does this too)
node scripts/prerender.mjs --check    # is it up to date?
```

Page titles and descriptions are in `web/js/pages.js`. The server also serves `/robots.txt` and `/sitemap.xml`.
The wider plan (new page types, launch, measurement) is in [docs/seo-content-plan.md](docs/seo-content-plan.md), and drafts for announcing the site are in [docs/launch-kit.md](docs/launch-kit.md).

Numbers quoted in page text come from generated modules in `web/js/data/`: `run.js` (from `runs/default/manifest.json`, rebuilt by the pre-renderer) and `muon-vs-adamw.js` (from `python scripts/exp_muon_vs_adamw.py`).

## Notes

- Everything runs locally and offline. Three.js and KaTeX are vendored in `web/vendor/` under their MIT licenses.
- To publish the guide as a static site later, export the traces to JSON (the API responses are already plain JSON) or run the tiny model in the browser with ONNX Runtime Web.
