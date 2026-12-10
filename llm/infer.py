"""
Inference: prefill + decode with a KV cache, and the sampling knobs every API exposes.

  prefill : run the whole prompt through the model once, filling the KV cache
  decode  : feed ONE new token at a time; attention reads past keys/values from the cache
  sample  : logits -> (temperature, top-k, top-p, min-p) -> probabilities -> pick a token
"""

from __future__ import annotations

import time

import torch


def filter_logits(logits, temperature=1.0, top_k=0, top_p=1.0, min_p=0.0):
    """Return (probabilities, kept_mask) after applying the usual sampling filters."""
    if temperature <= 0:
        probs = torch.zeros_like(logits)
        probs.scatter_(-1, logits.argmax(-1, keepdim=True), 1.0)
        return probs, probs > 0
    logits = logits / temperature
    keep = torch.ones_like(logits, dtype=torch.bool)
    if top_k and top_k > 0:
        kth = torch.topk(logits, min(top_k, logits.size(-1)), dim=-1).values[..., -1:]
        keep &= logits >= kth
    probs = logits.masked_fill(~keep, float("-inf")).softmax(-1)
    if top_p < 1.0:
        sp, si = probs.sort(-1, descending=True)
        cum = sp.cumsum(-1)
        # keep the smallest prefix whose mass reaches top_p (the top token is always kept)
        drop_sorted = (cum - sp) >= top_p
        drop_sorted[..., 0] = False
        drop = torch.zeros_like(keep).scatter(-1, si, drop_sorted)
        keep &= ~drop
        probs = logits.masked_fill(~keep, float("-inf")).softmax(-1)  # renormalize before the next filter
    if min_p and min_p > 0:
        keep &= probs >= min_p * probs.max(-1, keepdim=True).values
    probs = logits.masked_fill(~keep, float("-inf")).softmax(-1)
    return probs, keep


@torch.no_grad()
def generate(model, tok, prompt_ids, max_new=60, temperature=0.8, top_k=0, top_p=1.0, min_p=0.0,
             stop_ids=(), seed=None, record=False, n_top=8):
    """Single-sequence generation with a KV cache. With record=True, returns per-step details."""
    model.eval()
    gen = torch.Generator().manual_seed(seed) if seed is not None else None
    caches = [{"len": 0} for _ in model.blocks]
    ids = list(prompt_ids)[-model.cfg.max_seq:]
    steps = []
    x = torch.tensor([ids])
    t0 = time.perf_counter()
    logits, _, _ = model(x, kv_caches=caches)
    for c in caches:
        c["len"] = len(ids)
    prefill_ms = (time.perf_counter() - t0) * 1000
    out = []
    for _ in range(max_new):
        if len(ids) >= model.cfg.max_seq:
            break
        last = logits[0, -1]
        probs, keep = filter_logits(last, temperature, top_k, top_p, min_p)
        nxt = int(torch.multinomial(probs, 1, generator=gen)) if temperature > 0 else int(probs.argmax())
        if record:
            raw = last.softmax(-1)
            top = torch.topk(raw, n_top)
            steps.append({
                "token": nxt, "text": tok.token_str(nxt),
                "p_raw": float(raw[nxt]), "p_sampled": float(probs[nxt]),
                "kept": int(keep.sum()),
                "top": [{"id": int(i), "text": tok.token_str(int(i)), "p": float(p),
                         "logit": float(last[i]), "p_filtered": float(probs[i])}
                        for p, i in zip(top.values, top.indices)],
                "entropy": float(-(raw * raw.clamp_min(1e-12).log()).sum()),
            })
        ids.append(nxt)
        out.append(nxt)
        if nxt in stop_ids or len(out) >= max_new or len(ids) >= model.cfg.max_seq:
            break  # don't run a forward pass whose logits nobody will use
        logits, _, _ = model(torch.tensor([[nxt]]), kv_caches=caches)
        for c in caches:
            c["len"] += 1
    total_ms = (time.perf_counter() - t0) * 1000
    return {"ids": out, "text": tok.decode([i for i in out if i not in stop_ids]), "steps": steps,
            "prefill_ms": prefill_ms, "total_ms": total_ms, "prompt_len": len(list(prompt_ids)[-model.cfg.max_seq:])}


@torch.no_grad()
def sample_batch(model, prompt, n, max_new, stop_id, temperature=1.0, gen=None):
    """Sample n continuations of the SAME prompt in parallel (used for GRPO groups).
    Returns token tensor (n, max_new) and a mask of valid tokens (through the stop token)."""
    model.eval()
    caches = [{"len": 0} for _ in model.blocks]
    x = torch.tensor([prompt]).repeat(n, 1)
    logits, _, _ = model(x, kv_caches=caches)
    for c in caches:
        c["len"] = x.size(1)
    toks = torch.full((n, max_new), stop_id, dtype=torch.long)
    done = torch.zeros(n, dtype=torch.bool)
    mask = torch.zeros(n, max_new)
    for t in range(max_new):
        probs = (logits[:, -1] / temperature).softmax(-1)
        nxt = torch.multinomial(probs, 1, generator=gen).squeeze(1)
        nxt = torch.where(done, torch.full_like(nxt, stop_id), nxt)
        toks[:, t] = nxt
        mask[:, t] = (~done).float()
        done |= nxt == stop_id
        if done.all():
            break
        logits, _, _ = model(nxt[:, None], kv_caches=caches)
        for c in caches:
            c["len"] += 1
    return toks, mask
