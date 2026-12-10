"""
A tiny, *modern* decoder-only transformer.

Everything here mirrors what 2025-2026 open-weight models actually use, just
shrunk ~100,000x:

  * pre-norm residual blocks with RMSNorm (no LayerNorm mean-centering, no biases)
  * RoPE rotary position embeddings (no learned position table)
  * Grouped-Query Attention: 4 query heads share 2 key/value heads
  * QK-norm: RMSNorm on queries and keys before the dot product (stabilises training)
  * SwiGLU feed-forward block
  * tied input/output embeddings (common for small models)

`forward(..., trace=True)` records every intermediate tensor so the web UI can
draw the residual stream, attention patterns, neuron activations and the
"logit lens" (what each layer would predict if it were the last one).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class Config:
    vocab_size: int = 516
    d_model: int = 128
    n_layer: int = 4
    n_head: int = 4
    n_kv_head: int = 2
    d_ff: int = 352  # ~ 8/3 * d_model, rounded: the SwiGLU convention
    max_seq: int = 128
    rope_theta: float = 10_000.0

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_head

    def to_dict(self):
        return asdict(self)


class RMSNorm(nn.Module):
    """y = x / sqrt(mean(x^2) + eps) * g   (Zhang & Sennrich 2019)"""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


def rope_cache(cfg: Config, device=None):
    hd = cfg.head_dim
    inv_freq = 1.0 / (cfg.rope_theta ** (torch.arange(0, hd, 2, device=device).float() / hd))
    t = torch.arange(cfg.max_seq, device=device).float()
    freqs = torch.outer(t, inv_freq)  # (T, hd/2): angle for each position & pair of dims
    return freqs.cos(), freqs.sin()


def apply_rope(x, cos, sin):
    # x: (B, H, T, hd). Rotate each consecutive pair of dims by a position-dependent angle.
    x1, x2 = x[..., 0::2], x[..., 1::2]
    T = x.shape[-2]
    c, s = cos[:T], sin[:T]
    out = torch.stack([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1)
    return out.flatten(-2)


class Attention(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        hd = cfg.head_dim
        self.wq = nn.Linear(cfg.d_model, cfg.n_head * hd, bias=False)
        self.wk = nn.Linear(cfg.d_model, cfg.n_kv_head * hd, bias=False)
        self.wv = nn.Linear(cfg.d_model, cfg.n_kv_head * hd, bias=False)
        self.wo = nn.Linear(cfg.n_head * hd, cfg.d_model, bias=False)
        self.q_norm = RMSNorm(hd)
        self.k_norm = RMSNorm(hd)

    def forward(self, x, cos, sin, kv_cache=None, rec=None):
        B, T, _ = x.shape
        cfg, hd = self.cfg, self.cfg.head_dim
        q = self.wq(x).view(B, T, cfg.n_head, hd).transpose(1, 2)
        k = self.wk(x).view(B, T, cfg.n_kv_head, hd).transpose(1, 2)
        v = self.wv(x).view(B, T, cfg.n_kv_head, hd).transpose(1, 2)
        q, k = self.q_norm(q), self.k_norm(k)

        pos0 = 0 if kv_cache is None else kv_cache["len"]
        q = apply_rope(q, cos[pos0:], sin[pos0:])
        k = apply_rope(k, cos[pos0:], sin[pos0:])
        if kv_cache is not None:  # inference: append new keys/values, attend over all of them
            if kv_cache.get("k") is not None:
                k = torch.cat([kv_cache["k"], k], dim=2)
                v = torch.cat([kv_cache["v"], v], dim=2)
            kv_cache["k"], kv_cache["v"] = k, v

        # GQA: each KV head is shared by n_head / n_kv_head query heads
        rep = cfg.n_head // cfg.n_kv_head
        k_full = k.repeat_interleave(rep, dim=1)
        v_full = v.repeat_interleave(rep, dim=1)

        S = k_full.shape[2]
        scores = (q @ k_full.transpose(-2, -1)) / math.sqrt(hd)  # (B, H, T, S)
        mask = torch.ones(T, S, dtype=torch.bool, device=x.device).tril(diagonal=S - T)
        scores = scores.masked_fill(~mask, float("-inf"))
        att = scores.softmax(dim=-1)
        y = (att @ v_full).transpose(1, 2).reshape(B, T, -1)
        out = self.wo(y)
        if rec is not None:
            rec["q"], rec["k"], rec["v"] = q, k, v
            rec["scores"], rec["attn"] = scores, att
            rec["head_out"] = y.view(B, T, cfg.n_head, hd)
            rec["attn_out"] = out
        return out


class SwiGLU(nn.Module):
    """FFN(x) = W_down( silu(W_gate x) * (W_up x) )   (Shazeer 2020)"""

    def __init__(self, cfg: Config):
        super().__init__()
        self.w_gate = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.w_up = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.w_down = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)

    def forward(self, x, rec=None):
        g = F.silu(self.w_gate(x))
        h = g * self.w_up(x)
        out = self.w_down(h)
        if rec is not None:
            rec["gate"], rec["neurons"], rec["mlp_out"] = g, h, out
        return out


class Block(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.attn_norm = RMSNorm(cfg.d_model)
        self.attn = Attention(cfg)
        self.mlp_norm = RMSNorm(cfg.d_model)
        self.mlp = SwiGLU(cfg)

    def forward(self, x, cos, sin, kv_cache=None, rec=None):
        a = None if rec is None else {}
        m = None if rec is None else {}
        x = x + self.attn(self.attn_norm(x), cos, sin, kv_cache, a)
        if rec is not None:
            rec["attn"], rec["resid_mid"] = a, x
        x = x + self.mlp(self.mlp_norm(x), m)
        if rec is not None:
            rec["mlp"], rec["resid_post"] = m, x
        return x


class GPT(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.norm = RMSNorm(cfg.d_model)
        cos, sin = rope_cache(cfg)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.apply(self._init)
        # scale residual-branch output projections down so the residual stream starts stable
        for b in self.blocks:
            nn.init.normal_(b.attn.wo.weight, std=0.02 / math.sqrt(2 * cfg.n_layer))
            nn.init.normal_(b.mlp.w_down.weight, std=0.02 / math.sqrt(2 * cfg.n_layer))

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def unembed(self, h):
        return h @ self.embed.weight.T  # tied weights: logits = h . E^T

    def forward(self, idx, targets=None, kv_caches=None, trace=False, loss_mask=None):
        B, T = idx.shape
        x = self.embed(idx)
        rec = {"embed": x, "layers": []} if trace else None
        for i, blk in enumerate(self.blocks):
            r = {"resid_pre": x} if trace else None
            x = blk(x, self.rope_cos, self.rope_sin, None if kv_caches is None else kv_caches[i], r)
            if trace:
                rec["layers"].append(r)
        h = self.norm(x)
        logits = self.unembed(h)
        if trace:
            rec["final_norm"], rec["logits"] = h, logits
        loss = None
        if targets is not None:
            per_tok = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1),
                                      reduction="none").view(B, T)
            if loss_mask is None:
                loss = per_tok.mean()
            else:
                loss = (per_tok * loss_mask).sum() / loss_mask.sum().clamp(min=1)
            if trace:
                rec["per_token_loss"] = per_tok
        return logits, loss, rec

    def logit_lens(self, resid):
        """Decode an intermediate residual stream with the final norm + unembedding."""
        return self.unembed(self.norm(resid))

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def param_groups_report(self):
        rows = []
        for n, p in self.named_parameters():
            rows.append({"name": n, "shape": list(p.shape), "numel": p.numel()})
        return rows
