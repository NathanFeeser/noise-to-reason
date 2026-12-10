"""
Optimizers and schedules.

* AdamW  -- the workhorse since 2018 (Loshchilov & Hutter): per-parameter adaptive
            step sizes + decoupled weight decay.
* Muon   -- "MomentUm Orthogonalized by Newton-Schulz" (Keller Jordan, 2024).
            For 2-D weight matrices it takes the momentum matrix and replaces it
            with the nearest (semi-)orthogonal matrix, so every direction in the
            update gets equal step size. Used for hidden matrices in nanochat,
            Kimi K2 (as MuonClip) and others; embeddings / norms stay on AdamW.
* WSD    -- Warmup-Stable-Decay learning-rate schedule (MiniCPM, DeepSeek, ...):
            warm up, hold flat for most of training, then decay quickly at the end.
"""

from __future__ import annotations

import torch


@torch.no_grad()
def newton_schulz(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Approximately orthogonalise G (i.e. compute U V^T from its SVD) with a quintic iteration."""
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.float()
    transposed = X.size(0) > X.size(1)
    if transposed:
        X = X.T
    X = X / (X.norm() + 1e-7)
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * A @ A
        X = a * X + B @ X
    return X.T if transposed else X


class Muon(torch.optim.Optimizer):
    def __init__(self, params, lr=0.02, momentum=0.95, nesterov=True, weight_decay=0.0):
        super().__init__(params, dict(lr=lr, momentum=momentum, nesterov=nesterov, weight_decay=weight_decay))

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                st = self.state[p]
                if "buf" not in st:
                    st["buf"] = torch.zeros_like(g)
                buf = st["buf"]
                buf.mul_(group["momentum"]).add_(g)
                g = g.add(buf, alpha=group["momentum"]) if group["nesterov"] else buf
                u = newton_schulz(g)
                scale = max(1.0, p.size(0) / p.size(1)) ** 0.5
                if group["weight_decay"]:
                    p.mul_(1 - group["lr"] * group["weight_decay"])
                p.add_(u.to(p.dtype), alpha=-group["lr"] * scale)


def make_optimizers(model, lr_adam=3e-3, lr_muon=0.02, use_muon=True, weight_decay=0.0):
    matrices = [p for n, p in model.named_parameters() if p.ndim == 2 and "embed" not in n]
    others = [p for n, p in model.named_parameters() if not (p.ndim == 2 and "embed" not in n)]
    if use_muon:
        return [
            Muon(matrices, lr=lr_muon, weight_decay=weight_decay),
            torch.optim.AdamW(others, lr=lr_adam, betas=(0.9, 0.95), weight_decay=0.0),
        ]
    return [torch.optim.AdamW(model.parameters(), lr=lr_adam, betas=(0.9, 0.95), weight_decay=weight_decay)]


def wsd_lr(step: int, total: int, warmup: int = 50, decay_frac: float = 0.25, min_ratio: float = 0.05) -> float:
    """Multiplier in [0,1] for the Warmup-Stable-Decay schedule."""
    if step < warmup:
        return (step + 1) / warmup
    decay_start = int(total * (1 - decay_frac))
    if step < decay_start:
        return 1.0
    t = (step - decay_start) / max(1, total - decay_start)
    return 1.0 - (1.0 - min_ratio) * t


def set_lr(opts, base_lrs, mult):
    for opt, base in zip(opts, base_lrs):
        for g in opt.param_groups:
            g["lr"] = base * mult
