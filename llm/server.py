"""
Local API for the learning guide. Everything the browser draws comes from a
real model checkpoint on disk, run through real PyTorch code.

    python -m llm.server            # then open http://localhost:8000

Public mode (ATLAS_PUBLIC=1, used by the Docker image / Hugging Face Space) serves the
pretrained `default` run read-only: no full training runs, only known runs, and a per-visitor
rate limit. Request sizes are capped in both modes.
"""

from __future__ import annotations

import copy
import html
import json
import os
import re
import threading
import time
from functools import lru_cache
from pathlib import Path

import torch
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, PlainTextResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import data as D
from .infer import filter_logits, generate
from .pipeline import RUNS, Run
from .source import source_index

ROOT = Path(__file__).resolve().parent.parent
WEB = ROOT / "web"
app = FastAPI(title="Noise to Reason")

PUBLIC = os.environ.get("ATLAS_PUBLIC", "").lower() in ("1", "true", "yes")
SPACE_ID = os.environ.get("SPACE_ID")  # set by Hugging Face Spaces, e.g. "someone/noise-to-reason"
# where the code lives: "View on GitHub" links in the guide point at files and line ranges under this address
REPO_URL = os.environ.get("ATLAS_REPO_URL", "https://github.com/NathanFeeser/noise-to-reason")
SOURCE_URL = os.environ.get("ATLAS_SOURCE_URL") or (f"https://huggingface.co/spaces/{SPACE_ID}/tree/main" if SPACE_ID else REPO_URL)
RATE_PER_MIN = int(os.environ.get("ATLAS_RATE_PER_MIN", "240"))
if PUBLIC:  # a shared small machine: keep each request from grabbing every core
    torch.set_num_threads(int(os.environ.get("ATLAS_TORCH_THREADS", "1")))  # tiny matmuls: 1 thread is fastest

# Short limits on free text keep any one request cheap (the model only reads 128 tokens anyway).
Text = Field(max_length=2000)


def r3(t) -> list:
    """Tensor -> nested list rounded to 3 decimals (keeps JSON small)."""
    return torch.round(t.float() * 1000).div(1000).tolist()


# ------------------------------------------------------------------ run / model cache
@lru_cache(maxsize=4)
def _run(name: str) -> Run:
    return Run(name, emit=lambda e: None)


RUN_NAME = re.compile(r"[A-Za-z0-9_-]{1,40}")


def get_run(name: str) -> Run:
    # the name becomes a folder under runs/: never let it escape that folder (or, in public mode, create one)
    if not RUN_NAME.fullmatch(name or ""):
        raise HTTPException(400, "bad run name")
    if PUBLIC and not (RUNS / name / "manifest.json").exists():
        raise HTTPException(404, f"unknown run {name}")
    r = _run(name)
    mp = r.manifest_path
    if mp.exists():
        import json
        r.manifest = json.loads(mp.read_text())
    return r


_models: dict[tuple, object] = {}


def get_model(run: str, ckpt: str | None):
    r = get_run(run)
    cks = r.manifest.get("checkpoints", [])
    if not cks:
        raise HTTPException(404, "No checkpoints yet. Train the model first (see the Training Lab).")
    if ckpt in (None, "", "latest"):
        ckpt = cks[-1]["id"]
    if ckpt not in {c["id"] for c in cks}:
        raise HTTPException(404, f"unknown checkpoint {ckpt}")
    key = (run, ckpt, (r.dir / f"{ckpt}.pt").stat().st_mtime)
    if key not in _models:
        if len(_models) > 24:
            _models.pop(next(iter(_models)))
        _models[key] = r.load_model(ckpt)
    return _models[key], r.tokenizer(), ckpt


def is_chat_ckpt(ckpt: str) -> bool:
    return not ckpt.startswith("pretrain")


def build_ids(tok, text: str, chat: bool, max_len: int | None = None):
    """Prompt -> token ids. User text never becomes special tokens (no faking "<|end|>").
    With max_len, keep <|bos|> and the most recent tokens that fit."""
    sp = tok.special
    if chat:
        ids = [sp["<|bos|>"], sp["<|user|>"]] + tok.encode(text, allow_special=False) + [sp["<|assistant|>"]]
    else:
        ids = [sp["<|bos|>"]] + tok.encode(text, allow_special=False)
    if max_len and len(ids) > max_len:
        ids = ids[:1] + ids[-(max_len - 1):]
    return ids


def sig(t, n=4) -> list:
    """Tensor -> list with n significant figures (for values spanning many orders of magnitude)."""
    return [float(f"{v:.{n}g}") for v in t.float().flatten().tolist()]


def tok_list(tok, ids):
    return [{"id": i, "text": tok.token_str(i)} for i in ids]


# ------------------------------------------------------------------ status & manifest
@app.get("/api/status")
@torch.no_grad()
def status(run: str = "default"):
    r = get_run(run)
    runs = sorted(p.name for p in RUNS.iterdir() if (p / "manifest.json").exists()) if RUNS.exists() else []
    m = r.manifest
    cfg = m.get("config")
    out = {"run": run, "runs": runs, "checkpoints": m.get("checkpoints", []), "config": cfg,
           "corpus": m.get("corpus"), "training": TRAINER.state(), "public": PUBLIC, "source_url": SOURCE_URL}
    if cfg:
        model, tok, _ = get_model(run, None) if m.get("checkpoints") else (None, None, None)
        if model:
            out["params"] = model.num_params()
            out["param_table"] = model.param_groups_report()
    return out


@app.get("/api/history")
def history(run: str = "default"):
    return get_run(run).manifest.get("history", {})


@app.get("/api/corpus_sample")
def corpus_sample(run: str = "default", n: int = 30):
    n = max(1, min(n, 300))
    p = get_run(run).dir / "sample_corpus.txt"
    if not p.exists():
        return {"docs": [D.pretrain_doc(__import__("random").Random(i)) for i in range(n)]}
    return {"docs": p.read_text().splitlines()[:n]}


@app.get("/api/sft_sample")
def sft_sample(n: int = 12):
    n = max(1, min(n, 100))
    return {"pairs": [{"user": q, "assistant": a} for q, a in D.sft_corpus(n, seed=99)]}


# ------------------------------------------------------------------ tokenizer
class TokReq(BaseModel):
    text: str = Text
    run: str = "default"
    steps: bool = False


@app.post("/api/tokenize")
@torch.no_grad()
def tokenize(req: TokReq):
    tok = get_run(req.run).tokenizer()
    ids = tok.encode(req.text)
    out = {"tokens": tok_list(tok, ids), "n_chars": len(req.text), "n_bytes": len(req.text.encode()),
           "vocab_size": tok.vocab_size}
    if req.steps:
        st = tok.encode_steps(req.text)
        out["steps"] = st["steps"]
        out["pretokens"] = st["pretokens"]
        out["vocab"] = {i: tok.token_str(i) for s in st["steps"] for c in s["chunks"] for i in c}
    return out


@app.get("/api/merges")
def merges(run: str = "default", n: int = 256):
    tok = get_run(run).tokenizer()
    return {"merges": [{"rank": i, "a": tok.token_str(a), "b": tok.token_str(b),
                        "new": tok.token_str(256 + i)} for i, (a, b) in enumerate(tok.merges[:n])]}


# ------------------------------------------------------------------ forward trace (inference)
class TraceReq(BaseModel):
    text: str = Text
    run: str = "default"
    ckpt: str | None = None
    chat: bool | None = None
    neurons: bool = True


@app.post("/api/trace")
@torch.no_grad()
def trace(req: TraceReq):
    model, tok, ckpt = get_model(req.run, req.ckpt)
    chat = is_chat_ckpt(ckpt) if req.chat is None else req.chat
    ids = build_ids(tok, req.text, chat, max_len=48)
    x = torch.tensor([ids])
    logits, _, rec = model(x, trace=True)
    cfg = model.cfg

    def lens(resid, k=5):
        p = model.logit_lens(resid)[0].softmax(-1)
        top = torch.topk(p, k)
        return [[{"id": int(i), "text": tok.token_str(int(i)), "p": round(float(v), 4)}
                 for v, i in zip(tv, ti)] for tv, ti in zip(top.values, top.indices)]

    layers = []
    for L in rec["layers"]:
        a, m = L["attn"], L["mlp"]
        layer = {
            "resid_pre": r3(L["resid_pre"][0]),
            "resid_mid": r3(L["resid_mid"][0]),
            "resid_post": r3(L["resid_post"][0]),
            "attn": r3(a["attn"][0]),  # (H, T, T)
            "attn_out_norm": r3(a["attn_out"][0].norm(dim=-1)),
            "mlp_out_norm": r3(m["mlp_out"][0].norm(dim=-1)),
            "lens_mid": lens(L["resid_mid"]),
            "lens_post": lens(L["resid_post"]),
            "q": r3(a["q"][0]), "k": r3(a["k"][0]),
        }
        if req.neurons:
            layer["neurons"] = r3(m["neurons"][0])  # (T, d_ff)
        layers.append(layer)
    probs = logits[0].softmax(-1)
    top = torch.topk(probs, 10)
    return {
        "ckpt": ckpt, "chat": chat, "config": cfg.to_dict(),
        "tokens": tok_list(tok, ids),
        "embed": r3(rec["embed"][0]),
        "lens_embed": lens(rec["embed"]),
        "layers": layers,
        "final_norm": r3(rec["final_norm"][0]),
        "next": [[{"id": int(i), "text": tok.token_str(int(i)), "p": round(float(v), 4), "logit": round(float(logits[0, t, i]), 3)}
                  for v, i in zip(top.values[t], top.indices[t])] for t in range(len(ids))],
        "last_logits": r3(logits[0, -1]),
        "vocab": [tok.token_str(i) for i in range(tok.vocab_size)],
    }


# ------------------------------------------------------------------ generation
class GenReq(BaseModel):
    prompt: str = Text
    run: str = "default"
    ckpt: str | None = None
    chat: bool | None = None
    temperature: float = 0.8
    top_k: int = 0
    top_p: float = 1.0
    min_p: float = 0.0
    max_new: int = 60
    seed: int | None = None
    record: bool = True


@app.post("/api/generate")
@torch.no_grad()
def gen(req: GenReq):
    model, tok, ckpt = get_model(req.run, req.ckpt)
    chat = is_chat_ckpt(ckpt) if req.chat is None else req.chat
    ids = build_ids(tok, req.prompt, chat, max_len=model.cfg.max_seq - 8)
    stops = (tok.special["<|end|>"], tok.special["<|bos|>"]) if chat else (tok.special["<|bos|>"],)
    out = generate(model, tok, ids, max_new=min(req.max_new, 120), temperature=req.temperature, top_k=req.top_k,
                   top_p=req.top_p, min_p=req.min_p, stop_ids=stops, seed=req.seed, record=req.record)
    out["prompt_tokens"] = tok_list(tok, ids)
    out["ckpt"], out["chat"] = ckpt, chat
    return out


class CompareReq(BaseModel):
    prompt: str = Text
    run: str = "default"
    stage: str | None = None
    temperature: float = 0.0
    seed: int = 0


@app.post("/api/compare")
@torch.no_grad()
def compare(req: CompareReq):
    """Same prompt, every checkpoint: watch the answer evolve through training."""
    r = get_run(req.run)
    out = []
    for c in r.manifest.get("checkpoints", []):
        if req.stage and c["stage"] != req.stage:
            continue
        model, tok, ck = get_model(req.run, c["id"])
        chat = is_chat_ckpt(ck)
        ids = build_ids(tok, req.prompt, chat)
        stops = (tok.special["<|end|>"], tok.special["<|bos|>"]) if chat else (tok.special["<|bos|>"],)
        g = generate(model, tok, ids, max_new=40, temperature=req.temperature, seed=req.seed, stop_ids=stops)
        out.append({"ckpt": ck, "stage": c["stage"], "step": c["step"], "text": g["text"]})
    return {"results": out}


class NextReq(BaseModel):
    prompt: str = Text
    run: str = "default"
    ckpt: str | None = None
    chat: bool | None = None
    temperature: float = 1.0
    top_k: int = 0
    top_p: float = 1.0
    min_p: float = 0.0


@app.post("/api/next")
@torch.no_grad()
def next_token(req: NextReq):
    """The full next-token distribution, before and after sampling filters."""
    model, tok, ckpt = get_model(req.run, req.ckpt)
    chat = is_chat_ckpt(ckpt) if req.chat is None else req.chat
    ids = build_ids(tok, req.prompt, chat, max_len=model.cfg.max_seq)
    logits = model(torch.tensor([ids]))[0][0, -1]
    probs, keep = filter_logits(logits, req.temperature, req.top_k, req.top_p, req.min_p)
    raw = logits.softmax(-1)
    order = torch.argsort(raw, descending=True)[:40]
    return {"ckpt": ckpt, "tokens": tok_list(tok, ids),
            "candidates": [{"id": int(i), "text": tok.token_str(int(i)), "logit": round(float(logits[i]), 3),
                            "p_raw": round(float(raw[i]), 5), "p": round(float(probs[i]), 5), "kept": bool(keep[i])}
                           for i in order],
            "kept": int(keep.sum()), "entropy": float(-(raw * raw.clamp_min(1e-12).log()).sum())}


# ------------------------------------------------------------------ embeddings
@lru_cache(maxsize=4)
def token_counts(run: str) -> torch.Tensor:
    """How often each token id occurs in the pretraining (train split) data."""
    r = get_run(run)
    tr = torch.load(r.dir / "pretrain_tokens.pt")["train"]
    return torch.bincount(tr, minlength=r.tokenizer().vocab_size)


def plottable_ids(tok):
    # printable ASCII bytes + every merged / special token (raw control bytes and partial UTF-8 are skipped)
    return [i for i in range(tok.vocab_size) if i >= 256 or (32 < i < 127)]


_pca_cache: dict = {}


def pca_basis(run: str, basis: str):
    """Exact PCA (SVD) of the embeddings of tokens that actually occur in training, at the basis checkpoint.
    Cached, with a fixed sign convention, so the axes are identical on every request."""
    key = (run, basis, (get_run(run).dir / f"{basis}.pt").stat().st_mtime)
    if key in _pca_cache:
        return _pca_cache[key]
    bmodel, tok, _ = get_model(run, basis)
    counts = token_counts(run)
    used = [i for i in plottable_ids(tok) if counts[i] > 0]
    B = bmodel.embed.weight[used].float()
    mu = B.mean(0)
    _, S, Vh = torch.linalg.svd(B - mu, full_matrices=False)
    V = Vh[:3].T.clone()
    for j in range(3):  # sign convention: the largest-|loading| entry of each axis is positive
        if V[V[:, j].abs().argmax(), j] < 0:
            V[:, j] *= -1
    var = (S ** 2) / (S ** 2).sum()
    scale = float(((B - mu) @ V).abs().max())
    _pca_cache[key] = (mu, V, scale, [round(float(v), 4) for v in var[:3]], set(used))
    return _pca_cache[key]


@app.get("/api/embeddings")
@torch.no_grad()
def embeddings(run: str = "default", ckpt: str | None = None, basis: str | None = None):
    """3-D PCA of the token embedding table. Every checkpoint is projected on the SAME axes (fit on the
    final pretraining checkpoint), so you can scrub through training and watch structure appear."""
    model, tok, ckpt = get_model(run, ckpt)
    r = get_run(run)
    if basis is None:
        pre = [c["id"] for c in r.manifest["checkpoints"] if c["stage"] == "pretrain"]
        basis = pre[-1]
    mu, V, scale, var, used = pca_basis(run, basis)
    ids = plottable_ids(tok)
    E = model.embed.weight[ids].float()
    P = ((E - mu) @ V) / max(scale, 1e-6)
    used_rows = [j for j, i in enumerate(ids) if i in used]
    spread = float(P[used_rows].abs().max())  # how big this checkpoint's cloud is, relative to the final one
    norm = float(E[used_rows].norm(dim=-1).mean())

    def kind(i):
        s = tok.token_str(i)
        if i in tok.special_inv:
            return "special"
        st = s.strip()
        if st.isdigit():
            return "digit"
        if st in {"+", "=", "."} or (st and not st.isalnum()):
            return "punct"
        if st.lower() in D.COLORS or st in D.THING_COLORS.values():
            return "color"
        if st in D.NAMES:
            return "name"
        if st in D.ANIMALS or st.rstrip("s") in D.ANIMALS:
            return "animal"
        return "word" if len(st) > 2 else "piece"

    return {"ckpt": ckpt, "basis": basis, "explained_var": var, "spread": spread, "mean_norm": norm,
            "n_used": len(used_rows), "n_unused": len(ids) - len(used_rows),
            "points": [{"id": i, "text": tok.token_str(i), "kind": kind(i), "used": i in used, "xyz": r3(P[j])}
                       for j, i in enumerate(ids)]}


@app.get("/api/neighbors")
@torch.no_grad()
def neighbors(word: str = "", id: int | None = None, run: str = "default", ckpt: str | None = None, k: int = 10):
    k = max(1, min(k, 50))
    word = word[:100]
    """Nearest tokens by cosine similarity in the full 128-D embedding space.
    Only tokens that occur in training are candidates (never-seen tokens all collapse to one point)."""
    model, tok, ckpt = get_model(run, ckpt)
    if id is None:
        w = word.strip()
        if not w:
            raise HTTPException(400, "empty")
        # whole words in our vocabulary carry their leading space (" cow"), so try that first
        cands = [" " + w, w] if not word.startswith(" ") else [word]
        for c in cands:
            ids = tok.encode(c, allow_special=False)
            if len(ids) == 1:
                id = ids[0]
                break
        else:
            pieces = [tok.token_str(i) for i in tok.encode(cands[0], allow_special=False)]
            raise HTTPException(400, f"“{w}” is not a single token; it splits into {pieces}. Try a word from the stories.")
    counts = token_counts(run)
    E = torch.nn.functional.normalize(model.embed.weight.float(), dim=-1)
    sims = E @ E[id]
    ok = torch.zeros_like(sims, dtype=torch.bool)
    ok[plottable_ids(tok)] = True
    ok &= counts > 0
    ok[id] = False
    sims = sims.masked_fill(~ok, -2.0)
    top = torch.topk(sims, k)
    return {"token": tok.token_str(id), "id": id, "seen_in_training": bool(counts[id] > 0),
            "neighbors": [{"id": int(i), "text": tok.token_str(int(i)), "cos": round(float(v), 3)}
                          for v, i in zip(top.values, top.indices)]}


# ------------------------------------------------------------------ neurons
_neuron_cache: dict = {}


@torch.no_grad()
def neuron_acts(run, ckpt):
    key = (run, ckpt)
    if key in _neuron_cache:
        return _neuron_cache[key]
    model, tok, _ = get_model(run, ckpt)
    r = get_run(run)
    val = torch.load(r.dir / "pretrain_tokens.pt")["val"][:64 * 96]
    x = val.view(64, 96)
    _, _, rec = model(x, trace=True)
    acts = torch.stack([L["mlp"]["neurons"] for L in rec["layers"]], 2)  # (B, T, L, F)
    _neuron_cache.clear()
    _neuron_cache[key] = (x, acts)
    return x, acts


@app.get("/api/neuron")
@torch.no_grad()
def neuron(layer: int, idx: int, run: str = "default", ckpt: str | None = None, k: int = 10):
    model, tok, ckpt = get_model(run, ckpt)
    k = max(1, min(k, 50))
    x, acts = neuron_acts(run, ckpt)
    if not (0 <= layer < acts.size(2) and 0 <= idx < acts.size(3)):
        raise HTTPException(400, "no such neuron")
    a = acts[:, :, layer, idx]
    flat = a.flatten()
    top = torch.topk(flat, k)
    out = []
    for v, fi in zip(top.values, top.indices):
        b, t = divmod(int(fi), a.size(1))
        lo = max(0, t - 10)
        ctx = x[b, lo:t + 3].tolist()
        out.append({"act": round(float(v), 3), "focus": t - lo,
                    "tokens": [tok.token_str(i) for i in ctx]})
    hist = torch.histc(flat, bins=30, min=float(flat.min()), max=float(flat.max()))
    return {"ckpt": ckpt, "layer": layer, "idx": idx, "top": out, "hist": hist.tolist(),
            "range": [float(flat.min()), float(flat.max())], "mean": float(flat.mean())}


@app.get("/api/neuron_summary")
@torch.no_grad()
def neuron_summary(layer: int, run: str = "default", ckpt: str | None = None):
    """For each neuron in a layer: the token it fires hardest on. A quick 'neuron atlas'."""
    model, tok, ckpt = get_model(run, ckpt)
    x, acts = neuron_acts(run, ckpt)
    if not 0 <= layer < acts.size(2):
        raise HTTPException(400, "no such layer")
    a = acts[:, :, layer, :].reshape(-1, acts.size(-1))  # (N, F)
    v, i = a.max(0)
    toks = x.flatten()
    return {"neurons": [{"idx": f, "max": round(float(v[f]), 3), "token": tok.token_str(int(toks[i[f]]))}
                        for f in range(a.size(1))]}


# ------------------------------------------------------------------ training-step trace
class StepReq(BaseModel):
    run: str = "default"
    ckpt: str | None = None
    lr: float = 0.05
    text: str | None = Field(None, max_length=2000)
    seed: int = 0


@app.post("/api/train_step")
def train_step(req: StepReq):
    """One full training step on one sequence: forward -> loss -> backward -> SGD update -> loss again."""
    model0, tok, ckpt = get_model(req.run, req.ckpt)
    model = copy.deepcopy(model0)
    if req.text:
        ids = [tok.special["<|bos|>"]] + tok.encode(req.text, allow_special=False)
    else:
        val = torch.load(get_run(req.run).dir / "pretrain_tokens.pt")["val"]
        g = torch.Generator().manual_seed(req.seed)
        s = int(torch.randint(0, len(val) - 40, (1,), generator=g))
        ids = val[s:s + 33].tolist()
    ids = ids[:65]
    x, y = torch.tensor([ids[:-1]]), torch.tensor([ids[1:]])
    with torch.enable_grad():
        model.train()
        logits, loss, rec = model(x, y, trace=True)
        for L in rec["layers"]:
            L["resid_pre"].retain_grad()
        rec["embed"].retain_grad()
        final_resid = rec["layers"][-1]["resid_post"]
        final_resid.retain_grad()
        loss.backward()
    probs = logits[0].softmax(-1)
    per_tok = rec["per_token_loss"][0]
    positions = []
    for t in range(x.size(1)):
        top = torch.topk(probs[t], 3)
        positions.append({"input": tok.token_str(int(x[0, t])), "target": tok.token_str(int(y[0, t])),
                          "p_target": round(float(probs[t, y[0, t]]), 4), "loss": round(float(per_tok[t]), 3),
                          "top": [{"text": tok.token_str(int(i)), "p": round(float(v), 3)} for v, i in zip(top.values, top.indices)]})
    # rows: d loss / d (residual stream) at: embedding output (= input to layer 1), input to layers 2..4, final
    # residual (before the final norm). Full precision: these span several orders of magnitude.
    rows = [rec["embed"]] + [L["resid_pre"] for L in rec["layers"][1:]] + [final_resid]
    resid_grads = [sig(t.grad[0].norm(dim=-1)) for t in rows]
    resid_norms = [round(float(t[0].norm(dim=-1).mean()), 4) for t in rows]
    params = []
    for n, p in model.named_parameters():
        if p.grad is None:
            continue
        params.append({"name": n, "shape": list(p.shape), "w_norm": round(float(p.norm()), 4),
                       "g_norm": round(float(p.grad.norm()), 6), "update_norm": round(float(p.grad.norm() * req.lr), 6)})
    # logits gradient: d loss / d logits = softmax - onehot (the cleanest equation in deep learning)
    t_show = x.size(1) - 1
    gl = (probs[t_show] - torch.nn.functional.one_hot(y[0, t_show], probs.size(-1)).float()) / x.size(1)
    gl_top = torch.topk(gl.abs(), 8)
    with torch.no_grad():
        for p in model.parameters():
            if p.grad is not None:
                p -= req.lr * p.grad
        model.eval()
        loss_after, rec_after = model(x, y, trace=True)[1:]
    per_after = rec_after["per_token_loss"][0]
    for t, pos in enumerate(positions):
        pos["loss_after"] = round(float(per_after[t]), 3)
    return {"ckpt": ckpt, "lr": req.lr, "loss": float(loss), "loss_after": float(loss_after), "positions": positions,
            "resid_grad_norms": resid_grads, "resid_norms": resid_norms, "params": params,
            "logit_grad": {"position": t_show, "target": tok.token_str(int(y[0, t_show])),
                           "top": [{"text": tok.token_str(int(i)), "grad": round(float(gl[i]), 5), "p": round(float(probs[t_show, i]), 4)}
                                   for i in gl_top.indices]}}


# ------------------------------------------------------------------ RL evaluation (pass@k)
class RLReq(BaseModel):
    prompt: str = Field("What is 38 + 47?", max_length=200)
    run: str = "default"
    ckpt: str | None = None
    n: int = 16
    temperature: float = 1.0


@app.post("/api/rollouts")
@torch.no_grad()
def rollouts(req: RLReq):
    from .infer import sample_batch
    model, tok, ckpt = get_model(req.run, req.ckpt)
    end = tok.special["<|end|>"]
    ids = build_ids(tok, req.prompt, True, max_len=model.cfg.max_seq - 24)
    g = torch.Generator().manual_seed(int(time.time()))
    toks, mask = sample_batch(model, ids, max(1, min(req.n, 64)), 24, end, req.temperature, g)
    texts = [tok.decode([t for t in row if t != end]) for row in toks.tolist()]
    truth = None
    import re
    m = re.fullmatch(r"What is ([\d\s+]+)\?", req.prompt.strip())
    if m:
        truth = sum(int(n) for n in re.findall(r"\d+", m.group(1)))
    rewards = [None if truth is None else float(D.parse_answer(t) == truth) for t in texts]
    adv = None
    if truth is not None:
        rt = torch.tensor(rewards)
        adv = ((rt - rt.mean()) / (rt.std() + 1e-4)).tolist()
    valid = [D.work_is_valid(t, req.prompt.strip()) for t in texts] if truth is not None else None
    return {"ckpt": ckpt, "truth": truth, "responses": texts, "rewards": rewards, "advantages": adv, "valid": valid}


# ------------------------------------------------------------------ live training
class Trainer:
    def __init__(self):
        self.thread = None
        self.events: list[dict] = []
        self.lock = threading.Lock()
        self.stop = False
        self.run_name = None
        self.started = None

    def state(self):
        return {"running": bool(self.thread and self.thread.is_alive()), "run": self.run_name,
                "n_events": len(self.events), "started": self.started}

    def emit(self, ev):
        ev["t"] = time.time()
        with self.lock:
            self.events.append(ev)

    def start(self, run_name, stages, opts):
        if self.thread and self.thread.is_alive():
            raise HTTPException(409, "already training")
        self.events, self.stop, self.run_name, self.started = [], False, run_name, time.time()

        def work():
            try:
                r = Run(run_name, emit=self.emit, stop_flag=lambda: self.stop)
                if "pretrain" in stages:
                    r.prepare()
                    r.pretrain(steps=opts.get("pretrain_steps", 2500), use_muon=opts.get("use_muon", True),
                               cfg_overrides=opts.get("model", {}))
                if "sft" in stages and not self.stop:
                    r.sft(steps=opts.get("sft_steps", 600))
                if "rl" in stages and not self.stop:
                    r.rl(steps=opts.get("rl_steps", 200), group=opts.get("group", 8), lr=opts.get("rl_lr", 2e-4),
                         beta_kl=opts.get("beta_kl", 0.0))
                self.emit({"type": "done", "stopped": self.stop})
            except Exception as e:  # surface errors in the UI
                import traceback
                self.emit({"type": "error", "msg": repr(e), "tb": traceback.format_exc()})
            finally:
                _models.clear()
                _neuron_cache.clear()

        self.thread = threading.Thread(target=work, daemon=True)
        self.thread.start()


TRAINER = Trainer()


class TrainReq(BaseModel):
    run: str = "live"
    stages: list[str] = ["pretrain", "sft", "rl"]
    options: dict = {}


HOSTED_NO_TRAIN = "Full training runs are turned off in the hosted guide (one shared machine). Download the code and run it on your own computer to train."


@app.post("/api/train")
def train(req: TrainReq):
    if PUBLIC:
        raise HTTPException(403, HOSTED_NO_TRAIN)
    if not RUN_NAME.fullmatch(req.run or ""):
        raise HTTPException(400, "bad run name")
    if req.run == "default" and (RUNS / "default" / "manifest.json").exists() and "pretrain" in req.stages:
        pass  # allowed, but the UI defaults to a separate "live" run
    TRAINER.start(req.run, req.stages, req.options)
    return TRAINER.state()


@app.post("/api/train/stop")
def train_stop():
    if PUBLIC:
        raise HTTPException(403, HOSTED_NO_TRAIN)
    TRAINER.stop = True
    return TRAINER.state()


@app.get("/api/train/events")
def train_events(since: int = 0):
    with TRAINER.lock:
        evs = TRAINER.events[since:]
    # thin out per-step events so the browser isn't flooded
    return {"events": evs, "next": since + len(evs), **TRAINER.state()}


# ------------------------------------------------------------------ static site
# Every page of the guide has a real address (/attention, /glossary/kv_cache). For each one the server sends
# web/index.html with that page's own <head> tags and its text already in place, so search engines and link
# previews see real content without running JavaScript. The text comes from web/prerender.json, which
# `node scripts/prerender.mjs` builds from the same chapter modules the browser runs.
SITE_URL = os.environ.get("ATLAS_SITE_URL", "https://noisetoreason.com").rstrip("/")
_site_cache: dict = {"mtime": None, "data": None}


def site_data() -> dict | None:
    f = WEB / "prerender.json"
    if not f.exists():
        return None
    m = f.stat().st_mtime
    if _site_cache["mtime"] != m:
        _site_cache.update(mtime=m, data=json.loads(f.read_text()))
    return _site_cache["data"]


def page_ids() -> list[str]:
    d = site_data()
    if d:
        return d["order"]
    return sorted(p.stem for p in (WEB / "js" / "chapters").glob("*.js"))  # not pre-rendered yet: still route the pages


def render_page(pid: str, rest: str = "") -> HTMLResponse:
    shell = (WEB / "index.html").read_text()
    d = site_data()
    if not d or pid not in d["pages"]:
        return HTMLResponse(shell)
    top, name = d["pages"][pid], d["site"]["name"]
    sub = top.get("subs", {}).get(rest)  # a sub-page with its own address, e.g. /tools/kv-cache-calculator
    pg = sub or top
    title = f"{name}: {pg['seo']}" if pid == "welcome" else f"{pg['seo']} | {name}"
    desc, canon = pg["desc"], SITE_URL + pg["path"]
    if pid == "glossary" and rest in d.get("moved", {}):  # a term that now has its own page (or a tool page)
        return RedirectResponse(d["moved"][rest], status_code=301)
    term = d["glossary"].get(rest) if pid == "glossary" and not sub else None
    if term:  # /glossary/kv_cache: same page, scrolled to the term; say so in the title
        full = term["full"] if term["full"].lower() != term["short"].lower() else ""
        title = f"What is {term['short']}{f' ({full})' if full else ''}? | {name} glossary"
        desc = term["def"]
    e = html.escape
    ld = [{"@context": "https://schema.org", "@type": "LearningResource", "name": pg["seo"], "description": pg["desc"], "url": canon,
           "inLanguage": "en", "isAccessibleForFree": True, "learningResourceType": "interactive tutorial",
           "isPartOf": {"@type": "Course", "name": name, "url": SITE_URL + "/",
                        "description": d["pages"]["welcome"]["desc"], "provider": {"@type": "Organization", "name": name, "url": SITE_URL + "/"}}}]
    if pid != "welcome":
        crumbs = [(name, SITE_URL + "/"), (top["title"], SITE_URL + top["path"])] + ([(sub["title"], canon)] if sub else [])
        ld.append({"@context": "https://schema.org", "@type": "BreadcrumbList", "itemListElement": [
            {"@type": "ListItem", "position": i + 1, "name": n, "item": u} for i, (n, u) in enumerate(crumbs)]})
    if sub and sub.get("faq"):
        ld.append({"@context": "https://schema.org", "@type": "FAQPage", "mainEntity": [
            {"@type": "Question", "name": q, "acceptedAnswer": {"@type": "Answer", "text": a}} for q, a in sub["faq"]]})
    image = f"{SITE_URL}/img/og.jpg" if (WEB / "img" / "og.jpg").exists() else None
    head = "\n  ".join(filter(None, [
        f'<meta property="og:site_name" content="{e(name)}" />', '<meta property="og:type" content="article" />',
        f'<meta property="og:title" content="{e(title)}" />', f'<meta property="og:description" content="{e(desc)}" />',
        f'<meta property="og:url" content="{e(canon)}" />',
        image and f'<meta property="og:image" content="{image}" />\n  <meta property="og:image:width" content="1200" />\n  <meta property="og:image:height" content="630" />',
        f'<meta name="twitter:card" content="{"summary_large_image" if image else "summary"}" />',
        f'<script type="application/ld+json">{json.dumps(ld).replace("</", "<\\/")}</script>']))
    out = re.sub(r"<title>.*?</title>", lambda _: f"<title>{e(title)}</title>", shell, count=1, flags=re.S)
    out = re.sub(r'(<meta name="description" content=")[^"]*', lambda m: m.group(1) + e(desc), out, count=1)
    out = re.sub(r'(<link rel="canonical" href=")[^"]*', lambda m: m.group(1) + e(canon), out, count=1)
    out = out.replace("<!--head-->", head, 1).replace("<!--page-->", pg["html"], 1)
    return HTMLResponse(out)


@app.get("/")
def index():
    return render_page("welcome")


def _page_route(pid: str):
    def page(rest: str = ""):
        return render_page(pid, rest)
    return page


for _pid in page_ids():
    if _pid != "welcome":
        app.add_api_route(f"/{_pid}", _page_route(_pid), methods=["GET"], include_in_schema=False)
        app.add_api_route(f"/{_pid}/{{rest:path}}", _page_route(_pid), methods=["GET"], include_in_schema=False)


@app.get("/robots.txt")
def robots():
    return PlainTextResponse(f"User-agent: *\nAllow: /\nDisallow: /api/\n\nSitemap: {SITE_URL}/sitemap.xml\n")


@app.get("/sitemap.xml")
def sitemap():
    d = site_data()
    paths = ["/"]
    if d:
        paths = [p for i in d["order"] for p in [d["pages"][i]["path"]] + [s["path"] for s in d["pages"][i].get("subs", {}).values()]]
    urls = "".join(f"  <url><loc>{SITE_URL}{p}</loc></url>\n" for p in paths)
    return Response(f'<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n{urls}</urlset>\n',
                    media_type="application/xml")



# ------------------------------------------------------------------ the guide's own source code
@app.get("/api/source")
def source():
    return source_index(REPO_URL)


# per-visitor rate limit for the API in public mode: a sliding one-minute window, in memory (one process)
_hits: dict[str, list[float]] = {}
_hits_lock = threading.Lock()


@app.middleware("http")
async def rate_limit(request: Request, call_next):
    if PUBLIC and request.url.path.startswith("/api/"):
        fwd = request.headers.get("x-forwarded-for", "")
        ip = fwd.split(",")[0].strip() or (request.client.host if request.client else "?")
        now = time.time()
        with _hits_lock:
            q = [t for t in _hits.get(ip, []) if now - t < 60]
            if len(q) >= RATE_PER_MIN:
                _hits[ip] = q
                return JSONResponse({"detail": "Too many requests: please wait a few seconds."}, status_code=429)
            q.append(now)
            _hits[ip] = q
            if len(_hits) > 5000:  # forget idle visitors
                for k in [k for k, v in _hits.items() if not v or now - v[-1] > 60]:
                    _hits.pop(k, None)
        return await call_next(request)
    return await call_next(request)


@app.middleware("http")
async def no_cache(request, call_next):
    # local dev tool: always serve the latest files you edit
    resp = await call_next(request)
    if not request.url.path.startswith("/api/") and not request.url.path.startswith("/vendor/"):
        resp.headers["Cache-Control"] = "no-cache"
    return resp


app.mount("/", StaticFiles(directory=WEB), name="web")


def main():
    import argparse
    import webbrowser

    import uvicorn
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", 8000)))
    ap.add_argument("--host", default="127.0.0.1", help="0.0.0.0 to accept connections from other machines")
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    if not a.no_browser:
        threading.Timer(1.2, lambda: webbrowser.open(f"http://localhost:{a.port}")).start()
    uvicorn.run(app, host=a.host, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
