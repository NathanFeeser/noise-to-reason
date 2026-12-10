"""
The whole life of a model, in three stages, small enough to run on a laptop:

  1. PRETRAIN  next-token prediction on raw TinyWorld text      (gibberish -> fluent)
  2. SFT       supervised fine-tuning on chat transcripts        (fluent -> follows a chat format)
  3. GRPO      RL with a verifiable reward on addition problems  (answers -> *correct* answers)

Each stage saves checkpoints + metrics into runs/<name>/ so the web app can
"time-travel" through training. Run from the command line:

    python -m llm.pipeline            # everything, ~3-6 min on a laptop CPU
    python -m llm.pipeline --stage rl # just redo one stage
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import time
from pathlib import Path

import torch

from . import data as D
from .infer import generate, sample_batch
from .model import GPT, Config
from .optim import make_optimizers, set_lr, wsd_lr
from .tokenizer import BPETokenizer

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs"

PRETRAIN_CKPTS = [0, 10, 25, 40, 60, 100, 175, 300, 500, 800, 1200, 1800, 2500]
SFT_CKPTS = [0, 50, 150, 300, 600]
RL_CKPTS = [0, 20, 40, 80, 120, 160, 200]


def log_print(ev):
    k = ev.get("type")
    if k == "pretrain_step" and ev["step"] % 100 == 0:
        print(f"[pretrain] step {ev['step']:5d}  loss {ev['loss']:.3f}  lr× {ev['lr_mult']:.2f}  {ev['tok_per_s']:.0f} tok/s")
    elif k == "sft_step" and ev["step"] % 100 == 0:
        print(f"[sft] step {ev['step']:4d}  loss {ev['loss']:.3f}")
    elif k == "rl_step" and ev["step"] % 10 == 0:
        print(f"[grpo] step {ev['step']:4d}  reward {ev['reward']:.3f}  eval acc {ev.get('eval_acc', float('nan')):.3f}")
    elif k in ("checkpoint", "stage", "log", "done"):
        print(f"[{k}]", {a: b for a, b in ev.items() if a not in ("type", "samples")})


class Run:
    """Owns the on-disk state of one training run."""

    def __init__(self, name="default", emit=log_print, stop_flag=None):
        self.dir = RUNS / name
        self.dir.mkdir(parents=True, exist_ok=True)
        self.emit = emit
        self.stop_flag = stop_flag or (lambda: False)
        self.manifest_path = self.dir / "manifest.json"
        self.manifest = json.loads(self.manifest_path.read_text()) if self.manifest_path.exists() else {
            "checkpoints": [], "history": {}, "config": None}
        torch.set_num_threads(max(1, min(8, torch.get_num_threads())))

    def save_manifest(self):
        self.manifest_path.write_text(json.dumps(self.manifest))

    # ---------------------------------------------------------------- data
    def prepare(self):
        self.emit({"type": "stage", "stage": "data", "msg": "generating TinyWorld corpus"})
        docs = D.pretrain_corpus(60_000, seed=1337)
        val_docs = D.pretrain_corpus(1_000, seed=4242)
        sft_texts = [D.chat(q, a) for q, a in D.sft_corpus(2_000)]
        self.emit({"type": "stage", "stage": "tokenizer", "msg": "training byte-level BPE (512 tokens)"})
        tok = BPETokenizer.train(docs[:20_000] + sft_texts, vocab_size=512,
                                 log=lambda m, p, c: self.emit({"type": "log", "msg": f"merge {m}: {p} (count {c})"}))
        tok.save(self.dir / "tokenizer.json")
        bos = tok.special["<|bos|>"]

        def stream(ds):
            out = []
            for d in ds:
                out.append(bos)
                out.extend(tok.encode(d))
            return torch.tensor(out, dtype=torch.long)

        train, val = stream(docs), stream(val_docs)
        torch.save({"train": train, "val": val}, self.dir / "pretrain_tokens.pt")
        (self.dir / "sample_corpus.txt").write_text("\n".join(docs[:300]))
        self.emit({"type": "log", "msg": f"corpus: {len(docs)} docs, {len(train):,} train tokens, {len(val):,} val tokens"})
        self.manifest["corpus"] = {"docs": len(docs), "train_tokens": len(train), "val_tokens": len(val),
                                   "vocab_size": tok.vocab_size}
        self.save_manifest()
        return tok

    def tokenizer(self):
        return BPETokenizer.load(self.dir / "tokenizer.json")

    # ---------------------------------------------------------------- checkpoints
    def ckpt_id(self, stage, step):
        return f"{stage}-{step:05d}"

    def save_ckpt(self, model, stage, step, meta):
        cid = self.ckpt_id(stage, step)
        torch.save(model.state_dict(), self.dir / f"{cid}.pt")
        entry = {"id": cid, "stage": stage, "step": step, **meta}
        self.manifest["checkpoints"] = [c for c in self.manifest["checkpoints"] if c["id"] != cid] + [entry]
        order = {"pretrain": 0, "sft": 1, "rl": 2}
        self.manifest["checkpoints"].sort(key=lambda c: (order[c["stage"]], c["step"]))
        self.save_manifest()
        self.emit({"type": "checkpoint", **entry})

    def load_model(self, cid) -> GPT:
        model = GPT(Config(**self.manifest["config"]))
        model.load_state_dict(torch.load(self.dir / f"{cid}.pt", weights_only=True))
        model.eval()
        return model

    def clear_stage(self, stage):
        for c in [c for c in self.manifest["checkpoints"] if c["stage"] == stage]:
            (self.dir / f"{c['id']}.pt").unlink(missing_ok=True)
        self.manifest["checkpoints"] = [c for c in self.manifest["checkpoints"] if c["stage"] != stage]
        self.manifest["history"].pop(stage, None)
        self.save_manifest()

    # ---------------------------------------------------------------- evals
    @torch.no_grad()
    def val_loss(self, model, val, T=128, n=16):
        model.eval()
        g = torch.Generator().manual_seed(0)
        ix = torch.randint(0, len(val) - T - 1, (n,), generator=g)
        x = torch.stack([val[i:i + T] for i in ix])
        y = torch.stack([val[i + 1:i + T + 1] for i in ix])
        return float(model(x, y)[1])

    def pretrain_samples(self, model, tok):
        out = []
        for i, p in enumerate(D.TRACKED_PRETRAIN_PROMPTS):
            ids = [tok.special["<|bos|>"]] + tok.encode(p)
            g = generate(model, tok, ids, max_new=24, temperature=0.8, seed=100 + i,
                         stop_ids=(tok.special["<|bos|>"],))
            out.append({"prompt": p, "completion": g["text"]})
        return out

    def chat_ids(self, tok, user):
        return [tok.special["<|bos|>"]] + tok.encode(f"<|user|>{user}<|assistant|>")

    def chat_samples(self, model, tok, temperature=0.0):
        out = []
        end = tok.special["<|end|>"]
        for i, p in enumerate(D.TRACKED_CHAT_PROMPTS):
            g = generate(model, tok, self.chat_ids(tok, p), max_new=60, temperature=temperature,
                         seed=200 + i, stop_ids=(end, tok.special["<|bos|>"]))
            out.append({"prompt": p, "completion": g["text"]})
        return out

    @torch.no_grad()
    def arith_accuracy(self, model, tok, n=200, seed=999, problem=D.rl_problem, return_steps=False):
        """Greedy accuracy on held-out addition. Batched: all prompts are the same length."""
        rng = random.Random(seed)
        probs = [problem(rng) for _ in range(n)]
        end = tok.special["<|end|>"]
        prompts = torch.tensor([self.chat_ids(tok, q) for q, _ in probs])
        model.eval()
        caches = [{"len": 0} for _ in model.blocks]
        logits, _, _ = model(prompts, kv_caches=caches)
        for c in caches:
            c["len"] = prompts.size(1)
        outs = []
        for _ in range(24):
            nxt = logits[:, -1].argmax(-1)
            outs.append(nxt)
            logits, _, _ = model(nxt[:, None], kv_caches=caches)
            for c in caches:
                c["len"] += 1
        outs = torch.stack(outs, 1).tolist()
        correct, steps, valid = 0, 0, 0
        for (q, ans), o in zip(probs, outs):
            o = o[:o.index(end)] if end in o else o
            txt = tok.decode(o)
            correct += D.parse_answer(txt) == ans
            steps += D.uses_steps(txt)
            valid += D.work_is_valid(txt, q)
        if return_steps == "all":
            return correct / n, steps / n, valid / n
        return (correct / n, steps / n) if return_steps else correct / n

    def fact_accuracy(self, model, tok, n=60):
        rng = random.Random(31)
        end = tok.special["<|end|>"]
        qs = []
        while len(qs) < n:
            q, a = D.sft_example(rng)
            if "+" in q or "story" in q or q.startswith(("Hi", "Hello", "Who", "Thank")):
                continue
            qs.append((q, a))
        ok = 0
        for q, a in qs:
            g = generate(model, tok, self.chat_ids(tok, q), max_new=24, temperature=0, stop_ids=(end,))
            ok += g["text"].strip() == a
        return ok / n

    # ---------------------------------------------------------------- stage 1: pretraining
    def pretrain(self, steps=2500, batch=32, T=128, use_muon=True, cfg_overrides=None):
        tok = self.tokenizer() if (self.dir / "tokenizer.json").exists() else self.prepare()
        if not (self.dir / "pretrain_tokens.pt").exists():
            tok = self.prepare()
        data = torch.load(self.dir / "pretrain_tokens.pt")
        train, val = data["train"], data["val"]
        torch.manual_seed(0)
        cfg = Config(vocab_size=tok.vocab_size, max_seq=T, **(cfg_overrides or {}))
        dev = "mps" if torch.backends.mps.is_available() else "cpu"
        model = GPT(cfg).to(dev)
        self.manifest["config"] = cfg.to_dict()
        self.clear_stage("pretrain"); self.clear_stage("sft"); self.clear_stage("rl")
        self.emit({"type": "stage", "stage": "pretrain", "params": model.num_params(), "steps": steps,
                   "tokens_per_step": batch * T, "msg": f"pretraining {model.num_params():,} params"})
        opts = make_optimizers(model, use_muon=use_muon)
        base = [o.param_groups[0]["lr"] for o in opts]
        hist = {"step": [], "loss": [], "lr": [], "grad_norm": [], "val": [], "val_step": []}
        g = torch.Generator().manual_seed(1)
        t_start = time.time()
        for step in range(steps + 1):
            if step in PRETRAIN_CKPTS or step == steps:
                cpu_model = copy.deepcopy(model).cpu()  # evaluate + save on CPU
                vl = self.val_loss(cpu_model, val)
                hist["val"].append(vl); hist["val_step"].append(step)
                self.save_ckpt(cpu_model, "pretrain", step, {
                    "tokens_seen": step * batch * T, "val_loss": vl, "samples": self.pretrain_samples(cpu_model, tok)})
            if step == steps or self.stop_flag():
                break
            model.train()
            mult = wsd_lr(step, steps, warmup=50)
            set_lr(opts, base, mult)
            ix = torch.randint(0, len(train) - T - 1, (batch,), generator=g)
            x = torch.stack([train[i:i + T] for i in ix]).to(dev)
            y = torch.stack([train[i + 1:i + T + 1] for i in ix]).to(dev)
            _, loss, _ = model(x, y)
            for o in opts:
                o.zero_grad(set_to_none=True)
            loss.backward()
            gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
            for o in opts:
                o.step()
            el = time.time() - t_start
            hist["step"].append(step); hist["loss"].append(float(loss)); hist["lr"].append(mult); hist["grad_norm"].append(gn)
            self.emit({"type": "pretrain_step", "step": step, "loss": float(loss), "lr_mult": mult, "grad_norm": gn,
                       "tok_per_s": (step + 1) * batch * T / max(el, 1e-6)})
        hist["device"] = dev
        self.manifest["history"]["pretrain"] = hist
        self.save_manifest()
        return model

    # ---------------------------------------------------------------- stage 2: SFT
    def sft_batches(self, tok, n_examples=12_000, batch=32, seed=7):
        """Each chat is its own row. Loss mask = 1 only on assistant tokens (+ <|end|>)."""
        rng = random.Random(seed)
        ex = D.sft_corpus(n_examples, seed=seed)
        bos, asst, end = tok.special["<|bos|>"], tok.special["<|assistant|>"], tok.special["<|end|>"]
        rows = []
        for q, a in ex:
            ids = [bos] + tok.encode(f"<|user|>{q}<|assistant|>{a}<|end|>")
            ids = ids[:129]
            k = ids.index(asst)
            mask = [0] * (k) + [1] * (len(ids) - 1 - k)  # predict tokens after <|assistant|>
            rows.append((ids, mask))
        rng.shuffle(rows)
        for i in range(0, len(rows) - batch + 1, batch):
            chunk = rows[i:i + batch]
            L = max(len(r[0]) for r in chunk)
            x = torch.full((batch, L - 1), end)
            y = torch.full((batch, L - 1), end)
            m = torch.zeros(batch, L - 1)
            for j, (ids, mask) in enumerate(chunk):
                n = len(ids) - 1
                x[j, :n] = torch.tensor(ids[:-1]); y[j, :n] = torch.tensor(ids[1:]); m[j, :n] = torch.tensor(mask, dtype=torch.float)
            yield x, y, m

    def sft(self, steps=600, lr=1e-3):
        tok = self.tokenizer()
        base_ck = [c for c in self.manifest["checkpoints"] if c["stage"] == "pretrain"][-1]["id"]
        model = self.load_model(base_ck)
        self.clear_stage("sft"); self.clear_stage("rl")
        self.emit({"type": "stage", "stage": "sft", "steps": steps, "msg": f"SFT from {base_ck}"})
        opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.0)
        hist = {"step": [], "loss": [], "arith": [], "arith3": [], "facts": [], "eval_step": []}
        batches = self.sft_batches(tok, n_examples=(steps + 1) * 32)
        for step in range(steps + 1):
            if step in SFT_CKPTS or step == steps:
                acc = self.arith_accuracy(model, tok, problem=D.two_term_problem)
                acc3, fa = self.arith_accuracy(model, tok), self.fact_accuracy(model, tok)
                hist["arith"].append(acc); hist["arith3"].append(acc3); hist["facts"].append(fa); hist["eval_step"].append(step)
                self.save_ckpt(model, "sft", step, {"arith_acc": acc, "arith3_acc": acc3, "fact_acc": fa,
                                                    "samples": self.chat_samples(model, tok)})
            if step == steps or self.stop_flag():
                break
            model.train()
            for gparam in opt.param_groups:
                gparam["lr"] = lr * wsd_lr(step, steps, warmup=20, decay_frac=0.3)
            x, y, m = next(batches)
            _, loss, _ = model(x, y, loss_mask=m)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            hist["step"].append(step); hist["loss"].append(float(loss))
            self.emit({"type": "sft_step", "step": step, "loss": float(loss)})
        self.manifest["history"]["sft"] = hist
        self.save_manifest()
        return model

    # ---------------------------------------------------------------- stage 3: RL (GRPO)
    def rl(self, steps=200, prompts_per_step=16, group=8, lr=2e-4, clip_lo=0.2, clip_hi=0.28,
           inner_epochs=2, beta_kl=0.0, temperature=0.8):
        """GRPO (Shao et al. 2024, DeepSeekMath) with a few DAPO-style tweaks:
        token-level loss averaging, asymmetric 'clip-higher', no KL term by default."""
        tok = self.tokenizer()
        base_ck = [c for c in self.manifest["checkpoints"] if c["stage"] == "sft"][-1]["id"]
        policy = self.load_model(base_ck)
        ref = self.load_model(base_ck)
        self.clear_stage("rl")
        self.emit({"type": "stage", "stage": "rl", "steps": steps, "msg": f"GRPO from {base_ck}"})
        opt = torch.optim.AdamW(policy.parameters(), lr=lr, betas=(0.9, 0.99), weight_decay=0.0)
        end = tok.special["<|end|>"]
        rng = random.Random(2024)
        gen = torch.Generator().manual_seed(2024)
        hist = {"step": [], "reward": [], "solved_groups": [], "zero_adv_frac": [], "resp_len": [], "steps_frac": [],
                "kl": [], "clip_frac": [], "eval_acc": [], "eval_steps_frac": [], "eval_step": [], "examples": [],
                "work_valid": [], "eval_work_valid": []}
        tracked = [("What is 27 + 18 + 36?", 81), ("What is 45 + 39 + 17?", 101), ("What is 14 + 48 + 29?", 91)]
        tracked_hist = []
        MAXN = 24
        for step in range(steps + 1):
            if step in RL_CKPTS or step == steps or step % 20 == 0:
                acc, sf, wv = self.arith_accuracy(policy, tok, return_steps="all")
                hist["eval_acc"].append(acc); hist["eval_steps_frac"].append(sf); hist["eval_step"].append(step)
                hist["eval_work_valid"].append(wv)
                # sample each tracked prompt 16x to estimate its pass rate
                tr = []
                for q, ans in tracked:
                    toks, mask = sample_batch(policy, self.chat_ids(tok, q), 16, MAXN, end, temperature, gen)
                    texts = [tok.decode([t for t in row if t != end]) for row in toks.tolist()]
                    tr.append({"prompt": q, "answer": ans, "pass_rate": sum(D.parse_answer(t) == ans for t in texts) / 16,
                               "steps_rate": sum(D.uses_steps(t) for t in texts) / 16,
                               "valid_rate": sum(D.work_is_valid(t, q) for t in texts) / 16,
                               "samples": [{"text": t, "correct": D.parse_answer(t) == ans, "valid": D.work_is_valid(t, q)}
                                           for t in texts[:8]]})
                tracked_hist.append({"step": step, "tracked": tr})
                if step in RL_CKPTS or step == steps:
                    self.save_ckpt(policy, "rl", step, {"arith3_acc": acc, "steps_frac": sf, "work_valid": wv, "samples": self.chat_samples(policy, tok),
                                                        "tracked": tr})
            if step == steps or self.stop_flag():
                break

            # ---- 1. rollouts: G samples per prompt from the current policy
            all_x, all_m, all_adv, all_r, lens = [], [], [], [], []
            solved, zero, n_steps, n_valid = 0, 0, 0, 0
            example = None
            for p in range(prompts_per_step):
                q, ans = D.rl_problem(rng)
                prompt = self.chat_ids(tok, q)
                toks, mask = sample_batch(policy, prompt, group, MAXN, end, temperature, gen)
                texts = [tok.decode([t for t in row if t != end]) for row in toks.tolist()]
                r = torch.tensor([1.0 if D.parse_answer(t) == ans else 0.0 for t in texts])
                # ---- 2. group-relative advantage: how much better than your siblings?
                adv = (r - r.mean()) / (r.std() + 1e-4)
                n_steps += sum(D.uses_steps(t) for t in texts)
                n_valid += sum(D.work_is_valid(t, q) for t in texts)
                solved += int(r.max() > 0)
                zero += int(r.std() == 0)
                full = torch.cat([torch.tensor([prompt]).repeat(group, 1), toks], 1)
                all_x.append(full); all_m.append(mask); all_adv.append(adv); all_r.append(r)
                lens.append(float(mask.sum(1).mean()))
                if example is None and 0 < r.mean() < 1:
                    example = {"prompt": q, "answer": ans, "responses": texts, "rewards": r.tolist(),
                               "valid": [D.work_is_valid(t, q) for t in texts],
                               "advantages": [round(a, 3) for a in adv.tolist()]}
            X = torch.cat(all_x); M = torch.cat(all_m); A = torch.cat(all_adv); R = torch.cat(all_r)
            P = len(prompt)
            # old log-probs (behaviour policy) and reference log-probs, at the SAME temperature we sampled with,
            # so that pi_old really is the distribution the rollouts came from
            with torch.no_grad():
                old_lp = self._token_logprobs(policy, X, P, temperature)
                ref_lp = self._token_logprobs(ref, X, P, temperature)
            # ---- 3. clipped policy-gradient update(s), PPO-style
            clip_fracs, kls = [], []
            policy.train()
            for _ in range(inner_epochs):
                lp = self._token_logprobs(policy, X, P, temperature)
                ratio = (lp - old_lp).exp()
                adv_t = A[:, None]
                surr1 = ratio * adv_t
                surr2 = ratio.clamp(1 - clip_lo, 1 + clip_hi) * adv_t
                pg = -torch.min(surr1, surr2)
                kl = (ref_lp - lp).exp() - (ref_lp - lp) - 1  # k3 estimator, always >= 0
                loss_tok = pg + beta_kl * kl
                loss = (loss_tok * M).sum() / M.sum()  # token-level average (DAPO)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
                opt.step()
                clipped = ((ratio > 1 + clip_hi) & (adv_t > 0)) | ((ratio < 1 - clip_lo) & (adv_t < 0))  # gradient zeroed
                clip_fracs.append(float((clipped * M).sum() / M.sum()))
                kls.append(float((kl * M).sum() / M.sum()))
            hist["step"].append(step); hist["reward"].append(float(R.mean()))
            hist["solved_groups"].append(solved / prompts_per_step); hist["zero_adv_frac"].append(zero / prompts_per_step)
            hist["steps_frac"].append(n_steps / (prompts_per_step * group))
            hist["work_valid"].append(n_valid / (prompts_per_step * group))
            hist["resp_len"].append(sum(lens) / len(lens)); hist["kl"].append(kls[-1]); hist["clip_frac"].append(clip_fracs[-1])
            if example and step % 5 == 0:
                hist["examples"].append({"step": step, **example})
            ev = {"type": "rl_step", "step": step, "reward": float(R.mean()), "kl": kls[-1],
                  "steps_frac": hist["steps_frac"][-1], "work_valid": hist["work_valid"][-1], "resp_len": hist["resp_len"][-1],
                  "zero_adv_frac": zero / prompts_per_step}
            if hist["eval_step"] and hist["eval_step"][-1] == step:
                ev["eval_acc"] = hist["eval_acc"][-1]
            self.emit(ev)
        hist["tracked"] = tracked_hist
        self.manifest["history"]["rl"] = hist
        self.save_manifest()
        return policy

    @staticmethod
    def _token_logprobs(model, X, P, temperature=1.0):
        """log pi(token_t | prefix) for each generated token (positions >= P), under the sampling temperature."""
        logits, _, _ = model(X[:, :-1])
        lp = (logits / temperature).log_softmax(-1).gather(-1, X[:, 1:, None]).squeeze(-1)
        return lp[:, P - 1:]

    # ---------------------------------------------------------------- all
    def run_all(self, stages=("pretrain", "sft", "rl")):
        t0 = time.time()
        if "pretrain" in stages:
            self.prepare()
            self.pretrain()
        if "sft" in stages and not self.stop_flag():
            self.sft()
        if "rl" in stages and not self.stop_flag():
            self.rl()
        self.emit({"type": "done", "seconds": round(time.time() - t0, 1)})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["all", "pretrain", "sft", "rl"], default="all")
    ap.add_argument("--run", default="default")
    a = ap.parse_args()
    r = Run(a.run)
    if a.stage == "all":
        r.run_all()
    elif a.stage == "pretrain":
        r.prepare(); r.pretrain()
    elif a.stage == "sft":
        r.sft()
    else:
        r.rl()
