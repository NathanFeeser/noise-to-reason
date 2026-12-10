"""
Byte-level BPE tokenizer, trained from scratch on our corpus.

Same recipe as GPT-2/GPT-4/Llama-3 style tokenizers, minus the scale:

  1. Pre-tokenize with a regex so merges never cross word/number/space boundaries.
     Like most modern tokenizers we split numbers into single digits, which
     makes arithmetic far easier to learn.
  2. Start from the 256 raw bytes (so ANY string is encodable, no <unk>).
  3. Repeatedly merge the most frequent adjacent pair into a new token.

Real tokenizers use ~100k-260k tokens; we use 512 because our world is tiny.
"""

from __future__ import annotations

import json
import re
from collections import Counter

from .data import SPECIAL

PAT = re.compile(r"'(?:s|t|re|ve|m|ll|d)| ?[A-Za-z]+| ?[0-9]| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+")
SPECIAL_RE = re.compile("(" + "|".join(re.escape(s) for s in SPECIAL) + ")")


def _merge(ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
    out, i = [], 0
    while i < len(ids):
        if i < len(ids) - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


class BPETokenizer:
    def __init__(self, merges: list[tuple[int, int]] | None = None):
        self.merges: list[tuple[int, int]] = merges or []
        self._build()

    # ------------------------------------------------------------------ setup
    def _build(self):
        self.ranks = {tuple(p): i for i, p in enumerate(self.merges)}
        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        for i, (a, b) in enumerate(self.merges):
            self.vocab[256 + i] = self.vocab[a] + self.vocab[b]
        base = 256 + len(self.merges)
        self.special = {s: base + i for i, s in enumerate(SPECIAL)}
        self.special_inv = {v: k for k, v in self.special.items()}
        self.vocab_size = base + len(SPECIAL)
        self._cache: dict[str, list[int]] = {}

    @classmethod
    def train(cls, texts: list[str], vocab_size: int = 512, log=None) -> "BPETokenizer":
        n_merges = vocab_size - 256
        words = Counter()
        for t in texts:
            for chunk in SPECIAL_RE.split(t):
                if chunk in SPECIAL or not chunk:
                    continue
                words.update(PAT.findall(chunk))
        seqs = {w: list(w.encode("utf-8")) for w in words}
        merges: list[tuple[int, int]] = []
        for m in range(n_merges):
            pairs = Counter()
            for w, ids in seqs.items():
                f = words[w]
                for p in zip(ids, ids[1:]):
                    pairs[p] += f
            if not pairs:
                break
            best = max(pairs, key=pairs.get)
            new_id = 256 + m
            merges.append(best)
            for w in seqs:
                seqs[w] = _merge(seqs[w], best, new_id)
            if log and m % 64 == 0:
                log(m, best, pairs[best])
        return cls(merges)

    # ------------------------------------------------------------------ encode / decode
    def _encode_chunk(self, chunk: str) -> list[int]:
        if chunk in self._cache:
            return self._cache[chunk]
        ids = list(chunk.encode("utf-8"))
        while len(ids) >= 2:
            pair = min(zip(ids, ids[1:]), key=lambda p: self.ranks.get(p, 1 << 30))
            if pair not in self.ranks:
                break
            ids = _merge(ids, pair, 256 + self.ranks[pair])
        self._cache[chunk] = ids
        return ids

    def encode(self, text: str, allow_special: bool = True) -> list[int]:
        """allow_special=False treats strings like "<|end|>" as plain text (use it for user input,
        so nobody can fake a turn marker by typing it)."""
        out: list[int] = []
        parts = SPECIAL_RE.split(text) if allow_special else [text]
        for part in parts:
            if not part:
                continue
            if allow_special and part in self.special:
                out.append(self.special[part])
            else:
                for chunk in PAT.findall(part):
                    out.extend(self._encode_chunk(chunk))
        return out

    def token_bytes(self, i: int) -> bytes:
        if i in self.special_inv:
            return self.special_inv[i].encode()
        return self.vocab[i]

    def decode(self, ids: list[int]) -> str:
        return b"".join(self.token_bytes(i) for i in ids).decode("utf-8", errors="replace")

    def token_str(self, i: int) -> str:
        return self.token_bytes(i).decode("utf-8", errors="replace")

    def encode_steps(self, text: str, max_steps: int = 400) -> dict:
        """For the UI: show BPE merging a string step by step."""
        # special tokens are carried through as fixed one-token chunks (never merged)
        chunks, state = [], []
        for part in SPECIAL_RE.split(text):
            if not part:
                continue
            if part in self.special:
                chunks.append(part); state.append([self.special[part]])
            else:
                for c in PAT.findall(part):
                    chunks.append(c); state.append(list(c.encode("utf-8")))
        steps = [{"merge": None, "chunks": [list(s) for s in state]}]
        while len(steps) < max_steps:
            best = None
            for ids in state:
                for p in zip(ids, ids[1:]):
                    r = self.ranks.get(p)
                    if r is not None and (best is None or r < best[0]):
                        best = (r, p)
            if best is None:
                break
            r, p = best
            state = [_merge(ids, p, 256 + r) for ids in state]
            steps.append({"merge": [p[0], p[1], 256 + r], "chunks": [list(s) for s in state]})
        return {"pretokens": chunks, "steps": steps}

    # ------------------------------------------------------------------ io
    def save(self, path):
        with open(path, "w") as f:
            json.dump({"merges": self.merges}, f)

    @classmethod
    def load(cls, path) -> "BPETokenizer":
        with open(path) as f:
            return cls([tuple(m) for m in json.load(f)["merges"]])
