"""Text embedders.

- ``HashingEmbedder``: signed feature hashing of word unigrams and bigrams. Deterministic, no weights;
  used by the tests and as a fallback when no model files are present.
- ``BertEncoder``: a BERT encoder (default ``BAAI/bge-small-en-v1.5``) evaluated in numpy from its
  safetensors weights, so the service needs no deep-learning framework. ``scripts/verify_encoder.py``
  compares its output with the reference sentence-transformers implementation.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np

from .text import tokenize

BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def l2_normalise(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(norms, 1e-12)


class HashingEmbedder:
    """Signed hashing trick over unigrams and bigrams, L2-normalised."""

    name = "hashing-256"

    def __init__(self, dim: int = 256):
        self.dim = dim

    def _bucket(self, feature: str) -> tuple[int, float]:
        h = int.from_bytes(hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest(), "big")
        return h % self.dim, (1.0 if (h >> 63) & 1 else -1.0)

    def embed(self, texts: list[str], query: bool = False) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            toks = tokenize(text)
            feats = toks + [f"{a} {b}" for a, b in zip(toks, toks[1:])]
            for f in feats:
                i, sign = self._bucket(f)
                out[row, i] += sign
        return l2_normalise(out)


def _erf(x: np.ndarray) -> np.ndarray:
    """Abramowitz & Stegun 7.1.26 (absolute error below 1.5e-7), vectorised."""
    sign = np.sign(x)
    a = np.abs(x)
    t = 1.0 / (1.0 + 0.3275911 * a)
    poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))))
    return sign * (1.0 - poly * np.exp(-a * a))


def gelu(x: np.ndarray) -> np.ndarray:
    """Exact (erf) GELU, as BERT's ``hidden_act = "gelu"``."""
    return 0.5 * x * (1.0 + _erf(x / math.sqrt(2.0)))


def layer_norm(x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float) -> np.ndarray:
    mu = x.mean(axis=-1, keepdims=True)
    var = ((x - mu) ** 2).mean(axis=-1, keepdims=True)
    return (x - mu) / np.sqrt(var + eps) * w + b


def default_model_dir(repo: str = "BAAI/bge-small-en-v1.5") -> Path | None:
    """Model folder from WPA_EMBED_MODEL_DIR, else the newest snapshot in the local Hugging Face cache."""
    env = os.environ.get("WPA_EMBED_MODEL_DIR")
    if env:
        p = Path(env)
        return p if (p / "model.safetensors").exists() else None
    hub = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"
    snaps = hub / ("models--" + repo.replace("/", "--")) / "snapshots"
    if not snaps.exists():
        return None
    found = [d for d in snaps.iterdir() if (d / "model.safetensors").exists() and (d / "tokenizer.json").exists()]
    return max(found, key=lambda d: d.stat().st_mtime) if found else None


class BertEncoder:
    """BERT encoder with CLS pooling and L2 normalisation, evaluated in float32 numpy."""

    def __init__(self, model_dir: Path | str, max_length: int = 256, batch_size: int = 16,
                 query_prefix: str = BGE_QUERY_PREFIX):
        from safetensors.numpy import load_file
        from tokenizers import Tokenizer

        model_dir = Path(model_dir)
        cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        if cfg.get("hidden_act") != "gelu" or cfg.get("position_embedding_type", "absolute") != "absolute":
            raise ValueError("only BERT models with erf GELU and absolute positions are supported")
        self.heads = int(cfg["num_attention_heads"])
        self.layers = int(cfg["num_hidden_layers"])
        self.eps = float(cfg["layer_norm_eps"])
        raw = load_file(str(model_dir / "model.safetensors"))
        self.w = {(k[5:] if k.startswith("bert.") else k): v.astype(np.float32) for k, v in raw.items()}
        self.dim = int(cfg["hidden_size"])
        self.max_length = max_length
        self.batch_size = batch_size
        self.query_prefix = query_prefix
        self.tok = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        self.tok.enable_truncation(max_length=max_length)
        self.name = f"{model_dir.parent.parent.name.replace('models--', '').replace('--', '/')}-numpy"

    def _forward(self, ids: np.ndarray, mask: np.ndarray) -> np.ndarray:
        w, n_batch, seq = self.w, ids.shape[0], ids.shape[1]
        x = (w["embeddings.word_embeddings.weight"][ids]
             + w["embeddings.position_embeddings.weight"][np.arange(seq)][None, :, :]
             + w["embeddings.token_type_embeddings.weight"][0][None, None, :])
        x = layer_norm(x, w["embeddings.LayerNorm.weight"], w["embeddings.LayerNorm.bias"], self.eps)
        hd = self.dim // self.heads
        bias = np.where(mask[:, None, None, :] > 0, 0.0, -1e9).astype(np.float32)
        for i in range(self.layers):
            p = f"encoder.layer.{i}."

            def lin(t, name):
                return t @ w[p + name + ".weight"].T + w[p + name + ".bias"]

            q = lin(x, "attention.self.query").reshape(n_batch, seq, self.heads, hd).transpose(0, 2, 1, 3)
            k = lin(x, "attention.self.key").reshape(n_batch, seq, self.heads, hd).transpose(0, 2, 3, 1)
            v = lin(x, "attention.self.value").reshape(n_batch, seq, self.heads, hd).transpose(0, 2, 1, 3)
            scores = (q @ k) / math.sqrt(hd) + bias
            scores = scores - scores.max(axis=-1, keepdims=True)
            probs = np.exp(scores)
            probs /= probs.sum(axis=-1, keepdims=True)
            ctx = (probs @ v).transpose(0, 2, 1, 3).reshape(n_batch, seq, self.dim)
            x = layer_norm(lin(ctx, "attention.output.dense") + x,
                           w[p + "attention.output.LayerNorm.weight"], w[p + "attention.output.LayerNorm.bias"],
                           self.eps)
            h = gelu(lin(x, "intermediate.dense"))
            x = layer_norm(lin(h, "output.dense") + x, w[p + "output.LayerNorm.weight"],
                           w[p + "output.LayerNorm.bias"], self.eps)
        return x[:, 0, :]

    def embed(self, texts: list[str], query: bool = False) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        if query and self.query_prefix:
            texts = [self.query_prefix + t for t in texts]
        encs = self.tok.encode_batch(texts)
        order = sorted(range(len(texts)), key=lambda i: len(encs[i].ids))
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for start in range(0, len(order), self.batch_size):
            idx = order[start:start + self.batch_size]
            seq = max(len(encs[i].ids) for i in idx)
            ids = np.zeros((len(idx), seq), dtype=np.int64)
            mask = np.zeros((len(idx), seq), dtype=np.int64)
            for r, i in enumerate(idx):
                e = encs[i].ids
                ids[r, :len(e)] = e
                mask[r, :len(e)] = 1
            out[idx] = self._forward(ids, mask)
        return l2_normalise(out)


def load_embedder(kind: str = "auto"):
    """``bge`` (requires model files), ``hashing``, or ``auto`` (bge when present, else hashing)."""
    if kind in ("auto", "bge"):
        d = default_model_dir()
        if d is not None:
            return BertEncoder(d)
        if kind == "bge":
            raise FileNotFoundError("bge-small-en-v1.5 model files not found; set WPA_EMBED_MODEL_DIR")
    return HashingEmbedder()
