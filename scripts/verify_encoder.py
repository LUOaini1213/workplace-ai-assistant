"""Check the numpy BERT encoder against the reference sentence-transformers implementation.

Needs an environment with torch and sentence-transformers (not part of requirements.txt); run once:

    python scripts/verify_encoder.py            # writes results/encoder_check.json

The sentences are written for this check (not taken from the corpus).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from wpa.embed import BertEncoder, default_model_dir  # noqa: E402

SENTENCES = [
    "The release vote passed with three binding votes.",
    "Can someone review the pull request before Friday?",
    "We agreed to drop support for the oldest Python version.",
    "The town hall recording is linked in the minutes.",
    "Please cut a new release candidate after the fix is merged.",
    "Scheduling the sync for Thursday at 2 pm Singapore time.",
    "The proposal needs a lazy consensus period of 72 hours.",
    "I will update the documentation and close the ticket.",
    "Which version of the chart was released last month?",
    "Telemetry should be opt-out and documented in the release notes.",
    "short",
    "A much longer sentence that keeps going to exercise padding and attention masks across a batch "
    "of uneven lengths, so that the masked positions must not change the pooled vector at all.",
]


def main() -> int:
    from sentence_transformers import SentenceTransformer

    model_dir = default_model_dir()
    if model_dir is None:
        print("model files not found")
        return 2
    ref_model = SentenceTransformer(str(model_dir), device="cpu")
    ours = BertEncoder(model_dir, max_length=256, batch_size=4)
    rows = {}
    for label, query in (("passage", False), ("query", True)):
        texts = [ours.query_prefix + s for s in SENTENCES] if query else SENTENCES
        ref = ref_model.encode(texts, normalize_embeddings=True, batch_size=4)
        t0 = time.perf_counter()
        got = ours.embed(SENTENCES, query=query)
        secs = time.perf_counter() - t0
        cos = (ref * got).sum(axis=1)
        rows[label] = {
            "n": len(SENTENCES),
            "max_abs_diff": float(np.abs(ref - got).max()),
            "min_cosine": float(cos.min()),
            "numpy_seconds": round(secs, 3),
        }
    import sentence_transformers
    import torch
    out = {
        "model": ours.name,
        "dim": ours.dim,
        "reference": f"sentence-transformers {sentence_transformers.__version__}, torch {torch.__version__}",
        "checks": rows,
        "pass": all(r["max_abs_diff"] < 1e-4 for r in rows.values()),
    }
    path = ROOT / "results" / "encoder_check.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(out, indent=1))
    return 0 if out["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
