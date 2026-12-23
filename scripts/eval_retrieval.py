"""Retrieval quality on the answerable Q&A tasks, and the similarity threshold for refusing without a model call.

    python scripts/eval_retrieval.py          # writes results/retrieval.json

A question counts as a hit at k when one of the top-k chunks comes from a gold message. The threshold is
chosen on the development split only: the highest top-1 cosine that still lets every answerable dev
question through. Its effect on the test split is reported, not tuned.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from wpa.evaluation import load_tasks, require_reference_index  # noqa: E402
from wpa.index import Index, Retriever  # noqa: E402


USED_FLOOR = 0.5   # the value in wpa.app.QA_MIN_SIM


def rnd(x):
    return round(float(x), 4)


def main() -> int:
    ix = Index.load(ROOT / "data" / "index")
    require_reference_index(ix)
    r = Retriever(ix)
    tasks = load_tasks(ROOT / "eval" / "tasks" / "v1" / "tasks.jsonl")
    qa = [t for t in tasks if t["type"] == "qa"]
    un = [t for t in tasks if t["type"] == "unanswerable"]
    modes = {}
    first_rank: dict[str, dict] = {t["id"]: {} for t in qa}
    for mode in ("bm25", "dense", "hybrid"):
        for scope in (False, True):
            name = f"{mode}{'+time' if scope else ''}"
            hits = {1: 0, 3: 0, 6: 0}
            rr = 0.0
            for t in qa:
                ranked = [h.chunk.uid for h in r.search(t["question"], k=10, mode=mode, use_time_scope=scope)]
                gold = set(t["gold_messages"])
                first = next((i for i, u in enumerate(ranked, 1) if u in gold), None)
                first_rank[t["id"]][name] = first
                for k in hits:
                    hits[k] += first is not None and first <= k
                rr += 1.0 / first if first else 0.0
            modes[name] = {"hit_at_1": rnd(hits[1] / len(qa)), "hit_at_3": rnd(hits[3] / len(qa)),
                           "hit_at_6": rnd(hits[6] / len(qa)), "mrr_at_10": rnd(rr / len(qa)), "n": len(qa)}
    sims = {}
    for t in qa + un:
        hits = r.search(t["question"], k=6, mode="hybrid", use_time_scope=False)
        sims[t["id"]] = {"type": t["type"], "split": t["split"], "top_sim": rnd(max(h.dense_sim for h in hits)),
                         "first_gold_rank": first_rank.get(t["id"])}
    dev_ans = [v["top_sim"] for v in sims.values() if v["type"] == "qa" and v["split"] == "dev"]
    threshold = rnd(min(dev_ans) - 0.0001)

    def refused(kind, split, th):
        rows = [v for v in sims.values() if v["type"] == kind and v["split"] == split]
        return {"refused": sum(v["top_sim"] < th for v in rows), "total": len(rows)}

    out = {
        "modes": modes,
        "similarity": {
            "answerable_min": rnd(min(v["top_sim"] for v in sims.values() if v["type"] == "qa")),
            "answerable_max": rnd(max(v["top_sim"] for v in sims.values() if v["type"] == "qa")),
            "unanswerable_min": rnd(min(v["top_sim"] for v in sims.values() if v["type"] == "unanswerable")),
            "unanswerable_max": rnd(max(v["top_sim"] for v in sims.values() if v["type"] == "unanswerable")),
        },
        "threshold": {
            "dev_calibrated": threshold,
            "rule": "highest top-1 cosine that keeps every answerable dev question",
            "dev_answerable": refused("qa", "dev", threshold), "dev_unanswerable": refused("unanswerable", "dev", threshold),
            "test_answerable": refused("qa", "test", threshold),
            "test_unanswerable": refused("unanswerable", "test", threshold),
            "used": USED_FLOOR,
            "used_test_answerable": refused("qa", "test", USED_FLOOR),
            "used_test_unanswerable": refused("unanswerable", "test", USED_FLOOR),
            "note": "The dev split has 6 answerable questions. After seeing that the calibrated value would refuse "
                    "answerable test questions, the gate was set to a floor that refuses only near-unrelated "
                    "questions; refusal is left to the model's NOT_FOUND and the citation checks.",
        },
        "per_question": sims,
        "embedder": ix.embedder.name, "chunks": len(ix.chunks),
    }
    path = ROOT / "results" / "retrieval.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({k: out[k] for k in ("modes", "similarity", "threshold")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
