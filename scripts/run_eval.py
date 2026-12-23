"""Run the versioned task set against one model and write its results.

    python scripts/run_eval.py --model qwen3.5:4b --phase cold     # empty response cache
    python scripts/run_eval.py --model qwen3.5:4b --phase warm     # same tasks, cache from the cold run
    python scripts/run_eval.py --model rules-stub --phase cold      # rule-based stub, no model

Results (scores, ids, latencies, tokens; no corpus text) go to results/eval/<model>__<phase>.json.
Full replies, which contain corpus-derived text, go to runs/ (git-ignored).
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from wpa import prompts  # noqa: E402
from wpa.app import QA_MIN_SIM  # noqa: E402
from wpa.evaluation import Harness, load_tasks, require_reference_index, summarise  # noqa: E402
from wpa.index import Index  # noqa: E402
from wpa.llm import CachedLLM, OllamaClient, ResponseCache, StubLLM  # noqa: E402


def slug(model: str) -> str:
    return model.replace(":", "-").replace("/", "-")


def unload_others(client: OllamaClient) -> None:
    """The 4 GB card holds one model; unload any other model left in memory before timing this one."""
    import urllib.request
    try:
        with urllib.request.urlopen(client.base_url + "/api/ps", timeout=10) as resp:
            loaded = [m["name"] for m in json.loads(resp.read().decode("utf-8")).get("models", [])]
    except OSError:
        return
    for name in loaded:
        if name != client.model:
            OllamaClient(name, base_url=client.base_url).unload()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--phase", choices=["cold", "warm"], default="cold")
    ap.add_argument("--only", default="", help="comma-separated task types or ids (for debugging; not saved)")
    a = ap.parse_args()
    task_dir = ROOT / "eval" / "tasks" / "v1"
    manifest = json.loads((task_dir / "MANIFEST.json").read_text(encoding="utf-8"))
    tasks = load_tasks(task_dir / "tasks.jsonl")
    if a.only:
        keep = set(a.only.split(","))
        tasks = [t for t in tasks if t["type"] in keep or t["id"] in keep]
    index = Index.load(ROOT / "data" / "index")
    if not a.only:
        require_reference_index(index)
    inner = StubLLM() if a.model == "rules-stub" else OllamaClient(a.model)
    if isinstance(inner, OllamaClient):
        unload_others(inner)
    cache_path = ROOT / "cache" / f"{slug(a.model)}.sqlite"
    if a.phase == "cold" and cache_path.exists() and not a.only:
        cache_path.unlink()
    cache = ResponseCache(cache_path)
    llm = CachedLLM(inner, cache)
    harness = Harness(index, llm, now=manifest["now"], min_sim=QA_MIN_SIM)
    started = time.perf_counter()

    def progress(i, n, r):
        print(f"[{i:2d}/{n}] {r['id']:5s} {r['type']:12s} {'PASS' if r['passed'] else 'fail'} "
              f"{r['llm_calls']} calls {r['latency_ms'] / 1000:6.1f}s", flush=True)

    rows = harness.run(tasks, progress)
    wall = time.perf_counter() - started        # the task set only; the reworded questions below are uncached
    paraphrase_rows = []
    if a.phase == "warm" and not a.only:
        # Exact-match caching cannot help a reworded question; measure that, and whether answers hold.
        spec = json.loads((task_dir / "paraphrases.json").read_text(encoding="utf-8"))
        by_id = {t["id"]: t for t in tasks}
        para = [{**by_id[p["of"]], "id": p["id"], "question": p["question"], "of": p["of"]} for p in spec["items"]]
        paraphrase_rows = harness.run(para, progress)
    out = {
        "model": a.model, "phase": a.phase,
        "model_digest": inner.digest() if isinstance(inner, OllamaClient) else None,
        "task_set": {"version": manifest["version"], "sha256": manifest["tasks_sha256"], "tasks": len(tasks)},
        "settings": {"temperature": 0, "seed": 0, "num_ctx": getattr(inner, "num_ctx", None),
                     "reasoning": "off" if isinstance(inner, OllamaClient) else None,
                     "prompt_version": prompts.PROMPT_VERSION, "qa_k": 6, "qa_min_sim": QA_MIN_SIM,
                     "retrieval": "hybrid (BM25 + bge-small-en-v1.5, RRF k=60)", "max_agent_steps": 4},
        "machine": {"gpu": "GTX 1650 4 GB", "os": platform.system()},
        "run_date": datetime.now().astimezone().strftime("%Y-%m-%d"),
        "wall_seconds": round(wall, 1),
        "calls_counted_once": True,             # see once() in scripts/summarise.py
        "summary": summarise(rows),
        "tasks": rows,
    }
    if paraphrase_rows:
        passed = {r["id"]: r["passed"] for r in rows}
        for r, p in zip(paraphrase_rows, para):
            r["of"] = p["of"]
            r["original_passed"] = passed[p["of"]]
        out["paraphrases"] = {
            "tasks": len(paraphrase_rows), "passed": sum(r["passed"] for r in paraphrase_rows),
            "originals_passed": sum(r["original_passed"] for r in paraphrase_rows),
            "llm_calls": sum(r["llm_calls"] for r in paraphrase_rows),
            "cached_calls": sum(r["cached_calls"] for r in paraphrase_rows), "rows": paraphrase_rows}
    if isinstance(inner, OllamaClient):
        inner.unload()
    if a.only:
        runs = ROOT / "runs"
        runs.mkdir(exist_ok=True)
        with open(runs / f"debug__{slug(a.model)}.jsonl", "w", encoding="utf-8", newline="\n") as f:
            for raw, row in zip(harness.raw, rows):
                f.write(json.dumps({"raw": raw, "row": row}, ensure_ascii=False, default=str) + "\n")
        print(json.dumps(out["summary"], indent=1))
        return 0
    res = ROOT / "results" / "eval" / f"{slug(a.model)}__{a.phase}.json"
    res.parent.mkdir(parents=True, exist_ok=True)
    res.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    runs = ROOT / "runs"
    runs.mkdir(exist_ok=True)
    with open(runs / f"{slug(a.model)}__{a.phase}.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for r in harness.raw:
            f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
    s = out["summary"]
    print(f"{a.model} {a.phase}: {s['passed']}/{s['tasks']} passed, p50 {s['latency_ms_p50']} ms, "
          f"p95 {s['latency_ms_p95']} ms, cache hit rate {s['cache_hit_rate']}, wall {out['wall_seconds']} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
