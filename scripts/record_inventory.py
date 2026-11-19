"""Record the counts the README quotes: provenance labels, tests, corpus size, task set, and model details.

    python scripts/record_inventory.py            # writes results/inventory.json
    python scripts/record_inventory.py --models   # also writes results/models.json (needs the Ollama server)
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
import urllib.request
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = ["qwen3.5:4b", "gemma3:4b", "llama3.2:3b"]


def collected(*args: str) -> int:
    """Number of tests pytest collects (the project's addopts already make the output quiet: one line per file)."""
    out = subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-q", *args], cwd=ROOT,
                         capture_output=True, text=True).stdout
    per_file = re.findall(r"^tests[\\/]\S+\.py: (\d+)$", out, re.M)
    if per_file:
        return sum(int(n) for n in per_file)
    m = re.search(r"(\d+)(?:/\d+)? tests? (?:collected|selected)", out)
    return int(m.group(1)) if m else 0


def settings() -> dict:
    """The defaults the README quotes, read from the code rather than typed."""
    import inspect
    sys.path.insert(0, str(ROOT / "src"))
    from wpa import app, index, llm, memory, qa, threads
    from wpa.agent import Agent
    from wpa.tools.gate import ActionGate

    def d(fn, name):
        return inspect.signature(fn).parameters[name].default
    return {
        "chunk_words": d(index.chunk_message, "max_words"), "chunk_overlap": d(index.chunk_message, "overlap"),
        "bm25_k1": d(index.BM25.__init__, "k1"), "bm25_b": d(index.BM25.__init__, "b"),
        "rrf_k": d(index.Retriever.__init__, "rrf_k"), "qa_k": d(qa.QAPipeline.__init__, "k"),
        "qa_min_sim": app.QA_MIN_SIM, "num_ctx": d(llm.OllamaClient.__init__, "num_ctx"),
        "temperature": d(llm.OllamaClient.__init__, "temperature"), "seed": d(llm.OllamaClient.__init__, "seed"),
        "digest_total_words": d(threads.DigestPipeline.__init__, "max_total_words"),
        "digest_message_words": d(threads.DigestPipeline.__init__, "max_words_per_message"),
        "memory_ttl_days": d(memory.LongTermMemory.__init__, "default_ttl_days"),
        "memory_inject_all_up_to": d(memory.LongTermMemory.__init__, "inject_all_up_to"),
        "session_idle_minutes": d(Agent.__init__, "idle_minutes"),
        "history_budget_tokens": d(Agent.__init__, "history_budget_tokens"),
        "max_agent_steps": d(Agent.__init__, "max_steps"), "max_repairs": d(Agent.__init__, "max_repairs"),
        "pending_ttl_minutes": d(ActionGate.__init__, "ttl_minutes"),
    }


def write(name: str, obj: dict) -> None:
    (ROOT / "results" / name).write_text(json.dumps(obj, indent=1, sort_keys=True) + "\n", encoding="utf-8",
                                         newline="\n")


def inventory() -> dict:
    prov = json.loads((ROOT / "data" / "provenance.json").read_text(encoding="utf-8"))
    manifest = json.loads((ROOT / "data" / "derived" / "corpus_manifest.json").read_text(encoding="utf-8"))
    tasks = json.loads((ROOT / "eval" / "tasks" / "v1" / "MANIFEST.json").read_text(encoding="utf-8"))
    out = {
        "provenance": dict(sorted(Counter(i["label"] for i in prov["inputs"]).items())),
        "provenance_total": len(prov["inputs"]),
        "tests": {"collected": collected(), "golden": collected("-m", "golden")},
        "corpus": {"files": len(manifest["files"]), "months": [f["month"] for f in manifest["files"]],
                   "bytes": sum(f["bytes"] for f in manifest["files"]),
                   "accessed": sorted({f["accessed"] for f in manifest["files"]})},
        "task_set": {k: tasks[k] for k in ("version", "counts", "total", "splits")},
        "settings": settings(),
    }
    meta = ROOT / "data" / "index" / "meta.json"
    if meta.exists():
        m = json.loads(meta.read_text(encoding="utf-8"))
        senders = {json.loads(line)["sender"] for line in
                   (ROOT / "data" / "index" / "messages.jsonl").read_text(encoding="utf-8").splitlines()}
        out["corpus"].update({k: m[k] for k in ("n_messages", "n_chunks", "n_threads", "embedder", "dim")},
                             n_senders=len(senders))
    else:
        previous = ROOT / "results" / "inventory.json"
        if previous.exists():           # keep the corpus figures when the local index is not present
            old = json.loads(previous.read_text(encoding="utf-8"))["corpus"]
            out["corpus"].update({k: v for k, v in old.items() if k not in out["corpus"]})
    return out


def models() -> dict:
    def post(path, payload):
        req = urllib.request.Request("http://127.0.0.1:11434" + path, data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=30) as r:
            return json.loads(r.read().decode())
    with urllib.request.urlopen("http://127.0.0.1:11434/api/tags", timeout=30) as r:
        tags = {m["name"]: m for m in json.loads(r.read().decode())["models"]}
    out = {}
    for name in MODELS:
        info = post("/api/show", {"model": name})
        d = info.get("details", {})
        # Load the model alone at the evaluation's context size and read how much of it sits in GPU memory.
        with urllib.request.urlopen("http://127.0.0.1:11434/api/ps", timeout=30) as r:
            for m in json.loads(r.read().decode()).get("models", []):
                post("/api/generate", {"model": m["name"], "keep_alive": 0})
        post("/api/generate", {"model": name, "prompt": "", "keep_alive": "2m", "options": {"num_ctx": 4096}})
        with urllib.request.urlopen("http://127.0.0.1:11434/api/ps", timeout=30) as r:
            ps = {m["name"]: m for m in json.loads(r.read().decode()).get("models", [])}
        loaded = ps.get(name, {})
        post("/api/generate", {"model": name, "keep_alive": 0})
        out[name] = {"parameter_size": d.get("parameter_size"), "quantization": d.get("quantization_level"),
                     "family": d.get("family"), "capabilities": info.get("capabilities", []),
                     "size_bytes": tags.get(name, {}).get("size"),
                     "digest": tags.get(name, {}).get("digest"),
                     "loaded_bytes": loaded.get("size"), "loaded_vram_bytes": loaded.get("size_vram"),
                     "gpu_share": round(loaded["size_vram"] / loaded["size"], 4) if loaded.get("size") else None,
                     "licence_first_line": next((ln.strip() for ln in info.get("license", "").splitlines()
                                                 if ln.strip()), None)}
    return out


if __name__ == "__main__":
    write("inventory.json", inventory())
    if "--models" in sys.argv[1:]:
        write("models.json", models())
    print((ROOT / "results" / "inventory.json").read_text(encoding="utf-8"))
