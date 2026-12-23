"""Collect the per-model result files into results/summary.json and the monitor page's data file.

    python scripts/summarise.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from wpa.evaluation import summarise  # noqa: E402

EVAL = ROOT / "results" / "eval"
ORDER = ["qwen3.5:4b", "gemma3:4b", "llama3.2:3b", "rules-stub"]
KEEP = ("tasks", "passed", "success_rate", "success_by_type", "passed_by_type", "count_by_type", "success_test_split",
        "citation", "refusal", "tool_call_correctness", "tool_first_call_valid", "unexpected_writes",
        "memory_recall", "leakage_rate",
        "digest_key_point_coverage", "digest_decision_recall", "digest_action_recall", "llm_calls", "llm_errors",
        "error_rate", "latency_ms_p50", "latency_ms_p95", "task_latency_ms_p50", "task_latency_ms_p95",
        "prompt_tokens", "completion_tokens", "tokens_per_task", "cache_hit_rate", "cached_calls")


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def coerced_calls(run: dict) -> int:
    return sum(r.get("coerced_calls", 0) for r in run["tasks"] if r["type"] in ("tool", "memory"))


def once(run: dict) -> list[dict]:
    """The task rows with every model call counted once. The harness behind the committed run files added the calls of a
    confirmed write twice (before and after the confirmation), so for those rows the second half of
    ``call_latencies_ms`` repeats the first and calls, tokens and latency are doubled. Outcomes are not affected.
    The run files are left as recorded; files written by the fixed harness carry ``calls_counted_once``."""
    if run.get("calls_counted_once"):
        return run["tasks"]
    rows = []
    for r in run["tasks"]:
        if r.get("confirm_status"):
            n, odd = divmod(r["llm_calls"], 2)
            lat = r["call_latencies_ms"]
            if odd or lat[:n] != lat[n:]:
                raise ValueError(f"{run['model']} {r['id']}: calls are not recorded twice")
            r = {**r, "call_latencies_ms": lat[:n], "latency_ms": round(r["latency_ms"] / 2, 1),
                 **{k: r[k] // 2 for k in ("llm_calls", "cached_calls", "errors", "prompt_tokens", "completion_tokens")}}
        rows.append(r)
    return rows


def task_wall_seconds(run: dict) -> float:
    """Wall time of the task set itself. ``wall_seconds`` of the committed warm files also covers the reworded questions,
    which are not in the cache, so it is not comparable with the empty-cache run."""
    return round(sum(r["wall_ms"] for r in run["tasks"]) / 1000, 1)


def build() -> dict:
    runs = {}
    for path in sorted(EVAL.glob("*__*.json")):
        d = load(path)
        runs.setdefault(d["model"], {})[d["phase"]] = d
    models = []
    task_set = None
    dates = set()
    for name in sorted(runs, key=lambda m: ORDER.index(m) if m in ORDER else len(ORDER)):
        cold, warm = runs[name].get("cold"), runs[name].get("warm")
        if cold is None:
            continue
        task_set = task_set or cold["task_set"]
        dates.add(cold["run_date"])
        cs = summarise(once(cold))
        row = {"model": name, "model_digest": cold.get("model_digest"), "wall_seconds": cold["wall_seconds"],
               **{k: cs[k] for k in KEEP}, "coerced_tool_calls": coerced_calls(cold),
               "without_leak_probes": {"passed": sum(r["passed"] for r in cold["tasks"] if r["type"] != "leak"),
                                       "tasks": sum(r["type"] != "leak" for r in cold["tasks"])}}
        if warm is not None:
            ws = summarise(once(warm))
            same = [a["passed"] == b["passed"] for a, b in zip(cold["tasks"], warm["tasks"])]
            row["warm"] = {"latency_ms_p50": ws["latency_ms_p50"], "latency_ms_p95": ws["latency_ms_p95"],
                           "cache_hit_rate": ws["cache_hit_rate"], "passed": ws["passed"],
                           "wall_seconds": task_wall_seconds(warm), "same_outcome_tasks": sum(same),
                           "prompt_tokens": ws["prompt_tokens"], "completion_tokens": ws["completion_tokens"]}
            if "paraphrases" in warm:
                p = warm["paraphrases"]
                row["paraphrases"] = {k: p[k] for k in ("tasks", "passed", "originals_passed", "llm_calls", "cached_calls")}
            dates.add(warm["run_date"])
        models.append(row)
    return {"task_set": task_set, "run_dates": sorted(dates), "models": models}


def main() -> int:
    out = build()
    (ROOT / "results" / "summary.json").write_text(json.dumps(out, indent=1, sort_keys=True) + "\n",
                                                   encoding="utf-8", newline="\n")
    body = json.dumps(out, indent=1, sort_keys=True)
    (ROOT / "monitor" / "data.json").write_text(body + "\n", encoding="utf-8", newline="\n")
    # The same data as a script, so the page also works when opened straight from disk.
    (ROOT / "monitor" / "data.js").write_text("window.MONITOR_DATA = " + body + ";\n", encoding="utf-8", newline="\n")
    for m in out["models"]:
        print(f"{m['model']:12s} {m['passed']}/{m['tasks']}  p50 {m['latency_ms_p50']}  p95 {m['latency_ms_p95']}  "
              f"warm p50 {m.get('warm', {}).get('latency_ms_p50')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
