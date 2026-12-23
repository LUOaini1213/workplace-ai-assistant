"""Golden checks on committed files: README numbers against results, the README against its generator, result
files against each other, and repository hygiene. Excluded from mutation runs (they compare files, not logic)."""
import hashlib
import importlib.util
import json
import re
import subprocess
from pathlib import Path

import pytest
import yaml

from wpa.evaluation import summarise

pytestmark = pytest.mark.golden
ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
NUM = re.compile(r"(?<![\w.])\d+(?:\.\d+)?(?![\w]|\.\d)")


def collect_numbers(obj, out: set) -> None:
    if isinstance(obj, bool):
        return
    if isinstance(obj, (int, float)):
        out.add(abs(float(obj)))
    elif isinstance(obj, str):
        out.update(float(x) for x in re.findall(r"\d+(?:\.\d+)?", obj))
    elif isinstance(obj, dict):
        for v in obj.values():
            collect_numbers(v, out)
    elif isinstance(obj, list):
        for v in obj:
            collect_numbers(v, out)


def result_numbers() -> set:
    out: set = set()
    for path in sorted(RES.rglob("*.json")):
        collect_numbers(json.loads(path.read_text(encoding="utf-8")), out)
    return out


def readme_tokens(text: str) -> list[tuple[str, str]]:
    """(number, the two characters after it); code blocks and inline code are commands, not results."""
    text = re.sub(r"```.*?```", " ", text, flags=re.S)
    text = re.sub(r"`[^`\n]*`", " ", text)
    return [(m.group(0), text[m.end():m.end() + 2]) for m in NUM.finditer(text)]


def supported(token: str, after: str, values: set) -> bool:
    d = len(token.split(".")[1]) if "." in token else 0
    want = f"{float(token):.{d}f}"
    scaled = [1.0] + ([100.0] if after.startswith("%") else []) + ([0.001] if after == " s" else [])
    return any(f"{v * k:.{d}f}" == want for v in values for k in scaled)


def script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def render_readme() -> str:
    return script("build_readme").render()


def test_every_readme_number_is_in_the_results():
    tokens = readme_tokens((ROOT / "README.md").read_text(encoding="utf-8"))
    assert len(tokens) > 100
    values = result_numbers()
    assert [t for t, after in tokens if not supported(t, after, values)] == []


def test_the_number_check_can_fail():
    values = {0.4459, 5765.9, 74.0}
    assert supported("44.6", "% ", values) and supported("5.8", " s", values) and supported("74", " t", values)
    assert not supported("44.6", " x", values) and not supported("987654.3", "", values)
    assert readme_tokens("rate 12.5% and `x 99` v1 7 ```\n42\n```") == [("12.5", "% "), ("7", "  ")]


def test_readme_is_generated_and_has_the_required_sections():
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    assert text == render_readme()
    for needle in ("> **Read this first.** This is a personal portfolio project, built with AI assistance",
                   "not affiliated with any organisation", "## Data provenance", "## Limitations",
                   "has not been used in production"):
        assert needle in text


def test_provenance_counts_match_the_table():
    prov = json.loads((ROOT / "data" / "provenance.json").read_text(encoding="utf-8"))
    inv = json.loads((RES / "inventory.json").read_text(encoding="utf-8"))
    assert {i["label"] for i in prov["inputs"]} <= set(prov["labels"])
    counts = {}
    for i in prov["inputs"]:
        counts[i["label"]] = counts.get(i["label"], 0) + 1
    assert counts == inv["provenance"] and len(prov["inputs"]) == inv["provenance_total"]


def test_summaries_recompute_from_the_per_task_rows():
    summary = json.loads((RES / "summary.json").read_text(encoding="utf-8"))
    for path in sorted((RES / "eval").glob("*.json")):
        run = json.loads(path.read_text(encoding="utf-8"))
        assert summarise(run["tasks"]) == run["summary"], path.name
        assert run["task_set"]["tasks"] == len(run["tasks"])
        if run["phase"] == "cold":
            row = next(m for m in summary["models"] if m["model"] == run["model"])
            assert row["passed"] == run["summary"]["passed"]


def test_each_model_call_is_counted_once():
    """A task cannot spend longer in model calls than it took; rows that count a confirmed write twice break this."""
    mod = script("summarise")
    summary = {m["model"]: m for m in json.loads((RES / "summary.json").read_text(encoding="utf-8"))["models"]}
    for path in sorted((RES / "eval").glob("*.json")):
        run = json.loads(path.read_text(encoding="utf-8"))
        rows = mod.once(run)
        for r in rows:
            assert r["latency_ms"] <= r["wall_ms"] + 0.1, (path.name, r["id"])
            assert r["llm_calls"] == len(r["call_latencies_ms"])
        if run["phase"] == "cold":
            assert summary[run["model"]]["llm_calls"] == sum(r["llm_calls"] for r in rows)
            assert run.get("calls_counted_once") or run["model"] == "rules-stub" or any(r["latency_ms"] > r["wall_ms"] for r in run["tasks"])
    row = {"id": "t", "confirm_status": "executed", "llm_calls": 2, "cached_calls": 0, "errors": 0, "latency_ms": 10.0,
           "call_latencies_ms": [5.0, 5.0], "prompt_tokens": 60, "completion_tokens": 8}
    fixed = mod.once({"model": "m", "tasks": [row]})[0]
    assert (fixed["llm_calls"], fixed["latency_ms"], fixed["prompt_tokens"], fixed["completion_tokens"]) == (1, 5.0, 30, 4)
    assert mod.once({"model": "m", "tasks": [row], "calls_counted_once": True}) == [row]


def test_summary_and_monitor_files_are_what_the_run_files_give():
    built = script("summarise").build()
    assert json.loads((RES / "summary.json").read_text(encoding="utf-8")) == built
    assert json.loads((ROOT / "monitor" / "data.json").read_text(encoding="utf-8")) == built
    js = (ROOT / "monitor" / "data.js").read_text(encoding="utf-8")
    assert json.loads(js.removeprefix("window.MONITOR_DATA = ").rstrip().removesuffix(";")) == built


def test_warm_wall_time_leaves_out_the_reworded_questions():
    run = {"wall_seconds": 150.7, "tasks": [{"wall_ms": 1500.0}, {"wall_ms": 700.0}],
           "paraphrases": {"rows": [{"wall_ms": 148500.0}]}}
    assert script("summarise").task_wall_seconds(run) == 2.2


def test_the_quoted_test_counts_are_current():
    inv = json.loads((RES / "inventory.json").read_text(encoding="utf-8"))["tests"]
    count = script("record_inventory").collected
    assert inv == {"collected": count(), "golden": count("-m", "golden")}


def test_committed_results_hold_no_model_text():
    banned = {"answer", "draft", "summary_text", "text", "decisions", "action_items", "question"}
    for path in sorted((RES / "eval").glob("*.json")):
        for row in json.loads(path.read_text(encoding="utf-8"))["tasks"]:
            assert not banned & set(row), (path.name, row["id"], banned & set(row))


def test_task_set_manifest_and_gold():
    task_dir = ROOT / "eval" / "tasks" / "v1"
    body = (task_dir / "tasks.jsonl").read_bytes()
    manifest = json.loads((task_dir / "MANIFEST.json").read_text(encoding="utf-8"))
    assert hashlib.sha256(body).hexdigest() == manifest["tasks_sha256"]
    assert hashlib.sha256((ROOT / "data" / "derived" / "corpus_manifest.json").read_bytes()).hexdigest() == \
        manifest["corpus_manifest_sha256"]
    tasks = [json.loads(line) for line in body.decode("utf-8").splitlines()]
    assert len(tasks) == manifest["total"] and len({t["id"] for t in tasks}) == len(tasks)
    assert all(t["gold_messages"] for t in tasks if t["type"] == "qa")
    assert all(t["check_matches"] == 0 for t in tasks if t["type"] == "unanswerable")
    assert "AI coding assistant" in manifest["labeller"]


def test_thread_index_covers_the_task_set():
    idx = json.loads((ROOT / "data" / "derived" / "thread_index.json").read_text(encoding="utf-8"))
    inv = json.loads((RES / "inventory.json").read_text(encoding="utf-8"))
    threads = {t["thread"]: set(t["messages"]) for t in idx["threads"]}
    assert (idx["n_messages"], idx["n_threads"]) == (inv["corpus"]["n_messages"], inv["corpus"]["n_threads"])
    all_ids = set().union(*threads.values())
    tasks = [json.loads(line) for line in
             (ROOT / "eval" / "tasks" / "v1" / "tasks.jsonl").read_text(encoding="utf-8").splitlines()]
    for t in tasks:
        if t["type"] == "digest":
            assert t["n_messages"] == len(threads[t["thread"]])
            assert all(set(g["evidence"]) <= threads[t["thread"]] for g in t["decisions"] + t["action_items"])
        if t["type"] == "qa":
            assert set(t["gold_messages"]) <= all_ids


def test_mutation_report_is_complete():
    mut = json.loads((RES / "mutation.json").read_text(encoding="utf-8"))
    assert mut["total"] >= 25 and mut["killed"] == mut["total"] and mut["control_killed"]
    assert (ROOT / "docs" / "mutation_report.md").read_text(encoding="utf-8").count("| killed |") == mut["killed"]


def test_data_sources_record_url_date_and_terms():
    text = (ROOT / "DATA_SOURCES.md").read_text(encoding="utf-8")
    manifest = json.loads((ROOT / "data" / "derived" / "corpus_manifest.json").read_text(encoding="utf-8"))
    assert "https://lists.apache.org/api/mbox.lua?list=dev&domain=airflow.apache.org" in text
    assert all(f["accessed"] in text for f in manifest["files"])
    assert "https://www.apache.org/foundation/public-archives.html" in text


def tracked_files() -> list[Path]:
    try:
        out = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.split()
    except (OSError, subprocess.CalledProcessError):
        out = []
    files = [ROOT / f for f in out]
    return files or [p for p in ROOT.rglob("*") if p.is_file() and not ({".venv", ".git", "data", "runs", "cache"}
                                                                          & set(p.relative_to(ROOT).parts))]


def test_hygiene():
    pattern = re.compile(r"[A-Za-z]:[\\/]+U[s]ers|/U[s]ers/|/home/[a-z]")       # [s]: never matches itself
    for path in tracked_files():
        if path.exists() and path.suffix in {".py", ".md", ".json", ".jsonl", ".yml", ".txt", ".toml", ".html"}:
            assert not pattern.search(path.read_text(encoding="utf-8")), path.name
    assert (ROOT / "LICENSE").read_text(encoding="utf-8").startswith("MIT License")
    assert "Copyright (c) 2026 Wenjie Luo (LUOaini1213)" in (ROOT / "LICENSE").read_text(encoding="utf-8")
    assert "* text=auto eol=lf" in (ROOT / ".gitattributes").read_text(encoding="utf-8")
    lines = [ln for ln in (ROOT / "requirements.txt").read_text(encoding="utf-8").split() if ln]
    assert lines and all("==" in ln for ln in lines)
    gitignore = (ROOT / ".gitignore").read_text(encoding="utf-8")
    assert all(p in gitignore for p in ("data/raw/", "data/index/", "runs/", "cache/", ".venv/"))


def test_ci_runs_the_offline_suite_without_a_model_server():
    wf = yaml.safe_load((ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8"))
    runs = " ".join(step.get("run", "") for job in wf["jobs"].values() for step in job["steps"])
    assert "python -m pytest" in runs and "mutation_test.py" in runs and "docker build" in runs
    assert "ollama" not in json.dumps(wf).lower()
