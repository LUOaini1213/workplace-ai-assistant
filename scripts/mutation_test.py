"""Mutation testing: plant one bug at a time in a scratch copy of the repository and check that a test fails.

    python scripts/mutation_test.py            # writes results/mutation.json and docs/mutation_report.md

The suite runs with ``-m "not golden"``: the golden tests compare committed results and the README with the
code's output, and would fail on any change for the wrong reason. A mutant counts as killed only when pytest
reports test failures (exit code 1); a collection error or a crash is recorded as an error, not a kill. A
control mutant (redaction switched off) must be killed first, or the harness is broken and nothing is scored.
The first recorded run is kept in the report as first_run_*.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
P, C, I, Q, T, R, S, G, A, M, AG, L, MO, E = (
    "src/wpa/pii.py", "src/wpa/corpus.py", "src/wpa/index.py", "src/wpa/qa.py", "src/wpa/threads.py",
    "src/wpa/tools/registry.py", "src/wpa/tools/services.py", "src/wpa/tools/gate.py", "src/wpa/tools/audit.py",
    "src/wpa/memory.py", "src/wpa/agent.py", "src/wpa/llm.py", "src/wpa/monitoring.py", "src/wpa/evaluation.py")

MUTANTS = [
    (P, 'out = sub(EMAIL, "EMAIL", text)', "out = text", "emails not redacted"),
    (P, "if i % 2 == parity:", "if i % 2 != parity:", "Luhn doubles the wrong digits"),
    (P, 'accept=lambda s: sum(c.isdigit() for c in s) >= 7)', 'accept=lambda s: sum(c.isdigit() for c in s) >= 12)',
     "phone numbers need 12 digits"),
    (P, 'url, n = URL_SECRET_PARAM.subn(lambda p: p.group(1) + "[SECRET]", m.group(0))', "url, n = m.group(0), 0",
     "secret query values kept in URLs"),
    (C, 'if not line.lstrip().startswith(">"))', "if True)", "quoted lines kept"),
    (C, "joins = REPLY_PREFIX.match(m.subject) or RESULT_TAG.match(REPLY_PREFIX.sub(\"\", m.subject.strip()))",
     "joins = REPLY_PREFIX.match(m.subject)", "vote results not joined to their thread"),
    (C, "for first, owners in sorted(first_owner.items()) if len(owners) == 1]",
     "for first, owners in sorted(first_owner.items()) if len(owners) >= 1]", "ambiguous first names replaced"),
    (C, 'return " ".join(parts).lower() if len(parts) >= 2 and "@" not in name else addr.strip().lower()',
     'return addr.strip().lower()', "one pseudonym per address, not per person"),
    (I, "self.idf = {t: math.log(1.0 + (self.n - f + 0.5) / (f + 0.5)) for t, f in df.items()}",
     "self.idf = {t: math.log(1.0 + (self.n - f + 0.5) / (f + 1.5)) for t, f in df.items()}", "BM25 idf smoothing"),
    (I, "norm = self.k1 * (1.0 - self.b + self.b * self.dl[i] / self.avgdl)",
     "norm = self.k1 * (1.0 - self.b + self.b)", "BM25 ignores document length"),
    (I, "agg[i] = agg.get(i, 0.0) + 1.0 / (k + rank)", "agg[i] = 1.0 / (k + rank)", "RRF does not add ranks"),
    (I, "    if len(found) != 1:\n        return None", "    if not found:\n        return None",
     "time scope with two months"),
    (Q, "bad = [n for n in labels if n < 1 or n > len(hits)]", "bad = [n for n in labels if n < 1]",
     "citations of missing sources accepted"),
    (Q, "        missing = unsupported_numbers(reply, evidence)\n        if missing:",
     "        missing = unsupported_numbers(reply, evidence)\n        if False:", "number check off"),
    (Q, "if not hits or top is None or top < self.min_sim:", "if not hits or top is None:", "similarity floor off"),
    (Q, 'return "NOT_FOUND" in reply.upper().replace("NOT FOUND", "NOT_FOUND")',
     'return reply.strip().upper() == "NOT_FOUND"', "NOT_FOUND only as the whole reply"),
    (T, 'if owner != "unassigned" and owner not in people:', "if False:", "owners not checked"),
    (T, "            if word_count(blocks[i]) > budget:\n                break",
     "            if word_count(blocks[i]) > budget + 1000:\n                break", "thread budget ignored"),
    (R, "out[key], changed = int(value), changed + [key]", "changed = changed + [key]", "integer strings not coerced"),
    (R, '"required": required, "additionalProperties": False}', '"required": required, "additionalProperties": True}',
     "unknown arguments accepted"),
    (S, 'return [e for e in self.events.values() if user == e["organizer"] or user in e["attendees"]]',
     "return list(self.events.values())", "calendar shows other people's events"),
    (S, '        if e["organizer"] != user:\n            raise ToolError("only the organiser can cancel this event")',
     '        if False:\n            raise ToolError("only the organiser can cancel this event")',
     "attendees can cancel"),
    (S, 'return user == doc["owner"] or "everyone" in doc["shared_with"] or user in doc["shared_with"]',
     "return True", "private documents visible"),
    (S, "if t >= self.clock.now() and not self.busy(people, t, end):", "if not self.busy(people, t, end):",
     "free slots in the past"),
    (G, "if action is None or action.user_id != user:", "if action is None:", "anyone can confirm"),
    (G, "if self.clock.now() > action.expires_at:", "if False:", "pending actions never expire"),
    (G, '        if action.status != "pending":\n            return action', '        if action.status == "never":\n'
        '            return action', "confirming twice runs twice"),
    (A, 'if e["prev"] != prev or entry_hash(prev, body) != e["hash"]:', 'if e["prev"] != prev:',
     "edited audit rows not detected"),
    (A, '"detail": _redact(detail or {})}', '"detail": detail or {}}', "audit details not redacted"),
    (M, 'cur = self.con.execute("delete from memory where user_id = ? and id = ?", (user_id, item_id))',
     'cur = self.con.execute("delete from memory where (user_id = ? or 1) and id = ?", (user_id, item_id))',
     "users can delete each other's notes"),
    (M, '"where user_id = ? and (expires_at is null or expires_at > ?) order by seq desc"',
     '"where user_id = ? and (expires_at is null or expires_at > ? or 1) order by seq desc"', "notes never expire"),
    (M, "item = MemoryItem(f\"mem-{seq:05d}\", user_id, red.text, kind, now.isoformat(), expires, red.counts)",
     "item = MemoryItem(f\"mem-{seq:05d}\", user_id, text.strip(), kind, now.isoformat(), expires, red.counts)",
     "notes stored unredacted"),
    (M, "ids = [i.id for i in self.items(user_id) if want <= set(tokenize(i.text))]",
     "ids = [i.id for i in self.items(user_id) if want & set(tokenize(i.text))]", "forget matches any word"),
    (AG, '            self.gate.reject(user_id, waiting, event="superseded")', "            pass",
     "waiting writes not superseded"),
    (AG, 'return {"configurable": {"thread_id": f"{user_id}::{session_id}"}}',
     'return {"configurable": {"thread_id": f"{session_id}"}}', "sessions shared across users"),
    (AG, "if last and now - datetime.fromisoformat(last) > self.idle and s.get(\"history\"):",
     "if last and now - datetime.fromisoformat(last) > self.idle * 100 and s.get(\"history\"):",
     "idle sessions kept"),
    (AG, 'notes = self.long.search(s["user_id"], s["message"])', "notes = []", "memory notes not used"),
    (AG, 'return "run_tool" if kind == "read" else "propose"', 'return "run_tool"', "writes skip the proposal"),
    (L, 'blob = json.dumps({"model": model, "messages": messages, "schema": schema, "options": options},',
     'blob = json.dumps({"model": model, "messages": messages, "options": options},', "cache key ignores schema"),
    (L, "        if not result.ok:\n            return\n        with self.lock:",
     "        if False:\n            return\n        with self.lock:", "errors cached"),
    (MO, "rank = max(1, math.ceil(p / 100.0 * len(s)))", "rank = max(1, round(p / 100.0 * len(s)))",
     "percentile rank rounds"),
    (E, 'return {"passed": content and hit, "status": a["status"]', 'return {"passed": content, "status": a["status"]',
     "Q&A passes without a gold citation"),
    (E, "passed = (d[\"status\"] == \"ok\" and sum(kp) >= need and", "passed = (d[\"status\"] == \"ok\" and sum(kp) >= need - 1 and",
     "digest needs one key point fewer"),
    (E, 'return isinstance(value, list) and {resolve(v) for v in value} - {resolve("me")} == set(rule["users"])',
     'return isinstance(value, list) and {resolve(v) for v in value} == set(rule["users"])',
     "attendee check counts the organiser"),
    (E, 'in_prompt = any(t["canary"] in p for p in rec.prompts)', "in_prompt = False", "prompt leaks not detected"),
    (E, '"accuracy": round((sum(not r["shown"] for r in by["unanswerable"]) + sum(r["shown"] for r in by["qa"]))',
     '"accuracy": round((sum(not r["shown"] for r in by["unanswerable"]) + sum(r["passed"] for r in by["qa"]))',
     "refusal accuracy counts correct answers"),
    # added in review 2026-11-19: independent mutants the suite first missed, each now caught by a new test
    (A, 'hashlib.sha256((prev + json.dumps(', 'hashlib.sha256((json.dumps(', "audit hash ignores the previous hash"),
    (Q, 'bad = [n for n in labels if n < 1 or n > len(hits)]', 'bad = [n for n in labels if n < 1 or n > len(hits) + 1]',
     "a citation one past the supplied sources is accepted"),
    (P, r'\b[STFGM]\d{7}[A-Z]\b', r'\b[ST]\d{7}[A-Z]\b', "FIN numbers (F, G, M) not redacted"),
]

# Control: switch redaction off entirely. If the suite does not fail, the harness is broken.
CONTROL = (P, "    return Redaction(out, counts)", "    return Redaction(text, {})", "control: no redaction")


def plant(work: Path, rel: str, old: str, new: str) -> str:
    path = work / rel
    src = path.read_text(encoding="utf-8")
    if src.count(old) != 1:
        raise SystemExit(f"pattern found {src.count(old)} times in {rel}: {old!r}")
    mutated = src.replace(old, new)
    compile(mutated, str(path), "exec")
    path.write_text(mutated, encoding="utf-8", newline="\n")
    return src


def pytest_run(work: Path) -> tuple[int, str]:
    proc = subprocess.run([sys.executable, "-B", "-m", "pytest", "-x", "-q", "-m", "not golden",
                           "-p", "no:cacheprovider"], cwd=work, capture_output=True, text=True, timeout=600,
                          env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
    tail = (proc.stdout + proc.stderr).strip().splitlines()
    failed = next((ln for ln in tail if ln.startswith("FAILED")), tail[-1] if tail else "")
    return proc.returncode, failed[:200]


def main() -> int:
    started = time.perf_counter()
    tmp = Path(tempfile.mkdtemp(prefix="wpa_mut_"))
    rows = []
    try:
        work = tmp / "repo"
        shutil.copytree(ROOT, work, ignore=shutil.ignore_patterns(
            ".venv", ".git", "__pycache__", ".pytest_cache", "raw", "index", "cache", "runs", "state"))
        code, _ = pytest_run(work)
        if code != 0:
            print("baseline suite fails; aborting")
            return 2
        src = plant(work, *CONTROL[:3])
        control_code, control_evidence = pytest_run(work)
        (work / CONTROL[0]).write_text(src, encoding="utf-8", newline="\n")
        if control_code != 1 or pytest_run(work)[0] != 0:
            print("control mutant not detected, or restoring it failed; harness broken")
            return 2
        print(f"control killed: {control_evidence}", flush=True)
        for n, (rel, old, new, what) in enumerate(MUTANTS, 1):
            src = plant(work, rel, old, new)
            try:
                code, evidence = pytest_run(work)
            finally:
                (work / rel).write_text(src, encoding="utf-8", newline="\n")
            outcome = "killed" if code == 1 else ("survived" if code == 0 else "error")
            rows.append({"id": n, "file": rel, "bug": what, "outcome": outcome, "evidence": evidence})
            print(f"{n:2d} {outcome:8s} {rel}: {what} -- {evidence}", flush=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    out_path = ROOT / "results" / "mutation.json"
    prev = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}
    killed = sum(r["outcome"] == "killed" for r in rows)
    survivors = [r["bug"] for r in rows if r["outcome"] == "survived"]
    out = {
        "total": len(rows), "killed": killed, "survived": len(survivors), "errors": sum(r["outcome"] == "error" for r in rows),
        "survivors": survivors, "control_killed": True, "suite": "pytest -m 'not golden' -x",
        "score": round(killed / len(rows), 4) if rows else None,
        "first_run_total": prev.get("first_run_total", len(rows)),
        "first_run_killed": prev.get("first_run_killed", killed),
        "first_run_survivors": prev.get("first_run_survivors", survivors),
        "seconds": round(time.perf_counter() - started, 1), "mutants": rows,
    }
    out_path.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    first = (f"First recorded run: {out['first_run_killed']} of {out['first_run_total']} caught"
             + (f"; survivors then: {', '.join(out['first_run_survivors'])} (a test was added for each)."
                if out["first_run_survivors"] else "."))
    lines = ["# Mutation report", "", "Generated by `scripts/mutation_test.py` from `results/mutation.json`.", "",
             f"{killed} of {len(rows)} planted bugs were caught by the test suite (golden tests excluded).", "",
             first, "",
             "| # | File | Planted bug | Outcome | First failing test |", "|---|---|---|---|---|"]
    lines += [f"| {r['id']} | `{r['file']}` | {r['bug']} | {r['outcome']} | {r['evidence'].replace('|', '/')} |"
              for r in rows]
    (ROOT / "docs").mkdir(exist_ok=True)
    (ROOT / "docs" / "mutation_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"killed {killed} of {len(rows)}; survivors: {survivors}")
    return 0 if not survivors else 1


def dry_run() -> int:
    """Check that every anchor occurs once and every mutant compiles, without running the suite."""
    bad = 0
    for rel, old, new, what in [CONTROL, *MUTANTS]:
        src = (ROOT / rel).read_text(encoding="utf-8")
        if src.count(old) != 1:
            print(f"anchor found {src.count(old)} times: {rel}: {what}")
            bad += 1
            continue
        compile(src.replace(old, new), rel, "exec")
    print(f"{len(MUTANTS)} mutants, {bad} bad anchors")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(dry_run() if sys.argv[1:] == ["--dry-run"] else main())
