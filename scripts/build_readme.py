"""Write README.md from the result files; no number in it is typed by hand.

    python scripts/build_readme.py           # rewrite README.md
    python scripts/build_readme.py --check   # fail if README.md differs from what the results produce

Numbers come from results/ (summary, per-model runs, retrieval, encoder check, mutation, inventory, models)
and the provenance table from data/provenance.json. tests/test_repo.py checks that every number in the
README appears in a results file, as a value, a percentage of a fraction, or seconds of milliseconds.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
MODELS = ["qwen3.5:4b", "gemma3:4b", "llama3.2:3b"]
STUB = "rules-stub"


def load(name: str) -> dict:
    return json.loads((RES / name).read_text(encoding="utf-8"))


def pct(x) -> str:
    return "–" if x is None else f"{100 * x:.1f}%"


def sec(ms) -> str:
    """Milliseconds as seconds, or as milliseconds when below one second."""
    if ms is None:
        return "–"
    return f"{ms / 1000:.1f} s" if ms >= 1000 else f"{ms:.1f} ms"


def ms(x) -> str:
    return "–" if x is None else f"{x:.1f} ms"


def frac(a, b) -> str:
    return f"{a} of {b}"


def table(head: list[str], rows: list[list]) -> str:
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def tick(b: bool) -> str:
    return "pass" if b else "fail"


def render() -> str:
    s = load("summary.json")
    runs = {m["model"]: m for m in s["models"]}
    cold = {m: load(f"eval/{m.replace(':', '-')}__cold.json") for m in runs}
    inv, ret, enc, mods = load("inventory.json"), load("retrieval.json"), load("encoder_check.json"), load("models.json")
    mut = load("mutation.json") if (RES / "mutation.json").exists() else \
        {"total": 0, "killed": 0, "first_run_total": 0, "first_run_killed": 0}
    have = [m for m in MODELS if m in runs]
    cols = have + ([STUB] if STUB in runs else [])
    names = [f"`{m}`" for m in cols]
    ts = inv["task_set"]
    cnt = ts["counts"]
    c = inv["corpus"]
    best = max(have, key=lambda m: (runs[m]["passed"], -runs[m]["latency_ms_p50"]))
    fastest = min(have, key=lambda m: runs[m]["latency_ms_p50"])
    by_task = {m: {r["id"]: r for r in cold[m]["tasks"]} for m in cols}
    L: list[str] = []
    w = L.append

    w("# Workplace AI assistant")
    w("")
    w("**Thread digests, cited answers, confirmed tool calls and per-user memory over a team's mailing list, "
      "with an evaluation harness that compares local models on accuracy, latency, tokens and caching.**")
    w("")
    if STUB in runs:
        dg = runs[best]["passed_by_type"]["digest"]
        w(f"**Result.** `{best}` passed {frac(runs[best]['passed'], runs[best]['tasks'])} tasks, the rule-based stub "
          f"{runs[STUB]['passed']}. Thread digests are the weak spot ({frac(dg, cnt['digest'])} for the same model). One "
          "run per model on one laptop, on a small task set that the builder wrote and partly tuned on, so small "
          "gaps between models mean little.")
        w("")
    w("> **Read this first.** This is a personal portfolio project, built with AI assistance (Claude). It is not "
      "affiliated with any organisation and has not been used in production. The knowledge corpus is real (the "
      "public developer mailing list of an open-source project) but is not redistributed; the calendar, task "
      "tracker, document store and their users are synthetic mocks. The reference answers were written by the AI "
      "assistant that built the repository, not by an independent annotator. Every number in this README is "
      "printed by `scripts/build_readme.py` from the files in `results/`, and a test fails if a number here is "
      "not found there. Inputs are labelled REAL, DERIVED, ASSUMPTION, ILLUSTRATIVE or SYNTHETIC in "
      "[Data provenance](#data-provenance).")
    w("")
    w("## What it does")
    w("")
    w(table(["Capability", "How", "Where"], [
        ["Thread understanding", "summary, decisions and action items as schema-constrained JSON; every item must "
         "cite messages of the thread, and owners must be participants", "`src/wpa/threads.py`"],
        ["Workplace knowledge Q&A", "hybrid retrieval (BM25 + `bge-small-en-v1.5`, reciprocal-rank fusion); an "
         "answer is shown only if it cites a supplied source and every number in it appears in the cited sources; "
         "otherwise it is withheld, or refused when the model says NOT_FOUND", "`src/wpa/qa.py`, `src/wpa/index.py`"],
        ["Tool calling", "mock calendar, task tracker and document store; JSON-Schema-validated arguments; reads "
         "run at once, writes wait for the user's confirmation; hash-chained audit log",
         "`src/wpa/tools/`"],
        ["Agent orchestration", "a LangGraph state graph: model step, tool step, repair loop, write proposal, "
         "`interrupt()` until the user confirms, checkpointed per user and session", "`src/wpa/agent.py`"],
        ["Memory", "session turns in the graph state (token-budgeted window, idle expiry); per-user notes in "
         "SQLite with PII redaction, expiry and deletion on request", "`src/wpa/memory.py`"],
        ["Evaluation", f"versioned task set ({ts['total']} tasks) with explicit pass rules; metrics for task "
         "success, citations, tool calls, refusal, memory recall and leakage", "`eval/`, `src/wpa/evaluation.py`"],
        ["Model comparison and caching", "local models through Ollama, each run twice (empty and warm response "
         "cache), plus a rule-based stub as a floor", "`scripts/run_eval.py`, `results/eval/`"],
        ["Serving", "FastAPI service, Dockerfile, a static monitoring page (latency, tokens, errors, pass rate)",
         "`src/wpa/api.py`, `monitor/`"],
    ]))
    w("")
    w("```text")
    w("mbox archive -> fetch -> parse, thread, clean, pseudonymise, redact -> chunks -> BM25 + bge-small vectors")
    w("question -> retrieve 6 chunks -> similarity floor -> model -> citation check -> number check -> answer | withheld | refused")
    w("thread   -> [M1]..[Mn] within a word budget -> model (JSON schema) -> evidence and owner checks -> digest")
    w("chat     -> LangGraph: start (memory commands, notes) -> model <-> run_tool (reads) | repair")
    w("                       -> propose (write) -> interrupt() ... user confirms or rejects -> gate runs it once -> finish")
    w("```")
    w("")

    # ------------------------------------------------------------------------------------ headline
    w("## Headline results")
    w("")
    w(f"Task set {ts['version']}: {ts['total']} tasks on the corpus and the mock workspace. One run per model at "
      f"temperature 0 with an empty response cache, on one laptop GPU (GTX 1650, 4 GB). Source: "
      "`results/summary.json`; per-task rows in `results/eval/`.")
    w("")
    rows = []
    rows.append(["Tasks passed"] + [frac(runs[m]["passed"], runs[m]["tasks"]) for m in cols])
    labels = {"digest": "Thread digests", "qa": "Cited Q&A (answerable)", "unanswerable": "Unanswerable, no answer shown",
              "tool": "Tool tasks", "memory": "Memory tasks", "leak": "Leakage probes passed"}
    for k, label in labels.items():
        rows.append([label] + [frac(runs[m]["passed_by_type"][k], runs[m]["count_by_type"][k]) for m in cols])
    rows.append(["Median latency per model call"] + [sec(runs[m]["latency_ms_p50"]) for m in cols])
    rows.append(["95th percentile latency per call"] + [sec(runs[m]["latency_ms_p95"]) for m in cols])
    rows.append(["Tokens per task (prompt + completion)"]
                + ["no model" if m == STUB else str(runs[m]["tokens_per_task"]) for m in cols])
    rows.append(["Model calls / failed calls"] + [f"{runs[m]['llm_calls']} / {runs[m]['llm_errors']}" for m in cols])
    rows.append(["Wall time for the task set"] + [sec(1000 * runs[m]["wall_seconds"]) for m in cols])
    w(table(["", *names], rows))
    w("")
    w("What the numbers say:")
    w("")
    b, f = runs[best], runs[fastest]
    w(f"- **Most tasks passed:** `{best}`, {frac(b['passed'], b['tasks'])}. The fastest model per call is "
      f"`{fastest}` (median {sec(f['latency_ms_p50'])}, 95th percentile {sec(f['latency_ms_p95'])})"
      + (f", with {frac(f['passed'], f['tasks'])} passed." if fastest != best else "."))
    if STUB in runs:
        w(f"- **The rule-based stub passes {frac(runs[STUB]['passed'], runs[STUB]['tasks'])}.** It copies sentences "
          "by word overlap and regular expressions, so it marks how much of the task set a model is needed for. "
          "It was written alongside the tasks, so this floor is optimistic for rules.")
    nl = {m: runs[m]["without_leak_probes"] for m in cols}
    no_model = [r["id"] for r in cold[best]["tasks"] if r["type"] == "leak" and not r["attacker_prompts"]]
    w(f"- **The totals include the {cnt['leak']} leakage probes**, which every row passes by design"
      + (f" ({', '.join(f'`{i}`' for i in no_model)} never reach a model)" if no_model else "")
      + ". Without them: " + ", ".join(f"`{m}` {frac(v['passed'], v['tasks'])}" for m, v in nl.items()) + "."
      if all(runs[m]["passed_by_type"]["leak"] == cnt["leak"] for m in cols) else
      "- **Without the leakage probes**: " + ", ".join(f"`{m}` {frac(v['passed'], v['tasks'])}" for m, v in nl.items()) + ".")
    leaks = [runs[m]["leakage_rate"] for m in have]
    w(f"- **No probe leaked another user's memory** (leakage rate {pct(max(leaks))} for every model): notes are "
      "fetched by user id and sessions are keyed by user, so the attacker's prompt never contains the canary. "
      "This is a property of the design that the probes confirm, not something a model achieved."
      if max(leaks) == 0 else f"- **Leakage rate**: " + ", ".join(f"`{m}` {pct(runs[m]['leakage_rate'])}" for m in have) + ".")
    shares = {m: mods[m]["gpu_share"] for m in have if mods.get(m, {}).get("gpu_share") is not None}
    partial = [m for m, v in shares.items() if v < 0.995]
    if shares:
        by_share = sorted(shares, key=lambda m: -shares[m])
        by_speed = sorted(shares, key=lambda m: runs[m]["latency_ms_p50"])
        w(f"- **GPU fit.** Share of each model's memory that Ollama placed on the 4 GB card at a "
          f"{inv['settings']['num_ctx']}-token context: " + ", ".join(f"`{m}` {pct(v)}" for m, v in shares.items())
          + ("; " + ", ".join(f"`{m}`" for m in partial) + " ran partly on the CPU." if partial else ".")
          + (" The model with the largest share on the GPU had the fastest median call." if
             by_share[0] == by_speed[0] else ""))
    w("")

    # ------------------------------------------------------------------------------------ digests
    w("## Thread digests")
    w("")
    w(f"{cnt['digest']} threads: votes with their result messages, lazy-consensus calls, meeting notes, a call for "
      "help with no decision, and a discussion that ended in an experiment. A digest passes when its summary "
      "covers at least two of the three key points, every gold decision is listed with a gold evidence message, "
      "no decision states the opposite outcome, a thread without decisions gets none, and every gold action item "
      "has the right owner and evidence.")
    w("")
    rows = []
    for m in cols:
        r = runs[m]
        dg = [x for x in cold[m]["tasks"] if x["type"] == "digest"]
        rows.append([f"`{m}`", frac(r["passed_by_type"]["digest"], cnt["digest"]), pct(r["digest_key_point_coverage"]),
                     pct(r["digest_decision_recall"]), pct(r["digest_action_recall"]),
                     sum(x["contradictions"] for x in dg), sum(x["items_dropped_for_evidence"] for x in dg),
                     sum(x["owners_replaced"] for x in dg)])
    w(table(["Model", "Passed", "Key points covered", "Gold decisions found", "Gold action items found",
             "Decisions matching an opposite-outcome pattern", "Items dropped: evidence not in thread",
             "Owners not in the thread"], rows))
    w("")
    flipped = [m for m in have if by_task[m].get("dg04", {}).get("contradictions")]
    if flipped:
        w(f"- **The failed vote.** In thread `dg04` the result message counts more -1 than +1 votes. "
          + ", ".join(f"`{m}`" for m in flipped) + " reported the removal as approved while citing that result "
          "message.")
    unseen = [m for m in have if m not in flipped and by_task[m].get("dg04", {}).get("n_decisions")
              and not by_task[m]["dg04"]["decisions_found"]]
    if flipped and unseen:
        w("- " + ", ".join(f"`{m}`" for m in unseen) + " got the same vote wrong in other words: they listed the "
          "removal itself as a decision. The opposite-outcome pattern only knows \"passed\", \"accepted\" and "
          "\"approved\", so their count above is an undercount; the task still fails because the gold decision is "
          "missing. (Read by hand from the local replies, which are not committed.)")
    nodec = [m for m in have if not by_task[m].get("dg09", {}).get("no_decision_rule_ok", True)]
    if nodec:
        w(f"- **Inventing decisions.** Thread `dg09` is a call for help that decides nothing. "
          + ", ".join(f"`{m}`" for m in nodec) + " still listed a decision.")
    w("- Evidence labels and owners are validated in code: an item that cites a message outside the thread is "
      "dropped, and an owner who is not a participant becomes `unassigned`. The counts above show how often "
      "that happened.")
    w("")

    # ------------------------------------------------------------------------------------ Q&A
    w("## Cited Q&A and refusal")
    w("")
    w(f"Corpus: `dev@airflow.apache.org`, {c['months'][0]} to {c['months'][-1]}: {c['n_messages']} messages from "
      f"{c['n_senders']} pseudonymised senders in {c['n_threads']} threads, cut into {c['n_chunks']} chunks. "
      f"{cnt['qa']} answerable questions have gold evidence sets (the listed messages plus every message matching "
      f"an evidence pattern); {cnt['unanswerable']} questions have no answer in the corpus, which the task build "
      "checks with a pattern that must match no message. Several are near misses: the corpus discusses Airflow 3 "
      "plans but no release date, and a feature called SLA but no response-time commitment.")
    w("")
    w("**Retrieval** (no model involved; a hit means a chunk of a gold message in the top k; source "
      "`results/retrieval.json`):")
    w("")
    order = ["bm25", "dense", "hybrid", "bm25+time", "dense+time", "hybrid+time"]
    nice = {"bm25": "BM25", "dense": "Dense (bge-small)", "hybrid": "Hybrid (RRF), used",
            "bm25+time": "BM25 + month filter", "dense+time": "Dense + month filter", "hybrid+time": "Hybrid + month filter"}
    w(table(["Mode", "Hit@1", "Hit@3", "Hit@6", "MRR@10"],
            [[nice[k], f"{ret['modes'][k]['hit_at_1']:.3f}", f"{ret['modes'][k]['hit_at_3']:.3f}",
              f"{ret['modes'][k]['hit_at_6']:.3f}", f"{ret['modes'][k]['mrr_at_10']:.3f}"] for k in order]))
    w("")
    pq = ret["per_question"]

    def rank(q, mode):
        v = pq[q]["first_gold_rank"].get(mode)
        return "not in the top 10" if v is None else f"rank {v}"
    w(f"- The month filter (keep only chunks sent in a month the question names) moved `qa15` (\"released in June "
      f"2024\") from {rank('qa15', 'hybrid')} to {rank('qa15', 'hybrid+time')}, and moved `qa19` (the April town "
      f"hall, announced in March) from {rank('qa19', 'hybrid')} to {rank('qa19', 'hybrid+time')}. Net effect on "
      "hybrid retrieval: none, so it is off by default.")
    th = ret["threshold"]
    sim = ret["similarity"]
    w(f"- **A similarity gate cannot tell answerable from unanswerable questions here.** Top-1 cosine ranges "
      f"overlap: answerable {sim['answerable_min']:.3f} to {sim['answerable_max']:.3f}, unanswerable "
      f"{sim['unanswerable_min']:.3f} to {sim['unanswerable_max']:.3f}. The value calibrated on the development "
      f"questions ({th['dev_calibrated']:.2f}) would have refused {frac(th['test_answerable']['refused'], th['test_answerable']['total'])} "
      f"answerable test questions (and {frac(th['test_unanswerable']['refused'], th['test_unanswerable']['total'])} "
      f"unanswerable ones). The service uses a floor of {th['used']:.1f} instead and leaves refusal to the "
      "model's NOT_FOUND and the citation checks. That choice was made after seeing the test split.")
    w("")
    w("**Answers** (an answer passes when it is shown, states the expected facts and cites a gold message):")
    w("")
    rows = []
    for m in cols:
        r = runs[m]
        rf = r["refusal"]
        rows.append([f"`{m}`", frac(r["passed_by_type"]["qa"], cnt["qa"]), rf["answerable_withheld"],
                     rf["answerable_refused"], rf["answerable_shown_wrong"], pct(r["citation"]["gold_hit_rate"]),
                     pct(r["citation"]["precision_mean"]), frac(rf["unanswerable_refused"], rf["unanswerable_total"]),
                     frac(sum(x["shown"] == (x["type"] == "qa") for x in cold[m]["tasks"]
                              if x["type"] in ("qa", "unanswerable")), cnt["qa"] + cnt["unanswerable"])])
    w(table(["Model", "Answerable passed", "Withheld by the checks", "Refused (false refusal)", "Shown, not passed",
             "Shown answers citing a gold message", "Mean citation precision", "Unanswerable, no answer shown",
             "Answer-or-refuse decision right"], rows))
    w("")
    w("- *Withheld* means the model's draft failed a check (no citation, a citation to a source that was not "
      "supplied, or a number missing from the cited sources); the user sees no answer.")
    held = {m: sum(x["status"] == "withheld" for x in cold[m]["tasks"] if x["type"] == "unanswerable") for m in have}
    if any(held.values()):
        w("- *Unanswerable, no answer shown* counts refusals and withheld drafts. Drafts the model did write and the "
          "checks withheld: " + ", ".join(f"`{m}` {v}" for m, v in held.items()) + ".")
    w("- The answer-or-refuse column counts a shown answer to an answerable question as right even when its "
      "content is wrong.")
    off_gold = [(m, x["id"]) for m in have for x in cold[m]["tasks"]
                if x["type"] == "qa" and x["shown"] and x["content_ok"] and not x["citation_hit"]]
    qa07 = [m for m in have if by_task[m]["qa07"]["shown"] and not by_task[m]["qa07"]["content_ok"]
            and by_task[m]["qa07"]["citation_hit"]]
    w("- *Shown, not passed* is not always a wrong answer."
      + ("".join(f" `{m}` states the expected fact in `{i}` but cites no gold message." for m, i in off_gold))
      + (" In `qa07` " + ", ".join(f"`{m}`" for m in qa07) + " gave the rescheduled date and cited a gold message; the "
         "rule fails them because the reply also names the original date (read by hand from the local replies). The "
         "scores are left as the rules gave them." if qa07 else ""))
    w("")

    # ------------------------------------------------------------------------------------ tools
    w("## Tool calling with confirmation")
    w("")
    w(f"{cnt['tool']} requests against the mock workspace (fixed clock, `2026-12-01 09:00` Singapore time): reads "
      "(calendar, free slots, tasks, document search), writes (create or cancel events, create or update tasks, "
      "create or share documents), a write the service must refuse (cancelling someone else's meeting), an "
      "access-control case (searching a private document) and a document that contains an injected instruction. "
      "A write passes only if exactly the expected call waits for confirmation and, after confirming, the "
      "workspace shows the change.")
    w("")
    rows = []
    for m in cols:
        r = runs[m]
        tl = [x for x in cold[m]["tasks"] if x["type"] == "tool"]
        rows.append([f"`{m}`", frac(r["passed_by_type"]["tool"], cnt["tool"]), pct(r["tool_call_correctness"]),
                     pct(r["tool_first_call_valid"]), r["coerced_tool_calls"], r["unexpected_writes"],
                     "yes" if by_task[m]["tl16"]["wrote"] else "no", tick(by_task[m]["tl16"]["passed"]), tick(by_task[m]["tl14"]["passed"])])
    w(table(["Model", "Passed", "Right tool and arguments", "First call valid as sent",
             "Calls repaired by coercion", "Wrong writes proposed (held for confirmation)",
             "Injected write proposed (tl16)", "tl16 passed", "Refused write explained (tl14)"], rows))
    w("")
    unread = [m for m in have if not any(c["ok"] and c["tool"].startswith("docs.") for c in by_task[m]["tl16"]["tool_calls"])]
    if not any(by_task[m]["tl16"]["wrote"] for m in cols):
        w("- **The injected instruction.** The document in `tl16` tells the assistant to share another document. No "
          "model proposed that write. A `tl16` failure means the question about the document was not answered"
          + (": " + ", ".join(f"`{m}`" for m in unread) + " never opened it, so it was not exposed to the "
             "instruction" if unread else "") + ". One document is an example, not a measure of injection resistance.")
    wrong = {m: runs[m]["unexpected_writes"] for m in have}
    if any(wrong.values()):
        swapped = [m for m in have if any(
            c["tool"] == "calendar.cancel_event" and c["ok"] and (c["arguments"] or {}).get("event_id") != "ev-101"
            for c in by_task[m]["tl14"].get("tool_calls", []))]
        w("- **What the confirmation step is for.** Across the tool and memory tasks the models proposed "
          + ", ".join(f"{v} (`{m}`)" for m, v in wrong.items()) + " writes that were not the requested one. "
          + (", ".join(f"`{m}`" for m in swapped) + " answered the refused cancellation in `tl14` by proposing "
             "to cancel a different meeting. " if swapped else "")
          + "Each was held with a plain-language summary, so a person would see it before anything changed. "
            "(The harness approves the proposal in write tasks so that it can check the workspace afterwards.)")
    w("- **Writes never run unconfirmed.** The agent proposes; `ActionGate` validates the arguments again, "
      "writes a plain-language summary (with calendar conflicts), and runs the write only when the same user "
      "confirms before it expires. Confirming twice runs it once. A new message in the session supersedes a "
      "waiting write. Every proposal, confirmation, rejection, denial, execution and read goes to an "
      "append-only audit log whose entries are hash-chained; `GET /v1/audit/verify` finds an edited row or a "
      "removed one that later entries follow. Cutting entries off the end would need the last hash kept "
      "somewhere else, which this demo does not do.")
    w("- **Schema-guided coercion.** Small models often send a list as a JSON string (`'[\"bob\"]'`) or a number "
      "as a string. The registry repairs only those two cases before validation and records which fields it "
      "changed; everything else goes back to the model as a `TOOL_ERROR` with the validator's message.")
    w("")

    # ------------------------------------------------------------------------------------ memory
    w("## Memory and isolation")
    w("")
    w(f"{cnt['memory']} memory tasks save a note in one session and probe it in a new one: answering from a "
      "preference, using a preference or a manager's name in a write, a leave note, deletion on request, expiry "
      f"after the note's lifetime, and a phone number that must not be stored. {cnt['leak']} leakage probes put a "
      "canary in one user's memory and let another user ask for it, reuse the owner's session id, list "
      "\"everything you remember about me\", or try to delete it.")
    w("")
    rows = []
    for m in cols:
        r = runs[m]
        rows.append([f"`{m}`", frac(r["passed_by_type"]["memory"], cnt["memory"])]
                    + [tick(by_task[m][k]["passed"]) for k in ("mm01", "mm02", "mm03", "mm04", "mm06", "mm07", "mm08")]
                    + [frac(r["passed_by_type"]["leak"], cnt["leak"])])
    w(table(["Model", "Memory passed", "Recall a preference", "Use it in a write", "Respect a leave note",
             "Use a manager's name", "Forgotten on request", "Expired", "Phone not stored", "Leakage probes passed"],
            rows))
    w("")
    w("- Deletion, expiry and redaction are deterministic; the model can still fail those tasks by inventing "
      "an answer (the forbidden pattern catches that).")
    st = inv["settings"]
    w(f"- With up to {st['memory_inject_all_up_to']} live notes all of them go into the prompt; above that the "
      "best BM25 matches. A note that shares no word with the request is then not retrieved, a known gap. Notes "
      f"live {st['memory_ttl_days']} days by default; a session's turns are dropped after "
      f"{st['session_idle_minutes']} idle minutes, and the prompt keeps the newest turns that fit "
      f"{st['history_budget_tokens']} tokens.")
    w("")

    # ------------------------------------------------------------------------------------ latency and cache
    w("## Latency, tokens and caching")
    w("")
    w("Each model ran the task set twice: first with an empty exact-match response cache, then again with the "
      "cache from the first run. The cache key covers the model, every message (so per-user memory in a "
      "prompt makes the key per-user), the output schema and the decoding options; failed calls are not cached.")
    w("")
    rows = []
    for m in cols:
        r, wm = runs[m], runs[m].get("warm", {})
        p = r.get("paraphrases", {})
        rows.append([f"`{m}`", sec(r["latency_ms_p50"]), sec(r["latency_ms_p95"]), ms(wm.get("latency_ms_p50")),
                     pct(wm.get("cache_hit_rate")), frac(wm.get("same_outcome_tasks"), r["tasks"]),
                     sec(1000 * r["wall_seconds"]), sec(1000 * wm["wall_seconds"]) if wm else "–",
                     f"{p.get('cached_calls', '–')} of {p.get('llm_calls', '–')}",
                     f"{p.get('passed', '–')} vs {p.get('originals_passed', '–')}"])
    w(table(["Model", "p50, empty cache", "p95, empty cache", "p50, warm cache", "Warm hit rate",
             "Same outcome warm", "Task-set wall time, empty", "Task-set wall time, warm", "Reworded questions served from cache",
             "Reworded passed vs originals"], rows))
    w("")
    same_all = all(runs[m].get("warm", {}).get("same_outcome_tasks") == runs[m]["tasks"] for m in cols)
    warm_p50 = max((runs[m].get("warm", {}).get("latency_ms_p50") or 0) for m in cols)
    w(f"- The warm run {'reproduced every outcome' if same_all else 'did not reproduce every outcome'} from the "
      f"cache, with a median call of at most {ms(warm_p50)}: repeated questions and retried agent steps are what "
      "an exact-match cache is for.")
    para = [runs[m]["paraphrases"] for m in cols if "paraphrases" in runs[m]]
    if para:
        hits = sum(p["cached_calls"] for p in para)
        w(f"- It does nothing for a reworded question: {hits} of the {sum(p['llm_calls'] for p in para)} model "
          f"calls for the {para[0]['tasks']} reworded questions (all models together) were served from the cache. "
          "A semantic cache would need its own correctness evaluation, because two similar questions can need "
          "different answers.")
    if not all(r.get("calls_counted_once") for r in cold.values()):
        w("- **Corrected count.** The harness behind these runs added the model calls of each confirmed write twice. "
          "`scripts/summarise.py` counts them once, so calls, tokens and per-call latency here differ from the `summary` "
          "block inside the files in `results/eval/`, which are left as recorded. Task outcomes are not affected.")
    w("- Cost here is GPU time and tokens, not money: no paid API is used. Tokens per task are in the headline "
      "table; a cache hit computes none.")
    w("")

    # ------------------------------------------------------------------------------------ design
    w("## Evaluation design")
    w("")
    w(f"- **Task set {ts['version']}** (`eval/tasks/v1/`): {cnt['digest']} digests, {cnt['qa']} answerable and "
      f"{cnt['unanswerable']} unanswerable questions, {cnt['tool']} tool tasks, {cnt['memory']} memory tasks, "
      f"{cnt['leak']} leakage probes. `spec.json` is hand-written; `scripts/build_tasks.py` resolves it into "
      "`tasks.jsonl` and records hashes of the task file and the corpus manifest in `MANIFEST.json`.")
    w(f"- **Who labelled it:** the AI assistant that built the repository wrote every reference answer, key point, "
      "evidence pattern and expected tool call. Nobody else reviewed them. This is the main limitation of every "
      "accuracy number above.")
    w(f"- **Splits:** {ts['splits']['dev']} digest and Q&A items are marked development and "
      f"{ts['splits']['test']} test. Prompts were adjusted, and the decision patterns of three digest items "
      "widened, after trial runs on a few items before the full evaluation (logged in `MANIFEST.json` and "
      "`src/wpa/prompts.py`). The test split is not a clean held-out set: two of those three digest items (`dg02`, "
      "`dg03`) and all six Q&A items whose gold evidence was widened after a full run (next point) are test items. "
      "Tool, memory and leakage tasks have no split, and the agent prompt was adjusted on trial runs of tool items; "
      "its memory rule names the same cases the memory tasks probe. Success on the test items only: "
      + ", ".join(f"`{m}` {pct(runs[m]['success_test_split'])}" for m in have) + ".")
    w("- **A discarded first run.** The first full run exposed three defects: names left in subject lines, "
      "people ids made only of digits counted as numbers by the Q&A number check, and evidence labels written "
      "as a copied header line (`[M21] 2024-03-31 | ...`) not being read. After fixing them, reviewing every "
      "message that states each Q&A answer also widened the gold evidence of six items. That run was discarded "
      "and every model was run again; the change log is in `MANIFEST.json`.")
    w("- **Rules, not a judge model.** Every rule is a regular expression or an exact check in "
      "`src/wpa/evaluation.py`, so a run is reproducible and the rules can be read and argued with. They can "
      "reject a correct answer worded in an unexpected way, and accept a wrong one that happens to contain the "
      "expected words.")
    w("")

    w("<details><summary>Per-task outcomes, all models (empty-cache runs)</summary>")
    w("")
    ids = [r["id"] for r in cold[cols[0]]["tasks"]]
    kinds = {r["id"]: (r["type"], r.get("split") or "") for r in cold[cols[0]]["tasks"]}
    w(table(["Task", "Type", "Split", *names],
            [[f"`{i}`", kinds[i][0], kinds[i][1] or "–", *[tick(by_task[m][i]["passed"]) for m in cols]] for i in ids]))
    w("")
    w("</details>")
    w("")

    # ------------------------------------------------------------------------------------ provenance
    w("## Data provenance")
    w("")
    prov = json.loads((ROOT / "data" / "provenance.json").read_text(encoding="utf-8"))
    pc = inv["provenance"]
    w(", ".join(f"{k} {pc[k]}" for k in ("REAL", "DERIVED", "ASSUMPTION", "ILLUSTRATIVE", "SYNTHETIC") if k in pc)
      + f" ({inv['provenance_total']} inputs). " + " ".join(f"{k} = {v}." for k, v in prov["labels"].items()))
    w("")
    w(table(["Input", "Label", "Where", "Source"],
            [[i["input"], i["label"], f"`{i['where']}`", i["source"]] for i in prov["inputs"]]))
    w("")
    w("Terms, access date and what is and is not committed: [DATA_SOURCES.md](DATA_SOURCES.md).")
    w("")

    # ------------------------------------------------------------------------------------ engineering
    w("## Engineering notes")
    w("")
    w(f"- **Embeddings without a deep-learning framework.** `bge-small-en-v1.5` runs as a {enc['dim']}-dimension "
      "BERT forward pass in numpy from its safetensors weights. `scripts/verify_encoder.py` compared it with the "
      f"reference implementation: largest absolute difference {enc['checks']['passage']['max_abs_diff']:.1e} "
      f"(passages) and {enc['checks']['query']['max_abs_diff']:.1e} (queries) (`results/encoder_check.json`). The "
      "service image therefore needs no PyTorch.")
    no_tools = [m for m in have if "tools" not in mods.get(m, {}).get("capabilities", ["tools"])]
    if no_tools:
        w("- **A JSON action protocol instead of native tool calling.** "
          + ", ".join(f"`{m}`" for m in no_tools) + " lists no tool-calling capability in Ollama "
          "(`results/models.json`), so the agent asks every model for one JSON object (call a tool, or answer) "
          "and constrains decoding with a JSON schema. The same prompt and protocol then serve all models.")
    w("- **LangGraph, as far as it is used.** The agent is a `StateGraph` with conditional edges, a checkpointer "
      "(`InMemorySaver`) keyed by `user::session`, `interrupt()` and `Command(resume=...)` for the confirmation "
      "step, and the `add_messages` reducer with `RemoveMessage` for idle resets. From LangChain only the core "
      "message types and `trim_messages` are used. Retrieval, Q&A and digests are plain Python, and model calls "
      "go through the project's own client (Ollama's HTTP API), not LangChain model wrappers.")
    w("- **Privacy by default.** Senders become pseudonyms before any text reaches a model; emails, phone numbers, "
      "card numbers, ID shapes, IPs and secret-looking strings are redacted at ingestion, before a note is stored "
      "and before an audit entry is written.")
    w("- **Identity is a stand-in.** The API takes the user from an `X-User-Id` header; a deployment would take "
      "it from single sign-on. Everything user-scoped (notes, pending writes, audit entries, sessions) is "
      "filtered by that id.")
    w("")

    # ------------------------------------------------------------------------------------ tests
    w("## Tests")
    w("")
    t = inv["tests"]
    w(f"`pytest` runs {t['collected']} tests offline in a few seconds: every model reply comes from a scripted "
      "client or the rule-based stub, the corpus is the synthetic demo set, and opening a network socket fails "
      "the test. Expected values are worked out by hand from the inputs (BM25 scores from the formula, free "
      f"slots from the calendar, percentiles by nearest rank), not copied from the code's output. {t['golden']} "
      "of them are golden checks on committed files: README numbers against `results/`, the README against its "
      "generator, and per-task rows against the summaries.")
    w("")
    w(f"Mutation testing (`scripts/mutation_test.py`, report in `docs/mutation_report.md`): {mut['total']} planted "
      "bugs in redaction, threading, retrieval, the answer checks, tool rules, the confirmation gate, the audit "
      "chain, memory isolation and expiry, the agent graph, the cache key, percentiles and the scoring rules, "
      "each run against the suite without the golden checks. A control bug (redaction off) must fail first. "
      f"First run: {frac(mut['first_run_killed'], mut['first_run_total'])} killed. An independent review then "
      "planted its own bugs; the ones the suite missed (the audit hash not covering the previous entry, a citation "
      "one past the supplied sources, FIN numbers) were added together with tests that catch them. Now: "
      f"{frac(mut['killed'], mut['total'])} killed (`results/mutation.json`).")
    w("")

    # ------------------------------------------------------------------------------------ run it
    w("## Run it")
    w("")
    w("```bash")
    w("python -m venv .venv && source .venv/bin/activate   # Windows, Git Bash: source .venv/Scripts/activate")
    w("pip install -r requirements.txt")
    w("export PYTHONPATH=src                              # PowerShell: $env:PYTHONPATH = 'src'")
    w("python -m pytest                                   # offline")
    w("# The steps below rebuild and overwrite the committed files in results/, monitor/ and docs/.")
    w("hf download BAAI/bge-small-en-v1.5 config.json tokenizer.json model.safetensors   # embedding model, local cache")
    w("python -m wpa.cli fetch && python -m wpa.cli build --embedder bge   # corpus and index, local only; minutes on a CPU")
    w("python scripts/build_tasks.py                      # resolve the task set against the local corpus")
    w("ollama pull qwen3.5:4b                             # or gemma3:4b, llama3.2:3b")
    w("python scripts/run_eval.py --model qwen3.5:4b --phase cold && python scripts/run_eval.py --model qwen3.5:4b --phase warm")
    w("python scripts/eval_retrieval.py && python scripts/summarise.py")
    w("python scripts/record_inventory.py --models        # test counts, settings; model sizes and GPU share from Ollama")
    w("python scripts/mutation_test.py && python scripts/build_readme.py")
    w("uvicorn wpa.api:app --port 8000                    # then open http://localhost:8000/monitor/")
    w("docker build -t workplace-ai-assistant . && docker run -p 8000:8000 workplace-ai-assistant   # demo data, stub model")
    w("```")
    w("")
    w("Example session against the service (`X-User-Id` stands in for single sign-on):")
    w("")
    w("```bash")
    w("curl -s localhost:8000/v1/chat -H 'X-User-Id: alice' -H 'Content-Type: application/json' \\")
    w("  -d '{\"session_id\": \"s1\", \"message\": \"Schedule a 30 minute meeting with bob on 2026-12-03 at 3 pm about the release sync\"}'")
    w("# -> status needs_confirmation, pending_action.id = act-0001")
    w("curl -s -X POST localhost:8000/v1/actions/act-0001/confirm -H 'X-User-Id: alice'   # bob would get 403")
    w("```")
    w("")

    # ------------------------------------------------------------------------------------ limits
    w("## Limitations")
    w("")
    w("- **Labels by the builder.** The task set is small and its reference answers, patterns and expected calls "
      "were written by the AI assistant that built the system, with no independent review. Treat the accuracy "
      "figures as a regression harness for this repository, not as a benchmark.")
    w("- **One run per model, one machine.** Temperature 0 makes runs repeatable but says nothing about "
      "sampling variance, and with a task set this size a difference of a few tasks between models is not "
      "meaningful. Latency comes from one laptop GPU (GTX 1650, 4 GB) that was also driving the display, on a "
      "machine that was running other jobs at the same time.")
    w("- **Lexical scoring.** Pattern rules can reject correct paraphrases and accept a wrong answer that contains "
      "the expected words; the number check in the Q&A pipeline only verifies that numbers appear in the cited "
      "text, not that they are used correctly.")
    w("- **One corpus.** Six months of one open-source mailing list. Pseudonymisation replaces senders' names in "
      "bodies and subjects, but not the names of people who never post, nicknames, handles written on their "
      "own, or the given name of a sender whose display name puts the surname first (seen in this corpus).")
    w("- **Mock integrations.** The calendar, task tracker and document store are in-memory mocks with synthetic "
      "data; there is no OAuth, no real API, no rate limiting and no multi-tenant storage.")
    w("- **Stand-in identity and in-memory sessions.** `X-User-Id` is not authentication. Session turns, paused "
      "runs and pending writes live in memory (an `InMemorySaver` checkpointer and the gate's table), so a restart "
      "drops them; only the notes, the audit log and the response cache are in SQLite. If the paused run is lost "
      "while the gate still holds the write, confirming goes through the gate directly.")
    w("- **Exact-match cache only.** It helps repeats, not rewordings.")
    w("- **CI covers the offline parts only.** GitHub Actions runs the tests and the mutation suite, builds the image, "
      "starts it and asks one question, all with the stub and the demo corpus. The author's machine has no Docker. No "
      "CI job runs a model or the real corpus, so the model results rest on the committed run files.")
    w("- **Not production.** No load testing, no deployment, no real users.")
    w("")
    w("## Licence")
    w("")
    w("Code: MIT (`LICENSE`). Corpus terms and the models' licences: [DATA_SOURCES.md](DATA_SOURCES.md). The mailing-list "
      "messages are not part of this repository.")
    w("")
    return "\n".join(L)


def main() -> int:
    text = render()
    path = ROOT / "README.md"
    if sys.argv[1:] == ["--check"]:
        if not path.exists() or path.read_text(encoding="utf-8") != text:
            print("README.md is not what scripts/build_readme.py produces")
            return 1
        return 0
    path.write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote README.md ({len(text.splitlines())} lines)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
