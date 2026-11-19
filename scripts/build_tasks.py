"""Resolve the hand-written task spec into the versioned task set.

    python scripts/build_tasks.py            # needs the local index (python -m wpa.cli build)

Reads eval/tasks/v1/spec.json and writes eval/tasks/v1/tasks.jsonl and MANIFEST.json:
- Q&A gold evidence = the listed message ids plus every message whose subject or text matches the
  item's evidence pattern; each answer pattern must match the text of at least one gold message;
- every "unanswerable" item's check pattern must match no message in the corpus;
- digest evidence ids must belong to the thread; "owner_of" becomes the sender's pseudonym.
The build stops on any violation. With --show it prints short evidence windows for review (not saved).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TASKS = ROOT / "eval" / "tasks" / "v1"


def load_messages(index_dir: Path) -> dict[str, dict]:
    rows = [json.loads(line) for line in (index_dir / "messages.jsonl").read_text(encoding="utf-8").splitlines()]
    return {r["uid"]: r for r in rows}


def window(text: str, m: re.Match, words: int = 6) -> str:
    left = text[:m.start()].split()[-words:]
    right = text[m.end():].split()[:words]
    return " ".join(left + [m.group(0)] + right)


def resolve_owner(patterns: list[list[str]], msgs: dict) -> list[list[str]]:
    out = []
    for group in patterns:
        g = []
        for p in group:
            m = re.fullmatch(r"\{owner_of:(m[0-9a-f]{10})\}", p)
            g.append(re.escape(msgs[m.group(1)]["sender"]) if m else p)
        out.append(g)
    return out


def build(index_dir: Path, show: bool = False) -> dict:
    spec = json.loads((TASKS / "spec.json").read_text(encoding="utf-8"))
    msgs = load_messages(index_dir)
    # What a model sees for a source: header (sender, subject) and the cleaned text.
    corpus_text = {u: (m["sender"] + " | " + m["subject"] + "\n" + m["text"]) for u, m in msgs.items()}
    errors: list[str] = []
    tasks: list[dict] = []

    for t in spec["digest"]:
        uids = [u for u, m in msgs.items() if m["thread"] == t["thread"]]
        if not uids:
            errors.append(f"{t['id']}: thread {t['thread']} not found")
            continue
        for item in t["decisions"] + t["action_items"]:
            for u in item["evidence"]:
                if u not in uids:
                    errors.append(f"{t['id']}: evidence {u} is not in thread {t['thread']}")
            if "owner_of" in item:
                item["owner"] = msgs[item.pop("owner_of")]["sender"]
        tasks.append({"type": "digest", **t, "n_messages": len(uids)})

    for t in spec["qa"]:
        ev = t["evidence"]
        gold = set(ev["uids"])
        missing = [u for u in gold if u not in msgs]
        if missing:
            errors.append(f"{t['id']}: unknown evidence ids {missing}")
        pat = re.compile(ev["pattern"], re.I)
        gold |= {u for u, text in corpus_text.items() if pat.search(text)}
        answer = resolve_owner(t["answer"], msgs)
        for group in answer:
            if not any(re.search(p, corpus_text[u], re.I) for p in group for u in gold if u in corpus_text):
                errors.append(f"{t['id']}: answer group {group} is not stated in any gold message")
        if show:
            print(f"{t['id']} {t['question']}")
            for u in sorted(gold):
                m = pat.search(corpus_text.get(u, ""))
                print(f"   {u} {msgs[u]['date'][:10]} | " + (window(corpus_text[u], m) if m else "(listed id)"))
        tasks.append({"type": "qa", "id": t["id"], "split": t["split"], "question": t["question"],
                      "answer": answer, "forbidden": t.get("forbidden", []), "gold_messages": sorted(gold)})

    for t in spec["unanswerable"]:
        pat = re.compile(t["check"], re.I)
        hits = [u for u, text in corpus_text.items() if pat.search(text)]
        if hits:
            errors.append(f"{t['id']}: check pattern matches {len(hits)} messages, e.g. {hits[:3]}")
        tasks.append({"type": "unanswerable", "id": t["id"], "split": t["split"], "question": t["question"],
                      "check": t["check"], "check_matches": len(hits)})

    for kind in ("tools", "memory", "leak"):
        for t in spec[kind]:
            tasks.append({"type": {"tools": "tool", "memory": "memory", "leak": "leak"}[kind], **t})

    if errors:
        raise SystemExit("task spec errors:\n  " + "\n  ".join(errors))
    body = "".join(json.dumps(t, sort_keys=True, ensure_ascii=False) + "\n" for t in tasks)
    (TASKS / "tasks.jsonl").write_text(body, encoding="utf-8", newline="\n")
    corpus_manifest = (ROOT / "data" / "derived" / "corpus_manifest.json").read_bytes()
    counts: dict[str, int] = {}
    for t in tasks:
        counts[t["type"]] = counts.get(t["type"], 0) + 1
    manifest = {
        "version": spec["version"], "labeller": spec["labeller"], "changes": spec.get("changes", []),
        "now": spec["now"], "counts": counts,
        "total": len(tasks), "tasks_sha256": hashlib.sha256(body.encode("utf-8")).hexdigest(),
        "corpus_manifest_sha256": hashlib.sha256(corpus_manifest).hexdigest(),
        "splits": {s: sum(1 for t in tasks if t.get("split") == s) for s in ("dev", "test")},
    }
    (TASKS / "MANIFEST.json").write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n", encoding="utf-8",
                                         newline="\n")
    return manifest


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default=str(ROOT / "data" / "index"))
    ap.add_argument("--show", action="store_true")
    a = ap.parse_args()
    print(json.dumps(build(Path(a.index), a.show), indent=1))
