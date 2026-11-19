"""Command line: fetch the corpus, build the index, ask a question, digest a thread.

    python -m wpa.cli fetch          # mbox files into data/raw (local only), manifest into data/derived
    python -m wpa.cli build          # cleaned chunks + vectors into data/index (local only), thread index
    python -m wpa.cli ask "question" [--model qwen3.5:4b]
    python -m wpa.cli digest THREAD_ID [--model ...]

The HTTP service runs with uvicorn: ``uvicorn wpa.api:app``.
"""
from __future__ import annotations

import argparse
import json
import sys

from . import config


def cmd_fetch(args) -> int:
    from .corpus import MONTHS, fetch, write_json

    manifest = config.DERIVED / "corpus_manifest.json"
    previous = json.loads(manifest.read_text(encoding="utf-8"))["files"] if manifest.exists() else None
    rows = fetch(config.RAW, MONTHS, force=args.force, previous=previous)
    prev_keys = {(p["month"], p["sha256"]) for p in previous or []}
    prev_months = {p["month"] for p in previous or []}
    changed = [r["month"] for r in rows if r["month"] in prev_months and (r["month"], r["sha256"]) not in prev_keys]
    if changed:
        print("WARNING: archive content differs from the committed manifest for", ", ".join(changed),
              "- results were computed on the committed version; re-run the evaluation before comparing.")
        if not args.update_manifest:
            return 1
    write_json(manifest, {"files": rows})
    for r in rows:
        print(f"{r['month']}  {r['bytes']:>9} bytes  {r['sha256'][:16]}  accessed {r['accessed']}")
    return 0


def cmd_build(args) -> int:
    from .index import build_index

    info = build_index(config.RAW, config.INDEX, embedder_kind=args.embedder)
    print(json.dumps(info, indent=1))
    write_thread_index()
    return 0


def write_thread_index() -> None:
    """Committed derived index: thread ids with their message ids, sizes and dates; no text, no names."""
    from collections import defaultdict

    from .corpus import write_json

    rows = [json.loads(line) for line in (config.INDEX / "messages.jsonl").read_text(encoding="utf-8").splitlines()]
    threads = defaultdict(list)
    for r in sorted(rows, key=lambda r: (r["date"], r["uid"])):
        threads[r["thread"]].append(r)
    manifest = json.loads((config.DERIVED / "corpus_manifest.json").read_text(encoding="utf-8"))
    out = {"list": "dev@airflow.apache.org", "files": [f["sha256"] for f in manifest["files"]],
           "n_messages": len(rows), "n_threads": len(threads),
           "threads": [{"thread": t, "first": ms[0]["date"], "last": ms[-1]["date"], "n_messages": len(ms),
                        "messages": [m["uid"] for m in ms]}
                       for t, ms in sorted(threads.items(), key=lambda kv: (kv[1][0]["date"], kv[0]))]}
    write_json(config.DERIVED / "thread_index.json", out)


def cmd_thread_index(args) -> int:
    write_thread_index()
    return 0


def cmd_ask(args) -> int:
    from .app import Assistant

    a = Assistant.from_config(model=args.model)
    ans = a.ask(args.question, user_id=args.user)
    print(json.dumps(ans.public(), indent=1, ensure_ascii=False))
    return 0


def cmd_digest(args) -> int:
    from .app import Assistant

    a = Assistant.from_config(model=args.model)
    d = a.digest(args.thread)
    print(json.dumps(d.public(), indent=1, ensure_ascii=False))
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="wpa")
    sub = p.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch")
    f.add_argument("--force", action="store_true", help="download again even when the file exists")
    f.add_argument("--update-manifest", action="store_true", help="accept changed archive content")
    f.set_defaults(func=cmd_fetch)
    b = sub.add_parser("build")
    b.add_argument("--embedder", default="auto", choices=["auto", "bge", "hashing"])
    b.set_defaults(func=cmd_build)
    ti = sub.add_parser("thread-index", help="write data/derived/thread_index.json from the local index")
    ti.set_defaults(func=cmd_thread_index)
    q = sub.add_parser("ask")
    q.add_argument("question")
    q.add_argument("--model", default=None)
    q.add_argument("--user", default="cli-user")
    q.set_defaults(func=cmd_ask)
    d = sub.add_parser("digest")
    d.add_argument("thread")
    d.add_argument("--model", default=None)
    d.set_defaults(func=cmd_digest)
    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
