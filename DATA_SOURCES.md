# Data sources

## Corpus: the Apache Airflow developer mailing list (REAL, not redistributed)

| | |
|---|---|
| List | `dev@airflow.apache.org`, public archive of the Apache Software Foundation (ASF) |
| Months | January to June 2024, one mbox file per month |
| URL | `https://lists.apache.org/api/mbox.lua?list=dev&domain=airflow.apache.org&d=YYYY-MM` |
| Accessed | 2026-11-18 (all six files; the date per file is in `data/derived/corpus_manifest.json`) |
| Fetch | `python -m wpa.cli fetch` downloads the files to `data/raw/` (git-ignored) and checks them against the SHA-256 values in the manifest |

**Terms.** The ASF's Public Forum Archive Policy (https://www.apache.org/foundation/public-archives.html,
read 2026-11-18) says that mail sent to its public lists is archived for the public and is deemed
"published by the sender of that communication and made public without conditions". It sets no licence for
reusing archive content and says the ASF rarely edits the archives. Because no licence is given, this
repository does not redistribute the messages:

- **Committed:** the manifest (URL, size and SHA-256 of each month file, access date); a thread index
  (`data/derived/thread_index.json`: each thread's id, first and last date and message ids), where ids are
  hashes (`t` + 8 and `m` + 10 hex characters of the SHA-256 of a Message-ID); the hand-written task set;
  and result files that hold scores, identifiers, latencies and token counts. No message text, no subject
  lines, no names, and no excerpt longer than 15 words.
- **Local only (git-ignored):** the mbox files (`data/raw/`), the cleaned text and vectors
  (`data/index/`), the response cache (`cache/`) and full model replies (`runs/`).

**Personal data.** The archive contains names and addresses of real contributors. Before any text reaches
the index or a model:

- each sender becomes a pseudonym `P-` + 6 hex characters of a salted SHA-256 of the person's display name
  (or address when there is no full name), so one person posting from two addresses gets one id;
- the full names and unambiguous first names of senders are replaced by the same pseudonyms in message
  bodies and subject lines, and a handle written in brackets right after such a name is dropped; names of
  people who never post, nicknames, handles written elsewhere, and the given name of a sender whose display
  name puts the surname first are not caught;
- email addresses, phone numbers, card numbers that pass the Luhn check, national-ID shapes, IP addresses
  and secret-looking strings are replaced by placeholders such as `[EMAIL]`;
- the salt is in the code, so the pseudonyms keep names out of prompts and committed files but are not
  anonymous: anyone with the public archive can recompute them;
- quoted replies, reply headers, signatures, short sign-off blocks, corporate disclaimers and the list
  footer are removed.

## Models (REAL, not redistributed)

| Model | Use | Licence (as shown by `ollama show`) |
|---|---|---|
| `BAAI/bge-small-en-v1.5` | dense retrieval vectors, run in numpy from the local Hugging Face cache | MIT |
| `qwen3.5:4b` (Q4_K_M) | compared model | Apache License 2.0 |
| `gemma3:4b` (Q4_K_M) | compared model | Gemma Terms of Use |
| `llama3.2:3b` (Q4_K_M) | compared model | Llama 3.2 Community License Agreement |

No model weights are committed. The local models run through Ollama on the author's machine; no paid API is
used anywhere.

## SYNTHETIC data written for this repository

- `data/demo/workspace.json`: the users, calendar events, tasks and documents of the mock calendar, task
  tracker and document store. All names are fictional; `example.org` is a reserved domain.
- `data/demo/threads.json`: a small fictional mailing-list corpus for the tests and the offline Docker demo.
- `eval/tasks/v1/spec.json`: the tool, memory and leakage scenarios, and the wording of every question.
- `eval/tasks/v1/paraphrases.json`: reworded questions for the cache experiment.
