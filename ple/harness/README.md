# ledger-harness

An agent harness for the competition "Google - Agent Harness on Physical-Engineering's Last Exam".
All code here is our own. It speaks the kit's serve protocol (version 1) directly and depends only on
`httpx` and `websockets`.

## How it works

| File | Role |
|---|---|
| `serve.py` | WebSocket server; one `TaskLink` per task (exec, write, http, cancel handling) |
| `harness.py` | model client, project-application (MCP) client, agent loop |
| `submission.yaml` | install and serve commands, model |

1. **Survey.** Lists the project files and the tools installed in the task container before the first model call.
2. **Deliverable checklist.** Before the first model call the harness reads the project's template files (sheets
   with their header rows, document headings) and the sheets the instruction names next to each deliverable file
   (bullets, sentences or Markdown tables), and puts the list in the opening message. Deliverable paths are taken
   from backticks or plain `output/...` text; a file name with a placeholder the instruction ranges over ("for each
   P in {A, B}") becomes one file per value. After a first version exists, every turn's status line says how many
   checklist items hold content and which sheets or sections are still empty (a sheet with only its header row
   counts as empty). After `PLE_STALL_CALLS` replies without a newly filled item, the model is sent to the next
   empty one with its columns. `finish` reports empty items as problems. A read-only command run a second time
   gets a note to use the ledger instead.
3. **Ledger.** The model keeps requirements, facts with their sources and open items in a ledger that is shown on
   every turn and survives context compaction.
4. **Compute in the container.** Calculations run as scripts. Long output is saved under `/tmp/ledger` in the task
   container, and only its head and tail enter the conversation.
5. **Finish gate.** `finish` first checks that each deliverable exists, changed and parses. The model must then audit
   it against the instruction (two rounds by default) before the task ends.
6. **Time.** For the last 15 minutes (at most a quarter of the budget) the model is told to complete the files and finish.
   On `cancel` the server sends `done` with the summary or the ledger.
7. **Safety net.** No task ends without its deliverable. If a deliverable is still missing at 30 % of the time (or when
   fewer than 15 model calls of the measured length remain), the harness writes a placeholder at the exact path: for a
   zip, each file the instruction names, taken from the newest file the model wrote under that name, else from the
   project's `templates/`, else as a minimal file of the right format (xlsx with the named sheets and columns, DXF with
   the named layers, PDF and Markdown with the ledger). After every step it re-packs the model's newer files into it,
   and repeats the request more firmly once if the model keeps reading. The last minutes (`PLE_RESERVE_SEC`) are kept
   free so that this also runs when time or the model runs out. A deliverable the model wrote itself is never changed.
   A starting file the project put at a deliverable path (a stub) is left in place but reported as not yet written in
   the status line and by `finish`.

## Settings (`env` in `submission.yaml`)

`PLE_MAX_TURNS`, `PLE_AUDIT_ROUNDS`, `PLE_MAX_TOKENS`, `PLE_CONTEXT_TOKENS`, `PLE_CALL_TIMEOUT_SEC`,
`PLE_WRAP_UP_SEC`, `PLE_RESERVE_SEC`, `PLE_REASONING_EFFORT`, `PLE_STALL_CALLS`, `PLE_MIN_CALL_INTERVAL_SEC`
(smallest gap between model calls, for a provider with a requests-per-minute limit). HTTP 429 is retried with the
provider's `Retry-After` or `retryDelay`. Defaults are at the top of `harness.py`. A model server with a small
context window needs `PLE_CONTEXT_TOKENS` below that window.

## Tests

`python3 tests/test_net.py` checks deliverable detection, range expansion, table sheets, stub handling and the
safety net on synthetic files, with no model and no network.

## Reproduce

This folder must be the root of its own Git repository. From a clone of
[google-research/ple](https://github.com/google-research/ple), with Docker, `uv` and Harbor 0.20.0:

```bash
uv run python -m kit check ../ledger-harness --env-file local.env
uv run python eval/run.py ../ledger-harness --env-file local.env   # writes artifacts/
uv run python -m kit artifacts ../ledger-harness
```

`local.env` stays outside this repository. `MODEL_PROXY_URL` may point at any OpenAI-compatible server that serves
the name `gemma-4-26b`, for example llama.cpp with `--alias gemma-4-26b --jinja`.

## Status

First dev run (2026-12-24, one attempt, Gemma 4 26B A4B IQ3 on a shared 4-core CPU, 0.1 to 1.5 output tokens/s):
`wind-diaphragm-shear` scored 0.0. The agent used the full 6 hours for 20 model calls (130,572 input tokens,
97,164 of them cached, 11,125 output) and was still reading the project documents when time ran out, so no
deliverable was written. Since then, the closing request and the push for first versions follow the measured
time per model call. There is no `artifacts/` folder yet. There is no image input: drawings are read through
text extraction only.

## License

Apache-2.0
