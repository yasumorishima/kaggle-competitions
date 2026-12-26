# Ledger harness: a checklist-driven agent loop for long engineering deliverables

## 1. Summary

Ledger harness is a single-agent loop written from scratch (Python, `httpx` and `websockets` only) that speaks the
kit's serve protocol directly. It rests on three ideas: the agent keeps a **ledger** (requirements, facts with
sources, open items) that survives context compaction; the harness derives a **deliverable checklist** from the
instruction and the project's templates and tracks, turn by turn, which sheets and sections still hold nothing;
and **no task ends without a deliverable in the right format**. We have no score from a capable model: our only
model runs used a small open model on a shared CPU, and all scored 0.0. What we did measure is how far the
harness's own output gets through the organiser's graders, run locally: on the 12 auto-graded dev tasks, 8
graders run to a clean status and 3 mark the output valid without any model.

## 2. What the tasks demand of a harness

The tasks are long professional assignments: many project documents of mixed formats, a time budget of hours, and
deliverables that are structured files (workbooks with fixed sheets and headers, reports, drawings, scripts)
graded by deterministic checks or a rubric. Our model runs used Gemma 4 26B A4B (3-bit, llama.cpp) on a shared
4-core CPU. Every one scored 0.0, from the first three causes below or, once, a crash of the model server; causes
4 and 5 were found later, by the no-model sweep of Section 4. None is about engineering skill:

1. reading until the time runs out, so that no file is written;
2. writing a file that is not what its extension says (comma-separated text saved as `.xlsx`), so that the grader
   cannot open the package;
3. writing a valid file in which most required sheets hold only their header row (9 of 11 in our one graded
   model-written package);
4. leaving a starting file in place: some projects ship a stub at the deliverable path, which a grader refuses;
5. naming files literally as the instruction writes them when the name is a pattern (one file per item of a list).

## 3. Design

How the parts map to the failures:

- causes 1 and 3: the checklist, the status line and the stall and time pushes (3.1, 3.4, 3.5);
- causes 2, 4 and 5: the safety net, format repair and stub detection (3.6), with the finish gate as the last
  check (3.7);
- long runs on small context windows: the ledger and compaction (3.2, 3.3).

**Figure 1** shows the parts; the blue ones never depend on the model.

### 3.1 Survey and checklist before the first model call

Before the model is called, the harness lists the project files and installed tools, finds the deliverable paths
named in the instruction (in backticks or as plain `output/...` paths), and reads the structure of the project's
template files: each workbook's sheets with their header rows, each document's headings. Sheets that the
instruction names next to a deliverable are added, whether written as a bullet list, a sentence or a Markdown
table. When a file name contains a placeholder that the instruction ranges over (for each item P in a set), the
harness expands it into one file per item. The result is placed in the opening message as a checklist, and the
model is asked to plan one ledger line per item.

### 3.2 The ledger

The model keeps its notes through a `ledger` tool that replaces the previous version; the newest ledger is shown
again whenever old turns are summarised, so the requirements survive hours of work.

### 3.3 Compute in the container, keep the context small

All calculation runs as scripts in the task container; project applications, where a task has them, are reached
through two tools that search and call them. Long tool output is saved under a scratch folder; only its head
and tail enter the conversation. The conversation is append-only between compactions,
so a provider's prompt cache (or a local server's KV cache) covers everything already sent. When the context fills, old tool output shrinks to a
pointer, then old turns are summarised; the summary lists the files already read and what each gave, and the
still-empty checklist items are appended.

### 3.4 Status line and stall control

**Figure 2** shows the control loop. Every tool result ends with one harness line: minutes left (and, for slow
models, the number of model calls that fit), deliverables still missing or still the project's stub, and the
checklist state, e.g. `[checklist: 5 of 14 sheets/sections hold content; still empty: …]`. A sheet with only its
header row, or no more rows than its template, counts as empty; so does a heading with no text under it. If
`PLE_STALL_CALLS` replies (default 10) pass without a newly filled item, the harness tells the model to stop
reading and fill the next empty item, naming its columns. A read-only command that the model already ran gets a
note to use the ledger instead.

### 3.5 Time

The harness measures the wall time of each model call. The request to close comes at the later of a fixed margin
and four typical calls before the end; the push for a first version of every deliverable comes at 30 % of the
budget or when fewer than 15 calls remain. The last minutes are reserved for the harness itself.

### 3.6 Safety net and format repair

If a deliverable is still missing at the push, the harness writes a placeholder at the exact path: for a zip, each
named member is taken from the newest file the model wrote under that name, else from the project's template of
that name, else written as a minimal file of the right format (a workbook with the named sheets and columns, a DXF
with the named layers, a PDF or document with the ledger). After each step it re-packs the model's newer files. A
file whose content does not match its extension is converted to a real file of that format. A starting file that
the project put at a deliverable path is left in place (it is usually a better placeholder than an empty file) but
is reported to the model as not yet written. A deliverable the model wrote itself is never replaced.

### 3.7 Finish gate

`finish` is a gate, not an exit. The harness opens each named deliverable (exists, changed during the task, parses,
not an unchanged stub; lists the members of a zip) and adds every still-empty checklist item as a problem. Either
way the model then audits its work as a reviewer, for two rounds or four when problems were found: quote the value
that answers each requirement, check units, names and format, and recompute the key results by an independent
method. The task ends when the audit rounds are done, or when time or the model runs out, after a final pass of
the safety net.

### 3.8 Model calls

Streaming Chat Completions with retries; provider-specific fields of tool calls (such as
thought signatures) are sent back unchanged. HTTP 429 is retried after the provider's `Retry-After` or `retryDelay`; an optional minimum
gap between calls respects a requests-per-minute limit. The harness reads only the `MODEL_*` variables and uses
no provider-specific API, so it should run on any of the sponsored models; we have run it only with the local model.

## 4. Results on the dev set

**What we measured.** We sent no task documents to any hosted model, so local model scores are limited to the CPU
runs. Without a model we measured whether the harness's own output gets past the graders' format and structure
gates. For each of the 12 dev tasks graded by deterministic checks, we built the organiser's verifier image, ran
the harness's opening survey and final safety net on the task's project files with a model endpoint that answers
nothing, and graded the result with the organiser's `test.sh`, before and after the fixes this sweep prompted.

| Outcome (12 deterministically graded tasks, no model) | Before fixes | After fixes |
|---|---|---|
| Deliverable path detected | 11 | 12 |
| Grader runs to status `ok` | 8 | 8 |
| Grader can locate all files it reads | 7 of 9 zip tasks | 8 of 9 |
| Grader marks the output valid | 3 | 3 |
| Mean reward | 0.005 | 0.005 |

**Figure 3** shows, per task, the furthest grading stage reached. Placeholders alone reach "valid" on three tasks
(one earns a reward of 0.059 from template content). On seven the grader stops at a content check, which only a
model can pass; on one of them it also lacks per-section documents whose names depend on content. Two tasks ship a
stub script that only real work replaces. The sweep found three generic bugs, now fixed and covered by an offline test with synthetic
files (`harness/tests/test_net.py`):

- a deliverable named as a plain path, not in backticks, was not detected;
- a stub at the deliverable path counted as written, so the model was never pushed to replace it;
- a file name with a range placeholder was written literally, so the grader found 2 of 8 required files; the
  checklist also missed sheets listed in a Markdown table.

The bottom row of Figure 3 shows two separate model runs of one task on GitHub Actions, graded locally with the
organiser's verifier. Without format repair, the CPU model's workbook was comma-separated text and the grader
could not open the package (valid 0). With format repair, the next run was valid 1, with 9 of 11 sheets still
empty (score 0.0). That run motivated the checklist.

The CPU model ran five dev tasks locally (all 0.0: no file in time, or the model server crashed; the first used 20
model calls in six hours) and two on GitHub Actions (the two runs above); further GitHub Actions runs were cut
off or cancelled before grading and are not counted.

The final evaluation model is google-cloud/gemini-4-hydrogen (declared in `submission.yaml`). We have not run it,
because we decided not to send task data to any hosted model API. For model names containing "gemini" the harness
sets a 250k-token working context and sends thought signatures back unchanged.

## 5. What did not work, and limits

- A slow model cannot finish these tasks in the budget; the time logic keeps a valid file on disk, not content.
- Placeholders pass format gates but not content gates; on seven of twelve tasks the grader's validity flag itself
  depends on content, so "valid" there needs the model.
- No image input: drawings are read through text extraction only. Two dev tasks give their inputs mainly as images.
- The checklist is only as good as the templates and the instruction's wording. Five of the twelve tasks ship
  template folders; a folder of documents whose names depend on content cannot be listed in advance.

## 6. Reproducing

Repository: https://github.com/yasumorishima/ple-ledger-harness. It holds the harness (`submission.yaml`, `serve.py`, `harness.py`), the offline test
(`pip install -r requirements.txt`, then `python3 tests/test_net.py`), and `artifacts/`: the no-model outputs for the 9 deterministically graded dev tasks that produce a file (judge-graded tasks are absent, because grading them needs a judge model). `uv run python -m kit check <entry>` builds
and smoke-tests the harness; `uv run python eval/run.py <entry>` runs the dev set and writes `artifacts/`, which
`uv run python -m kit artifacts <entry>` checks. All harness code is our own (Apache-2.0).
