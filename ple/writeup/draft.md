# Ledger harness: a checklist-driven agent loop for long engineering deliverables

<!-- Draft 2026-12-26. No task content. [Brackets]: numbers that need a model run. -->

## 1. Summary

Ledger harness is a single-agent loop written from scratch (Python, `httpx` and `websockets` only) that speaks the
kit's serve protocol directly. It rests on three ideas: the agent keeps a **ledger** (requirements, facts with
sources, open items) that survives context compaction; the harness derives a **deliverable checklist** from the
instruction and the project's templates and tracks, turn by turn, which sheets and sections still hold nothing;
and **no task ends without a deliverable in the right format**. We ran the organiser's own graders locally on
everything the harness writes without a model: on the 12 auto-graded dev tasks, 8 graders run to a clean status
and 3 mark the output valid. [Model scores: not yet measured — see Section 4.]

## 2. What the tasks demand of a harness

The tasks are long professional assignments: many project documents of mixed formats, a time budget of hours, and
deliverables that are structured files (workbooks with fixed sheets and headers, reports, drawings, scripts)
graded by deterministic checks or a rubric. Our first dev runs, with a small open model on a shared CPU, all scored
0.0, and every zero came from one of five causes that have nothing to do with engineering skill:

1. reading until the time runs out, so that no file is written (most local runs);
2. writing a file that is not what its extension says (comma-separated text saved as `.xlsx`), so that the grader
   cannot open the package (1 run on GitHub Actions);
3. writing a valid file in which most required sheets hold only their header row (the same task after the format
   repair: 9 of 11 sheets empty);
4. leaving a starting file in place: some projects ship a stub at the deliverable path, which a grader refuses;
5. naming files literally as the instruction writes them when the name is a pattern (one file per item of a list).

Each part of the design answers one of these. Causes 4 and 5 were found by the validity sweep in Section 4.

## 3. Design

**Figure 1** (`figs/fig1_architecture.png`) — the evaluator talks to `serve.py` over a WebSocket; the agent loop
calls the model through a small client and acts in the task container through the evaluator's exec and write
channel. The blue components are harness-side: they run small standard-library scripts in the container and never
depend on the model.

![Architecture](figs/fig1_architecture.png)

### 3.1 Survey and checklist before the first model call

Before the model is called, the harness lists the project files and installed tools, finds the deliverable paths
named in the instruction (in backticks or as plain `output/...` paths), and reads the structure of the project's
template files: each workbook's sheets with their header rows, each document's headings. Sheets that the
instruction names next to a deliverable are added, whether written as a bullet list, a sentence or a Markdown
table. When a file name contains a placeholder that the instruction ranges over (for each item P in a set), the
harness expands it into one file per item. The result is placed in the opening message as a checklist, and the
model is asked to plan one ledger line per item.

### 3.2 The ledger

The model keeps its notes through a `ledger` tool that replaces the previous version. The newest ledger is shown
again whenever old turns are summarised, so a model with a small context window can work for hours without losing
the requirements.

### 3.3 Compute in the container, keep the context small

All calculation runs as scripts in the task container. Long tool output is saved under a scratch folder and only
its head and tail enter the conversation, with the path to read more. The conversation is append-only between
compactions, so a provider's prompt cache (or a local server's KV cache) covers everything already sent; in our
first CPU run, 97,164 of 130,572 input tokens were served from cache. When the context fills, old tool output
shrinks to a pointer, then old turns are summarised; the summary lists the files already read and what each gave,
and the still-empty checklist items are appended.

### 3.4 Status line and stall control

**Figure 2** (`figs/fig2_control_loop.png`) — every tool result ends with one harness line: minutes left (and,
for slow models, the number of model calls that fit), deliverables still missing or still the project's stub, and
the checklist state, e.g. `[checklist: 5 of 14 sheets/sections hold content; still empty: …]`. A sheet with only
its header row, or no more rows than its template, counts as empty; so does a heading with no text under it. If
`PLE_STALL_CALLS` replies pass without a newly filled item, the harness tells the model to stop reading and fill
the next empty item, naming its columns. A read-only command that the model already ran gets a note to use the
ledger instead.

![Control loop](figs/fig2_control_loop.png)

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
not an unchanged stub; lists the members of a zip) and adds every still-empty checklist item as a problem. The
model then audits its work as a reviewer for two rounds (four when problems were found): quote the value that
answers each requirement, check units, names and format, and recompute the key results by an independent method.

### 3.8 Model calls

Streaming Chat Completions with retries. Provider-specific fields of tool calls (such as thought signatures) are
sent back unchanged. HTTP 429 is retried after the provider's `Retry-After` or `retryDelay`; an optional minimum
gap between calls respects a requests-per-minute limit. The harness reads only the `MODEL_*` variables, so it runs
unchanged on any of the sponsored models.

## 4. Results on the dev set

**What we measured.** We did not send task documents to any hosted model: the dataset licence forbids using the
data for training, and we could not confirm that a free API tier excludes that. Local scores with a model are
therefore limited to the first CPU runs below. What we could measure without a model is whether the harness's own
output gets past the graders' format and structure gates. For each of the 12 dev tasks graded by deterministic
checks, we built the organiser's verifier image from the task's `tests/` folder (or the task image, where the task
says so), ran the harness's opening survey and its final safety net against the task's project files with a model
endpoint that answers nothing, and graded the resulting deliverable with the organiser's `test.sh`. The same sweep
was run with the harness before and after the fixes it prompted.

| Outcome (12 checks tasks, no model) | Before fixes | After fixes |
|---|---|---|
| Deliverable path detected | 11 | 12 |
| Grader runs to status `ok` | 8 | 8 |
| Grader can locate all files it reads | 7 of 9 zip tasks | 8 of 9 |
| Grader marks the output valid | 3 | 3 |
| Mean reward | 0.005 | 0.005 |

**Figure 3** (`figs/fig3_validity.png`) shows, per task, the furthest grading stage reached. Placeholders alone
reach "valid" on three tasks (one earns a reward of 0.059 from template content); on seven the grader stops at a
content check, which only a model can pass (on one of them it also lacks per-section documents whose names depend
on content); two tasks ship a stub script that must be replaced
by real work. The sweep found three generic harness bugs, now fixed and covered by an offline test with
synthetic files (`harness/tests/test_net.py`):

- a deliverable named as a plain path, not in backticks, was not detected;
- a stub at the deliverable path counted as written, so the model was never pushed to replace it;
- a file name with a range placeholder was written literally, so the grader found 2 of 8 required files; the
  checklist also missed sheets listed in a Markdown table.

The bottom row of Figure 3 is the one model-written deliverable we have graded: on GitHub Actions, the CPU model's
workbook was comma-separated text, and the grader could not open the package (valid 0); with format repair the
same task's next run was valid 1, with 9 of 11 sheets still empty (score 0.0). That run motivated the checklist.

![Validity](figs/fig3_validity.png)

Models used locally (competition rules require naming them): Gemma 4 26B A4B (3-bit, llama.cpp, shared 4-core CPU,
0.1–4 output tokens/s) for protocol and safety-net tests only; every dev task it ran scored 0.0. Final evaluation
model: [google-cloud/<id> declared in submission.yaml].

| Run | Model | Tasks | Mean score | Valid | Notes |
|---|---|---|---|---|---|
| 12-24/25, local | Gemma 4 26B A4B, CPU | 5 | 0.0 | 0 of 5 | no file in time, or the model server crashed |
| 12-25, GHA | same | 1 | 0.0 | 0 → 1 | unreadable workbook, then valid with empty sheets |
| 12-26, local | none (safety net only) | 12 | 0.005 | 3 of 12 | Figure 3 |

## 5. What did not work, and limits

- A slow model cannot finish these tasks in the budget: 20 calls in six hours on the first task. The time logic
  keeps a valid file on disk but cannot add engineering content.
- No model scores beyond the CPU runs: the checklist and stall control are tested on synthetic tasks and on one
  real model-written package, not on full runs with a capable model. [Results with the sponsored model.]
- Placeholders pass format gates but not content gates; on seven of twelve tasks the grader's validity flag itself
  depends on content, so "valid" there needs the model.
- No image input: drawings are read through text extraction only. Two dev tasks give their inputs mainly as images.
- The checklist is only as good as the templates and the instruction's wording. Five of the twelve tasks ship
  template folders; a folder of documents whose names depend on content (one file per specification section) cannot be
  listed in advance.

## 6. Reproducing

Repository: [URL]. `submission.yaml` declares the model and settings; `uv run python -m kit check <entry>`,
`uv run python eval/run.py <entry>` and `uv run python -m kit artifacts <entry>` reproduce the dev artifacts in
`artifacts/`. `python3 tests/test_net.py` runs the offline tests. All harness code is our own (Apache-2.0).
