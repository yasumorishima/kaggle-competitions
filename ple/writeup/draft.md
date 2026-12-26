# Ledger harness: a checklist-driven agent loop for long engineering deliverables

<!-- Draft skeleton (2026-12-26). Limit: 2,000 words, 3 figures. Placeholders are in [brackets]. No task content:
     describe behaviour in general terms only; never quote instructions, documents or graded values. -->

## 1. Summary

[2–3 sentences, final numbers.] Ledger harness is a single-agent loop written from scratch (Python, `httpx` and
`websockets` only) that speaks the kit's serve protocol directly. It is built around three ideas: the agent keeps a
**ledger** (requirements, facts with sources, open items) that survives context compaction; the harness derives a
**deliverable checklist** from the instruction and the project's templates and tracks, turn by turn, which sheets
and sections still hold nothing; and **no task ends without a deliverable in the right format**. On the public dev
set it scores [mean score] with [model] ([n] of 29 tasks run), against [baseline] for [baseline harness].

## 2. What the tasks demand of a harness

The tasks are long professional assignments: many project documents of mixed formats, a time budget of hours, and
deliverables that are structured files (workbooks with fixed sheets and headers, reports, drawings) graded by
deterministic checks or a rubric. From our first dev runs we saw four ways to score zero that have nothing to do
with engineering skill:

1. reading until the time runs out, so that no file is written;
2. writing a file that is not what its extension says (text saved as `.xlsx`), so that the grader cannot open it;
3. writing a valid file in which most required sheets hold only their header row;
4. re-reading the same documents after context compaction instead of using what was already learned.

Each part of the design below answers one of these. [One sentence on how often each happened in the dev runs:
counts from the trajectories.]

## 3. Design

**Figure 1** — [Architecture: evaluator ↔ serve container (WebSocket) ↔ agent loop; tools (bash, write_file, ledger,
finish, apps_search/apps_call) acting in the task container; the checklist, status line, safety net and finish gate
as harness-side components. One diagram, boxes and arrows.]

### 3.1 Survey and checklist before the first model call

Before the model is called, the harness lists the project files and the tools installed in the task container,
finds the deliverable paths named in the instruction, and reads the structure of the project's template files with
a standard-library script run inside the container: each workbook's sheets with their header rows, each document's
headings. Sheets the instruction names next to a deliverable are added. The result is placed in the opening
message as a checklist, and the model is asked to plan one ledger line per item (which sources supply it, how it
will be computed). Nothing here is task-specific: the rules are "templates and the instruction define the
structure", which holds for any task that ships templates.

### 3.2 The ledger

The model keeps its notes through a `ledger` tool that replaces the previous version. The newest ledger is shown
again whenever old turns are summarised, so a model with a small context window can work for hours without losing
the requirements. Superseded ledger copies in the history are shrunk first.

### 3.3 Compute in the container, keep the context small

All calculation runs as scripts in the task container. Long tool output is saved under a scratch folder in the
container and only its head and tail enter the conversation, with the path to read more. The conversation is
append-only between compactions, so the provider's prompt cache (or a local server's KV cache) covers everything
already sent; [cache hit rate from the runs]. When the context fills, old tool output shrinks to a pointer, then old
turns are summarised; the summary is asked to list the files already read and what each gave, and the list of still
empty checklist items is appended to it.

### 3.4 Status line and stall control

Every tool result ends with one harness line: minutes left (and, for slow models, the number of model calls that
fit), deliverables still missing, and once a first version exists, the checklist state, e.g.
`[checklist: 5 of 14 sheets/sections hold content; still empty: …]`. A sheet with only its header row, or no more
rows than its template, counts as empty; so does a document heading with no text under it. If several replies pass
without a newly filled item, the harness tells the model to stop reading and fill the next empty item, naming its
columns. A read-only command that the model already ran gets a note to use the ledger instead.

### 3.5 Time

The harness measures the wall time of each model call. The request to close (complete every file and finish) comes
at the later of a fixed margin and four typical calls before the end; the push for a first version of every
deliverable comes at 30 % of the budget or when fewer than 15 calls remain. The last minutes are reserved for the
harness itself.

### 3.6 Safety net and format repair

If a deliverable is still missing at the push, the harness writes a placeholder at the exact path: for a zip, each
named member is taken from the newest file the model wrote under that name, else from the project's template of
that name, else written as a minimal file of the right format. After each step it re-packs the model's newer files.
A file whose content does not match its extension (for example comma-separated text saved as `.xlsx`) is converted
to a real file of that format. A deliverable the model wrote itself is never replaced.

### 3.7 Finish gate

`finish` is a gate, not an exit. The harness opens each named deliverable in the container (exists, changed during
the task, parses; lists the members of a zip) and adds every still-empty checklist item as a problem. The model then
audits its work as a reviewer for a fixed number of rounds (more when problems were found): quote the value that
answers each requirement, check units, names and format, and recompute the key results by an independent method.

### 3.8 Model calls

Streaming Chat Completions with retries. Provider-specific fields of tool calls (such as thought signatures) are
kept and sent back unchanged. HTTP 429 is retried after the provider's `Retry-After` or `retryDelay`; an optional
minimum gap between calls keeps a requests-per-minute limit on the client side. The harness reads only the
`MODEL_*` variables, so it runs unchanged on any of the sponsored models.

## 4. Results on the dev set

Models used locally (competition rules require naming them): [Gemma 4 26B A4B, 3-bit, llama.cpp on a shared 4-core
CPU — protocol and safety-net tests only]; [Gemini model on the Google AI Studio free tier — scored runs]. Final
evaluation model: [google-cloud/<id> declared in submission.yaml].

| Run | Model | Tasks | Mean score | Valid deliverables | Notes |
|---|---|---|---|---|---|
| [date] | [model] | [n] | [x.xxx] | [k of n] | [ ] |

**Figure 2** — [One dev run over time: number of checklist items holding content (y) against model call (x), with
the push, stall prompts, compactions and the closing request marked. Shows whether the checklist moves the model
from reading to writing.]

**Figure 3** — [Per-task outcome on the dev set by failure class (no file / unreadable file / header-only sheets /
graded content), before and after the checklist; bars per class, counts of tasks.]

[Paragraph: what changed between the first and the last harness version, with numbers. Keep the early zeros: the
first runs on a CPU model scored 0.0 on every task (no file in time, then an unreadable workbook, then a readable
workbook with 9 of 11 sheets empty).]

## 5. What did not work, and limits

- A slow model (0.1–4 output tokens/s on a shared CPU) cannot finish these tasks in the budget: [calls per task].
  The time logic keeps a valid file on disk but cannot add engineering content.
- No image input: drawings are read through text extraction (PDF text, DXF entities) only. [Effect on tasks whose
  inputs are images.]
- The checklist is only as good as the templates and the instruction's wording; tasks without templates fall back
  to the generic checks (empty sheets, empty sections). [How many dev tasks have templates.]
- [Anything found in the final dev runs.]

## 6. Reproducing

Repository: [URL]. `submission.yaml` declares the model and settings; `uv run python -m kit check <entry>`,
`uv run python eval/run.py <entry>` and `uv run python -m kit artifacts <entry>` reproduce the dev artifacts in
`artifacts/`. All harness code is our own (Apache-2.0); it depends only on `httpx` and `websockets`.
