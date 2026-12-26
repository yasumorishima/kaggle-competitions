d145e525431728a9e936ada4f00abe4e0f0494ea (commit SHA)
**Repo:** https://github.com/yasumorishima/ple-ledger-harness
**Primary model_api:** google-cloud/gemini-4-hydrogen (declared in `submission.yaml`; not run by us, see below)
**Other models tested:** Gemma 4 26B A4B, 3-bit quantised, llama.cpp on a shared 4-core CPU (local, open weights)
**Dev score (29 tasks):** 0.002, measured without any model: the sum of rewards over the 12 auto-graded tasks (0.059) divided by 29, with the 17 judge-graded tasks counted as 0 because they were not graded.
**Judge configuration:** none. We used no model API, so the 17 tasks graded by an LLM judge (rubric and checks-plus-judge) were not graded locally and are absent from `artifacts/` (they count as 0 in the dev score).

## Key findings

Ledger harness is a single-agent loop written from scratch (Python, `httpx` and `websockets` only) that speaks the kit's serve protocol directly. It keeps a **ledger** of requirements, facts and open items that survives context compaction; it derives a **deliverable checklist** from the instruction and the project templates and reports every turn which sheets and sections are still empty; and **no task ends without a deliverable in the right format**. We decided not to send task data to any hosted model, so we have no score from a capable model: every model run used a small open model on a CPU and scored 0.0. What we did measure is how far the harness's own output gets through the organiser's graders, run locally: on the 12 auto-graded dev tasks, the grader runs to completion on 8 and 3 mark the output valid without any model. The main lessons, for readers outside construction engineering:

1. On these tasks a model fails on file mechanics long before engineering skill is tested: no file written in time, a spreadsheet that is really comma-separated text, sheets left with only their header row.
2. A grader's "valid" flag is not a format check: on 7 of 12 auto-graded tasks it already depends on content, so placeholders alone cannot pass.
3. One format error zeroes a whole package: one mislabelled workbook made the grader reject every file in the zip.

## 1. Insights & Failures

### 1.1 Failure Breakdown

The tasks are long professional assignments: many project documents of mixed formats, a budget of six hours, and deliverables that are structured files (workbooks with fixed sheets and columns, reports, drawings, scripts), graded by deterministic checks, by an LLM judge against a rubric, or both. Figure 3 classifies all 29 dev tasks by discipline and by the furthest grading stage reached by the harness without a model, after the fixes in 1.2. Model runs are marked M.

![Figure 3](figs/fig3_failures.png)

The failure classes we observed, each with a real dev-task case:

- **Reading until time runs out** (the opposite of a premature finish): three CPU runs (wind, roof, seismic) wrote no file within their budget; one made 20 model calls in six hours.
- **Wrong file type**: the model saved comma-separated text under a `.xlsx` name; the grader could not open the package (mv-conveyance-study, run 1).
- **Structurally valid, empty content**: 9 of 11 required sheets held only their header row (mv-conveyance-study, run 2), so every graded item scored 0.
- **Project stub left in place**: two routing tasks ship a stub script at the deliverable path; the grader refuses it and only real work replaces it.
- **Pattern names written literally**: one task asks for one file per item of a list; the harness wrote the pattern itself, and the grader found 2 of 8 files.
- **Content checks**: on 7 tasks the grader reads every file and stops at a content check that only a model can pass.

The template's other classes (drawing misread, code-clause error, unit mismatch, solver non-convergence) need a model that produces engineering content; no run of ours got that far, so we cannot report them. Two dev tasks give their inputs mainly as images, and the harness reads drawings only through text extraction.

### 1.2 Ablations

All rows are graded with the organiser's grader. The first three rows are one controlled sweep: the same 12 tasks, no model, harness before and after three fixes applied together; each of the first two changes is traced to the single task it moved. The third fix (reporting a project stub to the model as not yet written) changes only what a model is told, so it has no effect without a model. The last row compares two separate CPU-model runs of one task: one observation, not a controlled test.

| Change | Measure | Before | After |
|---|---|---|---|
| Detect deliverables named as plain paths, not only in backticks | deliverable path detected (12 tasks) | 11 | 12 |
| Expand file-name patterns into one file per item; read sheet lists given as tables | grader locates all files (heat-rejection-life-cycle-cost) | 2 of 8 | 8 of 8 |
| All three fixes together | grader status `ok` / valid / mean reward (12 tasks) | 8 / 3 / 0.005 | 8 / 3 / 0.005 |
| Format repair (convert a mislabelled file into its real format) | mv-conveyance-study, CPU model: valid / reward | 0 / 0.0 | 1 / 0.0 |

The fixes move files past structural gates but not the score: structure is necessary, never sufficient. Ideas that did not work: time pushes (a request to write at 30 % of the budget) did not make the slow model write content; placeholders built from templates pass format gates but earned reward on one task only (0.059, from template content); running seven tasks in parallel on GitHub Actions hit the account's job limit and was cancelled before grading.

## 2. Architecture & Reasoning

![Figure 1](figs/fig1_architecture.png)

Figure 1 shows the parts; the blue ones never depend on the model.

- **Survey and checklist.** Before the first model call the harness lists project files and tools, finds the deliverable paths in the instruction, and reads each template's sheets and header rows and each document's headings. The result opens the conversation as a checklist.
- **Ledger.** The model keeps its notes through a `ledger` tool; the newest ledger is shown again whenever old turns are summarised, so requirements survive hours of work.
- **Small context.** Calculations run as scripts in the task container; long tool output is saved to a scratch folder and only its head and tail enter the conversation. The conversation is append-only between compactions, so a prompt cache covers everything already sent.
- **Status line and stall push.** Every tool result ends with minutes and model calls left, deliverables still missing or still stubs, and `n of m` checklist items holding content. A sheet with only its header row counts as empty. After 10 replies without a newly filled item, the harness names the next empty item and its columns.
- **Time.** The harness measures each model call; the push for a first version comes at 30 % of the budget or when fewer than 15 calls remain, and the closing request four typical calls before the end.
- **Safety net and format repair.** If a deliverable is missing at the push, the harness writes a placeholder at the exact path (from the model's newest file, else the template, else a minimal file of the right format), re-packs the model's newer files after each step, and converts a file whose content does not match its extension. A file the model wrote is never replaced.
- **Finish gate.** `finish` opens each deliverable (exists, changed, parses, not a stub) and lists empty checklist items as problems; the model then audits its work as a reviewer for two rounds, or four if problems were found.

The harness reads only the `MODEL_*` variables and uses no provider-specific API. For model names containing "gemini" it sets a 250k-token working context and sends thought signatures back unchanged.

**Walk-through: mv-conveyance-study** (electrical; a conveyance study for a site's medium-voltage distribution, i.e. how the site's medium-voltage feeders are routed and carried). A qualified engineer would typically read the site layout and the distribution diagram, list each feeder with its load and route, size cables and their raceway from code tables (current capacity, derating, fill), compare route alternatives on cost and constructability, and record findings and assumptions in the required workbook, checking units throughout. In run 2 (CPU model, GitHub Actions, 189 steps, 844k tokens) the harness surveyed the project, found the zip deliverable and the 11 sheets its template requires, and kept a ledger while the model read the documents. Where the process held: the model wrote a workbook and a short report; format repair was in place and the grader opened the package and marked it valid. Where it cut corners: the model spent most of its budget reading, filled two sheets (7 and 34 rows), and left 9 sheets with headers only, so every graded item scored 0. The skill that decided the outcome was not cable sizing but completeness of structured output; the engineering judgement never reached the grader. This run motivated the checklist and the stall push, which were added afterwards and have not yet been run with a model on this task.

## 3. Cross-Model Generalizability

Both rows use the organiser's graders, run locally; the model runs span harness versions (seismic used an earlier harness, mv-conveyance-study run 1 had no format repair). Tasks not run count as 0 in the 29-task mean.

| Configuration | Tasks run (of 29) | Graded runs | Valid runs | Mean reward, tasks run | Mean reward, 29 tasks | Model tokens per run | Notes |
|---|---|---|---|---|---|---|---|
| No model (harness safety net only) | 12 | 12 | 3 | 0.005 | 0.002 | 0 | judge-graded 17 not run |
| Gemma 4 26B A4B, 3-bit, CPU | 6 | 7 | 1 | 0.000 | 0.000 | median 142k (13k to 844k) | 5 local runs, 2 on GitHub Actions; 3 wrote no file |

We did not run the final model, google-cloud/gemini-4-hydrogen, or any other sponsored model, because we decided not to send task data to any hosted model API. With one model family and every model run at 0.0, we cannot say which changes help across models; format repair helped the one model on the one task where it was tested.

## 4. Efficiency & Scaling

![Figure 2](figs/fig2_score_cost.png)

Figure 2 plots each graded run's reward against its model tokens (input including cache hits, plus output), the one cost measure recorded for every run; wall-clock time is missing for one run. The no-model runs cost 0 tokens and about 4 minutes of CPU per task (47 minutes for the 12 tasks). The CPU model runs cost 13k to 844k tokens and 3.1 to 6 hours each, at 0.09 to 2.2 output tokens per second averaged over each run (no time for run 2). There is no plateau to mark: reward is 0.0 at every token count we measured, so the curve is flat at zero, not saturated. The only measured headroom statement is the gap itself: 0.002 over 29 tasks without a model, against the 0.138 mean the prize requires on the hidden tasks; how much of it a capable model closes is unmeasured.

## 5. Reproducibility

The repository holds the harness (`submission.yaml`, `serve.py`, `harness.py`), an offline test with synthetic files (`pip install -r requirements.txt`, then `python3 tests/test_net.py`), and `artifacts/`: the no-model outputs for the auto-graded dev tasks. `uv run python -m kit artifacts <entry>` exits 0 (9 of 29 tasks usable, 3 empty, 17 missing: the judge-graded tasks, which `eval/run.py` cannot write without a judge model). `uv run python -m kit check <entry>` builds the harness and passes the smoke and MCP tasks and ends `ready to submit` (run on this commit with a scripted local stand-in for the model, since we call no model API; its only warning is the 17 missing tasks). `uv run python eval/run.py <entry>` reruns the dev set. All harness code is our own (Apache-2.0).
