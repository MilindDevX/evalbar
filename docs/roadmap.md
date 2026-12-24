# evalbar roadmap

## Shipped in 0.2.0

| Feature | What it added |
|---|---|
| Case selection | `evalbar run --only ID` and `--only-failed RUN_FILE`. |
| Retries | Rate limits, server errors and timeouts are retried with backoff (`Eval(max_retries=3)`); the count is in the report and the run file. |
| Parallel cases | `evalbar run --workers N`, with one rate limit shared by all workers. |
| Response cache | `evalbar run --cache` and `evalbar cache clear`; cached tokens and cost are reported as saved. |
| Repeats | `evalbar run --repeat N` with pass rates per case and flaky cases; `evalbar diff` compares pass rates. |
| GitHub Action | Posts the run diff as a pull request comment and updates it on later pushes. |

## Shipped in 0.1.0

| Milestone | Shipped | What it added |
|---|---|---|
| M1 Core harness | 2026-10-22 | Dataset loader (JSONL, YAML), runner with per-case tracing, the exact, contains, regex and JSON-schema scorers, terminal report, JSON run file, `evalbar run` and `evalbar show`. |
| M2 Diff and CI gate | 2026-10-22 | `evalbar diff a.json b.json` with per-scorer, cost and latency changes and the ids of cases that flipped; `--fail-on-drop` and `--max-cost-increase` exit 1; a GitHub Actions template in `examples/ci/evalbar-gate.yml`; this repo's own CI. |
| M3 Judge, retrieval, HTML | 2026-10-23 | `llm_judge` (JSON verdict, judge cost traced apart from the pipeline's), `recall_at_k`, `evalbar html` for a single self-contained report, and the RAG example. |
| M4 Release | 2026-10-23 | 0.1.0 on PyPI through trusted publishing, and the [FeedbackOS case study](case-study-feedbackos.md). |

## Later

Not scheduled:

- Async execution
- A pytest plugin
- Dataset versioning
- Multi-turn conversation cases
