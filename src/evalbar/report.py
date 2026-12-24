"""Aggregate a run, render it for the terminal, and read/write JSON run files."""

from __future__ import annotations

import io
import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

from rich.console import Console, Group
from rich.table import Table
from rich.text import Text

from .runner import CaseResult, RunResult
from .trace import LLMCall

_MAX_IDS = 10


@dataclass(frozen=True)
class ScorerSummary:
    n: int
    passed: int
    mean: float

    @property
    def pass_rate(self) -> float:
        return self.passed / self.n if self.n else 0.0


@dataclass(frozen=True)
class Summary:
    name: str
    n_cases: int
    repeats: int
    case_pass_rates: dict[str, float]  # share of a case's repeats that passed every scorer
    n_errors: int
    scorers: dict[str, ScorerSummary]
    llm_calls: int
    retries: int
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float
    cost_per_case: float  # full price: cached calls included, so a cached run is not reported as free
    n_unpriced_cases: int
    judge_calls: int
    judge_cost_usd: float
    cached_calls: int  # the counts, tokens and costs above cover live calls only
    saved_tokens: int
    saved_cost_usd: float
    latency_p50_s: float
    latency_p95_s: float
    llm_latency_p50_s: float | None  # None when no case made only live model calls
    llm_latency_p95_s: float | None

    @property
    def flaky_cases(self) -> list[str]:
        """Cases that passed some repeats and failed others."""
        return [case_id for case_id, rate in self.case_pass_rates.items() if 0 < rate < 1]


def summarize(run: RunResult) -> Summary:
    pipeline_calls = [call for case in run.cases for call in case.trace.pipeline_calls]
    judge_calls = [call for case in run.cases for call in case.trace.judge_calls]
    live = [call for call in pipeline_calls if not call.cached]
    live_judge = [call for call in judge_calls if not call.cached]
    cached = [call for call in pipeline_calls + judge_calls if call.cached]
    scorers = {}
    for name in run.scorer_names:
        scores = [score for case in run.cases for score in case.scores if score.name == name]
        scorers[name] = ScorerSummary(
            n=len(scores),
            passed=sum(score.passed for score in scores),
            mean=sum(score.value for score in scores) / len(scores) if scores else 0.0,
        )
    latencies = sorted(case.latency_s for case in run.cases)
    llm_latencies = live_llm_latencies(run.cases)
    return Summary(
        name=run.name,
        n_cases=len(run.cases) // run.repeats,
        repeats=run.repeats,
        case_pass_rates={case_id: sum(not case.failed for case in repeats) / len(repeats)
                         for case_id, repeats in by_case_id(run.cases).items()},
        n_errors=sum(case.error is not None for case in run.cases),
        scorers=scorers,
        llm_calls=len(live),
        retries=sum(case.retries for case in run.cases),
        prompt_tokens=sum(call.prompt_tokens for call in live),
        completion_tokens=sum(call.completion_tokens for call in live),
        cost_usd=_known_cost(live),
        cost_per_case=_known_cost(pipeline_calls) / (len(run.cases) or 1),
        n_unpriced_cases=sum(
            1 for case in run.cases if case.trace.pipeline_calls and case.trace.cost_usd is None
        ),
        judge_calls=len(live_judge),
        judge_cost_usd=_known_cost(live_judge),
        cached_calls=len(cached),
        saved_tokens=sum(call.prompt_tokens + call.completion_tokens for call in cached),
        saved_cost_usd=_known_cost(cached),
        latency_p50_s=percentile(latencies, 0.50),
        latency_p95_s=percentile(latencies, 0.95),
        llm_latency_p50_s=percentile(llm_latencies, 0.50) if llm_latencies else None,
        llm_latency_p95_s=percentile(llm_latencies, 0.95) if llm_latencies else None,
    )


def by_case_id(cases: Iterable[CaseResult]) -> dict[str, list[CaseResult]]:
    """Group a run's entries by case: one entry each, or one per repeat."""
    groups: dict[str, list[CaseResult]] = {}
    for case in cases:
        groups.setdefault(case.case_id, []).append(case)
    return groups


def live_llm_latencies(cases: Iterable[CaseResult]) -> list[float]:
    """Sorted time each case spent inside model calls: no rate-limit waits, no local work.

    Cases with a cached call are left out, because reading a file says nothing about the model's speed.
    """
    return sorted(case.trace.llm_latency_s for case in cases
                  if case.trace.pipeline_calls and not any(call.cached for call in case.trace.pipeline_calls))


def _known_cost(calls: Iterable[LLMCall]) -> float:
    return sum(call.cost_usd or 0.0 for call in calls)


def report_renderable(run: RunResult, max_failures: int = 15) -> Group:
    summary = summarize(run)
    parts: list = []

    header = Text()
    header.append(f"evalbar run: {run.name}", style="bold")
    header.append(f"  {case_count(summary)}, {summary.n_errors} errors, started {run.started_at}")
    parts.append(header)
    if run.metadata:
        parts.append(Text("  " + ", ".join(f"{key}={value}" for key, value in run.metadata.items()), style="dim"))

    scores = Table(title="Scores", title_justify="left")
    repeated = summary.repeats > 1
    for column in ("scorer", "scored" if repeated else "cases", "passed", "pass rate", "mean"):
        scores.add_column(column, justify="left" if column == "scorer" else "right", no_wrap=True)
    for name, scorer in summary.scorers.items():
        scores.add_row(name, str(scorer.n), str(scorer.passed), f"{scorer.pass_rate:.1%}", f"{scorer.mean:.3f}")
    parts.append(scores)
    if repeated:
        parts += _pass_rate_parts(summary, max_failures)

    usage = Table(title="Usage", title_justify="left")
    usage.add_column("metric")
    usage.add_column("value", justify="right")
    usage.add_row("LLM calls", str(summary.llm_calls))
    usage.add_row("retries", str(summary.retries))
    usage.add_row("prompt tokens", f"{summary.prompt_tokens:,}")
    usage.add_row("completion tokens", f"{summary.completion_tokens:,}")
    usage.add_row("cost (list price)", format_cost(summary.cost_usd))
    usage.add_row("cost per case" + (", one repeat" if repeated else ""), format_cost(summary.cost_per_case))
    if summary.judge_calls:
        usage.add_row("judge calls", str(summary.judge_calls))
        usage.add_row("judge cost (not in cost above)", format_cost(summary.judge_cost_usd))
    if summary.cached_calls:
        usage.add_row("cached calls", str(summary.cached_calls))
        usage.add_row("saved by cache", f"{format_cost(summary.saved_cost_usd)}, {summary.saved_tokens:,} tokens")
    usage.add_row("case latency p50 / p95", f"{summary.latency_p50_s:.2f}s / {summary.latency_p95_s:.2f}s")
    usage.add_row("LLM latency p50 / p95",
                  f"{format_latency(summary.llm_latency_p50_s)} / {format_latency(summary.llm_latency_p95_s)}")
    parts.append(usage)
    cached_cases = [case_label(case, run.repeats) for case in run.cases if case.cached]
    if cached_cases:
        parts.append(Text(f"cached cases ({len(cached_cases)}): {format_ids(cached_cases)}", style="dim"))
    if summary.n_unpriced_cases:
        parts.append(Text(f"{summary.n_unpriced_cases} case(s) had no known price; cost excludes them.",
                          style="yellow"))

    failures = [
        (case_label(case, run.repeats), score.name, score.reason)
        for case in run.cases
        if case.error is None
        for score in case.scores
        if not score.passed
    ]
    errors = [(case_label(case, run.repeats), case.error) for case in run.cases if case.error is not None]
    if failures:
        table = Table(title=f"Failures ({len(failures)})", title_justify="left")
        table.add_column("case")
        table.add_column("scorer")
        table.add_column("reason", overflow="fold")
        for case_id, name, reason in failures[:max_failures]:
            table.add_row(case_id, name, reason)
        parts.append(table)
        if len(failures) > max_failures:
            parts.append(Text(f"... {len(failures) - max_failures} more in the run file", style="dim"))
    if errors:
        table = Table(title=f"Errors ({len(errors)})", title_justify="left")
        table.add_column("case")
        table.add_column("error", overflow="fold")
        for case_id, error in errors[:max_failures]:
            table.add_row(case_id, error or "")
        parts.append(table)
    return Group(*parts)


def _pass_rate_parts(summary: Summary, max_rows: int) -> list:
    unsteady = sorted(((rate, case_id) for case_id, rate in summary.case_pass_rates.items() if rate < 1),
                      key=lambda item: item[0])
    parts: list = []
    if unsteady:
        table = Table(title=f"Pass rate per case ({summary.repeats} repeats)", title_justify="left")
        for column in ("case", "passed", "pass rate", ""):
            table.add_column(column, justify="right" if "pass" in column else "left")
        for rate, case_id in unsteady[:max_rows]:
            table.add_row(case_id, f"{round(rate * summary.repeats)}/{summary.repeats}", f"{rate:.0%}",
                          "flaky" if rate else "always fails")
        parts.append(table)
        if len(unsteady) > max_rows:
            parts.append(Text(f"... {len(unsteady) - max_rows} more in the run file", style="dim"))
    steady = summary.n_cases - len(unsteady)
    parts.append(Text(f"{steady} of {summary.n_cases} cases passed every repeat"))
    if summary.flaky_cases:
        parts.append(Text(f"flaky cases ({len(summary.flaky_cases)}): {format_ids(summary.flaky_cases)}",
                          style="yellow"))
    return parts


def case_count(summary: Summary) -> str:
    return f"{summary.n_cases} cases" + (f" x {summary.repeats} repeats" if summary.repeats > 1 else "")


def case_label(case: CaseResult, repeats: int) -> str:
    return f"{case.case_id} #{case.repeat}" if repeats > 1 else case.case_id


def render(run: RunResult, width: int | None = None, max_failures: int = 15) -> str:
    """The terminal report as plain text."""
    console = Console(file=io.StringIO(), width=width or 120, record=True, color_system=None)
    console.print(report_renderable(run, max_failures))
    return console.export_text()


def save_run(run: RunResult, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(run.to_dict(), indent=2, ensure_ascii=False, default=repr) + "\n",
                    encoding="utf-8")
    return path


def load_run(path: str | Path) -> RunResult:
    return RunResult.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def format_ids(case_ids: Sequence[str]) -> str:
    if not case_ids:
        return "-"
    shown = ", ".join(case_ids[:_MAX_IDS])
    return shown if len(case_ids) <= _MAX_IDS else f"{shown} (+{len(case_ids) - _MAX_IDS} more)"


def format_cost(usd: float) -> str:
    return f"${usd:.4f}" if usd >= 0.01 or usd == 0 else f"${usd:.6f}"


def format_latency(seconds: float | None) -> str:
    return "n/a" if seconds is None else f"{seconds:.2f}s"


def percentile(sorted_values: list[float], fraction: float) -> float:
    if not sorted_values:
        return 0.0
    position = (len(sorted_values) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(sorted_values) - 1)
    return sorted_values[lower] + (sorted_values[upper] - sorted_values[lower]) * (position - lower)
