"""Run a pipeline over a dataset, one trace per case."""

from __future__ import annotations

import contextvars
import importlib.metadata
import platform
import threading
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from typing import Any

from .cache import ResponseCache
from .dataset import Case
from .llm import CallSettings, call_settings
from .scorers import Score, ScoreFn, Scorer, as_scorer
from .trace import Trace

SCHEMA_VERSION = 1


@dataclass
class Eval:
    name: str
    pipeline: Callable[[Any], Any]
    dataset: Sequence[Case]
    scorers: Sequence[Scorer | ScoreFn]
    min_interval_s: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)
    max_retries: int = 3  # per model call, for rate limits, server errors and timeouts

    def __post_init__(self) -> None:
        if self.max_retries < 0:
            raise ValueError(f"max_retries must be 0 or more, got {self.max_retries}")
        self.scorers = [as_scorer(scorer) for scorer in self.scorers]
        seen: set[str] = set()
        for scorer in self.scorers:
            if scorer.name in seen:
                raise ValueError(f"duplicate scorer name '{scorer.name}'; pass name= to tell them apart")
            seen.add(scorer.name)


@dataclass
class CaseResult:
    case_id: str
    input: Any
    expected: dict[str, Any]
    output: Any
    error: str | None
    latency_s: float
    trace: Trace
    scores: list[Score]
    metadata: dict[str, Any] = field(default_factory=dict)
    repeat: int = 1  # 1 for the first time the case ran, 2 for the second, ...

    @property
    def retries(self) -> int:
        return self.trace.retries

    @property
    def cached(self) -> bool:
        return self.trace.cached

    @property
    def failed(self) -> bool:
        """The pipeline crashed, or at least one scorer did not pass."""
        return self.error is not None or any(not score.passed for score in self.scores)

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "repeat": self.repeat,
            "input": self.input,
            "expected": self.expected,
            "metadata": self.metadata,
            "output": self.output,
            "error": self.error,
            "latency_s": self.latency_s,
            "trace": self.trace.to_dict(),
            "scores": [score.__dict__ for score in self.scores],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CaseResult:
        return cls(
            case_id=data["case_id"],
            repeat=data.get("repeat", 1),
            input=data["input"],
            expected=data["expected"],
            metadata=data.get("metadata", {}),
            output=data["output"],
            error=data["error"],
            latency_s=data["latency_s"],
            trace=Trace.from_dict(data["trace"]),
            scores=[Score(**score) for score in data["scores"]],
        )


@dataclass
class RunResult:
    name: str
    started_at: str
    finished_at: str
    scorer_names: list[str]
    cases: list[CaseResult]
    metadata: dict[str, Any] = field(default_factory=dict)
    environment: dict[str, str] = field(default_factory=dict)
    repeats: int = 1  # how many times each case ran; `cases` has one entry per repeat

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "name": self.name,
            "repeats": self.repeats,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "scorer_names": self.scorer_names,
            "metadata": self.metadata,
            "environment": self.environment,
            "cases": [case.to_dict() for case in self.cases],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RunResult:
        version = data.get("schema_version")
        if version != SCHEMA_VERSION:
            raise ValueError(f"unsupported run file schema_version {version!r} (expected {SCHEMA_VERSION})")
        return cls(
            name=data["name"],
            started_at=data["started_at"],
            finished_at=data["finished_at"],
            scorer_names=list(data["scorer_names"]),
            cases=[CaseResult.from_dict(case) for case in data["cases"]],
            metadata=data.get("metadata", {}),
            environment=data.get("environment", {}),
            repeats=data.get("repeats", 1),
        )


def run(
    evaluation: Eval,
    *,
    limit: int | None = None,
    workers: int = 1,
    repeat: int = 1,
    cache: ResponseCache | None = None,
    on_case: Callable[[CaseResult], None] | None = None,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> RunResult:
    """Run every case. Pipeline exceptions become case errors, never crashes.

    With workers > 1, cases run in a thread pool, so the pipeline and scorers must be
    thread-safe. Results keep dataset order; on_case is called on this thread as cases finish.
    With a cache, model calls it already holds are answered from disk.
    """
    if workers < 1:
        raise ValueError(f"workers must be 1 or more, got {workers}")
    if repeat < 1:
        raise ValueError(f"repeat must be 1 or more, got {repeat}")
    cases = list(evaluation.dataset)[:limit] if limit is not None else list(evaluation.dataset)
    started_at = _now()
    limiter = _RateLimiter(evaluation.min_interval_s, clock, sleep if workers == 1 else None)

    def run_one(job: tuple[Case, int]) -> CaseResult:
        case, nth = job
        started = limiter.wait()
        with call_settings(CallSettings(max_retries=evaluation.max_retries, sleep=sleep, cache=cache, repeat=nth)):
            result = _run_case(evaluation, case, nth)
        calls = result.trace.llm_calls
        if calls and all(call.cached for call in calls):
            limiter.give_back(started)
        return result

    jobs = [(case, nth) for case in cases for nth in range(1, repeat + 1)]
    report_progress = on_case or (lambda result: None)
    if workers == 1:
        results = []
        for job in jobs:
            results.append(run_one(job))
            report_progress(results[-1])
    else:
        results = _run_in_pool(run_one, jobs, workers, report_progress)

    return RunResult(
        name=evaluation.name,
        started_at=started_at,
        finished_at=_now(),
        scorer_names=[scorer.name for scorer in evaluation.scorers],
        cases=results,
        metadata=dict(evaluation.metadata),
        environment=_environment(),
        repeats=repeat,
    )


def _run_in_pool(run_one: Callable[[tuple[Case, int]], CaseResult], jobs: list[tuple[Case, int]], workers: int,
                 report_progress: Callable[[CaseResult], None]) -> list[CaseResult]:
    pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="evalbar")
    try:
        # Threads start with empty context variables; copy the caller's, as a sequential run would see them.
        futures = [pool.submit(contextvars.copy_context().run, run_one, job) for job in jobs]
        for future in as_completed(futures):
            report_progress(future.result())
        return [future.result() for future in futures]
    finally:
        # After Ctrl-C, do not go on paying for cases that have not started.
        pool.shutdown(wait=False, cancel_futures=True)


class _RateLimiter:
    """Keep case starts at least interval_s apart, across all workers."""

    def __init__(self, interval_s: float, clock: Callable[[], float],
                 sleep: Callable[[float], None] | None) -> None:
        self._interval_s, self._clock = interval_s, clock
        self._sleep = sleep  # None with parallel workers: they wait on the condition, so give_back() can wake them
        self._changed = threading.Condition()
        self._last_start: float | None = None

    def wait(self) -> float | None:
        """Block until a case may start, and return its start time."""
        if self._interval_s <= 0:
            return None
        with self._changed:
            while self._last_start is not None:
                remaining = self._interval_s - (self._clock() - self._last_start)
                if remaining <= 0:
                    break
                if self._sleep is not None:
                    self._sleep(remaining)
                    break
                self._changed.wait(remaining)
            self._last_start = self._clock()
            return self._last_start

    def give_back(self, started: float | None) -> None:
        """The case that started then never reached the provider, so the next one need not wait for it."""
        with self._changed:
            if started is not None and started == self._last_start:
                self._last_start = None
                self._changed.notify_all()


def _run_case(evaluation: Eval, case: Case, repeat: int) -> CaseResult:
    output: Any = None
    error: str | None = None
    started = time.perf_counter()
    with Trace() as trace:
        try:
            output = evaluation.pipeline(case.input)
        except Exception as exc:
            # Spans recorded before the failure stay on the trace: a failed call still cost money.
            error = f"{type(exc).__name__}: {exc}"
    latency_s = time.perf_counter() - started

    with trace.recording_as("judge"):
        scores = _score(evaluation, case, output, error)

    return CaseResult(
        case_id=case.id,
        input=case.input,
        expected=case.expected,
        output=output,
        error=error,
        latency_s=latency_s,
        trace=trace,
        scores=scores,
        metadata=case.metadata,
        repeat=repeat,
    )


def _score(evaluation: Eval, case: Case, output: Any, error: str | None) -> list[Score]:
    scores: list[Score] = []
    for scorer in evaluation.scorers:
        if error is not None:
            if scorer.applies(case):
                scores.append(Score(name=scorer.name, value=0.0, passed=False, reason="pipeline error"))
            continue
        try:
            score = scorer(output, case)
        except Exception as exc:
            score = Score(name=scorer.name, value=0.0, passed=False,
                          reason=f"scorer error: {type(exc).__name__}: {exc}")
        if score is not None:
            # Reports group by scorer name, so a custom scorer cannot rename its scores.
            scores.append(replace(score, name=scorer.name))
    return scores


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _environment() -> dict[str, str]:
    env = {"python": platform.python_version()}
    for package in ("evalbar", "litellm"):
        try:
            env[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            env[package] = "unknown"
    return env
