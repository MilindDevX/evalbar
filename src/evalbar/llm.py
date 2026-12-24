"""Traced LLM calls through LiteLLM."""

from __future__ import annotations

import os
import random
import time
import warnings
from collections import Counter
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any

# Use the price table bundled with the installed LiteLLM instead of fetching the latest one
# at import time: runs stay reproducible, and the run file records the LiteLLM version.
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

import litellm  # noqa: E402

from .cache import ResponseCache  # noqa: E402
from .trace import record_llm_call, record_retry

_MAX_WAIT_S = 60.0


@dataclass(frozen=True)
class CallSettings:
    """How completion() behaves while the runner works on one case. Make a new one per case."""

    max_retries: int = 0
    sleep: Callable[[float], None] = time.sleep
    cache: ResponseCache | None = None
    repeat: int = 1  # which repeat of the case this is; each has its own cached answers
    seen: Counter[str] = field(default_factory=Counter)  # identical requests made so far in this case


_settings: ContextVar[CallSettings | None] = ContextVar("evalbar_call_settings", default=None)


@contextmanager
def call_settings(settings: CallSettings) -> Iterator[None]:
    token = _settings.set(settings)
    try:
        yield
    finally:
        _settings.reset(token)


def completion(**kwargs: Any) -> Any:
    """Call litellm.completion with the same arguments and record usage, latency and cost.

    Cost comes from LiteLLM's price table (list price). A model with no known price is
    recorded as None so reports never treat it as free.

    Inside `evalbar run`, rate limits, server errors and timeouts are retried (see
    Eval.max_retries). Outside a run this is a plain litellm.completion call.
    """
    settings = _settings.get()
    key = _cache_key(kwargs, settings)
    started = time.perf_counter()
    hit = settings.cache.get(key) if key else None
    if hit:
        response, cost_usd = hit
        latency_s = time.perf_counter() - started
    else:
        response, latency_s = _call_with_retries(kwargs, settings) if settings else _timed_call(kwargs)
        cost_usd = _cost(response)
        if key:
            settings.cache.put(key, response, cost_usd)

    usage = getattr(response, "usage", None)
    record_llm_call(
        model=str(kwargs.get("model", getattr(response, "model", "unknown"))),
        prompt_tokens=int(getattr(usage, "prompt_tokens", 0) or 0),
        completion_tokens=int(getattr(usage, "completion_tokens", 0) or 0),
        latency_s=latency_s,
        cost_usd=cost_usd,
        cached=hit is not None,
    )
    return response


def _cache_key(kwargs: dict[str, Any], settings: CallSettings | None) -> str | None:
    if settings is None or settings.cache is None or kwargs.get("stream"):
        return None  # a stream is consumed by the pipeline as it arrives, so there is nothing to store
    try:
        request = settings.cache.key(kwargs)
        # A pipeline that asks the same thing twice (say, to take a vote) wants two answers, and
        # repeats that shared one answer would make every case look stable.
        settings.seen[request] += 1
        return settings.cache.key(kwargs, occurrence=settings.seen[request], repeat=settings.repeat)
    except TypeError as exc:
        warnings.warn(f"evalbar: a model call was not cached: {exc}", stacklevel=3)
        return None


def _timed_call(kwargs: dict[str, Any]) -> tuple[Any, float]:
    started = time.perf_counter()
    response = litellm.completion(**kwargs)
    return response, time.perf_counter() - started


def _call_with_retries(kwargs: dict[str, Any], settings: CallSettings) -> tuple[Any, float]:
    """Return the response and the latency of the attempt that worked (failed attempts and waits excluded)."""
    # LiteLLM retries some providers silently (OpenAI twice, Groq never). Do all retrying
    # here instead, so every provider behaves the same and the recorded count is true.
    limits = [kwargs[name] for name in ("max_retries", "num_retries") if kwargs.get(name) is not None]
    max_retries = limits[0] if limits else settings.max_retries
    kwargs = {key: value for key, value in kwargs.items() if key != "num_retries"} | {"max_retries": 0}

    attempt = 0
    while True:
        try:
            return _timed_call(kwargs)
        except Exception as exc:
            wait = _retry_wait(exc, attempt)
            if wait is None or attempt >= max_retries:
                raise
        attempt += 1
        record_retry()
        settings.sleep(wait)


def _retry_wait(exc: Exception, attempt: int) -> float | None:
    """Seconds to wait before trying again, or None when another attempt cannot help."""
    status = getattr(exc, "status_code", None)  # LiteLLM sets one on every provider error; a timeout is 408
    if not isinstance(status, int) or not (status in (408, 429) or status >= 500):
        return None
    headers = getattr(exc, "litellm_response_headers", None) or {}
    try:
        asked = float(headers.get("retry-after"))
    except (TypeError, ValueError):
        # Jitter keeps parallel workers from all retrying at the same moment.
        return min(2.0 ** attempt, _MAX_WAIT_S) * random.uniform(0.5, 1.0)
    return asked if 0 <= asked <= _MAX_WAIT_S else None


def _cost(response: Any) -> float | None:
    # LiteLLM prices the call while it still knows the provider. completion_cost() on the
    # response alone can guess wrong: Groq returns model="openai/gpt-oss-120b" with no
    # provider hint, so the lookup goes to OpenAI and finds no price.
    hidden = getattr(response, "_hidden_params", None) or {}
    if hidden.get("response_cost") is not None:
        return float(hidden["response_cost"])
    try:
        cost = litellm.completion_cost(completion_response=response)
    except Exception:
        return None
    return float(cost)
