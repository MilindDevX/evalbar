import litellm
import pytest

import evalbar.llm as llm
from evalbar.dataset import Case
from evalbar.llm import completion
from evalbar.report import render
from evalbar.runner import Eval, RunResult, run
from evalbar.scorers import exact, llm_judge

MESSAGES = [{"role": "user", "content": "hi"}]


def error(status, headers=None):
    kinds = {401: litellm.AuthenticationError, 408: litellm.Timeout, 429: litellm.RateLimitError,
             503: litellm.ServiceUnavailableError}
    exc = kinds[status](message="mocked", model="gpt-4o-mini", llm_provider="openai")
    exc.litellm_response_headers = headers
    return exc


@pytest.fixture
def provider(monkeypatch):
    """Replace litellm.completion: raise the queued errors in turn, then answer 'ok'."""
    real = litellm.completion

    class Provider:
        def __init__(self):
            self.errors, self.calls = [], []

        def __call__(self, **kwargs):
            self.calls.append(kwargs)
            if self.errors:
                raise self.errors.pop(0)
            return real(**kwargs, mock_response="ok")

    fake = Provider()
    monkeypatch.setattr(llm.litellm, "completion", fake)
    return fake


def ask(_input):
    return completion(model="gpt-4o-mini", messages=MESSAGES).choices[0].message.content


def one_case_eval(**options):
    options = {"pipeline": ask, "scorers": [exact()], **options}
    return Eval(name="r", dataset=[Case(id="a", input="x", expected={"output": "ok"})], **options)


def test_a_call_that_fails_twice_then_succeeds_passes(provider):
    provider.errors = [error(429), error(503)]
    sleeps = []

    result = run(one_case_eval(), sleep=sleeps.append)

    case = result.cases[0]
    assert case.error is None and case.scores[0].passed
    assert case.retries == 2
    assert len(case.trace.llm_calls) == 1
    # Exponential with jitter: 0.5-1s, then 1-2s.
    assert 0.5 <= sleeps[0] <= 1.0 <= sleeps[1] <= 2.0


def test_timeouts_are_retried(provider):
    provider.errors = [error(408)]

    assert run(one_case_eval(), sleep=lambda s: None).cases[0].retries == 1


def test_a_401_is_never_retried(provider):
    provider.errors = [error(401)]

    case = run(one_case_eval(), sleep=lambda s: pytest.fail("slept")).cases[0]

    assert "AuthenticationError" in case.error
    assert case.retries == 0 and len(provider.calls) == 1


def test_gives_up_after_max_retries_and_keeps_the_count(provider):
    provider.errors = [error(429)] * 9

    case = run(one_case_eval(max_retries=2), sleep=lambda s: None).cases[0]

    assert "RateLimitError" in case.error
    assert case.retries == 2 and len(provider.calls) == 3


def test_max_retries_0_turns_retries_off(provider):
    provider.errors = [error(429)]

    assert run(one_case_eval(max_retries=0)).cases[0].retries == 0
    assert len(provider.calls) == 1


def test_negative_max_retries_is_rejected():
    with pytest.raises(ValueError, match="max_retries"):
        one_case_eval(max_retries=-1)


def test_the_providers_retry_after_is_respected_up_to_a_limit(provider):
    provider.errors = [error(429, {"retry-after": "7"}), error(429, {"retry-after": "Wed, 21 Oct 2026 07:28:00 GMT"})]
    sleeps = []
    run(one_case_eval(), sleep=sleeps.append)
    assert sleeps[0] == 7.0 and sleeps[1] <= 2.0  # an unreadable header falls back to the backoff

    # Waiting less than the provider asks for only burns the attempt, so give up at once.
    provider.errors = [error(429, {"retry-after": "3600"})]
    case = run(one_case_eval(), sleep=lambda s: pytest.fail("slept")).cases[0]
    assert "RateLimitError" in case.error and case.retries == 0


def test_litellms_own_retries_are_off_inside_a_run_so_the_count_is_true(provider):
    run(one_case_eval())
    assert provider.calls[0]["max_retries"] == 0

    completion(model="gpt-4o-mini", messages=MESSAGES)  # outside a run: arguments pass through untouched
    assert "max_retries" not in provider.calls[1]


def test_a_retry_limit_on_the_call_itself_wins_over_the_eval(provider):
    provider.errors = [error(429)] * 9

    def pipeline(_input):
        return completion(model="gpt-4o-mini", messages=MESSAGES, num_retries=1)

    assert run(one_case_eval(pipeline=pipeline), sleep=lambda s: None).cases[0].retries == 1
    assert "num_retries" not in provider.calls[0]


def test_judge_calls_are_retried_too(provider):
    provider.errors = [error(503)]
    judge = llm_judge("Is it ok?", model="gpt-4o-mini", name="judge")

    case = run(one_case_eval(pipeline=str.upper, scorers=[judge]), sleep=lambda s: None).cases[0]

    assert case.retries == 1 and len(case.trace.judge_calls) == 1


def test_retry_count_is_saved_and_shown_and_old_files_still_load(provider):
    provider.errors = [error(429), error(429)]
    result = run(one_case_eval(), sleep=lambda s: None)

    data = result.to_dict()
    assert data["cases"][0]["trace"]["retries"] == 2
    assert RunResult.from_dict(data).cases[0].retries == 2
    assert any("retries" in line and "2" in line for line in render(result).splitlines())

    del data["cases"][0]["trace"]["retries"]
    assert RunResult.from_dict(data).cases[0].retries == 0
