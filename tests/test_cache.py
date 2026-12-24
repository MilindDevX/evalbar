import json
import os
import subprocess
import sys
import textwrap
import warnings

import litellm
import pytest

import evalbar.llm as llm
from evalbar.cache import ResponseCache
from evalbar.cli import main
from evalbar.dataset import Case
from evalbar.diff import check_gates, diff_runs, render_diff
from evalbar.html import render_html
from evalbar.llm import completion
from evalbar.report import render, summarize
from evalbar.runner import Eval, run
from evalbar.scorers import contains, exact, llm_judge

SECRET = "sk-test-not-a-real-key"


@pytest.fixture
def provider(monkeypatch):
    """Count calls that reach LiteLLM; each answer is numbered so a cached one is recognisable."""
    real = litellm.completion
    calls = []

    def fake(**kwargs):
        calls.append(kwargs)
        reply = kwargs.pop("mock_response", None) or f"answer {len(calls)}"
        return real(**kwargs, mock_response=reply)

    monkeypatch.setattr(llm.litellm, "completion", fake)
    return calls


@pytest.fixture
def cache(tmp_path):
    return ResponseCache(tmp_path / ".evalbar" / "cache")


def make_eval(prompt="Say hi to", scorers=(), **call_options):
    def pipeline(name):
        reply = completion(model="gpt-4o-mini", messages=[{"role": "user", "content": f"{prompt} {name}"}],
                           **call_options)
        return reply.choices[0].message.content

    return Eval(name="c", pipeline=pipeline, scorers=list(scorers),
                dataset=[Case(id=n, input=n, expected={"output": "answer"}) for n in ("ann", "bob")])


def outputs(result):
    assert [case.error for case in result.cases] == [None] * len(result.cases)
    return [case.output for case in result.cases]


def test_a_second_run_makes_no_model_calls_even_with_a_new_scorer(provider, cache):
    first = run(make_eval(scorers=[exact()]), cache=cache)
    second = run(make_eval(scorers=[contains()]), cache=cache)

    assert len(provider) == 2
    assert outputs(second) == outputs(first) == ["answer 1", "answer 2"]
    assert not any(case.cached for case in first.cases)
    assert all(case.cached for case in second.cases)
    assert second.cases[0].trace.cost_usd == first.cases[0].trace.cost_usd > 0
    assert second.cases[0].trace.prompt_tokens == first.cases[0].trace.prompt_tokens


@pytest.mark.parametrize("changed", [{"prompt": "Greet"}, {"temperature": 0.5}, {"api_base": "http://other"}])
def test_changing_the_prompt_or_a_parameter_misses_the_cache(provider, cache, changed):
    run(make_eval(), cache=cache)
    run(make_eval(**changed), cache=cache)

    assert len(provider) == 4


def test_off_by_default(provider, cache):
    run(make_eval(), cache=cache)
    run(make_eval())

    assert len(provider) == 4


def test_keys_are_never_stored_and_a_rotated_key_still_hits(provider, cache):
    run(make_eval(api_key=SECRET, extra_headers={"Authorization": SECRET}), cache=cache)
    run(make_eval(api_key="sk-rotated", timeout=5, extra_headers={"Authorization": SECRET}), cache=cache)

    assert len(provider) == 2
    files = list(cache.directory.iterdir())
    assert len(files) == 2 and not any(SECRET in path.read_text() for path in files)


def test_asking_the_same_thing_twice_in_one_case_is_two_answers(provider, cache):
    def vote(_input):
        ask = [completion(model="gpt-4o-mini", messages=[{"role": "user", "content": "vote"}]) for _ in range(2)]
        return [reply.choices[0].message.content for reply in ask]

    evaluation = Eval(name="v", pipeline=vote, dataset=[Case(id="a", input=1)], scorers=[])

    assert outputs(run(evaluation, cache=cache)) == [["answer 1", "answer 2"]]
    assert outputs(run(evaluation, cache=cache)) == [["answer 1", "answer 2"]]
    assert len(provider) == 2


def test_tool_calls_survive_the_cache(provider, cache):
    message = {"role": "assistant", "content": None, "tool_calls": [
        {"id": "t1", "type": "function", "function": {"name": "search", "arguments": '{"q": "x"}'}}]}
    canned = litellm.ModelResponse(choices=[{"index": 0, "finish_reason": "tool_calls", "message": message}])

    def pipeline(_input):
        reply = completion(model="gpt-4o-mini", messages=[{"role": "user", "content": "x"}], mock_response=canned)
        call = reply.choices[0].message.tool_calls[0]
        return [call.function.name, call.function.arguments, reply.choices[0].finish_reason]

    evaluation = Eval(name="t", pipeline=pipeline, dataset=[Case(id="a", input=1)], scorers=[])
    first, second = run(evaluation, cache=cache), run(evaluation, cache=cache)

    assert second.cases[0].cached
    assert outputs(first) == outputs(second) == [["search", '{"q": "x"}', "tool_calls"]]


def test_errors_and_damaged_files_are_not_served(provider, cache):
    failing = run(make_eval(mock_response="litellm.RateLimitError"), cache=cache, sleep=lambda s: None)
    assert all("RateLimitError" in case.error for case in failing.cases)
    assert not list(cache.directory.glob("*.json"))

    run(make_eval(), cache=cache)
    for path in cache.directory.glob("*.json"):
        path.write_text('{"resp')
    before = len(provider)
    assert outputs(run(make_eval(), cache=cache)) == [f"answer {before + 1}", f"answer {before + 2}"]


def test_a_request_that_cannot_be_hashed_or_replayed_is_sent_uncached(provider, cache):
    with pytest.warns(UserWarning, match="not cached"):
        assert outputs(run(make_eval(metadata={"callback": object()}), cache=cache)) == ["answer 1", "answer 2"]
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="evalbar")
        stream = Eval(name="s", dataset=[Case(id="a", input=1)], scorers=[], pipeline=lambda _: "".join(
            part.choices[0].delta.content or "" for part in
            completion(model="gpt-4o-mini", messages=[{"role": "user", "content": "x"}], stream=True)))
        assert outputs(run(stream, cache=cache)) == ["answer 3"]

    assert not list(cache.directory.glob("*.json"))


def test_a_changed_pydantic_response_format_misses_the_cache(provider, cache):
    from pydantic import create_model

    for fields in ({"a": (int, ...)}, {"a": (int, ...)}, {"b": (str, ...)}):
        run(make_eval(response_format=create_model("Answer", **fields)), cache=cache)

    assert len(provider) == 4


def test_report_counts_cached_calls_as_saved_and_marks_the_cases(provider, cache):
    live = run(make_eval(), cache=cache)
    cached = run(make_eval(), cache=cache)
    spent, saved = summarize(live), summarize(cached)

    assert saved.cost_usd == 0 and saved.prompt_tokens == 0 and saved.completion_tokens == 0
    assert saved.saved_cost_usd == pytest.approx(spent.cost_usd)
    assert saved.saved_tokens == spent.prompt_tokens + spent.completion_tokens
    assert spent.saved_cost_usd == 0 and spent.cached_calls == 0 and saved.cached_calls == 2
    assert saved.cost_per_case == pytest.approx(spent.cost_per_case)
    text = render(cached)
    assert "saved by cache" in text and "cached cases (2): ann, bob" in text
    assert "saved by cache" not in render(live)
    # No live call was timed, and "0.00s" would read as a very fast model.
    assert saved.llm_latency_p50_s is None and spent.llm_latency_p50_s is not None
    assert "n/a" in text and "n/a" not in render(live)
    assert "<strong>n/a</strong>" in render_html(cached) and "n/a" not in render_html(live)
    assert "cached" in render_html(cached) and "cached" not in render_html(live)


def test_judge_answers_are_cached_but_do_not_make_the_case_cached(provider, cache):
    judge = llm_judge("ok?", model="gpt-4o-mini", mock_response='{"score": 1, "reason": "fine"}')
    evaluation = Eval(name="j", pipeline=str.upper, dataset=[Case(id="a", input="x")], scorers=[judge])
    run(evaluation, cache=cache)
    again = run(evaluation, cache=cache)

    assert len(provider) == 1
    assert again.cases[0].scores[0].passed and not again.cases[0].cached
    summary = summarize(again)
    assert summary.judge_cost_usd == 0 and summary.saved_cost_usd > 0


def test_diff_uses_the_full_price_so_a_cached_run_cannot_look_cheaper(provider, cache):
    base = run(make_eval(), cache=cache)
    head = run(make_eval(), cache=cache)

    diff = diff_runs(base, head)

    assert diff.cost_change == pytest.approx(0)
    assert check_gates(diff, max_cost_increase=0) == []
    latency = next(line for line in render_diff(diff).splitlines() if "latency" in line)
    assert "n/a" in latency and "%" not in latency


def test_cached_cases_do_not_wait_for_the_rate_limit(provider, cache):
    evaluation = make_eval()
    evaluation.min_interval_s = 30
    sleeps = []

    run(evaluation, cache=cache, sleep=sleeps.append)
    assert len(sleeps) == 1  # the first run is live and spaced out
    run(evaluation, cache=cache, sleep=sleeps.append)
    assert len(sleeps) == 1
    run(evaluation, cache=cache, workers=2)  # would take 30 seconds if it waited


def test_cache_flag_and_cache_clear(provider, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "e.py"
    path.write_text(textwrap.dedent("""
        from evalbar import Case, Eval, completion

        def ask(name):
            return completion(model="gpt-4o-mini", messages=[{"role": "user", "content": name}]
                              ).choices[0].message.content

        e = Eval("e", ask, [Case("a", "x")], [])
        """))

    main(["run", str(path), "--out", "off.json"])
    assert not (tmp_path / ".evalbar").exists()
    main(["run", str(path), "--cache", "--out", "one.json"])
    main(["run", str(path), "--cache", "--out", "two.json"])
    assert len(provider) == 2
    assert json.loads((tmp_path / "two.json").read_text())["cases"][0]["trace"]["llm_calls"][0]["cached"] is True
    assert (tmp_path / ".evalbar" / ".gitignore").read_text() == "*\n"

    (tmp_path / ".evalbar" / "cache" / "notes.txt").write_text("mine")
    capsys.readouterr()
    assert main(["cache", "clear"]) == 0
    assert "removed 1 cached response" in capsys.readouterr().out
    assert [p.name for p in (tmp_path / ".evalbar" / "cache").iterdir()] == ["notes.txt"]
    main(["run", str(path), "--cache", "--out", "three.json"])
    assert len(provider) == 3


def test_clearing_a_cache_that_does_not_exist_is_fine(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)

    assert main(["cache", "clear"]) == 0
    assert "removed 0 cached responses" in capsys.readouterr().out


def test_litellm_is_only_imported_after_its_price_table_is_pinned():
    """Imported earlier, LiteLLM downloads the latest prices and runs stop being reproducible."""
    script = textwrap.dedent("""
        import os, sys

        class Guard:
            def find_spec(self, name, path=None, target=None):
                if name == "litellm":
                    assert os.environ.get("LITELLM_LOCAL_MODEL_COST_MAP") == "True"

        sys.meta_path.insert(0, Guard())
        import evalbar
        assert "litellm" in sys.modules
        """)
    env = {key: value for key, value in os.environ.items() if key != "LITELLM_LOCAL_MODEL_COST_MAP"}
    done = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
