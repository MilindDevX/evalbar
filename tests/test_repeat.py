import json
from collections import defaultdict

import pytest

from evalbar.cache import ResponseCache
from evalbar.cli import main
from evalbar.dataset import Case
from evalbar.diff import check_gates, diff_runs, render_diff, render_markdown
from evalbar.html import render_html
from evalbar.llm import completion
from evalbar.report import render, summarize
from evalbar.runner import Eval, RunResult, run
from evalbar.scorers import exact

# What the mocked model answers on each successive repeat of a case.
STEADY = {"good": ["yes"] * 4, "flaky": ["yes", "no", "yes", "yes"], "bad": ["no"] * 4}


def repeated(answers=STEADY, repeat=4, name="r", workers=1, cache=None):
    """Run each case `repeat` times against a mocked model that works through `answers`."""
    turns = defaultdict(int)

    def pipeline(case_id):
        answer = answers[case_id][turns[case_id]]
        turns[case_id] += 1
        if answer == "boom":
            raise RuntimeError("provider down")
        # The request is the same every time; only the model's answer varies.
        return completion(model="gpt-4o-mini", messages=[{"role": "user", "content": case_id}],
                          mock_response=answer).choices[0].message.content

    dataset = [Case(id=case_id, input=case_id, expected={"output": "yes"}) for case_id in answers]
    return run(Eval(name=name, pipeline=pipeline, dataset=dataset, scorers=[exact()]),
               repeat=repeat, workers=workers, cache=cache)


def test_each_case_runs_n_times_and_every_repeat_is_kept():
    result = repeated()

    assert [(case.case_id, case.repeat) for case in result.cases] == [
        (case_id, n) for case_id in ("good", "flaky", "bad") for n in (1, 2, 3, 4)]
    assert [case.output for case in result.cases[4:8]] == ["yes", "no", "yes", "yes"]


def test_pass_rates_and_flaky_cases():
    summary = summarize(repeated())

    assert (summary.n_cases, summary.repeats) == (3, 4)
    assert summary.case_pass_rates == {"good": 1.0, "flaky": 0.75, "bad": 0.0}
    assert summary.flaky_cases == ["flaky"]  # a case that always fails is wrong, not flaky
    assert summary.scorers["exact"].pass_rate == pytest.approx(7 / 12)


def test_a_case_that_only_sometimes_crashes_is_flaky():
    summary = summarize(repeated({"a": ["yes", "boom"]}, repeat=2))

    assert summary.flaky_cases == ["a"] and summary.n_errors == 1


def test_report_and_html_show_pass_rates_and_flaky_cases():
    result = repeated()
    text, html = render(result), render_html(result)

    assert "3 cases x 4 repeats" in text
    row = next(line for line in text.splitlines() if "3/4" in line)
    assert "flaky" in row and "75%" in row
    assert "1 of 3 cases passed every repeat" in text
    assert "flaky cases (1): flaky" in text
    assert "flaky #2" in text  # the failures table says which repeat failed
    assert "3/4" in html and "Pass rate per case" in html
    ids = [part.split('"')[0] for part in html.split(' id="')[1:]]
    assert len(ids) == len(set(ids)) == 12


def test_a_single_run_report_does_not_mention_repeats():
    result = repeated({"a": ["yes"], "b": ["no"]}, repeat=1)

    page = render_html(result).split("</style>")[1]
    for output in (render(result), page, render_diff(diff_runs(result, result))):
        assert "repeats" not in output.lower() and "flaky" not in output.lower() and "#1" not in output


def test_run_file_round_trips_and_files_from_0_1_0_still_load():
    data = repeated().to_dict()
    assert RunResult.from_dict(json.loads(json.dumps(data))).to_dict() == data

    del data["repeats"]
    for case in data["cases"]:
        del case["repeat"]
    old = RunResult.from_dict(data)
    assert old.repeats == 1 and old.cases[0].repeat == 1


def test_diff_compares_pass_rates():
    base = repeated({"a": ["yes"] * 4, "b": ["yes", "no", "no", "no"], "c": ["yes", "no", "yes", "no"]}, name="base")
    head = repeated({"a": ["yes", "yes", "yes", "no"], "b": ["yes"] * 4, "c": ["no", "yes", "no", "yes"]},
                    name="head")

    diff = diff_runs(base, head)

    (scorer,) = diff.scorers
    assert scorer.n == 3
    assert scorer.base_rate == pytest.approx((1 + 0.25 + 0.5) / 3)
    assert scorer.head_rate == pytest.approx((0.75 + 1 + 0.5) / 3)
    assert scorer.regressions == ["a"] and scorer.fixes == ["b"]  # c is just as flaky as before
    for output in (render_diff(diff), render_markdown(diff)):
        assert "a (100% -> 75%)" in output and "b (25% -> 100%)" in output
        assert "4 repeats per case" in output


def test_gate_uses_pass_rates():
    base = repeated({"a": ["yes"] * 4, "b": ["yes"] * 4}, name="base")
    head = repeated({"a": ["yes", "yes", "yes", "no"], "b": ["yes"] * 4}, name="head")
    diff = diff_runs(base, head)

    assert check_gates(diff, fail_on_drop=0.2) == []
    (failure,) = check_gates(diff, fail_on_drop=0.1)
    assert "dropped 12.5 pts" in failure and "a (100% -> 75%)" in failure


def test_diff_of_a_single_run_against_repeats_says_so():
    diff = diff_runs(repeated({"a": ["yes"]}, repeat=1), repeated({"a": ["yes", "no"]}, repeat=2))

    assert diff.scorers[0].head_rate == 0.5
    assert "base ran each case once, head 2 times" in render_diff(diff)
    assert diff.head_cost_per_case == pytest.approx(diff.base_cost_per_case)


def test_errors_in_a_diff_of_repeats():
    diff = diff_runs(repeated({"a": ["yes"] * 2, "b": ["boom", "yes"]}, repeat=2),
                     repeated({"a": ["yes", "boom"], "b": ["yes"] * 2}, repeat=2))

    assert diff.new_errors == ["a"] and diff.fixed_errors == ["b"]


def test_each_repeat_has_its_own_cached_answer(tmp_path, monkeypatch):
    import litellm

    import evalbar.llm as llm
    real, answers, calls = litellm.completion, iter(["yes", "no", "yes"]), []

    def fake(**kwargs):
        calls.append(1)
        return real(**kwargs, mock_response=next(answers))

    monkeypatch.setattr(llm.litellm, "completion", fake)
    evaluation = Eval(name="c", dataset=[Case(id="a", input=1, expected={"output": "yes"})], scorers=[exact()],
                      pipeline=lambda _: completion(model="gpt-4o-mini", messages=[{"role": "user", "content": "x"}]
                                                    ).choices[0].message.content)
    cache = ResponseCache(tmp_path / "cache")

    first = run(evaluation, repeat=2, cache=cache)
    again = run(evaluation, repeat=3, cache=cache)  # two answers from the cache, one new

    assert [case.output for case in first.cases] == ["yes", "no"]
    assert [case.output for case in again.cases] == ["yes", "no", "yes"]
    assert [case.cached for case in again.cases] == [True, True, False]
    assert len(calls) == 3


def test_repeats_work_with_workers():
    result = repeated({"a": ["yes"] * 5, "b": ["no"] * 5}, repeat=5, workers=4)

    assert [(case.case_id, case.repeat) for case in result.cases] == [(i, n) for i in "ab" for n in range(1, 6)]


def test_repeat_flag_and_only_failed_on_a_repeated_run(tmp_path, capsys):
    path = tmp_path / "e.py"
    path.write_text("from evalbar import Case, Eval\nfrom evalbar.scorers import exact\n"
                    "e = Eval('e', str, [Case('a', 1, {'output': '1'}), Case('b', 2, {'output': 'x'})], [exact()])\n")
    out, again = tmp_path / "run.json", tmp_path / "again.json"

    assert main(["run", str(path), "--repeat", "3", "--out", str(out)]) == 0
    assert "[6/6] b #3" in capsys.readouterr().err
    assert main(["run", str(path), "--only-failed", str(out), "--out", str(again)]) == 0
    assert [case["case_id"] for case in json.loads(again.read_text())["cases"]] == ["b"]
