import json
import threading
import time

import pytest

from evalbar.cli import main
from evalbar.dataset import Case
from evalbar.llm import completion
from evalbar.runner import Eval, run
from evalbar.scorers import contains, exact
from evalbar.trace import record_llm_call


def cases(n):
    return [Case(id=f"c{i}", input=i, expected={"output": f"answer {i}"}) for i in range(n)]


def slower_for_early_cases(i):
    time.sleep(0.02 * (5 - i))  # later cases finish first
    if i == 3:
        raise RuntimeError("boom")
    return completion(model="gpt-4o-mini", messages=[{"role": "user", "content": f"q{'x ' * i}"}],
                      mock_response=f"answer {i}").choices[0].message.content


def comparable(result):
    """Everything except timings."""
    data = result.to_dict()["cases"]
    for case in data:
        del case["latency_s"]
        for call in case["trace"]["llm_calls"]:
            del call["latency_s"]
    return data


def test_parallel_results_equal_sequential_results_in_dataset_order():
    evaluation = Eval(name="p", pipeline=slower_for_early_cases, dataset=cases(6), scorers=[exact(), contains()])

    sequential, parallel = run(evaluation), run(evaluation, workers=4)

    assert [case.case_id for case in parallel.cases] == [f"c{i}" for i in range(6)]
    assert comparable(parallel) == comparable(sequential)


def test_cases_really_run_at_the_same_time():
    together = threading.Barrier(3, timeout=5)  # breaks unless three cases are in flight at once

    result = run(Eval(name="p", pipeline=lambda i: together.wait() >= 0, dataset=cases(3), scorers=[]), workers=3)

    assert [case.error for case in result.cases] == [None] * 3


def test_rate_limit_holds_across_all_workers():
    starts = []

    def pipeline(i):
        starts.append(time.monotonic())
        record_llm_call(model="m", prompt_tokens=1, completion_tokens=1, latency_s=0.0, cost_usd=0.0)
        time.sleep(0.12)  # longer than the interval, so only the limiter keeps starts apart

    run(Eval(name="p", pipeline=pipeline, dataset=cases(5), scorers=[], min_interval_s=0.05), workers=5)

    gaps = [later - earlier for earlier, later in zip(starts, starts[1:], strict=False)]
    assert min(gaps) >= 0.045
    assert starts[-1] - starts[0] < 0.4  # still overlapping: one at a time would take over 0.48s


def test_progress_callback_runs_on_the_calling_thread():
    seen = []

    run(Eval(name="p", pipeline=str, dataset=cases(5), scorers=[]), workers=3,
        on_case=lambda case: seen.append((case.case_id, threading.current_thread())))

    assert sorted(case_id for case_id, _ in seen) == [f"c{i}" for i in range(5)]
    assert {thread for _, thread in seen} == {threading.current_thread()}


def test_an_interrupted_run_does_not_start_the_remaining_cases():
    started = []

    def interrupt(_case):
        raise KeyboardInterrupt

    def pipeline(i):
        started.append(i)
        time.sleep(0.05)

    with pytest.raises(KeyboardInterrupt):
        run(Eval(name="p", pipeline=pipeline, dataset=cases(20), scorers=[]), workers=2, on_case=interrupt)
    time.sleep(0.2)
    assert len(started) < 8


def test_workers_flag(tmp_path, capsys):
    path = tmp_path / "e.py"
    path.write_text("from evalbar import Case, Eval\n"
                    "e = Eval('e', str, [Case(str(i), i) for i in range(4)], [])\n")
    out = tmp_path / "run.json"

    assert main(["run", str(path), "--workers", "3", "--out", str(out)]) == 0
    assert [case["case_id"] for case in json.loads(out.read_text())["cases"]] == ["0", "1", "2", "3"]
    assert "[4/4]" in capsys.readouterr().err

    with pytest.raises(SystemExit) as exit_info:
        main(["run", str(path), "--workers", "0"])
    assert exit_info.value.code == 2
    assert "must be 1 or more" in capsys.readouterr().err
