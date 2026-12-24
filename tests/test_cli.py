import json
import textwrap

from evalbar.cli import main

EVAL_FILE = textwrap.dedent(
    """
    from evalbar import Eval, Case
    from evalbar.scorers import exact

    DATA = [
        Case(id="a", input="x", expected={"output": "X"}, metadata={}),
        Case(id="b", input="y", expected={"output": "nope"}, metadata={}),
    ]

    upper = Eval(name="upper", pipeline=str.upper, dataset=DATA, scorers=[exact()])
    lower = Eval(name="lower", pipeline=str.lower, dataset=DATA, scorers=[exact()])
    """
)


def write_eval(tmp_path, source=EVAL_FILE):
    path = tmp_path / "my_eval.py"
    path.write_text(source)
    return path


def test_run_named_eval_writes_json_and_prints_report(tmp_path, capsys):
    out = tmp_path / "run.json"

    code = main(["run", f"{write_eval(tmp_path)}:upper", "--out", str(out)])

    assert code == 0
    data = json.loads(out.read_text())
    assert data["name"] == "upper" and len(data["cases"]) == 2
    printed = capsys.readouterr().out
    assert "exact" in printed and "50.0%" in printed


def test_run_picks_the_only_eval_when_no_name_given(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    source = EVAL_FILE.replace('lower = Eval(name="lower", pipeline=str.lower, dataset=DATA, scorers=[exact()])', "")

    assert main(["run", str(write_eval(tmp_path, source)), "--limit", "1"]) == 0
    assert "upper" in capsys.readouterr().out


def test_run_with_several_evals_and_no_name_is_a_usage_error(tmp_path, capsys):
    assert main(["run", str(write_eval(tmp_path))]) == 2
    assert "upper, lower" in capsys.readouterr().err


def test_show_reprints_a_saved_run(tmp_path, capsys):
    out = tmp_path / "run.json"
    main(["run", f"{write_eval(tmp_path)}:upper", "--out", str(out)])
    capsys.readouterr()

    assert main(["show", str(out)]) == 0
    assert "upper" in capsys.readouterr().out


def test_missing_file_is_a_usage_error(tmp_path, capsys):
    assert main(["run", str(tmp_path / "nope.py")]) == 2
    assert "not found" in capsys.readouterr().err


def test_env_file_sets_missing_variables_only(tmp_path, monkeypatch):
    from evalbar.cli import load_env_file

    env = tmp_path / ".env"
    env.write_text('# comment\nEVALBAR_T_A="from file"\nexport EVALBAR_T_B=b\nEVALBAR_T_C=file\n')
    monkeypatch.setenv("EVALBAR_T_C", "shell")
    monkeypatch.delenv("EVALBAR_T_A", raising=False)
    monkeypatch.delenv("EVALBAR_T_B", raising=False)

    load_env_file(str(env))

    import os
    assert os.environ["EVALBAR_T_A"] == "from file"
    assert os.environ["EVALBAR_T_B"] == "b"
    assert os.environ["EVALBAR_T_C"] == "shell"
    monkeypatch.delenv("EVALBAR_T_A")
    monkeypatch.delenv("EVALBAR_T_B")


def _two_runs(tmp_path, base_answer="X", head_answer="nope"):
    source = textwrap.dedent(
        f"""
        from evalbar import Eval, Case
        from evalbar.scorers import exact

        DATA = [
            Case(id="a", input="x", expected={{"output": "X"}}, metadata={{}}),
            Case(id="b", input="y", expected={{"output": "Y"}}, metadata={{}}),
        ]

        base = Eval(name="base", pipeline=str.upper, dataset=DATA, scorers=[exact()])
        head = Eval(name="head", pipeline=lambda s: "{head_answer}" if s == "x" else s.upper(),
                    dataset=DATA, scorers=[exact()])
        """
    )
    path = write_eval(tmp_path, source)
    main(["run", f"{path}:base", "--out", str(tmp_path / "base.json"), "--quiet"])
    main(["run", f"{path}:head", "--out", str(tmp_path / "head.json"), "--quiet"])
    return str(tmp_path / "base.json"), str(tmp_path / "head.json")


def test_diff_exits_1_when_the_gate_fails(tmp_path, capsys):
    base, head = _two_runs(tmp_path)
    capsys.readouterr()

    assert main(["diff", base, head, "--fail-on-drop", "0.1"]) == 1
    captured = capsys.readouterr()
    assert "exact" in captured.out and "a" in captured.out
    assert "dropped 50.0 pts" in captured.err


def test_diff_without_gate_or_with_a_passing_gate_exits_0(tmp_path, capsys):
    base, head = _two_runs(tmp_path, head_answer="X")

    assert main(["diff", base, head]) == 0
    assert main(["diff", base, head, "--fail-on-drop", "0"]) == 0


def test_diff_markdown_format(tmp_path, capsys):
    base, head = _two_runs(tmp_path)
    capsys.readouterr()

    assert main(["diff", base, head, "--fail-on-drop", "0.1", "--format", "markdown"]) == 1
    assert capsys.readouterr().out.startswith("### evalbar diff: base -> head")


def test_diff_unknown_scorer_is_a_usage_error(tmp_path, capsys):
    base, head = _two_runs(tmp_path)

    assert main(["diff", base, head, "--fail-on-drop", "0", "--scorer", "nope"]) == 2


SELECTION_EVAL = textwrap.dedent(
    """
    from evalbar import Eval, Case
    from evalbar.scorers import exact

    def pipeline(text):
        if text == "boom":
            raise RuntimeError("provider exploded")
        return text.upper()

    DATA = [
        Case(id="refund-01", input="x", expected={"output": "X"}),
        Case(id="refund-02", input="y", expected={"output": "wrong"}),
        Case(id="login-01", input="boom", expected={"output": "BOOM"}),
        Case(id="login-02", input="z", expected={"output": "Z"}),
    ]

    demo = Eval(name="demo", pipeline=pipeline, dataset=DATA, scorers=[exact()])
    """
)


def _selected_ids(tmp_path, *flags, source=SELECTION_EVAL):
    out = tmp_path / "selected.json"
    out.unlink(missing_ok=True)
    code = main(["run", str(write_eval(tmp_path, source)), "--out", str(out), *flags])
    return code, [case["case_id"] for case in json.loads(out.read_text())["cases"]] if out.exists() else None


def test_only_runs_the_named_cases_in_dataset_order(tmp_path, capsys):
    code, ids = _selected_ids(tmp_path, "--only", "login-02", "--only", "refund-01")

    assert code == 0
    assert ids == ["refund-01", "login-02"]
    assert "[2/2] login-02" in capsys.readouterr().err


def test_only_with_an_unknown_id_names_the_closest_matches_and_runs_nothing(tmp_path, capsys):
    code, ids = _selected_ids(tmp_path, "--only", "refund-01", "--only", "refund-1", "--only", "qqq")

    assert code == 2 and ids is None
    err = capsys.readouterr().err
    assert "unknown case id 'refund-1' (closest: refund-01, refund-02)" in err
    assert "unknown case id 'qqq' (no similar id among 4 cases)" in err


def test_only_failed_reruns_wrong_and_crashed_cases_of_a_saved_run(tmp_path):
    previous = tmp_path / "previous.json"
    main(["run", str(write_eval(tmp_path, SELECTION_EVAL)), "--out", str(previous), "--quiet"])

    assert _selected_ids(tmp_path, "--only-failed", str(previous)) == (0, ["refund-02", "login-01"])
    # Both flags together select the union.
    assert _selected_ids(tmp_path, "--only-failed", str(previous), "--only", "refund-01") == (
        0, ["refund-01", "refund-02", "login-01"])


def test_only_failed_with_nothing_failed_runs_nothing(tmp_path, capsys):
    previous = tmp_path / "previous.json"
    main(["run", str(write_eval(tmp_path, SELECTION_EVAL)), "--out", str(previous), "--only", "refund-01"])

    assert _selected_ids(tmp_path, "--only-failed", str(previous)) == (0, None)
    assert "no failed cases" in capsys.readouterr().out


def test_only_failed_skips_cases_removed_from_the_dataset_and_says_so(tmp_path, capsys):
    previous = tmp_path / "previous.json"
    main(["run", str(write_eval(tmp_path, SELECTION_EVAL)), "--out", str(previous), "--quiet"])
    without_login_01 = SELECTION_EVAL.replace('Case(id="login-01", input="boom", expected={"output": "BOOM"}),', "")

    assert _selected_ids(tmp_path, "--only-failed", str(previous), source=without_login_01) == (0, ["refund-02"])
    assert "no longer in the dataset: login-01" in capsys.readouterr().err

    renamed = SELECTION_EVAL.replace("refund-02", "r2").replace("login-01", "l1")
    assert _selected_ids(tmp_path, "--only-failed", str(previous), source=renamed) == (2, None)
    assert "none of the failed cases" in capsys.readouterr().err


def test_only_failed_with_a_missing_run_file_is_a_usage_error(tmp_path, capsys):
    assert _selected_ids(tmp_path, "--only-failed", str(tmp_path / "nope.json")) == (2, None)
    assert "run file not found" in capsys.readouterr().err
