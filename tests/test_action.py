"""The GitHub Action's script, run against a fake `gh` that keeps the pull request's comments in a file."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from evalbar.cli import main

ROOT = Path(__file__).parents[1]
FAKE_GH = """
import json, os, sys
from pathlib import Path

args, store = sys.argv[1:], Path(os.environ["FAKE_COMMENTS"])
comments = json.loads(store.read_text())
if os.environ.get("FAKE_READ_ONLY") and "--method" in args:
    sys.exit("gh: Resource not accessible by integration (HTTP 403)")
if "--method" not in args:  # list: apply the same filter as the script's --jq expression
    assert "startswith(env.MARKER)" in args[args.index("--jq") + 1]
    print("\\n".join(str(c["id"]) for c in comments if c["body"].startswith(os.environ["MARKER"])))
else:
    method, path = args[args.index("--method") + 1], args[1]
    body = Path(args[args.index("--field") + 1].removeprefix("body=@")).read_text()
    if method == "POST":
        comments.append({"id": len(comments) + 1, "body": body})
    else:
        comments[int(path.rsplit("/", 1)[1]) - 1]["body"] = body
    store.write_text(json.dumps(comments))
"""

pytestmark = pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")


@pytest.fixture
def pull_request(tmp_path, capfd):
    """Returns act(answer, **inputs): run the eval, then the action, as one push to the pull request."""
    tools = tmp_path / "bin"
    tools.mkdir()
    (tmp_path / "gh.py").write_text(FAKE_GH)
    (tools / "gh").write_text(f'#!/bin/bash\nexec "{sys.executable}" "{tmp_path}/gh.py" "$@"\n')
    (tools / "evalbar").write_text(f'#!/bin/bash\nexec "{sys.executable}" -m evalbar.cli "$@"\n')
    for tool in tools.iterdir():
        tool.chmod(0o755)
    store, summary = tmp_path / "comments.json", tmp_path / "summary.md"
    store.write_text(json.dumps([{"id": 1, "body": "Nice work! <!-- evalbar-diff: default -->"}]))
    eval_file = tmp_path / "e.py"

    def run_file(name, answer):
        eval_file.write_text("from evalbar import Case, Eval\nfrom evalbar.scorers import exact\n"
                             "data = [Case('a', 1, {'output': 'yes'})]\n"
                             f"e = Eval('{name}', lambda _: '{answer}', data, [exact()])\n")
        assert main(["run", str(eval_file), "--quiet", "--out", str(tmp_path / f"{name}.json")]) == 0
        return str(tmp_path / f"{name}.json")

    base = run_file("base", "yes")
    defaults = {name.upper().replace("-", "_"): spec.get("default", "")
                for name, spec in yaml.safe_load((ROOT / "action.yml").read_text())["inputs"].items()}

    def act(answer="yes", **inputs):
        env = {**os.environ, **defaults, "BASE": base, "HEAD": run_file("head", answer), "FAIL_ON_DROP": "0",
               "PR_NUMBER": "7", "HEAD_SHA": "abc1234def", "GH_TOKEN": "unused", "GITHUB_REPOSITORY": "o/r",
               "GITHUB_STEP_SUMMARY": str(summary), "FAKE_COMMENTS": str(store),
               "PATH": f"{tools}{os.pathsep}{os.environ['PATH']}", **inputs}
        script = str(ROOT / "scripts" / "pr-comment.sh")
        done = subprocess.run(["bash", script], env=env, capture_output=True, text=True)
        return done, [comment["body"] for comment in json.loads(store.read_text())], summary

    return act


def test_the_first_push_adds_a_comment_and_later_pushes_update_it(pull_request):
    done, comments, _ = pull_request("yes")
    assert done.returncode == 0, done.stderr
    assert len(comments) == 2 and "Gate passed." in comments[1] and "abc1234" in comments[1]

    done, comments, _ = pull_request("no")
    assert done.returncode == 1  # the comment is updated even though the gate fails the job
    assert len(comments) == 2
    assert comments[0].startswith("Nice work!")  # a person quoting the marker is left alone
    assert "**Gate failed**" in comments[1] and "Gate passed." not in comments[1]


def test_two_evals_on_one_pull_request_keep_separate_comments(pull_request):
    pull_request("yes")
    _, comments, _ = pull_request("yes", COMMENT_KEY="rag")

    assert len(comments) == 3


def test_outside_a_pull_request_only_the_job_summary_is_written(pull_request):
    done, comments, summary = pull_request("no", PR_NUMBER="")

    assert done.returncode == 1 and len(comments) == 1
    assert "**Gate failed**" in summary.read_text()


def test_a_read_only_token_warns_and_keeps_the_gate_result(pull_request):
    done, comments, summary = pull_request("yes", FAKE_READ_ONLY="1")

    assert done.returncode == 0 and len(comments) == 1
    assert "::warning" in done.stdout and "pull-requests: write" in done.stdout
    assert "Gate passed." in summary.read_text()


def test_inputs_reach_evalbar_diff(pull_request):
    assert pull_request("no", FAIL_ON_DROP="")[0].returncode == 0
    assert pull_request("no", SCORERS="exact\n")[0].returncode == 1

    done, comments, _ = pull_request("no", SCORERS="nope")
    assert done.returncode == 2 and "unknown scorer 'nope'" in done.stderr
    assert "nope" not in comments[-1]


def test_a_missing_or_broken_run_file_fails_without_a_comment(pull_request, tmp_path):
    (tmp_path / "broken.json").write_text("{")
    for bad in ("nope.json", "broken.json"):
        done, comments, _ = pull_request("yes", BASE=str(tmp_path / bad))
        assert done.returncode != 0 and len(comments) == 1


def test_every_input_is_handed_to_the_script():
    action = yaml.safe_load((ROOT / "action.yml").read_text())
    (step,) = action["runs"]["steps"]

    for name in set(action["inputs"]) - {"github-token"}:
        assert step["env"][name.upper().replace("-", "_")] == f"${{{{ inputs.{name} }}}}"
    assert "${{" not in step["run"]  # inputs are passed as variables, never pasted into the shell
