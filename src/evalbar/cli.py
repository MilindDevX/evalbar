"""Command line: `evalbar run`, `show`, `diff`, `html` and `cache`."""

from __future__ import annotations

import argparse
import difflib
import importlib.util
import os
import sys
from dataclasses import replace
from datetime import datetime
from pathlib import Path

from rich.console import Console

from .cache import ResponseCache
from .diff import check_gates, diff_renderable, diff_runs, render_markdown
from .html import render_html
from .report import case_label, load_run, report_renderable, save_run
from .runner import CaseResult, Eval, RunResult, run


class UsageError(Exception):
    pass


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="evalbar", description="Run, trace and score LLM pipelines.")
    commands = parser.add_subparsers(dest="command", required=True)

    run_cmd = commands.add_parser("run", help="run an Eval defined in a Python file")
    run_cmd.add_argument("target", help="path/to/eval.py or path/to/eval.py:eval_variable")
    run_cmd.add_argument("--out", help="run file to write (default: runs/<name>-<timestamp>.json)")
    run_cmd.add_argument("--limit", type=int, help="only run the first N cases (smoke test)")
    run_cmd.add_argument("--only", action="append", metavar="ID",
                         help="only run the case with this id (repeatable)")
    run_cmd.add_argument("--only-failed", metavar="RUN_FILE",
                         help="only rerun the cases that failed or crashed in this run file")
    run_cmd.add_argument("--workers", type=_positive_int, default=1, metavar="N",
                         help="run N cases at the same time in threads (default: 1)")
    run_cmd.add_argument("--repeat", type=_positive_int, default=1, metavar="N",
                         help="run every case N times and report pass rates and flaky cases (N times the cost)")
    run_cmd.add_argument("--cache", action="store_true",
                         help="reuse model responses saved in .evalbar/cache/ and save new ones")
    run_cmd.add_argument("--quiet", action="store_true", help="no per-case progress lines")
    run_cmd.add_argument("--env-file", default=".env",
                         help="KEY=VALUE file loaded before the eval (default: .env if present); "
                              "variables already set win")

    show_cmd = commands.add_parser("show", help="print the report for a saved run file")
    show_cmd.add_argument("run_file")

    html_cmd = commands.add_parser("html", help="write a self-contained HTML report for a run file")
    html_cmd.add_argument("run_file")
    html_cmd.add_argument("--out", help="HTML file to write (default: the run file with .html)")

    diff_cmd = commands.add_parser("diff", help="compare two run files; exit 1 when a gate fails")
    diff_cmd.add_argument("base", help="baseline run file (e.g. committed on main)")
    diff_cmd.add_argument("head", help="new run file")
    diff_cmd.add_argument("--fail-on-drop", type=float, metavar="FRACTION",
                          help="fail when a scorer's pass rate drops by more than this (0.02 = 2 points)")
    diff_cmd.add_argument("--scorer", action="append", metavar="NAME",
                          help="only gate on this scorer (repeatable; default: all shared scorers)")
    diff_cmd.add_argument("--max-cost-increase", type=float, metavar="FRACTION",
                          help="fail when cost per case rises by more than this (0.2 = 20%%)")
    diff_cmd.add_argument("--format", choices=["text", "markdown"], default="text",
                          help="markdown suits $GITHUB_STEP_SUMMARY and PR comments")

    cache_cmd = commands.add_parser("cache", help="manage the responses saved by run --cache")
    cache_cmd.add_argument("action", choices=["clear"], help="clear: delete every cached response")

    args = parser.parse_args(argv)
    console = Console()
    try:
        if args.command == "run":
            return _run(args, console)
        if args.command == "diff":
            return _diff(args, console)
        if args.command == "html":
            return _html(args, console)
        if args.command == "cache":
            return _clear_cache(console)
        return _show(args, console)
    except UsageError as exc:
        print(f"evalbar: {exc}", file=sys.stderr)
        return 2


def _positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be 1 or more")
    return value


def _run(args: argparse.Namespace, console: Console) -> int:
    load_env_file(args.env_file)
    evaluation = load_eval(args.target)
    if args.only or args.only_failed:
        evaluation = _select_cases(evaluation, args.only or [], args.only_failed)
        if not evaluation.dataset:
            console.print(f"no failed cases in {args.only_failed}; nothing to run")
            return 0
    total = min(len(evaluation.dataset), args.limit) if args.limit is not None else len(evaluation.dataset)
    total *= args.repeat
    progress = {"done": 0}

    def on_case(result: CaseResult) -> None:
        progress["done"] += 1
        if args.quiet:
            return
        failed = [score.name for score in result.scores if not score.passed]
        status = "ERROR" if result.error else ("fail: " + ", ".join(failed) if failed else "ok")
        print(f"[{progress['done']}/{total}] {case_label(result, args.repeat)} {result.latency_s:.2f}s {status}",
              file=sys.stderr)

    result = run(evaluation, limit=args.limit, workers=args.workers, repeat=args.repeat,
                 cache=ResponseCache() if args.cache else None, on_case=on_case)
    out = args.out or f"runs/{evaluation.name}-{datetime.now():%Y%m%d-%H%M%S}.json"
    path = save_run(result, out)
    console.print(report_renderable(result))
    console.print(f"run file: {path}", style="dim")
    return 0


def _select_cases(evaluation: Eval, only: list[str], only_failed: str | None) -> Eval:
    """Keep the cases named by --only plus those that failed in the --only-failed run, in dataset order."""
    ids = [case.id for case in evaluation.dataset]
    unknown = [case_id for case_id in dict.fromkeys(only) if case_id not in ids]
    if unknown:
        raise UsageError("; ".join(_unknown_id(case_id, ids) for case_id in unknown))

    selected = set(only)
    if only_failed:
        failed = list(dict.fromkeys(case.case_id for case in _load_run_file(only_failed).cases if case.failed))
        gone = [case_id for case_id in failed if case_id not in ids]
        if gone and len(gone) == len(failed):
            raise UsageError(f"none of the failed cases in {only_failed} are in this dataset; wrong run file?")
        if gone:
            print(f"evalbar: skipping failed cases no longer in the dataset: {', '.join(gone)}", file=sys.stderr)
        selected.update(failed)
    return replace(evaluation, dataset=[case for case in evaluation.dataset if case.id in selected])


def _unknown_id(case_id: str, ids: list[str]) -> str:
    close = difflib.get_close_matches(case_id, ids, n=3)
    hint = f"closest: {', '.join(close)}" if close else f"no similar id among {len(ids)} cases"
    return f"unknown case id '{case_id}' ({hint})"


def _load_run_file(run_file: str) -> RunResult:
    path = Path(run_file)
    if not path.is_file():
        raise UsageError(f"run file not found: {path}")
    return load_run(path)


def _clear_cache(console: Console) -> int:
    cache = ResponseCache()
    removed = cache.clear()
    console.print(f"removed {removed} cached response{'' if removed == 1 else 's'} from {cache.directory}")
    return 0


def _show(args: argparse.Namespace, console: Console) -> int:
    console.print(report_renderable(_load_run_file(args.run_file)))
    return 0


def _html(args: argparse.Namespace, console: Console) -> int:
    run_result = _load_run_file(args.run_file)
    out = Path(args.out) if args.out else Path(args.run_file).with_suffix(".html")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render_html(run_result), encoding="utf-8")
    console.print(f"wrote {out}")
    return 0


def _diff(args: argparse.Namespace, console: Console) -> int:
    diff = diff_runs(_load_run_file(args.base), _load_run_file(args.head))
    try:
        failures = check_gates(diff, fail_on_drop=args.fail_on_drop, scorers=args.scorer,
                               max_cost_increase=args.max_cost_increase)
    except ValueError as exc:
        raise UsageError(str(exc)) from exc

    if args.format == "markdown":
        print(render_markdown(diff, failures), end="")
    else:
        console.print(diff_renderable(diff))
    for failure in failures:
        print(f"FAIL: {failure}", file=sys.stderr)
    return 1 if failures else 0


def load_env_file(path: str) -> None:
    """Set variables from a KEY=VALUE file without overriding the environment. Values are never printed."""
    env_path = Path(path)
    if not env_path.is_file():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.removeprefix("export ").partition("=")
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        os.environ.setdefault(key.strip(), value)


def load_eval(target: str) -> Eval:
    """Import a Python file and return the Eval named after ':' (or its only Eval)."""
    file_part, _, name = target.partition(":") if target.count(":") == 1 else (target, "", "")
    path = Path(file_part)
    if not path.is_file():
        raise UsageError(f"eval file not found: {path}")

    module_name = f"evalbar_user_{abs(hash(path.resolve()))}"
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise UsageError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(path.resolve().parent))
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path.pop(0)

    evals = {key: value for key, value in vars(module).items() if isinstance(value, Eval)}
    if name:
        if name not in evals:
            raise UsageError(f"{path} has no Eval named '{name}' (found: {', '.join(evals) or 'none'})")
        return evals[name]
    if len(evals) != 1:
        found = ", ".join(evals) or "none"
        raise UsageError(f"{path} defines {len(evals)} Evals ({found}); pick one with {path}:<name>")
    return next(iter(evals.values()))


if __name__ == "__main__":
    raise SystemExit(main())
