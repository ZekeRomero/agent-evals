"""Run scenario tests against an agent.

Exit status: 0 the run met --min-pass-rate (or compare found nothing worse);
1 it did not (or compare found a regression); 2 the command, a scenario file or
the agent could not be used as given; 3 the harness itself failed.
"""
from __future__ import annotations

import argparse
import os
import sys
import traceback
from pathlib import Path

from . import report
from .adapter import load_agent
from .checks import DEFAULT_REGEX_TIMEOUT
from .runner import run_suite
from .scenario import ScenarioError, lint, load

EXIT_OK, EXIT_BELOW, EXIT_USAGE, EXIT_HARNESS = 0, 1, 2, 3


class _Usage(Exception):
    """A mistake in how the command was called; printed without a traceback."""


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="agent-evals", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="run scenarios against an agent")
    run.add_argument("scenarios", help="a scenario YAML file or a folder of them")
    run.add_argument("--agent", required=True, help="factory as 'package.module:function'")
    run.add_argument("--trials", type=int, default=1,
                     help="runs per scenario; use more than 1 for a real model")
    run.add_argument("--workers", type=int, default=1,
                     help="trials to run at the same time (default 1)")
    run.add_argument("--turn-timeout", type=float, default=None, metavar="SECONDS",
                     help="fail a turn if the agent takes longer than this to answer")
    run.add_argument("--regex-timeout", type=float, default=DEFAULT_REGEX_TIMEOUT,
                     metavar="SECONDS",
                     help="fail a reply_matches check whose pattern runs longer than this "
                          f"(default {DEFAULT_REGEX_TIMEOUT:g})")
    run.add_argument("--min-pass-rate", type=float, default=1.0,
                     help="exit with status 1 below this pass rate (0 to 1)")
    run.add_argument("--tag", action="append", default=[], help="only run scenarios with this tag")
    run.add_argument("--judge", choices=["none", "claude"], default="none")
    run.add_argument("--json", dest="json_path",
                     help="write full results, with every trial's transcript, as JSON")
    run.add_argument("--md", dest="md_path", help="write a Markdown report")
    run.add_argument("--transcripts", action="store_true",
                     help="with --md: include the conversation for failing and flaky scenarios")

    check = sub.add_parser("check", help="validate scenario files without running them")
    check.add_argument("scenarios")

    diff = sub.add_parser("compare", help="compare two JSON result files; exit 1 on regressions")
    diff.add_argument("before")
    diff.add_argument("after")
    diff.add_argument("--allow-removed", action="store_true",
                      help="do not exit 1 just because a scenario is missing from the second file")
    diff.add_argument("--min-drop", type=float, default=None, metavar="RATE",
                      help="treat a change in a scenario's pass rate smaller than this "
                           "(0 to 1, e.g. 0.3) as noise, not a regression")
    diff.add_argument("--significance", type=float, default=None, metavar="ALPHA",
                      help="count a change only if Fisher's exact test on the pass counts "
                           "gives p below ALPHA (e.g. 0.05)")
    return parser


def _error(kind: str, message: object) -> int:
    print(f"{kind}: {message}", file=sys.stderr)
    return EXIT_USAGE


def _check_writable(path: str, option: str) -> None:
    """Fail before the run, not after it, if a report can't be written where asked."""
    target = Path(path)
    if target.is_dir():
        raise _Usage(f"cannot write {option} {path}: it is a folder")
    parent = target.parent
    if not parent.is_dir():
        raise _Usage(f"cannot write {option} {path}: the folder {parent} does not exist")
    if not os.access(parent, os.W_OK):
        raise _Usage(f"cannot write {option} {path}: no permission to write in {parent}")


def _write(path: str, option: str, content: str) -> None:
    try:
        Path(path).write_text(content, encoding="utf-8")
    except OSError as exc:
        raise _Usage(f"cannot write {option} {path}: {exc}") from None


def _compare(args: argparse.Namespace) -> int:
    from .compare import compare, to_text

    if args.min_drop is not None and not 0 <= args.min_drop <= 1:
        raise _Usage("--min-drop must be between 0 and 1")
    if args.significance is not None and not 0 < args.significance < 1:
        raise _Usage("--significance must be more than 0 and less than 1")
    try:
        result = compare(args.before, args.after, allow_removed=args.allow_removed,
                         min_drop=args.min_drop, significance=args.significance)
    except ValueError as exc:
        return _error("Compare error", exc)
    print(to_text(result))
    return EXIT_BELOW if result.regressed else EXIT_OK


def _load(path: str):
    loaded = load(path)
    for file, why in loaded.skipped_files:
        print(f"note: skipped {file} ({why})", file=sys.stderr)
    return loaded.scenarios


def _run(args: argparse.Namespace) -> int:
    if args.trials < 1:
        raise _Usage("--trials must be at least 1")
    if args.workers < 1:
        raise _Usage("--workers must be at least 1")
    if args.turn_timeout is not None and not args.turn_timeout > 0:
        raise _Usage("--turn-timeout must be more than 0 seconds")
    if not args.regex_timeout > 0:
        raise _Usage("--regex-timeout must be more than 0 seconds")
    if not 0 <= args.min_pass_rate <= 1:
        raise _Usage("--min-pass-rate must be between 0 and 1")
    if args.transcripts and not args.md_path:
        raise _Usage("--transcripts needs --md, the report the transcripts are written to")
    for path, option in ((args.json_path, "--json"), (args.md_path, "--md")):
        if path:
            _check_writable(path, option)

    try:
        scenarios = _load(args.scenarios)
    except ScenarioError as exc:
        return _error("Scenario error", exc)
    sys.path.insert(0, os.getcwd())  # so --agent can name a module in the current folder
    try:
        factory = load_agent(args.agent)
    except ValueError as exc:
        return _error("Agent error", exc)

    judge = None
    if args.judge == "claude":
        try:
            from .judges import ClaudeJudge

            judge = ClaudeJudge()
        except ImportError:
            return _error("Judge error", "--judge claude needs the anthropic package: "
                                         "pip install 'agent-evals[claude]'")
        except Exception as exc:  # most often a missing ANTHROPIC_API_KEY
            return _error("Judge error", f"could not set up the Claude judge: {exc}")

    suite = run_suite(scenarios, factory, trials=args.trials, judge=judge, tags=args.tag,
                      workers=args.workers, turn_timeout=args.turn_timeout,
                      regex_timeout=args.regex_timeout)
    if not suite.scenarios:
        return _error("Error", "No scenarios matched.")
    print(report.to_text(suite))
    if args.json_path:
        _write(args.json_path, "--json", report.to_json(suite))
    if args.md_path:
        _write(args.md_path, "--md", report.to_markdown(suite, transcripts=args.transcripts))
    if not suite.scored_trials:
        print("Nothing was checked, so there is no pass rate to meet. Add expectations to the "
              "scenarios, or configure a judge if they only have judge checks.", file=sys.stderr)
        return EXIT_OK if args.min_pass_rate == 0 else EXIT_BELOW
    return EXIT_OK if suite.pass_rate >= args.min_pass_rate else EXIT_BELOW


def _check(args: argparse.Namespace) -> int:
    try:
        scenarios = _load(args.scenarios)
    except ScenarioError as exc:
        return _error("Scenario error", exc)
    for warning in lint(scenarios):
        print(f"warning: {warning}", file=sys.stderr)
    turns = sum(len(s.turns) for s in scenarios)
    print(f"{len(scenarios)} scenario(s), {turns} turn(s): OK")
    return EXIT_OK


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)  # argparse exits with status 2 on bad arguments
    try:
        if args.command == "compare":
            return _compare(args)
        if args.command == "check":
            return _check(args)
        return _run(args)
    except _Usage as exc:
        return _error("Error", exc)
    except KeyboardInterrupt:
        print("Interrupted.", file=sys.stderr)
        return 130
    except Exception as exc:
        if os.environ.get("AGENT_EVALS_DEBUG"):
            traceback.print_exc()
        print(f"Internal error: {type(exc).__name__}: {exc}\n"
              "This is a problem in agent-evals, not in your scenarios or agent. "
              "Set AGENT_EVALS_DEBUG=1 to see the traceback.", file=sys.stderr)
        return EXIT_HARNESS


if __name__ == "__main__":
    raise SystemExit(main())
