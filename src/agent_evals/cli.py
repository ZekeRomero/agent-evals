"""Run scenario tests against an agent."""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from . import report
from .adapter import load_agent
from .runner import run_suite
from .scenario import ScenarioError, load_scenarios


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="agent-evals", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="run scenarios against an agent")
    run.add_argument("scenarios", help="a scenario YAML file or a folder of them")
    run.add_argument("--agent", required=True, help="factory as 'package.module:function'")
    run.add_argument("--trials", type=int, default=1,
                     help="runs per scenario; use more than 1 for a real model")
    run.add_argument("--min-pass-rate", type=float, default=1.0,
                     help="exit with status 1 below this pass rate (0 to 1)")
    run.add_argument("--tag", action="append", default=[], help="only run scenarios with this tag")
    run.add_argument("--judge", choices=["none", "claude"], default="none")
    run.add_argument("--json", dest="json_path", help="write full results as JSON")
    run.add_argument("--md", dest="md_path", help="write a Markdown report")

    check = sub.add_parser("check", help="validate scenario files without running them")
    check.add_argument("scenarios")

    diff = sub.add_parser("compare", help="compare two JSON result files; exit 1 on regressions")
    diff.add_argument("before")
    diff.add_argument("after")

    args = parser.parse_args(argv)

    if args.command == "compare":
        from .compare import compare, to_text

        try:
            result = compare(args.before, args.after)
        except ValueError as exc:
            print(f"Compare error: {exc}", file=sys.stderr)
            return 2
        print(to_text(result))
        return 1 if result.regressed else 0
    sys.path.insert(0, os.getcwd())  # so --agent can name a module in the current folder

    try:
        scenarios = load_scenarios(args.scenarios)
    except ScenarioError as exc:
        print(f"Scenario error: {exc}", file=sys.stderr)
        return 2

    if args.command == "check":
        turns = sum(len(s.turns) for s in scenarios)
        print(f"{len(scenarios)} scenario(s), {turns} turn(s): OK")
        return 0

    try:
        factory = load_agent(args.agent)
    except ValueError as exc:
        print(f"Agent error: {exc}", file=sys.stderr)
        return 2
    if not 0 <= args.min_pass_rate <= 1:
        print("--min-pass-rate must be between 0 and 1", file=sys.stderr)
        return 2

    judge = None
    if args.judge == "claude":
        from .judges import ClaudeJudge

        judge = ClaudeJudge()

    suite = run_suite(scenarios, factory, trials=args.trials, judge=judge, tags=args.tag)
    if not suite.scenarios:
        print("No scenarios matched.", file=sys.stderr)
        return 2
    print(report.to_text(suite))
    if args.json_path:
        Path(args.json_path).write_text(report.to_json(suite))
    if args.md_path:
        Path(args.md_path).write_text(report.to_markdown(suite))
    return 0 if suite.pass_rate >= args.min_pass_rate else 1


if __name__ == "__main__":
    raise SystemExit(main())
