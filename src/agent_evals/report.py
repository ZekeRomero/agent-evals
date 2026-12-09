"""Turns results into text, Markdown and JSON."""
from __future__ import annotations

import json
from typing import Any

from .runner import SuiteOutcome

MARK = {"pass": "PASS ", "fail": "FAIL ", "flaky": "FLAKY"}


def summary_line(suite: SuiteOutcome) -> str:
    return (f"{suite.count('pass')} passed, {suite.count('fail')} failed, "
            f"{suite.count('flaky')} flaky of {len(suite.scenarios)} scenario(s); "
            f"pass rate {suite.pass_rate:.0%} over {suite.trials} trial(s) each")


def to_text(suite: SuiteOutcome) -> str:
    lines = []
    for outcome in suite.scenarios:
        lines.append(f"{MARK[outcome.status]} {outcome.scenario.id}  "
                     f"({outcome.passes}/{len(outcome.trials)})")
        for number, turn, check in outcome.first_failures():
            lines.append(f"        turn {number}: {check.name}")
            if check.detail:
                lines.append(f"          {check.detail}")
    lines.append("")
    lines.append(summary_line(suite))
    if suite.skipped_checks:
        lines.append(f"{suite.skipped_checks} judge check(s) skipped: no judge configured")
    return "\n".join(lines)


def to_markdown(suite: SuiteOutcome, title: str = "Agent eval report") -> str:
    lines = [f"# {title}", "", summary_line(suite) + ".", "",
             "| Scenario | Result | Passes | Tags |", "| --- | --- | --- | --- |"]
    for o in suite.scenarios:
        lines.append(f"| {o.scenario.id} | {o.status} | {o.passes}/{len(o.trials)} | "
                     f"{', '.join(o.scenario.tags)} |")
    failing = [o for o in suite.scenarios if o.status != "pass"]
    if failing:
        lines += ["", "## Failures"]
        for o in failing:
            lines += ["", f"### {o.scenario.id}"]
            if o.scenario.description:
                lines.append(o.scenario.description)
            for number, turn, check in o.first_failures():
                lines += ["", f"- **Turn {number}** (caller: \"{turn.user}\")",
                          f"  - Failed: {check.name}"]
                if check.detail:
                    lines.append(f"  - {check.detail}")
    return "\n".join(lines) + "\n"


def to_dict(suite: SuiteOutcome) -> dict[str, Any]:
    return {
        "pass_rate": round(suite.pass_rate, 4),
        "trials": suite.trials,
        "passed": suite.count("pass"),
        "failed": suite.count("fail"),
        "flaky": suite.count("flaky"),
        "skipped_checks": suite.skipped_checks,
        "scenarios": [
            {
                "id": o.scenario.id,
                "status": o.status,
                "passes": o.passes,
                "tags": list(o.scenario.tags),
                "failures": [
                    {"turn": n, "user": t.user, "reply": t.reply, "check": c.name,
                     "detail": c.detail}
                    for n, t, c in o.first_failures()
                ],
            }
            for o in suite.scenarios
        ],
    }


def to_json(suite: SuiteOutcome) -> str:
    return json.dumps(to_dict(suite), indent=2)
