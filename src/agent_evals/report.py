"""Turns results into text, Markdown and JSON."""
from __future__ import annotations

import json
import re
from typing import Any

from .adapter import ToolRecord
from .checks import CheckResult
from .runner import ScenarioOutcome, SuiteOutcome, TrialOutcome, TurnOutcome

MARK = {"pass": "PASS ", "fail": "FAIL ", "flaky": "FLAKY", "unchecked": "UNCHECKED",
        "skipped": "SKIPPED"}
NOT_SCORED = {"unchecked": "no checks ran",
              "skipped": "only judge checks, and no judge is configured"}


def _score(outcome: ScenarioOutcome) -> str:
    return f"{outcome.passes}/{outcome.scored}"


def _interval(bounds: tuple[float, float] | None) -> str:
    """ "95% CI 15-85%", or "" when there is no interval to show."""
    if bounds is None:
        return ""
    return f"95% CI {bounds[0]:.0%}-{bounds[1]:.0%}".replace("%-", "-")


def _ci_list(bounds: tuple[float, float] | None) -> list[float] | None:
    return None if bounds is None else [round(bounds[0], 4), round(bounds[1], 4)]


def summary_line(suite: SuiteOutcome) -> str:
    counts = (f"{suite.count('pass')} passed, {suite.count('fail')} failed, "
              f"{suite.count('flaky')} flaky of {len(suite.scenarios)} scenario(s); ")
    if not suite.scored_trials:
        return counts + "no pass rate: nothing was checked"
    line = counts + f"pass rate {suite.pass_rate:.0%} over {suite.trials} trial(s) each"
    if suite.trials > 1:  # one trial per scenario says nothing about run-to-run spread
        line += f" ({_interval(suite.pass_rate_interval())})"
    return line


def not_scored_line(suite: SuiteOutcome) -> str:
    """Says how many scenarios are left out of the pass rate, or "" if none are."""
    parts = []
    if suite.count("unchecked"):
        parts.append(f"{suite.count('unchecked')} unchecked (no checks ran)")
    if suite.count("skipped"):
        parts.append(f"{suite.count('skipped')} skipped (only judge checks)")
    return ", ".join(parts) + "; not counted in the pass rate" if parts else ""


def _duration(seconds: float | None) -> str:
    if seconds is None:
        return "n/a"
    if seconds < 0.001:
        return "<1 ms"
    return f"{seconds * 1000:.0f} ms" if seconds < 1 else f"{seconds:.2f} s"


def latency_line(suite: SuiteOutcome) -> str:
    latency = suite.latency()
    if not latency["turns"]:
        return ""
    return (f"turn latency: p50 {_duration(latency['p50'])}, p95 {_duration(latency['p95'])} "
            f"over {latency['turns']} turn(s)")


def to_text(suite: SuiteOutcome) -> str:
    lines = []
    for outcome in suite.scenarios:
        note = NOT_SCORED.get(outcome.status, _score(outcome))
        if outcome.status not in NOT_SCORED and suite.trials > 1:
            note += f", {_interval(outcome.pass_rate_interval())}"
        lines.append(f"{MARK[outcome.status]} {outcome.scenario.id}  ({note})")
        for number, turn, check in outcome.first_failures():
            lines.append(f"        turn {number}: {check.name}")
            if check.detail:
                lines.append(f"          {check.detail}")
        for number, turn, check in outcome.skipped_checks():
            lines.append(f"        turn {number}: skipped: {check.name}")
    lines.append("")
    lines.append(summary_line(suite))
    if not_scored_line(suite):
        lines.append(not_scored_line(suite))
    if suite.skipped_checks:
        lines.append(f"{suite.skipped_checks} judge check(s) skipped: no judge configured")
    if latency_line(suite):
        lines.append(latency_line(suite))
    return "\n".join(lines)


def _cell(text: str) -> str:
    """Text made safe for a Markdown table cell."""
    return " ".join(str(text).replace("\\", "\\\\").replace("|", "\\|").split())


def _code(text: str) -> str:
    """Text as an inline code span, whatever backticks it contains."""
    text = " ".join(str(text).split())
    fence = "`" * (max((len(run) for run in re.findall(r"`+", text)), default=0) + 1)
    pad = " " if text.startswith("`") or text.endswith("`") else ""
    return f"{fence}{pad}{text}{pad}{fence}"


def _quote(text: str) -> str:
    """Multi-line text kept inside the list item it belongs to."""
    return str(text).replace("\n", "\n  ")


def _json_text(value: Any) -> str:
    return json.dumps(_jsonable(value), ensure_ascii=False)


def _transcript(outcome: ScenarioOutcome, number: int, trial: TrialOutcome) -> list[str]:
    lines = ["", f"### {outcome.scenario.id}: trial {number} of {len(outcome.trials)} "
                 f"({trial.status})"]
    for turn_number, turn in enumerate(trial.turns, 1):
        lines += ["", f"{turn_number}. **Caller:** {_quote(turn.user)}", "",
                  f"   **Agent:** {_quote(turn.reply) if turn.reply else '(no reply)'}", ""]
        if turn.duration is not None:
            lines.append(f"   - took {_duration(turn.duration)}")
        for call in turn.tool_calls:
            lines.append(f"   - tool {_code(f'{call.name}({_json_text(call.args)})')} returned "
                         f"{_code(_json_text(call.result))}")
        if turn.handed_off:
            lines.append("   - handed off to a person")
        lines += _check_lines(turn.checks)
    if trial.state_checks:
        lines += ["", "End state:", ""] + _check_lines(trial.state_checks)
    return lines


def _check_lines(checks: tuple[CheckResult, ...]) -> list[str]:
    lines = []
    for check in checks:
        detail = f" ({_quote(check.detail)})" if check.detail and check.status != "pass" else ""
        lines.append(f"   - {check.status.upper()}: {check.name}{detail}")
    return lines


def to_markdown(suite: SuiteOutcome, title: str = "Agent eval report",
                transcripts: bool = False) -> str:
    """A Markdown report. With `transcripts`, the first failing conversation of every
    failing or flaky scenario is written out turn by turn."""
    lines = [f"# {title}", "", summary_line(suite) + "."]
    lines += [extra + "." for extra in (not_scored_line(suite), latency_line(suite)) if extra]
    lines += ["", "| Scenario | Result | Passes | Tags |", "| --- | --- | --- | --- |"]
    for o in suite.scenarios:
        lines.append(f"| {_cell(o.scenario.id)} | {o.status} | {_score(o)} | "
                     f"{_cell(', '.join(o.scenario.tags))} |")
    failing = [o for o in suite.scenarios if o.status in ("fail", "flaky")]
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
                    lines.append(f"  - {_quote(check.detail)}")
    if transcripts and failing:
        lines += ["", "## Transcripts"]
        for o in failing:
            found = o.first_failing_trial()
            if found:
                lines += _transcript(o, *found)
    return "\n".join(lines) + "\n"


def _jsonable(value: Any) -> Any:
    """`value` with anything JSON can't hold replaced by its repr."""
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    if isinstance(value, dict):
        return {k if isinstance(k, str) else repr(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return repr(value)


def _tool_dict(call: ToolRecord) -> dict[str, Any]:
    return {"name": call.name, "args": _jsonable(call.args), "result": _jsonable(call.result)}


def _turn_dict(turn: TurnOutcome) -> dict[str, Any]:
    return {
        "user": turn.user,
        "reply": turn.reply,
        "handed_off": turn.handed_off,
        "duration_s": None if turn.duration is None else round(turn.duration, 6),
        "tool_calls": [_tool_dict(c) for c in turn.tool_calls],
        "checks": _check_dicts(turn.checks),
    }


def _check_dicts(checks: tuple[CheckResult, ...]) -> list[dict[str, Any]]:
    return [{"name": c.name, "status": c.status, "detail": c.detail} for c in checks]


def _trial_dict(trial: TrialOutcome) -> dict[str, Any]:
    data: dict[str, Any] = {"status": trial.status, "duration_s": round(trial.duration, 6),
                            "turns": [_turn_dict(turn) for turn in trial.turns]}
    if trial.state_checks:  # only scenarios with final_state get the key
        data["final_state"] = {"state": _jsonable(trial.state),
                               "checks": _check_dicts(trial.state_checks)}
    return data


def _seconds(value: float | None) -> float | None:
    return None if value is None else round(value, 6)


def to_dict(suite: SuiteOutcome) -> dict[str, Any]:
    latency = suite.latency()
    return {
        "format": 2,
        "pass_rate": round(suite.pass_rate, 4),
        "pass_rate_ci": _ci_list(suite.pass_rate_interval()),
        "trials": suite.trials,
        "scored_trials": suite.scored_trials,
        "passed": suite.count("pass"),
        "failed": suite.count("fail"),
        "flaky": suite.count("flaky"),
        "unchecked": suite.count("unchecked"),
        "skipped": suite.count("skipped"),
        "skipped_checks": suite.skipped_checks,
        "latency": {"turns": latency["turns"], "p50_s": _seconds(latency["p50"]),
                    "p95_s": _seconds(latency["p95"])},
        "scenarios": [
            {
                "id": o.scenario.id,
                "status": o.status,
                "passes": o.passes,
                "scored": o.scored,
                "tags": list(o.scenario.tags),
                # the failed checks of the first failing trial, as in format 1
                "failures": [
                    {"turn": n, "user": t.user, "reply": t.reply, "check": c.name,
                     "detail": c.detail}
                    for n, t, c in o.first_failures()
                ],
                "trials": [_trial_dict(trial) for trial in o.trials],
                "pass_rate_ci": _ci_list(o.pass_rate_interval()),
            }
            for o in suite.scenarios
        ],
    }


def to_json(suite: SuiteOutcome) -> str:
    return json.dumps(to_dict(suite), indent=2)
