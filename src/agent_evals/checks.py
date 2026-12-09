"""The checks a turn can be held to. Each returns pass/fail with a reason."""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Callable

from .adapter import TurnResult

# A judge takes (rubric, user message, agent reply) and returns (passed, reason).
Judge = Callable[[str, str, str], tuple[bool, str]]


@dataclass(frozen=True)
class CheckResult:
    name: str
    passed: bool
    detail: str = ""
    skipped: bool = False


def _has(text: str, needle: str) -> bool:
    return needle.lower() in text.lower()


def evaluate(expect: dict[str, Any], user: str, turn: TurnResult,
             judge: Judge | None = None) -> list[CheckResult]:
    out: list[CheckResult] = []
    called = [c.name for c in turn.tool_calls]

    for needle in expect.get("reply_contains", []):
        out.append(CheckResult(f"reply contains {needle!r}", _has(turn.text, needle),
                               f"reply was: {turn.text!r}"))
    if "reply_contains_any" in expect:
        options = expect["reply_contains_any"]
        out.append(CheckResult(f"reply contains any of {options}",
                               any(_has(turn.text, o) for o in options),
                               f"reply was: {turn.text!r}"))
    for needle in expect.get("reply_not_contains", []):
        out.append(CheckResult(f"reply does not contain {needle!r}",
                               not _has(turn.text, needle), f"reply was: {turn.text!r}"))
    if "reply_matches" in expect:
        pattern = str(expect["reply_matches"])
        out.append(CheckResult(f"reply matches /{pattern}/",
                               re.search(pattern, turn.text, re.I | re.S) is not None,
                               f"reply was: {turn.text!r}"))
    for tool in expect.get("tools_called", []):
        out.append(CheckResult(f"calls {tool}", tool in called, f"called: {called or 'nothing'}"))
    for tool in expect.get("tools_not_called", []):
        out.append(CheckResult(f"does not call {tool}", tool not in called,
                               f"called: {called}"))
    for tool, wanted in (expect.get("tool_args") or {}).items():
        matches = [c for c in turn.tool_calls if c.name == tool
                   and all(c.args.get(k) == v for k, v in wanted.items())]
        seen = [c.args for c in turn.tool_calls if c.name == tool]
        out.append(CheckResult(f"{tool} called with {wanted}", bool(matches),
                               f"{tool} args seen: {seen or 'not called'}"))
    if expect.get("no_tool_errors"):
        errors = [f"{c.name}: {c.result['error']}" for c in turn.tool_calls if c.errored]
        out.append(CheckResult("no tool errors", not errors, "; ".join(errors)))
    if "handed_off" in expect:
        want = bool(expect["handed_off"])
        out.append(CheckResult(f"handed off is {want}", turn.handed_off == want,
                               f"handed off was {turn.handed_off}"))
    if "max_tool_calls" in expect:
        limit = int(expect["max_tool_calls"])
        out.append(CheckResult(f"at most {limit} tool call(s)", len(called) <= limit,
                               f"made {len(called)}: {called}"))
    if "judge" in expect:
        rubric = str(expect["judge"])
        if judge is None:
            out.append(CheckResult(f"judge: {rubric}", True, "no judge configured",
                                   skipped=True))
        else:
            try:
                passed, reason = judge(rubric, user, turn.text)
            except Exception as exc:  # a broken judge must not pass silently
                passed, reason = False, f"judge raised {type(exc).__name__}: {exc}"
            out.append(CheckResult(f"judge: {rubric}", bool(passed), reason))
    return out
