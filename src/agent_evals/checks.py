"""The checks a turn can be held to. Each returns pass/fail with a reason."""
from __future__ import annotations

import inspect
import re
from dataclasses import dataclass
from typing import Any, Callable

from . import _regex
from .adapter import ToolRecord, TurnResult

# A judge takes (rubric, user message, agent reply) and returns (verdict, reason), where
# the verdict is True/False or the string "PASS"/"FAIL". A judge that also accepts a
# `context` argument is given a JudgeContext with the rest of the conversation.
Judge = Callable[..., Any]

DEFAULT_REGEX_TIMEOUT = _regex.DEFAULT_TIMEOUT


@dataclass(frozen=True)
class JudgeContext:
    """What a judge can see besides the rubric, the caller's line and the reply."""
    history: tuple[tuple[str, str], ...] = ()   # earlier (caller, agent) turns, oldest first
    tool_calls: tuple[ToolRecord, ...] = ()     # the tool calls made on the turn being judged
    handed_off: bool = False


@dataclass(frozen=True)
class CheckResult:
    name: str
    passed: bool
    detail: str = ""
    skipped: bool = False

    @property
    def status(self) -> str:
        """"pass", "fail" or "skipped". A skipped check was not evaluated at all."""
        if self.skipped:
            return "skipped"
        return "pass" if self.passed else "fail"


def _has(text: str, needle: str) -> bool:
    return needle.lower() in text.lower()


def _has_word(text: str, needle: str) -> bool:
    """`needle` appears with no letter, digit or underscore directly before or after it."""
    return re.search(rf"(?<!\w){re.escape(needle)}(?!\w)", text, re.I) is not None


def _same(wanted: Any, actual: Any) -> bool:
    """Equality that does not treat True as 1 (or False as 0)."""
    if isinstance(wanted, bool) or isinstance(actual, bool):
        return isinstance(wanted, bool) and isinstance(actual, bool) and wanted == actual
    if isinstance(wanted, dict):
        return (isinstance(actual, dict) and wanted.keys() == actual.keys()
                and all(_same(v, actual[k]) for k, v in wanted.items()))
    if isinstance(wanted, (list, tuple)):
        return (isinstance(actual, (list, tuple)) and len(wanted) == len(actual)
                and all(_same(w, a) for w, a in zip(wanted, actual)))
    return bool(wanted == actual)


def _phrases(out: list[CheckResult], needles: list[str], reply: str, label: str,
             found: Callable[[str, str], bool], want: bool) -> None:
    for needle in needles:
        name = f"reply {label} {needle!r}"
        if not needle.strip():
            out.append(CheckResult(name, False, "the phrase is empty, so it checks nothing"))
        else:
            out.append(CheckResult(name, found(reply, needle) == want, f"reply was: {reply!r}"))


def _accepts_context(judge: Judge) -> bool:
    try:
        parameters = inspect.signature(judge).parameters.values()
    except (TypeError, ValueError):
        return False
    return any(p.name == "context" or p.kind is p.VAR_KEYWORD for p in parameters)


def _verdict(returned: Any) -> tuple[bool, str]:
    """Read what a judge returned. Anything but a clear verdict is a failure."""
    verdict, reason = returned, ""
    if isinstance(returned, (tuple, list)):
        if len(returned) != 2:
            return False, f"judge returned {returned!r}; expected (verdict, reason)"
        verdict, reason = returned[0], "" if returned[1] is None else str(returned[1])
    if isinstance(verdict, bool):
        return verdict, reason
    if isinstance(verdict, str) and verdict.strip().upper() in {"PASS", "FAIL"}:
        return verdict.strip().upper() == "PASS", reason
    return False, (f"judge returned the verdict {verdict!r}; expected True, False, "
                   "'PASS' or 'FAIL'")


def _judge_check(rubric: str, user: str, turn: TurnResult, judge: Judge | None,
                 history: tuple[tuple[str, str], ...]) -> CheckResult:
    name = f"judge: {rubric}"
    if judge is None:
        return CheckResult(name, True, "no judge configured", skipped=True)
    try:
        if _accepts_context(judge):
            context = JudgeContext(tuple(history), tuple(turn.tool_calls), turn.handed_off)
            returned = judge(rubric, user, turn.text, context=context)
        else:
            returned = judge(rubric, user, turn.text)
    except Exception as exc:  # a broken judge must not pass silently
        return CheckResult(name, False, f"judge raised {type(exc).__name__}: {exc}")
    return CheckResult(name, *_verdict(returned))


def _regex_check(pattern: str, reply: str, timeout: float) -> CheckResult:
    name = f"reply matches /{pattern}/"
    if not pattern:
        return CheckResult(name, False, "the pattern is empty, so it checks nothing")
    try:
        return CheckResult(name, _regex.search(pattern, reply, timeout), f"reply was: {reply!r}")
    except _regex.RegexTimeout:
        return CheckResult(name, False, f"the pattern timed out after {timeout:g}s on a "
                                        f"{len(reply)}-character reply; simplify the pattern")
    except (_regex.RegexUnavailable, ValueError) as exc:
        return CheckResult(name, False, f"the pattern could not be run: {exc}")


def evaluate(expect: dict[str, Any], user: str, turn: TurnResult, judge: Judge | None = None,
             *, history: tuple[tuple[str, str], ...] = (),
             regex_timeout: float = DEFAULT_REGEX_TIMEOUT) -> list[CheckResult]:
    """Evaluate one turn's expectations. `expect` is as scenario.validate_expect returns it."""
    out: list[CheckResult] = []
    called = [c.name for c in turn.tool_calls]

    _phrases(out, expect.get("reply_contains", []), turn.text, "contains", _has, True)
    if "reply_contains_any" in expect:
        options = expect["reply_contains_any"]
        name = f"reply contains any of {options}"
        if not options or not all(o.strip() for o in options):
            out.append(CheckResult(name, False, "a phrase is empty or there are none, so this "
                                                "checks nothing"))
        else:
            out.append(CheckResult(name, any(_has(turn.text, o) for o in options),
                                   f"reply was: {turn.text!r}"))
    _phrases(out, expect.get("reply_not_contains", []), turn.text, "does not contain", _has,
             False)
    _phrases(out, expect.get("reply_contains_word", []), turn.text, "contains the word",
             _has_word, True)
    _phrases(out, expect.get("reply_not_contains_word", []), turn.text,
             "does not contain the word", _has_word, False)
    if "reply_matches" in expect:
        out.append(_regex_check(str(expect["reply_matches"]), turn.text, regex_timeout))
    for tool in expect.get("tools_called", []):
        out.append(CheckResult(f"calls {tool}", tool in called, f"called: {called or 'nothing'}"))
    for tool in expect.get("tools_not_called", []):
        out.append(CheckResult(f"does not call {tool}", tool not in called,
                               f"called: {called}"))
    for tool, wanted in (expect.get("tool_args") or {}).items():
        seen = [c.args for c in turn.tool_calls if c.name == tool]
        matches = [args for args in seen
                   if all(_same(v, args.get(k)) for k, v in wanted.items())]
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
        out.append(_judge_check(str(expect["judge"]), user, turn, judge, history))
    return out
