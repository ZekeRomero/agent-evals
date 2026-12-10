"""End-state checks: what the agent's world looks like once the conversation is over.

A reply can say "you're booked for Thursday" while the calendar holds two
bookings, or none. Checking the state the agent leaves behind catches that,
and it does not care how the agent phrased things or in which order it called
its tools, so the same check survives a prompt rewrite.
"""
from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from .checks import CheckResult, _same

KINDS = ("equals", "count", "contains", "absent")


@dataclass(frozen=True)
class StateCheck:
    """One assertion from a scenario's `final_state:` block."""
    path: str
    kind: str                         # one of KINDS
    value: Any                        # what to compare with; for absent, True or a mapping
    where: Mapping[str, Any] | None = None   # count only: count the list items that match

    @property
    def name(self) -> str:
        if self.kind == "equals":
            claim = f"equals {_show(self.value)}"
        elif self.kind == "count":
            claim = f"has {self.value} item(s)" + (
                f" matching {_show(self.where)}" if self.where else "")
        elif self.kind == "contains":
            claim = f"contains {_show(self.value)}"
        elif self.value is True:
            claim = "is absent"
        else:
            claim = f"has no item matching {_show(self.value)}"
        return f"final state: {self.path} {claim}"


def _show(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def lookup(data: Any, path: str) -> tuple[bool, Any]:
    """Follow a dotted path through mappings and lists (numbers index lists).

    Returns (found, value) so a missing key and a key holding null can be told apart.
    """
    current = data
    for part in path.split("."):
        if isinstance(current, Mapping) and part in current:
            current = current[part]
        elif isinstance(current, list) and part.isdigit() and int(part) < len(current):
            current = current[int(part)]
        else:
            return False, None
    return True, current


def _matches(wanted: Any, item: Any) -> bool:
    """A mapping matches an item holding at least those keys with equal values;
    anything else must be equal."""
    if isinstance(wanted, Mapping):
        return isinstance(item, Mapping) and all(
            key in item and _same(value, item[key]) for key, value in wanted.items())
    return _same(wanted, item)


def _result(check: StateCheck, passed: bool, detail: str = "") -> CheckResult:
    return CheckResult(check.name, passed, "" if passed else detail)


def evaluate_state(checks: tuple[StateCheck, ...], state: Any) -> list[CheckResult]:
    """Run every check against `state`, the dict the agent's `state()` returned."""
    return [_evaluate(check, state) for check in checks]


def _evaluate(check: StateCheck, state: Any) -> CheckResult:
    found, actual = lookup(state, check.path)
    if check.kind == "absent" and check.value is True:
        return _result(check, not found or actual is None, f"it is {_show(actual)}")
    if not found:
        return _result(check, False, f"{check.path} is not in the state")
    if check.kind == "equals":
        return _result(check, _same(check.value, actual), f"it is {_show(actual)}")
    if check.kind == "contains":
        if isinstance(actual, str) and isinstance(check.value, str):
            return _result(check, check.value.lower() in actual.lower(),
                           f"it is {_show(actual)}")
        if isinstance(actual, list):
            return _result(check, any(_matches(check.value, item) for item in actual),
                           f"no item matches; the list is {_show(actual)}")
        return _result(check, False, f"it is {_show(actual)}, not a list or text")
    if not isinstance(actual, list):
        return _result(check, False, f"it is {_show(actual)}, not a list")
    if check.kind == "count":
        hits = [item for item in actual if not check.where or _matches(check.where, item)]
        return _result(check, len(hits) == check.value, f"found {len(hits)}")
    hits = [item for item in actual if _matches(check.value, item)]   # absent: {mapping}
    return _result(check, not hits, f"found {_show(hits)}")
