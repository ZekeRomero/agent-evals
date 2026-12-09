"""Scenario files: scripted conversations with expectations on each turn."""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

EXPECT_KEYS = {
    "reply_contains", "reply_contains_any", "reply_not_contains", "reply_matches",
    "tools_called", "tools_not_called", "tool_args", "no_tool_errors", "handed_off",
    "max_tool_calls", "judge",
}
LIST_KEYS = {"reply_contains", "reply_contains_any", "reply_not_contains", "tools_called",
             "tools_not_called"}


class ScenarioError(ValueError):
    """Raised when a scenario file is malformed."""


@dataclass(frozen=True)
class Turn:
    user: str
    expect: dict[str, Any]


@dataclass(frozen=True)
class Scenario:
    id: str
    turns: tuple[Turn, ...]
    description: str = ""
    tags: tuple[str, ...] = ()
    source: str = ""


def _as_list(value: Any) -> list[str]:
    return [str(v) for v in (value if isinstance(value, list) else [value])]


def parse_scenario(raw: Any, source: str = "") -> Scenario:
    where = f"{source}: " if source else ""
    if not isinstance(raw, dict) or not raw.get("id"):
        raise ScenarioError(f"{where}every scenario needs an 'id'")
    sid = str(raw["id"])
    turns_raw = raw.get("turns")
    if not isinstance(turns_raw, list) or not turns_raw:
        raise ScenarioError(f"{where}{sid}: needs at least one turn")
    turns = []
    for number, item in enumerate(turns_raw, 1):
        if not isinstance(item, dict) or not item.get("user"):
            raise ScenarioError(f"{where}{sid}: turn {number} needs a 'user' message")
        expect = dict(item.get("expect") or {})
        unknown = set(expect) - EXPECT_KEYS
        if unknown:
            raise ScenarioError(
                f"{where}{sid}: turn {number} has unknown check(s): {', '.join(sorted(unknown))}"
            )
        for key in LIST_KEYS & set(expect):
            expect[key] = _as_list(expect[key])
        if "reply_matches" in expect:
            try:
                re.compile(str(expect["reply_matches"]))
            except re.error as exc:
                raise ScenarioError(f"{where}{sid}: turn {number} bad regex: {exc}") from None
        if "tool_args" in expect and not (
            isinstance(expect["tool_args"], dict)
            and all(isinstance(v, dict) for v in expect["tool_args"].values())
        ):
            raise ScenarioError(f"{where}{sid}: turn {number} tool_args must map tool -> args")
        turns.append(Turn(str(item["user"]), expect))
    return Scenario(sid, tuple(turns), str(raw.get("description", "")),
                    tuple(_as_list(raw.get("tags") or [])), source)


def load_scenarios(path: str | Path) -> list[Scenario]:
    """Load every scenario from a YAML file, or from all YAML files in a folder."""
    path = Path(path)
    if not path.exists():
        raise ScenarioError(f"no such file or folder: {path}")
    files = sorted(path.glob("**/*.y*ml")) if path.is_dir() else [path]
    scenarios: list[Scenario] = []
    for file in files:
        try:
            data = yaml.safe_load(file.read_text())
        except yaml.YAMLError as exc:
            raise ScenarioError(f"{file}: not valid YAML: {exc}") from None
        if data is None:
            continue
        if isinstance(data, dict):
            data = data.get("scenarios", [data])
        if not isinstance(data, list):
            raise ScenarioError(f"{file}: expected a list of scenarios")
        scenarios.extend(parse_scenario(item, str(file)) for item in data)
    ids = [s.id for s in scenarios]
    dupes = sorted({i for i in ids if ids.count(i) > 1})
    if dupes:
        raise ScenarioError(f"duplicate scenario id(s): {', '.join(dupes)}")
    return scenarios
