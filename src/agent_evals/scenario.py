"""Scenario files: scripted conversations with expectations on each turn.

Every check value is type-checked when the file loads, so a file that passes
`agent-evals check` cannot fail later for a reason that was visible in the file.
YAML converts some unquoted text on its own (`yes` becomes true, `14:00` becomes
840, `2026-12-10` becomes a date); where a check wants text, those conversions
are reported as errors that say what to quote instead of being checked as
something the author never wrote.
"""
from __future__ import annotations

import datetime
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from .state import KINDS, StateCheck

PHRASE_KEYS = ("reply_contains", "reply_contains_any", "reply_not_contains",
               "reply_contains_word", "reply_not_contains_word")
TOOL_LIST_KEYS = ("tools_called", "tools_not_called")
LIST_KEYS = set(PHRASE_KEYS) | set(TOOL_LIST_KEYS)
BOOL_KEYS = ("no_tool_errors", "handed_off")
EXPECT_KEYS = LIST_KEYS | set(BOOL_KEYS) | {"reply_matches", "tool_args", "max_tool_calls",
                                             "judge"}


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
    final_state: tuple[StateCheck, ...] = ()   # checked against agent.state() at the end


@dataclass(frozen=True)
class Loaded:
    """What `load` found: the scenarios, and the YAML files in a folder that held none."""
    scenarios: list[Scenario]
    skipped_files: list[tuple[str, str]] = field(default_factory=list)  # (path, why)


# --- reading YAML without losing what the author typed ------------------------------------

class _Converted:
    """A scalar that YAML turned into something other than text, with the original text."""
    __slots__ = ("value", "text", "line")

    def __init__(self, value: Any, text: str, line: int):
        self.value, self.text, self.line = value, text, line


class _Loader(yaml.SafeLoader):
    """SafeLoader that remembers the source text of every non-string scalar."""

    def construct_mapping(self, node: Any, deep: bool = False) -> dict[Any, Any]:
        mapping = super().construct_mapping(node, deep=deep)
        return {_plain(key): value for key, value in mapping.items()}


def _remembering(kind: str) -> Any:
    original = yaml.SafeLoader.yaml_constructors[f"tag:yaml.org,2002:{kind}"]

    def construct(loader: Any, node: Any) -> Any:
        if not isinstance(node, yaml.ScalarNode):
            return original(loader, node)
        return _Converted(original(loader, node), node.value, node.start_mark.line + 1)

    return construct


for _kind in ("bool", "int", "float", "null", "timestamp"):
    _Loader.add_constructor(f"tag:yaml.org,2002:{_kind}", _remembering(_kind))


def _plain(value: Any) -> Any:
    """Drop the remembered source text, leaving ordinary Python values."""
    if isinstance(value, _Converted):
        return value.value
    if isinstance(value, dict):
        return {_plain(k): _plain(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_plain(v) for v in value]
    return value


def _line(value: Any) -> str:
    return f" (line {value.line})" if isinstance(value, _Converted) else ""


def _describe(value: Any) -> str:
    value = _plain(value)
    if isinstance(value, bool):
        return f"the boolean {str(value).lower()}"
    if value is None:
        return "null"
    if isinstance(value, (int, float)):
        return f"the number {value}"
    if isinstance(value, str):
        return f'the text "{value}"'
    if isinstance(value, (datetime.date, datetime.datetime)):
        return f"the date {value}"
    return {dict: "a mapping", list: "a list"}.get(type(value), f"a {type(value).__name__}")


def _text(value: Any, what: str) -> str:
    """`value` as text, or a ScenarioError saying why it is not and how to fix it."""
    if isinstance(value, str):
        return value
    source = value.text if isinstance(value, _Converted) else None
    plain = _plain(value)
    where = _line(value)
    if isinstance(plain, bool):
        if source is None:
            raise ScenarioError(f"{what} is {_describe(plain)}, not text; use a string")
        raise ScenarioError(
            f"{what} is {_describe(plain)} because YAML reads an unquoted {source} as a "
            f'boolean; quote it: "{source}"{where}')
    if plain is None:
        if source == "":
            raise ScenarioError(f"{what} has no value{where}")
        raise ScenarioError(f"{what} is null; write the text to look for, in quotes{where}")
    if isinstance(plain, (datetime.date, datetime.datetime)):
        if source is None:
            raise ScenarioError(f"{what} is a date object, not text; use a string")
        raise ScenarioError(f"{what} is a date because YAML converts an unquoted {source}; "
                            f'quote it: "{source}"{where}')
    if isinstance(plain, (int, float)):
        if source is None or str(plain) == source:
            return str(plain)  # written the way it reads back, so nothing was changed
        raise ScenarioError(f"{what}: YAML reads an unquoted {source} as the number {plain}; "
                            f'quote it: "{source}"{where}')
    raise ScenarioError(f"{what} must be text, got {_describe(plain)}")


def _phrase(value: Any, what: str) -> str:
    text = _text(value, what)
    if not text.strip():
        raise ScenarioError(f"{what} is empty; an empty value checks nothing")
    return text


def _text_list(value: Any, key: str) -> list[str]:
    if _plain(value) is None or not isinstance(value, list):
        return [_phrase(value, key)]
    return [_phrase(item, f"{key} item {n}") for n, item in enumerate(value, 1)]


def _bool(value: Any, key: str) -> bool:
    plain = _plain(value)
    if isinstance(plain, bool):
        return plain
    hint = "; remove the quotes" if isinstance(plain, str) else ""
    raise ScenarioError(
        f"{key} must be true or false, got {_describe(plain)}{hint}{_line(value)}")


def _count(value: Any, key: str) -> int:
    plain = _plain(value)
    if isinstance(plain, str) and plain.strip().isascii() and plain.strip().isdigit():
        return int(plain)
    if isinstance(plain, int) and not isinstance(plain, bool) and plain >= 0 \
            and ":" not in getattr(value, "text", ""):
        return plain
    raise ScenarioError(f"{key} must be a whole number of 0 or more, got "
                        f"{_describe(plain)}{_line(value)}")


def _arg_value(value: Any, what: str) -> Any:
    """A value to compare a tool argument with: text, number, true/false, null, list, mapping."""
    if isinstance(value, _Converted):
        plain, source, where = value.value, value.text, _line(value)
        if plain is None and source == "":
            raise ScenarioError(f"{what} has no value; write null if the argument should be "
                                f"null{where}")
        if isinstance(plain, (datetime.date, datetime.datetime)):
            raise ScenarioError(f"{what} is a date because YAML converts an unquoted {source}; "
                                f'tool arguments are compared as text, so quote it: "{source}"'
                                f"{where}")
        if isinstance(plain, (int, float)) and not isinstance(plain, bool) and ":" in source:
            raise ScenarioError(f"{what}: YAML reads an unquoted {source} as the number "
                                f'{plain}; quote it: "{source}"{where}')
        return plain
    if isinstance(value, (datetime.date, datetime.datetime)):
        raise ScenarioError(f"{what} is a date object; tool arguments are compared as text, "
                            "so use a string")
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    if isinstance(value, list):
        return [_arg_value(item, f"{what}[{n}]") for n, item in enumerate(value)]
    if isinstance(value, dict):
        return {_text(k, f"{what} key"): _arg_value(v, f"{what}.{k}") for k, v in value.items()}
    raise ScenarioError(f"{what} must be text, a number, true/false, null, a list or a "
                        f"mapping, got {_describe(value)}")


def validate_expect(expect: Any) -> dict[str, Any]:
    """Type-check one turn's `expect` block and return it in normal form.

    Raises ScenarioError naming the check and the problem. Phrase and tool lists
    become lists of non-empty strings, flags are real booleans, `max_tool_calls`
    is an int, and `tool_args` holds only plain comparable values.
    """
    if _plain(expect) is None:
        return {}
    if not isinstance(expect, dict):
        raise ScenarioError(f"'expect' must be a mapping of checks, got {_describe(expect)}")
    unknown = sorted(str(key) for key in expect if key not in EXPECT_KEYS)
    if unknown:
        raise ScenarioError(f"has unknown check(s): {', '.join(unknown)}")
    out: dict[str, Any] = {}
    for key, value in expect.items():
        if key in LIST_KEYS:
            if key == "reply_contains_any" and isinstance(value, list) and not value:
                raise ScenarioError("reply_contains_any needs at least one phrase")
            out[key] = _text_list(value, key)
        elif key in BOOL_KEYS:
            out[key] = _bool(value, key)
        elif key == "max_tool_calls":
            out[key] = _count(value, key)
        elif key == "reply_matches":
            pattern = _phrase(value, key)
            try:
                re.compile(pattern)
            except re.error as exc:
                raise ScenarioError(f"bad regex: {exc}") from None
            out[key] = pattern
        elif key == "judge":
            out[key] = _phrase(value, key)
        elif key == "tool_args":
            if not isinstance(value, dict) or not all(isinstance(v, dict) for v in value.values()):
                raise ScenarioError("tool_args must map tool -> args")
            out[key] = {
                _phrase(tool, "tool_args tool name"): {
                    _text(name, f"tool_args {tool} argument name"):
                        _arg_value(wanted, f"tool_args {tool}.{name}")
                    for name, wanted in args.items()}
                for tool, args in value.items()}
    return out


STATE_KEYS = {"path", "where", *KINDS}


def _state_check(raw: Any, number: int) -> StateCheck:
    """One `final_state:` entry, type-checked the same way as turn checks."""
    at = f"final_state check {number}"
    if not isinstance(raw, dict):
        raise ScenarioError(f"{at} must be a mapping with a 'path', got {_describe(raw)}")
    if _plain(raw.get("path")) is None:
        raise ScenarioError(f"{at} needs a 'path', such as appointments.0.date")
    path = _phrase(raw["path"], f"{at} path")
    at = f"{at} ({path})"
    unknown = sorted(str(key) for key in raw if key not in STATE_KEYS)
    if unknown:
        raise ScenarioError(f"{at} has unknown key(s): {', '.join(unknown)}")
    kinds = [kind for kind in KINDS if kind in raw]
    if not kinds:
        raise ScenarioError(f"{at} needs one of: {', '.join(KINDS)}")
    if len(kinds) > 1:
        raise ScenarioError(f"{at} has more than one of {', '.join(kinds)}; "
                            "write them as separate checks")
    kind, value = kinds[0], raw[kinds[0]]
    if "where" in raw and kind != "count":
        raise ScenarioError(f"{at}: 'where' only goes with count")
    where = None
    if "where" in raw:
        where = _arg_value(raw["where"], f"{at} where")
        if not isinstance(where, dict) or not where:
            raise ScenarioError(f"{at}: where must be a mapping of field: value")
    if kind == "count":
        return StateCheck(path, kind, _count(value, f"{at} count"), where)
    if kind == "absent":
        plain = _plain(value)
        if plain is not True and not (isinstance(plain, dict) and plain):
            raise ScenarioError(f"{at}: absent must be true or a mapping of field: value "
                                f"to match list items, got {_describe(plain)}")
        return StateCheck(path, kind, True if plain is True else _arg_value(value, f"{at}"))
    return StateCheck(path, kind, _arg_value(value, f"{at} {kind}"))


def validate_final_state(raw: Any) -> tuple[StateCheck, ...]:
    """Type-check a scenario's `final_state:` block; absent or null means no checks."""
    if _plain(raw) is None:
        return ()
    if not isinstance(raw, list):
        raise ScenarioError(f"final_state must be a list of checks, got {_describe(raw)}")
    return tuple(_state_check(item, n) for n, item in enumerate(raw, 1))


def _as_list(value: Any) -> list[str]:
    return [str(v) for v in (value if isinstance(value, list) else [value])]


def parse_scenario(raw: Any, source: str = "") -> Scenario:
    where = f"{source}: " if source else ""
    sid_raw = _plain(raw.get("id")) if isinstance(raw, dict) else None
    if sid_raw is None or isinstance(sid_raw, (dict, list)) or str(sid_raw).strip() == "":
        raise ScenarioError(f"{where}every scenario needs an 'id'")
    sid = str(sid_raw)
    turns_raw = raw.get("turns")
    if not isinstance(turns_raw, list) or not turns_raw:
        raise ScenarioError(f"{where}{sid}: needs at least one turn")
    turns = []
    for number, item in enumerate(turns_raw, 1):
        at = f"{where}{sid}: turn {number}"
        user_raw = item.get("user") if isinstance(item, dict) else None
        if _plain(user_raw) is None or (isinstance(user_raw, str) and not user_raw.strip()):
            raise ScenarioError(f"{at} needs a 'user' message")
        try:
            user = _text(user_raw, "'user'")
            expect = validate_expect(item.get("expect"))
        except ScenarioError as exc:
            joiner = " " if str(exc).startswith(("has unknown", "bad regex", "tool_args must")) \
                else ": "
            raise ScenarioError(f"{at}{joiner}{exc}") from None
        turns.append(Turn(user, expect))
    try:
        final_state = validate_final_state(raw.get("final_state"))
    except ScenarioError as exc:
        raise ScenarioError(f"{where}{sid}: {exc}") from None
    return Scenario(sid, tuple(turns), str(_plain(raw.get("description")) or ""),
                    tuple(_as_list(_plain(raw.get("tags")) or [])), source, final_state)


def lint(scenarios: list[Scenario]) -> list[str]:
    """Warnings about scenarios that are valid but probably not what the author meant."""
    warnings = []
    for scenario in scenarios:
        if scenario.final_state:
            continue  # the outcome is checked, so turns without expectations are deliberate
        for number, turn in enumerate(scenario.turns, 1):
            if not any(v is not False and v != [] and v != {} for v in turn.expect.values()):
                warnings.append(f"{scenario.id}: turn {number} has no expectations, so nothing "
                                "is checked on it")
    return warnings


def _scenario_items(data: Any) -> list[Any] | None:
    """The scenario entries in a parsed YAML document, or None if it holds none."""
    if isinstance(data, dict):
        if "scenarios" in data:
            if not isinstance(data["scenarios"], list):
                raise ScenarioError("'scenarios' must be a list of scenarios")
            return data["scenarios"]
        return [data] if "turns" in data else None
    if isinstance(data, list) and any(isinstance(item, dict) and "turns" in item
                                      for item in data):
        return data
    return None


NOT_A_SCENARIO_FILE = ("not a scenario file (expected a list of scenarios with 'id' and "
                       "'turns', or a 'scenarios:' key)")


def load(path: str | Path) -> Loaded:
    """Load scenarios from one YAML file, or from every scenario file in a folder.

    A file named directly must be a scenario file. In a folder, YAML files that
    hold no scenarios (an agent's own config, say) are skipped and listed in
    `skipped_files`.
    """
    path = Path(path)
    if not path.exists():
        raise ScenarioError(f"no such file or folder: {path}")
    in_folder = path.is_dir()
    files = sorted(p for p in path.glob("**/*.y*ml") if p.is_file()) if in_folder else [path]
    scenarios: list[Scenario] = []
    skipped: list[tuple[str, str]] = []
    for file in files:
        try:
            data = yaml.load(file.read_text(encoding="utf-8"), Loader=_Loader)  # a SafeLoader
        except yaml.YAMLError as exc:
            raise ScenarioError(f"{file}: not valid YAML: {exc}") from None
        except (OSError, UnicodeDecodeError) as exc:
            raise ScenarioError(f"{file}: could not be read: {exc}") from None
        try:
            items = _scenario_items(data)
        except ScenarioError as exc:
            raise ScenarioError(f"{file}: {exc}") from None
        if in_folder and items is None:
            skipped.append((str(file), "it is empty" if data is None else "no scenarios in it"))
            continue
        if items is None:
            if isinstance(data, list) and data:
                items = data  # a list, but of what? let each entry say what it lacks
            else:
                why = "it is empty; " if data is None or data == [] else ""
                raise ScenarioError(f"{file}: {why}{NOT_A_SCENARIO_FILE}")
        scenarios.extend(parse_scenario(item, str(file)) for item in items)
    if in_folder and not scenarios:
        raise ScenarioError(f"{path}: no scenario files in this folder")
    ids = [s.id for s in scenarios]
    dupes = sorted({i for i in ids if ids.count(i) > 1})
    if dupes:
        raise ScenarioError(f"duplicate scenario id(s): {', '.join(dupes)}")
    return Loaded(scenarios, skipped)


def load_scenarios(path: str | Path) -> list[Scenario]:
    """Load every scenario from a YAML file, or from all scenario files in a folder."""
    return load(path).scenarios
