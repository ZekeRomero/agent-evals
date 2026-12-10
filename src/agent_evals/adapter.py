"""How the harness talks to an agent.

An agent under test is anything with a `send(text)` method that returns what it
said and which tools it used. It may also have a `state()` method returning a
JSON-serialisable dict of what it changed in the world (bookings, messages),
which scenarios with a `final_state:` block check once the conversation ends. Point the harness at a factory function with
"package.module:function"; the factory is called once per scenario run so every
conversation starts clean.
"""
from __future__ import annotations

import copy
import importlib
import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol


@dataclass(frozen=True)
class ToolRecord:
    name: str
    args: dict[str, Any] = field(default_factory=dict)
    result: Any = None

    @property
    def errored(self) -> bool:
        return isinstance(self.result, dict) and "error" in self.result


@dataclass(frozen=True)
class TurnResult:
    text: str
    tool_calls: tuple[ToolRecord, ...] = ()
    handed_off: bool = False


class Agent(Protocol):
    def send(self, text: str) -> TurnResult | dict[str, Any] | str: ...


AgentFactory = Callable[[], Agent]


class AgentOutputError(TypeError):
    """The agent returned something the harness can't read as a turn."""


def _snapshot(value: Any) -> Any:
    """Copy tool data so an agent that keeps mutating it can't rewrite the transcript."""
    try:
        return copy.deepcopy(value)
    except Exception:
        return value


def _tool_record(raw: Any, position: int) -> ToolRecord:
    if isinstance(raw, ToolRecord):
        name, args, result = raw.name, raw.args, raw.result
    elif isinstance(raw, Mapping):
        name, args, result = raw.get("name"), raw.get("args", {}), raw.get("result")
    else:
        raise AgentOutputError(f"tool call {position} is {type(raw).__name__}; "
                               "expected a ToolRecord or a dict")
    if not isinstance(name, str) or not name:
        raise AgentOutputError(f"tool call {position} has name={name!r}; expected a tool name")
    if not isinstance(args, Mapping):
        raise AgentOutputError(f"tool call {position} ({name}) has args={args!r}; expected a "
                               "dict (use {} for no arguments)")
    return ToolRecord(name, _snapshot(dict(args)), _snapshot(result))


def coerce(raw: Any) -> TurnResult:
    """Accept a TurnResult, a plain string, or a dict and normalise it.

    Raises AgentOutputError (a TypeError) with the reason when the value is not
    a well-formed turn. A key left out of a dict takes its default; a value
    that is present but of the wrong type, including None, is an error.
    """
    if isinstance(raw, str):
        return TurnResult(raw)
    if isinstance(raw, TurnResult):
        text, calls, handed_off = raw.text, raw.tool_calls, raw.handed_off
    elif isinstance(raw, Mapping):
        text, calls = raw.get("text", ""), raw.get("tool_calls", ())
        handed_off = raw.get("handed_off", False)
    else:
        raise AgentOutputError(
            f"agent returned {type(raw).__name__}; expected TurnResult, dict or str")
    if not isinstance(text, str):
        raise AgentOutputError(f"text is {text!r}; expected a string "
                               '(use "" when the agent said nothing)')
    if isinstance(calls, (str, bytes, Mapping)) or not hasattr(calls, "__iter__"):
        raise AgentOutputError(f"tool_calls is {calls!r}; expected a list of tool calls "
                               "(use an empty list for none)")
    if not isinstance(handed_off, bool):
        raise AgentOutputError(f"handed_off is {handed_off!r}; expected True or False")
    return TurnResult(text, tuple(_tool_record(c, n) for n, c in enumerate(calls, 1)), handed_off)


class AgentStateError(TypeError):
    """The agent has no usable `state()` for a scenario that checks the end state."""


def read_state(agent: Any) -> dict[str, Any]:
    """Call the agent's `state()` and return a private copy of the dict.

    Raises AgentStateError when the agent has no such method or returns
    something that is not a JSON-serialisable dict. Serialisability is checked
    here so a bad value fails the scenario that needed it, with a reason,
    instead of breaking the JSON report at the end of the run.
    """
    method = getattr(agent, "state", None)
    if not callable(method):
        raise AgentStateError(f"this scenario checks final_state, but the agent "
                              f"({type(agent).__name__}) has no state() method")
    value = method()
    if not isinstance(value, Mapping):
        raise AgentStateError(f"state() returned {type(value).__name__}; expected a dict")
    try:
        return json.loads(json.dumps(dict(value)))
    except (TypeError, ValueError) as exc:
        raise AgentStateError(f"state() returned a dict that is not JSON-serialisable: "
                              f"{exc}") from None


def load_agent(spec: str) -> AgentFactory:
    """Resolve "package.module:factory" to the factory callable."""
    module_name, sep, attr = spec.partition(":")
    if not sep or not module_name or not attr:
        raise ValueError(f"agent must look like 'package.module:factory', got {spec!r}")
    try:
        module = importlib.import_module(module_name)
    except ImportError as exc:
        raise ValueError(f"could not import {module_name!r}: {exc}") from None
    except (Exception, SystemExit) as exc:  # a syntax error, or code that fails as it loads
        raise ValueError(
            f"could not import {module_name!r}: {type(exc).__name__}: {exc}") from None
    factory = getattr(module, attr, None)
    if not callable(factory):
        raise ValueError(f"{module_name!r} has no callable named {attr!r}")
    return factory
