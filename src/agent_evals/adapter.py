"""How the harness talks to an agent.

An agent under test is anything with a `send(text)` method that returns what it
said and which tools it used. Point the harness at a factory function with
"package.module:function"; the factory is called once per scenario run so every
conversation starts clean.
"""
from __future__ import annotations

import copy
import importlib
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
