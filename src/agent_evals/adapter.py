"""How the harness talks to an agent.

An agent under test is anything with a `send(text)` method that returns what it
said and which tools it used. Point the harness at a factory function with
"package.module:function"; the factory is called once per scenario run so every
conversation starts clean.
"""
from __future__ import annotations

import importlib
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
    def send(self, text: str) -> TurnResult | dict[str, Any]: ...


AgentFactory = Callable[[], Agent]


def coerce(raw: Any) -> TurnResult:
    """Accept a TurnResult, a plain string, or a dict and normalise it."""
    if isinstance(raw, TurnResult):
        return raw
    if isinstance(raw, str):
        return TurnResult(raw)
    if isinstance(raw, dict):
        calls = tuple(
            c if isinstance(c, ToolRecord)
            else ToolRecord(c["name"], dict(c.get("args") or {}), c.get("result"))
            for c in raw.get("tool_calls") or []
        )
        return TurnResult(str(raw.get("text", "")), calls, bool(raw.get("handed_off", False)))
    raise TypeError(f"agent returned {type(raw).__name__}; expected TurnResult, dict or str")


def load_agent(spec: str) -> AgentFactory:
    """Resolve "package.module:factory" to the factory callable."""
    module_name, sep, attr = spec.partition(":")
    if not sep or not module_name or not attr:
        raise ValueError(f"agent must look like 'package.module:factory', got {spec!r}")
    try:
        module = importlib.import_module(module_name)
    except ImportError as exc:
        raise ValueError(f"could not import {module_name!r}: {exc}") from None
    factory = getattr(module, attr, None)
    if not callable(factory):
        raise ValueError(f"{module_name!r} has no callable named {attr!r}")
    return factory
