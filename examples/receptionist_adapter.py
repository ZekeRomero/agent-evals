"""Adapter for github.com/ZekeRomero/ai-receptionist.

    pip install -e ../ai-receptionist
    agent-evals run examples/scenarios/receptionist.yaml \
        --agent receptionist_adapter:make_agent

Set RECEPTIONIST_BACKEND=claude (and ANTHROPIC_API_KEY) to test the real model
instead of the offline rule backend, and raise --trials since a model's answers
vary from run to run.

`state()` exposes what the call left behind (appointments, messages for staff,
hand-offs) so scenarios can check the outcome with a `final_state:` block.
"""
import os
from datetime import datetime
from pathlib import Path

from agent_evals import ToolRecord, TurnResult

CONFIG = os.environ.get("RECEPTIONIST_CONFIG",
                        str(Path(__file__).parent / "receptionist_business.yaml"))
NOW = datetime(2026, 12, 8, 9, 30)  # a fixed Tuesday, so dates in scenarios stay valid


class ReceptionistSession:
    def __init__(self):
        from receptionist import ClaudeBackend, Receptionist, RuleBackend, load_config

        config = load_config(CONFIG)
        clock = lambda: NOW  # noqa: E731
        backend = (ClaudeBackend() if os.environ.get("RECEPTIONIST_BACKEND") == "claude"
                   else RuleBackend(config, clock))
        self.agent = Receptionist(config, backend, clock=clock)

    def send(self, text: str) -> TurnResult:
        reply = self.agent.respond(text)
        calls = tuple(ToolRecord(e.name, e.args, e.result) for e in reply.tool_events)
        return TurnResult(reply.text, calls, reply.handed_off)

    def state(self) -> dict:
        """The appointment book, messages and hand-offs, as plain JSON data."""
        box = self.agent.toolbox
        return {
            "appointments": [{"date": a.day, "time": a.start, "name": a.name,
                              "phone": a.phone, "service": a.service}
                             for a in self.agent.book.appointments],
            "messages": [dict(m) for m in box.messages],
            "handoffs": [{"reason": reason} for reason in box.transfers],
            "handed_off": bool(self.agent.handed_off),
        }


def make_agent() -> ReceptionistSession:
    return ReceptionistSession()
