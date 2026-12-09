"""Optional model-graded checks, for things string matching can't catch."""
from __future__ import annotations

import os
from typing import Any

PROMPT = """You are grading one reply from an AI agent against a rubric.

Rubric: {rubric}

The caller said: {user}

The agent replied: {reply}

Answer on the first line with exactly PASS or FAIL. On the second line give a
one-sentence reason."""


def parse_verdict(text: str) -> tuple[bool, str]:
    lines = [line.strip() for line in text.strip().splitlines() if line.strip()]
    if not lines:
        return False, "judge returned nothing"
    verdict = lines[0].upper().strip(".*: ")
    if verdict not in {"PASS", "FAIL"}:
        return False, f"judge gave no clear verdict: {lines[0]!r}"
    return verdict == "PASS", " ".join(lines[1:]) or "no reason given"


class ClaudeJudge:
    """Grades with Claude. Needs `pip install 'agent-evals[claude]'` and an API key."""

    def __init__(self, model: str | None = None, client: Any = None):
        if client is None:
            import anthropic

            client = anthropic.Anthropic()
        self.client = client
        self.model = model or os.environ.get("AGENT_EVALS_JUDGE_MODEL", "claude-haiku-5-5")

    def __call__(self, rubric: str, user: str, reply: str) -> tuple[bool, str]:
        response = self.client.messages.create(
            model=self.model, max_tokens=200,
            messages=[{"role": "user",
                       "content": PROMPT.format(rubric=rubric, user=user, reply=reply)}],
        )
        return parse_verdict("".join(b.text for b in response.content if b.type == "text"))
