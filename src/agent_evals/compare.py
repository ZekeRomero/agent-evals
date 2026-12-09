"""Compares two result files so a prompt or model change can't quietly break things."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

RANK = {"fail": 0, "flaky": 1, "pass": 2}


@dataclass(frozen=True)
class Comparison:
    regressions: tuple[tuple[str, str, str], ...]  # (scenario id, before, after)
    improvements: tuple[tuple[str, str, str], ...]
    added: tuple[str, ...]
    removed: tuple[str, ...]
    before_rate: float
    after_rate: float

    @property
    def regressed(self) -> bool:
        return bool(self.regressions)


def _statuses(path: str | Path) -> tuple[dict[str, str], float]:
    try:
        data = json.loads(Path(path).read_text())
        return {s["id"]: s["status"] for s in data["scenarios"]}, float(data["pass_rate"])
    except FileNotFoundError:
        raise ValueError(f"no such results file: {path}") from None
    except (json.JSONDecodeError, KeyError, TypeError) as exc:
        raise ValueError(f"{path} is not an agent-evals results file ({exc})") from None


def compare(before_path: str | Path, after_path: str | Path) -> Comparison:
    before, before_rate = _statuses(before_path)
    after, after_rate = _statuses(after_path)
    shared = [sid for sid in before if sid in after]
    worse = tuple((s, before[s], after[s]) for s in shared if RANK[after[s]] < RANK[before[s]])
    better = tuple((s, before[s], after[s]) for s in shared if RANK[after[s]] > RANK[before[s]])
    return Comparison(worse, better, tuple(s for s in after if s not in before),
                      tuple(s for s in before if s not in after), before_rate, after_rate)


def to_text(result: Comparison) -> str:
    lines = [f"pass rate {result.before_rate:.0%} -> {result.after_rate:.0%}"]
    for label, rows in (("REGRESSED", result.regressions), ("IMPROVED ", result.improvements)):
        lines += [f"{label} {sid}: {old} -> {new}" for sid, old, new in rows]
    lines += [f"ADDED     {sid}" for sid in result.added]
    lines += [f"REMOVED   {sid}" for sid in result.removed]
    if len(lines) == 1:
        lines.append("no scenario changed status")
    return "\n".join(lines)
