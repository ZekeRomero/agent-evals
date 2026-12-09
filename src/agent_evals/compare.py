"""Compares two result files so a prompt or model change can't quietly break things."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

RANK = {"fail": 0, "flaky": 1, "pass": 2}
NOT_SCORED = {"unchecked", "skipped"}   # nothing was evaluated, so there is no rank


class Change(NamedTuple):
    id: str
    before: str   # how the scenario stood, e.g. "flaky 4/5" or "unchecked"
    after: str


@dataclass(frozen=True)
class Comparison:
    regressions: tuple[Change, ...]
    improvements: tuple[Change, ...]
    added: tuple[str, ...]
    removed: tuple[str, ...]
    before_rate: float
    after_rate: float
    allow_removed: bool = False

    @property
    def regressed(self) -> bool:
        """True if a scenario got worse, or one disappeared and that was not allowed."""
        return bool(self.regressions) or bool(self.removed and not self.allow_removed)


class _Result(NamedTuple):
    status: str
    passes: int | None
    scored: int | None

    @property
    def label(self) -> str:
        if self.status in NOT_SCORED or self.passes is None or not self.scored:
            return self.status
        return f"{self.status} {self.passes}/{self.scored}"

    @property
    def rate(self) -> float | None:
        if self.status in NOT_SCORED or self.passes is None or not self.scored:
            return None
        return self.passes / self.scored


def _count(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _load(path: str | Path) -> tuple[dict[str, _Result], float]:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        rate = float(data["pass_rate"])
        results = {}
        for entry in data["scenarios"]:
            sid, status = str(entry["id"]), entry["status"]
            if status not in RANK and status not in NOT_SCORED:
                raise ValueError(
                    f"{path}: unknown status {status!r} for scenario {sid!r}; expected one "
                    f"of {', '.join([*RANK, *sorted(NOT_SCORED)])}")
            scored = _count(entry.get("scored"))
            if scored is None:  # files written before `scored` existed
                trials = entry.get("trials")
                scored = len(trials) if isinstance(trials, list) else _count(data.get("trials"))
            results[sid] = _Result(status, _count(entry.get("passes")), scored)
        return results, rate
    except FileNotFoundError:
        raise ValueError(f"no such results file: {path}") from None
    except (OSError, UnicodeDecodeError) as exc:
        raise ValueError(f"could not read {path}: {exc}") from None
    except (json.JSONDecodeError, KeyError, TypeError, AttributeError) as exc:
        raise ValueError(f"{path} is not an agent-evals results file ({exc})") from None


def _direction(old: _Result, new: _Result) -> int:
    """-1 if the scenario got worse, 1 if it got better, 0 if it stands where it did."""
    if old.status in NOT_SCORED or new.status in NOT_SCORED:
        if old.status in NOT_SCORED and new.status in NOT_SCORED:
            return 0
        # Losing the check is a regression. Gaining one is only good news if it passes.
        return 1 if new.status == "pass" else -1
    if RANK[new.status] != RANK[old.status]:
        return 1 if RANK[new.status] > RANK[old.status] else -1
    if old.rate is None or new.rate is None or abs(new.rate - old.rate) < 1e-9:
        return 0
    return 1 if new.rate > old.rate else -1


def compare(before_path: str | Path, after_path: str | Path,
            allow_removed: bool = False) -> Comparison:
    """Compare two result files by status and by how many trials passed.

    A scenario regressed if its status got worse, if its share of passing trials
    fell (flaky 4/5 to flaky 1/5), or if it used to be checked and no longer is.
    """
    before, before_rate = _load(before_path)
    after, after_rate = _load(after_path)
    worse, better = [], []
    for sid in before:
        if sid not in after:
            continue
        direction = _direction(before[sid], after[sid])
        if direction:
            (worse if direction < 0 else better).append(
                Change(sid, before[sid].label, after[sid].label))
    return Comparison(tuple(worse), tuple(better), tuple(s for s in after if s not in before),
                      tuple(s for s in before if s not in after), before_rate, after_rate,
                      allow_removed)


def to_text(result: Comparison) -> str:
    lines = [f"pass rate {result.before_rate:.0%} -> {result.after_rate:.0%}"]
    for label, rows in (("REGRESSED", result.regressions), ("IMPROVED ", result.improvements)):
        lines += [f"{label} {sid}: {old} -> {new}" for sid, old, new in rows]
    lines += [f"ADDED     {sid}" for sid in result.added]
    lines += [f"REMOVED   {sid}" for sid in result.removed]
    if len(lines) == 1:
        lines.append("no scenario changed status")
    return "\n".join(lines)
