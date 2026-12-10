"""Compares two result files so a prompt or model change can't quietly break things."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

from .stats import fisher_exact_less

RANK = {"fail": 0, "flaky": 1, "pass": 2}
NOT_SCORED = {"unchecked", "skipped"}   # nothing was evaluated, so there is no rank


class Change(NamedTuple):
    id: str
    before: str   # how the scenario stood, e.g. "flaky 4/5" or "unchecked"
    after: str
    p_value: float | None = None   # set when compare ran with a significance level


@dataclass(frozen=True)
class Comparison:
    regressions: tuple[Change, ...]
    improvements: tuple[Change, ...]
    added: tuple[str, ...]
    removed: tuple[str, ...]
    before_rate: float
    after_rate: float
    allow_removed: bool = False
    within_noise: tuple[Change, ...] = ()   # moved, but by less than the noise settings allow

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


def _p_value(old: _Result, new: _Result, direction: int) -> float | None:
    """Chance of a move at least this large in this direction if nothing really changed."""
    if old.rate is None or new.rate is None:
        return None
    higher, lower = (old, new) if direction < 0 else (new, old)
    return fisher_exact_less(higher.passes, higher.scored, lower.passes, lower.scored)


def _is_noise(old: _Result, new: _Result, p_value: float | None,
              min_drop: float | None, significance: float | None) -> bool:
    """True when a move between two scored results is too small to call.

    A scenario that stopped (or started) being checked is never noise: the
    statistics only apply when both sides have pass counts to compare.
    """
    if old.rate is None or new.rate is None:
        return False
    if min_drop is not None and abs(new.rate - old.rate) < min_drop - 1e-9:
        return True
    return significance is not None and p_value is not None and p_value >= significance


def compare(before_path: str | Path, after_path: str | Path,
            allow_removed: bool = False, *, min_drop: float | None = None,
            significance: float | None = None) -> Comparison:
    """Compare two result files by status and by how many trials passed.

    A scenario regressed if its status got worse, if its share of passing trials
    fell (flaky 4/5 to flaky 1/5), or if it used to be checked and no longer is.

    That default is strict on purpose: with a deterministic agent any change is
    real. With a model, a 4/5 -> 3/5 drop is often chance, so `min_drop` (the
    smallest change in pass rate that counts) and `significance` (the largest
    one-sided Fisher exact p-value that counts) set such moves aside as noise.
    When both are given, a move must clear both. They apply to improvements too.
    """
    before, before_rate = _load(before_path)
    after, after_rate = _load(after_path)
    worse, better, noise = [], [], []
    for sid in before:
        if sid not in after:
            continue
        old, new = before[sid], after[sid]
        direction = _direction(old, new)
        if not direction:
            continue
        p_value = _p_value(old, new, direction) if significance is not None else None
        change = Change(sid, old.label, new.label, p_value)
        if _is_noise(old, new, p_value, min_drop, significance):
            noise.append(change)
        else:
            (worse if direction < 0 else better).append(change)
    return Comparison(tuple(worse), tuple(better), tuple(s for s in after if s not in before),
                      tuple(s for s in before if s not in after), before_rate, after_rate,
                      allow_removed, tuple(noise))


def to_text(result: Comparison) -> str:
    lines = [f"pass rate {result.before_rate:.0%} -> {result.after_rate:.0%}"]
    for label, rows in (("REGRESSED", result.regressions), ("IMPROVED ", result.improvements),
                        ("NOISE    ", result.within_noise)):
        lines += [f"{label} {c.id}: {c.before} -> {c.after}"
                  + ("" if c.p_value is None else f" (p={c.p_value:.3f})") for c in rows]
    lines += [f"ADDED     {sid}" for sid in result.added]
    lines += [f"REMOVED   {sid}" for sid in result.removed]
    if len(lines) == 1:
        lines.append("no scenario changed status")
    return "\n".join(lines)
