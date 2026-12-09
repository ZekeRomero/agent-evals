"""Runs scenarios against an agent and collects the results."""
from __future__ import annotations

from dataclasses import dataclass, field

from .adapter import AgentFactory, TurnResult, coerce
from .checks import CheckResult, Judge, evaluate
from .scenario import Scenario


@dataclass(frozen=True)
class TurnOutcome:
    user: str
    reply: str
    tools: tuple[str, ...]
    checks: tuple[CheckResult, ...]

    @property
    def passed(self) -> bool:
        return all(c.passed for c in self.checks)


@dataclass(frozen=True)
class TrialOutcome:
    turns: tuple[TurnOutcome, ...]

    @property
    def passed(self) -> bool:
        return all(t.passed for t in self.turns)


@dataclass(frozen=True)
class ScenarioOutcome:
    scenario: Scenario
    trials: tuple[TrialOutcome, ...]

    @property
    def passes(self) -> int:
        return sum(t.passed for t in self.trials)

    @property
    def pass_rate(self) -> float:
        return self.passes / len(self.trials)

    @property
    def status(self) -> str:
        if self.passes == len(self.trials):
            return "pass"
        return "fail" if self.passes == 0 else "flaky"

    def first_failures(self) -> list[tuple[int, TurnOutcome, CheckResult]]:
        """The failed checks from the first failing trial, with turn numbers."""
        for trial in self.trials:
            if not trial.passed:
                return [(n, turn, check) for n, turn in enumerate(trial.turns, 1)
                        for check in turn.checks if not check.passed]
        return []


@dataclass(frozen=True)
class SuiteOutcome:
    scenarios: tuple[ScenarioOutcome, ...]
    trials: int
    skipped_checks: int = field(default=0)

    @property
    def pass_rate(self) -> float:
        total = sum(len(s.trials) for s in self.scenarios)
        return sum(s.passes for s in self.scenarios) / total if total else 0.0

    def count(self, status: str) -> int:
        return sum(s.status == status for s in self.scenarios)


def run_trial(scenario: Scenario, factory: AgentFactory, judge: Judge | None) -> TrialOutcome:
    turns: list[TurnOutcome] = []
    try:
        agent = factory()
    except Exception as exc:
        failure = CheckResult("agent starts", False, f"{type(exc).__name__}: {exc}")
        return TrialOutcome((TurnOutcome(scenario.turns[0].user, "", (), (failure,)),))
    for turn in scenario.turns:
        try:
            result: TurnResult = coerce(agent.send(turn.user))
        except Exception as exc:
            crash = CheckResult("agent responds without crashing", False,
                                f"{type(exc).__name__}: {exc}")
            turns.append(TurnOutcome(turn.user, "", (), (crash,)))
            break  # the conversation is dead; later turns would be noise
        checks = evaluate(turn.expect, turn.user, result, judge)
        turns.append(TurnOutcome(turn.user, result.text,
                                 tuple(c.name for c in result.tool_calls), tuple(checks)))
    return TrialOutcome(tuple(turns))


def run_suite(scenarios: list[Scenario], factory: AgentFactory, trials: int = 1,
              judge: Judge | None = None, tags: list[str] | None = None) -> SuiteOutcome:
    """Run every scenario `trials` times, each with a fresh agent."""
    if trials < 1:
        raise ValueError("trials must be at least 1")
    if tags:
        scenarios = [s for s in scenarios if set(tags) & set(s.tags)]
    outcomes = tuple(
        ScenarioOutcome(s, tuple(run_trial(s, factory, judge) for _ in range(trials)))
        for s in scenarios
    )
    skipped = sum(c.skipped for o in outcomes for t in o.trials for turn in t.turns
                  for c in turn.checks)
    return SuiteOutcome(outcomes, trials, skipped)
