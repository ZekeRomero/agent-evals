"""Runs scenarios against an agent and collects the results."""
from __future__ import annotations

import math
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable

from .adapter import AgentFactory, AgentOutputError, ToolRecord, TurnResult, coerce
from .checks import DEFAULT_REGEX_TIMEOUT, CheckResult, Judge, evaluate
from .scenario import Scenario

SCORED = ("pass", "fail")   # trial statuses that count towards the pass rate


@dataclass(frozen=True)
class TurnOutcome:
    user: str
    reply: str
    tools: tuple[str, ...]
    checks: tuple[CheckResult, ...]
    tool_calls: tuple[ToolRecord, ...] = ()
    handed_off: bool = False
    duration: float | None = None   # seconds the agent took to answer; None if it never ran

    @property
    def passed(self) -> bool:
        return all(c.passed for c in self.checks)


@dataclass(frozen=True)
class TrialOutcome:
    turns: tuple[TurnOutcome, ...]

    @property
    def status(self) -> str:
        """"fail" if any check failed, "pass" if at least one check ran and none failed,
        "skipped" if every check was skipped, "unchecked" if there were no checks at all."""
        checks = [c for turn in self.turns for c in turn.checks]
        if any(not c.passed for c in checks):
            return "fail"
        if any(not c.skipped for c in checks):
            return "pass"
        return "skipped" if checks else "unchecked"

    @property
    def passed(self) -> bool:
        return self.status == "pass"

    @property
    def duration(self) -> float:
        return sum(t.duration or 0.0 for t in self.turns)


@dataclass(frozen=True)
class ScenarioOutcome:
    scenario: Scenario
    trials: tuple[TrialOutcome, ...]

    @property
    def passes(self) -> int:
        return sum(t.passed for t in self.trials)

    @property
    def scored(self) -> int:
        """Trials in which at least one check was actually evaluated."""
        return sum(t.status in SCORED for t in self.trials)

    @property
    def pass_rate(self) -> float:
        return self.passes / self.scored if self.scored else 0.0

    @property
    def status(self) -> str:
        """pass, fail or flaky when checks ran; otherwise skipped or unchecked."""
        if not self.scored:
            return "skipped" if any(t.status == "skipped" for t in self.trials) else "unchecked"
        if self.passes == self.scored:
            return "pass"
        return "fail" if self.passes == 0 else "flaky"

    def first_failing_trial(self) -> tuple[int, TrialOutcome] | None:
        """The first trial that failed and its number, counting from 1."""
        for number, trial in enumerate(self.trials, 1):
            if trial.status == "fail":
                return number, trial
        return None

    def first_failures(self) -> list[tuple[int, TurnOutcome, CheckResult]]:
        """The failed checks from the first failing trial, with turn numbers."""
        found = self.first_failing_trial()
        if found is None:
            return []
        return [(n, turn, check) for n, turn in enumerate(found[1].turns, 1)
                for check in turn.checks if not check.passed]

    def skipped_checks(self) -> list[tuple[int, TurnOutcome, CheckResult]]:
        """The checks skipped in the first trial, with turn numbers."""
        if not self.trials:
            return []
        return [(n, turn, check) for n, turn in enumerate(self.trials[0].turns, 1)
                for check in turn.checks if check.skipped]


@dataclass(frozen=True)
class SuiteOutcome:
    scenarios: tuple[ScenarioOutcome, ...]
    trials: int
    skipped_checks: int = field(default=0)

    @property
    def scored_trials(self) -> int:
        return sum(s.scored for s in self.scenarios)

    @property
    def pass_rate(self) -> float:
        """Passing trials over trials in which something was checked; 0.0 if none were."""
        total = self.scored_trials
        return sum(s.passes for s in self.scenarios) / total if total else 0.0

    def count(self, status: str) -> int:
        return sum(s.status == status for s in self.scenarios)

    def latency(self) -> dict[str, Any]:
        """p50 and p95 of how long the agent took per turn, in seconds."""
        times = sorted(turn.duration for s in self.scenarios for trial in s.trials
                       for turn in trial.turns if turn.duration is not None)
        return {"turns": len(times), "p50": _percentile(times, 50),
                "p95": _percentile(times, 95)}


def _percentile(ordered: list[float], percent: float) -> float | None:
    """Nearest-rank percentile of an already sorted list."""
    if not ordered:
        return None
    return ordered[max(0, math.ceil(percent / 100 * len(ordered)) - 1)]


class TurnTimeout(Exception):
    """The agent took longer than the per-turn limit."""


def _call(function: Callable[[], Any], timeout: float | None) -> Any:
    """Call `function`, giving up after `timeout` seconds if one is set.

    Python can't stop a running thread, so a call that overruns is abandoned on
    a daemon thread: the trial moves on and the call no longer holds up the run.
    """
    if timeout is None:
        return function()
    box: dict[str, Any] = {}

    def target() -> None:
        try:
            box["value"] = function()
        except BaseException as exc:  # handed back to the caller, which decides
            box["error"] = exc

    thread = threading.Thread(target=target, daemon=True, name="agent-evals-turn")
    thread.start()
    thread.join(timeout)
    if thread.is_alive():
        raise TurnTimeout()
    if "error" in box:
        raise box["error"]
    return box["value"]


def _reason(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"


def run_trial(scenario: Scenario, factory: AgentFactory, judge: Judge | None = None, *,
              turn_timeout: float | None = None,
              regex_timeout: float = DEFAULT_REGEX_TIMEOUT) -> TrialOutcome:
    """Run one conversation. Whatever the agent does, this returns an outcome."""
    turns: list[TurnOutcome] = []
    history: list[tuple[str, str]] = []
    try:
        agent = factory()
    except (Exception, SystemExit) as exc:
        failure = CheckResult("agent starts", False, _reason(exc))
        return TrialOutcome((TurnOutcome(scenario.turns[0].user, "", (), (failure,)),))
    for turn in scenario.turns:
        started = time.perf_counter()
        try:
            raw = _call(lambda: agent.send(turn.user), turn_timeout)
        except TurnTimeout:
            late = CheckResult("agent responds in time", False,
                               f"timed out after {turn_timeout:g}s (--turn-timeout)")
            turns.append(TurnOutcome(turn.user, "", (), (late,), duration=turn_timeout))
            break  # the agent may still be busy with this turn; stop talking to it
        except (Exception, SystemExit) as exc:
            crash = CheckResult("agent responds without crashing", False, _reason(exc))
            turns.append(TurnOutcome(turn.user, "", (), (crash,),
                                     duration=time.perf_counter() - started))
            break  # the conversation is dead; later turns would be noise
        duration = time.perf_counter() - started
        try:
            result: TurnResult = coerce(raw)
        except AgentOutputError as exc:
            bad = CheckResult("agent returns a well-formed result", False, str(exc))
            turns.append(TurnOutcome(turn.user, "", (), (bad,), duration=duration))
            break
        try:
            checks = evaluate(turn.expect, turn.user, result, judge, history=tuple(history),
                              regex_timeout=regex_timeout)
        except Exception as exc:  # no reply, however odd, may take the whole run down
            checks = [CheckResult("checks can be evaluated", False, _reason(exc))]
        turns.append(TurnOutcome(turn.user, result.text,
                                 tuple(c.name for c in result.tool_calls), tuple(checks),
                                 result.tool_calls, result.handed_off, duration))
        history.append((turn.user, result.text))
    return TrialOutcome(tuple(turns))


def run_suite(scenarios: list[Scenario], factory: AgentFactory, trials: int = 1,
              judge: Judge | None = None, tags: list[str] | None = None, *,
              workers: int = 1, turn_timeout: float | None = None,
              regex_timeout: float = DEFAULT_REGEX_TIMEOUT) -> SuiteOutcome:
    """Run every scenario `trials` times, each with a fresh agent.

    With `workers` above 1, trials run on a thread pool; results come back in
    the same order either way. `turn_timeout` is the seconds one `send` may take.
    """
    if trials < 1:
        raise ValueError("trials must be at least 1")
    if workers < 1:
        raise ValueError("workers must be at least 1")
    if turn_timeout is not None and turn_timeout <= 0:
        raise ValueError("turn_timeout must be more than 0")
    if tags:
        scenarios = [s for s in scenarios if set(tags) & set(s.tags)]

    def one(scenario: Scenario) -> TrialOutcome:
        return run_trial(scenario, factory, judge, turn_timeout=turn_timeout,
                         regex_timeout=regex_timeout)

    jobs = [s for s in scenarios for _ in range(trials)]
    if workers == 1 or len(jobs) <= 1:
        results = [one(s) for s in jobs]
    else:
        with ThreadPoolExecutor(max_workers=min(workers, len(jobs)),
                                thread_name_prefix="agent-evals") as pool:
            results = list(pool.map(one, jobs))  # map keeps the order of `jobs`
    outcomes = tuple(
        ScenarioOutcome(s, tuple(results[i * trials:(i + 1) * trials]))
        for i, s in enumerate(scenarios)
    )
    skipped = sum(c.skipped for o in outcomes for t in o.trials for turn in t.turns
                  for c in turn.checks)
    return SuiteOutcome(outcomes, trials, skipped)
