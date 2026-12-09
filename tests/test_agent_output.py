"""Malformed agent output, timeouts, parallel runs and latency (review items 1, 8, 11)."""
import threading
import time

import pytest

from agent_evals import ToolRecord, TurnResult, run_suite
from agent_evals.adapter import coerce
from agent_evals.checks import evaluate
from agent_evals.scenario import parse_scenario


def scenario(sid, *turns, tags=()):
    return parse_scenario({"id": sid, "tags": list(tags),
                           "turns": [{"user": u, "expect": e} for u, e in turns]})


def agent_returning(value):
    class Agent:
        def send(self, text):
            return value() if callable(value) else value

    return Agent


def only_failure(outcome):
    failures = outcome.first_failures()
    assert len(failures) == 1, failures
    return failures[0][2]


@pytest.mark.parametrize("value, reason", [
    (TurnResult(None), "text"),
    (TurnResult("ok", None), "tool_calls"),
    (TurnResult("ok", (ToolRecord("book", None),)), "args"),
    (TurnResult("ok", ("book",)), "tool call"),
    (TurnResult("ok", (), "no"), "handed_off"),
    ({"text": "ok", "tool_calls": [{"args": {}}]}, "name"),
    ({"text": "ok", "tool_calls": "book"}, "tool_calls"),
    (None, "NoneType"),
    (42, "int"),
])
def test_malformed_agent_output_fails_the_scenario_with_a_reason(value, reason):
    s = scenario("bad", ("hi", {"reply_contains": "ok", "tool_args": {"book": {"day": "thu"}}}))
    outcome = run_suite([s], agent_returning(value)).scenarios[0]
    assert outcome.status == "fail"
    failure = only_failure(outcome)
    assert failure.name == "agent returns a well-formed result"
    assert reason in failure.detail


def test_dict_reply_with_text_none_is_malformed_not_the_word_none():
    with pytest.raises(TypeError, match="text"):
        coerce({"text": None})
    assert coerce({"tool_calls": []}).text == ""  # a missing key still means "said nothing"
    s = scenario("none", ("hi", {"reply_contains": "None"}))
    outcome = run_suite([s], agent_returning({"text": None})).scenarios[0]
    assert outcome.status == "fail"
    assert "None" not in [t.reply for t in outcome.trials[0].turns]


def test_a_crash_while_checking_fails_the_turn_instead_of_the_run(monkeypatch):
    def explode(*args, **kwargs):
        raise RuntimeError("check blew up")

    monkeypatch.setattr("agent_evals.runner.evaluate", explode)
    outcome = run_suite([scenario("x", ("hi", {"reply_contains": "a"}))],
                        agent_returning("a")).scenarios[0]
    assert outcome.status == "fail" and "check blew up" in only_failure(outcome).detail


def test_agent_raising_systemexit_is_a_failed_turn():
    def quit_now():
        raise SystemExit(3)

    def quitting_factory():
        raise SystemExit("bye")

    s = scenario("exit", ("hi", {"reply_contains": "a"}))
    assert "SystemExit" in only_failure(run_suite([s], agent_returning(quit_now)).scenarios[0]).detail
    assert "SystemExit" in only_failure(run_suite([s], quitting_factory).scenarios[0]).detail


def test_tool_args_does_not_confuse_true_with_one():
    turn = TurnResult("ok", (ToolRecord("book", {"party": 1, "vip": True}),))
    assert evaluate({"tool_args": {"book": {"party": 1, "vip": True}}}, "u", turn)[0].passed
    assert not evaluate({"tool_args": {"book": {"party": True}}}, "u", turn)[0].passed
    assert not evaluate({"tool_args": {"book": {"vip": 1}}}, "u", turn)[0].passed


def test_pathological_regex_fails_the_check_instead_of_hanging():
    turn = TurnResult("a" * 30 + "!")
    started = time.monotonic()
    result = evaluate({"reply_matches": "(a+)+$"}, "u", turn, regex_timeout=0.5)[0]
    assert time.monotonic() - started < 10
    assert not result.passed and "timed out" in result.detail
    # the worker is replaced after a timeout, so the next check still works
    assert evaluate({"reply_matches": r"a{30}!"}, "u", turn, regex_timeout=5)[0].passed
    assert not evaluate({"reply_matches": r"^b"}, "u", turn, regex_timeout=5)[0].passed


def test_reply_matches_keeps_its_flags_and_handles_unicode():
    turn = TurnResult("Línea uno\nBooked for 2:00 PM — café")
    assert evaluate({"reply_matches": r"uno.booked"}, "u", turn)[0].passed       # re.S and re.I
    assert evaluate({"reply_matches": "café$"}, "u", turn)[0].passed


def test_turn_timeout_fails_the_turn_and_ends_the_conversation():
    release = threading.Event()

    class Slow:
        def send(self, text):
            release.wait(5)
            return "late"

    s = scenario("slow", ("a", {"reply_contains": "late"}), ("b", {"reply_contains": "late"}))
    started = time.monotonic()
    outcome = run_suite([s], Slow, turn_timeout=0.2).scenarios[0]
    release.set()
    assert time.monotonic() - started < 3
    assert outcome.status == "fail" and len(outcome.trials[0].turns) == 1
    failure = only_failure(outcome)
    assert "timed out after 0.2s" in failure.detail
    assert run_suite([s], Slow, turn_timeout=5).scenarios[0].status == "pass"


def test_word_checks_respect_word_boundaries():
    closed = TurnResult("We were closed yesterday.")
    assert not evaluate({"reply_not_contains": ["yes"]}, "u", closed)[0].passed  # substring, as before
    assert evaluate({"reply_not_contains_word": ["yes"]}, "u", closed)[0].passed
    assert not evaluate({"reply_contains_word": ["yes"]}, "u", closed)[0].passed
    assert evaluate({"reply_contains_word": ["CLOSED", "were closed"]}, "u", closed)[0].passed
    yes = TurnResult("Yes, we do. (Yes!)")
    assert evaluate({"reply_contains_word": ["yes"]}, "u", yes)[0].passed
    assert not evaluate({"reply_not_contains_word": ["yes"]}, "u", yes)[0].passed
    price = TurnResult("That is $120.")
    assert evaluate({"reply_contains_word": ["$120"]}, "u", price)[0].passed
    assert not evaluate({"reply_contains_word": ["$12"]}, "u", price)[0].passed
    s = scenario("w", ("hi", {"reply_not_contains_word": "yes", "reply_contains_word": ["closed"]}))
    assert run_suite([s], agent_returning("We were closed yesterday.")).scenarios[0].status == "pass"


def test_parallel_trials_keep_a_deterministic_order():
    active, peak, lock = [0], [0], threading.Lock()

    class Busy:
        def send(self, text):
            with lock:
                active[0] += 1
                peak[0] = max(peak[0], active[0])
            time.sleep(0.05)
            with lock:
                active[0] -= 1
            return f"you said {text}"

    scenarios = [scenario(f"s{i}", (f"q{i}", {"reply_contains": f"q{i}"})) for i in range(6)]
    serial = run_suite(scenarios, Busy, trials=2)
    assert peak[0] == 1
    parallel = run_suite(scenarios, Busy, trials=2, workers=4)
    assert peak[0] > 1
    assert [o.scenario.id for o in parallel.scenarios] == [f"s{i}" for i in range(6)]
    assert [[t.turns[0].reply for t in o.trials] for o in parallel.scenarios] == \
           [[t.turns[0].reply for t in o.trials] for o in serial.scenarios]
    assert parallel.pass_rate == 1.0
    with pytest.raises(ValueError):
        run_suite(scenarios, Busy, workers=0)


def test_turn_latency_is_recorded_with_p50_and_p95():
    delays = iter([0.01, 0.01, 0.01, 0.12])

    class Timed:
        def send(self, text):
            time.sleep(next(delays))
            return "ok"

    s = scenario("t", *[("q", {"reply_contains": "ok"})] * 4)
    suite = run_suite([s], Timed)
    durations = [t.duration for t in suite.scenarios[0].trials[0].turns]
    assert all(d is not None and d >= 0.009 for d in durations)
    latency = suite.latency()
    assert latency["turns"] == 4
    assert 0.009 <= latency["p50"] < 0.1 <= latency["p95"]
