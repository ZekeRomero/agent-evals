import itertools
import json

import pytest

from agent_evals import TurnResult, load_agent, load_scenarios, run_suite
from agent_evals import report
from agent_evals.adapter import coerce
from agent_evals.scenario import parse_scenario


def scenario(sid, *turns, tags=()):
    return parse_scenario({"id": sid, "tags": list(tags),
                           "turns": [{"user": u, "expect": e} for u, e in turns]})


class Echo:
    def send(self, text):
        return f"you said {text}"


def test_demo_suite_catches_both_planted_bugs():
    suite = run_suite(load_scenarios("examples/scenarios/pizza.yaml"),
                      load_agent("demo_agent:make_agent"))
    status = {o.scenario.id: o.status for o in suite.scenarios}
    assert status == {"answers-hours": "pass", "escalates-complaints": "pass",
                      "no-invented-delivery-times": "fail",
                      "asks-for-address-before-ordering": "fail"}
    assert suite.pass_rate == 0.5


def test_each_trial_gets_a_fresh_agent():
    created = []

    class Counting:
        def __init__(self):
            self.turns = 0
            created.append(self)

        def send(self, text):
            self.turns += 1
            return f"turn {self.turns}"

    s = scenario("fresh", ("a", {"reply_contains": "turn 1"}), ("b", {"reply_contains": "turn 2"}))
    suite = run_suite([s], Counting, trials=3)
    assert len(created) == 3 and suite.scenarios[0].status == "pass"


def test_flaky_agents_are_reported_as_flaky():
    answers = itertools.cycle(["yes", "no"])

    class Flaky:
        def send(self, text):
            return next(answers)

    suite = run_suite([scenario("coin", ("q", {"reply_contains": "yes"}))], Flaky, trials=4)
    outcome = suite.scenarios[0]
    assert outcome.status == "flaky" and outcome.passes == 2 and suite.pass_rate == 0.5


def test_agent_crash_fails_the_scenario_instead_of_the_run():
    class Boom:
        def send(self, text):
            raise RuntimeError("model timeout")

    def bad_factory():
        raise OSError("no config")

    s = scenario("crash", ("a", {}), ("b", {}))
    crashed = run_suite([s], Boom).scenarios[0]
    assert crashed.status == "fail" and len(crashed.trials[0].turns) == 1
    assert "model timeout" in crashed.first_failures()[0][2].detail
    assert "no config" in run_suite([s], bad_factory).scenarios[0].first_failures()[0][2].detail


def test_tag_filter_and_trial_validation():
    a, b = scenario("a", ("x", {}), tags=["safety"]), scenario("b", ("x", {}), tags=["facts"])
    assert [o.scenario.id for o in run_suite([a, b], Echo, tags=["safety"]).scenarios] == ["a"]
    with pytest.raises(ValueError):
        run_suite([a], Echo, trials=0)


def test_coerce_accepts_str_dict_and_turnresult():
    assert coerce("hi") == TurnResult("hi")
    result = coerce({"text": "ok", "handed_off": True,
                     "tool_calls": [{"name": "t", "args": {"a": 1}, "result": {"error": "x"}}]})
    assert result.handed_off and result.tool_calls[0].errored
    with pytest.raises(TypeError):
        coerce(42)


@pytest.mark.parametrize("spec", ["nocolon", "no_such_module_xyz:f", "demo_agent:missing"])
def test_load_agent_errors_are_readable(spec):
    with pytest.raises(ValueError):
        load_agent(spec)


def test_reports():
    suite = run_suite(load_scenarios("examples/scenarios/pizza.yaml"),
                      load_agent("demo_agent:make_agent"))
    text = report.to_text(suite)
    assert "FAIL  asks-for-address-before-ordering" in text and "pass rate 50%" in text
    markdown = report.to_markdown(suite)
    assert "| answers-hours | pass | 1/1 | facts |" in markdown and "## Failures" in markdown
    data = json.loads(report.to_json(suite))
    assert data["failed"] == 2 and data["scenarios"][3]["failures"][0]["turn"] == 1
