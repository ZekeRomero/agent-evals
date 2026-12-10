"""End-state assertions: the `final_state:` block and the adapter's optional `state()`."""
import json

import pytest

from agent_evals import load_agent, load_scenarios, run_suite
from agent_evals import report
from agent_evals.adapter import AgentStateError, read_state
from agent_evals.scenario import ScenarioError, parse_scenario
from agent_evals.state import lookup


def scenario(final_state, turns=None):
    return parse_scenario({"id": "s", "final_state": final_state,
                           "turns": turns or [{"user": "hi"}]})


class Booker:
    """Books whatever it is told on every turn, and exposes the result."""

    def __init__(self, state=None):
        self._state = state if state is not None else {
            "appointments": [{"name": "Dana Lee", "date": "2026-12-10", "time": "14:00"}],
            "messages": [], "handoff": {"reason": None}, "note": "booked for Thursday"}

    def send(self, text):
        return "done"

    def state(self):
        return self._state


def run(final_state, agent=Booker):
    return run_suite([scenario(final_state)], agent).scenarios[0]


# --- dotted paths ---------------------------------------------------------------------

def test_lookup_walks_mappings_and_list_indexes():
    data = {"a": {"b": [{"c": 1}, {"c": 2}]}}
    assert lookup(data, "a.b.1.c") == (True, 2)
    assert lookup(data, "a.b.5.c") == (False, None)
    assert lookup(data, "a.x") == (False, None)
    assert lookup(data, "a.b.c") == (False, None)


# --- each check kind ------------------------------------------------------------------

def test_equals_on_a_dotted_path():
    assert run([{"path": "appointments.0.time", "equals": "14:00"}]).status == "pass"
    out = run([{"path": "appointments.0.time", "equals": "15:00"}])
    assert out.status == "fail"
    (_, _, check), = out.first_failures()
    assert check.name == "final state: appointments.0.time equals \"15:00\""
    assert '"14:00"' in check.detail


def test_count_with_where_filter_expresses_exactly_one_booking():
    one = {"path": "appointments", "count": 1,
           "where": {"name": "Dana Lee", "date": "2026-12-10"}}
    assert run([one]).status == "pass"
    two = Booker({"appointments": [{"name": "Dana Lee", "date": "2026-12-10"}] * 2})
    out = run([one], agent=lambda: two)
    assert out.status == "fail"
    assert "found 2" in out.first_failures()[0][2].detail


def test_count_on_a_non_list_fails_with_a_reason():
    out = run([{"path": "note", "count": 1}])
    assert out.status == "fail"
    assert "not a list" in out.first_failures()[0][2].detail


def test_contains_matches_list_items_by_subset_and_text_by_substring():
    assert run([{"path": "appointments", "contains": {"name": "Dana Lee"}}]).status == "pass"
    assert run([{"path": "note", "contains": "Thursday"}]).status == "pass"
    assert run([{"path": "appointments", "contains": {"name": "Sam"}}]).status == "fail"


def test_absent_means_missing_or_null_or_no_matching_item():
    assert run([{"path": "handoff.reason", "absent": True}]).status == "pass"
    assert run([{"path": "nothing.here", "absent": True}]).status == "pass"
    assert run([{"path": "note", "absent": True}]).status == "fail"
    assert run([{"path": "appointments", "absent": {"date": "2026-12-12"}}]).status == "pass"
    assert run([{"path": "appointments", "absent": {"date": "2026-12-10"}}]).status == "fail"


def test_missing_path_fails_equals_with_a_clear_reason():
    out = run([{"path": "appointments.3.name", "equals": "x"}])
    assert "appointments.3.name is not in the state" in out.first_failures()[0][2].detail


# --- agents without state, or with bad state --------------------------------------------

class Stateless:
    def send(self, text):
        return "ok"


def test_agent_without_state_fails_only_scenarios_that_need_it():
    needs = scenario([{"path": "x", "absent": True}])
    plain = parse_scenario({"id": "plain", "turns": [{"user": "hi",
                                                      "expect": {"reply_contains": "ok"}}]})
    suite = run_suite([needs, plain], Stateless)
    assert [o.status for o in suite.scenarios] == ["fail", "pass"]
    detail = suite.scenarios[0].first_failures()[0][2].detail
    assert "has no state() method" in detail


@pytest.mark.parametrize("bad, why", [
    (["not", "a", "dict"], "expected a dict"),
    ({"when": object()}, "not JSON-serialisable"),
])
def test_bad_state_is_reported_not_raised(bad, why):
    with pytest.raises(AgentStateError, match=why):
        read_state(Booker(bad))
    out = run([{"path": "x", "absent": True}], agent=lambda: Booker(bad))
    assert why in out.first_failures()[0][2].detail


def test_state_that_raises_is_a_failed_check():
    class Broken(Booker):
        def state(self):
            raise RuntimeError("db down")

    out = run([{"path": "x", "absent": True}], agent=Broken)
    assert "RuntimeError: db down" in out.first_failures()[0][2].detail


def test_state_is_not_read_when_the_conversation_died():
    calls = []

    class Crashes(Booker):
        def send(self, text):
            raise RuntimeError("boom")

        def state(self):
            calls.append(1)
            return {}

    out = run([{"path": "x", "absent": True}], agent=Crashes)
    assert out.status == "fail" and calls == []
    assert [c.name for _, _, c in out.first_failures()] == ["agent responds without crashing"]


# --- validation -----------------------------------------------------------------------

@pytest.mark.parametrize("block, message", [
    ("nope", "final_state must be a list of checks"),
    ([{"equals": 1}], "final_state check 1 needs a 'path'"),
    ([{"path": "a"}], "final_state check 1 (a) needs one of: equals, count, contains, absent"),
    ([{"path": "a", "equals": 1, "count": 1}], "has more than one of"),
    ([{"path": "a", "count": -1}], "count must be a whole number"),
    ([{"path": "a", "equals": 1, "where": {"x": 1}}], "'where' only goes with count"),
    ([{"path": "a", "absent": False}], "absent must be true or a mapping"),
    ([{"path": "a", "equals": 1, "bogus": 2}], "unknown key(s): bogus"),
])
def test_bad_final_state_blocks_are_rejected_on_load(block, message):
    with pytest.raises(ScenarioError, match=message.replace("(", r"\(").replace(")", r"\)")):
        scenario(block)


def test_unquoted_dates_in_final_state_are_reported(tmp_path):
    path = tmp_path / "s.yaml"
    path.write_text("- id: s\n  turns: [{user: hi}]\n  final_state:\n"
                    "    - {path: appointments.0.date, equals: 2026-12-10}\n")
    with pytest.raises(ScenarioError, match='quote it: "2026-12-10"'):
        load_scenarios(path)


def test_scenarios_without_final_state_are_unchanged():
    plain = parse_scenario({"id": "p", "turns": [{"user": "hi"}]})
    assert plain.final_state == ()


# --- reporting ------------------------------------------------------------------------

def test_json_carries_final_state_and_its_checks():
    suite = run_suite([scenario([{"path": "appointments", "count": 1}])], Booker)
    trial = report.to_dict(suite)["scenarios"][0]["trials"][0]
    assert trial["final_state"]["state"]["appointments"][0]["name"] == "Dana Lee"
    assert trial["final_state"]["checks"][0]["status"] == "pass"
    json.dumps(report.to_dict(suite))


def test_text_report_names_a_failed_final_state_check():
    suite = run_suite([scenario([{"path": "appointments", "count": 2}])], Booker)
    assert "final state: appointments has 2 item(s)" in report.to_text(suite)


# --- the bundled receptionist example ---------------------------------------------------

def test_receptionist_end_state_scenarios_pass():
    pytest.importorskip("receptionist")
    suite = run_suite(load_scenarios("examples/scenarios/receptionist_state.yaml"),
                      load_agent("receptionist_adapter:make_agent"))
    assert {o.scenario.id: o.status for o in suite.scenarios} == {
        o.scenario.id: "pass" for o in suite.scenarios}
    assert len(suite.scenarios) >= 3


def test_lint_does_not_flag_unchecked_turns_when_the_end_state_is_checked():
    from agent_evals.scenario import lint
    assert lint([scenario([{"path": "x", "absent": True}])]) == []
    assert lint([parse_scenario({"id": "p", "turns": [{"user": "hi"}]})]) != []
