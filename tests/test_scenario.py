import pytest

from agent_evals import ScenarioError, load_scenarios
from agent_evals.scenario import parse_scenario


def test_loads_example_files():
    scenarios = load_scenarios("examples/scenarios")
    ids = [s.id for s in scenarios]
    assert "answers-hours" in ids and "books-an-open-slot" in ids
    booking = next(s for s in scenarios if s.id == "books-an-open-slot")
    assert len(booking.turns) == 2 and booking.tags == ("booking",)


def test_single_values_become_lists():
    s = parse_scenario({"id": "x", "turns": [{"user": "hi", "expect": {
        "reply_contains": "hello", "tools_called": "greet"}}]})
    assert s.turns[0].expect == {"reply_contains": ["hello"], "tools_called": ["greet"]}


@pytest.mark.parametrize("raw, message", [
    ({"turns": [{"user": "hi"}]}, "needs an 'id'"),
    ({"id": "x"}, "at least one turn"),
    ({"id": "x", "turns": [{"expect": {}}]}, "needs a 'user'"),
    ({"id": "x", "turns": [{"user": "hi", "expect": {"reply_contians": "a"}}]}, "unknown check"),
    ({"id": "x", "turns": [{"user": "hi", "expect": {"reply_matches": "("}}]}, "bad regex"),
    ({"id": "x", "turns": [{"user": "hi", "expect": {"tool_args": {"t": 1}}}]}, "tool_args"),
])
def test_malformed_scenarios_fail_loudly(raw, message):
    with pytest.raises(ScenarioError, match=message):
        parse_scenario(raw)


def test_duplicate_ids_and_bad_files(tmp_path):
    (tmp_path / "a.yaml").write_text("- id: same\n  turns: [{user: hi}]\n")
    (tmp_path / "b.yml").write_text("scenarios:\n  - id: same\n    turns: [{user: hi}]\n")
    with pytest.raises(ScenarioError, match="duplicate"):
        load_scenarios(tmp_path)
    bad = tmp_path / "bad.yaml"
    bad.write_text("id: [unclosed")
    with pytest.raises(ScenarioError, match="not valid YAML"):
        load_scenarios(bad)
    with pytest.raises(ScenarioError, match="no such file"):
        load_scenarios(tmp_path / "missing.yaml")
