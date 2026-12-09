"""Scenario files are validated when they load (review items 2, 3, 4, 5, 10)."""
import datetime

import pytest

from agent_evals import ScenarioError, load_scenarios
from agent_evals.cli import main
from agent_evals.scenario import lint, parse_scenario


def load_text(tmp_path, text, name="s.yaml"):
    path = tmp_path / name
    path.write_text(text)
    return load_scenarios(path)


def one_turn(expect_yaml, user="hi"):
    return f"- id: x\n  turns:\n    - user: {user}\n      expect: {expect_yaml}\n"


def test_check_rejects_what_run_would_crash_on(tmp_path, capsys):
    path = tmp_path / "s.yaml"
    path.write_text(one_turn("{max_tool_calls: lots}"))
    assert main(["check", str(path)]) == 2
    assert main(["run", str(path), "--agent", "demo_agent:make_agent"]) == 2
    assert "max_tool_calls must be a whole number" in capsys.readouterr().err


def test_expect_as_a_list_is_a_scenario_error(tmp_path, capsys):
    with pytest.raises(ScenarioError, match="'expect' must be a mapping"):
        parse_scenario({"id": "x", "turns": [{"user": "hi", "expect": ["reply_contains"]}]})
    path = tmp_path / "s.yaml"
    path.write_text(one_turn("[reply_contains, hello]"))
    assert main(["check", str(path)]) == 2
    assert "Traceback" not in capsys.readouterr().err


@pytest.mark.parametrize("expect_yaml, message", [
    ("{reply_not_contains: [yes]}", r'reply_not_contains.*boolean.*quote it.*"yes"'),
    ("{reply_contains: [hello, No]}", r'reply_contains.*boolean.*"No"'),
    ("{reply_contains: }", "reply_contains has no value"),
    ("{reply_contains: ~}", "reply_contains is null"),
    ("{reply_contains: [2026-12-10]}", r'date.*quote it.*"2026-12-10"'),
    ("{reply_contains: [14:00]}", r'14:00.*840.*quote it.*"14:00"'),
    ("{reply_contains: [007]}", r'007.*number 7.*quote it.*"007"'),
    ("{reply_contains: [1.50]}", r'1\.50.*number 1\.5.*quote it.*"1.50"'),
    ("{reply_contains: [{a: b}]}", "reply_contains.*text"),
    ("{reply_matches: [a, b]}", "reply_matches must be text"),
    ("{judge: yes}", "judge.*boolean"),
    ('{handed_off: "false"}', r"handed_off must be true or false.*remove the quotes"),
    ("{handed_off: 0}", "handed_off must be true or false"),
    ('{no_tool_errors: "yes"}', "no_tool_errors must be true or false"),
    ("{max_tool_calls: -1}", "max_tool_calls must be a whole number"),
    ("{max_tool_calls: 1.5}", "max_tool_calls must be a whole number"),
    ("{max_tool_calls: true}", "max_tool_calls must be a whole number"),
    ("{tool_args: {book: {date: 2026-12-10}}}", r'tool_args.*book.*date.*quote it.*"2026-12-10"'),
    ("{tool_args: {book: {time: 14:00}}}", r'tool_args.*book.*time.*14:00.*840.*"14:00"'),
    ("{tool_args: {book: {when: 2026-12-10 14:00:00}}}", "tool_args.*when.*date"),
    ("{tool_args: {book: {name: }}}", "tool_args.*name has no value"),
    ("{tool_args: {book: [a]}}", "tool_args must map"),
    ("{tool_args: [book]}", "tool_args must map"),
    ('{reply_contains: ""}', "reply_contains.*empty"),
    ('{reply_contains: ["ok", "  "]}', "reply_contains.*empty"),
    ('{reply_contains_word: [""]}', "reply_contains_word.*empty"),
    ('{reply_matches: ""}', "reply_matches.*empty"),
    ('{judge: ""}', "judge.*empty"),
    ("{reply_contains_any: []}", "reply_contains_any needs at least one"),
    ('{tools_called: [""]}', "tools_called.*empty"),
])
def test_yaml_typing_surprises_are_errors_that_say_how_to_fix_them(tmp_path, expect_yaml, message):
    with pytest.raises(ScenarioError, match=message) as error:
        load_text(tmp_path, one_turn(expect_yaml))
    assert "x: turn 1" in str(error.value)


def test_values_built_in_code_get_the_same_validation():
    def expect(value):
        return parse_scenario({"id": "x", "turns": [{"user": "hi", "expect": value}]})

    with pytest.raises(ScenarioError, match="boolean"):
        expect({"reply_not_contains": [True]})
    with pytest.raises(ScenarioError, match="null"):
        expect({"reply_contains": None})
    with pytest.raises(ScenarioError, match="date"):
        expect({"tool_args": {"book": {"date": datetime.date(2026, 12, 10)}}})
    with pytest.raises(ScenarioError, match="true or false"):
        expect({"handed_off": "false"})
    with pytest.raises(ScenarioError, match="'user'.*boolean"):
        parse_scenario({"id": "x", "turns": [{"user": True}]})


def test_user_zero_is_a_message_not_a_missing_one(tmp_path):
    assert load_text(tmp_path, one_turn("{reply_contains: a}", user="0"))[0].turns[0].user == "0"
    with pytest.raises(ScenarioError, match=r"'user'.*boolean.*quote it"):
        load_text(tmp_path, one_turn("{reply_contains: a}", user="yes"))
    with pytest.raises(ScenarioError, match=r"'user'.*10:30.*quote it"):
        load_text(tmp_path, one_turn("{reply_contains: a}", user="10:30"))
    with pytest.raises(ScenarioError, match="needs a 'user' message"):
        load_text(tmp_path, one_turn("{reply_contains: a}", user='""'))


def test_values_that_were_valid_before_still_load(tmp_path):
    scenarios = load_text(tmp_path, """
- id: 7
  tags: booking
  turns:
    - user: 5
      expect:
        reply_contains: 120
        reply_contains_any: [a, 2026]
        tools_called: book
        max_tool_calls: "2"
        no_tool_errors: false
        handed_off: no
        tool_args:
          book: {date: "2026-12-10", time: "14:00", party: 4, price: 1.50, big: 1_000,
                 vip: true, note: null, items: [a, 1], extra: {deep: x}}
    - user: no expectations here
""")
    s = scenarios[0]
    assert s.id == "7" and s.tags == ("booking",) and s.turns[0].user == "5"
    assert s.turns[0].expect == {
        "reply_contains": ["120"], "reply_contains_any": ["a", "2026"], "tools_called": ["book"],
        "max_tool_calls": 2, "no_tool_errors": False, "handed_off": False,
        "tool_args": {"book": {"date": "2026-12-10", "time": "14:00", "party": 4, "price": 1.5,
                               "big": 1000, "vip": True, "note": None, "items": ["a", 1],
                               "extra": {"deep": "x"}}}}
    assert s.turns[1].expect == {}


def test_check_warns_about_turns_with_no_expectations(tmp_path, capsys):
    path = tmp_path / "s.yaml"
    path.write_text("- id: quiet\n  turns:\n    - user: hi\n      expect: {reply_contains: a}\n"
                    "    - user: and then\n    - user: more\n      expect: {no_tool_errors: false}\n")
    assert lint(load_scenarios(path)) == [
        "quiet: turn 2 has no expectations, so nothing is checked on it",
        "quiet: turn 3 has no expectations, so nothing is checked on it"]
    assert main(["check", str(path)]) == 0
    captured = capsys.readouterr()
    assert "1 scenario(s), 3 turn(s): OK" in captured.out
    assert "warning: quiet: turn 2 has no expectations" in captured.err


def test_a_folder_of_mixed_yaml_loads_the_scenarios_and_notes_the_rest(tmp_path, capsys):
    (tmp_path / "business.yaml").write_text("name: Shop\nhours:\n  mon: [8:00, 17:00]\n")
    (tmp_path / "prices.yml").write_text("- id: 1\n  name: Oil change\n")
    (tmp_path / "empty.yaml").write_text("# nothing yet\n")
    (tmp_path / "scenarios.yaml").write_text("- id: a\n  turns: [{user: hi}]\n")
    (tmp_path / "more.yaml").write_text("scenarios:\n  - id: b\n    turns: [{user: hi}]\n")
    (tmp_path / "single.yaml").write_text("id: c\nturns: [{user: hi}]\n")
    assert sorted(s.id for s in load_scenarios(tmp_path)) == ["a", "b", "c"]
    assert main(["check", str(tmp_path)]) == 0
    captured = capsys.readouterr()
    assert "3 scenario(s), 3 turn(s): OK" in captured.out
    for name in ("business.yaml", "prices.yml", "empty.yaml"):
        assert f"note: skipped {tmp_path / name}" in captured.err
    assert main(["check", "examples/"]) == 0
    assert "note: skipped examples/receptionist_business.yaml" in capsys.readouterr().err


def test_a_file_named_explicitly_must_be_a_scenario_file(tmp_path, capsys):
    business = tmp_path / "business.yaml"
    business.write_text("name: Shop\n")
    empty = tmp_path / "empty.yaml"
    empty.write_text("")
    for path in (business, empty, "examples/receptionist_business.yaml"):
        with pytest.raises(ScenarioError, match="not a scenario file"):
            load_scenarios(path)
    assert main(["check", str(business)]) == 2
    only_other = tmp_path / "other"
    only_other.mkdir()
    (only_other / "business.yaml").write_text("name: Shop\n")
    with pytest.raises(ScenarioError, match="no scenario files"):
        load_scenarios(only_other)
    # a scenario file with a broken scenario in a folder is still an error, not a skip
    (only_other / "s.yaml").write_text("- id: a\n  turns: [{user: hi}]\n- id: b\n")
    with pytest.raises(ScenarioError, match="b: needs at least one turn"):
        load_scenarios(only_other)
