"""Honest scoring, full transcripts and report output (review items 5, 12, 13)."""
import json

from agent_evals import ToolRecord, TurnResult, report, run_suite
from agent_evals.checks import evaluate
from agent_evals.cli import main
from agent_evals.scenario import parse_scenario


def scenario(sid, *turns, tags=(), description=""):
    return parse_scenario({"id": sid, "tags": list(tags), "description": description,
                           "turns": [{"user": u, "expect": e} for u, e in turns]})


class Echo:
    def send(self, text):
        return f"you said {text}"


def test_a_scenario_with_no_checks_is_unchecked_not_passed():
    suite = run_suite([scenario("empty", ("hi", {})), scenario("real", ("hi", {"reply_contains": "hi"}))],
                      Echo, trials=2)
    empty, real = suite.scenarios
    assert empty.status == "unchecked" and empty.passes == 0 and empty.scored == 0
    assert real.status == "pass" and real.scored == 2
    assert suite.pass_rate == 1.0 and suite.count("unchecked") == 1 and suite.count("pass") == 1
    text = report.to_text(suite)
    assert "UNCHECKED empty  (no checks ran)" in text
    assert "1 passed, 0 failed, 0 flaky of 2 scenario(s); pass rate 100% over 2 trial(s) each" in text
    assert "1 unchecked (no checks ran); not counted in the pass rate" in text


def test_a_scenario_whose_only_checks_were_skipped_is_skipped_not_passed():
    judged = scenario("judged", ("hi", {"judge": "is polite"}))
    mixed = scenario("mixed", ("hi", {"judge": "is polite", "reply_contains": "hi"}))
    suite = run_suite([judged, mixed], Echo)
    assert [o.status for o in suite.scenarios] == ["skipped", "pass"]
    assert suite.pass_rate == 1.0 and suite.skipped_checks == 2
    text = report.to_text(suite)
    assert "SKIPPED judged  (only judge checks, and no judge is configured)" in text
    assert text.count("turn 1: skipped: judge: is polite") == 2
    assert "1 skipped (only judge checks); not counted in the pass rate" in text
    data = report.to_dict(suite)
    assert data["skipped"] == 1 and data["passed"] == 1 and data["pass_rate"] == 1.0
    assert data["scenarios"][0]["trials"][0]["turns"][0]["checks"][0]["status"] == "skipped"
    # with a judge, the same scenario is scored
    with_judge = run_suite([judged], Echo, judge=lambda rubric, user, reply: (True, "fine"))
    assert with_judge.scenarios[0].status == "pass"


def test_nothing_scored_is_not_a_passing_run(tmp_path, capsys):
    path = tmp_path / "s.yaml"
    path.write_text("- id: empty\n  turns: [{user: hi}]\n"
                    "- id: judged\n  turns: [{user: hi, expect: {judge: is polite}}]\n")
    assert main(["run", str(path), "--agent", "demo_agent:make_agent"]) == 1
    captured = capsys.readouterr()
    assert "0 passed, 0 failed, 0 flaky of 2 scenario(s); no pass rate: nothing was checked" in captured.out
    assert "Nothing was checked" in captured.err
    assert run_suite([scenario("e", ("hi", {}))], Echo).pass_rate == 0.0


def test_a_crash_in_an_unchecked_scenario_still_fails_it():
    class Boom:
        def send(self, text):
            raise RuntimeError("down")

    assert run_suite([scenario("e", ("hi", {}))], Boom).scenarios[0].status == "fail"


def test_empty_phrases_never_pass_even_when_built_in_code():
    turn = TurnResult("anything")
    for key in ("reply_contains", "reply_contains_any", "reply_contains_word"):
        result = evaluate({key: [""]}, "u", turn)[0]
        assert not result.passed and "empty" in result.detail


def verdict(returned):
    return evaluate({"judge": "x"}, "u", TurnResult("r"), lambda rubric, user, reply: returned)[0]


def test_judge_verdicts_must_be_a_real_bool_or_pass_fail():
    assert not verdict(("FAIL", "because")).passed and verdict(("FAIL", "because")).detail == "because"
    assert verdict(("PASS", "ok")).passed and verdict((" pass ", "ok")).passed
    assert verdict((True, "ok")).passed and not verdict((False, "no")).passed
    for bad in (("yes", "r"), (1, "r"), (None, "r"), ("", "r"), "PASS please", None, (True,), 7):
        result = verdict(bad)
        assert not result.passed and "judge returned" in result.detail, bad
    assert verdict(True).passed and not verdict("FAIL").passed


class Booker:
    def __init__(self):
        self.count = 0

    def send(self, text):
        self.count += 1
        args = {"day": "thu", "n": self.count}
        return TurnResult(f"reply {self.count}", (ToolRecord("book", args, {"error": "taken"}),),
                          handed_off=self.count == 2)


def flaky_suite():
    answers = iter(["yes", "no", "yes"])

    class Flaky:
        def send(self, text):
            return next(answers)

    always = scenario("always|fails", ("first", {"reply_contains": "reply 1"}),
                      ("second", {"no_tool_errors": True, "max_tool_calls": 0}),
                      tags=["a|b", "c"], description="Never passes.")
    suite = run_suite([always], Booker, trials=2)
    coin = run_suite([scenario("coin", ("q", {"reply_contains": "yes"}))], Flaky, trials=3)
    passing = run_suite([scenario("fine", ("q", {"reply_contains": "said"}))], Echo, trials=2)
    return suite, coin, passing


def test_json_keeps_a_full_transcript_for_every_trial():
    suite, coin, _ = flaky_suite()
    data = json.loads(report.to_json(suite))
    entry = data["scenarios"][0]
    assert entry["status"] == "fail" and entry["passes"] == 0 and entry["scored"] == 2
    assert len(entry["trials"]) == 2 and all(t["status"] == "fail" for t in entry["trials"])
    first, second = entry["trials"][0]["turns"]
    assert first["user"] == "first" and first["reply"] == "reply 1" and first["handed_off"] is False
    assert first["tool_calls"] == [{"name": "book", "args": {"day": "thu", "n": 1},
                                    "result": {"error": "taken"}}]
    assert first["checks"] == [{"name": "reply contains 'reply 1'", "status": "pass",
                                "detail": "reply was: 'reply 1'"}]
    assert isinstance(first["duration_s"], float)
    assert second["handed_off"] is True and second["tool_calls"][0]["args"]["n"] == 2
    assert [c["status"] for c in second["checks"]] == ["fail", "fail"]
    assert len(entry["failures"]) == 2  # still there for older readers
    flaky = json.loads(report.to_json(coin))["scenarios"][0]
    assert [t["status"] for t in flaky["trials"]] == ["pass", "fail", "pass"]
    assert flaky["trials"][1]["turns"][0]["reply"] == "no"
    assert set(data["latency"]) == {"turns", "p50_s", "p95_s"} and data["latency"]["turns"] == 4


def test_json_survives_results_that_are_not_json():
    class Odd:
        def send(self, text):
            return TurnResult("ok", (ToolRecord("t", {"when": object, 1: "x"}, {1, 2}),))

    suite = run_suite([scenario("odd", ("q", {"reply_contains": "ok"}))], Odd)
    call = json.loads(report.to_json(suite))["scenarios"][0]["trials"][0]["turns"][0]["tool_calls"][0]
    assert call["name"] == "t" and "object" in call["args"]["when"]


def test_later_changes_by_the_agent_do_not_rewrite_the_transcript():
    class Mutating:
        def __init__(self):
            self.order = {"items": ["a"]}

        def send(self, text):
            self.order["items"].append(text)
            return TurnResult("ok", (ToolRecord("order", self.order, None),))

    suite = run_suite([scenario("m", ("x", {"reply_contains": "ok"}), ("y", {}))], Mutating)
    turns = suite.scenarios[0].trials[0].turns
    assert turns[0].tool_calls[0].args == {"items": ["a", "x"]}
    assert turns[1].tool_calls[0].args == {"items": ["a", "x", "y"]}


def test_markdown_escapes_pipes_in_ids_and_tags():
    suite, _, _ = flaky_suite()
    markdown = report.to_markdown(suite)
    row = next(line for line in markdown.splitlines() if line.startswith("| always"))
    assert row == r"| always\|fails | fail | 0/2 | a\|b, c |"
    assert "## Transcripts" not in markdown


def test_markdown_transcripts_show_failing_and_flaky_conversations(tmp_path):
    suite, coin, passing = flaky_suite()
    markdown = report.to_markdown(suite, transcripts=True)
    assert "## Transcripts" in markdown and "always|fails: trial 1 of 2 (fail)" in markdown
    for expected in ("**Caller:** first", "**Agent:** reply 1", "**Caller:** second",
                     '`book({"day": "thu", "n": 2})`', '`{"error": "taken"}`',
                     "PASS: reply contains 'reply 1'", "FAIL: no tool errors",
                     "FAIL: at most 0 tool call(s)", "handed off to a person"):
        assert expected in markdown, expected
    flaky = report.to_markdown(coin, transcripts=True)
    assert "coin: trial 2 of 3 (fail)" in flaky and "**Agent:** no" in flaky
    assert "trial 1 of 3" not in flaky
    assert "## Transcripts" not in report.to_markdown(passing, transcripts=True)
    out = tmp_path / "r.md"
    assert main(["run", "examples/scenarios/pizza.yaml", "--agent", "demo_agent:make_agent",
                 "--md", str(out), "--transcripts"]) == 1
    assert "**Agent:** Your pizza will be there in exactly 20 minutes." in out.read_text()


def test_text_report_shows_latency():
    _, _, passing = flaky_suite()
    assert "turn latency: p50 <1 ms, p95 <1 ms over 2 turn(s)" in report.to_text(passing)


def test_readme_sample_output_is_what_a_real_run_prints(capsys):
    from pathlib import Path

    readme = Path("README.md").read_text()
    block = readme.split("```\n", 1)[1].split("```", 1)[0]
    command, _, expected = block.partition("\n\n")
    assert command == "$ agent-evals run scenarios/pizza.yaml --agent demo_agent:make_agent"
    main(["run", "examples/scenarios/pizza.yaml", "--agent", "demo_agent:make_agent"])
    assert capsys.readouterr().out == expected
