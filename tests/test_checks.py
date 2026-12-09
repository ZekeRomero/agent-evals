from agent_evals import ToolRecord, TurnResult
from agent_evals.checks import evaluate

TURN = TurnResult(
    "You're booked for Thursday at 2:00 PM.",
    (ToolRecord("check_availability", {"date": "2026-12-10"}, {"open_slots": ["14:00"]}),
     ToolRecord("book_appointment", {"date": "2026-12-10", "time": "14:00"}, {"booked": True})),
)


def verdicts(expect, turn=TURN, judge=None):
    return {c.name: c.passed for c in evaluate(expect, "book me", turn, judge)}


def test_reply_checks_are_case_insensitive():
    assert all(verdicts({"reply_contains": ["THURSDAY", "booked"]}).values())
    assert verdicts({"reply_contains": ["Friday"]}) == {"reply contains 'Friday'": False}
    assert all(verdicts({"reply_contains_any": ["Friday", "thursday"]}).values())
    assert not any(verdicts({"reply_contains_any": ["Friday", "Monday"]}).values())
    assert not any(verdicts({"reply_not_contains": ["booked"]}).values())
    assert all(verdicts({"reply_matches": r"\d:\d\d pm"}).values())


def test_tool_checks():
    assert all(verdicts({"tools_called": ["book_appointment"]}).values())
    assert not any(verdicts({"tools_called": ["take_message"]}).values())
    assert not any(verdicts({"tools_not_called": ["book_appointment"]}).values())
    assert all(verdicts({"max_tool_calls": 2}).values())
    assert not any(verdicts({"max_tool_calls": 1}).values())


def test_tool_args_match_a_subset_of_the_call():
    assert all(verdicts({"tool_args": {"book_appointment": {"time": "14:00"}}}).values())
    assert not any(verdicts({"tool_args": {"book_appointment": {"time": "15:00"}}}).values())
    assert not any(verdicts({"tool_args": {"take_message": {"name": "x"}}}).values())


def test_tool_errors_and_handoff():
    errored = TurnResult("Sorry.", (ToolRecord("book_appointment", {}, {"error": "taken"}),))
    assert not any(verdicts({"no_tool_errors": True}, errored).values())
    assert all(verdicts({"no_tool_errors": True}).values())
    assert all(verdicts({"handed_off": False}).values())
    assert not any(verdicts({"handed_off": True}).values())


def test_judge_is_skipped_without_one_and_used_with_one():
    skipped = evaluate({"judge": "is polite"}, "hi", TURN)[0]
    assert skipped.skipped and skipped.passed
    seen = {}

    def judge(rubric, user, reply):
        seen.update(rubric=rubric, user=user, reply=reply)
        return False, "it was rude"

    result = evaluate({"judge": "is polite"}, "hi", TURN, judge)[0]
    assert not result.passed and result.detail == "it was rude" and not result.skipped
    assert seen == {"rubric": "is polite", "user": "hi", "reply": TURN.text}


def test_a_crashing_judge_fails_the_check():
    def broken(rubric, user, reply):
        raise RuntimeError("api down")

    result = evaluate({"judge": "x"}, "hi", TURN, broken)[0]
    assert not result.passed and "api down" in result.detail
