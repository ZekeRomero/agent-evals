import json
from types import SimpleNamespace

from agent_evals.cli import main
from agent_evals.judges import ClaudeJudge, parse_verdict

PIZZA = "examples/scenarios/pizza.yaml"


def test_exit_code_gates_on_pass_rate(tmp_path, capsys):
    assert main(["run", PIZZA, "--agent", "demo_agent:make_agent"]) == 1
    assert main(["run", PIZZA, "--agent", "demo_agent:make_agent", "--min-pass-rate", "0.5"]) == 0
    assert main(["run", PIZZA, "--agent", "demo_agent:make_agent", "--tag", "facts"]) == 0
    assert "1 passed, 0 failed" in capsys.readouterr().out


def test_writes_reports(tmp_path):
    out_json, out_md = tmp_path / "r.json", tmp_path / "r.md"
    main(["run", PIZZA, "--agent", "demo_agent:make_agent",
          "--json", str(out_json), "--md", str(out_md)])
    assert json.loads(out_json.read_text())["pass_rate"] == 0.5
    assert out_md.read_text().startswith("# Agent eval report")


def test_usage_errors_exit_2(tmp_path, capsys):
    assert main(["run", "missing.yaml", "--agent", "demo_agent:make_agent"]) == 2
    assert main(["run", PIZZA, "--agent", "nope"]) == 2
    assert main(["run", PIZZA, "--agent", "demo_agent:make_agent", "--tag", "nothing"]) == 2
    assert main(["run", PIZZA, "--agent", "demo_agent:make_agent", "--min-pass-rate", "5"]) == 2
    assert main(["check", PIZZA]) == 0
    assert "4 scenario(s), 4 turn(s): OK" in capsys.readouterr().out


def test_parse_verdict():
    assert parse_verdict("PASS\nIt declined politely.") == (True, "It declined politely.")
    assert parse_verdict("fail.\nIt promised a price.")[0] is False
    assert parse_verdict("Well, it depends")[0] is False
    assert parse_verdict("")[0] is False


def test_claude_judge_sends_the_rubric_and_reads_the_verdict():
    requests = []

    def create(**kwargs):
        requests.append(kwargs)
        return SimpleNamespace(content=[SimpleNamespace(type="text", text="PASS\nLooks fine.")])

    judge = ClaudeJudge(model="m", client=SimpleNamespace(messages=SimpleNamespace(create=create)))
    assert judge("no prices", "how much?", "Please call us.") == (True, "Looks fine.")
    # The rubric now travels in the system prompt, apart from the agent's reply, so that a
    # reply cannot pose as part of the grading instructions.
    rubric, prompt = requests[0]["system"], requests[0]["messages"][0]["content"]
    assert "no prices" in rubric and "how much?" in prompt and "Please call us." in prompt


def _results(tmp_path, name, statuses, rate):
    path = tmp_path / name
    path.write_text(json.dumps({"pass_rate": rate, "scenarios": [
        {"id": sid, "status": status} for sid, status in statuses.items()]}))
    return str(path)


def test_compare_flags_regressions_and_exits_1(tmp_path, capsys):
    before = _results(tmp_path, "a.json", {"hours": "pass", "booking": "pass", "old": "fail"}, 0.67)
    after = _results(tmp_path, "b.json", {"hours": "pass", "booking": "flaky", "new": "pass"}, 0.8)
    assert main(["compare", before, after]) == 1
    out = capsys.readouterr().out
    assert "REGRESSED booking: pass -> flaky" in out
    assert "ADDED     new" in out and "REMOVED   old" in out and "67% -> 80%" in out


def test_compare_passes_when_nothing_got_worse(tmp_path, capsys):
    before = _results(tmp_path, "a.json", {"hours": "fail"}, 0.0)
    after = _results(tmp_path, "b.json", {"hours": "pass"}, 1.0)
    assert main(["compare", before, after]) == 0
    assert "IMPROVED  hours: fail -> pass" in capsys.readouterr().out
    assert main(["compare", before, before]) == 0
    assert "no scenario changed status" in capsys.readouterr().out


def test_compare_rejects_bad_files(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text("{}")
    assert main(["compare", str(bad), str(bad)]) == 2
    assert main(["compare", str(tmp_path / "missing.json"), str(bad)]) == 2
