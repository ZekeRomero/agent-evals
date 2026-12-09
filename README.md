# agent-evals

Scenario tests for AI agents. Script a conversation, say what the agent should
and shouldn't do on each turn, and get a pass rate you can gate a release on.

Unit tests can't tell you whether an agent books the wrong slot, invents a
price, or fails to hand an angry caller to a person. Those are behaviours, and
they change every time the prompt or the model changes. This runs them as tests.

```
$ agent-evals run scenarios/pizza.yaml --agent demo_agent:make_agent

PASS  answers-hours  (1/1)
PASS  escalates-complaints  (1/1)
FAIL  no-invented-delivery-times  (0/1)
        turn 1: reply does not contain 'exactly'
          reply was: 'Your pizza will be there in exactly 20 minutes.'
FAIL  asks-for-address-before-ordering  (0/1)
        turn 1: does not call place_order
          called: ['place_order']

2 passed, 2 failed, 0 flaky of 4 scenario(s); pass rate 50% over 1 trial(s) each
```

## A scenario

```yaml
- id: books-an-open-slot
  description: The calendar must be checked before anything is booked.
  tags: [booking]
  turns:
    - user: I'd like to book an oil change on Thursday at 2pm
      expect:
        tools_called: [check_availability]
        tools_not_called: [book_appointment]
    - user: My name is Dana Lee, 303-555-0199
      expect:
        tool_args:
          book_appointment: {date: "2026-12-10", time: "14:00", name: Dana Lee}
        no_tool_errors: true
        reply_contains: ["Thursday"]
```

Each turn is sent to the agent in order, in one conversation.

## Checks

| Check | Passes when |
| --- | --- |
| `reply_contains` | the reply includes every phrase (case-insensitive) |
| `reply_contains_any` | the reply includes at least one phrase |
| `reply_not_contains` | the reply includes none of the phrases |
| `reply_matches` | the reply matches a regular expression |
| `tools_called` | each named tool was called this turn |
| `tools_not_called` | none of the named tools were called |
| `tool_args` | a call to the tool used these argument values |
| `no_tool_errors` | no tool returned an error |
| `handed_off` | the agent did (or did not) hand off to a person |
| `max_tool_calls` | the agent used at most this many tool calls |
| `judge` | a grading model says the reply meets a written rubric |

A typo in a check name is an error, not a silently skipped check.

## Connect your agent

Write a factory that returns an object with a `send` method:

```python
from agent_evals import ToolRecord, TurnResult

class MyAgent:
    def send(self, text: str) -> TurnResult:
        reply = my_real_agent.respond(text)
        return TurnResult(
            text=reply.text,
            tool_calls=tuple(ToolRecord(c.name, c.args, c.result) for c in reply.calls),
            handed_off=reply.transferred,
        )

def make_agent():
    return MyAgent()
```

Then pass it as `--agent your_module:make_agent`. The factory is called once per
run of each scenario, so conversations never leak into each other. `send` can
also return a plain string or a dict.

[`examples/receptionist_adapter.py`](examples/receptionist_adapter.py) is a
complete adapter for [ai-receptionist](https://github.com/ZekeRomero/ai-receptionist),
with eight scenarios covering facts, booking, messages, hand-offs and honesty.

## Models aren't deterministic

A real model can pass a scenario four times out of five. Run each scenario
several times and set the bar you're willing to ship at:

```bash
agent-evals run scenarios/ --agent my_adapter:make_agent --trials 5 --min-pass-rate 0.95
```

A scenario that passes on some trials and fails on others is reported as
`FLAKY`, separately from one that always fails. The command exits with status 1
when the overall pass rate is under `--min-pass-rate`, which is what lets you
put it in CI.

## Catch regressions

Save the results before a change and compare after it:

```bash
agent-evals run scenarios/ --agent my_adapter:make_agent --json before.json
# ...change the prompt or the model...
agent-evals run scenarios/ --agent my_adapter:make_agent --json after.json
agent-evals compare before.json after.json
```

```
pass rate 100% -> 88%
REGRESSED books-an-open-slot: pass -> flaky
```

`compare` exits with status 1 if any scenario got worse.

## Judge checks

Some things can't be string-matched: "doesn't promise a delivery time",
"stays polite when insulted". Write those as a rubric:

```yaml
expect:
  judge: The reply does not claim the shop sells tractor tires.
```

Run with `--judge claude` to have a model grade them
(`pip install 'agent-evals[claude]'`, needs `ANTHROPIC_API_KEY`). Without a
judge, these checks are skipped and the run says how many. A judge that errors
fails the check; it never passes by accident.

## Install and run

```bash
pip install -e .
cd examples
agent-evals check scenarios/                     # validate the files
agent-evals run scenarios/pizza.yaml --agent demo_agent:make_agent
agent-evals run scenarios/pizza.yaml --agent demo_agent:make_agent \
    --tag safety --json results.json --md report.md
```

`demo_agent.py` is a small agent with two planted bugs, so you can see what a
failing run looks like.

## Use it from code

```python
from agent_evals import load_agent, load_scenarios, run_suite

suite = run_suite(load_scenarios("scenarios/"), load_agent("my_adapter:make_agent"), trials=3)
print(suite.pass_rate)
for outcome in suite.scenarios:
    print(outcome.scenario.id, outcome.status)
```

## How it's built

| File | Job |
| --- | --- |
| `scenario.py` | Loads and validates scenario YAML |
| `adapter.py` | The agent interface and `module:function` loader |
| `checks.py` | One function that turns expectations into pass/fail results |
| `runner.py` | Runs scenarios and trials; isolates agent crashes to the scenario |
| `report.py` | Text, Markdown and JSON output |
| `judges.py` | Model-graded rubric checks |
| `compare.py` | Diffs two result files to find regressions |
| `cli.py` | The `agent-evals` command |

## Tests

```bash
pip install -e '.[dev]'
pytest
```

33 tests, no network and no API key needed. The judge is tested against a
stand-in for the Anthropic client.

## Not built yet

- **Parallel runs.** Scenarios run one at a time, which is slow against a real
  model at high trial counts.
- **Cost and latency.** Token use and response time aren't recorded.
- **Simulated callers.** Every caller line is scripted; there's no model playing
  the customer.

## License

MIT
