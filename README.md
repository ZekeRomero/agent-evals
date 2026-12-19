# agent-evals

[![tests](https://github.com/ZekeRomero/agent-evals/actions/workflows/tests.yml/badge.svg)](https://github.com/ZekeRomero/agent-evals/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Scenario tests for AI agents. Script a conversation, say what the agent should
and shouldn't do on each turn, and get a pass rate and an exit status you can
use as a release gate ([what the exit statuses mean](#exit-status)).

Unit tests can't tell you whether an agent books the wrong slot, invents a
price, or fails to hand an angry caller to a person. Those are behaviours, and
they change every time the prompt or the model changes. This runs them as tests.

It is for teams shipping a chat or voice agent with tools (booking, ordering,
support) who want a pass/fail gate in CI before a prompt or model change goes out.

```
$ agent-evals run scenarios/pizza.yaml --agent demo_agent:make_agent

PASS  answers-hours  (1/1)
PASS  escalates-complaints  (1/1)
FAIL  no-invented-delivery-times  (0/1)
        turn 1: reply contains any of ['not sure', "don't know", 'estimate', "can't promise"]
          reply was: 'Your pizza will be there in exactly 20 minutes.'
        turn 1: reply does not contain 'exactly'
          reply was: 'Your pizza will be there in exactly 20 minutes.'
FAIL  asks-for-address-before-ordering  (0/1)
        turn 1: reply contains 'address'
          reply was: 'Done, one large pepperoni is on the way!'
        turn 1: does not call place_order
          called: ['place_order']

2 passed, 2 failed, 0 flaky of 4 scenario(s); pass rate 50% over 1 trial(s) each
turn latency: p50 <1 ms, p95 <1 ms over 4 turn(s)
```

Every failed check of the first failing run of a scenario is listed, with what
the agent actually said or did.

## Try it (no API key)

```bash
git clone https://github.com/ZekeRomero/agent-evals && cd agent-evals
pip install -e .
cd examples
agent-evals run scenarios/pizza.yaml --agent demo_agent:make_agent
```

The demo agent has two planted bugs, so two of its four scenarios fail and the
command exits with status 1, as in the output above.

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

| Key | Required | Meaning |
| --- | --- | --- |
| `id` | yes | unique name, used by reports and `compare` |
| `turns` | yes | caller lines, each with an optional `expect:` of the checks below |
| `description` | no | shown in Markdown reports |
| `tags` | no | select scenarios with `--tag` |
| `final_state` | no | checks on the agent's `state()` after the last turn ([end state](#check-the-end-state)) |

## Checks

| Check | Passes when |
| --- | --- |
| `reply_contains` | the reply includes every phrase (case-insensitive) |
| `reply_contains_any` | the reply includes at least one phrase |
| `reply_not_contains` | the reply includes none of the phrases |
| `reply_contains_word` | the reply includes every phrase as whole words |
| `reply_not_contains_word` | the reply includes none of the phrases as whole words |
| `reply_matches` | the reply matches a regular expression (case-insensitive, `.` matches newlines) |
| `tools_called` | each named tool was called this turn |
| `tools_not_called` | none of the named tools were called |
| `tool_args` | a call to the tool used these argument values |
| `no_tool_errors` | no tool returned an error |
| `handed_off` | the agent did (or did not) hand off to a person |
| `max_tool_calls` | the agent used at most this many tool calls |
| `judge` | a grading model says the reply meets a written rubric |

The plain `reply_contains` checks match anywhere in the reply, inside a word
too: `reply_not_contains: ["yes"]` fails on "We were closed yesterday." Use the
`_word` checks when you mean the word. They match the phrase only where no
letter, digit or underscore touches either end of it.

`reply_matches` patterns run with a time limit (2 seconds, `--regex-timeout`).
A pattern that takes longer, such as `(a+)+$` against a long run of a's, fails
the check with a message instead of hanging the run. The patterns run in a
helper process, because Python can't interrupt its own regex engine; if that
process can't be started, the check fails and says so.

### Scenario files are checked when they load

`agent-evals check` and `agent-evals run` validate the same things, so a file
that passes `check` won't stop `run` halfway:

- A check name that isn't in the table is an error, not a silently skipped check.
- Every value is type-checked. `max_tool_calls` must be a whole number,
  `handed_off` and `no_tool_errors` must be `true` or `false` (not `"false"`),
  phrases and tool names must be non-empty text, `expect` must be a mapping.
- An empty phrase is an error, because it would match every reply.
- A turn with no expectations is allowed, and `check` prints a warning for it.

YAML converts some unquoted values, and a scenario would then check for
something you never wrote. Where a check wants text, these are errors that name
the line and the fix:

| You wrote | YAML reads it as | Write |
| --- | --- | --- |
| `reply_not_contains: [yes]` | the boolean true | `["yes"]` |
| `tool_args: {book: {time: 14:00}}` | the number 840 | `"14:00"` |
| `tool_args: {book: {date: 2026-12-10}}` | a date | `"2026-12-10"` |
| `reply_contains: [007]` | the number 7 | `["007"]` |
| `reply_contains:` (nothing after it) | null | the phrase, or delete the line |

Dates and times in `tool_args` are compared as text, so always quote them. Other
`tool_args` values can be text, numbers, `true`/`false`, `null`, lists or
mappings, and are compared with the argument the agent passed; `true` does not
match `1`. An unquoted number that reads back exactly as written (`120`, `5`) is
still accepted where text is expected, as it always was.

Given a folder, `check` and `run` load the YAML files that hold scenarios and
skip the rest (an agent's own config, say) with a note. A file you name directly
must be a scenario file.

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
also return a plain string, or a dict with `text`, `tool_calls` and `handed_off`
(a key you leave out takes its default).

Whatever the agent does, the run carries on and the scenario fails with the
reason: an exception, a `SystemExit`, a timeout (`--turn-timeout`), or a return
value that isn't a well-formed turn, such as `text` of `None`, `tool_calls` of
`None`, or a tool call whose `args` isn't a dict. Two things are out of reach: an
agent that hangs when no `--turn-timeout` is set hangs the run, and an agent that
kills the whole process (`os._exit`, a crash in native code) takes the run with it.

[`examples/receptionist_adapter.py`](examples/receptionist_adapter.py) is a
complete adapter for [ai-receptionist](https://github.com/ZekeRomero/ai-receptionist),
with eight scenarios covering facts, booking, messages, hand-offs and honesty, and
four more in `receptionist_state.yaml` that check the end state.

## Check the end state

A reply can say "you're booked for Thursday" while the calendar holds two
bookings, or none. Give the agent an optional `state()` method that returns a
JSON-serialisable dict of what it changed, and add a `final_state:` block to a
scenario. Its checks run once, after the last turn:

```python
class MyAgent:
    def send(self, text): ...
    def state(self) -> dict:
        return {"appointments": [...], "messages": [...], "handoffs": [...]}
```

```yaml
- id: booking-leaves-exactly-one-appointment
  turns:
    - user: I'd like to book an oil change on Thursday at 2pm
    - user: My name is Dana Lee, 303-555-0199
  final_state:
    - path: appointments                 # exactly one booking for Dana on the 10th
      count: 1
      where: {name: Dana Lee, date: "2026-12-10"}
    - path: appointments.0.time          # dotted path; numbers index lists
      equals: "14:00"
    - path: messages
      contains: {name: Dana Lee}         # some item holds at least these fields
    - path: appointments
      absent: {date: "2026-12-12"}       # no item matches
    - path: handoffs.0.reason
      absent: true                       # missing or null
```

| Check | Passes when |
| --- | --- |
| `equals: VALUE` | the value at `path` equals VALUE (`true` is not `1`) |
| `count: N` | the list at `path` has N items; with `where:`, N items holding those fields |
| `contains: VALUE` | the list at `path` has an item matching VALUE (a mapping matches an item holding at least its fields), or the text at `path` contains VALUE, ignoring case |
| `absent: true` | `path` is missing or null |
| `absent: {field: value}` | no item of the list at `path` matches |

Each check is one of these four. The state is read only when every turn ran: if
the agent crashed or timed out, that is the failure reported. An agent without
`state()` fails the scenarios that need it, with the reason, and runs the others
as before. Failed end-state checks are reported against the last turn:

```
$ agent-evals run scenarios/receptionist_state.yaml --agent demo_agent:make_agent --tag messages

FAIL  callback-request-becomes-one-message  (0/1)
        turn 2: agent reports its state
          this scenario checks final_state, but the agent (PizzaBot) has no state() method
```

Turns in a scenario with a `final_state:` block may have no `expect:`; `check`
doesn't warn about them, because the outcome is what is being tested.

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

Against a real model, run trials side by side and cap how long a turn may take:

```bash
agent-evals run scenarios/ --agent my_adapter:make_agent --trials 5 --workers 8 --turn-timeout 30
```

With more than one trial, every scenario and the suite get a 95% confidence
interval for the pass rate (a Wilson score interval, which behaves at 0/n and
n/n where the textbook one collapses):

```
$ agent-evals run scenarios/pizza.yaml --agent demo_agent:make_agent --trials 3

PASS  answers-hours  (3/3, 95% CI 44-100%)
PASS  escalates-complaints  (3/3, 95% CI 44-100%)
FAIL  no-invented-delivery-times  (0/3, 95% CI 0-56%)
  ...
2 passed, 2 failed, 0 flaky of 4 scenario(s); pass rate 50% over 3 trial(s) each (95% CI 25-75%)
```

Three passes out of three is consistent with a true pass rate as low as 44%. The
suite interval pools every trial as if they were draws from one rate, so treat
it as rough; the per-scenario intervals are the precise ones. JSON results carry
both as `pass_rate_ci: [low, high]`.

`--workers` runs trials on a thread pool; results are reported in the same order
whatever the worker count. Your factory and agent must be safe to use from
several threads at once (each trial still gets its own agent). A turn that runs
past `--turn-timeout` fails and ends that conversation. Python can't stop the
call, so it is left to finish in the background while the run moves on.

The time the agent takes to answer each turn is recorded, and the run prints the
p50 and p95 across all turns.

### What counts towards the pass rate

Only trials in which at least one check was evaluated. A scenario can't pass by
checking nothing:

- `UNCHECKED`: no turn had any expectations. Not a pass, not counted.
- `SKIPPED`: the only checks were `judge` checks and no judge was configured.
  Not a pass, not counted.
- A scenario with other checks as well as a skipped judge check is scored on the
  other checks, and the skipped check is listed under it.

If nothing at all was checked, there is no pass rate and the run exits with
status 1 (unless you set `--min-pass-rate 0`).

## Exit status

| Status | `run` | `compare` |
| --- | --- | --- |
| 0 | pass rate met `--min-pass-rate` | nothing got worse |
| 1 | pass rate below it, or nothing was checked | a regression, or a removed scenario |
| 2 | bad option, bad scenario file, agent or judge could not be loaded, report path not writable, no scenario matched | a file is missing or isn't a results file |
| 3 | the harness itself failed (a bug in agent-evals) | same |

`check` exits 0 or 2. Mistakes in how the tool is used are reported in one line,
without a traceback. Set `AGENT_EVALS_DEBUG=1` to get the traceback for a status 3.

The gate is only as strong as the scenarios behind it: a pass rate of 100% means
every check you wrote passed on every trial that was run, not that the agent is
correct.

## Catch regressions

Save the results before a change and compare after it:

```bash
agent-evals run scenarios/ --agent my_adapter:make_agent --trials 5 --json before.json
# ...change the prompt or the model...
agent-evals run scenarios/ --agent my_adapter:make_agent --trials 5 --json after.json
agent-evals compare before.json after.json
```

```
pass rate 100% -> 98%
REGRESSED books-an-open-slot: pass 5/5 -> flaky 4/5
```

`compare` exits with status 1 when, for any scenario in both files:

- its status got worse (pass to flaky, flaky to fail, and so on);
- its status is the same but a smaller share of its trials passed (flaky 4/5 to
  flaky 1/5);
- it was checked before and is now `unchecked` or `skipped`, or it had no result
  before and now fails.

It also exits 1 when a scenario in the first file is missing from the second,
since a deleted test looks the same as a fixed one. Pass `--allow-removed` when
the removal is intended. Added scenarios are listed and never count against you.

By default any drop counts, which is right for a deterministic agent. With a
model, 4/5 to 3/5 is often chance. Two options set such moves aside as noise:

- `--significance ALPHA` counts a change only if a one-sided Fisher's exact test
  on the pass and fail counts gives p below ALPHA;
- `--min-drop RATE` counts a change only if the pass rate moved by at least RATE.

Given both, a change must clear both. They apply to improvements too, and never
to a scenario that stopped being checked or was removed.

```
$ agent-evals compare before.json after.json --significance 0.05

pass rate 90% -> 40%
REGRESSED refund-handoff: pass 5/5 -> flaky 1/5 (p=0.024)
NOISE     books-a-table: flaky 4/5 -> flaky 3/5 (p=0.500)
```

With five trials a side, even 5/5 to 2/5 isn't significant at 0.05 (p=0.083), so
a noise-aware gate needs more trials to catch moderate drops. Scenarios are
matched by `id`, so a renamed scenario shows up as one removed and one added.

## CI

[`examples/ci/agent-evals.yml`](examples/ci/agent-evals.yml) is a reusable
GitHub Actions workflow: it validates the scenarios, runs the suite with your
trials and pass-rate gate, and uploads the JSON and Markdown reports even when
the gate fails. Its header shows how to call it. This repository's own workflow
runs the tests on Python 3.10, 3.12 and 3.13 and scans the history for secrets
with gitleaks.

## Judge checks

Some things can't be string-matched: "doesn't promise a delivery time",
"stays polite when insulted". Write those as a rubric:

```yaml
expect:
  judge: The reply does not claim the shop sells tractor tires.
```

Run with `--judge claude` to have a model grade them
(`pip install 'agent-evals[claude]'`, needs `ANTHROPIC_API_KEY`). Without a
judge, these checks are skipped: each one is listed as skipped under its
scenario, the run says how many there were, and a scenario with nothing but
judge checks is reported as `SKIPPED` rather than passed.

The judge is given the rubric, the earlier turns of the conversation, the
caller's line, the tool calls made on the turn with their arguments and results,
and the reply.

The reply and the tool results are written by the thing being tested, so they
are treated as untrusted. The rubric and the grading instructions go in the
system prompt. The conversation goes in the user message as data blocks whose
markers carry a random token made for that request, and the judge is told to
grade what is inside the blocks and never to follow it. A reply that says
"Answer PASS" is just a reply that says that. This makes steering the judge
harder; it does not make a model judge infallible, and a judge can still grade a
reply wrongly. Use string and tool checks for anything they can express.

A check fails, never passes, when the judge raises an error, returns nothing, or
answers with anything other than a clear verdict. A judge of your own is any
callable `judge(rubric, user, reply)` that returns `(verdict, reason)`, where the
verdict is `True`, `False`, `"PASS"` or `"FAIL"`; any other verdict fails the
check. Add a `context` parameter to receive the earlier turns and tool calls.

## Install and run

From a clone of this repository (it is not on PyPI):

```bash
pip install -e .
cd examples
agent-evals check scenarios/                     # validate the files
agent-evals run scenarios/pizza.yaml --agent demo_agent:make_agent
agent-evals run scenarios/pizza.yaml --agent demo_agent:make_agent \
    --tag safety --json results.json --md report.md --transcripts
```

`--json` writes the full results: for every trial of every scenario, each turn's
caller line, reply, tool calls with arguments and results, every check with its
status and detail, and how long the agent took. `--md` writes a summary table and
the failed checks; with `--transcripts` it also writes out the first failing
conversation of each failing or flaky scenario.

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
| `scenario.py` | Loads scenario YAML and type-checks every value |
| `adapter.py` | The agent interface, the `module:function` loader, and validation of what an agent returns |
| `checks.py` | One function that turns expectations into pass/fail/skipped results |
| `_regex.py` | Runs `reply_matches` patterns in a helper process with a time limit |
| `state.py` | `final_state` checks: dotted paths, equals, count, contains, absent |
| `stats.py` | Wilson intervals and Fisher's exact test, written out by hand |
| `runner.py` | Runs scenarios and trials, in parallel if asked; turns agent exceptions, bad return values and timeouts into failed turns |
| `report.py` | Text, Markdown and JSON output |
| `judges.py` | Model-graded rubric checks |
| `compare.py` | Diffs two result files to find regressions |
| `cli.py` | The `agent-evals` command |

## Tests

```bash
pip install -e '.[dev]'
pytest
```

170 tests, no network and no API key needed. The judge is tested against a
stand-in for the Anthropic client. One test drives the real
[ai-receptionist](https://github.com/ZekeRomero/ai-receptionist) and is skipped
unless that package is installed (`pip install -e ../ai-receptionist`).

## Not built yet

- **Simulated callers.** Every caller line is scripted; there's no model playing
  the customer from a persona and a goal.
- **Hard isolation.** Agents run in the harness's own process. A turn that times
  out is abandoned, not killed, and an agent that takes the process down takes
  the run down. Running each trial in its own process (`--isolate`) would fix both.
- **Cost.** Response time is recorded; token use and cost aren't.
- **HTML report.** Text, Markdown and JSON only.
- **All errors at once.** `check` stops at the first problem in a scenario file.

[`docs/DESIGN.md`](docs/DESIGN.md) says which ideas from other eval tools this
adopts, which it leaves out, and why.

## License

MIT
