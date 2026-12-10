# Design notes

agent-evals tests one kind of thing: a conversational agent with tools, such as
a phone receptionist, run against scripted conversations. This page records what
it takes from established evaluation tools and published work on testing
agents, what it leaves out, and why. It is a summary in our own words, not a
survey.

## What others do

- **promptfoo** is configuration-first: test cases in YAML, a large set of
  deterministic assertions (contains, regex, JSON shape, cost, latency) beside
  model-graded ones, and a CI mode that compares runs.
- **Inspect** (UK AI Security Institute) splits an evaluation into a dataset,
  solvers that drive the model, and scorers that grade the outcome. It runs
  each sample over several *epochs* and reduces the scores, reports standard
  errors, and runs agent tasks inside sandboxes.
- **LangSmith** and **Braintrust** treat an evaluation as an *experiment*
  over a dataset, keep every run, and show diffs between experiments with
  per-example drill-down and traces.
- **OpenAI Evals** popularised a registry of eval templates: exact or fuzzy
  match, and "model-graded" evals driven by a rubric.
- **tau-bench** (Sierra) and similar agent benchmarks score a conversation by
  the *state of the world it leaves behind* (the database after the agent's
  tool calls) rather than its wording, drive the conversation with a
  model-simulated user who has a goal, and report pass^k, the chance that all
  of k trials succeed, because an agent that is right 80% of the time is not
  reliable.
- Engineering write-ups on agent testing repeat a few lessons: grade outcomes
  over trajectories, keep deterministic checks first and model judges second,
  run several trials because results are flaky, and treat a small difference
  between two runs with suspicion.

## Adopted

| Idea | Here | Why |
| --- | --- | --- |
| Declarative test files | YAML scenarios, type-checked on load | Another project generates scenarios; a strict schema catches its mistakes before a run, not during one. |
| Deterministic checks first, judge second | Phrase, regex, tool and hand-off checks; an optional judge; scenarios with only an unconfigured judge are `SKIPPED`, not passed | Deterministic checks are free and reproducible. A judge is a second model with its own error rate. |
| End-state grading | `final_state:` checks against an optional `state()` on the adapter | Wording and tool order change with every prompt; "exactly one booking for Dana on the 10th" does not. It is the check that matters most for a receptionist. |
| Repeated trials | `--trials`, `FLAKY` status, pass-rate gate | Same reason as Inspect's epochs: a single run of a model says little. |
| Uncertainty on every rate | Wilson 95% interval per scenario and for the suite | Five trials is the realistic budget. The interval shows how little 5/5 proves, and Wilson behaves at 0/n and n/n where the textbook interval collapses to zero width. |
| Run-to-run comparison | `compare`, strict by default; `--significance` (one-sided Fisher's exact test) and `--min-drop` opt in | Strict is right for deterministic agents and for small suites. Fisher is exact for tiny counts where chi-squared is not, and fits the data we have: passes and failures per side. |
| Transcripts | Every trial's turns, tool calls and checks in JSON; failing ones in Markdown | When a check fails, the conversation is the evidence. |
| CI as a first-class use | Exit statuses, reusable workflow that uploads reports | The pass-rate gate exists to block a release. |

Both statistics are written by hand in `stats.py` because the package keeps one
runtime dependency.

## Left out, for now or for good

- **A hosted dashboard or experiment store** (LangSmith, Braintrust). Results
  are files: JSON for machines, Markdown for people. A team that wants history
  can keep the JSON in CI artifacts. Running a service is out of scope.
- **A plugin registry of eval templates** (OpenAI Evals, promptfoo's provider
  list). The adapter is one method; the check list is small and closed so a
  generated scenario can be validated completely.
- **pass^k as a headline number.** It is easy to derive from the per-trial
  results in the JSON, but with five trials it mostly restates "did any trial
  fail", which `FLAKY` already says. The interval carries more information.
- **Multiple-comparison correction in `compare`.** With dozens of scenarios
  some will cross any threshold by chance. The noise options are a filter for
  obvious coin flips, not a significance claim about the suite, and the README
  says so.
- **Simulated callers** (tau-bench's model-played user). Worth doing: scripted
  callers never go off-script the way real ones do. Not built yet; the design is
  a `Caller` interface with a deterministic scripted implementation for tests,
  a model-backed one, a max-turns limit, and evaluation through `final_state`
  and conversation-level checks.
- **Sandboxing** (Inspect). Process isolation per trial, so a hung or crashing
  agent can be killed, is the next step and is not built. Container sandboxes
  are out of scope: the agents tested here call business tools, not a shell.
- **Token cost and an HTML report.** Useful, not built yet.
