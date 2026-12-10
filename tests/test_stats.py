"""Wilson intervals, Fisher's exact test and the noise-aware compare built on them."""
import json

import pytest

from agent_evals import run_suite
from agent_evals import report
from agent_evals.cli import main
from agent_evals.compare import compare
from agent_evals.scenario import parse_scenario
from agent_evals.stats import fisher_exact_less, wilson_interval


# --- Wilson score interval --------------------------------------------------------------
# Reference values: the standard Wilson score interval at z = 1.959964 (95%).

@pytest.mark.parametrize("passes, n, low, high", [
    (0, 10, 0.0, 0.27753),
    (10, 10, 0.72247, 1.0),
    (5, 10, 0.23659, 0.76341),
    (8, 10, 0.49016, 0.94332),
    (1, 5, 0.03622, 0.62449),
])
def test_wilson_interval_matches_known_values(passes, n, low, high):
    lo, hi = wilson_interval(passes, n)
    assert lo == pytest.approx(low, abs=1e-4)
    assert hi == pytest.approx(high, abs=1e-4)


def test_wilson_interval_stays_inside_zero_and_one():
    for n in range(1, 30):
        for k in range(n + 1):
            lo, hi = wilson_interval(k, n)
            assert 0.0 <= lo <= k / n <= hi <= 1.0


def test_wilson_interval_rejects_impossible_counts():
    with pytest.raises(ValueError):
        wilson_interval(3, 2)
    with pytest.raises(ValueError):
        wilson_interval(-1, 2)
    with pytest.raises(ValueError):
        wilson_interval(0, 0)


# --- Fisher's exact test (one-sided: is "after" worse than "before"?) --------------------

@pytest.mark.parametrize("before, after, p", [
    ((5, 5), (1, 5), 0.0238095),    # 5/5 -> 1/5: 6/252
    ((4, 5), (3, 5), 0.5),          # 4/5 -> 3/5: 126/252
    ((3, 4), (1, 4), 0.2428571),    # the "lady tasting tea" table, one-sided
    ((5, 5), (5, 5), 1.0),
    ((0, 5), (0, 5), 1.0),
    ((10, 10), (0, 10), 1 / 184756),
])
def test_fisher_exact_matches_known_values(before, after, p):
    assert fisher_exact_less(*before, *after) == pytest.approx(p, rel=1e-5)


def test_fisher_exact_is_large_when_after_is_better():
    assert fisher_exact_less(1, 5, 5, 5) == pytest.approx(1.0)


# --- reports carry the intervals ---------------------------------------------------------

class Coin:
    """Passes on every other agent it builds."""
    made = 0

    def __init__(self):
        Coin.made += 1
        self.good = Coin.made % 2 == 0

    def send(self, text):
        return "yes" if self.good else "no"


def test_reports_show_wilson_intervals_with_trials():
    Coin.made = 0
    scen = parse_scenario({"id": "coin", "turns": [{"user": "?",
                                                    "expect": {"reply_contains": "yes"}}]})
    suite = run_suite([scen], Coin, trials=4)
    assert suite.scenarios[0].pass_rate_interval() == pytest.approx(wilson_interval(2, 4))
    assert suite.pass_rate_interval() == pytest.approx(wilson_interval(2, 4))
    text = report.to_text(suite)
    assert "2/4, 95% CI 15-85%" in text
    assert "95% CI 15-85%" in report.summary_line(suite)
    data = report.to_dict(suite)
    assert data["pass_rate_ci"] == pytest.approx(list(wilson_interval(2, 4)), abs=1e-4)
    assert data["scenarios"][0]["pass_rate_ci"] == data["pass_rate_ci"]


def test_single_trial_text_report_is_unchanged():
    scen = parse_scenario({"id": "one", "turns": [{"user": "?",
                                                   "expect": {"reply_contains": "x"}}]})
    suite = run_suite([scen], lambda: type("A", (), {"send": lambda s, t: "x"})())
    assert "CI" not in report.to_text(suite)
    assert report.to_dict(suite)["scenarios"][0]["pass_rate_ci"] == [pytest.approx(0.2065, abs=1e-3), 1.0]


# --- noise-aware compare -----------------------------------------------------------------

def results(tmp_path, name, scenarios):
    path = tmp_path / name
    path.write_text(json.dumps({"pass_rate": 0.5, "trials": 5, "scenarios": [
        {"id": sid, "status": status, "passes": passes, "scored": 5}
        for sid, (status, passes) in scenarios.items()]}))
    return str(path)


def test_default_compare_stays_strict(tmp_path):
    a = results(tmp_path, "a.json", {"s": ("flaky", 4)})
    b = results(tmp_path, "b.json", {"s": ("flaky", 3)})
    assert compare(a, b).regressed


def test_significance_ignores_a_small_drop_but_catches_a_big_one(tmp_path, capsys):
    a = results(tmp_path, "a.json", {"small": ("flaky", 4), "big": ("pass", 5)})
    b = results(tmp_path, "b.json", {"small": ("flaky", 3), "big": ("flaky", 1)})
    result = compare(a, b, significance=0.05)
    assert [c.id for c in result.regressions] == ["big"]
    assert [c.id for c in result.within_noise] == ["small"]
    assert main(["compare", a, b, "--significance", "0.05"]) == 1
    out = capsys.readouterr().out
    assert "REGRESSED big: pass 5/5 -> flaky 1/5 (p=0.024)" in out
    assert "NOISE     small: flaky 4/5 -> flaky 3/5 (p=0.500)" in out


def test_min_drop_alone(tmp_path):
    a = results(tmp_path, "a.json", {"s": ("flaky", 4)})
    b = results(tmp_path, "b.json", {"s": ("flaky", 3)})
    assert not compare(a, b, min_drop=0.25).regressed
    assert compare(a, b, min_drop=0.2).regressed
    assert main(["compare", a, b, "--min-drop", "0.25"]) == 0


def test_noise_filter_also_applies_to_improvements(tmp_path):
    a = results(tmp_path, "a.json", {"s": ("flaky", 3)})
    b = results(tmp_path, "b.json", {"s": ("flaky", 4)})
    result = compare(a, b, significance=0.05)
    assert not result.improvements and [c.id for c in result.within_noise] == ["s"]


def test_losing_a_check_is_a_regression_whatever_the_noise_settings(tmp_path):
    a = results(tmp_path, "a.json", {"s": ("pass", 5)})
    b = tmp_path / "b.json"
    b.write_text(json.dumps({"pass_rate": 0, "scenarios": [
        {"id": "s", "status": "unchecked", "passes": 0, "scored": 0}]}))
    assert compare(a, str(b), significance=0.05, min_drop=0.5).regressed


@pytest.mark.parametrize("flag, value", [("--significance", "0"), ("--significance", "1"),
                                         ("--min-drop", "-0.1"), ("--min-drop", "1.5")])
def test_compare_rejects_out_of_range_noise_options(tmp_path, flag, value):
    a = results(tmp_path, "a.json", {"s": ("pass", 5)})
    assert main(["compare", a, a, flag, value]) == 2
