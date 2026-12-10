"""Small-sample statistics for pass rates.

Agent runs are expensive, so suites run each scenario a handful of times. With
five trials a single unlucky answer moves the pass rate by 20 points, and a
bare "80%" hides that. These helpers put a range on a pass rate and say how
likely a drop between two runs is to be chance. Both are written out here
rather than imported so the package keeps its one runtime dependency.
"""
from __future__ import annotations

import math

Z_95 = 1.959963984540054   # two-sided 95% normal quantile


def wilson_interval(passes: int, n: int, z: float = Z_95) -> tuple[float, float]:
    """The Wilson score interval for `passes` successes out of `n` trials.

    Chosen over the textbook normal ("Wald") interval because that one collapses
    to a zero-width range at 0/n and n/n, exactly the results small suites give
    most often, and can stray outside 0..1.
    """
    if n <= 0:
        raise ValueError("a pass-rate interval needs at least one trial")
    if not 0 <= passes <= n:
        raise ValueError(f"passes must be between 0 and {n}, got {passes}")
    p = passes / n
    z2 = z * z
    centre = (p + z2 / (2 * n)) / (1 + z2 / n)
    half = z * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / (1 + z2 / n)
    # Pin the ends exactly: floating-point dust must not turn 0/n into a lower bound of 1e-17.
    low = 0.0 if passes == 0 else max(0.0, centre - half)
    high = 1.0 if passes == n else min(1.0, centre + half)
    return low, high


def fisher_exact_less(before_passes: int, before_n: int,
                      after_passes: int, after_n: int) -> float:
    """One-sided p-value that the "after" pass rate is lower than "before".

    Fisher's exact test on the 2x2 table of passes and failures: the chance,
    with the row and column totals fixed, of seeing `after_passes` or fewer
    passes in the second run if both runs had the same true pass rate. Exact
    rather than chi-squared because the counts here are tiny.
    """
    for passes, n in ((before_passes, before_n), (after_passes, after_n)):
        if n < 0 or not 0 <= passes <= n:
            raise ValueError(f"impossible pass count {passes}/{n}")
    total_passes = before_passes + after_passes
    total = before_n + after_n
    if total == 0:
        return 1.0
    denominator = math.comb(total, after_n)
    low = max(0, total_passes - before_n)
    numerator = sum(math.comb(total_passes, k) * math.comb(total - total_passes, after_n - k)
                    for k in range(low, after_passes + 1))
    return min(1.0, numerator / denominator)
