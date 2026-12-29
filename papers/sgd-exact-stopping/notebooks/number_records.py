"""Recording the paper's reported numbers, and the statistics behind them.

`Numbers` keeps each reported value at full precision under a descriptive key. Values are grouped
by the passage that prints them, and each group carries one or more anchors: text that stands in
the 80 characters before every number of the group where the paper prints it. A value with an
anchor counts only where it prints, so a value cannot vouch for an unrelated number of the same
spelling elsewhere in the paper.

Some stated bounds are printed rounded outward: an upper end or an "at most" bound rounded up, a
lower end or a "more than" bound rounded down, at the printed precision. `put_upper_bound` and
`put_lower_bound` record such a value by that rule, computed from the extreme, with the exact
extreme beside it. The decimals are those of the recorded value, so a bound printed as 8% has two
and a bound printed as 0.14% has four.

The statistics below are the ones the text reports: medians, geometric means of per-seed ratios,
paired intervals for a geometric-mean ratio, the paired t test, the exact sign test, Holm's
adjustment, and the fitted late-run decay exponent of a stepsize sequence.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable
from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal
from pathlib import Path

import numpy as np
from scipy import stats


def rounded_up(value: float, decimals: int) -> float:
    """``value`` rounded up at ``decimals`` decimals, from its shortest decimal form."""
    step = Decimal(1).scaleb(-decimals)
    return float(Decimal(repr(float(value))).quantize(step, rounding=ROUND_CEILING))


def rounded_down(value: float, decimals: int) -> float:
    """``value`` rounded down at ``decimals`` decimals, from its shortest decimal form."""
    step = Decimal(1).scaleb(-decimals)
    return float(Decimal(repr(float(value))).quantize(step, rounding=ROUND_FLOOR))


class Numbers:
    """Reported values by passage, written to `results/numbers.json`."""

    def __init__(self) -> None:
        self.groups: dict[str, dict] = {}

    def group(self, name: str, *anchors: str) -> dict:
        """Start the group of values that print after one of ``anchors``."""
        if name in self.groups:
            raise KeyError(f"group {name!r} is already recorded")
        if not anchors or not all(isinstance(a, str) and a.strip() for a in anchors):
            raise ValueError(f"group {name!r} needs at least one anchor")
        self.groups[name] = {"at": anchors[0] if len(anchors) == 1 else list(anchors)}
        return self.groups[name]

    def put(self, group: str, key: str, value: float) -> float:
        """Record one value at full precision; refuse a value that is not a finite number."""
        if key in ("at", "in", "_at", "_in"):
            raise KeyError(f"{key!r} is a scope key")
        value = float(value)
        if not math.isfinite(value):
            raise ValueError(f"{group}.{key} is not finite: {value!r}")
        self.groups[group][key] = value
        return value

    def put_upper_bound(self, group: str, key: str, extreme: float, decimals: int) -> float:
        """Record an extreme, and beside it the upper bound printed for it: the extreme rounded up."""
        self.put(group, key, extreme)
        return self.put(group, f"{key}_rounded_up", rounded_up(extreme, decimals))

    def put_lower_bound(self, group: str, key: str, extreme: float, decimals: int) -> float:
        """Record an extreme, and beside it the lower bound printed for it: the extreme rounded down."""
        self.put(group, key, extreme)
        return self.put(group, f"{key}_rounded_down", rounded_down(extreme, decimals))

    def count(self) -> int:
        return sum(len(g) - 1 for g in self.groups.values())

    def write(self, path: Path) -> None:
        path.write_text(json.dumps(self.groups, indent=1) + "\n")
        print(f"{path.name}: {self.count()} values in {len(self.groups)} groups")


def read_rows(path: Path) -> list[dict]:
    """The rows of a per-cell file, one JSON object per line."""
    with open(path) as lines:
        return [json.loads(line) for line in lines if line.strip()]


def read_json(path: Path) -> dict:
    return json.loads(path.read_text())


def median(values: Iterable[float]) -> float:
    return float(np.median(np.asarray(list(values), dtype=float)))


def geometric_mean(values: Iterable[float]) -> float:
    return math.exp(float(np.mean(np.log(np.asarray(list(values), dtype=float)))))


def paired(first: dict, second: dict) -> np.ndarray:
    """Per-seed ratios ``first[seed] / second[seed]`` over the seeds the two share exactly."""
    if first.keys() != second.keys():
        raise ValueError("the two arms do not hold the same seeds")
    return np.array([first[seed] / second[seed] for seed in sorted(first)], dtype=float)


def mean_ratio_interval(ratios: np.ndarray, level: float) -> tuple[float, float, float]:
    """Geometric mean of paired ratios with its t interval at ``level``, both on the ratio scale."""
    logs = np.log(ratios)
    n = logs.size
    centre = float(logs.mean())
    half = float(stats.t.ppf(0.5 + level / 2, n - 1)) * float(logs.std(ddof=1)) / math.sqrt(n)
    return math.exp(centre), math.exp(centre - half), math.exp(centre + half)


def paired_t_pvalue(ratios: np.ndarray) -> float:
    """Two-sided paired t test on the logarithm of the per-seed ratio."""
    return float(stats.ttest_1samp(np.log(ratios), 0.0).pvalue)


def sign_test_pvalue(ratios: np.ndarray) -> float:
    """Exact two-sided sign test of the per-seed ratios against one."""
    below = int(np.sum(ratios < 1.0))
    return float(stats.binomtest(below, int(np.sum(ratios != 1.0)), 0.5).pvalue)


def holm(pvalues: list[float]) -> list[float]:
    """Holm's step-down adjusted p-values, in the order given."""
    order = np.argsort(pvalues)
    adjusted = [0.0] * len(pvalues)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, (len(pvalues) - rank) * pvalues[index])
        adjusted[index] = min(1.0, running)
    return adjusted


def late_slope(t: np.ndarray, eta: np.ndarray, t_min: float = 2000.0) -> float:
    """Fitted late-run decay exponent: the slope of log(eta) against log(t) for t >= t_min."""
    late = np.asarray(t, dtype=float) >= t_min
    return float(np.polyfit(np.log(np.asarray(t, float)[late]), np.log(np.asarray(eta, float)[late]), 1)[0])
