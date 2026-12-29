"""Reading the stored rows and printing numbers for the paper's results tables.

Every printed number goes through a formatter here. A table cell is therefore a
value at the printed precision and never a typed string.
"""

import json
import math
from collections.abc import Iterable
from pathlib import Path

import numpy as np


def read_rows(path: Path) -> list[dict]:
    """The rows of a per-cell file, one JSON object per line."""
    with open(path) as lines:
        return [json.loads(line) for line in lines if line.strip()]


def read_summary(path: Path) -> dict:
    """A stored summary, one JSON object."""
    return json.loads(path.read_text())


def row_at(run: dict, t: int) -> dict:
    """A run's stored row at checkpoint ``t``."""
    return next(row for row in run["trajectory"] if row["t"] == t)


def median(values: Iterable[float]) -> float:
    return float(np.median(list(values)))


def geometric_mean(values: Iterable[float]) -> float:
    return math.exp(float(np.mean(np.log(list(values)))))


def _rounded(value: float, digits: int) -> tuple[str, int]:
    """The mantissa and the exponent of ``value`` at ``digits`` significant figures."""
    mantissa, exponent = format(value, f".{digits - 1}e").split("e")
    return mantissa, int(exponent)


def fixed(value: float, decimals: int) -> str:
    """A value at a fixed number of decimals: ``$0.50$``."""
    return f"${value:.{decimals}f}$"


def percent(value: float, decimals: int) -> str:
    r"""A percentage at a fixed number of decimals: ``$1.5\%$``."""
    return rf"${value:.{decimals}f}\%$"


def scientific(value: float, digits: int) -> str:
    r"""A value in scientific form at significant figures: ``$1.23\times10^{-3}$``."""
    mantissa, exponent = _rounded(value, digits)
    return rf"${mantissa}\times10^{{{exponent}}}$"


def significant(value: float, digits: int) -> str:
    """A value at significant figures in plain decimals: ``$0.250$``, ``$12$``.

    A value with more integer digits than ``digits`` takes the scientific form.
    """
    _, exponent = _rounded(value, digits)
    if exponent >= digits:
        return scientific(value, digits)
    return fixed(value, digits - 1 - exponent)


def reported(value: float) -> str:
    """Three significant figures, in scientific form outside [0.01, 1000)."""
    _, exponent = _rounded(value, 3)
    return significant(value, 3) if exponent >= -2 else scientific(value, 3)


def power_of_ten(value: int) -> str:
    """A column heading for an exact power of ten: ``$10^{3}$``."""
    exponent = round(math.log10(value))
    if 10**exponent != value:
        raise ValueError(f"{value!r} is not a power of ten")
    return f"$10^{{{exponent}}}$"


def row(*cells: str) -> str:
    """One line of a tabular."""
    return " & ".join(cells) + r" \\"


def tabular(columns: str, header: list[str], body: list[str]) -> str:
    """A booktabs tabular, the fragment the paper inputs. The caption stays in the paper."""
    lines = [
        rf"\begin{{tabular}}{{{columns}}}",
        r"\toprule",
        *header,
        r"\midrule",
        *body,
        r"\bottomrule",
        r"\end{tabular}",
    ]
    return "\n".join(lines) + "\n"
