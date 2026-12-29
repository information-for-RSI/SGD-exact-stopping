"""Compare a paper folder's regenerated numbers and tables with the committed ones.

Run it from a paper folder after the folder's notebooks have rewritten their outputs:

    python ../../.github/check_outputs.py

Each ``results/numbers*.json`` must keep the committed keys, and each number must agree
with the committed value to a relative tolerance (``--rtol``, default 1e-5) or to an absolute
one (``--atol``, default 1e-12), whichever is looser. Each table in ``tables/`` must match the
committed text, line endings aside. A committed numbers file or table that is missing is a
difference, and so is one that is written but not committed. Figures are not compared: a
figure's bytes can differ between systems while its numbers agree.

The committed files are listed with ``git ls-tree HEAD`` and read with ``git show HEAD:./<path>``.
To compare with an unmodified copy of the folder instead, pass ``--reference <folder>``. Exit 0
when everything agrees, 1 otherwise.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path


def committed(path: Path, reference: Path | None) -> bytes:
    """The committed bytes of ``path``, a path relative to the paper folder."""
    if reference is not None:
        return (reference / path).read_bytes()
    result = subprocess.run(["git", "show", f"HEAD:./{path.as_posix()}"], capture_output=True, check=True)
    return result.stdout


def committed_outputs(reference: Path | None) -> list[Path]:
    """The committed numbers files and tables, as paths relative to the paper folder."""
    if reference is not None:
        found = [*reference.glob("results/numbers*.json"), *reference.glob("tables/*.tex")]
        return sorted(path.relative_to(reference) for path in found)
    command = ["git", "ls-tree", "-z", "--name-only", "HEAD", "results/", "tables/"]
    names = subprocess.run(command, capture_output=True, check=True).stdout.decode("utf-8").split("\0")
    paths = [Path(name) for name in names if name]
    return sorted(path for path in paths if path.match("results/numbers*.json") or path.match("tables/*.tex"))


def compare(old, new, where: str, rtol: float, atol: float, problems: list[str]) -> float:
    """Walk two JSON values together. Return the largest relative difference between their numbers.

    A difference within the absolute tolerance counts as none.
    """
    if isinstance(old, dict) and isinstance(new, dict):
        if old.keys() != new.keys():
            problems.append(f"{where}: keys differ: {sorted(old.keys() ^ new.keys())[:5]}")
            return 0.0
        return max((compare(old[k], new[k], f"{where}/{k}", rtol, atol, problems) for k in old), default=0.0)
    if isinstance(old, list) and isinstance(new, list):
        if len(old) != len(new):
            problems.append(f"{where}: {len(old)} items committed, {len(new)} written")
            return 0.0
        pairs = enumerate(zip(old, new))
        return max((compare(a, b, f"{where}[{i}]", rtol, atol, problems) for i, (a, b) in pairs), default=0.0)
    if is_number(old) and is_number(new):
        if old == new or abs(old - new) <= atol or (math.isnan(old) and math.isnan(new)):
            return 0.0
        gap = abs(old - new) / max(abs(old), abs(new))
        if not math.isclose(old, new, rel_tol=rtol, abs_tol=atol):
            problems.append(f"{where}: committed {old!r}, written {new!r}")
        return gap if math.isfinite(gap) else 0.0
    if old != new:
        problems.append(f"{where}: committed {old!r}, written {new!r}")
    return 0.0


def is_number(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare regenerated numbers and tables with the committed ones.")
    parser.add_argument("--rtol", type=float, default=1e-5, help="relative tolerance for numbers (default 1e-5)")
    parser.add_argument("--atol", type=float, default=1e-12, help="absolute tolerance for numbers near zero")
    parser.add_argument("--reference", type=Path, help="an unmodified copy of the folder to compare with")
    args = parser.parse_args()

    numbers = sorted(Path("results").glob("numbers*.json"))
    tables = sorted(Path("tables").glob("*.tex"))
    if not numbers and not tables:
        print("No results/numbers*.json or tables/*.tex here. Run this from a paper folder.")
        return 1

    expected = committed_outputs(args.reference)
    missing = [f"{path.as_posix()}: committed, but missing here" for path in expected if not path.is_file()]
    new_files = [path for path in [*numbers, *tables] if path not in expected]
    problems = [f"{path.as_posix()}: written, but not committed" for path in new_files]
    numbers = [path for path in numbers if path in expected]
    tables = [path for path in tables if path in expected]
    largest = 0.0
    for path in numbers:
        old = json.loads(committed(path, args.reference))
        new = json.loads(path.read_text(encoding="utf-8"))
        largest = max(largest, compare(old, new, path.as_posix(), args.rtol, args.atol, problems))
    for path in tables:
        if committed(path, args.reference).replace(b"\r\n", b"\n") != path.read_bytes().replace(b"\r\n", b"\n"):
            problems.append(f"{path.as_posix()}: the written table differs from the committed one")

    for line in [*problems, *missing][:50]:  # the values that differ first, then the files that are missing
        print(line)
    if problems or missing:
        print(f"{len(problems)} difference(s) from the committed files; {len(missing)} committed file(s) missing here.")
        return 1
    print(
        f"{len(numbers)} numbers files and {len(tables)} tables agree with the committed ones; "
        f"largest relative difference between numbers {largest:.1e}."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
