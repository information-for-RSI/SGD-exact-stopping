"""How early each certificate stops momentum and Muon: the stopping step at every tolerance.

A certificate that holds at every step at once gives a stopping rule: stop at the first step t at which its value is at
most the tolerance, and with probability at least 1 - alpha the average gradient norm is then at most the tolerance.
This program evaluates, on one run and at every step,

    truth      the average true gradient norm,
    published  the certificate of arXiv:2612.39558 (momentum_certificates.py),
    ball       the ball certificate,
    five       the smallest of the five ball bounds of momentum_boundaries.py,

and, on a grid of steps about 10% apart, the upper end of the exact momentum certificate (momentum_exact_certificate.py).
That upper end holds for any multipliers, and the search for them starts from those of the grid step before. The rule
"exact" stops at the first step at which the smallest of the published certificate, the ball certificate and, on the
grid, the upper end is at most the tolerance: the three hold on one event.

For every tolerance the row holds the first step of each rule (0 where it does not stop within the run) and the value of
the other certificates at the step where the published rule stops.

The runs are those of momentum_certificates.py: the same starting points and the same minibatches, seed by seed.

    python momentum_stopping.py --arm p1_b512 --out results/momentum_stopping_p1_b512.json
"""

from __future__ import annotations

import os

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import argparse
import json
import multiprocessing
import sys
import time
from pathlib import Path

import numpy as np
from scipy.linalg import solveh_banded

sys.path.insert(0, str(Path(__file__).resolve().parent))
from momentum_boundaries import every_step, split  # noqa: E402
from momentum_certificates import ALGS, ARMS, Rows, Synthetic, load_covertype, record_times, standin_rows  # noqa: E402
from momentum_exact_certificate import row_norms, trace  # noqa: E402

ALPHA = 0.05
PER_DECADE = 40
TOLERANCES = np.unique(np.round(np.concatenate([10.0 ** (np.arange(-2 * PER_DECADE, PER_DECADE + 1) / PER_DECADE),
                                                [v * s for s in (0.01, 0.1, 1.0) for v in (1, 1.5, 2, 3, 5, 7)]]), 12))[::-1]
RULES = ("truth", "published", "ball", "five")


def at_every_step(tr: dict) -> dict:
    """The truth and the four certificates that running sums give, at every step."""
    T = len(tr["g"])
    t = np.arange(1, T + 1)
    L, Delta, m, a = tr["L"], tr["Delta"], tr["margin"], tr["a"]
    O = -2 * L * tr["MD"] + 2 * L**2 * tr["D2"]
    B = 2 * L * Delta + m + np.cumsum((a**2 + 2 * (1 - a) ** 2) * tr["h2"] + O)
    C = (4 / a[0] - 2) * L * Delta + 2 * m + np.cumsum(2 * a * tr["h2"] + 4 / a**2 * tr["ell2"] + O)
    published = np.cumsum(row_norms(tr["r"])) / t + np.sqrt(np.maximum(np.minimum(B, C), 0.0) / t)
    ball = (np.cumsum(row_norms(tr["c"])) + np.sqrt(t * (4 / 9 * np.cumsum(tr["h2"]) + 2 / 3 * m))) / t
    before, h = split(tr)
    steps = every_step(tr["g"], before, h, m / (4 * np.log(1 / ALPHA)))
    return dict(truth=np.cumsum(row_norms(tr["g"])) / t, published=published, ball=ball, five=steps["bounds"].min(axis=0))


def evaluation_steps(T: int, ratio: float, start: int = 10) -> list[int]:
    steps = [start]
    while steps[-1] < T:
        steps.append(min(T, max(steps[-1] + 1, int(round(steps[-1] * ratio)))))
    return steps


def refine(tr: dict, sums: dict, t: int, mu: np.ndarray, kappa: float, omega: float, x: np.ndarray | None, iters: int) -> tuple:
    """Refine the multipliers of the upper end at time t. Returns the smallest upper end found, the multipliers that gave
    it, and the last approximate maximizer. The bound is that of momentum_exact_certificate.upper."""
    L, Delta, m = tr["L"], tr["Delta"], tr["margin"]
    c, etaD = tr["c"][:t], tr["etaD"][:t]
    ell2 = np.maximum(tr["ell2"][:t], 1e-300)
    right_b = Delta + 0.5 * L * sums["D2"][t - 1]
    fixed = 2 / 3 * sums["h2"][t - 1] + m - 1.5 * sums["cc"][t - 1]
    p = c.shape[1]
    best = (np.inf, None)
    for it in range(iters):
        mu[0] = 0.0
        diag = 1.5 + mu + np.append(mu[1:], 0.0)
        diag[0] += omega
        band = np.vstack([np.append(0.0, -mu[1:]), diag])
        b = 1.5 * c - 0.5 * kappa * etaD
        if x is None:
            x = solveh_banded(band, b, check_finite=False)
        unit = x / np.maximum(row_norms(x), 1e-300)[:, None]
        sol = solveh_banded(band, np.column_stack([b, np.ones(t), unit]), check_finite=False)
        center, one, Hinv = sol[:, :p], float(sol[:, p].sum()), sol[:, p + 1:]
        r2 = max(fixed + kappa * right_b + float((mu * tr["ell2"][:t]).sum()) + 2 * omega * L * Delta
                 + float(np.einsum("ij,ij->", b, center)), 0.0)
        value = (float(row_norms(center).sum()) + np.sqrt(r2 * one)) / t
        if value < best[0]:
            best = (value, (mu.copy(), kappa, omega))
        x = center + np.sqrt(r2 / max(float(np.einsum("ij,ij->", unit, Hinv)), 1e-300)) * Hinv
        power = 0.3 if it < iters // 2 else 0.15
        step = x[1:] - x[:-1]
        active = np.ones(t)
        active[1:] = np.einsum("ij,ij->i", step, step) / ell2[1:]
        mu = np.clip(mu * np.clip(active, 1e-3, 1e3) ** power, 1e-12, 1e15)
        used = float(np.einsum("ij,ij->", x, etaD)) / right_b
        kappa = float(np.clip(kappa * np.clip(used, 1e-3, 1e3) ** power, 1e-9 * L, 1e6 * L))
        omega = float(np.clip(omega * np.clip((x[0] ** 2).sum() / (2 * L * Delta), 1e-3, 1e3) ** power, 1e-9, 1e9))
    return best[0], best[1], x


def exact_on_grid(tr: dict, ratio: float, iters: int, first_iters: int) -> tuple[np.ndarray, np.ndarray]:
    """The upper end of the exact momentum certificate at the evaluation steps."""
    T, L = len(tr["g"]), tr["L"]
    ell2 = np.maximum(tr["ell2"], 1e-300)
    sums = {key: np.cumsum(v) for key, v in (("h2", tr["h2"]), ("D2", tr["D2"]), ("cc", np.einsum("ij,ij->i", tr["c"], tr["c"])))}
    grid = evaluation_steps(T, ratio)
    values = []
    mu, kappa, omega, x = None, L, 0.1, None
    for i, t in enumerate(grid):
        if mu is None:
            mu = 0.3 * (tr["h2"][:t].mean() / ell2[:t]) ** (2 / 3)
        else:
            old = len(mu)
            tail = np.median(mu[-max(1, old // 20):] * ell2[old - max(1, old // 20):old] ** (2 / 3))
            mu = np.append(mu, tail / ell2[old:t] ** (2 / 3))
            x = np.vstack([x, tr["c"][old:t]])
        value, (mu, kappa, omega), x = refine(tr, sums, t, mu, kappa, omega, x, first_iters if i < 5 else iters)
        values.append(value)
    return np.array(grid), np.array(values)


def first_steps(bound: np.ndarray, steps: np.ndarray) -> np.ndarray:
    """For every tolerance, the first of the steps at which the bound is at most the tolerance (0: none)."""
    low = np.minimum.accumulate(bound)
    where = np.searchsorted(-low, -TOLERANCES, side="left")
    return np.where(where < len(low), np.append(steps, 0)[np.minimum(where, len(low))], 0)


def one_run(job: tuple) -> dict:
    arm, alg, seed, T, pool, ratio, iters, first_iters = job
    name, b = ARMS[arm]
    start = time.time()
    problem = Synthetic([seed], b) if name == "synthetic" else Rows(standin_rows() if pool == "standin" else load_covertype(), [seed], b)
    tr = trace(problem, alg, T, alpha=ALPHA)
    del problem
    replay = time.time() - start
    steps = np.arange(1, T + 1)
    every = at_every_step(tr)
    grid, upper = exact_on_grid(tr, ratio, iters, first_iters)
    every["exact"] = np.minimum(every["published"], every["ball"])
    every["exact"][grid - 1] = np.minimum(every["exact"][grid - 1], upper)
    first = {rule: first_steps(every[rule], steps) for rule in (*RULES, "exact")}
    stop = first["published"]
    here = np.where(stop > 0, stop, 1) - 1
    near = np.maximum(np.searchsorted(grid, stop, side="right") - 1, 0)  # the last evaluation step up to the published stop
    at_stop = {rule: np.where(stop > 0, every[rule][here], np.nan) for rule in RULES}
    at_stop["exact"] = np.where(stop >= grid[0], upper[near], np.nan)
    at = record_times(T) - 1
    print(f"{arm} {alg} seed {seed}: replay {replay:.0f} s, all {time.time() - start:.0f} s; at 0.1: " + ", ".join(
        f"{rule} {int(v[np.argmin(np.abs(TOLERANCES - 0.1))])}" for rule, v in first.items()), flush=True)
    clean = lambda v: [None if not np.isfinite(z) else float(f"{z:.6g}") for z in v]  # noqa: E731
    return dict(arm=arm, algorithm=alg, seed=seed, first={k: v.tolist() for k, v in first.items()},
                at_published_stop={k: clean(v) for k, v in at_stop.items()},
                t=(at + 1).tolist(), values={k: every[k][at].tolist() for k in RULES},
                exact_t=grid.tolist(), exact_upper=upper.tolist(),
                above_truth_every_step=bool(all((every[k] >= every["truth"]).all() for k in (*RULES[1:], "exact"))),
                upper_below_both=bool((upper <= np.minimum(every["published"], every["ball"])[grid - 1] * (1 + 1e-9)).all()),
                seconds=round(time.time() - start, 1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--arm", choices=sorted(ARMS), required=True)
    ap.add_argument("--T", type=int, default=100_000)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--ratio", type=float, default=1.1, help="ratio of consecutive evaluation steps of the exact certificate")
    ap.add_argument("--iters", type=int, default=5, help="updates of the multipliers at an evaluation")
    ap.add_argument("--first-iters", type=int, default=30, help="updates at each of the first five evaluations")
    ap.add_argument("--algorithms", nargs="+", choices=ALGS, default=list(ALGS))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--pool", choices=("covertype", "standin"), default="covertype")
    ap.add_argument("--allow-download", action="store_true", help="let scikit-learn fetch forest cover")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if ARMS[args.arm][0] == "covertype" and args.pool == "covertype" and args.allow_download:
        load_covertype(allow_download=True)  # once, before the workers read the cache
    jobs = [(args.arm, alg, seed, args.T, args.pool, args.ratio, args.iters, args.first_iters)
            for seed in range(args.seeds) for alg in args.algorithms]
    start = time.time()
    if args.workers <= 1:
        runs = [one_run(job) for job in jobs]
    else:
        with multiprocessing.get_context("spawn").Pool(args.workers) as workers:
            runs = list(workers.imap_unordered(one_run, jobs))
    save(args.out, args.arm, args.T, args.seeds, runs, len(jobs), time.time() - start, args.ratio, args.iters)
    print(f"wrote {args.out}: {len(runs)} of {len(jobs)} runs, {time.time() - start:.0f} s")


def save(path: Path, arm: str, T: int, seeds: int, runs: list[dict], planned: int, wall: float, ratio: float, iters: int) -> None:
    meta = dict(arm=arm, T=T, seeds=seeds, alpha=ALPHA, ratio=ratio, iters=iters, finished=len(runs), planned=planned,
                wall_s=round(wall, 1), numpy=np.__version__)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(meta=meta, tolerances=TOLERANCES.tolist(),
                                    runs=sorted(runs, key=lambda r: (r["algorithm"], r["seed"]))), separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
