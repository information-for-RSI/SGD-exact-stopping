"""The bets of evidence_stop_limit.py against bets from every row of the pool, on the same runs and points.

evidence_stop_limit.py takes its log-optimal bets from four moments of the excess, with the covariance on a grid of about 70 steps
and the third and fourth moments from 60,000 rows, and from a sample of 20,000 rows where the bet is large. Here every bet is
also computed from all rows at its own step, by Newton's method from that start. Both sets of bets then give the likelihood
ratios of the drawn gradients at the first points of every group, and the first step at which their mean over the points beyond
the tolerance falls below each threshold. With these few points the first steps are not those of evidence_stop_limit.py; the
two columns of this program are compared with each other.

    python evidence_limit_check.py --seeds 8200-8207 --gradients 240000 --workers 8 --allow-download --out out.json
"""

from __future__ import annotations

import os

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"

import argparse
import json
import math
import multiprocessing
import tempfile
import time
from pathlib import Path

import numpy as np

import evidence_stop_limit as L  # noqa: E402

I, F, MU, ALPHA = L.I, L.F, L.MU, L.ALPHA
CHUNK = 16_384


def bets_of_all_rows(pool: L.HingePool, q: np.ndarray, X: np.ndarray, l: np.ndarray, passes: int) -> tuple[np.ndarray, float]:
    """The log-optimal bets over all rows, by Newton's method from ``l``, and the size of its last step relative to the bet."""
    dq = q - X
    r2 = np.einsum("ij,ij->i", dq, dq)
    const = MU * (r2 - dq @ q)
    top = (1.0 - 1e-9) / np.maximum(pool.G * np.sqrt(r2) - MU * r2, 1e-300)
    last = np.inf
    for _ in range(passes):
        first, second, idle = np.zeros(len(X)), np.zeros(len(X)), 0
        for a in range(0, pool.n, CHUNK):
            part = np.asarray(pool.A[a:a + CHUNK])
            rows = part[(part @ q) <= 1.0]
            idle += len(part) - len(rows)
            delta = rows @ dq.T + const
            z = delta / (1.0 + l * delta)
            first += z.sum(axis=0)
            second += np.einsum("ij,ij->j", z, z)
        z = const / (1.0 + l * const)
        new = np.minimum(np.maximum(l + (first + idle * z) / (second + idle * z * z), 0.0), top)
        last = float(np.max(np.abs(new - l) / np.maximum(new, 1e-12 * top)))
        l = new
    return l, last


def one_job(job: tuple) -> dict:
    folder, b, seed, eps, gradients, per_group, points, smoke = job
    clock = time.time()
    pool = L.HingePool(np.load(Path(folder) / "rows.npy", mmap_mode="r"), MU, np.load(Path(folder) / "xstar.npy"), "covertype")
    # the draws of evidence_stop_limit.one_job, in its order, so that the run and the points are the same
    rng = np.random.default_rng([2680, seed, b])
    T = int(math.ceil(gradients / b))
    q, idx = L.path(pool, b, T, seed)
    means = I.mean_gradients(pool, q[:-1])
    longest = int(math.ceil((350_000.0 if not smoke else gradients) / b))
    at = np.unique(np.concatenate([np.geomspace(1, longest, 40), np.linspace(1, longest, 30)]).astype(int)) - 1
    at = at[at < T]
    cell = np.searchsorted((at[1:] + at[:-1]) / 2.0, np.arange(T))
    base = I.covariance(pool, pool.xstar)
    sample = np.array(pool.A[np.sort(rng.choice(pool.n, min(60_000, pool.n), replace=False))])
    X, _, _ = L.candidates(base, pool.xstar, eps, per_group, rng)
    X = X[(np.arange(len(X)) % per_group) < points]
    logs = {"moments": np.zeros(len(X)), "all_rows": np.zeros(len(X))}
    first = {name: {f"{c}alpha": 0 for c in L.MULTIPLES} for name in logs}
    held, cov, M3, M4, spread, last_step, evidence = -1, None, None, None, [], 0.0, np.zeros(len(X))
    for s in range(T):
        if cell[s] != held:
            held = cell[s]
            cov = I.covariance(pool, q[at[held]])
            M3, M4 = L.higher_moments(pool, q[at[held]], X, sample)
        dq = q[s] - X
        r2 = np.einsum("ij,ij->i", dq, dq)
        m = MU * r2 - dq @ means[s]
        M2 = np.einsum("ij,ij->i", dq @ cov, dq) + m * m
        l, gain, _ = L.bets(pool, q[s], X, m, r2, M2, M3, M4, sample[::3])
        exact, step = bets_of_all_rows(pool, q[s], X, l, 6 if s < 20 else 2)
        last_step = max(last_step, step if s >= 20 else 0.0)
        evidence += b * gain
        big = exact * np.maximum(pool.G * np.sqrt(r2) - MU * r2, 1e-300) > 1e-6
        if big.any():
            spread.append(float(np.average(np.abs(l[big] / exact[big] - 1.0), weights=gain[big] + 1e-300)))
        rows = pool.A[idx[s]]
        active = (rows @ q[s]) <= 1.0
        const = MU * (r2 - dq @ q[s])
        delta = rows[active] @ dq.T + const
        far = np.linalg.norm(X - q[s + 1], axis=1) > eps
        for name, bet in (("moments", l), ("all_rows", exact)):
            logs[name] -= np.log1p(bet * delta).sum(axis=0) + (b - int(active.sum())) * np.log1p(bet * const)
            W = float((np.exp(logs[name]) * far).mean())
            for c in L.MULTIPLES:
                if not first[name][f"{c}alpha"] and W < c * ALPHA:
                    first[name][f"{c}alpha"] = (s + 1) * b
    apart = logs["moments"] - logs["all_rows"]
    out = dict(b=b, seed=seed, eps=eps, T=T, points=len(X), first=first, mean_evidence=float(evidence.mean()),
               log_ratio_difference=dict(mean=float(apart.mean()), sd=float(apart.std()), largest=float(np.abs(apart).max())),
               relative_bet_error=dict(mean=float(np.mean(spread)), largest=float(np.max(spread))) if spread else None, last_newton_step=last_step)
    print(f"seed {seed}: {time.time() - clock:.0f} s, {json.dumps(out)}", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seeds", default="8200-8207")
    ap.add_argument("--b", type=int, default=256)
    ap.add_argument("--eps", type=float, default=0.1)
    ap.add_argument("--gradients", type=float, default=240_000)
    ap.add_argument("--points", type=int, default=6, help="points of each of the 16 groups")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--allow-download", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "evidence_limit_check.json")
    args = ap.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        if args.smoke:
            rows = I.smoke_rows()
            np.save(Path(tmp) / "rows.npy", rows)
            np.save(Path(tmp) / "xstar.npy", I.covertype_decomposition.solve_hinge_xstar(rows, MU, "smoke")[0])
            one_job((tmp, 64, 1, 0.3, 6400.0, 150, 4, True))
            return
        source = F.prepare(Path(tmp), args.allow_download)
        lo, hi = (args.seeds.split("-") + [args.seeds])[:2]
        jobs = [(tmp, args.b, seed, args.eps, args.gradients, 150, args.points, False) for seed in range(int(lo), int(hi) + 1)]
        done = []
        with multiprocessing.get_context("spawn").Pool(args.workers) as workers:
            for res in workers.imap_unordered(one_job, jobs):
                done.append(res)
                args.out.parent.mkdir(parents=True, exist_ok=True)
                args.out.write_text(json.dumps(dict(source=source, alpha=ALPHA, mu=MU, runs=done), indent=1) + "\n")


if __name__ == "__main__":
    main()
