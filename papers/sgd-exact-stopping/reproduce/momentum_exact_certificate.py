"""The exact certificate for momentum and Muon: a two-sided bracket, computed run by run.

The certificate of momentum_certificates.py is derived from four facts about the sequence of true gradients
g_1, ..., g_t of the run, with everything else observed:

    (a) the noise event, a ball at every n <= t:   sum_{s<=n} |g_s - c_s|^2 <= (4/9) sum_{s<=n} |h_s|^2 + (8/3) sigma^2 log(1/alpha)
    (b) descent, at every n <= t:                  sum_{s<=n} eta_s <g_s, D_s> <= Delta + (L/2) sum_{s<=n} eta_s^2 |D_s|^2
    (c) smoothness between neighbours:             |g_s - g_{s-1}| <= L |W_s - W_{s-1}|
    (d) smoothness at the start:                   |g_1|^2 <= 2 L Delta

The exact certificate is the largest average norm (1/t) sum |x_s| over all sequences x that satisfy (a)-(d). It is
bracketed here from both sides.

Upper end. Nonnegative multipliers (1 for (a) at n = t, kappa for (b) at n = t, mu_s for (c), omega for (d)) confine x to an
ellipsoid with tridiagonal matrix H, center H^{-1} b and squared radius r2, so that
sum |x_s| <= sum |center_s| + sqrt(r2 * 1'H^{-1}1). Every choice of multipliers gives a valid upper end.
Lower end. The point of the ellipsoid that maximizes the norm sum is moved along the segment towards the sequence of
true gradients until all of (a)-(d) hold at every n <= t. Every such point gives a valid lower end.

The runs are those of momentum_certificates.py: the same starting points and the same minibatches, seed by seed.

    python momentum_exact_certificate.py --arm p1_b512 --out results/momentum_exact_p1_b512.json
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
from collections.abc import Callable
from pathlib import Path

import numpy as np
from scipy.linalg import solveh_banded

sys.path.insert(0, str(Path(__file__).resolve().parent))
from momentum_certificates import (ALGS, ARMS, RADIUS, Rows, Synthetic, directions, dot, load_covertype,  # noqa: E402
                                   momentum_weight, standin_rows, stepsize)

CHECKPOINTS = (1_000, 10_000, 100_000)


def trace(problem: Synthetic | Rows, alg: str, T: int, alpha: float = 0.05, block: int = 128) -> dict:
    """One run of one algorithm on one seed, with every per-step vector that the premises (a)-(d) read."""
    Sigma = problem.Sigma[0]
    L = 2 * RADIUS**2 + max(RADIUS**2, problem.lambda1)
    sig2 = problem.B**2 * RADIUS**2 / problem.b
    W = problem.W1[0]
    p, k = W.shape

    def objective(W: np.ndarray) -> float:
        E = W @ W.T - Sigma
        return float((E * E).sum() / 4)

    f1 = objective(W)
    c, etaD, g, r = (np.zeros((T, p * k)) for _ in range(4))
    h2, ell2, D2, MD, a_ = (np.zeros(T) for _ in range(5))
    M, W_prev = np.zeros_like(W), W
    for t in range(1, T + 1):
        j = (t - 1) % block
        if j == 0:
            problem.draw(min(block, T - t + 1))
        a, eta = momentum_weight(t), stepsize(alg, t)
        WWtW = W @ (W.T @ W)
        G = WWtW - problem.batch_times(j, W[None])[0]
        h = G - M
        i = t - 1
        g[i] = (WWtW - Sigma @ W).ravel()
        c[i] = ((M + 2 * G) / 3).ravel()
        M = M + a * h
        D = directions((alg,), M[None, None])[0][0, 0]
        etaD[i] = (eta * D).ravel()
        r[i] = (M - L * eta * D).ravel()
        h2[i], ell2[i] = dot(h, h), L**2 * dot(W - W_prev, W - W_prev)
        D2[i], MD[i], a_[i] = eta**2 * dot(D, D), eta * dot(M, D), a
        W_prev, W = W, W - eta * D
    return dict(L=L, Delta=f1 - problem.fstar, margin=4 * sig2 * np.log(1 / alpha), c=c, etaD=etaD, g=g, r=r, h2=h2,
                ell2=ell2, D2=D2, MD=MD, a=a_)


def row_norms(X: np.ndarray) -> np.ndarray:
    return np.sqrt(np.einsum("ij,ij->i", X, X))


def published(tr: dict, t: int) -> dict:
    """The published certificate at time t and the truth."""
    L, Delta, m, a = tr["L"], tr["Delta"], tr["margin"], tr["a"][:t]
    O = -2 * L * tr["MD"][:t] + 2 * L**2 * tr["D2"][:t]
    B = 2 * L * Delta + m + float((((a**2 + 2 * (1 - a) ** 2)) * tr["h2"][:t] + O).sum())
    C = (4 / tr["a"][0] - 2) * L * Delta + 2 * m + float((2 * a * tr["h2"][:t] + 4 / a**2 * tr["ell2"][:t] + O).sum())
    S = float(row_norms(tr["r"][:t]).sum()) / t
    ball = (float(row_norms(tr["c"][:t]).sum()) + np.sqrt(t * (4 / 9 * tr["h2"][:t].sum() + 2 / 3 * m))) / t
    return dict(A=float(row_norms(tr["g"][:t]).sum()) / t, U=S + np.sqrt(max(min(B, C), 0) / t),
                U_B=S + np.sqrt(max(B, 0) / t), U_C=S + np.sqrt(max(C, 0) / t), ball=float(ball))


def upper(tr: dict, t: int, mu: np.ndarray, kappa: float, omega: float, steps: int = 3) -> tuple[float, np.ndarray]:
    """The multiplier bound on the average norm, and (approximately) the point of its ellipsoid with the largest norm sum."""
    L, Delta, m, c, etaD = tr["L"], tr["Delta"], tr["margin"], tr["c"][:t], tr["etaD"][:t]
    mu = mu.copy()
    mu[0] = 0.0
    diag = 1.5 + mu + np.append(mu[1:], 0.0)
    diag[0] += omega
    band = np.vstack([np.append(0.0, -mu[1:]), diag])
    b = 1.5 * c - 0.5 * kappa * etaD
    sol = solveh_banded(band, np.column_stack([b, np.ones(t)]), check_finite=False)
    center, one = sol[:, :-1], float(sol[:, -1].sum())
    r2 = (2 / 3 * tr["h2"][:t].sum() + m + kappa * (Delta + 0.5 * L * tr["D2"][:t].sum()) + float((mu * tr["ell2"][:t]).sum())
          + 2 * omega * L * Delta - 1.5 * float((c * c).sum()) + float((b * center).sum()))
    r2 = max(r2, 0.0)
    value = (float(row_norms(center).sum()) + np.sqrt(r2 * one)) / t
    x = center
    for _ in range(steps):
        unit = x / np.maximum(row_norms(x), 1e-300)[:, None]
        Hinv = solveh_banded(band, unit, check_finite=False)
        x = center + np.sqrt(r2 / max(float((unit * Hinv).sum()), 1e-300)) * Hinv
    return value, x


def feasible(tr: dict, t: int, x: np.ndarray) -> bool:
    """Whether x satisfies (a)-(d) at every n <= t (to a relative rounding of 1e-9)."""
    slack = 1 + 1e-9
    diff = x - tr["c"][:t]
    if not np.all(1.5 * np.cumsum(np.einsum("ij,ij->i", diff, diff)) <= slack * (2 / 3 * np.cumsum(tr["h2"][:t]) + tr["margin"])):
        return False
    right = tr["Delta"] + 0.5 * tr["L"] * np.cumsum(tr["D2"][:t])
    if not np.all(np.cumsum(np.einsum("ij,ij->i", x, tr["etaD"][:t])) <= slack * right):
        return False
    step = x[1:] - x[:-1]
    if not np.all(np.einsum("ij,ij->i", step, step) <= slack * tr["ell2"][1:t] + 1e-18):
        return False
    return bool((x[0] ** 2).sum() <= slack * 2 * tr["L"] * tr["Delta"])


def lower(tr: dict, t: int, x: np.ndarray, halvings: int = 30) -> float:
    """The largest feasible average norm on the segment from the true gradients to x (0 if the event failed)."""
    g = tr["g"][:t]
    if not feasible(tr, t, g):
        return 0.0
    lo, hi = 0.0, 1.0
    if feasible(tr, t, x):
        lo = 1.0
    else:
        for _ in range(halvings):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if feasible(tr, t, g + mid * (x - g)) else (lo, mid)
    return float(row_norms(g + lo * (x - g)).sum()) / t


def bracket(tr: dict, t: int, iters: int = 60, lower_end: Callable = lower) -> dict:
    """Refine the multipliers by the activity of each constraint at the current maximizer; keep the best of both ends."""
    L, Delta = tr["L"], tr["Delta"]
    ell2 = np.maximum(tr["ell2"][:t], 1e-300)
    scale = tr["h2"][:t].mean()
    right_b = Delta + 0.5 * L * tr["D2"][:t].sum()
    starts = [(m * (scale / ell2) ** (2 / 3), kap * L, 0.0) for m in (0.03, 0.1, 0.3, 1.0, 3.0) for kap in (0.0, 1.0)]
    starts += [(m / tr["a"][:t] ** 2, kap * L, 0.0) for m in (0.01, 0.1, 2.0) for kap in (0.0, 1.0)]
    best = (np.inf, None)
    for start in starts:
        value, _ = upper(tr, t, *start, steps=0)
        if value < best[0]:
            best = (value, start)
    top, low = best[0], 0.0
    mu, kappa, omega = best[1]
    kappa, omega = max(kappa, 0.1 * L), 0.1
    for it in range(iters):
        value, x = upper(tr, t, mu, kappa, omega)
        top = min(top, value)
        if it % 10 == 9 or it == iters - 1:
            low = max(low, lower_end(tr, t, x))
        power = 0.3 if it < iters // 2 else 0.15
        step = x[1:] - x[:-1]
        active = np.ones(t)
        active[1:] = np.einsum("ij,ij->i", step, step) / ell2[1:]
        mu = np.clip(mu * np.clip(active, 1e-3, 1e3) ** power, 1e-12, 1e15)
        used_b = float((x * tr["etaD"][:t]).sum()) / right_b
        kappa = float(np.clip(kappa * np.clip(used_b, 1e-3, 1e3) ** power, 1e-9 * L, 1e6 * L))
        omega = float(np.clip(omega * np.clip((x[0] ** 2).sum() / (2 * L * Delta), 1e-3, 1e3) ** power, 1e-9, 1e9))
    return dict(upper=float(top), lower=float(low), kappa_over_L=kappa / L, omega=omega)


def one_run(job: tuple) -> dict:
    arm, alg, seed, T, checkpoints, pool, iters = job
    name, b = ARMS[arm]
    start = time.time()
    problem = Synthetic([seed], b) if name == "synthetic" else Rows(standin_rows() if pool == "standin" else load_covertype(), [seed], b)
    tr = trace(problem, alg, T)
    simulated = time.time() - start
    rows = []
    for t in [c for c in checkpoints if c <= T]:
        t0 = time.time()
        row = dict(t=t, **published(tr, t), event=feasible(tr, t, tr["g"][:t]), **bracket(tr, t, iters))
        rows.append(dict(row, seconds=round(time.time() - t0, 2)))
    print(f"{arm} {alg} seed {seed}: simulated {simulated:.0f} s; " + "; ".join(
        f"t={r['t']} A {r['A']:.4g} U {r['U']:.4g} exact [{r['lower']:.4g}, {r['upper']:.4g}] {r['seconds']:.0f} s" for r in rows), flush=True)
    return dict(arm=arm, algorithm=alg, seed=seed, rows=rows, seconds=round(time.time() - start, 1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--arm", choices=sorted(ARMS), required=True)
    ap.add_argument("--T", type=int, default=100_000)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--iters", type=int, default=60)
    ap.add_argument("--checkpoints", type=int, nargs="+", default=list(CHECKPOINTS))
    ap.add_argument("--algorithms", nargs="+", choices=ALGS, default=list(ALGS))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--pool", choices=("covertype", "standin"), default="covertype")
    ap.add_argument("--allow-download", action="store_true", help="let scikit-learn fetch forest cover")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if ARMS[args.arm][0] == "covertype" and args.pool == "covertype" and args.allow_download:
        load_covertype(allow_download=True)  # once, before the workers read the cache
    jobs = [(args.arm, alg, seed, args.T, tuple(args.checkpoints), args.pool, args.iters)
            for seed in range(args.seeds) for alg in args.algorithms]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    start, runs = time.time(), []

    def store() -> None:
        meta = dict(arm=args.arm, T=args.T, seeds=args.seeds, iters=args.iters, alpha=0.05, finished=len(runs), planned=len(jobs),
                    wall_s=round(time.time() - start, 1), numpy=np.__version__)
        args.out.write_text(json.dumps(dict(meta=meta, runs=sorted(runs, key=lambda r: (r["algorithm"], r["seed"]))), indent=0) + "\n")

    if args.workers <= 1:
        for job in jobs:
            runs.append(one_run(job))
            store()
    else:
        with multiprocessing.get_context("spawn").Pool(args.workers) as workers:
            for run in workers.imap_unordered(one_run, jobs):
                runs.append(run)
                store()
    print(f"wrote {args.out}: {len(runs)} of {len(jobs)} runs, {time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
