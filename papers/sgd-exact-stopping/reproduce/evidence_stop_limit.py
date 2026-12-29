"""How early a rule that uses strong convexity at one query at a time can stop the forest-cover runs, all directions at once.

The rules meant here are valid at level alpha for every law of the gradients under which strong convexity holds at each query
on its own; the certificates compared in the paper are of this kind. A rule that uses one objective across its queries is
not bound by what follows.

For a candidate x let P'_x be the law of the run whose gradients follow, at every step, the reverse projection of their true
law onto the laws under which x could be the optimum. Then x is the optimum under P'_x, and on the first t steps

    R_t(x) = dP'_x / dP = prod over the sampled gradients of 1 / (1 + l_s(x) Delta(x)),

with l_s(x) the log-optimal bet. A rule of this kind excludes x with P'_x-probability at most alpha. So for
every stopping time tau and every probability nu on candidates that is fixed in advance,

    E_P [ sum_x nu(x) R_tau(x) 1{x is excluded at tau} ] <= alpha.

A rule that stops at tau with every candidate farther than eps from the iterate y_tau excluded therefore has

    P(tau <= T) <= P( min_{t <= T} W_t < w ) + alpha / w,     W_t = sum_x nu(x) R_t(x) 1{|x - y_t| > eps}.

This program computes W_t on the recorded runs for nu uniform on sampled candidates about the optimum, and prints the first step
at which W_t falls below w = 2 alpha, 4 alpha and further multiples of alpha. Until then a rule of this kind has stopped with
probability at most 1/2, 1/4 and so on, up to the probability that W_t falls below w earlier. W_t is read at every step, as the
minimum over t asks. A run in which W_t stays above w to the end of its span is stored as 0: it falls below w later than that.

    python evidence_stop_limit.py --jobs b256:8200-8231 --spans 0.1:350000 --workers 8 --allow-download --out out.json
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

import evidence_accounts as I  # noqa: E402

F, MU, ALPHA, HingePool = I.F, I.MU, I.ALPHA, I.HingePool
POWERS = (0.5, 1.0, 2.0, 4.0)
RINGS = (1.0, 1.05, 1.1, 1.2, 1.35)  # edges of the shells of candidates, in units of the tolerance
# gradient evaluations to follow at each tolerance
SPAN = {0.2: 4.0e5, 0.1: 1.5e6, 0.05: 5.5e6}
MULTIPLES = (1, 2, 3, 4, 6, 10)  # thresholds of W_t, in units of alpha
BATCH = {"b1": 1, "b32": 32, "b256": 256, "b1024": 1024, "smoke": 64}


def path(pool: HingePool, b: int, T: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """The iterates and the drawn rows of the first T steps of forest_cover_stopping.one_run."""
    rng = np.random.default_rng(seed)
    q, idx, x = np.zeros((T + 1, pool.d)), np.zeros((T, b), dtype=np.int32), np.zeros(pool.d)
    for t in range(1, T + 1):
        eta = min((0.499 if t < F.T0 else 0.4999) / MU, 2.0 / (MU * (t + 1)))
        idx[t - 1] = rng.integers(0, pool.n, size=b)
        rows = pool.A[idx[t - 1]]
        g = MU * x - ((rows @ x) <= 1.0) @ rows / b
        y = x - eta * g
        norm = math.sqrt(float(y @ y))
        q[t] = x = y if norm <= pool.radius else y * (pool.radius / norm)
    return q, idx


def candidates(cov: np.ndarray, center: np.ndarray, eps: float, per_group: int, rng: np.random.Generator):
    """Points about the optimum: directions drawn from N(0, cov^p) for several p, radii uniform in every ring."""
    w, V = np.linalg.eigh(cov)
    w = np.maximum(w, 0.0) / w[-1]
    points, power, ring = [], [], []
    for p in POWERS:
        for k in range(len(RINGS) - 1):
            u = (rng.standard_normal((per_group, len(w))) * w ** (p / 2)) @ V.T
            u /= np.linalg.norm(u, axis=1, keepdims=True)
            points.append(center + eps * rng.uniform(RINGS[k], RINGS[k + 1], (per_group, 1)) * u)
            power += [p] * per_group
            ring += [k] * per_group
    return np.concatenate(points), np.array(power), np.array(ring)


def excess(pool: HingePool, q: np.ndarray, X: np.ndarray, rows: np.ndarray) -> np.ndarray:
    dq = q - X
    return (rows * ((rows @ q) <= 1.0)[:, None]) @ dq.T + MU * (np.einsum("ij,ij->i", dq, dq) - dq @ q)


def higher_moments(pool: HingePool, q: np.ndarray, X: np.ndarray, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Third and fourth moments of the excess at every candidate, over a sample of the rows."""
    parts = []
    for a in range(0, len(X), 300):
        delta = excess(pool, q, X[a:a + 300], rows)
        square = delta * delta
        parts.append(np.stack([(square * delta).mean(axis=0), (square * square).mean(axis=0)]))
    return tuple(np.concatenate(parts, axis=1))


def exact_bets(pool, q, X, m, M2, rows) -> tuple[np.ndarray, np.ndarray]:
    """The log-optimal bets and the evidence per gradient, by Newton's method kept inside a bracket.

    m and M2 are the first two moments over all rows; the sample supplies only the remainder beyond them."""
    r2 = np.einsum("ij,ij->i", q - X, q - X)
    delta = excess(pool, q, X, rows)
    mean, square = delta.mean(axis=0), (delta * delta).mean(axis=0)
    top = (1.0 - 1e-9) / np.maximum(pool.G * np.sqrt(r2) - MU * r2, 1e-300)
    lo, hi, l = np.zeros(len(X)), top.copy(), np.minimum(np.maximum(m, 0.0) / M2, 0.5 * top)
    for _ in range(40):
        z = delta / (1.0 + l * delta)
        slope = z.mean(axis=0) - mean + l * square + m - l * M2
        lo, hi = np.where(slope > 0, l, lo), np.where(slope > 0, hi, l)
        new = l + slope / np.maximum((z * z).mean(axis=0) - square + M2, 0.1 * M2)
        new = np.where((new > lo) & (new < hi), new, 0.5 * (lo + hi))
        done = np.abs(new - l).max() <= 1e-9 * top.max()
        l = new
        if done:
            break
    l = np.where(m > 0, l, 0.0)
    return l, np.log1p(l * delta).mean(axis=0) - l * mean + 0.5 * l * l * square + l * m - 0.5 * l * l * M2


def bets(pool, q, X, m, r2, M2, M3, M4, rows) -> tuple[np.ndarray, np.ndarray, int]:
    """The log-optimal bet at every candidate: four moments where the bet is small, the sample where it is large."""
    first = np.maximum(m, 0.0) / M2
    l = first
    for _ in range(3):
        l = np.maximum(first + (l * l * M3 - l**3 * M4) / M2, 0.0)
    gain = l * m - l * l * M2 / 2 + l**3 * M3 / 3 - l**4 * M4 / 4
    large = np.nonzero((first * (pool.G * np.sqrt(r2) - MU * r2) > 0.4) | (np.abs(l - first) > 0.15 * first))[0]
    for a in range(0, len(large), 64):
        j = large[a:a + 64]
        l[j], gain[j] = exact_bets(pool, q, X[j], m[j], M2[j], rows)
    return l, gain, len(large)


def one_job(job: tuple) -> dict:
    folder, arm, seed, per_group, spans = job
    b, clock = BATCH[arm], time.time()
    pool = HingePool(np.load(Path(folder) / "rows.npy", mmap_mode="r"), MU, np.load(Path(folder) / "xstar.npy"), "covertype")
    rng = np.random.default_rng([2680, seed, b])
    span = (spans or SPAN) if arm != "smoke" else {0.3: 12800.0}
    longest = int(math.ceil(max(span.values()) / b))
    q, idx = path(pool, b, longest, seed)
    means = I.mean_gradients(pool, q[:-1])
    at = np.unique(np.concatenate([np.geomspace(1, longest, 40), np.linspace(1, longest, 30)]).astype(int)) - 1
    cell = np.searchsorted((at[1:] + at[:-1]) / 2.0, np.arange(longest))
    covs = {}
    base = I.covariance(pool, pool.xstar)
    sample = np.array(pool.A[np.sort(rng.choice(pool.n, min(60_000, pool.n), replace=False))])
    out = dict(arm=arm, b=b, seed=seed, rows=[])
    for eps, grads in span.items():
        T = int(math.ceil(grads / b))
        X, power, ring = candidates(base, pool.xstar, eps, per_group, rng)
        assert np.linalg.norm(X, axis=1).max() <= math.sqrt(2.0 / MU), "a point outside the projection ball"
        logR, evidence = np.zeros(len(X)), np.zeros(len(X))
        marks = np.arange(1, T + 1)  # every step
        due, curve, cov, M3, M4, held, solved, worst = 0, [], None, None, None, -1, 0, [0.0, 0.0]
        for s in range(T):
            if cell[s] != held:
                held = cell[s]
                if held not in covs:
                    covs[held] = I.covariance(pool, q[at[held]])
                cov = covs[held]
                M3, M4 = higher_moments(pool, q[at[held]], X, sample)
            dq = q[s] - X
            r2 = np.einsum("ij,ij->i", dq, dq)
            m = MU * r2 - dq @ means[s]
            M2 = np.einsum("ij,ij->i", dq @ cov, dq) + m * m
            l, gain, k = bets(pool, q[s], X, m, r2, M2, M3, M4, sample[::3])
            solved += k
            if arm == "smoke" and s % 20 == 3:  # over all rows: the tilt has mass 1 and the evidence is the one summed
                delta = excess(pool, q[s], X, np.asarray(pool.A))
                worst = [max(worst[0], float(np.abs((1 / (1 + l * delta)).mean(axis=0) - 1).max())),
                         max(worst[1], float(np.abs(np.log1p(l * delta).mean(axis=0) - gain).max()))]
            rows = pool.A[idx[s]]
            active = (rows @ q[s]) <= 1.0
            delta = rows[active] @ dq.T
            const = MU * (r2 - dq @ q[s])
            logR -= np.log1p(l * (delta + const)).sum(axis=0) + (b - int(active.sum())) * np.log1p(l * const)
            evidence += b * gain
            if s + 1 == marks[due]:
                far = np.linalg.norm(X - q[s + 1], axis=1) > eps
                row = [s + 1]
                for p in POWERS:
                    for k in range(len(RINGS) - 1):
                        use = (power == p) & (ring == k)
                        row.append(float((np.exp(logR[use]) * far[use]).mean()))
                curve.append(row)
                due += 1
                if due == len(marks):
                    break
        curve = np.array(curve)
        res = dict(eps=eps, T=T, candidates=len(X), solved_exactly=solved, worst_mass_and_gain=worst, mean_logR_plus_evidence=float((logR + evidence).mean()),
                   sd_logR_plus_evidence=float((logR + evidence).std()), mean_evidence=float(evidence.mean()),
                   truth_at_end=float(np.linalg.norm(q[T] - pool.xstar)), stops={})
        groups = {"all": np.ones(curve.shape[1] - 1, bool)}
        for i, p in enumerate(POWERS):
            for k in range(len(RINGS) - 1):
                one = np.zeros(curve.shape[1] - 1, bool)
                one[i * (len(RINGS) - 1) + k] = True
                groups[f"p{p}_ring{k}"] = one
            block = np.zeros(curve.shape[1] - 1, bool)
            block[i * (len(RINGS) - 1):(i + 1) * (len(RINGS) - 1)] = True
            groups[f"p{p}"] = block
        for k in range(len(RINGS) - 1):
            across = np.zeros(curve.shape[1] - 1, bool)
            across[k::len(RINGS) - 1] = True
            groups[f"ring{k}"] = across
        for name, g in groups.items():
            W = curve[:, 1:][:, g].mean(axis=1)
            res["stops"][name] = {f"{c}alpha": (int(curve[np.argmax(W < c * ALPHA), 0]) * b if (W < c * ALPHA).any() else 0) for c in MULTIPLES}
        res["curve"] = [[int(r[0]) * b] + [float(f"{v:.4g}") for v in (r[1:].mean(), *[r[1 + i * 4:5 + i * 4].mean() for i in range(4)])] for r in curve[::max(1, len(curve) // 70)]]
        out["rows"].append(res)
        print(f"{arm} seed {seed} eps {eps}: {time.time() - clock:.0f} s, all {res['stops']['all']}", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--jobs", nargs="+", default=["b256:8200"], help="arm:seed or arm:first-last")
    ap.add_argument("--spans", nargs="*", default=[], help="tolerance:gradients, in place of the default three")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--per-group", type=int, default=150)
    ap.add_argument("--allow-download", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "evidence_stop_limit.json")
    args = ap.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        if args.smoke:
            rows = I.smoke_rows()
            np.save(Path(tmp) / "rows.npy", rows)
            np.save(Path(tmp) / "xstar.npy", I.covertype_decomposition.solve_hinge_xstar(rows, MU, "smoke")[0])
            for seed in range(1, 5):
                res = one_job((tmp, "smoke", seed, args.per_group, None))["rows"][0]
                print({k: v for k, v in res.items() if k not in ("curve", "stops")})
            return
        source = F.prepare(Path(tmp), args.allow_download)
        spans = {float(v.split(":")[0]): float(v.split(":")[1]) for v in args.spans}
        jobs = []
        for arm, seeds in (j.split(":") for j in args.jobs):
            first, last = (seeds.split("-") + [seeds])[:2]
            jobs += [(tmp, arm, seed, args.per_group, spans) for seed in range(int(first), int(last) + 1)]
        done = []
        with multiprocessing.get_context("spawn").Pool(args.workers) as workers:
            for res in workers.imap_unordered(one_job, jobs):
                done.append(res)
                args.out.parent.mkdir(parents=True, exist_ok=True)
                args.out.write_text(json.dumps(dict(source=source, alpha=ALPHA, mu=MU, runs=done), indent=1) + "\n")


if __name__ == "__main__":
    main()
