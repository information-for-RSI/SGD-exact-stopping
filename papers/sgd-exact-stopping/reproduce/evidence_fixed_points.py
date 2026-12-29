"""The evidence held when each certificate rules out a fixed wrong point, over many runs of SGD on forest cover.

Fix a point x. A rule that uses strong convexity at one query at a time, is valid at level alpha and rules x out on a share p
of the runs has collected, on average over runs, at least kl(p, alpha) nats against x by then; for p = 1 this is
log(1 / alpha). The points here are fixed before the runs: seven distances from the optimum along the two directions of most
noise, with both signs, and along four directions drawn once. For every run, point and rule the program records the first
step at which the point lies outside the certified set, and the evidence I_t(x) at that step.

The runs, the caps and the published certificates are those of evidence_accounts.follow. The candidate-indexed test is read at
the point itself, at every step.

The evidence of one gradient is the maximum over 0 <= l <= 1 / c_s of E log(1 + l Delta_s(x)). Along directions of little
noise the best bet is the largest one allowed, so the sums over the steps are taken in two parts. Every kept step enters
through l m - l^2 (v + m^2) / 2 at l = min(m / (v + m^2), 1 / c_s), from the exact mean and the covariance at the nearest of a
grid of steps. One step in every block of t / THIN steps (every step up to 2 THIN) gives the exact maximum over all rows, and
the difference between the two corrects the sum. A point is followed up to the last step at which a rule excludes it.

    python evidence_fixed_points.py --seeds 8200 32 --workers 8 --allow-download --out ../results/evidence_fixed_points.json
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

DISTANCES = (0.5, 0.3, 0.2, 0.15, 0.1, 0.07, 0.05)
THIN = 150


def fixed_points(pool: I.HingePool) -> tuple[np.ndarray, list[tuple[float, str]]]:
    w, V = np.linalg.eigh(I.covariance(pool, pool.xstar))
    drawn = np.random.default_rng(268).standard_normal((4, pool.d))
    directions = {"+first": V[:, -1], "-first": -V[:, -1], "+second": V[:, -2], "-second": -V[:, -2],
                  **{f"drawn{i}": u / np.linalg.norm(u) for i, u in enumerate(drawn)}}
    names = [(r, k) for r in DISTANCES for k in directions]
    points = np.array([pool.xstar + r * directions[k] for r, k in names])
    assert np.linalg.norm(points, axis=1).max() <= math.sqrt(2.0 / I.MU), "a point outside the projection ball"
    return points, names


def test_at_points(pool: I.HingePool, run: dict, X: np.ndarray) -> np.ndarray:
    """log K_t(x) after every step, at every fixed point."""
    q, idx, caps = run["q"][:-1], run["idx"], run["caps"]
    T, b = idx.shape
    s1, s2 = np.zeros((T, len(X))), np.zeros((T, len(X)))
    for t in range(T):
        dq = q[t] - X
        rows = pool.A[idx[t]]
        active = (rows @ q[t]) <= 1.0
        Y = ((rows * active[:, None]) @ dq.T + I.MU * (np.einsum("ij,ij->i", dq, dq) - dq @ q[t])) / caps[t]
        s1[t], s2[t] = Y.sum(axis=0), np.einsum("ij,ij->j", Y, Y)
    s1, s2 = np.cumsum(s1, axis=0), np.cumsum(s2, axis=0)
    out = np.empty_like(s1)
    for a in range(0, T, 500):
        e = I.CC.logp + s1[a:a + 500, :, None] * I.CC.lk - s2[a:a + 500, :, None] * I.CC.psiE
        top = e.max(axis=2)
        out[a:a + 500] = top + np.log(np.exp(e - top[:, :, None]).sum(axis=2))
    return out


def exact_evidence(pool: I.HingePool, queries: np.ndarray, X: np.ndarray, upto: np.ndarray, chunk: int = 4096) -> np.ndarray:
    """max over 0 <= l <= 1 / c of the mean of log(1 + l Delta(x)) over all rows: one row per query, one column per point.

    Column j holds the first upto[j] queries, and nan after them. The function is concave in l, so Newton's method runs for all
    points at once, clipped to the range of l.
    """
    order = np.argsort(-upto, kind="stable")
    X, upto = X[order], upto[order]
    n = len(pool.A)
    AX = np.asarray(pool.A @ X.T)
    out = np.full((len(queries), len(X)), np.nan)
    D, buf, den = np.empty((n, len(X))), np.empty((chunk, len(X))), np.empty((chunk, len(X)))
    for i, q in enumerate(queries):
        J = int((upto > i).sum())
        if J == 0:
            break
        aq = pool.A @ q
        on = np.flatnonzero(aq <= 1.0)
        dq = q - X[:J]
        r2 = np.einsum("ij,ij->i", dq, dq)
        rest, off = I.MU * (r2 - dq @ q), n - len(on)  # the value of Delta on the rows without a hinge gradient, and their number
        top = (1.0 - 1e-12) / (pool.G * np.sqrt(r2) - I.MU * r2)
        m, square = off * rest, off * rest * rest
        for a in range(0, len(on), chunk):
            rows = on[a:a + chunk]
            part = D[a:a + len(rows), :J]
            np.subtract(aq[rows, None], AX[rows, :J], out=part)
            part += rest
            m += part.sum(axis=0)
            square += np.einsum("ij,ij->j", part, part)
        l = np.clip(m / square, 0.0, top)
        for _ in range(60):
            z = rest / (1.0 + l * rest)
            first, second = off * z, off * z * z
            for a in range(0, len(on), chunk):
                part = D[a:min(a + chunk, len(on)), :J]
                d, z = den[:len(part), :J], buf[:len(part), :J]
                np.multiply(part, l, out=d)
                d += 1.0
                np.divide(part, d, out=z)
                first += z.sum(axis=0)
                second += np.einsum("ij,ij->j", z, z)
            new = np.clip(l + first / second, 0.0, top)
            moved = np.abs(new - l) / top
            l = new
            if moved.max() <= 1e-9:
                break
        value = off * np.log1p(l * rest)
        for a in range(0, len(on), chunk):
            part = D[a:min(a + chunk, len(on)), :J]
            z = buf[:len(part), :J]
            np.multiply(part, l, out=z)
            value += np.log1p(z, out=z).sum(axis=0)
        out[i, :J] = value / n
    back = np.empty_like(out)
    back[:, order] = out
    return back


def thinned(ev: I.Evidence, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """One kept step from every block of t / THIN steps, drawn in proportion to the steps it stands for, and the ends of the blocks."""
    ends = np.cumsum(ev.weight)
    edges = [0]
    while edges[-1] < ends[-1]:
        edges.append(min(int(ends[-1]), edges[-1] + max(1, edges[-1] // THIN)))
    last = np.unique(np.searchsorted(ends, edges[1:], side="left"))  # the kept step at the end of every block
    first = np.concatenate([[0], last[:-1] + 1])
    before = np.concatenate([[0], ends])
    pick = np.searchsorted(ends, before[first] + rng.random(len(last)) * (ends[last] - before[first]), side="right")
    return np.clip(pick, first, last), ends[last]


def one_job(job: tuple) -> dict:
    folder, b, T, seed = job
    clock = time.time()
    pool = I.HingePool(np.load(Path(folder) / "rows.npy", mmap_mode="r"), I.MU, np.load(Path(folder) / "xstar.npy"), "covertype")
    X, names = fixed_points(pool)
    run = I.follow(pool, b, T, seed)
    ev = I.Evidence(pool, run["q"], b, np.random.default_rng([2681, seed, b]), n_cov=60)
    ends = np.cumsum(ev.weight)
    logK = test_at_points(pool, run, X)
    far = np.stack([np.einsum("ij,ij->i", run["q"][1:] - x, run["q"][1:] - x) for x in X], axis=1)
    exits = []
    for j in range(len(names)):
        out = {"ours": logK[:, j] >= I.LEVEL, **{f"{k}_ball": far[:, j] > run["value"][k] for k in I.RULES}}
        exits.append({rule: int(np.argmax(gone) + 1) if gone.any() else 0 for rule, gone in out.items()})
    pick, stop = thinned(ev, np.random.default_rng([2682, seed, b]))
    start = np.concatenate([[0], stop[:-1]])
    upto = np.array([np.searchsorted(stop, max(e.values()), side="left") + 1 if max(e.values()) else 0 for e in exits])
    exact = exact_evidence(pool, ev.q[pick], X, upto)
    rows = []
    for j, (r, name) in enumerate(names):
        dq, m, v, _ = ev.parts(X[j], len(ev.step))
        r2 = np.einsum("ij,ij->i", dq, dq)
        square = v + m * m + 1e-300
        bet = np.minimum(np.maximum(m, 0.0) / square, 1.0 / (pool.G * np.sqrt(r2) - I.MU * r2))
        near = bet * m - 0.5 * bet * bet * square
        held = np.concatenate([[0.0], np.cumsum(b * ev.weight * near)])
        k = upto[j]
        gap = b * (stop - start)[:k] * (exact[:k, j] - near[pick[:k]])
        moved = np.concatenate([[0.0], np.cumsum(gap)])
        # one step stands for its block: the variance of that choice, from the differences between neighbouring blocks
        wide = (stop - start)[:k] > 1
        change = np.diff(exact[:k, j] - near[pick[:k]], prepend=0.0) * b * (stop - start)[:k]
        spread = np.concatenate([[0.0], np.cumsum(np.where(wide, 0.5 * change * change, 0.0))])
        row = dict(distance=r, direction=name)
        for rule, t in exits[j].items():
            if not t:
                row[rule] = [0, None]
                continue
            first = float(np.interp(t, np.concatenate([[0], ends]), held))
            more = float(np.interp(t, np.concatenate([[0], stop[:k]]), moved))
            row[rule] = [t * b, first + more]
            row.setdefault("second_order", {})[rule] = first
            row.setdefault("standard_error", {})[rule] = math.sqrt(float(np.interp(t, np.concatenate([[0], stop[:k]]), spread)))
        rows.append(row)
    truth = np.linalg.norm(run["q"][1:] - pool.xstar, axis=1)
    print(f"b {b} seed {seed}: {time.time() - clock:.0f} s", flush=True)
    return dict(b=b, T=T, seed=seed, exact_steps=len(pick), truth={str(r): int(np.argmax(truth <= r) + 1) * b if (truth <= r).any() else 0 for r in DISTANCES}, rows=rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seeds", type=int, nargs=2, default=(8200, 32), help="first seed and number of seeds")
    ap.add_argument("--b", type=int, default=256)
    ap.add_argument("--gradients", type=float, default=5.4e6)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--allow-download", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "evidence_fixed_points.json")
    args = ap.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        if args.smoke:
            rows = I.smoke_rows()
            np.save(Path(tmp) / "rows.npy", rows)
            np.save(Path(tmp) / "xstar.npy", I.covertype_decomposition.solve_hinge_xstar(rows, I.MU, "smoke")[0])
            source, jobs = "smoke", [(tmp, 16, 4000, s) for s in range(4)]
            done = [one_job(j) for j in jobs]
        else:
            source = I.F.prepare(Path(tmp), args.allow_download)
            first, count = args.seeds
            jobs = [(tmp, args.b, int(math.ceil(args.gradients / args.b)), first + k) for k in range(count)]
            done = []
            with multiprocessing.get_context("spawn").Pool(args.workers) as workers:
                for res in workers.imap_unordered(one_job, jobs):
                    done.append(res)
                    args.out.parent.mkdir(parents=True, exist_ok=True)
                    args.out.write_text(json.dumps(dict(source=source, alpha=I.ALPHA, limits=I.LIMITS, runs=done)) + "\n")
        if args.smoke:
            for rule in ("ours", "ours_ball", "eb_ball", "recipe_ball", "h_ball"):
                for r in DISTANCES:
                    e = [x[rule][1] for d in done for x in d["rows"] if x["distance"] == r and x[rule][0]]
                    n = sum(1 for d in done for x in d["rows"] if x["distance"] == r)
                    if e:
                        print(f"{rule:12s} {r:5.2f}: ruled out {len(e)}/{n}, mean evidence {np.mean(e):8.2f}")


if __name__ == "__main__":
    main()
