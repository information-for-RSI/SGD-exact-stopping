"""Five concentration boundaries in place of one, for momentum and Muon: the ball bound and the exact certificate.

The noise event behind the certificate of momentum_certificates.py is one member of a family. For every weight theta > 1/2
fixed in advance, with probability at least 1 - alpha, at every n,

    sum_{s<=n} |g_s - (M_{s-1} + theta h_s)|^2 <= theta^2 (sum_{s<=n} |h_s|^2 + 2 s2 log(1/alpha) / (2 theta - 1)),

where g_s is the true gradient, M_{s-1} the momentum before the step, h_s = G_s - M_{s-1} the difference from it to the
minibatch gradient, and s2 the sub-Gaussian proxy of the minibatch gradient. The published certificate takes theta = 2/3.
Here theta runs over (1 + 3^-j)/2 for j = 1, ..., 5, each at level alpha/5, so that the five balls hold together with
probability at least 1 - alpha.

Ball bound. At every step, the smallest of the five bounds
    (1/t) sum |M_{s-1} + theta h_s| + theta sqrt((sum |h_s|^2 + 2 s2 log(5/alpha) / (2 theta - 1)) / t).
Exact certificate. The five balls take the place of the one ball, fact (a) of momentum_exact_certificate.py. The upper end
uses the ball whose bound is smallest at time t. The lower end satisfies all five balls, and (b)-(d), at every n <= t.

The runs are those of momentum_certificates.py: the same starting points and the same minibatches, seed by seed.

    python momentum_boundaries.py --arm p1_b512 --out results/momentum_boundaries_p1_b512.json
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
from momentum_certificates import ALGS, ARMS, Rows, Synthetic, load_covertype, record_times, standin_rows  # noqa: E402
from momentum_exact_certificate import CHECKPOINTS, bracket, published, trace  # noqa: E402

ALPHA = 0.05
WEIGHTS = tuple((1 + 3.0**-j) / 2 for j in range(1, 6))


def dots(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    return np.einsum("ij,ij->i", X, Y)


def split(tr: dict) -> tuple[np.ndarray, np.ndarray]:
    """The momentum M_{s-1} and the difference h_s of every step, solved from c_s and the momentum after the step."""
    h = (tr["c"] - tr["r"] - tr["L"] * tr["etaD"]) / (2 / 3 - tr["a"])[:, None]
    return tr["c"] - 2 / 3 * h, h


def every_step(g: np.ndarray, m: np.ndarray, h: np.ndarray, s2: float) -> dict:
    """At every step: the truth, the five ball bounds, and whether each of the five balls holds."""
    t = np.arange(1, len(g) + 1)
    p = m - g
    pp, ph, mm, mh, hh = dots(p, p), dots(p, h), dots(m, m), dots(m, h), dots(h, h)
    V, X, H = np.cumsum(pp), np.cumsum(ph + pp), np.cumsum(hh)
    log = np.log(len(WEIGHTS) / ALPHA)
    bounds, inside = [], []
    for w in WEIGHTS:
        c = 1 - 1 / (2 * w)
        inside.append(X - c * V <= s2 * log / (2 * c))
        norms = np.sqrt(np.maximum(mm + 2 * w * mh + w**2 * hh, 0.0))
        bounds.append(np.cumsum(norms) / t + w * np.sqrt((H + 2 * s2 * log / (2 * w - 1)) / t))
    return dict(truth=np.cumsum(np.sqrt(dots(g, g))) / t, bounds=np.array(bounds), inside=np.array(inside), H=H)


def reach(q0: np.ndarray, q1: np.ndarray, q2: np.ndarray, right: np.ndarray) -> float:
    """The largest z in [0, 1] with q0 + 2 q1 z + q2 z^2 <= right in every entry (q2 >= 0), or -1 where z = 0 fails."""
    room = np.asarray(right - q0)
    if np.any(room < -1e-9 * np.abs(right)):
        return -1.0
    room = np.maximum(room, 0.0)
    root = np.sqrt(q1**2 + q2 * room)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(q1 >= 0, room / (q1 + root), (root - q1) / q2)
    return float(np.min(np.where(np.isnan(z), np.inf, z), initial=1.0))


def five_balls(m: np.ndarray, h: np.ndarray, s2: float) -> Callable:
    """The lower end: from the true gradients towards x as far as all five balls and (b)-(d) hold at every n <= t."""
    hh = dots(h, h)
    log = np.log(len(WEIGHTS) / ALPHA)

    def lower_end(tr: dict, t: int, x: np.ndarray) -> float:
        L, g, etaD = tr["L"], tr["g"][:t], tr["etaD"][:t]
        d, e = x - g, g - m[:t]
        dd, de, dh, ee, eh, H = dots(d, d), dots(d, e), dots(d, h[:t]), dots(e, e), dots(e, h[:t]), np.cumsum(hh[:t])
        z = 1.0
        for w in WEIGHTS:
            z = min(z, reach(np.cumsum(ee - 2 * w * eh + w**2 * hh[:t]), np.cumsum(de - w * dh), np.cumsum(dd),
                             w**2 * (H + 2 * s2 * log / (2 * w - 1))))
        z = min(z, reach(np.cumsum(dots(g, etaD)), np.cumsum(dots(d, etaD)) / 2, np.zeros(t),
                         tr["Delta"] + 0.5 * L * np.cumsum(tr["D2"][:t])))
        dg, dd1 = g[1:] - g[:-1], d[1:] - d[:-1]
        z = min(z, reach(dots(dg, dg), dots(dg, dd1), dots(dd1, dd1), tr["ell2"][1:t]))
        z = min(z, reach(g[0] @ g[0], g[0] @ d[0], d[0] @ d[0], np.array(2 * L * tr["Delta"])))
        return 0.0 if z < 0 else float(np.sqrt(dots(g + z * d, g + z * d)).sum()) / t

    return lower_end


def one_run(job: tuple) -> dict:
    arm, alg, seed, T, checkpoints, pool, iters = job
    name, b = ARMS[arm]
    start = time.time()
    problem = Synthetic([seed], b) if name == "synthetic" else Rows(standin_rows() if pool == "standin" else load_covertype(), [seed], b)
    tr = trace(problem, alg, T, alpha=ALPHA)
    del problem
    checkpoints = [c for c in checkpoints if c <= T]
    before = {t: published(tr, t) for t in checkpoints}
    s2 = tr["margin"] / (4 * np.log(1 / ALPHA))
    m, h = split(tr)
    hh = tr["h2"]
    residual = float(np.abs(dots(h, h) - hh).max() / hh.max())
    del tr["r"], tr["c"]
    steps = every_step(tr["g"], m, h, s2)
    best = steps["bounds"].min(axis=0)
    log = np.log(len(WEIGHTS) / ALPHA)
    lower_end = five_balls(m, h, s2)
    rows = []
    for t in checkpoints:
        t0 = time.time()
        j = int(steps["bounds"][:, t - 1].argmin())
        w = WEIGHTS[j]
        # momentum_exact_certificate.py reads a ball as (3/2) sum|g - c|^2 <= (2/3) sum h2 + margin.
        ball = dict(tr, c=m + w * h, h2=9 / 4 * w**2 * hh, margin=3 * w**2 * s2 * log / (2 * w - 1))
        row = dict(t=t, A=before[t]["A"], U=before[t]["U"], ball=before[t]["ball"], five=float(best[t - 1]), weight=j + 1,
                   radius=float(w * np.sqrt((steps["H"][t - 1] + 2 * s2 * log / (2 * w - 1)) / t)),
                   radius_one=float(np.sqrt((4 / 9 * steps["H"][t - 1] + 8 / 3 * s2 * np.log(1 / ALPHA)) / t)),
                   event=bool(steps["inside"][:, :t].all()), **bracket(ball, t, iters, lower_end))
        rows.append(dict(row, seconds=round(time.time() - t0, 2)))
    at = record_times(T) - 1
    print(f"{arm} {alg} seed {seed}: " + "; ".join(
        f"t={r['t']} A {r['A']:.4g} U {r['U']:.4g} ball {r['ball']:.4g} five {r['five']:.4g} (j={r['weight']}) "
        f"exact [{r['lower']:.4g}, {r['upper']:.4g}] {r['seconds']:.0f} s" for r in rows), flush=True)
    return dict(arm=arm, algorithm=alg, seed=seed, rows=rows, t=(at + 1).tolist(), five=best[at].tolist(),
                truth=steps["truth"][at].tolist(), event_every_step=bool(steps["inside"].all()),
                covered_every_step=bool((best >= steps["truth"]).all()), split_residual=residual,
                seconds=round(time.time() - start, 1))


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
    start = time.time()
    if args.workers <= 1:
        runs = [one_run(job) for job in jobs]
    else:
        with multiprocessing.get_context("spawn").Pool(args.workers) as workers:
            runs = list(workers.imap_unordered(one_run, jobs))
    save(args.out, args.arm, args.T, args.seeds, args.iters, runs, len(jobs), time.time() - start)
    print(f"wrote {args.out}: {len(runs)} of {len(jobs)} runs, {time.time() - start:.0f} s")


def save(path: Path, arm: str, T: int, seeds: int, iters: int, runs: list[dict], planned: int, wall: float) -> None:
    meta = dict(arm=arm, T=T, seeds=seeds, iters=iters, alpha=ALPHA, weights=list(WEIGHTS), finished=len(runs), planned=planned,
                wall_s=round(wall, 1), numpy=np.__version__)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(meta=meta, runs=sorted(runs, key=lambda r: (r["algorithm"], r["seed"]))),
                               separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
