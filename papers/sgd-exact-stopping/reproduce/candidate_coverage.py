"""candidate_coverage: coverage stress test of the candidate-indexed certificate, with a positive control.

Substrates:
  quad        F(x) = 1/2 (x-x*)^T H (x-x*), d = 5, H = diag(1, 2, 4, 7, 10) (restricted secant constant
              mu = 1, tight along e_1), noise uniform on the sphere of radius 3, projected SGD on the radius-5
              ball, x* uniform in the radius-2 ball, eta_t = 1/(mu (t + 10)).
  quad_align  the same with noise +-3 (x_{s-1} - x*)/||x_{s-1} - x*|| (a fair sign), which makes
              |<x_{s-1} - x*, xi_s>| as large as its bound allows.
  ridge       the ridge protocol of arXiv:2610.23570 Sec. 5.1 (mu = 1.1 m).
Arms: the certificate with the true mu (validity), and with mu overstated by factors 2, 5, 10, 20, under
which the restricted secant inequality fails at x* and coverage should be lost once the drift is
detectable (positive control: the instrument can lose). The event checked is x* in C_t at every step.

Run surface:
  python candidate_coverage.py --substrate quad --factors 1,2,5,10,20 --seeds 0-399 --over-seeds 0-99 --T 50000 [--workers N] [--arm TAG]

--arm TAG only adds TAG to the name of the row file (results/candidate_coverage_per_cell.TAG.jsonl in a full run). It
does not choose an arm: --factors chooses the arms.
"""
from __future__ import annotations

import argparse
import re
import os
import time
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm

import candidate_certificate as CC
from persist_rows import persist_per_cell

HERE = Path(__file__).resolve().parent
RES = HERE.parent / "results"
EID, PID = "candidate_coverage", "certificate_slack"


def make_run(substrate, seed, T):
    rng = np.random.default_rng(seed)
    if substrate in ("quad", "quad_align"):
        d = 5
        Hd = np.array([1.0, 2.0, 4.0, 7.0, 10.0])
        mu_true = 1.0
        sig_n = 3.0
        rad = 5.0
        u = rng.normal(size=d)
        xstar = u / np.linalg.norm(u) * 2.0 * rng.uniform() ** (1 / d)
        G = Hd.max() * (rad + 2.0) + sig_n
        x = np.zeros(d)
        xs = np.zeros((T + 1, d))
        gs = np.zeros((T, d))
        for t in range(T):
            if substrate == "quad":
                nz = rng.normal(size=d)
                nz *= sig_n / np.linalg.norm(nz)
            else:
                dv = x - xstar
                nd = np.linalg.norm(dv)
                nz = (sig_n * (1.0 if rng.uniform() < 0.5 else -1.0)) * (dv / nd if nd > 0 else np.eye(d)[0])
            g = Hd * (x - xstar) + nz
            gs[t] = g
            x = x - g / (mu_true * (t + 1 + 10))
            nx = np.linalg.norm(x)
            if nx > rad:
                x *= rad / nx
            xs[t + 1] = x
        return xs, gs, xstar, mu_true, G, rad
    d = 5
    xdag = np.array([0.7, -1.1, 0.4, 0.9, -0.6])
    m = (7.29 + 1.62 * 0.5 + 0.09 * 0.3) / d
    lam_r = 0.1 * m
    mu_true = m + lam_r
    xstar = m * xdag / (m + lam_r)

    def tvar(s):
        a = 3 / s
        return s * s * (1 - 2 * a * norm.pdf(a) / (2 * norm.cdf(a) - 1))

    sig = brentq(lambda s: tvar(s) - 1, 0.9, 1.5)
    G = 3 * (3 * 10 + 3 * 2 + 3) + lam_r * 10
    U = rng.normal(size=(T, d))
    U /= np.linalg.norm(U, axis=1, keepdims=True)
    X = U * (2.7 + 0.3 * rng.beta(2, 2, size=T))[:, None]
    eps = np.empty(T)
    k = 0
    while k < T:
        z = rng.normal(0, sig, size=2 * (T - k) + 10)
        z = z[np.abs(z) < 3]
        n_ = min(len(z), T - k)
        eps[k:k + n_] = z[:n_]
        k += n_
    y = X @ xdag + eps
    x = np.zeros(d)
    xs = np.zeros((T + 1, d))
    gs = np.zeros((T, d))
    for t in range(T):
        g = X[t] * (X[t] @ x - y[t]) + lam_r * x
        gs[t] = g
        x = x - 2.0 / (m * (t + 1 + 32)) * g
        nx = np.linalg.norm(x)
        if nx > 10:
            x *= 10 / nx
        xs[t + 1] = x
    return xs, gs, xstar, mu_true, G, 10.0


def run_seed(substrate, factor, seed, T):
    t0 = time.time()
    xs, gs, xstar, mu_true, G, rad = make_run(substrate, seed, T)
    cps = CC.checkpoints_log(T, n=12)
    res = CC.run_candidate(xs[:T], gs, factor * mu_true, G, np.zeros(xs.shape[1]), rad, cps,
                           outputs={"last": xs[1:]}, xstar=xstar)
    f = res["rows"][-1]
    return {"seed": seed, "first_exclusion_t": res["exact_coverage"]["first_exclusion_t"],
            "covered_all_t": res["exact_coverage"]["xstar_in_C_t_all_t"],
            "min_Y_xstar": res["exact_coverage"]["min_Y_xstar"],
            "final_cert_last": f["cert_last"], "final_Z_last": float(np.sum((xs[T] - xstar) ** 2)),
            "ball_covered_all_checkpoints": all(r["xstar_in_ball"] for r in res["rows"]), "wall_s": time.time() - t0}


def _seeds(spec):
    out = []
    for part in spec.split(","):
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def _run_one(args):
    return run_seed(*args)


def clopper_pearson(k, n, a=0.05):
    from scipy.stats import beta
    lo = 0.0 if k == 0 else float(beta.ppf(a / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1 - a / 2, k + 1, n - k))
    return [lo, hi]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--substrate", choices=("quad", "quad_align", "ridge"), default="quad")
    ap.add_argument("--factors", default="1")
    ap.add_argument("--seeds", default="0-399")
    ap.add_argument("--over-seeds", default=None, help="seeds for the overstated factors (default: --seeds)")
    ap.add_argument("--T", type=int, default=50_000)
    ap.add_argument("--workers", type=int, default=int(os.environ.get("N_CPUS", "1")))
    ap.add_argument("--arm", default=None)
    ap.add_argument("--mode", choices=("full", "smoke"), default="full")
    ap.add_argument("--no-persist", action="store_true")
    a = ap.parse_args()
    if a.arm is not None and not re.fullmatch(r"[a-z0-9][a-z0-9_]{0,31}", a.arm):
        ap.error(f"--arm {a.arm!r}: a row-file tag is 1 to 32 lowercase letters, digits or underscores, and starts with a letter or a digit")
    smoke = a.mode == "smoke"
    seeds = _seeds(a.seeds)
    over_seeds = _seeds(a.over_seeds) if a.over_seeds else seeds
    cells = []
    for factor in [float(f) for f in a.factors.split(",")]:
        t0 = time.time()
        fs = seeds if factor == 1 else over_seeds
        jobs = [(a.substrate, factor, s, a.T) for s in fs]
        if a.workers > 1 and len(jobs) > 1:
            import multiprocessing as mp
            with mp.get_context("fork").Pool(min(a.workers, len(jobs))) as pool:
                runs = list(pool.imap_unordered(_run_one, jobs, chunksize=4))
        else:
            runs = [run_seed(*j) for j in jobs]
        runs.sort(key=lambda r: r["seed"])
        n_fail = sum(not r["covered_all_t"] for r in runs)
        meas = {"n_seeds": len(runs), "n_excluded": n_fail, "excluded_fraction": n_fail / len(runs),
                "excluded_fraction_ci95": clopper_pearson(n_fail, len(runs)),
                "n_ball_missed": sum(not r["ball_covered_all_checkpoints"] for r in runs),
                "min_over_seeds_min_Y_xstar": min(r["min_Y_xstar"] for r in runs),
                "median_cert_over_Z": float(np.median([r["final_cert_last"] / max(r["final_Z_last"], 1e-300) for r in runs]))}
        cells.append({"cell_id": f"coverage_{a.substrate}_x{factor:g}_T{a.T}",
                      "config": {"substrate_name": a.substrate, "mu_factor": factor, "T": a.T, "seeds": [fs[0], fs[-1]],
                                 "substrate": f"synthetic_{a.substrate}"},
                      "measurements": meas, "trajectory": runs, "wall_s": time.time() - t0, "exit_status": "ok"})
        print(f"{a.substrate} x{factor:g}: {n_fail}/{len(runs)} excluded ({time.time() - t0:.0f}s)", flush=True)
        if not a.no_persist:
            res = persist_per_cell(EID, PID, cells, RES, mode="smoke" if smoke else "production", arm=a.arm,
                                   substrate=f"synthetic_{a.substrate}")
            print(f"persisted {res.row_count} rows to {res.local_path}", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
