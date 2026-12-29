"""adaptive_optimizers: the candidate-indexed certificate on five optimizers on the ridge problem.

On the ridge protocol of arXiv:2610.23570 Sec. 5.1, five optimizers, each projected onto the radius-10
ball: SGD with the recipe's schedule; AdaGrad-norm (eta_t = 2 / sqrt(sum_{s<=t} ||g_s||^2)); Adam
(beta1 = 0.9, beta2 = 0.999, lr_t = 0.5 / sqrt(t)); heavy-ball momentum (beta = 0.9, eta_t = 0.2/(m(t+32)));
Nesterov momentum with the gradient drawn at the look-ahead point. The query point of every step is fixed
before its gradient is drawn, so the certificate applies to all five; the recipe covers only the first. AdaGrad-norm's
and Adam's stepsizes depend on g_t, so the recipe's weighted noise sum is not a martingale for them, and its
momentum envelopes are for the scheme of Feng et al., which differs from the heavy-ball and Nesterov steps
here. Certified outputs: the last
iterate and the running uniform average. The certificate is candidate_certificate.run_candidate.

Run surface:
  python adaptive_optimizers.py --T 1000000 --seeds 0-19 [--workers N] [--arm TAG] [--mode full|smoke]

--arm TAG only adds TAG to the name of the row file (reproduce/output/adaptive_optimizers_per_cell.TAG.jsonl in a
full run). It does not choose an optimizer: every run covers all five optimizers.

A run writes its per-cell rows to reproduce/output/. The stored rows the notebooks read are in results/.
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
RES = HERE / "output"  # a rerun leaves the stored rows in ../results as they are
EID, PID = "adaptive_optimizers", "certificate_slack"
D = 5
XDAG = np.array([0.7, -1.1, 0.4, 0.9, -0.6])
M2 = (7.29 + 1.62 * 0.5 + 0.09 * 0.3) / D
LAM = 0.1 * M2
MU = M2 + LAM
XSTAR = M2 * XDAG / (M2 + LAM)
G = 3 * (3 * 10 + 3 * 2 + 3) + LAM * 10
OPTIMIZERS = ("sgd", "adagrad", "adam", "heavyball", "nesterov")


def _tvar(s):
    a = 3 / s
    return s * s * (1 - 2 * a * norm.pdf(a) / (2 * norm.cdf(a) - 1))


SIG = brentq(lambda s: _tvar(s) - 1, 0.9, 1.5)


def ridge_data(seed, T):
    rng = np.random.default_rng(seed)
    U = rng.normal(size=(T, D))
    U /= np.linalg.norm(U, axis=1, keepdims=True)
    X = U * (2.7 + 0.3 * rng.beta(2, 2, size=T))[:, None]
    eps = np.empty(T)
    k = 0
    while k < T:
        z = rng.normal(0, SIG, size=2 * (T - k) + 10)
        z = z[np.abs(z) < 3]
        n_ = min(len(z), T - k)
        eps[k:k + n_] = z[:n_]
        k += n_
    return X, X @ XDAG + eps


def proj(v):
    n = np.linalg.norm(v)
    return v * (10 / n) if n > 10 else v


def run_optimizer(opt, X, y):
    T = len(y)
    x = np.zeros(D)
    qs = np.zeros((T, D))
    gs = np.zeros((T, D))
    xs = np.zeros((T + 1, D))
    acc = 0.0
    mom = np.zeros(D)
    v2 = np.zeros(D)
    vel = np.zeros(D)
    for t in range(T):
        q = proj(x + 0.9 * vel) if opt == "nesterov" else x.copy()
        qs[t] = q
        g = X[t] * (X[t] @ q - y[t]) + LAM * q
        gs[t] = g
        if opt == "sgd":
            x = proj(q - 2.0 / (M2 * (t + 1 + 32)) * g)
        elif opt == "adagrad":
            acc += g @ g
            x = proj(q - 2.0 / np.sqrt(acc) * g)
        elif opt == "adam":
            mom = 0.9 * mom + 0.1 * g
            v2 = 0.999 * v2 + 0.001 * g * g
            mh = mom / (1 - 0.9 ** (t + 1))
            vh = v2 / (1 - 0.999 ** (t + 1))
            x = proj(q - 0.5 / np.sqrt(t + 1) * mh / (np.sqrt(vh) + 1e-8))
        elif opt == "heavyball":
            vel = 0.9 * vel - 0.2 / (M2 * (t + 1 + 32)) * g
            x = proj(q + vel)
        elif opt == "nesterov":
            vel = 0.9 * vel - 0.2 / (M2 * (t + 1 + 32)) * g
            x = proj(x + vel)
        xs[t + 1] = x
    return qs, gs, xs


def run_seed(seed, T, smoke=False):
    t0 = time.time()
    X, y = ridge_data(seed, T)
    cps = sorted(set(CC.checkpoints_log(T, n=25)) | {c for c in (1000, 10000, 100000, 1000000) if c <= T})
    per_opt = {}
    traj = []
    for opt in OPTIMIZERS:
        qs, gs, xs = run_optimizer(opt, X, y)
        avg = np.cumsum(xs[1:], axis=0) / np.arange(1, T + 1)[:, None]
        res = CC.run_candidate(qs, gs, MU, G, np.zeros(D), 10.0, cps, outputs={"last": xs[1:], "avg": avg}, xstar=XSTAR)
        rows = []
        for r in res["rows"]:
            t = r["t"]
            rows.append({**r, "Z_last": float(np.sum((xs[t] - XSTAR) ** 2)), "Z_avg": float(np.sum((avg[t - 1] - XSTAR) ** 2))})
        per_opt[opt] = {"exact_coverage": res["exact_coverage"], "final": rows[-1]}
        traj.append({"optimizer": opt, "rows": rows})
        if smoke:
            f = rows[-1]
            print(f"[seed {seed}] {opt}: t={f['t']} Z_last {f['Z_last']:.3e} cert_last {f['cert_last']:.3e} "
                  f"Z_avg {f['Z_avg']:.3e} cert_avg {f['cert_avg']:.3e} {res['exact_coverage']}", flush=True)
    return {"cell_id": f"adaptive_T{T}_seed{seed}",
            "config": {"T": T, "seed": seed, "optimizers": list(OPTIMIZERS), "protocol": "arXiv:2610.23570 Sec. 5.1",
                       "substrate": "synthetic_ridge_d5"},
            "measurements": {"T": T, "seed": seed, "per_optimizer": per_opt, "wall_s": time.time() - t0},
            "trajectory": traj, "wall_s": time.time() - t0, "exit_status": "ok"}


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--T", type=int, default=1_000_000)
    ap.add_argument("--seeds", default="0-19")
    ap.add_argument("--workers", type=int, default=int(os.environ.get("N_CPUS", "1")))
    ap.add_argument("--arm", default=None)
    ap.add_argument("--mode", choices=("full", "smoke"), default="full")
    ap.add_argument("--no-persist", action="store_true")
    a = ap.parse_args()
    if a.arm is not None and not re.fullmatch(r"[a-z0-9][a-z0-9_]{0,31}", a.arm):
        ap.error(f"--arm {a.arm!r}: a row-file tag is 1 to 32 lowercase letters, digits or underscores, and starts with a letter or a digit")
    smoke = a.mode == "smoke"
    jobs = [(s, a.T, smoke) for s in _seeds(a.seeds)]
    cells = []

    def persist():
        if not a.no_persist:
            res = persist_per_cell(EID, PID, cells, RES, mode="smoke" if smoke else "production", arm=a.arm,
                                   substrate="synthetic_ridge_d5")
            print(f"persisted {res.row_count} rows to {res.local_path}", flush=True)

    if a.workers > 1 and len(jobs) > 1:
        import multiprocessing as mp
        with mp.get_context("fork").Pool(min(a.workers, len(jobs))) as pool:
            for cell in pool.imap_unordered(_run_one, jobs):
                cells.append(cell)
                persist()
    else:
        for j in jobs:
            cells.append(run_seed(*j))
            persist()


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
