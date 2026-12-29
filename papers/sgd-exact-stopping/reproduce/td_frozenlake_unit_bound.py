"""td_frozenlake_unit_bound: TD(0) on FrozenLake under the gradient bound G = 1: the recipe's betting envelope and two forms of its
sub-gamma stitching envelope against the candidate-indexed certificate. A re-measurement of td_frozenlake's envelopes, whose
stored rows use G = 21.9, a valid constant but not the tightest.

On this problem every update has norm at most 1 on every path, with equality attained: the stepsize stays below 1
and theta_0 = 0, so theta stays in [0, 1]^11 and the one nonzero coordinate of an update lies in [-1, 1]. Each run
records the largest update norm it saw.

Imported unchanged from td_frozenlake.py: the environment, the i.i.d. sampler, the betting envelope
(kind 'bet'), the per-step sub-gamma stitching envelope (kind 'st', the form of the recipe's appendix,
arXiv:2610.23570v1 main.tex:2410-2412) and the candidate-indexed certificate. Added here (kind 'st_rm'): the
running-maximum form of the sub-gamma stitching envelope, from the comparison list of the recipe's Section 3.1.2
(main.tex:1077),

    J_t(lambda) = psi_{G, G max_{s<=t} M_s}(lambda) * sum_{s<=t} M_s^2 ||g_s||^2,
    psi_{G,c}(lambda) = lambda^2 / (2 (1 - c lambda)),

with the grid, weights, admissible set, cap and boundary of kind 'st':
U_t = min over admissible k of (log(1/alpha) - log p_k + J_t(lambda_k)) / lambda_k, R_t = A_t (D_t + U_t).

Run surface:
  python td_frozenlake_unit_bound.py --T 1000000 --seeds 0-9 --G 1 --arm iid_g1 [--workers N]
                                            [--mode full|smoke] [--no-persist]

--arm TAG only adds TAG to the name of the row file (results/td_frozenlake_unit_bound_per_cell.TAG.jsonl in a full
run). It does not choose the sampling: sampling is always i.i.d.
"""
from __future__ import annotations

import argparse
import hashlib
import math
import os
import re
import time
from pathlib import Path

import numpy as np

import td_frozenlake as H
from persist_rows import persist_per_cell

HERE = Path(__file__).resolve().parent
RES = HERE.parent / "results"
EID, PID = "td_frozenlake_unit_bound", "certificate_slack"
SOURCE_HARNESS = HERE / "td_frozenlake.py"
SOURCE_HARNESS_SHA = hashlib.sha256(SOURCE_HARNESS.read_bytes()).hexdigest()


def run_stitch_runmax(th, gs, eta, G, cps, cap_m=True):
    """The running-maximum form of the sub-gamma stitching envelope (kind 'st_rm')."""
    T = len(gs)
    gn = np.linalg.norm(gs, axis=1)
    a_t = 1 - 2 * H.KAPPA * eta
    A = np.exp(np.cumsum(np.log(a_t)))
    R0 = float(H.D)
    Dt = R0 + np.cumsum(eta ** 2 * gn ** 2 / A)
    Rcap = G ** 2 / H.KAPPA ** 2
    kk = np.arange(0, 140)
    lam_k = np.exp(-kk / 2.0)
    logp = np.log(6.0 / (math.pi ** 2 * (kk + 1) ** 2))
    R = np.empty(T + 1)
    R[0] = R0
    V = 0.0
    Mmax = 0.0
    out = {}
    for t in range(1, T + 1):
        Rprev = min(R[t - 1], float(H.D)) if cap_m else R[t - 1]
        Ms = 2 * eta[t - 1] * math.sqrt(Rprev) / A[t - 1]
        Mmax = max(Mmax, Ms)
        V += Ms * Ms * gn[t - 1] ** 2
        adm = (lam_k < 1 / G) & (lam_k * G * Mmax < 1.0)
        if not adm.any():
            R[t] = Rcap
        else:
            la = lam_k[adm]
            J = la * la * V / (2 * (1 - G * Mmax * la))
            U = float(np.min((H.LA - logp[adm] + J) / la))
            R[t] = A[t - 1] * (Dt[t - 1] + U)
        if t in cps:
            out[t] = float(R[t])
    Z = np.sum((th[1:] - H.THETA_STAR) ** 2, axis=1)
    viol = int(np.sum(Z > R[1:]))
    return out, viol


def run_seed(seed, T, G, smoke=False):
    t0 = time.time()
    th, gs, eta = H.td_run(T, seed, "iid", H.PI_ST)
    cps_list = sorted({c for c in (1000, 10000, 100000, 1000000, 10000000) if c <= T}
                      | set(H.CC.checkpoints_log(T, n=20)))
    cps = set(cps_list)
    Gs = (1 + H.GAMMA) * np.max(np.abs(th[:T]), axis=1) + 1.0
    cand = H.CC.run_candidate(th[:T], gs, H.KAPPA, Gs, np.zeros(H.D), math.sqrt(H.D), cps_list, alpha=H.ALPHA,
                              outputs={"last": th[1:]}, xstar=H.THETA_STAR)
    env = {}
    viol = {}
    for kind in ("bet", "st"):
        env[kind], viol[kind] = H.run_envelope(kind, th, gs, eta, G, cps)
    env["st_rm"], viol["st_rm"] = run_stitch_runmax(th, gs, eta, G, cps)
    gnorm = np.linalg.norm(gs, axis=1)
    Z = np.sum((th - H.THETA_STAR) ** 2, axis=1)
    rows = []
    for r in cand["rows"]:
        t = r["t"]
        row = {"t": t, "Z": float(Z[t]), "candidate": r}
        for kind in env:
            row[kind] = env[kind].get(t)
        rows.append(row)
    meas = {"T": T, "seed": seed, "G": G, "sampling": "iid", "lam_min_sym": H.LAM_MIN_SYM,
            "theta_star_sq": float(H.THETA_STAR @ H.THETA_STAR), "envelope_coverage_violations": viol,
            "candidate_exact_coverage": cand["exact_coverage"], "max_update_norm": float(gnorm.max()),
            "n_updates_at_max_norm": int(np.sum(gnorm >= gnorm.max() - 1e-15)),
            "source_harness_sha256": SOURCE_HARNESS_SHA, "final": rows[-1], "wall_s": time.time() - t0}
    if smoke:
        print(f"[seed {seed}] T={T} G={G}: final {rows[-1]} ({time.time() - t0:.0f}s)", flush=True)
    return {"cell_id": f"td_iid_G{G}_T{T}_seed{seed}",
            "config": {"T": T, "seed": seed, "G": G, "sampling": "iid", "kappa": H.KAPPA, "cap_m": True,
                       "envelopes": ["bet", "st", "st_rm"], "substrate": "synthetic_frozenlake_4x4"},
            "measurements": meas, "trajectory": rows, "wall_s": time.time() - t0, "exit_status": "ok"}


def _run_one(args):
    return run_seed(*args)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--T", type=int, default=1_000_000)
    ap.add_argument("--seeds", default="0-9")
    ap.add_argument("--G", type=float, default=1.0)
    ap.add_argument("--workers", type=int, default=int(os.environ.get("N_CPUS", "1")))
    ap.add_argument("--arm", default=None)
    ap.add_argument("--mode", choices=("full", "smoke"), default="full")
    ap.add_argument("--no-persist", action="store_true")
    a = ap.parse_args()
    if a.arm is not None and not re.fullmatch(r"[a-z0-9][a-z0-9_]{0,31}", a.arm):
        ap.error(f"--arm {a.arm!r}: a row-file tag is 1 to 32 lowercase letters, digits or underscores, and starts with a letter or a digit")
    smoke = a.mode == "smoke"
    jobs = [(s, a.T, a.G, smoke) for s in H._seeds(a.seeds)]
    cells = []

    def persist():
        if not a.no_persist:
            res = persist_per_cell(EID, PID, cells, RES, mode="smoke" if smoke else "production", arm=a.arm,
                                   substrate="synthetic_frozenlake_4x4")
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
    if a.no_persist:
        for c in cells:
            m = c["measurements"]
            print(c["cell_id"], m["envelope_coverage_violations"], m["candidate_exact_coverage"],
                  m["max_update_norm"], c["trajectory"][-1], flush=True)


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
