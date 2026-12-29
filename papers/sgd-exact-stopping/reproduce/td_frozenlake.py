"""td_frozenlake: TD(0) policy evaluation on FrozenLake (arXiv:2610.23570 Sec. 5.2): the recipe's betting and
sub-gamma stitching envelopes against the candidate-indexed certificate, with a Markov-sampling control.

The recipe's protocol: 4x4 slippery map, uniform policy, gamma = 0.9, tabular features on the 11
nonterminal states, transitions drawn i.i.d. from the stationary law of the restart chain,
eta_t = 2/(kappa (t + 1024)), kappa = 0.003, R_0 = d. Its betting envelope (Proposition 1 with kappa for
mu, w = 32) and sub-gamma stitching envelope use the grid lambda_k = e^{-k/2}, p_k = 6/(pi^2 (k+1)^2).
The recipe prints no numeric gradient bound for this run. The stored i.i.d. rows were made with G = 21.9 (the
recipe's constant c) and with R_{t-1} capped at d inside M_t (valid: Z_t <= d on every path). The same
envelopes are run under G = 1 by td_frozenlake_unit_bound.py. The
environment and the envelopes are defined in this file. The candidate certificate is
candidate_certificate.run_candidate with kappa for mu and the predictable cap
G_s = (1 + gamma) ||theta_{s-1}||_inf + 1.

The Markov arm, chosen by --sampling markov, samples one trajectory of the restart chain instead of i.i.d.
transitions. The candidate
certificate's validity argument needs E[g_s | F_{s-1}] = A_pi (theta_{s-1} - theta*), which Markov sampling
breaks; this arm measures how often x* leaves its confidence set there.

Run surface:
  python td_frozenlake.py --T 1000000 --seeds 0-9 --G 21.9 [--sampling iid|markov] [--no-envelopes]
                                 [--workers N] [--arm TAG] [--mode full|smoke]

--arm TAG only adds TAG to the name of the row file (results/td_frozenlake_per_cell.TAG.jsonl in a full run). It
does not choose the sampling: the sampling is set by --sampling.

The stored rows were made with these settings:
  results/recipe_td_frozenlake_g21p9_per_cell.jsonl: --T 1000000 --seeds 0-9 --G 21.9 --arm iid_g219
  results/recipe_td_frozenlake_markov_per_cell.jsonl: --T 100000 --seeds 0-99 --sampling markov --no-envelopes
      --arm markov, at the default G = 1.9 (only the envelopes read G)
"""
from __future__ import annotations

import argparse
import re
import math
import os
import time
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

import candidate_certificate as CC
from persist_rows import persist_per_cell

HERE = Path(__file__).resolve().parent
RES = HERE.parent / "results"
EID, PID = "td_frozenlake", "certificate_slack"
GAMMA = 0.9
D = 11
KAPPA = 0.003
ALPHA = 0.05
LA = math.log(1 / ALPHA)
W_WIN = 32
HOLES = {5, 7, 11, 12}
GOAL = 15
TERMINAL = HOLES | {GOAL}
NONTERM = [s for s in range(16) if s not in TERMINAL]
IDX = {s: i for i, s in enumerate(NONTERM)}


def move(s, dirn):
    r_, c_ = divmod(s, 4)
    if dirn == 0:
        c_ = max(c_ - 1, 0)
    elif dirn == 1:
        r_ = min(r_ + 1, 3)
    elif dirn == 2:
        c_ = min(c_ + 1, 3)
    else:
        r_ = max(r_ - 1, 0)
    return 4 * r_ + c_


def environment():
    P = np.zeros((16, 16))
    for s in range(16):
        if s in TERMINAL:
            P[s, 0] = 1.0
        else:
            for dd in range(4):
                P[s, move(s, dd)] += 0.25
    pi_st = np.ones(16) / 16
    for _ in range(20000):
        pi_st = pi_st @ P
    pi_st /= pi_st.sum()
    Pnn = np.zeros((D, D))
    rvec = np.zeros(D)
    for s in NONTERM:
        for dd in range(4):
            s2 = move(s, dd)
            if s2 == GOAL:
                rvec[IDX[s]] += 0.25
            if s2 not in TERMINAL:
                Pnn[IDX[s], IDX[s2]] += 0.25
    theta_star = np.linalg.solve(np.eye(D) - GAMMA * Pnn, rvec)
    Api = np.diag(pi_st[NONTERM]) @ (np.eye(D) - GAMMA * Pnn)
    lam_min_sym = float(np.linalg.eigvalsh(0.5 * (Api + Api.T))[0])
    return P, pi_st, theta_star, lam_min_sym


def td_run(T, seed, sampling, pi_st):
    rng = np.random.default_rng(seed)
    if sampling == "iid":
        S = rng.choice(16, size=T, p=pi_st)
    else:
        S = np.empty(T, dtype=int)
    dirs = rng.integers(0, 4, size=T)
    eta = 2.0 / (KAPPA * (np.arange(1, T + 1) + 1024))
    th = np.zeros((T + 1, D))
    gs = np.zeros((T, D))
    theta = np.zeros(D)
    s = 0
    for t in range(T):
        if sampling == "markov":
            S[t] = s
        s = S[t]
        g = np.zeros(D)
        if s in TERMINAL:
            s2 = 0
        else:
            s2 = move(s, dirs[t])
            r = 1.0 if s2 == GOAL else 0.0
            v2 = theta[IDX[s2]] if s2 not in TERMINAL else 0.0
            g[IDX[s]] = theta[IDX[s]] - GAMMA * v2 - r
        gs[t] = g
        theta = theta - eta[t] * g
        th[t + 1] = theta
        s = s2
    return th, gs, eta


def run_envelope(kind, th, gs, eta, G, cps, cap_m=True):
    """The recipe's betting (kind 'bet') or sub-gamma stitching (kind 'st') envelope."""
    T = len(gs)
    gn = np.linalg.norm(gs, axis=1)
    a_t = 1 - 2 * KAPPA * eta
    A = np.exp(np.cumsum(np.log(a_t)))
    R0 = float(D)
    Dt = R0 + np.cumsum(eta ** 2 * gn ** 2 / A)
    Rcap = G ** 2 / KAPPA ** 2
    kk = np.arange(0, 140)
    lam_k = np.exp(-kk / 2.0)
    logp = np.log(6.0 / (math.pi ** 2 * (kk + 1) ** 2))
    R = np.empty(T + 1)
    R[0] = R0
    J = np.zeros_like(lam_k)
    Mmax = 0.0
    out = {}
    for t in range(1, T + 1):
        Rprev = min(R[t - 1], float(D)) if cap_m else R[t - 1]
        Ms = 2 * eta[t - 1] * math.sqrt(Rprev) / A[t - 1]
        Mmax = max(Mmax, Ms)
        adm = (lam_k < 1 / G) & (lam_k * G * Mmax < 1.0)
        if kind == "bet":
            arg = np.where(adm, lam_k * Ms * gn[t - 1], 0.0)
            J = J + np.where(adm, -np.log1p(-np.minimum(arg, 1 - 1e-15)) - np.minimum(arg, 1 - 1e-15), 0.0)
        else:
            x = lam_k * Ms
            J = J + np.where(adm, x * x / (2 * (1 - G * x)) * gn[t - 1] ** 2, 0.0)
        At = A[t - 1]
        Dd = Dt[t - 1]
        if not adm.any():
            R[t] = Rcap
        elif kind == "st":
            U = float(np.min((LA - logp[adm] + J[adm]) / lam_k[adm]))
            R[t] = At * (Dd + U)
        else:
            lo_w = max(1, t - W_WIN)
            cs = 2 * KAPPA * eta[lo_w - 1:t] / A[lo_w - 1:t]
            ds = np.linalg.norm(th[t] - th[lo_w - 1:t], axis=1)
            la_a = lam_k[adm]
            Ja = J[adm]
            lpa = logp[adm]

            def logW(z, la_a=la_a, Ja=Ja, lpa=lpa, cs=cs, ds=ds, At=At, Dd=Dd):
                hz = np.clip(math.sqrt(z) - ds, 0, None) ** 2
                u = np.minimum(np.outer(la_a, cs * hz), 1 - 1e-15)
                Hk = (-np.log1p(-u) - u).sum(axis=1)
                e = la_a * (z / At - Dd) - Ja + lpa + Hk
                mx = e.max()
                return mx + math.log(np.exp(e - mx).sum())

            if logW(Rcap) <= LA:
                R[t] = Rcap
            elif logW(0.0) > LA:
                R[t] = 0.0
            else:
                hi = min(Rcap, 4.0 * R[t - 1] + 1e-300)
                if logW(hi) <= LA:
                    hi = Rcap
                zr = brentq(lambda zz: logW(zz) - LA, 0.0, hi, xtol=1e-14 * max(hi, 1e-300), rtol=1e-10, maxiter=200)
                R[t] = zr * (1 - 1e-9)
        if t in cps:
            out[t] = float(R[t])
    Z = np.sum((th[1:] - THETA_STAR) ** 2, axis=1)
    viol = int(np.sum(Z > R[1:]))
    return out, viol


P_ENV, PI_ST, THETA_STAR, LAM_MIN_SYM = environment()


def run_seed(seed, T, G, sampling, envelopes=True, smoke=False):
    t0 = time.time()
    th, gs, eta = td_run(T, seed, sampling, PI_ST)
    cps_list = sorted({c for c in (1000, 10000, 100000, 1000000, 10000000) if c <= T} | set(CC.checkpoints_log(T, n=20)))
    cps = set(cps_list)
    Gs = (1 + GAMMA) * np.max(np.abs(th[:T]), axis=1) + 1.0
    cand = CC.run_candidate(th[:T], gs, KAPPA, Gs, np.zeros(D), math.sqrt(D), cps_list, alpha=ALPHA,
                            outputs={"last": th[1:]}, xstar=THETA_STAR)
    env = {}
    viol = {}
    if envelopes:
        for kind in ("bet", "st"):
            env[kind], viol[kind] = run_envelope(kind, th, gs, eta, G, cps)
    Z = np.sum((th - THETA_STAR) ** 2, axis=1)
    rows = []
    for r in cand["rows"]:
        t = r["t"]
        row = {"t": t, "Z": float(Z[t]), "candidate": r}
        for kind in env:
            row[kind] = env[kind].get(t)
        rows.append(row)
    meas = {"T": T, "seed": seed, "G": G, "sampling": sampling, "lam_min_sym": LAM_MIN_SYM,
            "theta_star_sq": float(THETA_STAR @ THETA_STAR), "envelope_coverage_violations": viol,
            "candidate_exact_coverage": cand["exact_coverage"], "final": rows[-1], "wall_s": time.time() - t0}
    if smoke:
        print(f"[seed {seed}] T={T} G={G} {sampling}: final {rows[-1]} ({time.time() - t0:.0f}s)", flush=True)
    return {"cell_id": f"td_{sampling}_G{G}_T{T}_seed{seed}",
            "config": {"T": T, "seed": seed, "G": G, "sampling": sampling, "kappa": KAPPA, "cap_m": True,
                       "envelopes": envelopes, "substrate": "synthetic_frozenlake_4x4"},
            "measurements": meas, "trajectory": rows, "wall_s": time.time() - t0, "exit_status": "ok"}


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
    ap.add_argument("--seeds", default="0-9")
    ap.add_argument("--G", type=float, default=1.9)
    ap.add_argument("--sampling", choices=("iid", "markov"), default="iid")
    ap.add_argument("--no-envelopes", action="store_true")
    ap.add_argument("--workers", type=int, default=int(os.environ.get("N_CPUS", "1")))
    ap.add_argument("--arm", default=None)
    ap.add_argument("--mode", choices=("full", "smoke"), default="full")
    ap.add_argument("--no-persist", action="store_true")
    a = ap.parse_args()
    if a.arm is not None and not re.fullmatch(r"[a-z0-9][a-z0-9_]{0,31}", a.arm):
        ap.error(f"--arm {a.arm!r}: a row-file tag is 1 to 32 lowercase letters, digits or underscores, and starts with a letter or a digit")
    smoke = a.mode == "smoke"
    jobs = [(s, a.T, a.G, a.sampling, not a.no_envelopes, smoke) for s in _seeds(a.seeds)]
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


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
