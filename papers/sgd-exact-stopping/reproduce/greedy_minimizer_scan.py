"""greedy_minimizer_scan: the exact minimizer of the greedy rule's predicted envelope, at every step of a run.

The certificate-greedy rule picks each stepsize eta to minimize F(eta), the predicted next
empirical-Bernstein envelope of the distance certificate. The benchmarked rule evaluates F on a
40-point logarithmic grid. This script follows that grid rule for 20,000 steps (seed 7000, b = 32)
on each of two synthetic problems, the ball-projected anisotropic quadratic and the finite-pool
ridge-logistic problem. At every step where the engine has a running estimate of the squared
gradient norm, and where both the variance clock and the range of the envelope exceed one, it
minimizes F exactly.

F is smooth between a finite set of breakpoints in eta. The range term changes branch at the
branch point, and the integer scales of the variance clock and of the range step up at the
stitching jump points. The candidates are the stationary points inside each piece (roots of the
analytic derivative, bracketed on 64 log-spaced points and refined with scipy's brentq) and the
right end of each piece: every jump point, the branch point and the cap 0.499 / mu. The smallest
candidate value is compared with a dense evaluation of F on 4,001 log-spaced points of
[cap * 1e-9, cap]. A step fails when the candidate minimum exceeds the dense minimum by more than
1e-9 relative.

Each summary records the number of steps examined and the number that failed, with up to ten of
the failing steps. It records which kind of candidate was the minimizer, and the excess over the
exact minimum of the four-candidate rule (closed_form_eta of greedy_rule_variants.py) and of the
grid rule. It also holds the grid stepsize over the exact minimizer, two ratios to the branch point
(root_over_br and radE_over_br), the late decay exponents of the branch point and of the exact
minimizer (a log-log fit over t >= 2,000), and the final value of mu t eta for the exact minimizer.

Run surface:
  python greedy_minimizer_scan.py [--substrate logistic|quad|both] [--out-dir DIR]

It writes greedy_minimizer_scan_logistic.json and greedy_minimizer_scan_quadratic.json to
reproduce/output/, or to the folder --out-dir names. By default a rerun leaves untouched the stored files
of those names in results/, which are read by notebooks/reported_numbers.py. The quadratic problem is
called quad on the command line and in the "substrate" field. The field wall_s, the run time, differs on
every rerun, and on another system other values can differ in the trailing digits. Each problem takes
about a minute on one CPU.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from certbench_shared import (  # noqa: E402
    ALPHA,
    MU,
    eb_B_ratio,
    make_logistic_pool,
    make_quadratic,
    run_ledger,
    sched_cert_greedy,
)
from greedy_rule_variants import closed_form_eta  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "output"  # by default a rerun leaves ../results untouched
T_FULL = 20_000  # steps of the run
BATCH = 32
SEED = 7000  # the first seed of schedule_sweep
CAP = 0.499 / MU  # the largest stepsize the greedy rule considers
LN2 = math.log(2.0)
SUBSTRATES = {"logistic": make_logistic_pool, "quad": make_quadratic}
FILE_SUFFIX = {"logistic": "logistic", "quad": "quadratic"}


def predictor(st, eta):
    """F(eta): the predicted next empirical-Bernstein envelope at the engine state st."""
    mu = MU
    g2, lam_hat = st["g2_hat"], st["lam_hat"]
    alpha, b, R = st["alpha"], st["b"], st["R_eb"]
    Ng, Web, Bw, log2A, I0w, G = (st["Ng_eb"], st["Web"], st["Bw_eb"], st["log2A"], st["I0w_eb"], st["G"])
    a = 1.0 - 2.0 * mu * eta
    l2A = log2A - math.log2(a)
    Ng2 = a * Ng + eta * eta * g2
    Web2 = a * a * Web + 4.0 * b * eta * eta * lam_hat * R
    Bw2 = max(a * Bw, 2.0 * G * eta * math.sqrt(max(R, 0.0)))
    return a * I0w + Ng2 + eb_B_ratio(Web2, Bw2, l2A, b, alpha)


def F_vec(st, eta):
    """F(eta) for an array of stepsizes, from the same expression as predictor."""
    mu = MU
    a = 1.0 - 2.0 * mu * eta
    l2A = st["log2A"] - np.log2(a)
    Ng2 = a * st["Ng_eb"] + eta * eta * st["g2_hat"]
    Web2 = a * a * st["Web"] + 4.0 * st["b"] * eta * eta * st["lam_hat"] * st["R_eb"]
    Bw2 = np.maximum(a * st["Bw_eb"], 2.0 * st["G"] * eta * math.sqrt(max(st["R_eb"], 0.0)))
    log2V = np.where(Web2 > 0, np.log2(np.where(Web2 > 0, Web2, 1.0)) + 2.0 * l2A, -1.0)
    log2B = np.where(Bw2 > 0, np.log2(np.where(Bw2 > 0, Bw2, 1.0)) + l2A, -1.0)
    k = np.where(log2V > 0, np.maximum(0, np.ceil(log2V)), 0.0)
    ell = np.where(log2B > 0, np.maximum(0, np.ceil(log2B)), 0.0)
    gam = math.log(1.0 / st["alpha"]) + np.log((k + 1) * (k + 2)) + np.log((ell + 1) * (ell + 2))
    invA = np.exp(-l2A * LN2)
    sq = np.where(log2V > 0, np.sqrt(np.maximum(Web2, 0) * gam), invA * np.sqrt(gam))
    lin = np.where(log2B > 0, Bw2 * gam, invA * gam)
    return a * st["I0w_eb"] + Ng2 + (2.0 * sq + 2.0 * lin) / st["b"]


def gamma_of(st, eta):
    """The stitching factor of F at eta."""
    a = 1.0 - 2.0 * MU * eta
    l2A = st["log2A"] - math.log2(a)
    Web2 = a * a * st["Web"] + 4.0 * st["b"] * eta * eta * st["lam_hat"] * st["R_eb"]
    Bw2 = max(a * st["Bw_eb"], 2.0 * st["G"] * eta * math.sqrt(max(st["R_eb"], 0.0)))
    k = max(0, math.ceil(math.log2(Web2) + 2.0 * l2A))
    ell = max(0, math.ceil(math.log2(Bw2) + l2A))
    return math.log(1.0 / st["alpha"]) + math.log((k + 1) * (k + 2)) + math.log((ell + 1) * (ell + 2))


def Fprime_piece(st, eta, gam, held):
    """dF/d eta inside one piece. gam is the piece's stitching factor.

    held says which branch of the range applies: the held range (True) or the new increment (False).
    """
    mu = MU
    a = 1.0 - 2.0 * mu * eta
    W, R, lam, b, g2 = st["Web"], st["R_eb"], st["lam_hat"], st["b"], st["g2_hat"]
    S = a * a * W + 4.0 * b * eta * eta * lam * R
    Sp = -4.0 * mu * a * W + 8.0 * b * eta * lam * R
    Bp = -2.0 * mu * st["Bw_eb"] if held else 2.0 * st["G"] * math.sqrt(max(R, 0.0))
    return (-2.0 * mu * (st["I0w_eb"] + st["Ng_eb"]) + 2.0 * eta * g2
            + np.sqrt(gam) * Sp / (b * np.sqrt(S)) + 2.0 * gam * Bp / b)


def exact_min(st):
    """The exact minimizer of F: returns (eta, F(eta), kind of candidate, number of pieces)."""
    mu = MU
    W, R, lam, b, G, Bw = st["Web"], st["R_eb"], st["lam_hat"], st["b"], st["G"], st["Bw_eb"]
    A2 = 2.0 ** (2.0 * st["log2A"])
    A1 = 2.0 ** st["log2A"]
    sqR = math.sqrt(max(R, 0.0))
    # Above eta_br the range grows with the new increment. Below it the range stays at its held value.
    eta_br = Bw / (2.0 * G * sqR + 2.0 * mu * Bw)
    pts = {CAP: "cap"}
    if 0 < eta_br < CAP:
        pts[eta_br] = "branch"
    # The variance clock is V0 + 4 b lam R A^2 s^2, where A = 2^log2A and s = eta / (1 - 2 mu eta).
    # It reaches 2^n at s = sqrt((2^n - V0) / (4 b lam R A^2)), which is eta = s / (1 + 2 mu s).
    V0 = W * A2
    n = math.ceil(math.log2(V0))
    if 2.0 ** n <= V0:
        n += 1
    while True:
        s = math.sqrt((2.0 ** n - V0) / (4.0 * b * lam * R * A2))
        eta = s / (1.0 + 2.0 * mu * s)
        if eta >= CAP:
            break
        pts[eta] = "clock_jump"
        n += 1
    # Above the branch point the range is 2 G sqrt(R) A s. It reaches 2^m at s = 2^m / (2 G sqrt(R) A).
    if eta_br < CAP:
        Bbr = Bw * A1  # the range at the branch point equals the held range
        m = math.ceil(math.log2(Bbr))
        if 2.0 ** m <= Bbr:
            m += 1
        while True:
            s = 2.0 ** m / (2.0 * G * sqR * A1)
            eta = s / (1.0 + 2.0 * mu * s)
            if eta >= CAP:
                break
            if eta > eta_br:
                pts[eta] = "range_jump"
            m += 1
    bps = sorted(pts)
    cands = []
    lo = 0.0
    for hi in bps:
        mid = math.sqrt(max(lo, hi * 1e-12) * hi) if lo > 0 else hi * 0.5
        gam = gamma_of(st, mid)
        held = mid <= eta_br
        xs = np.geomspace(max(lo, hi * 1e-12) * (1 + 1e-12), hi * (1 - 1e-12), 64)
        fp = Fprime_piece(st, xs, gam, held)
        for j in range(len(xs) - 1):
            if fp[j] < 0 <= fp[j + 1]:
                r = brentq(lambda e: Fprime_piece(st, e, gam, held), xs[j], xs[j + 1], xtol=1e-16, rtol=1e-14)
                cands.append((r, "stationary"))
        kind = pts[hi]
        # F steps up at a jump point, so a piece ends at the limit from the left.
        e_eval = hi * (1 - 1e-12) if kind in ("clock_jump", "range_jump") else hi
        cands.append((e_eval, kind))
        lo = hi
    vals = [predictor(st, e) for e, _ in cands]
    i = int(np.argmin(vals))
    return cands[i][0], vals[i], cands[i][1], len(bps)


def scan(name, T=T_FULL):
    """Follow the grid rule for T steps on one problem and return the summary written to the JSON file."""
    sub = SUBSTRATES[name]()
    base = sched_cert_greedy(MU)
    dense = np.geomspace(CAP * 1e-9, CAP, 4001)
    out = {"substrate": name, "n_states": 0, "n_hyp": 0, "first_hyp_step": None, "fail": [], "kinds": {},
           "fourcand_gap_gt_1e7": 0, "fourcand_gap_max": 0.0, "n_pieces_median": None,
           "exact_vs_dense_rel_max": 0.0}
    piece_counts, root_over_br, rad_over_br, eta_br_list, grid_gap, grid_ratio = [], [], [], [], [], []
    t0 = time.time()

    def watch(t, st):
        # Returns the grid rule's stepsize unchanged, so the run is the benchmarked one.
        eta = base(t, st)
        if st.get("g2_hat") is None:
            return eta
        out["n_states"] += 1
        V0 = st["Web"] * 2.0 ** (2.0 * st["log2A"])
        B0 = st["Bw_eb"] * 2.0 ** st["log2A"]
        if not (V0 > 1.0 and B0 > 1.0):
            return eta
        out["n_hyp"] += 1
        if out["first_hyp_step"] is None:
            out["first_hyp_step"] = t
        e_star, f_star, kind, n_pieces = exact_min(st)
        piece_counts.append(n_pieces)
        out["kinds"][kind] = out["kinds"].get(kind, 0) + 1
        Fd = F_vec(st, dense)
        fd = float(Fd.min())
        rel = (f_star - fd) / fd
        out["exact_vs_dense_rel_max"] = max(out["exact_vs_dense_rel_max"], rel)
        if rel > 1e-9:
            out["fail"].append((t, e_star, f_star, float(dense[int(np.argmin(Fd))]), fd, kind))
        # The stationary point of F on the held branch, with the stitching factor of the piece just below
        # the branch point. It is inf when dF/d eta shows no sign change on 400 log-spaced points.
        sqR = math.sqrt(max(st["R_eb"], 0.0))
        eta_br = st["Bw_eb"] / (2.0 * st["G"] * sqR + 2.0 * MU * st["Bw_eb"])
        gam_branch = gamma_of(st, eta_br * (1 - 1e-9))
        xs = np.geomspace(eta_br * 1e-6, CAP * (1 - 1e-9), 400)
        fp = Fprime_piece(st, xs, gam_branch, True)
        idx = np.where((fp[:-1] < 0) & (fp[1:] >= 0))[0]
        if len(idx):
            j = int(idx[0])
            root = brentq(lambda e: Fprime_piece(st, e, gam_branch, True), xs[j], xs[j + 1], xtol=1e-16, rtol=1e-14)
            root_over_br.append(root / eta_br)
        else:
            root_over_br.append(float("inf"))
        # mu (I0w + Ng) / g2, where I0w + Ng is the envelope without its boundary term.
        rad = MU * (st["I0w_eb"] + st["Ng_eb"]) / st["g2_hat"]
        rad_over_br.append(rad / eta_br)
        eta_br_list.append((t, eta_br, e_star))
        grid_gap.append((predictor(st, eta) - f_star) / f_star)
        grid_ratio.append(eta / e_star)
        # The four-candidate rule's excess over the exact minimum.
        e4 = closed_form_eta(st, MU)
        g4 = (predictor(st, e4) - f_star) / f_star
        out["fourcand_gap_max"] = max(out["fourcand_gap_max"], g4)
        if g4 > 1e-7:
            out["fourcand_gap_gt_1e7"] += 1
        return eta

    run_ledger(sub, T=T, b=BATCH, alpha=ALPHA, schedule=watch, mu=MU, seed=SEED, sub_side=False)
    out["n_pieces_median"] = float(np.median(piece_counts)) if piece_counts else None
    out["n_pieces_max"] = int(max(piece_counts)) if piece_counts else None
    out["wall_s"] = time.time() - t0
    out["n_fail"] = len(out["fail"])
    roots = np.array(root_over_br)
    rads = np.array(rad_over_br)
    out["root_over_br"] = {"min": float(roots.min()), "median": float(np.median(roots)), "max": float(roots.max()),
                           "n_le_1": int((roots <= 1).sum()), "n_inf": int(np.isinf(roots).sum())}
    out["radE_over_br"] = {"min": float(rads.min()), "median": float(np.median(rads)), "max": float(rads.max())}
    gaps = np.array(grid_gap)
    ratios = np.array(grid_ratio)
    out["grid_gap"] = {"max": float(gaps.max()), "median": float(np.median(gaps)),
                       "p90": float(np.quantile(gaps, 0.9)),
                       "n_gt_1e3": int((gaps > 1e-3).sum()), "n_gt_1e2": int((gaps > 1e-2).sum())}
    out["grid_ratio"] = {"min": float(ratios.min()), "median": float(np.median(ratios)),
                         "max": float(ratios.max()), "frac_above": float((ratios > 1).mean())}
    steps = np.array([x[0] for x in eta_br_list], float)
    eta_branch = np.array([x[1] for x in eta_br_list])
    eta_exact = np.array([x[2] for x in eta_br_list])
    late = steps >= 2000
    out["late_slope_eta_br"] = float(np.polyfit(np.log(steps[late]), np.log(eta_branch[late]), 1)[0])
    out["late_slope_eta_exact"] = float(np.polyfit(np.log(steps[late]), np.log(eta_exact[late]), 1)[0])
    out["mu_T_eta_exact_final"] = float(MU * steps[-1] * eta_exact[-1])
    out["fail"] = out["fail"][:10]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--substrate", choices=("logistic", "quad", "both"), default="both",
                    help="which problem to run (default: both)")
    ap.add_argument("--out-dir", type=Path, default=OUT,
                    help="where to write the JSON files (default: reproduce/output/)")
    a = ap.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    for name in ("logistic", "quad") if a.substrate == "both" else (a.substrate,):
        out = scan(name)
        path = a.out_dir / f"greedy_minimizer_scan_{FILE_SUFFIX[name]}.json"
        with path.open("w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=1)
        print(f"{name}: {out['n_hyp']} steps, {out['n_fail']} failures, {out['wall_s']:.0f} s; wrote {path}",
              flush=True)


if __name__ == "__main__":
    main()
