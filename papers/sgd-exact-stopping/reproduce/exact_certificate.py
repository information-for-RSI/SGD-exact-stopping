"""The exact certificate of the source's sub-Gaussian and empirical-Bernstein boundaries on the paper's recorded
ledger runs (nine arms: the quadratic and the logistic pool at b = 1, 32, 256; forest cover at b = 1 on the 50,000
pool, 256 and 1024).

Each arm replays the stored run step for step (substrate, seed, schedule 2/(mu(t+1)), the sampling order of the
ledger engine's run_ledger), recomputes the source's certificates and ledger components at the engine's checkpoints
(checked against the stored rows), and adds the exact certificate of each boundary: the supremum of |x_{t+1} - x|^2
over the candidates whose own ledger stays below the boundary at their own distances at every step, inside the
projection ball. Each value is a bracket. Its upper end is the supremum over the last step's constraint alone,
found by rays in the affine hull of the constraint centres (completed by an orthogonal direction when degenerate);
for the empirical-Bernstein boundary the realized second moments are first relaxed to an isotropic bound. Its lower
end is the farthest point along the same ray that satisfies every earlier step's constraint too (the running
intersection). Sub-Gaussian brackets are recorded at every checkpoint, empirical-Bernstein brackets at 36.
On forest cover the full-pool pass that feeds the curvature component is skipped, so the curvature and boundary
fields of those rows are not the ledger's; the ledger's components are in
results/forest_cover_decomposition_per_cell.jsonl.

Run surface:
  python exact_certificate.py [--workers N] [--arm NAME] [--mode full|smoke] [--no-persist]

A full run without --arm rewrites results/exact_certificate_per_cell.jsonl, which the notebooks read, after each
finished arm. Pass --no-persist to leave the stored file as it is.
"""

from __future__ import annotations

import argparse
import math
import os
import platform
import sys
import time
from pathlib import Path


import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
for _p in (HERE,):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from certificate_ledger import LogisticPool, QuadraticSub, eb_B_ratio, stitched_H_ratio  # noqa: E402
from exact_certificate_lib import (  # noqa: E402
    CandidateState, eb_B_ratio_vec, eb_bracket, exact_sup_sg_ball, stitched_H_ratio_vec,
)

MU, ALPHA = 0.1, 0.01
RADIUS = math.sqrt(2.0 / MU)
ARMS = {
    "quad_b1": ("quad", 1, 120000, 100), "quad_b32": ("quad", 32, 40000, 101),
    "quad_b256": ("quad", 256, 12000, 102), "logi_b1": ("logi", 1, 120000, 103),
    "logi_b32": ("logi", 32, 40000, 104), "logi_b256": ("logi", 256, 12000, 105),
    "cov50k_b1": ("cov50k", 1, 100000, 1001), "cov_b256": ("cov", 256, 20000, 1256),
    "cov_b1024": ("cov", 1024, 10000, 2024),
}


def load_covertype_dense() -> np.ndarray:
    """certbench_shared.load_covertype_signed(standardize="dense"), line for line: sklearn fetch_covtype, class 2 vs
    rest, the ten quantitative columns standardized, the 44 indicators left 0/1, bias appended, rows signed."""
    from sklearn.datasets import fetch_covtype
    ds = fetch_covtype(download_if_missing=False)
    Xr = ds.data.astype(np.float64)
    yr = np.where(ds.target == 2, 1.0, -1.0)
    mu_ = Xr.mean(axis=0)
    sd = Xr.std(axis=0)
    sd[sd == 0] = 1.0
    k = 10
    assert Xr.shape[1] == 54 and np.isin(Xr[:, k:], (0.0, 1.0)).all()
    Xs = Xr.copy()
    Xs[:, :k] = (Xr[:, :k] - mu_[:k]) / sd[:k]
    Xs = np.column_stack([Xs, np.ones(len(Xs))])
    A = Xs * yr[:, None]
    assert A.shape[0] == 581012
    return A


def hinge_pair_gap(A, x, alpha):
    n = A.shape[0]
    f = 0.5 * MU * float(x @ x) + float(np.mean(np.maximum(0.0, 1.0 - A @ x)))
    w = A.T @ alpha / (MU * n)
    return f - (float(np.mean(alpha)) - 0.5 * MU * float(w @ w))


def build(kind: str):
    """(substrate, R0, provenance). The synthetic constructors are those of certbench_shared.make_quadratic and
    make_logistic_pool; the forest-cover pools follow covertype_decomposition.py with the dense
    standardization of the stored rows."""
    if kind == "quad":
        return QuadraticSub(d=20, mu=MU, cond=50.0, noise_scale=1.0, seed=1, radius=RADIUS), None, {}
    if kind == "logi":
        return LogisticPool(n=2000, d=15, mu=MU, seed=3, radius=RADIUS), None, {}
    from certificate_ledger import HingePool
    import certbench_shared as cs
    if kind == "cov":
        pool, receipt = cs.build_covtype_hinge_pool(standardize="dense")
        return pool, 8.0 / MU, {"duality_gap_stored": receipt["duality_gap_stored"],
                                "duality_gap_pair": receipt["duality_gap_pair_recomputed"]}
    A = cs.load_covertype_signed(allow_download=False, standardize="dense")
    from covertype_decomposition import solve_hinge_xstar
    rng = np.random.default_rng(34215)
    idx50 = rng.choice(len(A), size=50_000, replace=False)
    A50 = np.ascontiguousarray(A[idx50])
    xs, gap = solve_hinge_xstar(A50, MU, "covertype50k")
    return HingePool(A50, MU, xs, "covertype50k"), 8.0 / MU, {"duality_gap": gap}


def replay(sub, T, b, seed, R0, ckpts, on_step, on_ckpt, with_curv=True, on_sample=None):
    """The ledger engine's loop (run_ledger, schedule sched_lsb), with hooks. Draws from the generator in the
    engine's order, so the iterates are those of the stored rows."""
    rng = np.random.default_rng(seed)
    d, G = sub.d, sub.G
    sigma2 = G * G
    if R0 is None:
        R0 = G * G / (MU * MU)
    x = np.zeros(d)
    xs = sub.xstar
    t0 = 4
    S = {"log2A": 0.0, "I0w": R0, "I0w_true": None, "Ng": 0.0, "Nwc": 0.0, "Wh": 0.0, "Wh_lat": 0.0,
         "Web": 0.0, "Web_mid": 0.0, "Web_lat": 0.0, "Wwc": 0.0, "Bw": 0.0, "Bw_lat": 0.0, "Xw": 0.0,
         "Kw": 0.0, "Pw": 0.0, "Rh": R0, "Reb": R0, "Rwc": R0}
    ck = set(ckpts)
    for t in range(1, T + 1):
        if t < t0:
            eta = min(0.499 / MU, 2.0 / (MU * (t + 1)))
            gs = sub.sample_grads(x, b, rng)
            if on_sample is not None:
                on_sample(t, x, gs, sub.project(x - eta * gs.mean(axis=0)))
            x = sub.project(x - eta * gs.mean(axis=0))
            continue
        eta = float(min(0.4999 / MU, max(1e-12, 2.0 / (MU * (t + 1)))))
        a = 1.0 - 2.0 * MU * eta
        Zt = float((x - xs) @ (x - xs))
        if S["I0w_true"] is None:
            S["I0w_true"] = Zt
        gs = sub.sample_grads(x, b, rng)
        gbar = gs.mean(axis=0)
        gn2 = float(gbar @ gbar)
        direction = xs - x
        if with_curv:  # the engine's curvature slack needs f and <grad f, x* - x> (a full-pool pass per step)
            f_x, dirgrad = sub.f_and_dirgrad(x, direction)
            D_t = f_x - sub.f_star
            Bgm = sub.f_star - f_x - dirgrad
            kappa = 2.0 * eta * (D_t + Bgm - MU * Zt)
            noise_dir = float(direction @ gbar) - dirgrad
        else:
            kappa = noise_dir = 0.0
        y = x - eta * gbar
        x_next = sub.project(y)
        if on_sample is not None:
            on_sample(t, x, gs, x_next)
        P_t = float((y - xs) @ (y - xs)) - float((x_next - xs) @ (x_next - xs))
        if b > 1:
            GG = gs.T @ gs
            lam_max = float(np.linalg.eigvalsh(GG / b).max())
            dq = gs @ direction
            Sig_dir = float(dq @ dq) / b
        else:
            GG = np.outer(gbar, gbar)
            lam_max = gn2
            Sig_dir = float(gbar @ direction) ** 2
        S["log2A"] -= math.log2(a)
        for k in ("I0w", "I0w_true"):
            S[k] *= a
        S["Ng"] = a * S["Ng"] + eta * eta * gn2
        S["Nwc"] = a * S["Nwc"] + eta * eta * sigma2
        S["Wh"] = a * a * S["Wh"] + (sigma2 / b) * eta * eta * S["Rh"]
        S["Wh_lat"] = a * a * S["Wh_lat"] + (sigma2 / b) * eta * eta * Zt
        S["Web"] = a * a * S["Web"] + 4.0 * b * eta * eta * lam_max * S["Reb"]
        S["Web_mid"] = a * a * S["Web_mid"] + 4.0 * b * eta * eta * lam_max * Zt
        S["Web_lat"] = a * a * S["Web_lat"] + 4.0 * b * eta * eta * Sig_dir
        S["Wwc"] = a * a * S["Wwc"] + (sigma2 / b) * eta * eta * S["Rwc"]
        S["Bw"] = max(a * S["Bw"], 2.0 * G * eta * math.sqrt(max(S["Reb"], 0.0)))
        S["Bw_lat"] = max(a * S["Bw_lat"], 2.0 * G * eta * math.sqrt(Zt))
        S["Xw"] = a * S["Xw"] + 2.0 * eta * noise_dir
        S["Kw"] = a * S["Kw"] + kappa
        S["Pw"] = a * S["Pw"] + P_t
        log2A = S["log2A"]
        Uh = S["I0w"] + S["Ng"] + 4.0 * stitched_H_ratio(S["Wh"], log2A, ALPHA)
        Ueb = S["I0w"] + S["Ng"] + eb_B_ratio(S["Web"], S["Bw"], log2A, b, ALPHA)
        Uwc = S["I0w"] + S["Nwc"] + 4.0 * stitched_H_ratio(S["Wwc"], log2A, ALPHA)
        on_step(t, a, eta, gs, GG, x, y, x_next)
        if on_ckpt is not None and t in ck:
            on_ckpt(t, x_next, Uh, Ueb, Uwc, S)
        S["Rh"], S["Reb"], S["Rwc"] = Uh, Ueb, Uwc
        x = x_next


class History:
    """Per-step data of the run, enough to evaluate every earlier step's candidate constraint at any points, fully
    vectorized over steps: ell_tau(x) from stored coefficients, the clocks by decayed cumulative sums, the range by a
    decayed cumulative maximum."""

    def __init__(self, T: int, d: int, b: int, eb_full: bool):
        n = T + 1
        self.n, self.d, self.b = 0, d, b
        self.l2 = np.zeros(n)            # log2 A_tau
        self.eta = np.zeros(n)
        self.xs = np.zeros((n, d))       # x_tau
        self.p = np.zeros((n, d))        # x_{tau+1}
        self.iota = np.zeros(n)
        self.N = np.zeros(n)
        self.pi0 = np.zeros(n)
        self.pi1 = np.zeros((n, d))
        self.eb_full = eb_full
        if eb_full:
            self.S = np.zeros((n, d, d))  # sum_i g_i g_i'
        else:
            self.g = np.zeros((n, d))     # the single gradient (b = 1)

    def add(self, st, eta, x, GGraw, g1):
        j = self.n
        self.l2[j], self.eta[j], self.xs[j], self.p[j] = st.log2A, eta, x, st.p
        self.iota[j], self.N[j], self.pi0[j], self.pi1[j] = st.iota, st.N, st.pi0, st.pi1
        if self.eb_full:
            self.S[j] = GGraw
        else:
            self.g[j] = g1
        self.n += 1


def running_max_F(H: History, P: np.ndarray, upto: int, x_t0, sigma2, G, chunk: int = 16):
    """max over steps tau < upto of the sub-Gaussian and empirical-Bernstein constraints at the points P, and the
    ball. Returns (F_sg, F_eb), each of length len(P)."""
    out_sg, out_eb = np.empty(len(P)), np.empty(len(P))
    l2 = H.l2[:upto]
    sc = np.exp2(2.0 * (l2 - l2[-1]))      # (A_s/A_last)^2, overflow-safe
    sc1 = np.exp2(l2 - l2[-1])             # A_s/A_last
    for i in range(0, len(P), chunk):
        X = P[i:i + chunk]
        XX = np.einsum("ij,ij->i", X, X)
        xs, eta = H.xs[:upto], H.eta[:upto]
        dist2 = np.maximum(0.0, (np.einsum("ij,ij->i", xs, xs)[:, None] - 2.0 * xs @ X.T + XX[None, :]))
        # sub-Gaussian clock at tau: (sigma^2/b) sum_{s<=tau} (A_s/A_tau)^2 eta_s^2 |x_s - x|^2
        csum = np.cumsum(sc[:, None] * (sigma2 / H.b) * (eta * eta)[:, None] * dist2, axis=0)
        Wsg = csum / sc[:, None]
        # empirical-Bernstein clock at tau: 4 sum_s (A_s/A_tau)^2 eta_s^2 sum_i <g_i, x_s - x>^2
        if H.eb_full:
            D = xs[:, None, :] - X[None, :, :]                       # (tau, k, d)
            q = np.einsum("tkd,tde,tke->tk", D, H.S[:upto], D)
        else:
            q = (np.einsum("td,td->t", H.g[:upto], xs)[:, None] - H.g[:upto] @ X.T) ** 2
        Web = np.cumsum(sc[:, None] * 4.0 * (eta * eta)[:, None] * q, axis=0) / sc[:, None]
        # range at tau: max_{s<=tau} (A_s/A_tau) 2 G eta_s |x_s - x|
        B = np.maximum.accumulate(sc1[:, None] * 2.0 * G * eta[:, None] * np.sqrt(dist2), axis=0) / sc1[:, None]
        pp = H.p[:upto]
        dpx = np.einsum("ij,ij->i", pp, pp)[:, None] - 2.0 * pp @ X.T + XX[None, :]
        d0 = float(x_t0 @ x_t0) - 2.0 * (X @ x_t0) + XX
        ell = (dpx - H.iota[:upto, None] * d0[None, :] - H.N[:upto, None] + H.pi0[:upto, None]
               - 2.0 * (H.pi1[:upto] @ X.T))
        L2 = l2[:, None]  # one log2 A per row (step)
        Fsg = np.max(ell - 4.0 * stitched_H_ratio_vec(Wsg, L2, ALPHA), axis=0)
        Feb = np.max(ell - eb_B_ratio_vec(Web, B, L2, H.b, ALPHA), axis=0)
        out_sg[i:i + chunk], out_eb[i:i + chunk] = Fsg, Feb
    ball = np.einsum("ij,ij->i", P, P) > RADIUS * RADIUS
    out_sg[ball] = np.inf
    out_eb[ball] = np.inf
    return out_sg, out_eb


def intersection_lower(H, upto, p, x_top, xstar, kind, x_t0, sigma2, G, n1=160, n2=160):
    """An exact lower bound on sup over the running intersection: the farthest point of the intersection along the
    ray from p through x_top (two vectorized scans), or else along the segment from x* (inside on the run) to x_top.
    Returns (value, point, route)."""
    k = 0 if kind == "sg" else 1
    e = x_top - p
    r_top = float(np.linalg.norm(e))
    if r_top > 0:
        e = e / r_top
        rs = np.linspace(0.0, r_top, n1)
        F = running_max_F(H, p[None, :] + rs[:, None] * e[None, :], upto, x_t0, sigma2, G)[k]
        ok = np.nonzero(F < 0)[0]
        if len(ok):
            j = int(ok.max())
            lo, hi = rs[j], rs[min(j + 1, n1 - 1)]
            if hi > lo:
                rs2 = np.linspace(lo, hi, n2)
                F2 = running_max_F(H, p[None, :] + rs2[:, None] * e[None, :], upto, x_t0, sigma2, G)[k]
                ok2 = np.nonzero(F2 < 0)[0]
                lo = rs2[int(ok2.max())] if len(ok2) else lo
            return lo * lo, p + lo * e, "ray"
    lam = np.linspace(0.0, 1.0, n1)
    pts = xstar[None, :] + lam[:, None] * (x_top - xstar)[None, :]
    F = running_max_F(H, pts, upto, x_t0, sigma2, G)[k]
    ok = np.nonzero(F < 0)[0]
    if not len(ok):
        return float("nan"), None, "none"
    xb = pts[int(ok.max())]
    return float((xb - p) @ (xb - p)), xb, "segment"


def run_arm(arm: str, smoke: bool = False, n_eb: int = 36, n_run: int = 60, n_dirs: int = 20000) -> dict:
    args = argparse.Namespace(arm=arm, smoke=smoke, n_eb=n_eb, n_run=n_run, n_dirs=n_dirs)
    kind, b, T, seed = ARMS[args.arm]
    if args.smoke:
        T = min(T, 600)
    t_start = time.time()
    sub, R0, prov = build(kind)
    d, G = sub.d, sub.G
    sigma2 = G * G
    R0_eff = G * G / (MU * MU) if R0 is None else R0
    t0 = 4
    ckpts = sorted(set(np.unique(np.geomspace(t0, T, 220).astype(int))) | {T})
    pick = lambda n: {ckpts[i] for i in  # noqa: E731
                      set(np.unique(np.geomspace(1, len(ckpts), n).astype(int) - 1)) | {len(ckpts) - 1}}
    ck_eb, ck_run = pick(args.n_eb), pick(args.n_run) | pick(args.n_eb)
    rows = []
    holder = {}
    hist = History(T, d, b, eb_full=(b > 1))

    def on_step(t, a, eta, gs, GG, x, y, x_next):
        st = holder.get("st")
        if st is None:
            st = holder["st"] = CandidateState(d, x, sigma2, b, G, track_eb=True, capacity=T + 1)
        gbar = gs.mean(axis=0)
        st.log2A -= math.log2(a)
        st.iota *= a
        st.N = a * st.N + eta * eta * float(gbar @ gbar)
        st.pi0 = a * st.pi0 + (float(y @ y) - float(x_next @ x_next))
        st.pi1 = a * st.pi1 + (y - x_next)
        a2 = a * a
        st.w0 = a2 * st.w0 + eta * eta
        st.w1 = a2 * st.w1 + eta * eta * x
        st.w2 = a2 * st.w2 + eta * eta * float(x @ x)
        q = gs @ x
        GGraw = GG if gs.shape[0] > 1 else np.outer(gs[0], gs[0])  # sum_i g_i g_i'
        st.M = a2 * st.M + 4.0 * eta * eta * GGraw
        st.v = a2 * st.v + 4.0 * eta * eta * (gs.T @ q)
        st.c = a2 * st.c + 4.0 * eta * eta * float(q @ q)
        st.r_l2[st.k] = st.log2A
        st.r_eta[st.k] = eta
        st.r_x[st.k] = x
        st.k += 1
        st.p = x_next.copy()
        hist.add(st, eta, x, GGraw if b > 1 else None, gs[0] if b == 1 else None)

    def on_ckpt(t, x_next, Uh, Ueb, Uwc, S):
        st = holder["st"]
        xs = sub.xstar
        log2A = S["log2A"]
        Zn = float((x_next - xs) @ (x_next - xs))
        bnd_h_lat = 4.0 * stitched_H_ratio(S["Wh_lat"], log2A, ALPHA)
        eb_lat = eb_B_ratio(S["Web_lat"], S["Bw_lat"], log2A, b, ALPHA)
        eb_mid = eb_B_ratio(S["Web_mid"], S["Bw_lat"], log2A, b, ALPHA)
        row = {"t": t, "Z_next": Zn, "Uh": Uh, "Ueb": Ueb, "Uwc": Uwc,
               "S_init": S["I0w"] - S["I0w_true"], "S_curv": S["Kw"], "S_proj": S["Pw"],
               "S_obs_h": 4.0 * stitched_H_ratio(S["Wh"], log2A, ALPHA) - bnd_h_lat, "S_bnd_h": bnd_h_lat - S["Xw"],
               "S_obs_env_eb": eb_B_ratio(S["Web"], S["Bw"], log2A, b, ALPHA) - eb_mid,
               "S_obs_dir_eb": eb_mid - eb_lat, "S_bnd_eb": eb_lat - S["Xw"], "log2A": log2A,
               "bnd_h_lat": bnd_h_lat, "bnd_eb_lat": eb_lat, "Xw": S["Xw"]}
        ell_star = float(st.ell(xs[None, :])[0])
        row["ident_ell_xstar"] = abs(ell_star - (S["Xw"] - S["Kw"])) / max(abs(S["Xw"] - S["Kw"]), 1e-300)
        row["F_sg_xstar"] = float(st.F_sg(xs[None, :], ALPHA)[0])  # -(curvature + boundary), ratio form
        row["F_eb_xstar"] = ell_star - eb_B_ratio(S["Web_lat"], S["Bw_lat"], log2A, b, ALPHA)
        t1 = time.time()
        val, xt = exact_sup_sg_ball(st, ALPHA, RADIUS, n_dirs=args.n_dirs)
        row["exact_sg_upper"] = val  # the supremum over the time-t constraint: >= the exact certificate
        row["exact_sg_s"] = time.time() - t1
        if xt is not None:
            dxt = st.x_t0 - xt
            init_x = st.iota * (R0_eff - float(dxt @ dxt))
            proj_x = st.pi0 - 2.0 * float(xt @ st.pi1)
            Wx = float(st.W_sg(xt[None, :])[0])
            subst_x = 4.0 * stitched_H_ratio(S["Wh"], log2A, ALPHA) - 4.0 * stitched_H_ratio(Wx, log2A, ALPHA)
            row.update({"sg_split_init": init_x, "sg_split_proj": proj_x, "sg_split_subst": subst_x,
                        "sg_split_resid": (Uh - val) - (init_x + proj_x + subst_x),
                        "sg_max_norm": float(np.linalg.norm(xt))})
        upto = hist.n
        if t in ck_run and xt is not None:
            t1 = time.time()
            F_sg, _ = running_max_F(hist, xt[None, :], upto, st.x_t0, sigma2, G)
            row["sg_running_max_F_at_upper"] = float(F_sg[0])
            if F_sg[0] < 0:
                row["exact_sg_lower"], row["sg_lower_route"] = val, "upper-maximizer"
            else:
                lo, xl, route = intersection_lower(hist, upto, st.p, xt, xs, "sg", st.x_t0, sigma2, G)
                row["exact_sg_lower"], row["sg_lower_route"] = lo, route
            row["sg_running_s"] = time.time() - t1
        if t in ck_eb:
            t1 = time.time()
            ub, lb1, xl = eb_bracket(st, ALPHA, RADIUS)
            row.update({"exact_eb_upper": ub, "exact_eb_lower_single": lb1})
            if xl is not None:
                _, F_eb = running_max_F(hist, xl[None, :], upto, st.x_t0, sigma2, G)
                row["eb_running_max_F_at_lower"] = float(F_eb[0])
                if F_eb[0] < 0:
                    row["exact_eb_lower"], row["eb_lower_route"] = lb1, "single-maximizer"
                else:
                    lo, _, route = intersection_lower(hist, upto, st.p, xl, xs, "eb", st.x_t0, sigma2, G)
                    row["exact_eb_lower"], row["eb_lower_route"] = lo, route
            row["exact_eb_s"] = time.time() - t1
        rows.append(row)

    # On forest cover the full-pool pass per step costs most of the run; it only feeds S_curv, S_bnd_* and Xw,
    # which the stored rows hold. Curvature plus boundary together is -F_t(x*), computed without it.
    replay(sub, T, b, seed, R0, ckpts, on_step, on_ckpt, with_curv=(kind in ("quad", "logi")))
    # x* in the running intersection at the horizon (the event holds on this run)
    F_sg_star, F_eb_star = running_max_F(hist, sub.xstar[None, :], hist.n, holder["st"].x_t0, sigma2, G)
    out = {"arm": args.arm, "kind": kind, "b": b, "T": T, "seed": seed, "d": d, "G": G, "R0": R0_eff,
           "alpha": ALPHA, "mu": MU, "radius": RADIUS, "smoke": args.smoke, "n_dirs": args.n_dirs,
           "xstar_running_max_F": {"sg": float(F_sg_star[0]), "eb": float(F_eb_star[0])},
           "provenance": {k: (v if isinstance(v, (int, float, str)) else str(v)) for k, v in prov.items()},
           "wall_s": time.time() - t_start,
           "python": platform.python_version(), "numpy": np.__version__, "rows": rows}
    fin = rows[-1]
    print(f"{args.arm}: T={T} b={b} d={d} wall {out['wall_s']:.0f}s | horizon Z={fin['Z_next']:.4e} "
          f"Uh={fin['Uh']:.4e} exact_sg=[{fin.get('exact_sg_lower', float('nan')):.4e}, {fin['exact_sg_upper']:.4e}] "
          f"Ueb={fin['Ueb']:.4e} exact_eb=[{fin.get('exact_eb_lower', float('nan')):.4e}, "
          f"{fin.get('exact_eb_upper', float('nan')):.4e}]", flush=True)
    meas = {k: out[k] for k in ("d", "G", "R0", "alpha", "mu", "radius", "n_dirs", "xstar_running_max_F",
                                 "provenance", "wall_s", "python", "numpy")}
    meas["horizon"] = fin
    return {"cell_id": f"{arm}_T{T}_seed{seed}", "config": {"arm": arm, "kind": kind, "b": b, "T": T, "seed": seed},
            "exit_status": "ok", "measurements": meas, "wall_s": float(out["wall_s"]), "trajectory": rows}


EID, PID = "exact_certificate", "certificate_slack"
RES = HERE.parent / "results"


def main():
    import re
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--arm", default=None, help="one arm of ARMS (default: all nine)")
    ap.add_argument("--mode", choices=("full", "smoke"), default="full")
    ap.add_argument("--no-persist", action="store_true")
    a = ap.parse_args()
    if a.arm is not None and a.arm not in ARMS:
        ap.error(f"--arm must be one of {sorted(ARMS)}")
    smoke = a.mode == "smoke"
    names = [a.arm] if a.arm else ["cov_b1024", "cov_b256", "cov50k_b1", "quad_b1", "logi_b1", "quad_b32",
                                   "logi_b32", "quad_b256", "logi_b256"]
    from persist_rows import persist_per_cell
    cells = []

    def persist():
        if not a.no_persist:
            tok = a.arm if a.arm and re.fullmatch(r"[a-z0-9][a-z0-9_]{0,31}", a.arm) else None
            res = persist_per_cell(EID, PID, cells, RES, mode="smoke" if smoke else "production", arm=tok)
            print(f"persisted {res.row_count} rows to {res.local_path}", flush=True)

    kw = dict(smoke=smoke, n_eb=6 if smoke else 36, n_run=6 if smoke else 60, n_dirs=2000 if smoke else 20000)
    if a.workers > 1 and len(names) > 1:
        import multiprocessing as mp
        with mp.get_context("fork").Pool(min(a.workers, len(names))) as pool:
            for cell in pool.imap_unordered(_run_one, [(n, kw) for n in names]):
                cells.append(cell)
                persist()
    else:
        for n in names:
            cells.append(run_arm(n, **kw))
            persist()


def _run_one(args):
    name, kw = args
    return run_arm(name, **kw)


if __name__ == "__main__":
    main()
