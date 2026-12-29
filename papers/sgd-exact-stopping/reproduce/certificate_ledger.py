"""certificate_ledger - Exact slack ledger for trajectory-adaptive SGD stopping certificates.

Anchor: arXiv:2608.25551 (Aolaritei, Levy, Bach, Jordan 2026) constructs
fully observable anytime-valid upper confidence sequences for projected SGD
on mu-strongly-convex objectives -- last-iterate squared distance
Z_{t+1} = ||x_{t+1}-x*||^2 and weighted-average suboptimality
f(xbar_t)-f(x*) -- and reports that a considerable gap remains between
these certificates and the truth in its experiments where the truth is
available (its Section 5.7).  This experiment replaces every inequality in
their derivation chain by an identity plus a named slack and measures each
slack along the trajectory:

  distance side:  Uhat - Z = initialization + curvature + projection
                             + substitution (the certified envelope in
                               place of the true distance inside the
                               boundary)
                             + directional (EB only; the spectral
                               relaxation)
                             + boundary (the concentration boundary net of
                               the realized noise martingale)
  suboptimality side: adds Jensen (averaging), t/(t+1) rounding, the
    dropped terminal distance term (mu/4) t(t+1) Z_{t+1}, and the Bregman
    excess sum_s s (B_s - (mu/2) Z_s).

The distance-side recursions are computed in "ratio form" (each cumulative
quantity carried divided by A_t, or by A_t^2 for the variance clocks, with
log2 A_t tracked separately), so constant and other slowly-decaying
stepsize schedules never overflow there.  The suboptimality-side sums are
absolute.  main() records the ledger residual and final certificates of
one short reference run (the ridge-logistic pool, T=3000, b=1, seed 11)
under "cross_check".  smoke_test.py re-runs it and compares its final
certificates with the values stored in results/certificate_ledger_summary.json.

Main() runs the synthetic substrates (anisotropic ball-projected quadratic;
finite-pool ridge logistic), b in {1, 32, 256}, and produces:
  - identity-residual table (max over each run's recorded checkpoints, about
    200 log-spaced steps and the horizon; must sit at the float64 floor),
  - stacked slack-share trajectories for sub-Gaussian distance, empirical
    Bernstein distance and sub-Gaussian suboptimality, above a row of
    distance levels (the worst-case, H and EB certificates, and the truth),
  - the self-inflation panel: measured substitution slack vs the
    sqrt(Vhat/V)-law prediction derived from the ledger.

Pure numpy. CPU only, ~minutes. Writes certificate_ledger_results.json and draft
figures certificate-slack-shares.{pdf,png} and certificate-self-inflation.{pdf,png}
to reproduce/output/. The paper's figures in figures/ come from the notebooks,
and this script leaves them as they are.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

if __name__ == "__main__":
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

OUT_FIG_DIR = (Path(__file__).resolve().parent / "output").resolve()

OKABE_ITO = {
    "orange": "#E69F00",
    "skyblue": "#56B4E9",
    "bluishgreen": "#009E73",
    "yellow": "#F0E442",
    "blue": "#0072B2",
    "vermillion": "#D55E00",
    "reddishpurple": "#CC79A7",
    "black": "#000000",
    "grey": "#7F7F7F",
}


# ----------------------------------------------------------------------------
# Anchor boundary functions (their eqs (12)-(13) and (29)-(32)), ratio form
# ----------------------------------------------------------------------------

def _log_H_factor(log2_v: float, alpha: float) -> float:
    """log(1/alpha) + log((m+1)(m+2)) with m = ceil(max(log2 v, 0))."""
    m = max(0, math.ceil(log2_v)) if log2_v > 0 else 0
    return math.log(1.0 / alpha) + math.log((m + 1) * (m + 2))


def stitched_H_ratio(W: float, log2A: float, alpha: float) -> float:
    """H_alpha(V) / A  with V = W * A^2 (W = V/A^2 >= 0), overflow-safe.

    If V < 1 the anchor floors V_eff = 1, i.e. H/A = sqrt(factor)/A.
    """
    if W <= 0.0:
        return math.exp(-log2A * math.log(2.0)) * math.sqrt(
            _log_H_factor(0.0, alpha))
    log2V = math.log2(W) + 2.0 * log2A
    if log2V <= 0.0:  # V_eff = 1
        return math.exp(-log2A * math.log(2.0)) * math.sqrt(
            _log_H_factor(0.0, alpha))
    return math.sqrt(W * _log_H_factor(log2V, alpha))


def eb_B_ratio(W: float, Bw: float, log2A: float, b: int, alpha: float) -> float:
    """B_alpha(V, B)/(b A) with V = W A^2, B = Bw A, overflow-safe."""
    log2V = (math.log2(W) + 2.0 * log2A) if W > 0 else -1.0
    log2B = (math.log2(Bw) + log2A) if Bw > 0 else -1.0
    k = max(0, math.ceil(log2V)) if log2V > 0 else 0
    ell = max(0, math.ceil(log2B)) if log2B > 0 else 0
    gam = (math.log(1.0 / alpha) + math.log((k + 1) * (k + 2))
           + math.log((ell + 1) * (ell + 2)))
    invA = math.exp(-log2A * math.log(2.0))
    sqrt_term = math.sqrt(W * gam) if log2V > 0 else invA * math.sqrt(gam)
    lin_term = Bw * gam if log2B > 0 else invA * gam
    return (2.0 * sqrt_term + 2.0 * lin_term) / b


# ----------------------------------------------------------------------------
# Substrates: exact x*, full-objective + directional-gradient pool passes
# ----------------------------------------------------------------------------

class QuadraticSub:
    """f(x) = 1/2 (x - x*)' Hess (x - x*); bounded noise; ball projection."""

    def __init__(self, d: int, mu: float, cond: float, noise_scale: float,
                 seed: int, radius: float):
        rng = np.random.default_rng(seed)
        eigs = np.geomspace(mu, mu * cond, d)
        Q, _ = np.linalg.qr(rng.standard_normal((d, d)))
        self.H = 0.5 * ((Q * eigs) @ Q.T + ((Q * eigs) @ Q.T).T)
        self.mu, self.d, self.radius = mu, d, radius
        self.xstar = rng.standard_normal(d) / math.sqrt(d)
        assert np.linalg.norm(self.xstar) < radius
        self.f_star = 0.0
        self.noise_scale = noise_scale
        lam = float(np.linalg.eigvalsh(self.H).max())
        self.G = lam * (radius + float(np.linalg.norm(self.xstar))) + noise_scale
        self.name = f"quad(cond={cond:g})"

    def f_and_dirgrad(self, x, direction):
        dx = x - self.xstar
        g = self.H @ dx
        return 0.5 * float(dx @ g), float(g @ direction)

    def f(self, x):
        dx = x - self.xstar
        return 0.5 * float(dx @ (self.H @ dx))

    def sample_grads(self, x, b, rng):
        v = rng.standard_normal((b, self.d))
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        amp = rng.uniform(0.0, 1.0, size=(b, 1))
        return (self.H @ (x - self.xstar))[None, :] + self.noise_scale * amp * v

    def project(self, y):
        n = np.linalg.norm(y)
        return y if n <= self.radius else y * (self.radius / n)


class LogisticPool:
    """Finite-pool ridge logistic; sampling with replacement (anchor protocol)."""

    def __init__(self, n: int, d: int, mu: float, seed: int, radius: float):
        rng = np.random.default_rng(seed)
        w_true = rng.standard_normal(d)
        Z = rng.standard_normal((n, d)) / math.sqrt(d)
        yv = np.where(rng.uniform(size=n)
                      < 1.0 / (1.0 + np.exp(-(Z @ w_true) * 3.0)), 1.0, -1.0)
        self.A = Z * yv[:, None]
        self.mu, self.n, self.d, self.radius = mu, n, d, radius
        self.M = float(np.max(np.linalg.norm(self.A, axis=1)))
        self.G = math.sqrt(2.0 * mu) + self.M
        self.xstar = self._newton()
        self.f_star = self.f(self.xstar)
        self.name = f"logistic(n={n})"

    def _newton(self):
        x = np.zeros(self.d)
        for _ in range(100):
            m = self.A @ x
            with np.errstate(over="ignore"):
                p = 1.0 / (1.0 + np.exp(m))
            g = self.mu * x - self.A.T @ p / self.n
            w = p * (1.0 - p)
            Hm = self.mu * np.eye(self.d) + (self.A * w[:, None]).T @ self.A / self.n
            x = x - np.linalg.solve(Hm, g)
            if np.linalg.norm(g) < 1e-15:
                break
        return x

    def f(self, x):
        return (0.5 * self.mu * float(x @ x)
                + float(np.mean(np.logaddexp(0.0, -(self.A @ x)))))

    def f_and_dirgrad(self, x, direction):
        m = self.A @ x
        md = self.A @ direction
        with np.errstate(over="ignore"):
            p = 1.0 / (1.0 + np.exp(m))
        fval = 0.5 * self.mu * float(x @ x) + float(np.mean(np.logaddexp(0.0, -m)))
        dg = self.mu * float(x @ direction) - float(p @ md) / self.n
        return fval - self.f_star + self.f_star, dg  # keep raw f; caller subtracts

    def sample_grads(self, x, b, rng):
        idx = rng.integers(0, self.n, size=b)
        Ai = self.A[idx]
        with np.errstate(over="ignore"):
            p = 1.0 / (1.0 + np.exp(Ai @ x))
        return self.mu * x[None, :] - Ai * p[:, None]

    def project(self, y):
        n = np.linalg.norm(y)
        return y if n <= self.radius else y * (self.radius / n)


class HingePool:
    """Finite-pool primal SVM: f(x) = mu/2 ||x||^2 + mean_i max(0, 1 - a_i'x).

    The anchor's own experimental objective (their Sec 5.1).  a_i = rows
    (label-signed, bias-appended, standardized upstream).  Subgradient
    selection 1{1 - a'x >= 0} matches their g_t definition.  x* must be
    supplied (solved upstream to certified duality gap).
    """

    def __init__(self, A: np.ndarray, mu: float, xstar: np.ndarray, name: str):
        self.A = np.ascontiguousarray(A)
        self.mu, self.n, self.d = mu, A.shape[0], A.shape[1]
        self.radius = math.sqrt(2.0 / mu)
        self.M = float(np.max(np.linalg.norm(A, axis=1)))
        self.G = math.sqrt(2.0 * mu) + self.M
        self.xstar = xstar
        self.f_star = self.f(xstar)
        self.name = name

    def f(self, x):
        m = self.A @ x
        return (0.5 * self.mu * float(x @ x)
                + float(np.mean(np.maximum(0.0, 1.0 - m))))

    def f_and_dirgrad(self, x, direction):
        both = self.A @ np.column_stack([x, direction])
        m, md = both[:, 0], both[:, 1]
        active = m <= 1.0  # 1 - m >= 0
        fval = 0.5 * self.mu * float(x @ x) + float(np.mean(np.maximum(0.0, 1.0 - m)))
        dg = self.mu * float(x @ direction) - float(md @ active) / self.n
        return fval, dg

    def sample_grads(self, x, b, rng):
        idx = rng.integers(0, self.n, size=b)
        Ai = self.A[idx]
        act = (Ai @ x) <= 1.0
        return self.mu * x[None, :] - Ai * act[:, None]

    def project(self, y):
        n = np.linalg.norm(y)
        return y if n <= self.radius else y * (self.radius / n)


# ----------------------------------------------------------------------------
# Schedules (predictable: may read only the engine's F_{t-1} state)
# ----------------------------------------------------------------------------

def sched_classic(mu):
    return lambda t, st: 1.0 / (mu * t)


def sched_lsb(mu):
    return lambda t, st: 2.0 / (mu * (t + 1))


def sched_constant(mu, frac=0.4):
    return lambda t, st: frac / mu * 1.0  # frac < 0.5 keeps 1 - 2 mu eta > 0


def sched_intrinsic(mu, cap_frac=0.499):
    """Intrinsic-time schedule shape: eta ~ cap/sqrt(1 + sum_{s<t} ||g_s||^2).

    The clock is the unweighted realized quadratic accumulation, so the
    schedule is the square-root stepsize of global AdaGrad. It is
    predictable because the sum stops at t-1.
    """
    def f(t, st):
        cap = cap_frac / mu
        v = st.get("g2_cum", 0.0)
        return min(cap, cap / math.sqrt(1.0 + v))
    return f


def sched_cert_greedy(mu, n_grid=40, cap_frac=0.499):
    """Certificate-greedy: minimize the predicted next EB distance envelope."""
    def f(t, st):
        cap = cap_frac / mu
        if "greedy_grid" not in st:
            st["greedy_grid"] = np.geomspace(cap * 1e-4, cap, n_grid)
        g2 = st.get("g2_hat", None)
        if g2 is None:
            return cap
        lam_hat = st.get("lam_hat", g2)
        alpha, b, R = st["alpha"], st["b"], st["R_eb"]
        Ng, Web, Bw, log2A, I0w, G = (st["Ng_eb"], st["Web"], st["Bw_eb"],
                                      st["log2A"], st["I0w_eb"], st["G"])
        best, best_eta = None, cap
        for eta in st["greedy_grid"]:
            a = 1.0 - 2.0 * mu * eta
            l2A = log2A - math.log2(a)
            Ng2 = a * Ng + eta * eta * g2
            Web2 = a * a * Web + 4.0 * b * eta * eta * lam_hat * R
            Bw2 = max(a * Bw, 2.0 * G * eta * math.sqrt(max(R, 0.0)))
            U = (a * I0w + Ng2
                 + eb_B_ratio(Web2, Bw2, l2A, b, alpha))
            if best is None or U < best:
                best, best_eta = U, eta
        return best_eta
    return f


# ----------------------------------------------------------------------------
# The ledger engine (ratio form)
# ----------------------------------------------------------------------------

@dataclass
class LedgerRun:
    t: np.ndarray
    Z_next: np.ndarray
    Uh: np.ndarray
    Ueb: np.ndarray
    Uwc: np.ndarray
    eta: np.ndarray
    # distance-side slack levels (same units as U - Z)
    S_init: np.ndarray
    S_curv: np.ndarray
    S_proj: np.ndarray
    S_obs_h: np.ndarray
    S_bnd_h: np.ndarray
    S_obs_env_eb: np.ndarray
    S_obs_dir_eb: np.ndarray
    S_bnd_eb: np.ndarray
    # sub side (only for lsb schedule)
    Uh_sub: np.ndarray | None = None
    Ueb_sub: np.ndarray | None = None
    Uwc_sub: np.ndarray | None = None
    f_gap_avg: np.ndarray | None = None
    sub_shares: dict | None = None
    ident_max_relerr: float = float("nan")
    extras: dict = field(default_factory=dict)


def run_ledger(sub, T: int, b: int, alpha: float, schedule, mu: float,
               seed: int, t0: int = 4, n_ckpt: int = 220,
               sub_side: bool = False, R0: float | None = None) -> LedgerRun:
    rng = np.random.default_rng(seed)
    d = sub.d
    G = sub.G
    sigma2 = G * G
    if R0 is None:
        R0 = G * G / (mu * mu)
    x = np.zeros(d)
    xstar, fstar = sub.xstar, sub.f_star

    ckpts = sorted(set(np.unique(np.geomspace(t0, T, n_ckpt).astype(int))) | {T})

    # --- ratio-form state (divided by A_t, the variance clocks by A_t^2; log2A tracked)
    log2A = 0.0
    I0w, I0w_true = R0, None       # R0/A, Z_{t0}/A
    Ng = Nwc = 0.0                 # grad accumulations / A
    Wh = Wh_lat = 0.0              # sub-Gaussian V/A^2 (obs, latent)
    Web = Web_mid = Web_lat = 0.0  # EB V/A^2 (obs, mid=lammax*Z, latent directional)
    Wwc = 0.0
    Bw = Bw_lat = 0.0              # EB range/A (obs, latent)
    Xw = 0.0                       # Xbar/A
    Kw = Pw = 0.0                  # sum A kappa /A, sum A P /A
    Rh = Reb = Rwc = R0            # envelopes (absolute)
    # alpha/2 copies for the sub-side distance recursion
    Rh2 = Reb2 = Rwc2 = R0
    Wh2 = Web2c = Wwc2 = 0.0
    Bw2 = 0.0
    Ng2 = 0.0
    # sub-side absolute sums
    Swt = 0.0
    xbar_num = np.zeros(d)
    sub_g = sub_g_exact = sub_wF = sub_beta = sub_P = 0.0
    Ebar = 0.0
    Vsub_h = Vsub_lat = 0.0
    Vsub_eb = Vsub_eb_mid = Vsub_eb_lat = 0.0
    Bsub = Bsub_lat = 0.0
    Vsub_wc = 0.0
    Z_t0 = None
    g2_window: list[float] = []
    lam_window: list[float] = []
    g2_cum = 0.0

    st = {"alpha": alpha, "b": b, "G": G, "log2A": log2A}
    out = {k: [] for k in ["t", "Z_next", "Uh", "Ueb", "Uwc", "eta",
                            "S_init", "S_curv", "S_proj", "S_obs_h", "S_bnd_h",
                            "S_obs_env_eb", "S_obs_dir_eb", "S_bnd_eb",
                            "Uh_sub", "Ueb_sub", "Uwc_sub", "f_gap_avg",
                            "jensen", "round", "terminal", "breg", "projS",
                            "initS", "bnd_obs_s", "bnd_noise_s",
                            "ratio_h", "ratio_eb", "obs_pred_h",
                            "Wh_lvl", "Wh_lat_lvl", "Xw_lvl", "log2A_lvl"]}
    ident_err = 0.0

    ln2 = math.log(2.0)
    for t in range(1, T + 1):
        if t < t0:
            eta = min(0.499 / mu, schedule(t, st))
            gs = sub.sample_grads(x, b, rng)
            x = sub.project(x - eta * gs.mean(axis=0))
            continue
        # predictable state exposed to schedules
        st.update({"g2_cum": g2_cum,
                   "g2_hat": (np.mean(g2_window[-50:]) if g2_window else None),
                   "lam_hat": (np.mean(lam_window[-50:]) if lam_window else None),
                   "R_eb": Reb, "Ng_eb": Ng, "Web": Web, "Bw_eb": Bw,
                   "log2A": log2A, "I0w_eb": I0w,
                   "Vhat_eb_abs": Web * math.exp(min(600.0, 2 * log2A * ln2))})
        eta = float(min(0.4999 / mu, max(1e-12, schedule(t, st))))
        a_t = 1.0 - 2.0 * mu * eta
        Zt = float((x - xstar) @ (x - xstar))
        if Z_t0 is None:
            Z_t0 = Zt
            I0w_true = Zt
        gs = sub.sample_grads(x, b, rng)
        gbar = gs.mean(axis=0)
        gn2 = float(gbar @ gbar)
        direction = xstar - x
        f_x, dirgrad = sub.f_and_dirgrad(x, direction)  # <grad f, x* - x>
        D_t = f_x - fstar
        Bgm = fstar - f_x - dirgrad                     # Bregman(x*; x_t)
        kappa = 2.0 * eta * (D_t + Bgm - mu * Zt)
        noise_dir = float(direction @ gbar) - dirgrad   # <x*-x, xibar>
        y = x - eta * gbar
        x_next = sub.project(y)
        P_t = float((y - xstar) @ (y - xstar)) - float(
            (x_next - xstar) @ (x_next - xstar))
        # EB directional quantities
        if b > 1:
            dir_qs = gs @ direction
            Sig_dir = float(dir_qs @ dir_qs) / b
            Gram = gs @ gs.T / b
            lam_max = float(np.linalg.eigvalsh(Gram).max())
        else:
            Sig_dir = float(gbar @ direction) ** 2
            lam_max = gn2
        g2_window.append(gn2)
        lam_window.append(lam_max)
        g2_cum += gn2
        if len(g2_window) > 60:
            g2_window.pop(0)
            lam_window.pop(0)

        # ---- ratio-form updates
        log2A -= math.log2(a_t)
        I0w *= a_t
        I0w_true *= a_t
        Ng = a_t * Ng + eta * eta * gn2
        Nwc = a_t * Nwc + eta * eta * sigma2
        Wh = a_t * a_t * Wh + (sigma2 / b) * eta * eta * Rh
        Wh_lat = a_t * a_t * Wh_lat + (sigma2 / b) * eta * eta * Zt
        Web = a_t * a_t * Web + 4.0 * b * eta * eta * lam_max * Reb
        Web_mid = a_t * a_t * Web_mid + 4.0 * b * eta * eta * lam_max * Zt
        Web_lat = a_t * a_t * Web_lat + 4.0 * b * eta * eta * Sig_dir
        Wwc = a_t * a_t * Wwc + (sigma2 / b) * eta * eta * Rwc
        Bw = max(a_t * Bw, 2.0 * G * eta * math.sqrt(max(Reb, 0.0)))
        Bw_lat = max(a_t * Bw_lat, 2.0 * G * eta * math.sqrt(Zt))
        Xw = a_t * Xw + 2.0 * eta * noise_dir
        Kw = a_t * Kw + kappa
        Pw = a_t * Pw + P_t
        # alpha/2 recursion for the sub-side
        Ng2 = a_t * Ng2 + eta * eta * gn2
        Wh2 = a_t * a_t * Wh2 + (sigma2 / b) * eta * eta * Rh2
        Web2c = a_t * a_t * Web2c + 4.0 * b * eta * eta * lam_max * Reb2
        Wwc2 = a_t * a_t * Wwc2 + (sigma2 / b) * eta * eta * Rwc2
        Bw2 = max(a_t * Bw2, 2.0 * G * eta * math.sqrt(max(Reb2, 0.0)))

        # ---- certificates (next envelopes)
        Uh = I0w + Ng + 4.0 * stitched_H_ratio(Wh, log2A, alpha)
        Ueb = I0w + Ng + eb_B_ratio(Web, Bw, log2A, b, alpha)
        Uwc = I0w + Nwc + 4.0 * stitched_H_ratio(Wwc, log2A, alpha)
        Uh2 = I0w + Ng2 + 4.0 * stitched_H_ratio(Wh2, log2A, alpha / 2)
        Ueb2 = I0w + Ng2 + eb_B_ratio(Web2c, Bw2, log2A, b, alpha / 2)
        Uwc2 = I0w + Nwc + 4.0 * stitched_H_ratio(Wwc2, log2A, alpha / 2)

        # ---- sub-side absolute sums (lsb schedule only)
        if sub_side:
            Swt += t
            xbar_num += t * x
            sub_g += gn2 / mu
            sub_g_exact += (t / (t + 1.0)) * gn2 / mu
            sub_wF += t * D_t
            sub_beta += t * (Bgm - 0.5 * mu * Zt)
            sub_P += 0.25 * mu * t * (t + 1.0) * P_t
            Ebar += t * noise_dir
            Vsub_h += (sigma2 / b) * t * t * Rh2
            Vsub_lat += (sigma2 / b) * t * t * Zt
            Vsub_eb += b * t * t * lam_max * Reb2
            Vsub_eb_mid += b * t * t * lam_max * Zt
            Vsub_eb_lat += b * t * t * Sig_dir
            Bsub = max(Bsub, G * t * math.sqrt(max(Reb2, 0.0)))
            Bsub_lat = max(Bsub_lat, G * t * math.sqrt(Zt))
            Vsub_wc += (sigma2 / b) * t * t * Rwc2

        # ---- checkpoint recording
        if t in (ckpts[0] if False else ()) or t in ckpts:  # noqa: SIM108
            Znext = float((x_next - xstar) @ (x_next - xstar))
            # ledger identity check (ratio form): Z_{t+1} = I0w_true + Ng-part..
            recon = I0w_true + Ng + Xw - (Kw + Pw)
            ident_err = max(ident_err,
                            abs(recon - Znext) / max(abs(Znext), 1e-30))
            S_init = I0w - I0w_true
            S_curv, S_proj = Kw, Pw
            bnd_h_lat = 4.0 * stitched_H_ratio(Wh_lat, log2A, alpha)
            S_obs_h = 4.0 * stitched_H_ratio(Wh, log2A, alpha) - bnd_h_lat
            S_bnd_h = bnd_h_lat - Xw
            eb_lat = eb_B_ratio(Web_lat, Bw_lat, log2A, b, alpha)
            eb_mid = eb_B_ratio(Web_mid, Bw_lat, log2A, b, alpha)
            S_obs_env_eb = eb_B_ratio(Web, Bw, log2A, b, alpha) - eb_mid
            S_obs_dir_eb = eb_mid - eb_lat
            S_bnd_eb = eb_lat - Xw
            # self-inflation prediction for the sub-Gaussian substitution slack
            obs_pred = ((math.sqrt(Wh / Wh_lat) - 1.0) * bnd_h_lat
                        if Wh_lat > 0 else float("nan"))
            for k, v in [("t", t), ("Z_next", Znext), ("Uh", Uh), ("Ueb", Ueb),
                         ("Uwc", Uwc), ("eta", eta), ("S_init", S_init),
                         ("S_curv", S_curv), ("S_proj", S_proj),
                         ("S_obs_h", S_obs_h), ("S_bnd_h", S_bnd_h),
                         ("S_obs_env_eb", S_obs_env_eb),
                         ("S_obs_dir_eb", S_obs_dir_eb), ("S_bnd_eb", S_bnd_eb),
                         ("ratio_h", Uh / max(Znext, 1e-300)),
                         ("ratio_eb", Ueb / max(Znext, 1e-300)),
                         ("obs_pred_h", obs_pred),
                         ("Wh_lvl", Wh), ("Wh_lat_lvl", Wh_lat),
                         ("Xw_lvl", Xw), ("log2A_lvl", log2A)]:
                out[k].append(v)
            if sub_side:
                xbar = xbar_num / Swt
                f_gap = sub.f(xbar) - fstar
                init_term = 0.25 * mu * t0 * (t0 - 1.0)
                Uh_sub = (sub_g + init_term * R0
                          + 2.0 * stitched_H_abs(Vsub_h, alpha / 2)) / Swt
                Ueb_sub = (sub_g + init_term * R0
                           + eb_B_abs(Vsub_eb, Bsub, alpha / 2) / b) / Swt
                Uwc_sub = ((t - t0 + 1.0) * sigma2 / mu + init_term * R0
                           + 2.0 * stitched_H_abs(Vsub_wc, alpha / 2)) / Swt
                Fbar = sub_wF / Swt
                out["Uh_sub"].append(Uh_sub)
                out["Ueb_sub"].append(Ueb_sub)
                out["Uwc_sub"].append(Uwc_sub)
                out["f_gap_avg"].append(f_gap)
                out["jensen"].append(Fbar - f_gap)
                out["round"].append((sub_g - sub_g_exact) / Swt)
                out["terminal"].append(0.25 * mu * t * (t + 1.0) * Znext / Swt)
                out["breg"].append(sub_beta / Swt)
                out["projS"].append(sub_P / Swt)
                out["initS"].append(init_term * (R0 - Z_t0) / Swt)
                out["bnd_obs_s"].append(
                    2.0 * (stitched_H_abs(Vsub_h, alpha / 2)
                           - stitched_H_abs(Vsub_lat, alpha / 2)) / Swt)
                out["bnd_noise_s"].append(
                    (2.0 * stitched_H_abs(Vsub_lat, alpha / 2) - Ebar) / Swt)

        # ---- advance envelopes + iterate
        Rh, Reb, Rwc = Uh, Ueb, Uwc
        Rh2, Reb2, Rwc2 = Uh2, Ueb2, Uwc2
        x = x_next

    arr = {k: np.asarray(v, dtype=float) for k, v in out.items() if v}
    sub_shares = None
    if sub_side:
        sub_shares = {k: arr[k] for k in ["jensen", "round", "terminal", "breg",
                                           "projS", "initS", "bnd_obs_s",
                                           "bnd_noise_s"]}
    return LedgerRun(
        t=arr["t"], Z_next=arr["Z_next"], Uh=arr["Uh"], Ueb=arr["Ueb"],
        Uwc=arr["Uwc"], eta=arr["eta"], S_init=arr["S_init"],
        S_curv=arr["S_curv"], S_proj=arr["S_proj"], S_obs_h=arr["S_obs_h"],
        S_bnd_h=arr["S_bnd_h"], S_obs_env_eb=arr["S_obs_env_eb"],
        S_obs_dir_eb=arr["S_obs_dir_eb"], S_bnd_eb=arr["S_bnd_eb"],
        Uh_sub=arr.get("Uh_sub"), Ueb_sub=arr.get("Ueb_sub"),
        Uwc_sub=arr.get("Uwc_sub"), f_gap_avg=arr.get("f_gap_avg"),
        sub_shares=sub_shares, ident_max_relerr=ident_err,
        extras={"ratio_h": arr["ratio_h"], "ratio_eb": arr["ratio_eb"],
                "obs_pred_h": arr["obs_pred_h"], "Wh": arr["Wh_lvl"],
                "Wh_lat": arr["Wh_lat_lvl"], "Xw": arr["Xw_lvl"],
                "log2A": arr["log2A_lvl"]})


def stitched_H_abs(v: float, alpha: float) -> float:
    v_eff = max(v, 1.0)
    m = math.ceil(math.log2(v_eff)) if v_eff > 1.0 else 0
    return math.sqrt(v_eff * (math.log(1.0 / alpha) + math.log((m + 1) * (m + 2))))


def eb_B_abs(v: float, bnd: float, alpha: float) -> float:
    v_eff, b_eff = max(v, 1.0), max(bnd, 1.0)
    k = math.ceil(math.log2(v_eff)) if v_eff > 1.0 else 0
    ell = math.ceil(math.log2(b_eff)) if b_eff > 1.0 else 0
    gam = (math.log(1.0 / alpha) + math.log((k + 1) * (k + 2))
           + math.log((ell + 1) * (ell + 2)))
    return 2.0 * math.sqrt(v_eff * gam) + 2.0 * b_eff * gam


# ----------------------------------------------------------------------------
# certificate_ledger main: identities at scale + slack-share trajectories + self-inflation
# ----------------------------------------------------------------------------

DIST_SHARE_KEYS_H = ["S_init", "S_curv", "S_proj", "S_obs_h", "S_bnd_h"]
DIST_SHARE_KEYS_EB = ["S_init", "S_curv", "S_proj", "S_obs_env_eb",
                      "S_obs_dir_eb", "S_bnd_eb"]
SHARE_LABELS = {
    "S_init": "initialization",
    "S_curv": "curvature (strong-convexity relaxation)",
    "S_proj": "projection",
    "S_obs_h": "substitution",
    "S_bnd_h": "boundary",
    "S_obs_env_eb": "substitution",
    "S_obs_dir_eb": "directional",
    "S_bnd_eb": "boundary",
}
SHARE_COLORS = {
    "S_init": OKABE_ITO["yellow"],
    "S_curv": OKABE_ITO["bluishgreen"],
    "S_proj": OKABE_ITO["reddishpurple"],
    "S_obs_h": OKABE_ITO["blue"],
    "S_bnd_h": OKABE_ITO["vermillion"],
    "S_obs_env_eb": OKABE_ITO["blue"],
    "S_obs_dir_eb": OKABE_ITO["skyblue"],
    "S_bnd_eb": OKABE_ITO["vermillion"],
}


def stacked_share_panel(ax, run: LedgerRun, keys, gap, title):
    shares = np.vstack([np.maximum(getattr(run, k), 0.0) for k in keys])
    tot = np.maximum(shares.sum(axis=0), 1e-300)
    frac = shares / tot
    ax.stackplot(run.t, frac, colors=[SHARE_COLORS[k] for k in keys],
                 labels=[SHARE_LABELS[k] for k in keys], alpha=0.85)
    ax.set_xscale("log")
    ax.set_xlim(run.t[0], run.t[-1])
    ax.set_ylim(0, 1)
    ax.set_title(title, fontsize=9)
    ax.set_xlabel("iteration $t$")


def main():
    mu, alpha = 0.1, 0.01
    t_start = time.time()
    quad = QuadraticSub(d=20, mu=mu, cond=50.0, noise_scale=1.0, seed=1,
                        radius=math.sqrt(2.0 / mu))
    logi = LogisticPool(n=2000, d=15, mu=mu, seed=3, radius=math.sqrt(2.0 / mu))

    results = {"experiment": "certificate_ledger", "alpha": alpha, "mu": mu, "runs": {}}

    # reference run for smoke_test.py (ridge-logistic pool, T=3000, b=1, seed 11)
    run_x = run_ledger(logi, T=3000, b=1, alpha=alpha, schedule=sched_lsb(mu),
                       mu=mu, seed=11, sub_side=True)
    results["cross_check"] = {
        "note": ("reference run (ridge-logistic pool, T=3000, b=1, seed 11); "
                 "smoke_test.py re-runs it and checks its final certificates "
                 "against the copy in results/certificate_ledger_summary.json"),
        "ident_max_relerr": run_x.ident_max_relerr,
        "final_Uh": float(run_x.Uh[-1]), "final_Ueb": float(run_x.Ueb[-1]),
        "final_Uh_sub": float(run_x.Uh_sub[-1]),
    }

    cases = [(quad, 1, 120_000), (quad, 32, 40_000), (quad, 256, 12_000),
             (logi, 1, 120_000), (logi, 32, 40_000), (logi, 256, 12_000)]
    fig, axes = plt.subplots(4, 6, figsize=(22, 11), constrained_layout=True)
    fig2, ax2 = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)

    for j, (subst, b, T) in enumerate(cases):
        run = run_ledger(subst, T=T, b=b, alpha=alpha, schedule=sched_lsb(mu),
                         mu=mu, seed=100 + j, sub_side=True)
        gap_h = run.Uh - run.Z_next
        gap_eb = run.Ueb - run.Z_next
        key = f"{subst.name}_b{b}"
        results["runs"][key] = {
            "T": T, "b": b, "ident_max_relerr": run.ident_max_relerr,
            "final": {
                "Z": float(run.Z_next[-1]), "Uh": float(run.Uh[-1]),
                "Ueb": float(run.Ueb[-1]), "Uwc": float(run.Uwc[-1]),
                "gap_h": float(gap_h[-1]), "gap_eb": float(gap_eb[-1]),
                "shares_h": {k: float(getattr(run, k)[-1])
                             for k in DIST_SHARE_KEYS_H},
                "shares_eb": {k: float(getattr(run, k)[-1])
                              for k in DIST_SHARE_KEYS_EB},
                "sub": {k: float(v[-1]) for k, v in (run.sub_shares or {}).items()},
                "Uh_sub": float(run.Uh_sub[-1]),
                "Ueb_sub": float(run.Ueb_sub[-1]),
                "f_gap_avg": float(run.f_gap_avg[-1]),
            },
            "coverage_dist": float(np.mean(run.Z_next <= run.Ueb)),
            "coverage_sub": float(np.mean(run.f_gap_avg <= run.Ueb_sub)),
        }
        stacked_share_panel(axes[0, j], run, DIST_SHARE_KEYS_H, gap_h,
                            f"{subst.name}, b={b}\nsub-Gaussian, distance")
        stacked_share_panel(axes[1, j], run, DIST_SHARE_KEYS_EB, gap_eb,
                            "EB, distance")
        # sub-side shares
        sh = run.sub_shares
        sub_keys = ["initS", "round", "terminal", "breg", "projS", "jensen",
                    "bnd_obs_s", "bnd_noise_s"]
        sub_labels = ["initialization", "rounding $t/(t{+}1)$",
                      "terminal $\\frac{\\mu}{4}t(t{+}1)Z_{t+1}$",
                      "Bregman excess", "projection", "Jensen (averaging)",
                      "substitution", "boundary"]
        sub_colors = [OKABE_ITO["yellow"], OKABE_ITO["grey"],
                      OKABE_ITO["orange"], OKABE_ITO["bluishgreen"],
                      OKABE_ITO["reddishpurple"], OKABE_ITO["black"],
                      OKABE_ITO["blue"], OKABE_ITO["vermillion"]]
        shares = np.vstack([np.maximum(sh[k], 0.0) for k in sub_keys])
        tot = np.maximum(shares.sum(axis=0), 1e-300)
        axes[2, j].stackplot(run.t, shares / tot, colors=sub_colors,
                             labels=sub_labels, alpha=0.85)
        axes[2, j].set_xscale("log")
        axes[2, j].set_ylim(0, 1)
        axes[2, j].set_title("sub-Gaussian, suboptimality", fontsize=9)
        # levels panel
        axl = axes[3, j]
        axl.loglog(run.t, run.Uwc, color=OKABE_ITO["blue"], ls="-.",
                   label="worst-case")
        axl.loglog(run.t, run.Uh, color=OKABE_ITO["orange"], label="H")
        axl.loglog(run.t, run.Ueb, color=OKABE_ITO["vermillion"], label="EB")
        axl.loglog(run.t, run.Z_next, color=OKABE_ITO["grey"],
                   label="ground truth")
        axl.set_xlabel("iteration $t$")
        if j == 0:
            axl.set_ylabel("$\\|x_{t+1}-x^\\star\\|^2$")
        # self-inflation panel data (only quad b=32 and logistic b=32 shown)
        if b == 32:
            k2 = 0 if subst is quad else 1
            ax2[k2].loglog(run.t, run.S_obs_h, color=OKABE_ITO["blue"],
                           label="measured substitution slack")
            ax2[k2].loglog(run.t, run.extras["obs_pred_h"],
                           color=OKABE_ITO["orange"], ls="--",
                           label="$(\\sqrt{\\hat V/V}-1)\\times$ latent boundary")
            ax2[k2].set_title(f"{subst.name}, b=32 (sub-Gaussian, distance)",
                              fontsize=9)
            ax2[k2].set_xlabel("iteration $t$")

    axes[0, 0].set_ylabel("share of certificate$-$truth gap")
    axes[1, 0].set_ylabel("share")
    axes[2, 0].set_ylabel("share")
    axes[0, -1].legend(fontsize=6, loc="center left", bbox_to_anchor=(1.01, 0.5))
    axes[1, -1].legend(fontsize=6, loc="center left", bbox_to_anchor=(1.01, 0.5))
    axes[2, -1].legend(fontsize=6, loc="center left", bbox_to_anchor=(1.01, 0.5))
    axes[3, -1].legend(fontsize=6, loc="center left", bbox_to_anchor=(1.01, 0.5))
    OUT_FIG_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT_FIG_DIR / f"certificate-slack-shares.{ext}", dpi=170)
    ax2[0].set_ylabel("slack level")
    ax2[0].legend(fontsize=7)
    for ext in ("pdf", "png"):
        fig2.savefig(OUT_FIG_DIR / f"certificate-self-inflation.{ext}", dpi=170)

    results["wall_s"] = time.time() - t_start
    (OUT_FIG_DIR / "certificate_ledger_results.json").write_text(
        json.dumps(results, indent=1, default=float))
    print(json.dumps({k: v for k, v in results.items() if k != "runs"},
                     indent=1, default=float))
    for k, v in results["runs"].items():
        f = v["final"]
        print(f"{k}: ident {v['ident_max_relerr']:.2e}  cov "
              f"{v['coverage_dist']:.3f}/{v['coverage_sub']:.3f}  "
              f"Uwc/Ueb {f['Uwc']/f['Ueb']:.1f}x  Ueb/Z {f['Ueb']/f['Z']:.1f}x")


if __name__ == "__main__":
    main()
