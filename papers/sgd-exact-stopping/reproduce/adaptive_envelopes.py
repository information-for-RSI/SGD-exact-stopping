"""The data-adaptive envelopes of arXiv:2610.23570, with its ridge protocol's constants as defaults
(used by ridge_envelopes.py and covertype_candidate.py).

Betting (Proposition 1 of the recipe, window w = 32), the exponential discrete mixture and the exponential
stitching boundary, each fed by its own past envelope through M_t = 2 eta_t sqrt(R_{t-1}) / A_t, on the
recipe's grid after Howard et al. (2021) (lambar = 0.38 / G, r = 1.1, scale-free weights). With these constants
and weights the seed medians of the betting envelope lie within 8% of the recipe's printed betting column.
psi_gg_unit gives the sub-gamma function psi_{G,1}. Under the sub-gamma sums built from psi_gg_unit in
ridge_envelopes.py, the medians of the mixture and stitching envelopes lie within 8% of the recipe's printed
columns.
"""
from __future__ import annotations

import math

import numpy as np
from scipy import optimize, special, stats

ALPHA = 0.05
LOG20 = math.log(1.0 / ALPHA)
DIM = 5
XDAG = np.array([0.7, -1.1, 0.4, 0.9, -0.6])
S_BOUND = 2.0
RADIUS = 10.0
W_WINDOW = 32

EV, EV2 = 0.5, 0.3  # Beta(2,2): E V = 1/2, E V^2 = 3/10
M2 = (2.7**2 + 2 * 2.7 * 0.3 * EV + 0.3**2 * EV2) / DIM  # E||X||^2 / d = 1.6254
LAM_RIDGE = 0.1 * M2
MU = M2 + LAM_RIDGE  # the ridge Hessian is (m + lambda) I
XSTAR = XDAG * M2 / (M2 + LAM_RIDGE)  # = x_dag / 1.1
# ||g|| <= ||X||^2 ||x|| + ||X|| |y| + lambda ||x||, ||X|| <= 3, ||x|| <= 10, |y| <= 3 S + 3
G = 3.0**2 * RADIUS + 3.0 * (3.0 * S_BOUND + 3.0) + LAM_RIDGE * RADIUS
G2 = G * G
R_STAR = (G / MU) ** 2
DELTA = LAM_RIDGE * S_BOUND / (M2 + LAM_RIDGE)
CAP_Z = (RADIUS + float(np.linalg.norm(XSTAR))) ** 2  # deterministic bound on ||x_t - x*||^2
CAP_DISPLAY = (RADIUS + S_BOUND) ** 2  # 144: the recipe's display cap on R° = (sqrt R + delta)^2; nothing in this folder applies it


def _trunc_var(sig):
    a = 3.0 / sig
    return sig**2 * (1.0 - 2.0 * a * stats.norm.pdf(a) / (2.0 * stats.norm.cdf(a) - 1.0))


SIGMA = optimize.brentq(lambda s: _trunc_var(s) - 1.0, 0.9, 1.3, xtol=1e-15)

# Howard grid (the recipe's Corollary 7.4, the discrete-mixture boundary, with lambar = 0.38/G, r = 1.1)
LAMBAR = 0.38 / G
RG = 1.1
LOGR = math.log(RG)
KGRID = 800
KIDX = np.arange(KGRID)
LAMS = LAMBAR / RG ** (KIDX + 0.5)
CW = 0.4 * (RG - 1.0) / RG  # = 0.04 / 1.1


def howard_weights(reading):
    """Return (log p_k for k < KGRID, tail mass sum_{k >= KGRID} p_k, total mass sum_{k >= 0} p_k)."""
    if reading == "scalefree":
        # p_k = lambar (r-1)/r^{k+1} * G f(G lambar / r^k) = CW (1 + k log r)^{-1.4}
        off = 1.0
    elif reading == "absolute":
        # p_k = lambar (r-1)/r^{k+1} * f(lambar / r^k) = CW (1 + log G + k log r)^{-1.4}
        off = 1.0 + math.log(G)
    else:
        raise ValueError(reading)
    base = off + KIDX * LOGR
    logp = math.log(CW) - 1.4 * np.log(base)
    tail = CW * LOGR**-1.4 * float(special.zeta(1.4, KGRID + off / LOGR))
    total = CW * LOGR**-1.4 * float(special.zeta(1.4, off / LOGR))
    return logp, tail, total


def psi_e1(u):
    """psi_{E,1}(u) = -log(1-u) - u for u < 1, +inf for u >= 1 (u >= 0 here)."""
    u = np.asarray(u, dtype=float)
    small = u < 1e-3
    us = np.where(small, u, 0.0)
    ser = us * us * (0.5 + us * (1.0 / 3.0 + us * (0.25 + us * 0.2)))
    ub = np.where(small | (u >= 1.0), 0.5, u)
    big = -np.log1p(-ub) - ub
    out = np.where(small, ser, big)
    return np.where(u >= 1.0, np.inf, out)


class Env:
    def __init__(self, kind, cfg, r0, cap, logp, lams, tail, extra=None):
        self.kind = kind
        self.cfg = cfg
        self.name = f"{cfg}_{kind}"
        self.R = r0
        self.cap = cap
        self.Mmax = 0.0
        self.kmin = 0
        self.logp = logp
        self.lams = lams
        self.tail = tail
        self.n = len(lams)
        self.sums = np.zeros(self.n)  # S_k (dm, St, dmG, StG) or J_k (w)
        self.extra = extra or {}
        self.last_U = None
        self.last_kstar = None

    def advance(self, M):
        self.Mmax = max(self.Mmax, M)
        lim = 1.0 / (G * max(1.0, self.Mmax))  # lambda_k < 1/G and lambda_k max M_s < 1/G
        while self.kmin < self.n and self.lams[self.kmin] >= lim:
            self.kmin += 1


def dm_root(a, lam, tail, x0):
    """sup{x: sum exp(a + lam x) + tail < 20}; Newton from the right (f convex increasing)."""
    x = x0
    for _ in range(200):
        v = a + lam * x
        vmax = v.max()
        e = np.exp(v - vmax)
        s = e.sum() + tail * math.exp(-vmax)
        f = vmax + math.log(s) - LOG20
        fp = float((lam * e).sum()) / s
        step = f / fp
        x_new = x - step
        if abs(step) <= 1e-14 * max(1.0, abs(x)):
            x = x_new
            break
        x = x_new
    return x


def bet_logW_factory(env, kmin, A, Dt, dwin, cwin, use_H=True, band=120):
    lam = env.lams
    hi = min(env.n, kmin + band)
    lb = lam[kmin:hi]
    ab = env.logp[kmin:hi] - env.sums[kmin:hi]
    lr = lam[hi:]
    ar = env.logp[hi:] - env.sums[hi:]
    tail = env.tail

    def logW(z):
        x = z / A - Dt
        if use_H:
            sz = math.sqrt(z)
            pos = np.maximum(sz - dwin, 0.0)
            cp = cwin * pos * pos
            arg = lb[:, None] * cp[None, :]
            if arg.size and arg.max() >= 1.0:
                return math.inf
            H = psi_e1(arg).sum(axis=1)
            vb = ab + lb * x + H
        else:
            vb = ab + lb * x
        vr = ar + lr * x
        vmax = max(vb.max() if vb.size else -math.inf, vr.max() if vr.size else -math.inf)
        if not np.isfinite(vmax):
            return math.log(tail) if tail > 0 else -math.inf
        s = np.exp(vb - vmax).sum() + np.exp(vr - vmax).sum() + tail * math.exp(-vmax)
        return vmax + math.log(s)

    return logW


def bet_root(logW, z_start, t):
    """sup{z in [0, R_star]: logW(z) <= log 20}; logW nondecreasing in z.

    Returns (z, number of logW evaluations). The bracket keeps h(lo) <= 0 < h(hi);
    brentq then locates the sign change in log z to relative precision ~1e-13.
    """
    cnt = [0]

    def h(z):
        cnt[0] += 1
        return logW(z) - LOG20

    if h(R_STAR) <= 0.0:
        return R_STAR, cnt[0]
    z = min(max(z_start, 1e-300), R_STAR)
    fac = 1.0 + max(4.0 / t, 1e-3)
    if h(z) <= 0.0:
        lo = z
        hi = min(R_STAR, lo * fac)
        while h(hi) <= 0.0:
            lo = hi
            fac = fac * fac
            hi = min(R_STAR, lo * fac)
    else:
        hi = z
        lo = hi / fac
        while h(lo) > 0.0:
            hi = lo
            fac = fac * fac
            lo = hi / fac
            if lo < 1e-300:
                return 0.0, cnt[0]

    def hu(u):
        v = h(math.exp(u))
        return v if math.isfinite(v) else 1e6

    u = optimize.brentq(hu, math.log(lo), math.log(hi), xtol=1e-13, rtol=1e-15, maxiter=200)
    return math.exp(u), cnt[0]


def psi_gg_unit(u):
    """psi_{G,1}(u) = u^2 / (2 (1 - u)) for 0 <= u < 1 (the sub-gamma sums of the recipe's Section 9.1);
    callers add (||g||^2 / G^2) psi_gg_unit(G lambda M), as ridge_envelopes.py does."""
    u = np.asarray(u, dtype=float)
    return np.where(u < 1.0, u * u / (2.0 * np.where(u < 1.0, 1.0 - u, 1.0)), np.inf)
