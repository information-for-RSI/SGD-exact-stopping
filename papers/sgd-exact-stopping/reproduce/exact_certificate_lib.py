"""Exact certificates: the candidate version of a recursive envelope.

For a candidate optimum x, the identity behind the paper's ledger holds with x in place of x* (the one-step identity
is algebra in the comparator). With c_s = 2 A_s eta_s and Delta_s(x) = mu |x_s - x|^2 - <x_s - x, gbar_s>,

    L_t(x) := A_t |x_{t+1} - x|^2 - |x_{t0} - x|^2 - sum_s A_s eta_s^2 |gbar_s|^2 + sum_s A_s P_s(x)
            = sum_s c_s Delta_s(x),
    L_t(x*) = Xbar_t - sum_s A_s kappa_s,

with P_s(x) = |y_s - x|^2 - |x_{s+1} - x|^2. The exact set keeps every candidate whose own ledger statistic stays
below the source's boundary evaluated at that candidate's own distances (its latent boundary), at every step:

    C_t = D_0 ∩ { x : L_tau(x) < U_tau(x) for all t0 <= tau <= t },   D_0 = { x in X : |x - x_{t0}|^2 <= R_0 },

and the exact certificate of the last iterate is sup_{x in C_t} |x_{t+1} - x|^2. Everything here is in ratio form
(divided by A_t, the variance clocks by A_t^2), as in the paper's ledger engine, so long runs do not overflow.

The two boundary functions are copied verbatim from certificate_ledger.py, so a certificate computed here and the
ledger engine's certificates read the same boundary.
"""

from __future__ import annotations

import math

import numpy as np


# --------------------------------------------------------------------------------------------------------------
# The engine's boundary functions, verbatim.
# --------------------------------------------------------------------------------------------------------------

def _log_H_factor(log2_v: float, alpha: float) -> float:
    """log(1/alpha) + log((m+1)(m+2)) with m = ceil(max(log2 v, 0))."""
    m = max(0, math.ceil(log2_v)) if log2_v > 0 else 0
    return math.log(1.0 / alpha) + math.log((m + 1) * (m + 2))


def stitched_H_ratio(W: float, log2A: float, alpha: float) -> float:
    """H_alpha(V) / A  with V = W * A^2 (W = V/A^2 >= 0), overflow-safe."""
    if W <= 0.0:
        return math.exp(-log2A * math.log(2.0)) * math.sqrt(_log_H_factor(0.0, alpha))
    log2V = math.log2(W) + 2.0 * log2A
    if log2V <= 0.0:  # V_eff = 1
        return math.exp(-log2A * math.log(2.0)) * math.sqrt(_log_H_factor(0.0, alpha))
    return math.sqrt(W * _log_H_factor(log2V, alpha))


def eb_B_ratio(W: float, Bw: float, log2A: float, b: int, alpha: float) -> float:
    """B_alpha(V, B)/(b A) with V = W A^2, B = Bw A, overflow-safe."""
    log2V = (math.log2(W) + 2.0 * log2A) if W > 0 else -1.0
    log2B = (math.log2(Bw) + log2A) if Bw > 0 else -1.0
    k = max(0, math.ceil(log2V)) if log2V > 0 else 0
    ell = max(0, math.ceil(log2B)) if log2B > 0 else 0
    gam = (math.log(1.0 / alpha) + math.log((k + 1) * (k + 2)) + math.log((ell + 1) * (ell + 2)))
    invA = math.exp(-log2A * math.log(2.0))
    sqrt_term = math.sqrt(W * gam) if log2V > 0 else invA * math.sqrt(gam)
    lin_term = Bw * gam if log2B > 0 else invA * gam
    return (2.0 * sqrt_term + 2.0 * lin_term) / b


# Vectorized forms of the two boundaries, equal to the scalar ones elementwise.

def stitched_H_ratio_vec(W: np.ndarray, log2A, alpha: float) -> np.ndarray:
    """log2A may be an array broadcastable against W (one log2 A per row)."""
    W = np.asarray(W, dtype=float)
    log2A = np.asarray(log2A, dtype=float)
    invA = np.exp2(-log2A)
    with np.errstate(divide="ignore"):
        log2V = np.where(W > 0, np.log2(np.where(W > 0, W, 1.0)) + 2.0 * log2A, -1.0)
    m = np.where(log2V > 0, np.ceil(np.maximum(log2V, 0.0)), 0.0)
    fac = math.log(1.0 / alpha) + np.log((m + 1.0) * (m + 2.0))
    return np.where(log2V > 0, np.sqrt(np.maximum(W, 0.0) * fac), invA * np.sqrt(fac))


def eb_B_ratio_vec(W: np.ndarray, Bw: np.ndarray, log2A, b: int, alpha: float) -> np.ndarray:
    """log2A may be an array broadcastable against W and Bw (one log2 A per row)."""
    W = np.asarray(W, dtype=float)
    Bw = np.asarray(Bw, dtype=float)
    log2A = np.asarray(log2A, dtype=float)
    with np.errstate(divide="ignore"):
        log2V = np.where(W > 0, np.log2(np.where(W > 0, W, 1.0)) + 2.0 * log2A, -1.0)
        log2B = np.where(Bw > 0, np.log2(np.where(Bw > 0, Bw, 1.0)) + log2A, -1.0)
    k = np.where(log2V > 0, np.ceil(np.maximum(log2V, 0.0)), 0.0)
    ell = np.where(log2B > 0, np.ceil(np.maximum(log2B, 0.0)), 0.0)
    gam = math.log(1.0 / alpha) + np.log((k + 1.0) * (k + 2.0)) + np.log((ell + 1.0) * (ell + 2.0))
    invA = np.exp2(-log2A)
    sqrt_term = np.where(log2V > 0, np.sqrt(np.maximum(W, 0.0) * gam), invA * np.sqrt(gam))
    lin_term = np.where(log2B > 0, Bw * gam, invA * gam)
    return (2.0 * sqrt_term + 2.0 * lin_term) / b


# --------------------------------------------------------------------------------------------------------------
# Running ratio-form state of the candidate constraints.
# --------------------------------------------------------------------------------------------------------------

class CandidateState:
    """Moment sums that define, at any candidate x, the ledger statistic ell_t(x) = L_t(x)/A_t and the latent
    clocks of the sub-Gaussian and empirical-Bernstein boundaries at x. O(d) memory for the sub-Gaussian clock,
    O(d^2) for the empirical-Bernstein clock (track_eb=True)."""

    def __init__(self, d: int, x_t0: np.ndarray, sigma2: float, b: int, G: float, track_eb: bool,
                 capacity: int = 1024):
        self.d, self.sigma2, self.b, self.G = d, sigma2, b, G
        self.x_t0 = x_t0.copy()
        self.log2A = 0.0
        self.iota = 1.0          # 1/A_t
        self.N = 0.0             # sum_s (A_s/A_t) eta_s^2 |gbar_s|^2
        self.pi0 = 0.0           # sum_s (A_s/A_t) (|y_s|^2 - |x_{s+1}|^2)
        self.pi1 = np.zeros(d)   # sum_s (A_s/A_t) (y_s - x_{s+1})
        self.w0 = 0.0            # sum_s (A_s/A_t)^2 eta_s^2
        self.w1 = np.zeros(d)    # sum_s (A_s/A_t)^2 eta_s^2 x_s
        self.w2 = 0.0            # sum_s (A_s/A_t)^2 eta_s^2 |x_s|^2
        self.p = x_t0.copy()     # x_{t+1}
        self.track_eb = track_eb
        if track_eb:
            self.M = np.zeros((d, d))  # 4 sum_s (A_s/A_t)^2 eta_s^2 sum_i g_i g_i'
            self.v = np.zeros(d)       # 4 sum_s (A_s/A_t)^2 eta_s^2 sum_i <g_i, x_s> g_i
            self.c = 0.0               # 4 sum_s (A_s/A_t)^2 eta_s^2 sum_i <g_i, x_s>^2
            self.k = 0  # steps recorded for the range process
            self.r_l2 = np.zeros(capacity)
            self.r_eta = np.zeros(capacity)
            self.r_x = np.zeros((capacity, d))

    def step(self, a: float, eta: float, gs: np.ndarray, x_s: np.ndarray, y_s: np.ndarray, x_next: np.ndarray):
        gbar = gs.mean(axis=0)
        self.log2A -= math.log2(a)
        self.iota *= a
        self.N = a * self.N + eta * eta * float(gbar @ gbar)
        self.pi0 = a * self.pi0 + (float(y_s @ y_s) - float(x_next @ x_next))
        self.pi1 = a * self.pi1 + (y_s - x_next)
        a2 = a * a
        self.w0 = a2 * self.w0 + eta * eta
        self.w1 = a2 * self.w1 + eta * eta * x_s
        self.w2 = a2 * self.w2 + eta * eta * float(x_s @ x_s)
        if self.track_eb:
            q = gs @ x_s
            self.M = a2 * self.M + 4.0 * eta * eta * (gs.T @ gs)
            self.v = a2 * self.v + 4.0 * eta * eta * (gs.T @ q)
            self.c = a2 * self.c + 4.0 * eta * eta * float(q @ q)
            if self.k == len(self.r_eta):  # grow by doubling
                self.r_l2 = np.concatenate([self.r_l2, np.zeros(self.k)])
                self.r_eta = np.concatenate([self.r_eta, np.zeros(self.k)])
                self.r_x = np.concatenate([self.r_x, np.zeros((self.k, self.d))])
            self.r_l2[self.k] = self.log2A  # log2 A_s, so that A_s/A_t = 2^(log2A_s - log2A_t)
            self.r_eta[self.k] = eta
            self.r_x[self.k] = x_s
            self.k += 1
        self.p = x_next.copy()

    # ---- the pieces, at an array of candidates X of shape (k, d)
    def ell(self, X: np.ndarray) -> np.ndarray:
        X = np.atleast_2d(X)
        dp = self.p[None, :] - X
        d0 = self.x_t0[None, :] - X
        return (np.einsum("ij,ij->i", dp, dp) - self.iota * np.einsum("ij,ij->i", d0, d0) - self.N
                + self.pi0 - 2.0 * (X @ self.pi1))

    def W_sg(self, X: np.ndarray) -> np.ndarray:
        X = np.atleast_2d(X)
        return (self.sigma2 / self.b) * (self.w0 * np.einsum("ij,ij->i", X, X) - 2.0 * (X @ self.w1) + self.w2)

    def W_eb(self, X: np.ndarray) -> np.ndarray:
        X = np.atleast_2d(X)
        return np.einsum("ij,jk,ik->i", X, self.M, X) - 2.0 * (X @ self.v) + self.c

    def B_eb(self, X: np.ndarray) -> np.ndarray:
        X = np.atleast_2d(X)
        k = self.k
        ratio = np.exp2(self.r_l2[:k] - self.log2A)  # A_s / A_t
        coef = 2.0 * self.G * ratio * self.r_eta[:k]
        xs = self.r_x[:k]
        dist = np.sqrt(np.maximum(0.0, np.einsum("ij,ij->i", X, X)[:, None] - 2.0 * X @ xs.T
                                  + np.einsum("ij,ij->i", xs, xs)[None, :]))
        return np.max(dist * coef[None, :], axis=1)

    def F_sg(self, X: np.ndarray, alpha: float) -> np.ndarray:
        return self.ell(X) - 4.0 * stitched_H_ratio_vec(self.W_sg(X), self.log2A, alpha)

    def F_eb(self, X: np.ndarray, alpha: float) -> np.ndarray:
        return self.ell(X) - eb_B_ratio_vec(self.W_eb(X), self.B_eb(X), self.log2A, self.b, alpha)

    def snapshot(self) -> dict:
        snap = {"log2A": self.log2A, "iota": self.iota, "N": self.N, "pi0": self.pi0, "pi1": self.pi1.copy(),
                "w0": self.w0, "w1": self.w1.copy(), "w2": self.w2, "p": self.p.copy()}
        return snap


# --------------------------------------------------------------------------------------------------------------
# The exact supremum for the sub-Gaussian candidate set, by reduction to two variables.
# --------------------------------------------------------------------------------------------------------------

def _sg_reduced(st: CandidateState, alpha: float):
    """Centres and constants of ell (isotropic about m) and of the sub-Gaussian clock (isotropic about n)."""
    one_m_iota = 1.0 - st.iota
    c_vec = st.p - st.iota * st.x_t0 + st.pi1
    m = c_vec / one_m_iota
    const = float(st.p @ st.p) - st.iota * float(st.x_t0 @ st.x_t0) - st.N + st.pi0
    c_ell = const - one_m_iota * float(m @ m)
    n = st.w1 / st.w0
    e = max(0.0, st.w2 - st.w0 * float(n @ n))
    return one_m_iota, m, c_ell, n, e


def exact_sup_sg(st: CandidateState, alpha: float, n_phi: int = 721, n_r: int = 4000, refine: int = 60):
    """sup |x_{t+1} - x|^2 over { ell(x) < 4 H(W_sg(x)) } (no region, no earlier steps), with its maximizer.

    Reduction: with u = x - m, the constraint depends on |u| and <u, n - m>; the objective |u - (p - m)|^2 on |u|
    and <u, p - m>. Put u = r (cos(phi) e1 + sin(phi) v), e1 along n - m and v a unit vector orthogonal to e1. For
    fixed (r, phi) the best v gives <v, p - m> = -|component of p - m orthogonal to e1|, so the problem is two-
    dimensional in (r, phi). For fixed phi the objective is convex in r, so its maximum over the feasible r-set is
    at an endpoint of a feasible interval: every endpoint is found by a grid scan in r and bisection."""
    one_m_iota, m, c_ell, n, e = _sg_reduced(st, alpha)
    delta = n - m
    dn = float(np.linalg.norm(delta))
    pi = st.p - m
    if dn > 0:
        e1 = delta / dn
    else:
        e1 = pi / max(np.linalg.norm(pi), 1e-300)
    pi_par = float(pi @ e1)
    perp = pi - pi_par * e1
    pi_perp = float(np.linalg.norm(perp))
    if pi_perp > 0:
        v = -perp / pi_perp
    else:  # any unit vector orthogonal to e1
        tmp = np.zeros_like(e1)
        tmp[int(np.argmin(np.abs(e1)))] = 1.0
        tmp -= float(tmp @ e1) * e1
        v = tmp / np.linalg.norm(tmp)
    s2b = st.sigma2 / st.b

    def F(r, cphi):
        W = s2b * (st.w0 * (r * r - 2.0 * r * dn * cphi + dn * dn) + e)
        return one_m_iota * r * r + c_ell - 4.0 * stitched_H_ratio_vec(W, st.log2A, alpha)

    def obj(r, phi):
        return r * r - 2.0 * r * (pi_par * math.cos(phi) - pi_perp * math.sin(phi)) + float(pi @ pi)

    # an outer radius beyond which no candidate is feasible: F > 0 for all r >= r_out, whatever phi
    r_out = 1e-6 + math.sqrt(max(0.0, -c_ell) / one_m_iota)
    for _ in range(200):
        Wmax = s2b * (st.w0 * (r_out + dn) ** 2 + e)
        if one_m_iota * r_out * r_out + c_ell - 4.0 * float(stitched_H_ratio_vec(np.array([Wmax]), st.log2A,
                                                                                      alpha)[0]) > 0:
            break
        r_out *= 1.5
    best = (-1.0, None, None)

    def endpoints(phi):
        cphi = math.cos(phi)
        rg = np.concatenate([[0.0], np.geomspace(r_out * 1e-9, r_out, n_r)])
        Fv = F(rg, cphi)
        feas = Fv < 0
        out = []
        if feas[0]:
            out.append(0.0)
        idx = np.nonzero(feas[:-1] != feas[1:])[0]
        for i in idx:
            lo, hi = rg[i], rg[i + 1]
            flo = feas[i]
            for _ in range(refine):
                mid = 0.5 * (lo + hi)
                if (F(np.array([mid]), cphi)[0] < 0) == flo:
                    lo = mid
                else:
                    hi = mid
            out.append(lo if flo else hi)  # the feasible side of the crossing
        return out

    phis = np.linspace(0.0, math.pi, n_phi)
    vals = []
    for phi in phis:
        ends = endpoints(phi)
        if not ends:
            vals.append(-1.0)
            continue
        o = max(obj(r, phi) for r in ends)
        vals.append(o)
        if o > best[0]:
            r_best = max(ends, key=lambda r: obj(r, phi))
            best = (o, r_best, phi)
    # golden-section refinement of phi around the best grid point
    if best[1] is not None:
        j = int(np.argmax(vals))
        a_, b_ = phis[max(j - 1, 0)], phis[min(j + 1, n_phi - 1)]
        gr = (math.sqrt(5.0) - 1.0) / 2.0

        def g(phi):
            ends = endpoints(phi)
            return max((obj(r, phi), r) for r in ends) if ends else (-1.0, None)

        for _ in range(50):
            c1, c2 = b_ - gr * (b_ - a_), a_ + gr * (b_ - a_)
            if g(c1)[0] > g(c2)[0]:
                b_ = c2
            else:
                a_ = c1
        phi_f = 0.5 * (a_ + b_)
        o_f, r_f = g(phi_f)
        if r_f is not None and o_f > best[0]:
            best = (o_f, r_f, phi_f)
    o, r, phi = best
    if r is None:
        return float("nan"), None
    x_tilde = m + r * (math.cos(phi) * e1 + math.sin(phi) * v)
    return float(o), x_tilde


# --------------------------------------------------------------------------------------------------------------
# The exact supremum over a set given by isotropic pieces, with the projection ball, by rays from p.
#
# Every constraint of the sub-Gaussian candidate set and the ball constraint |x| <= rho depend on x only through
# distances to fixed centres, so a KKT point of  max |x - p|^2  lies in the affine hull of p and those centres.
# In that hull (dimension k <= 3) the objective is r^2 along each ray from p, so the supremum is the largest
# feasible r over all directions: a scan in r with bisection at the last feasible crossing, over a dense set of
# directions on the k-sphere, then a local refinement of the best direction.
# --------------------------------------------------------------------------------------------------------------

def _orth_basis(vectors, tol=1e-12, target: int | None = None):
    """Orthonormal basis of span(vectors). With target, completed by orthogonal directions up to
    min(target, d): when the centres are degenerate (p in the span of the others) a maximizer can lie off their
    affine hull, and by the rotational symmetry about that hull any one orthogonal direction captures it."""
    Vm = np.array([v for v in vectors]).T  # d x k
    if Vm.size == 0:
        return np.zeros((len(vectors[0]), 0))
    U, S, _ = np.linalg.svd(Vm, full_matrices=False)
    keep = S > tol * max(S.max(), 1e-300)
    Q = U[:, keep]
    if target is not None:
        d = Vm.shape[0]
        rng = np.random.default_rng(12345)
        while Q.shape[1] < min(target, d):
            v = rng.standard_normal(d)
            v -= Q @ (Q.T @ v)
            n = np.linalg.norm(v)
            if n > 1e-8:
                Q = np.column_stack([Q, v / n])
    return Q


def _sphere_dirs(k: int, n: int) -> np.ndarray:
    if k == 1:
        return np.array([[1.0], [-1.0]])
    if k == 2:
        th = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
        return np.column_stack([np.cos(th), np.sin(th)])
    i = np.arange(n) + 0.5  # Fibonacci sphere
    phi = np.arccos(1.0 - 2.0 * i / n)
    th = math.pi * (1.0 + 5.0 ** 0.5) * i
    return np.column_stack([np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)])


def farthest_on_rays(Fz, dirs: np.ndarray, r_hi: float, n_scan: int = 500, n_bis: int = 64):
    """For each direction (rows of dirs, in subspace coordinates) the largest r in [0, r_hi] with Fz(r * dir) < 0,
    or -1 if no scanned r is feasible. Fz maps an (N, k) array of subspace points to constraint values."""
    rg = np.concatenate([[0.0], np.geomspace(r_hi * 1e-9, r_hi, n_scan)])
    N, k = dirs.shape
    pts = (dirs[:, None, :] * rg[None, :, None]).reshape(-1, k)
    feas = (Fz(pts) < 0).reshape(N, len(rg))
    out = np.full(N, -1.0)
    has = feas.any(axis=1)
    last = np.where(has, len(rg) - 1 - np.argmax(feas[:, ::-1], axis=1), -1)
    lo = np.where(has, rg[np.clip(last, 0, None)], 0.0)
    hi = np.where(has & (last < len(rg) - 1), rg[np.clip(last + 1, 0, len(rg) - 1)], lo)
    open_ = has & (last < len(rg) - 1)
    for _ in range(n_bis):
        mid = 0.5 * (lo + hi)
        f = Fz(dirs * mid[:, None]) < 0
        lo = np.where(open_ & f, mid, lo)
        hi = np.where(open_ & ~f, mid, hi)
    out[has] = lo[has]
    return out


def sup_by_rays(Fz, k: int, r_hi: float, n_dirs: int = 20000, n_refine: int = 400):
    """max over directions of the farthest feasible r, with a local refinement of the best direction."""
    dirs = _sphere_dirs(k, n_dirs)
    r = farthest_on_rays(Fz, dirs, r_hi)
    j = int(np.argmax(r))
    best_r, best_d = float(r[j]), dirs[j]
    if best_r < 0:
        return -1.0, None
    rng = np.random.default_rng(0)
    step = 2.0 * math.pi / max(n_dirs, 8) ** (1.0 / max(k - 1, 1))
    for _ in range(n_refine // 40):
        cand = best_d[None, :] + step * rng.standard_normal((40, k))
        cand /= np.linalg.norm(cand, axis=1, keepdims=True)
        rc = farthest_on_rays(Fz, cand, r_hi)
        jj = int(np.argmax(rc))
        if rc[jj] > best_r:
            best_r, best_d = float(rc[jj]), cand[jj]
        else:
            step *= 0.6
    return best_r, best_d


def exact_sup_sg_ball(st: CandidateState, alpha: float, radius: float, n_dirs: int = 20000):
    """sup |x_{t+1} - x|^2 over { ell(x) < 4 H(W_sg(x)) } with |x| <= radius (the region D_0 = X, which contains the
    R_0-ball's part of X whenever R_0 >= (2 radius)^2), and its maximizer. Exact up to the ray search."""
    p = st.p
    one_m_iota, m, c_ell, n, e = _sg_reduced(st, alpha)
    Q = _orth_basis([m - p, n - p, -p], target=3)
    k = Q.shape[1]
    mz, nz, oz = Q.T @ (m - p), Q.T @ (n - p), Q.T @ (-p)
    s2b = st.sigma2 / st.b
    pp = float(p @ p)

    def Fz(Z):
        # x = p + Q z: |x - m|^2 = |z - mz|^2 (m - p lies in span Q), likewise for n and for the origin
        dm = np.einsum("ij,ij->i", Z - mz, Z - mz)
        dn = np.einsum("ij,ij->i", Z - nz, Z - nz)
        dx = np.einsum("ij,ij->i", Z - oz, Z - oz)  # |x|^2
        W = s2b * (st.w0 * dn + e)
        F = one_m_iota * dm + c_ell - 4.0 * stitched_H_ratio_vec(W, st.log2A, alpha)
        ball = dx - radius * radius
        return np.where(ball > 0, np.maximum(F, 1.0), F)

    r_hi = math.sqrt(pp) + radius
    r, dz = sup_by_rays(Fz, k, r_hi, n_dirs=n_dirs)
    if dz is None:
        return float("nan"), None
    return r * r, p + Q @ (r * dz)


# --------------------------------------------------------------------------------------------------------------
# The empirical-Bernstein candidate set: a certified bracket on its exact supremum.
#
# Upper bound: a superset. W(x) <= W(m) + <grad W(m), x - m> + lambda_max(M) |x - m|^2 (exact second-order Taylor
# of a quadratic, curvature replaced by its largest eigenvalue): isotropic about a centre n+. The range
# B(x) = max_s beta_s |x_s - x| <= max_s beta_s (|x_s - m| + |x - m|) =: B+(|x - m|). The boundary is nondecreasing
# in both arguments, so the relaxed set contains the exact one, and its supremum (rays in the 3-dimensional affine
# hull of p, m, n+ and the origin) bounds the exact supremum from above.
# Lower bound: a subset. The exact W with a range B- <= B (the maximum over a subset of the steps, which can only be
# smaller) gives a set inside the exact one, since the boundary is nondecreasing in the range; its farthest point
# over many directions in a Krylov subspace is an exact-feasible point, then pushed outward along its own ray with
# the exact range.
# --------------------------------------------------------------------------------------------------------------

def _range_pareto(st: CandidateState, centre: np.ndarray):
    """The lines rho -> c_s + beta_s rho (c_s = beta_s |x_s - centre|) that can be maximal for some rho >= 0, and
    their step indices."""
    k = st.k
    beta = 2.0 * st.G * np.exp2(st.r_l2[:k] - st.log2A) * st.r_eta[:k]
    c = beta * np.linalg.norm(st.r_x[:k] - centre[None, :], axis=1)
    order = np.argsort(-beta, kind="stable")
    cm = np.maximum.accumulate(c[order])
    keep = np.ones(k, dtype=bool)
    keep[1:] = c[order][1:] > cm[:-1]
    sel = order[keep]
    return beta[sel], c[sel], sel


def B_exact(st: CandidateState, X: np.ndarray, chunk: int = 4096) -> np.ndarray:
    X = np.atleast_2d(X)
    k = st.k
    beta = 2.0 * st.G * np.exp2(st.r_l2[:k] - st.log2A) * st.r_eta[:k]
    out = np.zeros(len(X))
    for i in range(0, k, chunk):
        xs = st.r_x[i:min(i + chunk, k)]
        dist = np.sqrt(np.maximum(0.0, np.einsum("ij,ij->i", X, X)[:, None] - 2.0 * X @ xs.T
                                  + np.einsum("ij,ij->i", xs, xs)[None, :]))
        out = np.maximum(out, np.max(dist * beta[None, i:min(i + chunk, k)], axis=1))
    return out


def eb_bracket(st: CandidateState, alpha: float, radius: float, n_dirs_ub: int = 20000, n_dirs_lb: int = 3000,
               seed: int = 0):
    """(upper bound, lower bound, lower-bound point) for sup |x_{t+1} - x|^2 over the exact time-t
    empirical-Bernstein candidate set intersected with the ball |x| <= radius."""
    p = st.p
    d = st.d
    one_m_iota = 1.0 - st.iota
    c_vec = st.p - st.iota * st.x_t0 + st.pi1
    m = c_vec / one_m_iota
    const = float(st.p @ st.p) - st.iota * float(st.x_t0 @ st.x_t0) - st.N + st.pi0
    c_ell = const - one_m_iota * float(m @ m)
    M, v, cW = st.M, st.v, st.c
    lam = float(np.linalg.eigvalsh(M).max())
    Wm = float(m @ M @ m) - 2.0 * float(v @ m) + cW
    gW = 2.0 * (M @ m - v)
    n_plus = m - gW / (2.0 * lam)
    e_plus = Wm - float(gW @ gW) / (4.0 * lam)
    beta_p, c_p, sel_p = _range_pareto(st, m)
    b, log2A = st.b, st.log2A

    def Bplus(rho):
        return np.max(c_p[None, :] + beta_p[None, :] * rho[:, None], axis=1)

    r_hi = float(np.linalg.norm(p)) + radius
    # ---- upper bound in the affine hull of p, m, n+ and the origin
    Q = _orth_basis([m - p, n_plus - p, -p], target=3)
    mz, nz, oz = Q.T @ (m - p), Q.T @ (n_plus - p), Q.T @ (-p)

    def Fz_up(Z):
        dm = np.einsum("ij,ij->i", Z - mz, Z - mz)
        dn = np.einsum("ij,ij->i", Z - nz, Z - nz)
        dx = np.einsum("ij,ij->i", Z - oz, Z - oz)
        F = one_m_iota * dm + c_ell - eb_B_ratio_vec(lam * dn + e_plus, Bplus(np.sqrt(dm)), log2A, b, alpha)
        return np.where(dx > radius * radius, np.maximum(F, 1.0), F)

    r_up, dz_up = sup_by_rays(Fz_up, Q.shape[1], r_hi, n_dirs=n_dirs_ub)
    ub = r_up * r_up if dz_up is not None else float("nan")
    # ---- lower bound: exact W, range B+, directions in a Krylov subspace
    evals, evecs = np.linalg.eigh(M)
    vecs = [m - p, n_plus - p, -p, M @ (m - p), M @ (-p), M @ (M @ (m - p))]
    vecs += [evecs[:, -j] for j in range(1, min(5, d) + 1)]
    K = _orth_basis(vecs)
    kdim = K.shape[1]
    zm = K.T @ (m - p)
    KMK = K.T @ M @ K
    Wp = float(p @ M @ p) - 2.0 * float(v @ p) + cW
    gp = K.T @ (2.0 * (M @ p - v))
    pp = float(p @ p)
    pK = K.T @ p

    # B- : the exact range over a subset S' of the steps (the Pareto lines and the last 32 steps), a lower bound
    sub_idx = np.unique(np.concatenate([sel_p, np.arange(max(0, st.k - 32), st.k)]))
    beta_all = 2.0 * st.G * np.exp2(st.r_l2[:st.k] - st.log2A) * st.r_eta[:st.k]
    bS = beta_all[sub_idx]
    dS = p[None, :] - st.r_x[sub_idx]          # p - x_s
    dS2 = np.einsum("ij,ij->i", dS, dS)
    KdS = dS @ K                               # rows: K'(p - x_s)

    def Bminus(Z):
        # |x - x_s|^2 = |p - x_s|^2 + 2 z'K'(p - x_s) + |z|^2 for x = p + K z
        q = dS2[None, :] + 2.0 * Z @ KdS.T + np.einsum("ij,ij->i", Z, Z)[:, None]
        return np.max(np.sqrt(np.maximum(q, 0.0)) * bS[None, :], axis=1)

    def Fz_lo(Z):
        dm = np.einsum("ij,ij->i", Z - zm, Z - zm)
        W = Wp + Z @ gp + np.einsum("ij,jk,ik->i", Z, KMK, Z)
        dx = pp + 2.0 * (Z @ pK) + np.einsum("ij,ij->i", Z, Z)
        F = one_m_iota * dm + c_ell - eb_B_ratio_vec(W, Bminus(Z), log2A, b, alpha)
        return np.where(dx > radius * radius, np.maximum(F, 1.0), F)

    rng = np.random.default_rng(seed)
    dirs = rng.standard_normal((n_dirs_lb, kdim))
    if dz_up is not None:
        d_up = K.T @ (Q @ dz_up)
        if np.linalg.norm(d_up) > 0:
            dirs[0] = d_up
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    rr = np.concatenate([farthest_on_rays(Fz_lo, dirs[i:i + 500], r_hi, n_scan=300, n_bis=50)
                         for i in range(0, len(dirs), 500)])
    j = int(np.argmax(rr))
    best_r, best_d = float(rr[j]), dirs[j]
    step = 0.3
    for _ in range(30):
        cand = best_d[None, :] + step * rng.standard_normal((60, kdim))
        cand /= np.linalg.norm(cand, axis=1, keepdims=True)
        rc = farthest_on_rays(Fz_lo, cand, r_hi, n_scan=300, n_bis=50)
        jj = int(np.argmax(rc))
        if rc[jj] > best_r:
            best_r, best_d = float(rc[jj]), cand[jj]
        else:
            step *= 0.7
    if best_r < 0:
        return ub, float("nan"), None
    # push outward along the best ray with the exact range (the set along this ray can only be larger)
    e_full = K @ best_d

    def F_exact_ray(r):
        X = p[None, :] + np.outer(np.atleast_1d(r), e_full)
        F = st.ell(X) - eb_B_ratio_vec(st.W_eb(X), B_exact(st, X), log2A, b, alpha)
        return np.where(np.einsum("ij,ij->i", X, X) > radius * radius, np.maximum(F, 1.0), F)

    # the two evaluation paths round differently; at a stitching jump of Gamma (W crossing a power of two) the
    # bisection's last feasible point can sit within rounding of the jump, so back off until the full evaluation
    # agrees that the point is feasible
    lo = best_r
    for kk in range(60):
        if F_exact_ray(lo)[0] < 0:
            break
        lo = best_r * (1.0 - 1e-13 * 2.0 ** kk)
    else:
        return ub, float("nan"), None
    assert F_exact_ray(lo)[0] < 0, "the lower-bound point must be exact-feasible"
    grid = np.linspace(lo, min(r_hi, max(lo, math.sqrt(ub) if ub == ub else lo) * 1.001), 40)
    Fg = F_exact_ray(grid)
    feas = Fg < 0
    if not feas.any():  # the batched evaluation rounds differently at a stitching jump: keep the verified point
        return ub, lo * lo, p + lo * e_full
    last = int(np.nonzero(feas)[0].max())
    lo = float(grid[last])
    if last < len(grid) - 1:
        hi = float(grid[last + 1])
        for _ in range(50):
            mid = 0.5 * (lo + hi)
            if F_exact_ray(mid)[0] < 0:
                lo = mid
            else:
                hi = mid
    x_lb = p + lo * e_full
    return ub, lo * lo, x_lb
