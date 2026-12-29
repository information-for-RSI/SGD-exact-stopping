"""Certificates for momentum and Muon: the source's bound, and its exact accounts, on the realized path.

The certificate is the one of Aolaritei, Dupuis, Haddouche and Rebeschini (arXiv:2612.39558). Every step also adds up
each term of the exact accounts of certificate minus truth, so that at any time

    sum|h_s|^2       = sum|xi_s|^2 + sum|v_s|^2 - 2 sum<v_s, xi_s>                              (noise account)
    B_t - sum|q_s|^2 = terminal + initial gap + smoothness + completed square + boundary         (account of B)
    C_t - sum|q_s|^2 = terminal + initial gap + first gradient + smoothness + Young + Lipschitz
                       + recursion + 2 boundary                                                  (account of C)
    U_t - A_t        = triangle + Jensen + radius                                                (account of the gap)

The noise event is the ball sum|g_s - c_s|^2 <= rho_t^2. It gives a further bound on the average gradient norm A_t,
and so does the ball obtained by adding the descent inequality with a multiplier kappa. Here g_s is the true gradient,
M_s the momentum, q_s = g_s - M_s + L eta_s D_s, v_s = M_{s-1} - g_s, xi_s = G_s - g_s, h_s = G_s - M_{s-1} and
c_s = (M_{s-1} + 2 G_s)/3.

Problems, both f(W) = |W W' - Sigma|_F^2 / 4 with W of size d x k:

- "synthetic": Sigma = V diag(125^(-(i-1)/4)) V', d=100, r=k=5, and x = V diag(sqrt(3 lambda)) u with u uniform on
  [-1, 1]^5. The iterates stay in the span of V and W_1, so the run is carried in its 10 coordinates.
- "covertype": Sigma is the second-moment matrix of the forest cover rows (the ten quantitative columns standardized,
  the 44 indicators left as 0/1, a bias column of ones, then each row scaled to unit norm; d=55, k=5), and a minibatch
  is drawn from the rows with replacement, so the stochastic gradient is unbiased for this Sigma exactly.

One arm is one problem at one minibatch size. It runs the four algorithms on all seeds together, as the leading axes
(algorithm, seed), and every algorithm of a seed reads the same minibatches.

    python momentum_certificates.py --arm p1_b512 --out results/momentum_p1_b512.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

ALGS = ("sgdm", "muon", "ns_muon", "rsd")
ALG_NAMES = {
    "sgdm": "SGD with momentum",
    "muon": "ideal Muon",
    "ns_muon": "Newton-Schulz Muon",
    "rsd": "regularized steepest descent",
}
ARMS = {
    "p1_b512": ("synthetic", 512),
    "p1_b64": ("synthetic", 64),
    "p2_b512": ("covertype", 512),
    "p2_b64": ("covertype", 64),
}
KAPPA_OVER_L = np.array([0.0, 0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0])
I_BALL, I_2L = 0, 5
FLAGS = ("event_all", "cov_U", "cov_B", "cov_C", "cov_ball", "cov_k2L", "cov_min", "nested")
RESIDUALS = ("res_noise", "res_ledger_B", "res_ledger_C", "res_gap", "res_ball")
NS_COEF = (3.4445, -4.7750, 2.0315)
NS_STEPS, NS_DELTA = 5, 1e-7
RADIUS, TAU = 2.0, 8.76
GRAM_FALLBACK = 1e-6  # smallest over largest eigenvalue of M'M below which the polar factor is taken from an SVD


def momentum_weight(t: int) -> float:
    return 0.1 * ((1 + TAU) / (t + TAU)) ** 0.5


def stepsize(alg: str, t: int) -> float:
    return 0.1 * (1 + t) ** (-0.75 if alg in ("muon", "ns_muon") else -0.5)


def record_times(T: int, n: int = 66) -> np.ndarray:
    return np.unique(np.rint(np.logspace(0, np.log10(T), n)).astype(int))


# ---------------------------------------------------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------------------------------------------------


def prepare_rows(X: np.ndarray) -> np.ndarray:
    """Standardize the ten quantitative columns, keep the indicators, append a bias, scale each row to unit norm."""
    X = np.array(X, dtype=np.float64)
    X[:, :10] = (X[:, :10] - X[:, :10].mean(axis=0)) / X[:, :10].std(axis=0)
    X = np.column_stack([X, np.ones(len(X))])
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    return X


def load_covertype(allow_download: bool = False) -> np.ndarray:
    from sklearn.datasets import fetch_covtype

    data = fetch_covtype(download_if_missing=allow_download).data
    if data.shape != (581012, 54) or not np.isin(data[:, 10:], (0.0, 1.0)).all():
        raise ValueError(f"unexpected forest cover layout {data.shape}")
    return prepare_rows(data)


def standin_rows(n: int = 20000, seed: int = 7) -> np.ndarray:
    """Synthetic rows with the layout of forest cover, for a machine without the data."""
    rng = np.random.default_rng(seed)
    X = np.zeros((n, 54))
    X[:, :10] = rng.standard_normal((n, 10)) @ np.diag(np.linspace(1, 3, 10))
    X[np.arange(n), 10 + rng.integers(0, 4, n)] = 1
    X[np.arange(n), 14 + rng.integers(0, 40, n)] = 1
    return prepare_rows(X)


class Synthetic:
    name = "synthetic"

    def __init__(self, seeds: list[int], b: int, k: int = 5, d: int = 100, r: int = 5, reduce: bool = True) -> None:
        self.b, self.k, self.d, self.r, self.n = b, k, d, r, len(seeds)
        lam = 125.0 ** (-np.arange(r) / (r - 1))
        V = np.linalg.qr(np.random.default_rng([2612, 0]).standard_normal((d, r)))[0]
        self.scale = np.sqrt(3 * lam)
        self.B = float(3 * lam.sum())
        self.lambda1 = float(lam[0])
        self.fstar = float((lam[k:] ** 2).sum() / 4)
        W1, Vr, Sig = [], [], []
        for s in seeds:
            W = np.linalg.qr(np.random.default_rng([2612, 1, s]).standard_normal((d, k)))[0]
            Q = np.linalg.qr(np.column_stack([V, W]))[0] if reduce else np.eye(d)
            W1.append(Q.T @ W)
            Vr.append(Q.T @ V)
            Sig.append((Q.T @ V * lam) @ (V.T @ Q))
        self.W1, self.Vr, self.Sigma = np.stack(W1), np.stack(Vr), np.stack(Sig)
        self.rngs = [np.random.default_rng([2612, 2, b, s]) for s in seeds]

    def draw(self, m: int) -> None:
        C = []
        for rng in self.rngs:
            x = rng.uniform(-1.0, 1.0, (m, self.b, self.r)) * self.scale
            C.append(x.swapaxes(-1, -2) @ x / self.b)
        self.C = np.stack(C, axis=1)  # (m, n, r, r)

    def batch_times(self, j: int, W: np.ndarray) -> np.ndarray:
        """(1/b) sum x x' applied to W of shape (n, p, q), for step j of the block drawn."""
        return self.Vr @ (self.C[j] @ (self.Vr.swapaxes(-1, -2) @ W))


class Rows:
    name = "covertype"

    def __init__(self, X: np.ndarray, seeds: list[int], b: int, k: int = 5) -> None:
        self.X, self.b, self.k, self.n = X, b, k, len(seeds)
        self.d = X.shape[1]
        S = X.T @ X / len(X)
        S = (S + S.T) / 2
        lam = np.linalg.eigvalsh(S)[::-1]
        self.eigs = lam
        self.B = float((X * X).sum(axis=1).max())
        self.lambda1 = float(lam[0])
        self.fstar = float((lam[k:] ** 2).sum() / 4)
        self.W1 = np.stack(
            [np.linalg.qr(np.random.default_rng([2612, 3, s]).standard_normal((self.d, k)))[0] for s in seeds]
        )
        self.Sigma = np.broadcast_to(S, (self.n, self.d, self.d))
        self.rngs = [np.random.default_rng([2612, 4, b, s]) for s in seeds]

    def draw(self, m: int) -> None:
        self.idx = np.stack([rng.integers(0, len(self.X), (m, self.b)) for rng in self.rngs], axis=1)  # (m, n, b)

    def batch_times(self, j: int, W: np.ndarray) -> np.ndarray:
        rows = self.X.take(self.idx[j], axis=0)  # (n, b, d)
        return rows.swapaxes(-1, -2) @ (rows @ W) / self.b


# ---------------------------------------------------------------------------------------------------------------------
# Update maps
# ---------------------------------------------------------------------------------------------------------------------


def polar_gram(M: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    """Polar factor and nuclear norm of each M[i] through the k x k Gram matrix, with an SVD where it is ill-posed."""
    w, V = np.linalg.eigh(M.swapaxes(-1, -2) @ M)
    s = np.sqrt(np.clip(w, 0.0, None))
    bad = ~(w[:, 0] > GRAM_FALLBACK * w[:, -1])
    inv = 1.0 / np.where(s > 0, s, 1.0)
    D = M @ ((V * inv[:, None, :]) @ V.swapaxes(-1, -2))
    nuc = s.sum(axis=-1)
    if bad.any():
        U, sv, Vt = np.linalg.svd(M[bad], full_matrices=False)
        keep = sv > sv[:, :1] * max(M.shape[-2:]) * np.finfo(float).eps
        D[bad] = (U * keep[:, None, :]) @ Vt
        nuc[bad] = sv.sum(axis=-1)
    return D, nuc, int(bad.sum())


def newton_schulz(M: np.ndarray) -> np.ndarray:
    """X <- c1 X + c3 (X X') X + c5 (X X')^2 X, written as X times a k x k polynomial in X'X."""
    X = M / (np.sqrt((M * M).sum(axis=(-1, -2), keepdims=True)) + NS_DELTA)
    c1, c3, c5 = NS_COEF
    eye = np.eye(M.shape[-1])
    for _ in range(NS_STEPS):
        Z = X.swapaxes(-1, -2) @ X
        X = X @ (c1 * eye + c3 * Z + c5 * (Z @ Z))
    return X


def directions(algs: tuple[str, ...], M: np.ndarray) -> tuple[np.ndarray, int]:
    D = np.empty_like(M)
    fallbacks = 0
    for i, alg in enumerate(algs):
        if alg == "sgdm":
            D[i] = M[i]
        elif alg == "ns_muon":
            D[i] = newton_schulz(M[i])
        else:
            P, nuc, bad = polar_gram(M[i])
            fallbacks += bad
            D[i] = P if alg == "muon" else P * nuc[:, None, None]
    return D, fallbacks


# ---------------------------------------------------------------------------------------------------------------------
# One arm
# ---------------------------------------------------------------------------------------------------------------------


def dot(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Frobenius inner product over the last two axes of (algorithm, seed, p, k) arrays."""
    return np.einsum("...ij,...ij->...", A, B)


def relative(lhs: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    return np.abs(lhs - rhs) / np.maximum(np.maximum(np.abs(lhs), np.abs(rhs)), 1e-300)


def run_arm(problem: Synthetic | Rows, T: int, algs: tuple[str, ...] = ALGS, alpha: float = 0.05,
            block: int = 128, n_record: int = 66, progress: bool = False) -> tuple[dict, dict]:
    """Run one arm. Returns (arrays of shape (times, algorithms, seeds), metadata).

    "gap_boundary" is the boundary term of the account of B; the account of C carries it twice. The flags say whether the event, or a bound,
    has held at every step up to the recorded time. The ball |W|_op <= R is checked at every step: an eigenvalue is
    computed whenever |W'W|_F does not already certify it, "first_exit_step" is the first iterate outside (-1: none),
    and "max_op_norm" is the largest norm among the iterates so checked and those at the recorded times.
    """
    start = time.time()
    n, k, b, A = problem.n, problem.k, problem.b, len(algs)
    Sigma = problem.Sigma
    R = RADIUS
    L = 2 * R**2 + max(R**2, problem.lambda1)
    sig2 = problem.B**2 * R**2 / b
    lg = np.log(1 / alpha)
    fstar = problem.fstar
    Sig2norm = (Sigma * Sigma).sum(axis=(-1, -2))

    def objective(W: np.ndarray, WtW: np.ndarray, SW: np.ndarray) -> np.ndarray:
        return (dot(WtW, WtW) - 2 * dot(W, SW) + Sig2norm) / 4

    W = np.repeat(problem.W1[None], A, axis=0)
    p = W.shape[-2]

    def T_(X: np.ndarray) -> np.ndarray:
        return X.swapaxes(-1, -2)

    WtW = T_(W) @ W
    SW = Sigma @ W
    g = W @ WtW - SW
    f1 = objective(W, WtW, SW)
    g1sq = dot(g, g)
    Delta = f1 - fstar
    moved = W - g / L
    assert (np.linalg.eigvalsh(T_(moved) @ moved)[..., -1] <= R**2).all(), "W_1 - grad/L left the ball"
    assert (np.linalg.eigvalsh(WtW)[..., -1] <= R**2).all(), "W_1 is outside the ball"

    a1 = momentum_weight(1)
    zeros = np.zeros((A, n))
    M = np.zeros_like(W)
    W_prev, g_prev, e_prev = W.copy(), g.copy(), -g
    Bt = 2 * L * Delta + 4 * sig2 * lg
    Ct = (4 / a1 - 2) * L * Delta + 8 * sig2 * lg
    K = len(KAPPA_OVER_L)
    kap = (KAPPA_OVER_L * L)[:, None, None]
    sums = {key: zeros.copy() for key in
            ("Ssum", "N", "qsum", "gsum", "tri", "smooth", "square", "v2", "vx", "h2", "xi2", "young", "lip", "rec",
             "ell", "ecd", "edd")}
    cnorm = np.zeros((K, A, n))
    flags = {key: np.ones((A, n), bool) for key in FLAGS}
    min_j = np.full((A, n), np.inf)
    first_exit = np.full((A, n), -1)
    max_op = np.sqrt(np.linalg.eigvalsh(WtW)[..., -1])
    fallbacks = 0
    times = record_times(T, n_record)
    where = {int(t): i for i, t in enumerate(times)}
    out: dict[str, np.ndarray] = {}

    def keep(i: int, name: str, value: np.ndarray) -> None:
        if name not in out:
            out[name] = np.zeros((len(times), *np.shape(value)), dtype=np.asarray(value).dtype)
        out[name][i] = value

    for t in range(1, T + 1):
        j = (t - 1) % block
        if j == 0:
            problem.draw(min(block, T - t + 1))
            if progress and (t - 1) % (block * 100) == 0:
                print(f"  step {t} of {T}, {time.time() - start:.0f} s", flush=True)
        a, a_next = momentum_weight(t), momentum_weight(t + 1)
        eta = np.array([stepsize(alg, t) for alg in algs])[:, None]
        eta4 = eta[..., None, None]

        # The sample gradient, the momentum before and after it, and the direction.
        Wcat = W.transpose(1, 2, 0, 3).reshape(n, p, A * k)
        SbW = problem.batch_times(j, Wcat).reshape(n, p, A, k).transpose(2, 0, 1, 3)
        WWtW = W @ WtW
        G = WWtW - SbW
        h = G - M
        v = M - g
        xi = G - g
        c = (M + 2 * G) / 3
        M = M + a * h
        e = M - g
        D, bad = directions(algs, M)
        fallbacks += bad
        H = -eta4 * D
        LetaD = L * eta4 * D
        W_next = W + H

        # The certificate.
        h2 = dot(h, h)
        D2 = dot(D, D)
        dW = W - W_prev
        dW2 = dot(dW, dW)
        Ot = -2 * L * eta * dot(M, D) + 2 * L**2 * eta**2 * D2
        Ct = Ct + 2 * a * h2 + 4 * L**2 / a**2 * dW2 + Ot
        Bt = Bt + (a**2 + 2 * (1 - a) ** 2) * h2 + Ot
        corrected = M - LetaD
        q = g - corrected
        sn = np.sqrt(dot(corrected, corrected))
        qn2 = dot(q, q)
        gn = np.sqrt(dot(g, g))
        sums["Ssum"] += sn
        sums["N"] += qn2
        sums["qsum"] += np.sqrt(qn2)
        sums["gsum"] += gn
        sums["tri"] += sn + np.sqrt(qn2) - gn

        # Smoothness: the exact remainder f(W+H) - f(W) - <g,H>, from k x k products.
        C_ = T_(W) @ H
        H2 = T_(H) @ H
        SH = Sigma @ H
        quad = dot(C_, C_) - dot(H, SH)
        delta2 = 2 * dot(WtW, H2) + 2 * dot(C_, T_(C_)) + 4 * dot(C_, H2) + dot(H2, H2)
        remainder = quad / 2 + delta2 / 4
        js = L**2 * eta**2 * D2 - 2 * L * remainder
        sums["smooth"] += js
        min_j = np.minimum(min_j, js)

        # The noise account and the event.
        sq = v + 2 * (1 - a) * h
        sums["square"] += 0.5 * dot(sq, sq)
        sums["v2"] += dot(v, v)
        sums["vx"] += dot(v, xi)
        sums["h2"] += h2
        sums["xi2"] += dot(xi, xi)
        boundary = 0.5 * sums["v2"] + 4 * sig2 * lg - 2 * sums["vx"]

        # The terms of C.
        u = g_prev - g
        u2 = dot(u, u)
        bb = 1 / a - 1.5
        yv = e_prev - 2 * bb * u
        sums["young"] += 0.5 * dot(yv, yv) + (5 / a - 3) * u2
        sums["lip"] += 2 / a**2 * (L**2 * dW2 - u2)
        e2 = dot(e, e)
        rec_now = sums["rec"] + (2 / a - 1) * e2  # the last step of the horizon carries w_t = 1/a_t
        sums["rec"] += (2 * (1 / a - 1 / a_next) + 1) * e2

        # The event as a ball, with the descent inequality added kappa times.
        gc = g - c
        sums["ell"] += dot(gc, gc)
        cc, cd = dot(c, c), dot(c, D)
        sums["ecd"] += eta * cd
        sums["edd"] += eta**2 * D2
        cnorm += np.sqrt(np.maximum(cc - 2 * kap / 3 * eta * cd + (kap / 3) ** 2 * eta**2 * D2, 0.0))
        rho2 = (2 / 3) * (4 * sig2 * lg + kap * Delta + (2 / 3) * sums["h2"] - kap * sums["ecd"]
                          + (kap * L / 2 + kap**2 / 6) * sums["edd"])

        # Bounds at this step, and whether each has held at every step.
        S_t = sums["Ssum"] / t
        U_B = S_t + np.sqrt(np.maximum(Bt, 0) / t)
        U_C = S_t + np.sqrt(np.maximum(Ct, 0) / t)
        X = np.minimum(Bt, Ct)
        U = S_t + np.sqrt(np.maximum(X, 0) / t)
        ball = cnorm / t + np.sqrt(np.maximum(rho2, 0) / t)
        best = ball.min(axis=0)
        At = sums["gsum"] / t
        flags["event_all"] &= boundary >= 0
        flags["cov_U"] &= U >= At
        flags["cov_B"] &= U_B >= At
        flags["cov_C"] &= U_C >= At
        flags["cov_ball"] &= ball[I_BALL] >= At
        flags["cov_k2L"] &= ball[I_2L] >= At
        flags["cov_min"] &= best >= At
        flags["nested"] &= ball[I_2L] <= U_B * (1 + 1e-12)

        # Advance, and check the ball at the new point.
        W_prev, g_prev, e_prev = W, g, e
        W = W_next
        WtW = T_(W) @ W
        SW = Sigma @ W
        g = W @ WtW - SW
        near = np.sqrt(dot(WtW, WtW)) > R**2  # |W|_op^2 <= |W'W|_F, so only these need an eigenvalue
        if near.any():
            op = np.sqrt(np.linalg.eigvalsh(WtW)[..., -1])
            max_op = np.maximum(max_op, op)
            first_exit = np.where((op > R) & (first_exit < 0), t + 1, first_exit)

        if t in where:
            i = where[t]
            N = sums["N"]
            terminal = 2 * L * (objective(W, WtW, SW) - fstar)
            initial = 2 * L * (Delta - (f1 - fstar))
            grad1 = 2 * (1 / a1 - 1) * (2 * L * Delta - g1sq) * np.ones((A, 1))
            young, lip = 2 * sums["young"], 2 * sums["lip"]
            triangle = sums["tri"] / t
            jensen = np.sqrt(N / t) - sums["qsum"] / t
            radius = np.sqrt(np.maximum(X, 0) / t) - np.sqrt(N / t)
            account_B = terminal + initial + sums["smooth"] + sums["square"] + boundary
            account_C = terminal + initial + grad1 + sums["smooth"] + young + lip + rec_now + 2 * boundary
            for name, value in (
                ("A", At), ("U", U), ("U_B", U_B), ("U_C", U_C), ("S_over_t", S_t), ("B", Bt), ("C", Ct), ("N", N),
                ("gap_terminal", terminal), ("gap_initial", initial), ("gap_smooth", sums["smooth"]),
                ("gap_square", sums["square"]), ("gap_boundary", boundary), ("gap_grad1", grad1),
                ("gap_young", young), ("gap_lipschitz", lip), ("gap_recursion", rec_now),
                ("h2", sums["h2"]), ("xi2", sums["xi2"]), ("v2", sums["v2"]), ("vx", sums["vx"]),
                ("triangle", triangle), ("jensen", jensen), ("radius", radius),
                ("bound_ball", ball[I_BALL]), ("bound_k2L", ball[I_2L]), ("bound_min", best),
                ("kappa_min", KAPPA_OVER_L[ball.argmin(axis=0)]),
                ("res_noise", relative(sums["h2"], sums["xi2"] + sums["v2"] - 2 * sums["vx"])),
                ("res_ledger_B", relative(Bt - N, account_B)), ("res_ledger_C", relative(Ct - N, account_C)),
                ("res_gap", relative(U - At, triangle + jensen + radius)),
                ("res_ball", relative(1.5 * sums["ell"] + 4 * sig2 * lg,
                                    (2 / 3) * sums["h2"] + 2 * sums["vx"] - 0.5 * sums["v2"] + 4 * sig2 * lg)),
                ("op_norm", np.sqrt(np.linalg.eigvalsh(WtW)[..., -1])),
                *flags.items(),
            ):
                keep(i, name, np.array(value))
            max_op = np.maximum(max_op, out["op_norm"][i])

    out["t"] = times
    meta = {
        "problem": problem.name, "algorithms": list(algs), "b": b, "T": T, "seeds": n, "d": problem.d, "k": k,
        "R": R, "L": L, "B": problem.B, "sigma2": sig2, "alpha": alpha, "lambda1": problem.lambda1, "fstar": fstar,
        "Delta": Delta[0].tolist(), "grad1_sq": g1sq[0].tolist(), "kappa_over_L": KAPPA_OVER_L.tolist(),
        "max_op_norm": max_op.tolist(), "first_exit_step": first_exit.tolist(), "min_smoothness_term": min_j.tolist(),
        "svd_fallbacks": fallbacks, "wall_s": time.time() - start, "numpy": np.__version__,
    }
    return out, meta


def make_problem(name: str, b: int, seeds: int, pool: str = "covertype", allow_download: bool = False,
                 reduce: bool = True) -> Synthetic | Rows:
    ids = list(range(seeds))
    if name == "synthetic":
        return Synthetic(ids, b, reduce=reduce)
    X = standin_rows() if pool == "standin" else load_covertype(allow_download)
    return Rows(X, ids, b)


def save(path: Path, out: dict, meta: dict) -> None:
    """Write one arm as compact JSON at full precision; flags as 0 and 1."""
    path.parent.mkdir(parents=True, exist_ok=True)
    values = {key: (v.astype(int) if v.dtype == bool else v).tolist() for key, v in out.items() if key != "t"}
    with path.open("w") as f:
        json.dump({"meta": meta, "t": out["t"].tolist(), "values": values}, f, separators=(",", ":"),
                  allow_nan=False)
        f.write("\n")


def load(path: Path) -> tuple[dict, dict]:
    row = json.loads(path.read_text())
    out = {key: np.asarray(v) for key, v in row["values"].items()}
    out["t"] = np.asarray(row["t"])
    for key in FLAGS:
        out[key] = out[key].astype(bool)
    return out, row["meta"]


def summary(out: dict, meta: dict) -> dict:
    """Final-time values by algorithm, medians over seeds, with the worst identity residuals and the flags."""
    rows = {}
    for a, alg in enumerate(meta["algorithms"]):
        last = {key: float(np.median(out[key][-1, a])) for key in
                ("A", "U", "U_B", "U_C", "bound_ball", "bound_k2L", "bound_min")}
        last["worst_residual"] = {key: float(out[key][:, a].max())
                                  for key in RESIDUALS}
        last["flags_all_seeds"] = {key: bool(out[key][-1, a].all()) for key in FLAGS}
        last["max_op_norm"] = max(meta["max_op_norm"][a])
        last["left_ball"] = any(s >= 0 for s in meta["first_exit_step"][a])
        last["min_smoothness_term"] = min(meta["min_smoothness_term"][a])
        rows[alg] = last
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--arm", choices=sorted(ARMS), required=True)
    ap.add_argument("--T", type=int, default=100_000)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--pool", choices=("covertype", "standin"), default="covertype")
    ap.add_argument("--allow-download", action="store_true", help="let scikit-learn fetch forest cover")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    name, b = ARMS[args.arm]
    problem = make_problem(name, b, args.seeds, args.pool, args.allow_download)
    out, meta = run_arm(problem, args.T, alpha=args.alpha, progress=True)
    meta["arm"] = args.arm
    meta["pool"] = args.pool if name == "covertype" else None
    save(args.out, out, meta)
    print(json.dumps({"arm": args.arm, "wall_s": round(meta["wall_s"], 1), "final": summary(out, meta)}, indent=1))
    print(f"wrote {args.out} ({args.out.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
