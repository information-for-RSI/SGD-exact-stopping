"""Shared plumbing for the certificate benchmark experiments.

One import surface for the benchmark scripts covertype_schedule_benchmark,
conservatism_predictor, terminal_recovery_regimes, greedy_classic_power,
greedy_rule_variants and source_replication_control, and for the two scans
greedy_minimizer_scan and stationary_rule_misses; covertype_candidate
imports it for the forest-cover loader. It holds:

  * the sys.path bootstrap for the ledger engine beside this file,
  * the per-cell writer,
  * covertype acquisition in two standardization modes: by default every
    column is standardized, which mirrors covertype_decomposition.load_covertype
    line for line; with standardize="dense" (or COVTYPE_STANDARDIZE=dense)
    only the ten quantitative columns are standardized, the paper's reading
    of the source's "dense features" (the source's Section 5.1); plus
    explicit download control so cells hard-fail on a missing cache instead
    of silently re-downloading,
  * the certified-optimum cache (hinge barrier-Newton x* + ridge-logistic
    Newton x* on the full covertype pool, with duality-gap / gradient-norm
    receipts, solved once at prep time and verified in every cell),
  * the ridge-logistic covertype substrate (smooth; the substrate
    the terminal-recovery proposition's hypotheses admit — the hinge protocol is nonsmooth and
    is excluded by the proposition's own hypothesis),
  * the self-inflation prefix predictor (conservatism_predictor), and
  * the averaged-side terminal-recovery engine (terminal_recovery_regimes), which composes the
    certificate_ledger boundary functions and substrate classes and adds the
    full-gradient instrumentation the ledger engine does not record.

The boundary functions are imported from ``certificate_ledger``, and
``run_terminal_recovery`` copies that engine's update lines for the sums
and certificates the two share. It also forms certificates the engine does
not: the oracle averaged-side certificates, whose boundaries read the true
distances in place of the envelopes, and each certificate minus the
recovered terminal term.
``run_terminal_recovery`` is a second SGD + certificate loop. It never
calls ``run_ledger``, so an edit to ``run_ledger`` leaves it unchanged.
``crosscheck_vs_engine`` compares the two on a matched seed;
terminal_recovery_regimes runs that comparison on its synthetic cells
only and records the result.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np


# --------------------------------------------------------------------------- #
# sys.path bootstrap: the harnesses, the ledger engine and the writer sit       #
# beside this file.                                                            #
# --------------------------------------------------------------------------- #

PAPER_DIR = Path(__file__).resolve().parents[1]
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from persist_rows import persist_per_cell  # noqa: E402, F401

# The ledger engine of certificate_ledger.py, with its substrates,
# schedules and boundary functions.
from certificate_ledger import (  # noqa: E402
    HingePool,
    LedgerRun,
    LogisticPool,
    QuadraticSub,
    eb_B_abs,
    eb_B_ratio,
    run_ledger,
    sched_cert_greedy,
    sched_classic,
    sched_constant,
    sched_intrinsic,
    sched_lsb,
    stitched_H_abs,
    stitched_H_ratio,
)
from covertype_decomposition import (  # noqa: E402
    solve_hinge_xstar,
)

__all__ = [
    "ALPHA",
    "CovtypeCacheError",
    "HingePool",
    "LedgerRun",
    "LogisticPool",
    "MU",
    "QuadraticSub",
    "R0_PROTOCOL",
    "RADIUS",
    "RidgeLogisticPool",
    "build_covtype_hinge_pool",
    "build_covtype_logistic_pool",
    "certbench_cache_dir",
    "covtype_standardize_mode",
    "eb_B_abs",
    "eb_B_ratio",
    "late_slope",
    "load_covertype_signed",
    "make_logistic_pool",
    "make_quadratic",
    "persist_per_cell",
    "prep_covtype_pools",
    "run_ledger",
    "run_terminal_recovery",
    "sched_cert_greedy",
    "sched_classic",
    "sched_constant",
    "sched_intrinsic",
    "sched_lsb",
    "selfinflation_curves",
    "selfinflation_predict",
    "stitched_H_abs",
    "stitched_H_ratio",
]


# --------------------------------------------------------------------------- #
# Protocol constants (the anchor's, as in covertype_decomposition).                            #
# --------------------------------------------------------------------------- #

MU = 0.1
ALPHA = 0.01
RADIUS = math.sqrt(2.0 / MU)
R0_PROTOCOL = 8.0 / MU  # the anchor's deterministic ball-diameter^2 start


# --------------------------------------------------------------------------- #
# The synthetic substrates of certificate_ledger and schedule_sweep.          #
# --------------------------------------------------------------------------- #

def make_quadratic() -> QuadraticSub:
    """The certificate_ledger/schedule_sweep ball-projected anisotropic quadratic (cond 50)."""
    return QuadraticSub(
        d=20, mu=MU, cond=50.0, noise_scale=1.0, seed=1, radius=RADIUS,
    )


def make_logistic_pool() -> LogisticPool:
    """The certificate_ledger/schedule_sweep finite-pool ridge logistic (n=2000, d=15)."""
    return LogisticPool(n=2000, d=15, mu=MU, seed=3, radius=RADIUS)


def late_slope(t: np.ndarray, eta: np.ndarray, t_min: int = 2000) -> float:
    """Fitted late-run decay exponent of log(eta) vs log(t) (schedule_sweep's)."""
    m = t >= t_min
    if int(m.sum()) < 3:
        return float("nan")
    return float(np.polyfit(np.log(t[m]), np.log(eta[m]), 1)[0])


# --------------------------------------------------------------------------- #
# Covertype acquisition + certified-optimum cache.                            #
# --------------------------------------------------------------------------- #

class CovtypeCacheError(RuntimeError):
    """Raised when the covertype data or the cached x* is missing or fails
    a check, or when the data cannot be fetched. Cells NEVER download or
    re-solve silently."""


def certbench_cache_dir() -> Path:
    """Where the covertype x*/receipt cache lives.

    ``CERTBENCH_CACHE`` overrides it; the local default is a working
    directory beside this file.
    """
    env = os.environ.get("CERTBENCH_CACHE")
    if env:
        return Path(env)
    return Path(__file__).resolve().parent / "_certbench_cache"


# Which feature columns are standardized.
#
#   "all"    every one of the 54 columns, the 44 binary indicators
#            included. covertype_decomposition, covertype_schedule_benchmark, conservatism_predictor, terminal_recovery_regimes, greedy_classic_power and greedy_rule_variants
#            ran this. One indicator column has three nonzero rows of
#            581,012, so a standardized 1 there is 440.08 and the maximum
#            example norm is M = 440.13.
#   "dense"  the ten quantitative columns only; the indicators stay 0/1.
#            The source standardizes "dense features" (its Section 5.1).
#            This gives M = 13.93, and the recursion of the source's
#            worst-case baseline then first reaches 1e-3 at 1.6e9 gradient
#            lookups at b = 256, the count the source prints.
#
# The mode comes from an explicit argument or from the environment
# variable below, and defaults to "all".
COVTYPE_DENSE_COLUMNS = 10
STANDARDIZE_ENV = "COVTYPE_STANDARDIZE"
STANDARDIZE_MODES = ("all", "dense")


def covtype_standardize_mode(standardize: str | None = None) -> str:
    """The standardization mode in force: the argument, else the
    environment variable, else "all"."""
    mode = standardize or os.environ.get(STANDARDIZE_ENV) or "all"
    if mode not in STANDARDIZE_MODES:
        msg = f"covertype standardization mode {mode!r} not in {STANDARDIZE_MODES}"
        raise ValueError(msg)
    return mode


def load_covertype_signed(
    allow_download: bool = False, standardize: str | None = None,
) -> np.ndarray:
    """The covertype.binary rows: sklearn fetch_covtype, class 2 vs rest,
    standardized, bias appended, rows signed by label.

    With ``standardize="all"`` (the default) this mirrors
    ``covertype_decomposition.load_covertype`` line for line:
    every feature is standardized, with a zero-std guard. With
    ``standardize="dense"`` only the ten quantitative columns are
    standardized and the 44 indicators stay 0/1 (see the note above).

    Download control:

      * prep_covtype_pools runs with ``allow_download=True`` and fills
        scikit-learn's data directory (~/scikit_learn_data, or the
        directory that SCIKIT_LEARN_DATA names);
      * cells run with the default ``allow_download=False``, so a missing
        cache raises ``CovtypeCacheError`` (chained from sklearn's
        ``OSError``) instead of silently re-downloading inside a fan-out.
    """
    from sklearn.datasets import fetch_covtype

    mode = covtype_standardize_mode(standardize)

    try:
        ds = fetch_covtype(download_if_missing=allow_download)
    except OSError as exc:  # cache absent and download forbidden
        msg = (
            "covertype is not in scikit-learn's data directory and could not be "
            "fetched (allow_download=False, or the download failed; see the chained "
            "error). Fill it once from reproduce/ with "
            "python -c 'from sklearn.datasets import fetch_covtype; fetch_covtype()', "
            "or with certbench_shared.prep_covtype_pools(), which also writes the x* "
            "cache that build_covtype_hinge_pool and build_covtype_logistic_pool read"
        )
        raise CovtypeCacheError(msg) from exc
    Xr = ds.data.astype(np.float64)
    yr = np.where(ds.target == 2, 1.0, -1.0)  # covertype.binary: class 2 vs rest
    mu_ = Xr.mean(axis=0)
    sd = Xr.std(axis=0)
    sd[sd == 0] = 1.0
    if mode == "all":
        Xs = (Xr - mu_) / sd
    else:
        k = COVTYPE_DENSE_COLUMNS
        if Xr.shape[1] != 54 or not np.isin(Xr[:, k:], (0.0, 1.0)).all():
            msg = (
                f"covertype layout changed: expected 54 columns with columns "
                f"{k}..53 binary; got shape {Xr.shape}"
            )
            raise CovtypeCacheError(msg)
        Xs = Xr.copy()
        Xs[:, :k] = (Xr[:, :k] - mu_[:k]) / sd[:k]
    Xs = np.column_stack([Xs, np.ones(len(Xs))])  # bias
    A = Xs * yr[:, None]
    if A.shape[0] != 581012:
        msg = f"covertype pool has {A.shape[0]} rows; expected 581012"
        raise CovtypeCacheError(msg)
    return A


def _solve_logistic_xstar(
    A: np.ndarray, mu: float, tol: float = 1e-13, max_iter: int = 200,
) -> tuple[np.ndarray, float]:
    """Newton on the ridge-logistic objective; returns (x*, ||grad||).

    d x d Hessian solves; by mu-strong convexity the returned gradient
    norm certifies ||xhat - x*|| <= gradnorm / mu.
    """
    n, d = A.shape
    x = np.zeros(d)
    gn = np.inf
    for _ in range(max_iter):
        m = A @ x
        with np.errstate(over="ignore"):
            p = 1.0 / (1.0 + np.exp(m))
        g = mu * x - A.T @ p / n
        gn = float(np.linalg.norm(g))
        if gn <= tol:
            break
        w = p * (1.0 - p)
        Hm = mu * np.eye(d) + (A * w[:, None]).T @ A / n
        x = x - np.linalg.solve(Hm, g)
    return x, gn


# The npz carries the solver's dual vector alpha_hinge and the sha256 of the
# pool's bytes, and every verification evaluates the stored primal-dual pair
# with an absolute acceptance band. covertype_decomposition.hinge_dual_gap
# reconstructs the dual by thresholding margins at a 1e-12 boundary band, and
# that does not recover the solver's dual. The cache holds
# the barrier solver's xhat, where the margins of the free support vectors
# (alpha between 1e-6 and 1 - 1e-6) lie on both sides of the band edges
# 1 +- 1e-12. Most fall outside the band, so thresholding gives them alpha
# 0 or 1. On the all-columns pool the reconstructed gap is then about 6.6e-8,
# against the stored pair's 1.9e-12. Margins computed with BLAS, with einsum
# and in extended precision differ by at most 2e-15, and all three give the
# same alphas.
_XSTAR_NPZ = "covtype_xstar_full_v2.npz"
# The dense-standardized pool has its own cache file, so neither
# preprocessing can read the other's optimum.
_XSTAR_NPZ_DENSE = "covtype_xstar_full_dense_v1.npz"


def _xstar_npz(mode: str) -> str:
    return _XSTAR_NPZ if mode == "all" else _XSTAR_NPZ_DENSE

# Absolute acceptance bands (cross-machine float-reduction noise on
# n=581k sums is ~1e-13; these bands still certify oracle error orders
# below every plotted quantity):
#   hinge:    pair gap <= stored + 1e-10  =>  ||x-x*||^2 <= 2(stored+1e-10)/mu
#   logistic: ||grad f(x*)|| <= 1e-8      =>  ||x-x*||^2 <= (1e-8/mu)^2 = 1e-14
_GAP_ABS_BAND = 1e-10
_LOGI_GRADNORM_ABS = 1e-8


def _hinge_pair_gap(A: np.ndarray, x: np.ndarray, alpha: np.ndarray) -> float:
    """f(x) - D(alpha) for the STORED primal-dual pair — no dual
    reconstruction, no margin thresholding."""
    n = A.shape[0]
    m = A @ x
    f = 0.5 * MU * float(x @ x) + float(np.mean(np.maximum(0.0, 1.0 - m)))
    w = A.T @ alpha / (MU * n)
    dual = float(np.mean(alpha)) - 0.5 * MU * float(w @ w)
    return f - dual


def _logistic_grad_norm(A: np.ndarray, x: np.ndarray) -> float:
    n = A.shape[0]
    m = A @ x
    with np.errstate(over="ignore"):
        p = 1.0 / (1.0 + np.exp(m))
    g = MU * x - A.T @ p / n
    return float(np.linalg.norm(g))


def _pool_sha256(A: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(A).tobytes()).hexdigest()


def prep_covtype_pools(
    allow_download: bool = True, standardize: str | None = None,
) -> dict:
    """Build the covertype cache: sklearn data + both certified optima.

    Idempotent — skips the solves when the npz already exists and its
    receipts verify BY THE SAME stored-pair route the cells use. Returns
    the receipt dict. In this module only this function asks for a covertype
    download or an x* solve; the pool builders below load the cache and verify it.
    covertype_decomposition.py downloads covertype and solves x* itself,
    and covertype_candidate.py and the two per-example scripts solve x*
    themselves. Each standardization mode has its own npz.
    """
    mode = covtype_standardize_mode(standardize)
    cache = certbench_cache_dir()
    cache.mkdir(parents=True, exist_ok=True)
    A = load_covertype_signed(allow_download=allow_download, standardize=mode)
    a_sha = _pool_sha256(A)
    out = cache / _xstar_npz(mode)
    if out.exists():
        z = np.load(out)
        gap = _hinge_pair_gap(A, z["xstar_hinge"], z["alpha_hinge"])
        gn = _logistic_grad_norm(A, z["xstar_logi"])
        stored_sha = str(z["A_sha256"].item())
        sha_match = bool(a_sha == stored_sha)
        if (gap <= float(z["gap_hinge"]) + _GAP_ABS_BAND
                and gn <= _LOGI_GRADNORM_ABS):
            print(f"[prep] cache verified (reused): pair gap {gap:.3e}, "
                  f"logi gradnorm {gn:.3e}, A-sha match={sha_match}")
            return {
                "reused": True,
                "standardize": mode,
                "gap_hinge": float(z["gap_hinge"]),
                "pair_gap_recomputed": gap,
                "gradnorm_logi": gn,
                "lammax_AtA": float(z["lammax_AtA"]),
                "M": float(z["M"]),
                "norm_xstar_logi": float(z["norm_xstar_logi"]),
                "A_sha256": stored_sha,
                "A_sha256_match": sha_match,
            }
        print(f"[prep] cache present but failed verification "
              f"(pair gap {gap:.3e}, gradnorm {gn:.3e}, "
              f"A-sha match={sha_match}) — rebuilding")
    t0 = time.time()
    xstar_hinge, gap_hinge, alpha_hinge = solve_hinge_xstar(
        A, MU, "covertype-full", return_alpha=True,
    )
    xstar_logi, gradnorm_logi = _solve_logistic_xstar(A, MU)
    lammax_AtA = float(np.linalg.eigvalsh(A.T @ A).max())
    M = float(np.max(np.linalg.norm(A, axis=1)))
    np.savez(
        out,
        xstar_hinge=xstar_hinge,
        gap_hinge=gap_hinge,
        alpha_hinge=alpha_hinge,
        xstar_logi=xstar_logi,
        gradnorm_logi=gradnorm_logi,
        lammax_AtA=lammax_AtA,
        M=M,
        mu=MU,
        norm_xstar_logi=float(np.linalg.norm(xstar_logi)),
        A_sha256=a_sha,
    )
    return {
        "gap_hinge": float(gap_hinge),
        "gradnorm_logi": float(gradnorm_logi),
        "lammax_AtA": lammax_AtA,
        "M": M,
        "norm_xstar_logi": float(np.linalg.norm(xstar_logi)),
        "A_sha256": a_sha,
        "wall_s": time.time() - t0,
        "reused": False,
        "standardize": mode,
    }


def _load_xstar_cache(standardize: str | None = None) -> dict:
    path = certbench_cache_dir() / _xstar_npz(covtype_standardize_mode(standardize))
    if not path.exists():
        msg = (
            f"x* cache missing at {path}. Build it once from reproduce/ with "
            f"certbench_shared.prep_covtype_pools(), in the same standardize "
            f"mode; cells never solve x* themselves"
        )
        raise CovtypeCacheError(msg)
    z = np.load(path)
    return {k: z[k] for k in z.files}


def _log_pool_sha(A: np.ndarray, z: dict) -> bool:
    """Bit-stability record for the data pipeline: compare the pool bytes'
    sha256 against prep's. LOGGED, NEVER GATED — the certified-optimum
    bands above are the gate; this line just tells us whether the sklearn
    -> standardize -> sign pipeline is bit-stable across containers."""
    a_sha = _pool_sha256(A)
    stored = str(z["A_sha256"].item())
    match = bool(a_sha == stored)
    print(f"[certbench] covertype pool sha256 match={match} "
          f"(cell {a_sha[:12]}.., prep {stored[:12]}..)")
    return match


def build_covtype_hinge_pool(
    standardize: str | None = None,
) -> tuple[HingePool, dict]:
    """The full-pool hinge substrate with the cached certified x*, under
    the standardization mode in force (``covtype_standardize_mode``).

    In-cell verification: evaluate the STORED primal-dual
    pair's duality gap directly — f(x*) minus D(alpha*) with both vectors
    from the prep npz — and accept iff gap <= stored + 1e-10 (absolute
    band; robust to cross-machine BLAS reduction order). A
    margin-thresholded reconstruction does not recover the solver's dual:
    on the all-columns pool its gap is about 6.6e-8, against the stored
    pair's 1.9e-12."""
    mode = covtype_standardize_mode(standardize)
    A = load_covertype_signed(allow_download=False, standardize=mode)
    z = _load_xstar_cache(mode)
    gap = _hinge_pair_gap(A, np.asarray(z["xstar_hinge"]),
                          np.asarray(z["alpha_hinge"]))
    stored = float(z["gap_hinge"])
    if not gap <= stored + _GAP_ABS_BAND:
        msg = (
            f"covertype hinge x* cache failed verification: stored-pair "
            f"duality gap {gap:.3e} vs stored {stored:.3e} + band "
            f"{_GAP_ABS_BAND:.0e}"
        )
        raise CovtypeCacheError(msg)
    sha_match = _log_pool_sha(A, z)
    pool = HingePool(A, MU, np.asarray(z["xstar_hinge"]), "covertype")
    receipts = {
        "duality_gap_stored": stored,
        "duality_gap_pair_recomputed": gap,
        "xstar_err2_bound": 2.0 * (stored + _GAP_ABS_BAND) / MU,
        "A_sha256_match": sha_match,
        "G": pool.G,
        "M": pool.M,
        "standardize": mode,
    }
    return pool, receipts


class RidgeLogisticPool:
    """Finite-pool ridge logistic on a SUPPLIED signed row matrix.

    The smooth covertype substrate for the terminal recovery
    (the terminal-recovery proposition needs an L-Lipschitz gradient; the anchor's hinge is
    nonsmooth and outside the proposition's hypothesis). Interface
    matches the certificate_ledger engine's substrate contract (f, f_and_dirgrad,
    sample_grads, project, plus mu/d/radius/xstar/f_star/G/name), and the
    per-formula bodies mirror ``certificate_ledger.LogisticPool``.
    """

    def __init__(self, A: np.ndarray, mu: float, xstar: np.ndarray, name: str):
        self.A = np.ascontiguousarray(A)
        self.mu, self.n, self.d = mu, A.shape[0], A.shape[1]
        self.radius = math.sqrt(2.0 / mu)
        self.M = float(np.max(np.linalg.norm(A, axis=1)))
        self.G = math.sqrt(2.0 * mu) + self.M
        self.xstar = np.asarray(xstar, dtype=np.float64)
        self.f_star = self.f(self.xstar)
        self.name = name

    def f(self, x):
        return (0.5 * self.mu * float(x @ x)
                + float(np.mean(np.logaddexp(0.0, -(self.A @ x)))))

    def f_and_dirgrad(self, x, direction):
        both = self.A @ np.column_stack([x, direction])
        m, md = both[:, 0], both[:, 1]
        with np.errstate(over="ignore"):
            p = 1.0 / (1.0 + np.exp(m))
        fval = 0.5 * self.mu * float(x @ x) + float(np.mean(np.logaddexp(0.0, -m)))
        dg = self.mu * float(x @ direction) - float(p @ md) / self.n
        return fval, dg

    def full_grad(self, x):
        m = self.A @ x
        with np.errstate(over="ignore"):
            p = 1.0 / (1.0 + np.exp(m))
        return self.mu * x - self.A.T @ p / self.n

    def sample_grads(self, x, b, rng):
        idx = rng.integers(0, self.n, size=b)
        Ai = self.A[idx]
        with np.errstate(over="ignore"):
            p = 1.0 / (1.0 + np.exp(Ai @ x))
        return self.mu * x[None, :] - Ai * p[:, None]

    def project(self, y):
        n = np.linalg.norm(y)
        return y if n <= self.radius else y * (self.radius / n)


def build_covtype_logistic_pool(
    standardize: str | None = None,
) -> tuple[RidgeLogisticPool, dict]:
    """Smooth covertype substrate + smoothness constant + receipts, under
    the standardization mode in force (``covtype_standardize_mode``).

    In-cell verification: the recomputed full-gradient
    norm at the cached x* is accepted under the ABSOLUTE band 1e-8
    (certifying ||x-x*|| <= 1e-7 by strong convexity, err^2 <= 1e-14) —
    never a multiple of prep's own near-float-floor value, which
    cross-machine reduction order cannot reproduce."""
    mode = covtype_standardize_mode(standardize)
    A = load_covertype_signed(allow_download=False, standardize=mode)
    z = _load_xstar_cache(mode)
    pool = RidgeLogisticPool(A, MU, z["xstar_logi"], "covertype-logistic")
    gn = float(np.linalg.norm(pool.full_grad(pool.xstar)))
    if not gn <= _LOGI_GRADNORM_ABS:
        msg = (
            f"covertype logistic x* cache failed verification: recomputed "
            f"gradient norm {gn:.3e} exceeds the absolute band "
            f"{_LOGI_GRADNORM_ABS:.0e}"
        )
        raise CovtypeCacheError(msg)
    sha_match = _log_pool_sha(A, z)
    L = MU + float(z["lammax_AtA"]) / (4.0 * pool.n)
    receipts = {
        "gradnorm": gn,
        "xstar_err2_bound": (gn / MU) ** 2,
        "L": L,
        "interior_margin": float(np.linalg.norm(pool.xstar)) / pool.radius,
        "A_sha256_match": sha_match,
        "G": pool.G,
        "M": pool.M,
        "standardize": mode,
    }
    return pool, receipts


def smoothness_constant(sub) -> float:
    """Exact L for the smooth substrates (never an estimate)."""
    if isinstance(sub, QuadraticSub):
        return float(np.linalg.eigvalsh(sub.H).max())
    if isinstance(sub, (LogisticPool, RidgeLogisticPool)):
        return sub.mu + float(np.linalg.eigvalsh(sub.A.T @ sub.A).max()) / (
            4.0 * sub.n
        )
    msg = f"no exact smoothness constant for substrate {type(sub).__name__}"
    raise TypeError(msg)


def full_grad(sub, x: np.ndarray) -> np.ndarray:
    """Exact full-objective gradient for the smooth substrates."""
    if isinstance(sub, QuadraticSub):
        return sub.H @ (x - sub.xstar)
    if isinstance(sub, RidgeLogisticPool):
        return sub.full_grad(x)
    if isinstance(sub, LogisticPool):
        m = sub.A @ x
        with np.errstate(over="ignore"):
            p = 1.0 / (1.0 + np.exp(m))
        return sub.mu * x - sub.A.T @ p / sub.n
    msg = f"no full gradient for substrate {type(sub).__name__}"
    raise TypeError(msg)


# --------------------------------------------------------------------------- #
# conservatism_predictor — self-inflation prefix predictor.                                  #
# --------------------------------------------------------------------------- #

def selfinflation_curves(run: LedgerRun, alpha: float = ALPHA) -> dict:
    """Per-checkpoint closure inputs for the sub-Gaussian (H) certificate.

    Everything derives from quantities the ledger engine already records:
    rho = Uh/Z; gamma = (initialization + curvature + projection)/Z; xi = Xbar/(A Z)
    = Xw/Z; beta = 4 H_alpha(V)/(A Z) at the LATENT clock; barrho =
    Vhat/V = Wh/Wh_lat; c the stitching correction; d = rho/barrho the
    clock drift; rho_hat the closed fixed point of the closure proposition
    at max(q, 0), where q = 1 + gamma - xi.
    """
    t = run.t
    Z = run.Z_next
    Wh, Wh_lat = run.extras["Wh"], run.extras["Wh_lat"]
    Xw, log2A = run.extras["Xw"], run.extras["log2A"]
    n = len(t)
    beta = np.empty(n)
    c = np.empty(n)
    for i in range(n):
        bh_lat = 4.0 * stitched_H_ratio(float(Wh_lat[i]), float(log2A[i]), alpha)
        bh_obs = 4.0 * stitched_H_ratio(float(Wh[i]), float(log2A[i]), alpha)
        beta[i] = bh_lat / Z[i]
        barrho_i = Wh[i] / Wh_lat[i] if Wh_lat[i] > 0 else float("nan")
        c[i] = (bh_obs / (math.sqrt(barrho_i) * bh_lat)
                if (bh_lat > 0 and barrho_i > 0) else float("nan"))
    rho = run.Uh / Z
    gamma = (run.S_init + run.S_curv + run.S_proj) / Z
    xi = Xw / Z
    barrho = np.where(Wh_lat > 0, Wh / np.maximum(Wh_lat, 1e-300), np.nan)
    q = 1.0 + gamma - xi
    cbeta = c * beta
    drift = rho / barrho
    sqrt_hat = 0.5 * (cbeta + np.sqrt(cbeta * cbeta + 4.0 * np.maximum(q, 0.0)))
    rho_hat = sqrt_hat * sqrt_hat
    return {
        "t": t, "rho": rho, "rho_eb": run.extras["ratio_eb"],
        "q": q, "cbeta": cbeta, "barrho": barrho, "drift": drift,
        "rho_hat": rho_hat, "insample_ratio": rho_hat / (rho * drift),
    }


def _loglinear_extrapolate(
    tw: np.ndarray, yw: np.ndarray, t_target: float, logy: bool,
) -> float:
    """Fit y (or log y) linearly in log t over the window; evaluate at
    t_target. Falls back to the window's last value when the window is
    degenerate (fewer than 3 finite points)."""
    x = np.log(tw)
    y = np.log(yw) if logy else yw
    m = np.isfinite(x) & np.isfinite(y)
    if int(m.sum()) < 3:
        val = yw[m][-1] if m.any() else float("nan")
        return float(val)
    coef = np.polyfit(x[m], y[m], 1)
    out = float(np.polyval(coef, math.log(t_target)))
    return float(math.exp(out)) if logy else out


def selfinflation_predict(
    curves: dict, T: int, fracs: tuple[float, ...] = (0.02, 0.05, 0.10, 0.20),
) -> dict:
    """Prefix -> final-conservatism prediction, with baselines.

    Pre-registered protocol (fixed before any dispatch; never tuned on
    results): at prefix end t_p = frac*T, using checkpoints in the window
    [t_p/4, t_p], fit {log(c*beta), q, log(d)} linearly in log t,
    extrapolate to T, replace a negative q_T by 0 (q_clamped flags this,
    and "extrapolated" then stores q_T = 0), solve the closure
    proposition's fixed point at (q_T, c*beta_T), and predict
    rho_pred(T) = rho_hat_T / d_T (the closure errs by exactly the drift
    in the boundary-dominant regime).
    Baselines: persistence (rho stays at its t_p value) and the no-drift
    fixed point (d ignored). Errors are log10(pred / measured rho_T).
    """
    t = curves["t"]
    rho_T = float(curves["rho"][-1])
    out: dict = {"rho_T_measured": rho_T, "per_frac": {}}
    for frac in fracs:
        t_p = frac * T
        win = (t >= t_p / 4.0) & (t <= t_p)
        key = f"{frac:.2f}"
        if int(win.sum()) < 3 or t_p < float(t[0]):
            out["per_frac"][key] = {"status": "window-too-short"}
            continue
        tw = t[win]
        cbeta_T = _loglinear_extrapolate(tw, curves["cbeta"][win], T, logy=True)
        d_T = _loglinear_extrapolate(tw, curves["drift"][win], T, logy=True)
        q_T = _loglinear_extrapolate(tw, curves["q"][win], T, logy=False)
        q_clamped = bool(q_T < 0.0)
        q_T = max(q_T, 0.0)
        sqrt_hat = 0.5 * (cbeta_T + math.sqrt(cbeta_T**2 + 4.0 * q_T))
        rho_hat_T = sqrt_hat**2
        rho_pred = rho_hat_T / d_T
        rho_persist = float(curves["rho"][win][-1])
        out["per_frac"][key] = {
            "status": "ok",
            "t_p": float(tw[-1]),
            "rho_pred": rho_pred,
            "rho_pred_nodrift": rho_hat_T,
            "rho_persistence": rho_persist,
            "err_log10": math.log10(rho_pred / rho_T),
            "err_log10_nodrift": math.log10(rho_hat_T / rho_T),
            "err_log10_persistence": math.log10(rho_persist / rho_T),
            "q_clamped": q_clamped,
            "extrapolated": {"cbeta_T": cbeta_T, "d_T": d_T, "q_T": q_T},
        }
    ins = curves["insample_ratio"]
    fin = ins[np.isfinite(ins)]
    out["insample_closure"] = {
        "median": float(np.median(fin)) if fin.size else float("nan"),
        "q10": float(np.percentile(fin, 10)) if fin.size else float("nan"),
        "q90": float(np.percentile(fin, 90)) if fin.size else float("nan"),
    }
    return out


# --------------------------------------------------------------------------- #
# terminal_recovery_regimes — averaged-side terminal-recovery engine.                            #
# --------------------------------------------------------------------------- #

def run_terminal_recovery(
    sub,
    T: int,
    b: int,
    alpha: float,
    seed: int,
    R0: float,
    mu: float = MU,
    t0: int = 4,
    n_ckpt: int = 120,
) -> dict:
    """Averaged-side certificates + the terminal recovery, along one
    lsb run (the averaged-side construction is tied to eta_t = 2/(mu(t+1))).

    Copies the certificate_ledger engine's update lines exactly (same RNG call order,
    same ratio-form alpha/2 distance recursions feeding the sub-side
    clocks, same absolute sub-side sums) and ADDS what the engine does not
    record: the full-objective gradient at checkpoints, hence the
    observable lower bound LB = ||grad f(x_{t+1})||^2 / L^2 and the
    recovered terminal term (mu/(4 S_t)) t(t+1) LB, for the H and EB
    certificates and for their oracle (latent) variants. The
    engine-equality cross-check for matched (sub, T, b, alpha, seed, R0)
    is the harness's instrument receipt — run it on the cheap synthetic
    substrates via ``crosscheck_vs_engine``.
    """
    rng = np.random.default_rng(seed)
    d = sub.d
    G = sub.G
    sigma2 = G * G
    L = smoothness_constant(sub)
    x = np.zeros(d)
    xstar, fstar = sub.xstar, sub.f_star
    schedule = sched_lsb(mu)
    st: dict = {}

    ckpts = sorted(set(np.unique(np.geomspace(t0, T, n_ckpt).astype(int))) | {T})

    math.log(2.0)
    log2A = 0.0
    I0w = R0
    Ng2 = 0.0
    Wh2 = Web2c = 0.0
    Bw2 = 0.0
    Rh2 = Reb2 = R0
    Swt = 0.0
    xbar_num = np.zeros(d)
    sub_g = 0.0
    Vsub_h = Vsub_lat = 0.0
    Vsub_eb = Vsub_eb_mid = 0.0
    Bsub = Bsub_lat = 0.0
    Z_t0 = None

    traj: list[dict] = []
    lb_valid = True
    lb_over_z: list[float] = []
    t_start = time.time()

    for t in range(1, T + 1):
        if t < t0:
            eta = min(0.499 / mu, schedule(t, st))
            gs = sub.sample_grads(x, b, rng)
            x = sub.project(x - eta * gs.mean(axis=0))
            continue
        eta = float(min(0.4999 / mu, max(1e-12, schedule(t, st))))
        a_t = 1.0 - 2.0 * mu * eta
        Zt = float((x - xstar) @ (x - xstar))
        if Z_t0 is None:
            Z_t0 = Zt
        gs = sub.sample_grads(x, b, rng)
        gbar = gs.mean(axis=0)
        gn2 = float(gbar @ gbar)
        y = x - eta * gbar
        x_next = sub.project(y)
        if b > 1:
            Gram = gs @ gs.T / b
            lam_max = float(np.linalg.eigvalsh(Gram).max())
        else:
            lam_max = gn2

        # ratio-form alpha/2 distance recursions (engine lines, verbatim)
        log2A -= math.log2(a_t)
        I0w *= a_t
        Ng2 = a_t * Ng2 + eta * eta * gn2
        Wh2 = a_t * a_t * Wh2 + (sigma2 / b) * eta * eta * Rh2
        Web2c = a_t * a_t * Web2c + 4.0 * b * eta * eta * lam_max * Reb2
        Bw2 = max(a_t * Bw2, 2.0 * G * eta * math.sqrt(max(Reb2, 0.0)))
        Uh2 = I0w + Ng2 + 4.0 * stitched_H_ratio(Wh2, log2A, alpha / 2)
        Ueb2 = I0w + Ng2 + eb_B_ratio(Web2c, Bw2, log2A, b, alpha / 2)

        # absolute sub-side sums (engine lines, verbatim; w_s = s)
        Swt += t
        xbar_num += t * x
        sub_g += gn2 / mu
        Vsub_h += (sigma2 / b) * t * t * Rh2
        Vsub_lat += (sigma2 / b) * t * t * Zt
        Vsub_eb += b * t * t * lam_max * Reb2
        Vsub_eb_mid += b * t * t * lam_max * Zt
        Bsub = max(Bsub, G * t * math.sqrt(max(Reb2, 0.0)))
        Bsub_lat = max(Bsub_lat, G * t * math.sqrt(Zt))

        if t in ckpts:
            Znext = float((x_next - xstar) @ (x_next - xstar))
            init_term = 0.25 * mu * t0 * (t0 - 1.0)
            Uh_sub = (sub_g + init_term * R0
                      + 2.0 * stitched_H_abs(Vsub_h, alpha / 2)) / Swt
            Ueb_sub = (sub_g + init_term * R0
                       + eb_B_abs(Vsub_eb, Bsub, alpha / 2) / b) / Swt
            Uh_sub_oracle = (sub_g + init_term * R0
                             + 2.0 * stitched_H_abs(Vsub_lat, alpha / 2)) / Swt
            Ueb_sub_oracle = (sub_g + init_term * R0
                              + eb_B_abs(Vsub_eb_mid, Bsub_lat, alpha / 2)
                              / b) / Swt
            xbar = xbar_num / Swt
            f_gap = sub.f(xbar) - fstar
            gfull = full_grad(sub, x_next)
            LB = float(gfull @ gfull) / (L * L)
            if LB > Znext * (1.0 + 1e-12):
                lb_valid = False
            lb_over_z.append(LB / Znext if Znext > 0 else float("nan"))
            terminal_true = 0.25 * mu * t * (t + 1.0) * Znext / Swt
            recovered = 0.25 * mu * t * (t + 1.0) * LB / Swt
            row = {
                "t": t,
                "Z_next": Znext,
                "f_gap": f_gap,
                "Uh_sub": Uh_sub,
                "Ueb_sub": Ueb_sub,
                "Uh_sub_oracle": Uh_sub_oracle,
                "Ueb_sub_oracle": Ueb_sub_oracle,
                "terminal_true": terminal_true,
                "recovered": recovered,
                "LB": LB,
            }
            for tag, U in (("h", Uh_sub), ("eb", Ueb_sub),
                           ("h_oracle", Uh_sub_oracle),
                           ("eb_oracle", Ueb_sub_oracle)):
                gap = U - f_gap
                row[f"rec_frac_{tag}"] = recovered / gap if gap > 0 else float("nan")
                row[f"covered_{tag}"] = bool(f_gap <= U)
                row[f"covered_{tag}_corrected"] = bool(f_gap <= U - recovered)
            traj.append(row)

        Rh2, Reb2 = Uh2, Ueb2
        x = x_next

    fin = traj[-1]
    measurements = {
        "L": L,
        "G": G,
        "R0": R0,
        "lb_valid_all_checkpoints": lb_valid,
        "lb_over_z_median": float(np.median(lb_over_z)),
        "final": {k: fin[k] for k in fin if not k.startswith("covered")},
        "coverage": {
            tag: float(np.mean([r[f"covered_{tag}"] for r in traj]))
            for tag in ("h", "eb", "h_oracle", "eb_oracle")
        },
        "coverage_corrected": {
            tag: float(np.mean([r[f"covered_{tag}_corrected"] for r in traj]))
            for tag in ("h", "eb", "h_oracle", "eb_oracle")
        },
        "max_rec_frac": {
            tag: float(np.nanmax([r[f"rec_frac_{tag}"] for r in traj]))
            for tag in ("h", "eb", "h_oracle", "eb_oracle")
        },
        "wall_s_run": time.time() - t_start,
    }
    return {"trajectory": traj, "measurements": measurements}


def crosscheck_vs_engine(
    sub, T: int, b: int, alpha: float, seed: int, R0: float,
) -> dict:
    """Instrument receipt: the terminal_recovery_regimes engine's Uh_sub / Ueb_sub / f_gap at
    the final checkpoint must match certificate_ledger's ``run_ledger``
    on the same (sub, T, b, alpha, seed, R0). The two share the boundary
    functions, the schedule and the substrate, so the check covers the
    copied update lines only. Run on the cheap synthetic substrates in
    every synthetic cell."""
    mine = run_terminal_recovery(sub, T=T, b=b, alpha=alpha, seed=seed, R0=R0)
    ref = run_ledger(sub, T=T, b=b, alpha=alpha, schedule=sched_lsb(MU),
                     mu=MU, seed=seed, sub_side=True, R0=R0)
    fin = mine["trajectory"][-1]
    rel = {
        "Uh_sub": abs(fin["Uh_sub"] - float(ref.Uh_sub[-1]))
        / max(abs(float(ref.Uh_sub[-1])), 1e-300),
        "Ueb_sub": abs(fin["Ueb_sub"] - float(ref.Ueb_sub[-1]))
        / max(abs(float(ref.Ueb_sub[-1])), 1e-300),
        "f_gap": abs(fin["f_gap"] - float(ref.f_gap_avg[-1]))
        / max(abs(float(ref.f_gap_avg[-1])), 1e-300),
    }
    rel["max"] = max(rel.values())
    return rel


# --------------------------------------------------------------------------- #
# A small utility shared by the benchmark scripts.                            #
# --------------------------------------------------------------------------- #

def jsonable(obj):
    """Pass obj through JSON, so numpy floats, ints and bools come back as
    Python floats. Arrays of one or more dimensions are not supported."""
    return json.loads(json.dumps(obj, default=float))
