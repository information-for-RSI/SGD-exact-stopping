"""covertype_decomposition - The anchor's SVM protocol, decomposed by the exact slack ledger.

Anchor: arXiv:2608.25551 runs primal SVM (hinge + (mu/2)||x||^2, mu = 0.1,
projection ball of radius sqrt(2/mu), G = sqrt(2 mu) + M, R_0 = 8/mu,
alpha = 0.01) on covertype.binary and three make_classification datasets of
increasing separability, reports certificates {worst-case, sub-Gaussian,
empirical Bernstein} against ground truth, and measures the log-gap share
rho_t = log(wc/EB) / log(wc/truth) recovered by EB (their Sec 5.3: 24.8%,
43.6%, 53.8% at b = 1, 32, 1024).  This experiment reruns that protocol,
with the preprocessing noted below, and decomposes the gap between the
distance-side EB certificate and the truth, term by term, via the exact
ledger of certificate_ledger (initialization / curvature / projection /
substitution / directional (spectral) / boundary).
Their Sec 5.7 leaves open whether the gap between their certificates and
the truth can be reduced through a sharper analysis of the SGD dynamics.

Substrate notes:
  - covertype.binary: sklearn fetch_covtype, class 2 vs rest (the LIBSVM
    covertype.binary construction), every column standardized, bias
    appended.  The anchor standardizes its dense features, which the paper
    reads as the ten quantitative columns.  The stored forest-cover rows of
    the paper's Figure 1 came from a run with load_covertype replaced by
    certbench_shared.load_covertype_signed(standardize="dense").  Arms
    b in {256, 1024} on the full 581,012-row pool; the b = 1 arm runs on a
    50,000-row uniform subsample pool so the ledger's full-pool directional
    gradient stays exactly computable at every step (the objective is then
    the empirical risk of that pool -- a same-family instance, stated in
    the outputs).
  - A/B/C: make_classification with class_sep {0.2, 1.0, 5.0} and flip_y
    {0.1, 0.02, 0.0}, n = 1e5, d = 20, one cluster per class, standardized,
    bias appended, then globally rescaled so the gradient bound G is
    identical across the three (their Sec 5.4 protocol), b = 256.
  - x*: log-barrier Newton on the dual box-QP (Woodbury inner solves over
    the rank-d Hessian); quality is certified by an explicit hinge duality
    gap, reported per pool, giving the oracle error bound
    ||xhat - x*||^2 <= 2 gap / mu (gaps reach the 1e-12 scale).

Budgets: 5.12e6 gradient lookups at b = 256 (T = 20,000), 1.02e7 at
b = 1024 (T = 10,000), 1e5 at b = 1 (T = 100,000).

CPU only (numpy + sklearn data loaders), ~20-30 min. Writes
covertype_decomposition_results.json and draft figures
certificate-{covertype,separability,waterfall}.{pdf,png} to reproduce/output/.
The paper's figures in figures/ come from the notebooks, and this script
leaves them as they are.
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from certificate_ledger import (  # noqa: E402
    OKABE_ITO, HingePool, LedgerRun, run_ledger, sched_lsb,
)

OUT_FIG_DIR = (Path(__file__).resolve().parent / "output").resolve()

MU, ALPHA = 0.1, 0.01


# ----------------------------------------------------------------------------
# Exact-x* solving with a duality-gap receipt
# ----------------------------------------------------------------------------

def hinge_dual_gap(A: np.ndarray, mu: float, x: np.ndarray) -> float:
    """f(x) - D(alpha(x)) with alpha_i = 1{a_i'x < 1} (0.5 on the boundary)."""
    n = A.shape[0]
    m = A @ x
    f = 0.5 * mu * float(x @ x) + float(np.mean(np.maximum(0.0, 1.0 - m)))
    alpha = (m < 1.0 - 1e-12).astype(float)
    alpha[np.abs(m - 1.0) <= 1e-12] = 0.5
    w = A.T @ alpha / (mu * n)
    dual = float(np.mean(alpha)) - 0.5 * mu * float(w @ w)
    return f - dual


def solve_hinge_xstar(
    A: np.ndarray, mu: float, tag: str, return_alpha: bool = False,
) -> tuple[np.ndarray, float] | tuple[np.ndarray, float, np.ndarray]:
    """Exact x* for the hinge primal via the dual box-QP.

    The dual of  min_x mu/2 ||x||^2 + mean_i max(0, 1 - a_i'x)  is
    max_{alpha in [0,1]^n} mean(alpha) - mu/2 ||w(alpha)||^2 with
    w(alpha) = A' alpha/(mu n).  The Hessian has rank d, so a log-barrier
    Newton with Woodbury inner solves needs only a d x d solve per step;
    forming and solving that system costs O(nd^2 + d^3).  It reaches
    duality gaps at the 1e-12 scale; the gap certifies
    ||xhat - x*||^2 <= 2 gap / mu by strong convexity.

    ``return_alpha=True`` (for the benchmark preparation) additionally
    returns the dual vector at the best stage, so downstream verifiers
    can evaluate the STORED primal-dual pair's gap directly instead of
    reconstructing a dual by margin-thresholding.  That reconstruction
    (hinge_dual_gap) does not recover the solver's dual.  At the solver's
    xhat the margins of the free support vectors (alpha between 1e-6
    and 1 - 1e-6) lie on both sides of the band edges 1 +- 1e-12, and
    most fall outside the band, so the thresholded dual gives them
    alpha 0 or 1.  On the all-columns forest-cover pool the thresholded
    gap is about 6.6e-8, against the solver's 1.9e-12.
    """
    n, d = A.shape
    a = np.full(n, 0.5)
    tau = 0.1
    U = A / (n * np.sqrt(mu))
    best_x, best_gap = None, np.inf
    best_a = None
    for _stage in range(40):
        for _ in range(30):
            w = A.T @ a / (mu * n)
            q = (A @ w - 1.0) / n
            grad = q - tau * (1.0 / a - 1.0 / (1.0 - a))
            Dg = tau * (1.0 / a**2 + 1.0 / (1.0 - a)**2)
            r = -grad
            Dr = r / Dg
            K = np.eye(d) + U.T @ (U / Dg[:, None])
            step_dir = Dr - (U @ np.linalg.solve(K, U.T @ Dr)) / Dg
            neg = step_dir < 0
            pos = step_dir > 0
            step = 1.0
            if np.any(neg):
                step = min(step, float(0.995 * np.min(-a[neg] / step_dir[neg])))
            if np.any(pos):
                step = min(step,
                           float(0.995 * np.min((1.0 - a[pos]) / step_dir[pos])))
            a = a + step * step_dir
            if float(r @ step_dir) < 1e-16 * max(tau, 1e-12):
                break
        w = A.T @ a / (mu * n)
        m = A @ w
        f = 0.5 * mu * float(w @ w) + float(np.mean(np.maximum(0.0, 1.0 - m)))
        dual = float(np.mean(a)) - 0.5 * mu * float(w @ w)
        gap = f - dual
        if gap < best_gap:
            best_gap, best_x = gap, w.copy()
            best_a = a.copy()
        if gap < 1e-11:
            break
        tau *= 0.15
    print(f"[xstar {tag}] duality gap {best_gap:.3e}  "
          f"=> ||err||^2 <= {2 * best_gap / mu:.3e}")
    if return_alpha:
        return best_x, best_gap, best_a
    return best_x, best_gap


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------

def load_covertype() -> np.ndarray:
    from sklearn.datasets import fetch_covtype

    ds = fetch_covtype()
    Xr = ds.data.astype(np.float64)
    yr = np.where(ds.target == 2, 1.0, -1.0)  # covertype.binary: class 2 vs rest
    mu_ = Xr.mean(axis=0)
    sd = Xr.std(axis=0)
    sd[sd == 0] = 1.0
    Xs = (Xr - mu_) / sd
    Xs = np.column_stack([Xs, np.ones(len(Xs))])  # bias
    return Xs * yr[:, None]


def make_abc(seed: int = 0) -> dict[str, np.ndarray]:
    from sklearn.datasets import make_classification

    cfg = {"A": (0.2, 0.10), "B": (1.0, 0.02), "C": (5.0, 0.0)}
    pools = {}
    for name, (sep, flip) in cfg.items():
        X, yv = make_classification(
            n_samples=100_000, n_features=20, n_informative=10, n_redundant=5,
            n_clusters_per_class=1, class_sep=sep, flip_y=flip,
            random_state=seed + ord(name))
        y = np.where(yv == 1, 1.0, -1.0)
        mu_ = X.mean(axis=0)
        sd = X.std(axis=0)
        sd[sd == 0] = 1.0
        Xs = np.column_stack([(X - mu_) / sd, np.ones(len(X))])
        pools[name] = Xs * y[:, None]
    # equalize the gradient bound: rescale rows so max row norm M matches
    Ms = {k: float(np.max(np.linalg.norm(v, axis=1))) for k, v in pools.items()}
    M0 = max(Ms.values())
    return {k: v * (M0 / Ms[k]) for k, v in pools.items()}


# ----------------------------------------------------------------------------
# Shares + figures
# ----------------------------------------------------------------------------

EB_KEYS = ["S_init", "S_curv", "S_proj", "S_obs_env_eb", "S_obs_dir_eb",
           "S_bnd_eb"]
EB_LABELS = ["initialization", "curvature", "projection",
             "substitution", "directional",
             "boundary"]
EB_COLORS = [OKABE_ITO["yellow"], OKABE_ITO["bluishgreen"],
             OKABE_ITO["reddishpurple"], OKABE_ITO["blue"],
             OKABE_ITO["skyblue"], OKABE_ITO["vermillion"]]


def rho_final(run: LedgerRun) -> float:
    """Their Sec 5.3 metric on the suboptimality side at the final checkpoint."""
    wc, eb, tr = run.Uwc_sub[-1], run.Ueb_sub[-1], run.f_gap_avg[-1]
    return math.log(wc / eb) / math.log(wc / tr)


def paper_style_panel(axZ, axF, run: LedgerRun, title: str):
    for ax, U_wc, U_h, U_eb, truth, ylab in (
        (axZ, run.Uwc, run.Uh, run.Ueb, run.Z_next,
         "$\\|x_{t+1}-x^\\star\\|^2$"),
        (axF, run.Uwc_sub, run.Uh_sub, run.Ueb_sub, run.f_gap_avg,
         "$f(\\bar x_t)-f(x^\\star)$"),
    ):
        ax.loglog(run.t, U_wc, color=OKABE_ITO["blue"], ls="-.",
                  label="worst-case")
        ax.loglog(run.t, U_h, color=OKABE_ITO["orange"], marker="s",
                  markevery=0.2, ms=3, label="H")
        ax.loglog(run.t, U_eb, color=OKABE_ITO["vermillion"], marker="^",
                  markevery=0.2, ms=3, label="EB")
        ax.loglog(run.t, truth, color=OKABE_ITO["grey"], label="ground truth")
        ax.set_xlabel("iteration $t$")
        ax.set_ylabel(ylab)
    axZ.set_title(title, fontsize=9)


def share_panel(ax, run: LedgerRun, title: str):
    shares = np.vstack([np.maximum(getattr(run, k), 0.0) for k in EB_KEYS])
    tot = np.maximum(shares.sum(axis=0), 1e-300)
    ax.stackplot(run.t, shares / tot, colors=EB_COLORS, labels=EB_LABELS,
                 alpha=0.85)
    ax.set_xscale("log")
    ax.set_ylim(0, 1)
    ax.set_xlim(run.t[0], run.t[-1])
    ax.set_title(title, fontsize=9)
    ax.set_xlabel("iteration $t$")


def waterfall_panel(ax, run: LedgerRun, title: str):
    """Log-level waterfall: worst-case -> H -> EB -> truth (distance side),
    with the EB-to-truth segment annotated by the ledger shares."""
    levels = [float(run.Uwc[-1]), float(run.Uh[-1]), float(run.Ueb[-1]),
              float(run.Z_next[-1])]
    names = ["worst-case", "H", "EB", "truth"]
    ax.bar(range(4), levels, color=[OKABE_ITO["blue"], OKABE_ITO["orange"],
                                    OKABE_ITO["vermillion"], OKABE_ITO["grey"]])
    ax.set_yscale("log")
    ax.set_xticks(range(4), names, fontsize=8)
    shares = {k: max(float(getattr(run, k)[-1]), 0.0) for k in EB_KEYS}
    tot = sum(shares.values())
    txt = "\n".join(f"{lab}: {100 * shares[k] / tot:.0f}%"
                    for k, lab in zip(EB_KEYS, EB_LABELS) if shares[k] / tot > 0.005)
    ax.text(0.98, 0.97, f"EB$-$truth gap:\n{txt}", transform=ax.transAxes,
            ha="right", va="top", fontsize=7,
            bbox={"boxstyle": "round", "fc": "white", "alpha": 0.8})
    ax.set_title(title, fontsize=9)


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------

def main():
    t_start = time.time()
    results = {"experiment": "covertype_decomposition", "mu": MU, "alpha": ALPHA,
               "pools": {}, "runs": {}}
    rng = np.random.default_rng(34215)

    print("loading covertype...")
    cov = load_covertype()
    idx50 = rng.choice(len(cov), size=50_000, replace=False)
    cov50 = np.ascontiguousarray(cov[idx50])
    abc = make_abc()

    pools = {}
    for tag, A in [("covertype", cov), ("covertype50k", cov50),
                   ("A", abc["A"]), ("B", abc["B"]), ("C", abc["C"])]:
        xs, gap = solve_hinge_xstar(A, MU, tag)
        pools[tag] = HingePool(A, MU, xs, tag)
        results["pools"][tag] = {
            "n": int(A.shape[0]), "d": int(A.shape[1]),
            "duality_gap": gap, "xstar_err2_bound": 2 * gap / MU,
            "G": pools[tag].G, "M": pools[tag].M,
        }

    R0 = 8.0 / MU  # their deterministic initialization (ball diameter squared)
    arms = [("covertype50k", 1, 100_000), ("covertype", 256, 20_000),
            ("covertype", 1024, 10_000),
            ("A", 256, 20_000), ("B", 256, 20_000), ("C", 256, 20_000)]
    runs: dict[str, LedgerRun] = {}
    for tag, b, T in arms:
        t0r = time.time()
        run = run_ledger(pools[tag], T=T, b=b, alpha=ALPHA,
                         schedule=sched_lsb(MU), mu=MU, seed=1000 + b,
                         sub_side=True, R0=R0)
        key = f"{tag}_b{b}"
        runs[key] = run
        rho = rho_final(run)
        results["runs"][key] = {
            "T": T, "b": b, "lookups": T * b,
            "ident_max_relerr": run.ident_max_relerr,
            "coverage_dist": float(np.mean(run.Z_next <= run.Ueb)),
            "coverage_sub": float(np.mean(run.f_gap_avg <= run.Ueb_sub)),
            "rho_loggap_recovered_sub": rho,
            "final": {
                "Z": float(run.Z_next[-1]),
                "Uh": float(run.Uh[-1]), "Ueb": float(run.Ueb[-1]),
                "Uwc": float(run.Uwc[-1]),
                "f_gap": float(run.f_gap_avg[-1]),
                "Uh_sub": float(run.Uh_sub[-1]),
                "Ueb_sub": float(run.Ueb_sub[-1]),
                "Uwc_sub": float(run.Uwc_sub[-1]),
                "shares_eb_dist": {k: float(getattr(run, k)[-1])
                                   for k in EB_KEYS},
                "shares_h_sub": {k: float(v[-1])
                                 for k, v in run.sub_shares.items()},
            },
            "wall_s": time.time() - t0r,
        }
        print(f"[{key}] done in {time.time() - t0r:.0f}s  "
              f"rho={rho:.3f}  cov {results['runs'][key]['coverage_dist']:.3f}"
              f"/{results['runs'][key]['coverage_sub']:.3f}")

    # ---- Figure 1: covertype panels (paper-style) + EB shares
    fig, axes = plt.subplots(3, 3, figsize=(13.5, 10.5), constrained_layout=True)
    for j, key in enumerate(["covertype50k_b1", "covertype_b256",
                             "covertype_b1024"]):
        paper_style_panel(axes[0, j], axes[1, j], runs[key],
                          f"covertype, b={runs[key].t.size and key.split('_b')[1]}")
        share_panel(axes[2, j], runs[key], "EB certificate$-$truth: shares")
    axes[0, 0].legend(fontsize=7)
    OUT_FIG_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT_FIG_DIR / f"certificate-covertype.{ext}", dpi=170)

    # ---- Figure 2: separability triplet
    fig2, axes2 = plt.subplots(2, 3, figsize=(13.5, 7), constrained_layout=True)
    for j, nm in enumerate(["A", "B", "C"]):
        key = f"{nm}_b256"
        paper_style_panel(axes2[0, j], axes2[0, j], runs[key], "")  # placeholder
    # separability figure: overlay EB + truth for A/B/C (their Fig 3 style),
    # plus per-dataset EB share panels
    for ax in axes2[0]:
        ax.clear()
    shades = {"A": 0.35, "B": 0.65, "C": 1.0}
    axL = axes2[0, 0]
    axR = axes2[0, 1]
    for nm in ["A", "B", "C"]:
        r = runs[f"{nm}_b256"]
        axL.loglog(r.t, r.Ueb, color=OKABE_ITO["vermillion"],
                   alpha=shades[nm], label=f"EB {nm}")
        axL.loglog(r.t, r.Z_next, color=OKABE_ITO["grey"], alpha=shades[nm],
                   label=f"truth {nm}")
        axR.loglog(r.t, r.Ueb_sub, color=OKABE_ITO["vermillion"],
                   alpha=shades[nm])
        axR.loglog(r.t, r.f_gap_avg, color=OKABE_ITO["grey"], alpha=shades[nm])
    r0 = runs["B_b256"]
    axL.loglog(r0.t, r0.Uwc, color=OKABE_ITO["blue"], ls="-.",
               label="worst-case (shared)")
    axR.loglog(r0.t, r0.Uwc_sub, color=OKABE_ITO["blue"], ls="-.")
    axL.set_ylabel("$\\|x_{t+1}-x^\\star\\|^2$")
    axR.set_ylabel("$f(\\bar x_t)-f(x^\\star)$")
    axL.legend(fontsize=6)
    for ax in (axL, axR):
        ax.set_xlabel("iteration $t$")
    axes2[0, 2].axis("off")
    for j, nm in enumerate(["A", "B", "C"]):
        share_panel(axes2[1, j], runs[f"{nm}_b256"], f"dataset {nm}: EB shares")
    axes2[1, 2].legend(fontsize=6, loc="center left", bbox_to_anchor=(1.01, 0.5))
    for ext in ("pdf", "png"):
        fig2.savefig(OUT_FIG_DIR / f"certificate-separability.{ext}", dpi=170)

    # ---- Figure 3: waterfalls
    fig3, axes3 = plt.subplots(1, 3, figsize=(13.5, 4), constrained_layout=True)
    for j, key in enumerate(["covertype50k_b1", "covertype_b256",
                             "covertype_b1024"]):
        waterfall_panel(axes3[j], runs[key], key)
    axes3[0].set_ylabel("$\\|x_{t+1}-x^\\star\\|^2$ level")
    for ext in ("pdf", "png"):
        fig3.savefig(OUT_FIG_DIR / f"certificate-waterfall.{ext}", dpi=170)

    results["wall_s"] = time.time() - t_start
    (OUT_FIG_DIR / "covertype_decomposition_results.json").write_text(
        json.dumps(results, indent=1, default=float))
    print(f"total wall {results['wall_s']:.0f}s")


if __name__ == "__main__":
    main()
