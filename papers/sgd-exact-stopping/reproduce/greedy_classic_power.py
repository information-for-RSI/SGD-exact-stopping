"""greedy_classic_power - Power replication: the certificate-greedy stepsize against 1/(mu t)
in REALIZED error, on fresh seeds, on all three substrates of the schedule study.

The within-family comparisons of schedule_sweep (two synthetic substrates, 20 seeds)
and covertype_schedule_benchmark (forest cover, 20 seeds, every column standardized)
resolve every realized-error pair but one: the certificate-greedy rule against
1/(mu t).  At 20 seeds the distribution-free 95% intervals for the median
per-seed ratio are [0.95, 1.03] (quadratic), [0.96, 1.10] (logistic pool) and
[0.96, 1.14] (forest cover; paired t p = 0.06).  With only the ten quantitative
columns standardized (the paper's reading of the source's "dense features"),
the 20-seed forest-cover benchmark already resolves that pair: its interval is
[0.90, 0.97].
This experiment runs ONLY those two schedules, on FRESH seeds, enough of them
to sign the difference or bound it tightly, with the analysis fixed
before any fresh-seed cell ran:

  * quadratic (cond 50) and ridge-logistic pool: schedule_sweep's substrates and
    budget (b = 32, T = 20,000, engine-default R_0), 200 fresh seeds each
    (7300..7499), run in blocks of ten seeds per cell;
  * forest cover: covertype_schedule_benchmark's protocol (hinge + (mu/2)||x||^2 on the full
    581,012-row pool, b = 256, T = 20,000, R_0 = 8/mu), 100 fresh seeds
    (7200..7299), one run per cell.

Every run is the unchanged certificate_ledger ``run_ledger``.
On forest cover the per-step full-pool ledger pass (``f_and_dirgrad`` over all
581,012 rows, the dominant cost of covertype_schedule_benchmark's cells) is removed by a
LEDGER-FREE VIEW of the pool.  ``run_ledger`` consumes ``f_and_dirgrad`` only
to form ledger components (D_t, the Bregman gap, kappa_t, the realized noise
martingale); none of them feeds the iterate, the certificates, or the
schedules' predictable state, so the view returns NaN there and every number
this experiment reads (Z, the certified envelopes, eta) comes out of the same
arithmetic as covertype_schedule_benchmark.  The view's positive control re-runs covertype_schedule_benchmark's seed 7100
for both schedules (smoke_2pt_large) and compares with the persisted covertype_schedule_benchmark
rows; the synthetic cells' control re-runs schedule_sweep's seed 7000.

Cells RETURN lists of rows (one row per (substrate, schedule, seed));
a cloud batch runner flattens them and is the single
persist_per_cell writer.  This module performs no science at import.

Run surface:
  --list-cells [--mode full|smoke_2pt_small|smoke_2pt_large]
  --aggregate <per_cell.jsonl>    (local, post-fetch; no science compute)
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from certbench_shared import (  # noqa: E402
    ALPHA,
    MU,
    R0_PROTOCOL,
    build_covtype_hinge_pool,
    jsonable,
    late_slope,
    make_logistic_pool,
    make_quadratic,
    run_ledger,
    sched_cert_greedy,
    sched_classic,
)

EID = "greedy_classic_power"
PAPER_ID = "certificate_slack"

T_FULL = 20_000
SYN_B = 32
COV_B = 256
SYN_SEEDS = tuple(range(7300, 7500))  # 200 fresh seeds per synthetic substrate
COV_SEEDS = tuple(range(7200, 7300))  # 100 fresh seeds on forest cover
SYN_BLOCK = 10  # synthetic seeds per cell

# Disjoint from every earlier seed set of the schedule study:
# schedule_sweep 7000..7019, covertype_schedule_benchmark 7100..7119.
CONTROL_SEED_SYN = 7000  # schedule_sweep's first seed (positive control only)
CONTROL_SEED_COV = 7100  # covertype_schedule_benchmark's first seed (positive control only)

SCHEDULES: dict[str, object] = {
    "classic-1-over-mu-t": lambda: sched_classic(MU),
    "cert-greedy-eb": lambda: sched_cert_greedy(MU),
}
GREEDY, CLASSIC = "cert-greedy-eb", "classic-1-over-mu-t"
SUBSTRATES = ("quad", "logistic", "covtype")

# Pre-registered success criteria.
EQUIV_MARGIN = math.log(1.10)  # practical-equivalence margin on the log-ratio
ALPHA_TEST = 0.05


# --------------------------------------------------------------------------- #
# The ledger-free view of the forest-cover pool.                              #
# --------------------------------------------------------------------------- #

class LedgerFreeView:
    """The covertype hinge pool with the per-step full-pool ledger pass removed.

    Delegates everything ``run_ledger`` reads for the iterate, the
    certificates and the realized errors (``sample_grads``, ``project``,
    ``f``, read by the averaged side, and the constants ``d``, ``G``,
    ``xstar``, ``f_star``) to the wrapped pool, and answers ``f_and_dirgrad``
    with NaN.  The engine uses that pass only for ledger components, so the
    components built from it are NaN: ``S_curv``, ``S_bnd_h``, ``S_bnd_eb``,
    ``extras["Xw"]`` and, with the averaged side on, the ``jensen``,
    ``breg`` and ``bnd_noise_s`` entries of ``sub_shares``.  ``t``,
    ``Z_next``, ``Ueb``, ``Uh``, ``Uwc``, ``eta`` and the other components
    are the engine's own values.  The identity check never updates, so
    ``ident_max_relerr`` reads 0.0 and checks nothing.
    """

    def __init__(self, pool) -> None:
        self._pool = pool
        for k in ("A", "mu", "n", "d", "radius", "M", "G", "xstar", "f_star",
                  "name"):
            setattr(self, k, getattr(pool, k))

    def f_and_dirgrad(self, x, direction):
        return float("nan"), float("nan")

    def f(self, x):
        return self._pool.f(x)

    def sample_grads(self, x, b, rng):
        return self._pool.sample_grads(x, b, rng)

    def project(self, y):
        return self._pool.project(y)


# --------------------------------------------------------------------------- #
# Grid.                                                                       #
# --------------------------------------------------------------------------- #

def _blocks(seeds: tuple[int, ...], size: int) -> list[list[int]]:
    return [list(seeds[i:i + size]) for i in range(0, len(seeds), size)]


def build_grid(mode: str = "full") -> list[dict]:
    """Cell list per mode.

    full: 2 synthetic substrates x 2 schedules x 20 blocks of ten seeds
    (80 cells, 800 runs) + forest cover 2 schedules x 100 seeds (200 cells).

    The two smoke modes are the two-point smoke at T = 4,000 and
    T = 20,000 on the REAL pool, bracketing the slowest cells
    (the forest-cover runs); the large point doubles as the positive control
    (covertype_schedule_benchmark seed 7100 through the ledger-free view; schedule_sweep seed 7000 on the
    synthetic substrates).  No fresh seed runs in either smoke.
    """
    if mode == "full":
        cells: list[dict] = []
        for sub in ("quad", "logistic"):
            for s in SCHEDULES:
                for blk in _blocks(SYN_SEEDS, SYN_BLOCK):
                    cells.append({"substrate": sub, "schedule": s,
                                  "seeds": blk, "T": T_FULL, "b": SYN_B})
        for s in SCHEDULES:
            for seed in COV_SEEDS:
                cells.append({"substrate": "covtype", "schedule": s,
                              "seeds": [seed], "T": T_FULL, "b": COV_B})
        return cells
    if mode == "smoke_2pt_small":
        return [
            {"substrate": "covtype", "schedule": s,
             "seeds": [CONTROL_SEED_COV], "T": 4_000, "b": COV_B}
            for s in SCHEDULES
        ] + [
            {"substrate": sub, "schedule": GREEDY,
             "seeds": [CONTROL_SEED_SYN], "T": 4_000, "b": SYN_B}
            for sub in ("quad", "logistic")
        ]
    if mode == "smoke_2pt_large":
        return [
            {"substrate": "covtype", "schedule": s,
             "seeds": [CONTROL_SEED_COV], "T": T_FULL, "b": COV_B}
            for s in SCHEDULES
        ] + [
            {"substrate": sub, "schedule": s,
             "seeds": [CONTROL_SEED_SYN], "T": T_FULL, "b": SYN_B}
            for sub in ("quad", "logistic")
            for s in SCHEDULES
        ]
    msg = f"unknown mode {mode!r}"
    raise ValueError(msg)


def row_cell_id(substrate: str, schedule: str, seed: int, T: int, b: int) -> str:
    return f"{substrate}_b{b}_T{T}_{schedule}_seed{seed}"


def cell_label(cfg: dict) -> str:
    seeds = cfg["seeds"]
    span = f"{seeds[0]}" if len(seeds) == 1 else f"{seeds[0]}-{seeds[-1]}"
    return f"{cfg['substrate']}_b{cfg['b']}_T{cfg['T']}_{cfg['schedule']}_seeds{span}"


# --------------------------------------------------------------------------- #
# Cells.                                                                      #
# --------------------------------------------------------------------------- #

def _substrate(name: str):
    """(substrate object, R0, ledger_on, receipts)."""
    if name == "quad":
        return make_quadratic(), None, True, None
    if name == "logistic":
        return make_logistic_pool(), None, True, None
    if name == "covtype":
        pool, receipts = build_covtype_hinge_pool()
        return LedgerFreeView(pool), R0_PROTOCOL, False, receipts
    msg = f"unknown substrate {name!r}"
    raise ValueError(msg)


def _one_row(sub, cfg: dict, seed: int, R0, ledger_on: bool, receipts) -> dict:
    t0 = time.time()
    run = run_ledger(
        sub, T=int(cfg["T"]), b=int(cfg["b"]), alpha=ALPHA,
        schedule=SCHEDULES[cfg["schedule"]](), mu=MU, seed=int(seed),
        sub_side=False, R0=R0,
    )
    measurements = {
        "final_Z": float(run.Z_next[-1]),
        "final_Ueb": float(run.Ueb[-1]),
        "final_Uh": float(run.Uh[-1]),
        "coverage_dist": float(np.mean(run.Z_next <= run.Ueb)),
        "late_slope_eta": late_slope(run.t, run.eta),
        "ledger_on": ledger_on,
        # With the ledger off the engine's residual tracker compares NaN and
        # keeps its initial 0.0, which would read as a perfect identity; the
        # row records None instead so no reader mistakes it for a receipt.
        "ident_max_relerr": (float(run.ident_max_relerr) if ledger_on else None),
    }
    if receipts is not None:
        measurements["xstar_receipts"] = receipts
    trajectory = [
        {"t": int(run.t[i]), "Ueb": float(run.Ueb[i]),
         "Z": float(run.Z_next[i]), "eta": float(run.eta[i])}
        for i in range(len(run.t))
    ]
    config = {
        "substrate": cfg["substrate"], "schedule": cfg["schedule"],
        "seed": int(seed), "T": int(cfg["T"]), "b": int(cfg["b"]),
        "R0": R0, "ledger_on": ledger_on,
    }
    return jsonable({
        "cell_id": row_cell_id(cfg["substrate"], cfg["schedule"], int(seed),
                               int(cfg["T"]), int(cfg["b"])),
        "config": config,
        "measurements": measurements,
        "trajectory": trajectory,
        "wall_s": time.time() - t0,
        "exit_status": "ok",
    })


def run_cell(cfg: dict) -> list[dict]:
    """One cell -> a list of rows (one per seed in the cell)."""
    sub, R0, ledger_on, receipts = _substrate(cfg["substrate"])
    return [_one_row(sub, cfg, seed, R0, ledger_on, receipts)
            for seed in cfg["seeds"]]


# --------------------------------------------------------------------------- #
# Pre-registered analysis (local post-fetch, and best-effort in the fanout).  #
# --------------------------------------------------------------------------- #

def _median_ci_order_stat(x: np.ndarray, level: float = 0.95) -> tuple[float, float, float]:
    """Distribution-free CI for the median: [x(j), x(n-j+1)] with the largest j
    whose two-sided coverage 1 - 2 P(Bin(n, 1/2) <= j-1) is at least `level`.
    Returns (lo, hi, achieved coverage)."""
    from scipy.stats import binom

    xs = np.sort(np.asarray(x, dtype=float))
    n = xs.size
    best = None
    for j in range(1, n // 2 + 1):
        cov = 1.0 - 2.0 * binom.cdf(j - 1, n, 0.5)
        if cov >= level:
            best = (j, cov)
    if best is None:
        return float("nan"), float("nan"), float("nan")
    j, cov = best
    return float(xs[j - 1]), float(xs[n - j]), float(cov)


def paired_analysis(lr: np.ndarray) -> dict:
    """The pre-registered statistics on per-seed log-ratios log(Z_g / Z_c)."""
    from scipy import stats

    lr = np.asarray(lr, dtype=float)
    n = int(lr.size)
    mean = float(lr.mean())
    sd = float(lr.std(ddof=1))
    se = sd / math.sqrt(n)
    tt = stats.ttest_1samp(lr, 0.0)
    t95 = float(stats.t.ppf(0.975, n - 1))
    t90 = float(stats.t.ppf(0.95, n - 1))
    k_lower = int(np.sum(lr < 0))
    k_ties = int(np.sum(lr == 0))
    sign = stats.binomtest(k_lower, n - k_ties, 0.5)
    wil = stats.wilcoxon(lr)
    lo, hi, cov = _median_ci_order_stat(np.exp(lr))
    return {
        "n": n,
        "mean_log_ratio": mean,
        "sd_log_ratio": sd,
        "geo_mean_ratio": math.exp(mean),
        "geo_mean_ratio_ci95": [math.exp(mean - t95 * se), math.exp(mean + t95 * se)],
        "geo_mean_ratio_ci90": [math.exp(mean - t90 * se), math.exp(mean + t90 * se)],
        "paired_t_p": float(tt.pvalue),
        "n_greedy_lower": k_lower,
        "n_ties": k_ties,
        "sign_test_p": float(sign.pvalue),
        "wilcoxon_p": float(wil.pvalue),
        "median_ratio": float(np.exp(np.median(lr))),
        "median_ratio_ci_order_stat": [lo, hi],
        "median_ratio_ci_coverage": cov,
    }


def _verdict(a: dict, holm_p: float) -> str:
    """Pre-registered decision rule."""
    direction = "greedy_higher" if a["mean_log_ratio"] > 0 else "greedy_lower"
    sign_dir_ok = (a["n_greedy_lower"] < (a["n"] - a["n_ties"]) / 2) == (direction == "greedy_higher")
    separated = holm_p < ALPHA_TEST and a["sign_test_p"] < ALPHA_TEST and sign_dir_ok
    lo90, hi90 = a["geo_mean_ratio_ci90"]
    equivalent = (math.log(lo90) > -EQUIV_MARGIN) and (math.log(hi90) < EQUIV_MARGIN)
    if separated and equivalent:
        return f"SEPARATED ({direction}) and EQUIVALENT within 10%"
    if separated:
        return f"SEPARATED ({direction})"
    if equivalent:
        return "EQUIVALENT within 10% (not separated)"
    return "UNRESOLVED"


def aggregate(rows: list[dict]) -> dict:
    """Per-substrate pre-registered paired analysis on the rows given."""
    per: dict[tuple[str, str], dict[int, dict]] = {}
    for r in rows:
        c = r["config"]
        per.setdefault((c["substrate"], c["schedule"]), {})[int(c["seed"])] = r["measurements"]
    out: dict = {"substrates": {}, "coverage_all_runs": None}
    pvals = {}
    for sub in SUBSTRATES:
        g = per.get((sub, GREEDY), {})
        c = per.get((sub, CLASSIC), {})
        seeds = sorted(set(g) & set(c))
        if len(seeds) < 3:
            continue
        lr = np.array([math.log(g[s]["final_Z"] / c[s]["final_Z"]) for s in seeds])
        lu = np.array([math.log(g[s]["final_Ueb"] / c[s]["final_Ueb"]) for s in seeds])
        a = paired_analysis(lr)
        a["seeds"] = [seeds[0], seeds[-1]]
        a["certified"] = {
            "median_ratio": float(np.exp(np.median(lu))),
            "n_greedy_lower": int(np.sum(lu < 0)),
            "log_ratio_min_max": [float(lu.min()), float(lu.max())],
        }
        slopes = [g[s]["late_slope_eta"] for s in seeds]
        a["greedy_slope_min_median_max"] = [float(np.min(slopes)), float(np.median(slopes)),
                                            float(np.max(slopes))]
        out["substrates"][sub] = a
        pvals[sub] = a["paired_t_p"]
    # Holm across the substrates present.
    order = sorted(pvals, key=lambda s: pvals[s])
    m = len(order)
    running = 0.0
    for i, sub in enumerate(order):
        adj = min(1.0, (m - i) * pvals[sub])
        running = max(running, adj)
        out["substrates"][sub]["paired_t_p_holm"] = running
        out["substrates"][sub]["verdict"] = _verdict(out["substrates"][sub], running)
    covs = [r["measurements"]["coverage_dist"] for r in rows]
    out["coverage_all_runs"] = {"min": float(np.min(covs)), "mean": float(np.mean(covs)),
                                "n_runs": len(covs)}
    idents = [r["measurements"]["ident_max_relerr"] for r in rows
              if r["measurements"].get("ident_max_relerr") is not None]
    if idents:
        out["ident_max_relerr_ledger_on"] = float(np.max(idents))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--list-cells", action="store_true")
    ap.add_argument("--mode", default="full")
    ap.add_argument("--aggregate", metavar="PER_CELL_JSONL")
    args = ap.parse_args()
    if args.list_cells:
        grid = build_grid(args.mode)
        for cfg in grid:
            print(cell_label(cfg))
        print(f"# {len(grid)} cells, {sum(len(c['seeds']) for c in grid)} runs")
        return
    if args.aggregate:
        rows = [json.loads(ln) for ln in
                Path(args.aggregate).read_text().splitlines() if ln.strip()]
        print(json.dumps(aggregate(rows), indent=1))
        return
    ap.error(
        "no local full-run path: the cells ran on a cloud batch runner that is not in this repository; "
        "use --list-cells or --aggregate"
    )


if __name__ == "__main__":
    main()
