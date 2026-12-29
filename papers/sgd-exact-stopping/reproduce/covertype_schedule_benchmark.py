"""covertype_schedule_benchmark - Real-data schedule benchmark: six predictable schedules under the
anchor's empirical-Bernstein certificate on the anchor's covertype hinge
protocol, multi-seed.

certificate_schedules (single seed) and schedule_sweep (20 seeds) established on the two SYNTHETIC
substrates that (a) the certificate-greedy stepsize lands in the classical
c/(mu t) family and (b) the certified-envelope margins are seed-stable and
SUBSTRATE-DEPENDENT (the greedy-vs-1/(mu t) margin flips sign between the
quadratic and the logistic pool) — which is exactly the caveat that blocks
any real-data schedule recommendation. This experiment runs the same six
predictable schedules (1/(mu t); 2/(mu(t+1)); const 0.03/mu; const 0.1/mu;
intrinsic clock; certificate-greedy EB) through the same certificate_ledger engine on
the anchor's covertype protocol (hinge + (mu/2)||x||^2, mu=0.1, projection
ball sqrt(2/mu), G = sqrt(2 mu) + M, R_0 = 8/mu, alpha=0.01; full
581,012-row pool, b=256, T=20,000 — the covertype_decomposition b=256 arm's budget), 20
seeds. --aggregate summarizes, per schedule, the final certified envelope,
the final realized error and the fitted late decay exponent of the
stepsize, with paired per-seed greedy-vs-classical log-ratios and coverage.
run_cell also records each run's certified time-to-epsilon and final
ledger shares.

By default every one of the 54 feature columns is standardized, and the
maximum example norm is M = 440.13. The anchor standardizes its dense
features, which the paper reads as the ten quantitative columns
(M = 13.93); set COVTYPE_STANDARDIZE=dense to do the same. Unless stated
otherwise, this benchmark's values in the paper are taken from the dense
rows, results/forest_cover_schedule_benchmark_per_cell.jsonl. Values from
the all-columns rows, results/schedule_benchmark_all_columns_per_cell.jsonl,
are given in the paper's appendix of measured values. The dense rows have ledger_on = false
and no ledger shares.

Cells RETURN rows; a cloud batch runner is the
single persist_per_cell writer. This module performs no science at import.

Run surface:
  --list-cells [--mode full|smoke_2pt_small|smoke_2pt_large]
  --aggregate <per_cell.jsonl>  (local, post-fetch; no science compute)
"""

from __future__ import annotations

import argparse
import json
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
    run_ledger,
    sched_cert_greedy,
    sched_classic,
    sched_constant,
    sched_intrinsic,
    sched_lsb,
)

EID = "covertype_schedule_benchmark"
PAPER_ID = "certificate_slack"

B = 256
T_FULL = 20_000
SEEDS = tuple(range(7100, 7120))  # 20 seeds; disjoint from schedule_sweep's 7000..7019

# The six predictable schedules of certificate_schedules/schedule_sweep (the greedy rule is the
# sixth), unchanged, on the real substrate.
SCHEDULES: dict[str, object] = {
    "classic-1-over-mu-t": lambda: sched_classic(MU),
    "lsb-2-over-mu-t-plus-1": lambda: sched_lsb(MU),
    "const-0.03-over-mu": lambda: sched_constant(MU, 0.03),
    "const-0.1-over-mu": lambda: sched_constant(MU, 0.1),
    "intrinsic-clock": lambda: sched_intrinsic(MU),
    "cert-greedy-eb": lambda: sched_cert_greedy(MU),
}

EPS_GRID = np.geomspace(1e-4, 1e4, 33)

EB_SHARE_KEYS = (
    "S_init", "S_curv", "S_proj", "S_obs_env_eb", "S_obs_dir_eb", "S_bnd_eb",
)


def build_grid(mode: str = "full") -> list[dict]:
    """Cell list per mode. The two smoke modes are the two-point
    smoke at two work magnitudes (T=1,000 vs T=4,000) on the REAL pool,
    covering both a closed-form schedule and the greedy rule, the one
    schedule that searches a grid of stepsizes."""
    if mode == "full":
        return [
            {"schedule": s, "seed": seed, "T": T_FULL, "b": B}
            for s in SCHEDULES
            for seed in SEEDS
        ]
    if mode == "smoke_2pt_small":
        return [
            {"schedule": s, "seed": SEEDS[0], "T": 1_000, "b": B}
            for s in ("lsb-2-over-mu-t-plus-1", "cert-greedy-eb")
        ]
    if mode == "smoke_2pt_large":
        return [
            {"schedule": s, "seed": SEEDS[0], "T": 4_000, "b": B}
            for s in ("lsb-2-over-mu-t-plus-1", "cert-greedy-eb")
        ]
    msg = f"unknown mode {mode!r}"
    raise ValueError(msg)


def cell_id(cfg: dict) -> str:
    return (
        f"covtype_b{cfg['b']}_T{cfg['T']}_{cfg['schedule']}_seed{cfg['seed']}"
    )


def run_cell(cfg: dict) -> dict:
    """One (schedule, seed) run on the covertype hinge protocol -> row."""
    t0 = time.time()
    pool, receipts = build_covtype_hinge_pool()
    sched = SCHEDULES[cfg["schedule"]]()
    run = run_ledger(
        pool, T=int(cfg["T"]), b=int(cfg["b"]), alpha=ALPHA, schedule=sched,
        mu=MU, seed=int(cfg["seed"]), sub_side=False, R0=R0_PROTOCOL,
    )
    shares = {k: float(getattr(run, k)[-1]) for k in EB_SHARE_KEYS}
    certified_tau = {}
    for eps in EPS_GRID:
        hit = np.nonzero(run.Ueb <= eps)[0]
        certified_tau[f"{eps:.3e}"] = (
            float(run.t[hit[0]]) if hit.size else None
        )
    measurements = {
        "final_Ueb": float(run.Ueb[-1]),
        "final_Uh": float(run.Uh[-1]),
        "final_Uwc": float(run.Uwc[-1]),
        "final_Z": float(run.Z_next[-1]),
        "coverage_dist": float(np.mean(run.Z_next <= run.Ueb)),
        "ident_max_relerr": float(run.ident_max_relerr),
        "late_slope_eta": late_slope(run.t, run.eta),
        "final_shares_eb": shares,
        "certified_tau": certified_tau,
        "xstar_receipts": receipts,
    }
    trajectory = [
        {"t": int(run.t[i]), "Ueb": float(run.Ueb[i]),
         "Z": float(run.Z_next[i]), "eta": float(run.eta[i])}
        for i in range(len(run.t))
    ]
    return jsonable({
        "cell_id": cell_id(cfg),
        "config": dict(cfg),
        "measurements": measurements,
        "trajectory": trajectory,
        "wall_s": time.time() - t0,
        "exit_status": "ok",
    })


# --------------------------------------------------------------------------- #
# Local post-fetch aggregation (no science compute; reads persisted rows).    #
# --------------------------------------------------------------------------- #

def aggregate(rows: list[dict]) -> dict:
    """Seed-level summary in the schedule_sweep shape: per-schedule quantiles +
    PAIRED per-seed greedy-vs-classical log-ratios on both measures."""
    per: dict[str, dict[str, dict[int, float]]] = {}
    for r in rows:
        cfg = r["config"]
        m = r["measurements"]
        per.setdefault(cfg["schedule"], {"U": {}, "Z": {}, "slope": {}})
        per[cfg["schedule"]]["U"][cfg["seed"]] = m["final_Ueb"]
        per[cfg["schedule"]]["Z"][cfg["seed"]] = m["final_Z"]
        per[cfg["schedule"]]["slope"][cfg["seed"]] = m["late_slope_eta"]

    def q(vals):
        a = np.asarray(sorted(vals))
        return [float(np.percentile(a, 2.5)), float(np.median(a)),
                float(np.percentile(a, 97.5))]

    out = {"runs": {}, "paired": {}}
    for s, d in per.items():
        out["runs"][s] = {
            "final_Ueb_q": q(list(d["U"].values())),
            "final_Z_q": q(list(d["Z"].values())),
            "slope_q": q(list(d["slope"].values())),
            "n_seeds": len(d["U"]),
        }
    greedy = per.get("cert-greedy-eb")
    if greedy:
        for ref in ("classic-1-over-mu-t", "lsb-2-over-mu-t-plus-1"):
            if ref not in per:
                continue
            for what in ("U", "Z"):
                seeds = sorted(set(greedy[what]) & set(per[ref][what]))
                lr = np.array([
                    np.log(greedy[what][s] / per[ref][what][s]) for s in seeds
                ])
                out["paired"][f"greedy_vs_{ref}|{what}"] = {
                    "log_ratio_q": [float(np.percentile(lr, 2.5)),
                                    float(np.median(lr)),
                                    float(np.percentile(lr, 97.5))],
                    "frac_seeds_greedy_smaller": float(np.mean(lr < 0)),
                    "median_ratio": float(np.exp(np.median(lr))),
                    "n_pairs": len(seeds),
                }
    covs = [r["measurements"]["coverage_dist"] for r in rows]
    out["coverage_all_runs"] = {"min": float(np.min(covs)),
                                "mean": float(np.mean(covs)),
                                "n_runs": len(covs)}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--list-cells", action="store_true")
    ap.add_argument("--mode", default="full")
    ap.add_argument("--aggregate", metavar="PER_CELL_JSONL")
    args = ap.parse_args()
    if args.list_cells:
        for cfg in build_grid(args.mode):
            print(cell_id(cfg))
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
