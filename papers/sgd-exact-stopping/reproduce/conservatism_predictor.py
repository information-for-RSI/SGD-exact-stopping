"""conservatism_predictor - The conservatism relation as a conservatism predictor: from a
run prefix, predict the final certificate-to-truth ratio via the closure proposition's
fixed point plus the measured clock drift, across substrates, batch sizes,
and schedules.

The conservatism relation (a theorem of the paper's appendix) is an exact per-checkpoint relation
rho = 1 + gamma - xi + c sqrt(barrho) beta for the sub-Gaussian distance
certificate, and the closure proposition's fixed point errs by exactly the clock drift
in the boundary-dominant regime (the S1 receipt of
sgd_certificate_strengthenings_receipts.py, stored in
results/strengthening_receipts.json: in-sample median 1.000, q10-q90
[0.997, 1.000]). That receipt is IN-SAMPLE: it reads whole runs. This
experiment tests the relation as a forecast.  It spends the first
2-20% of the step budget, extrapolates the closure's inputs (c*beta, q,
drift) log-linearly in log t, solves the fixed point at T, and predicts how
conservative the certificate will end up.  It measures the prediction
error against two baselines (persistence: rho stays at its prefix value;
no-drift: the fixed point with the drift ignored) on the two synthetic
substrates and the anchor's covertype protocol.  On the stored runs
persistence has the smallest median error at every prefix fraction.

Primary target is the sub-Gaussian (H) certificate's rho — the object
that theorem is stated for. The EB certificate's conservatism is
tracked secondarily through the prefix-to-final stability of rho_EB/rho_H
(the paper states the partition and, in a corollary, the conservatism
relation for the EB certificate too; this predictor forecasts the H
certificate only, and the stability ratio measures how far the H-predictor
transfers).

Cells RETURN rows; a cloud batch runner is the
single persist_per_cell writer. This module performs no science at import.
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
    make_logistic_pool,
    make_quadratic,
    run_ledger,
    sched_cert_greedy,
    sched_classic,
    sched_lsb,
    selfinflation_curves,
    selfinflation_predict,
)

EID = "conservatism_predictor"
PAPER_ID = "certificate_slack"

PREFIX_FRACS = (0.02, 0.05, 0.10, 0.20)

SCHEDULES: dict[str, object] = {
    "lsb-2-over-mu-t-plus-1": lambda: sched_lsb(MU),
    "classic-1-over-mu-t": lambda: sched_classic(MU),
    "cert-greedy-eb": lambda: sched_cert_greedy(MU),
}

# (b -> T) matching the certificate_ledger horizons on the synthetic substrates and the
# covertype_decomposition budgets on covertype.
_SYNTH_T = {1: 120_000, 32: 40_000, 256: 12_000}
_COV_T = {256: 20_000, 1024: 10_000}
_SYNTH_SEEDS = (0, 1, 2, 3, 4)
_COV_SEEDS = (0, 1, 2)


def build_grid(mode: str = "full") -> list[dict]:
    """Full grid: 59 cells.

    quad/logistic x lsb x b in {1,32,256} x 5 seeds        (30 cells)
    quad/logistic x {classic, greedy} x b=32 x 5 seeds     (20 cells)
    covertype-hinge x lsb x b in {256,1024} x 3 seeds      ( 9 cells,
      + covertype x classic x b=256 x 3 of those 9)
    """
    if mode == "smoke_2pt_small":
        return [
            {"substrate": "quad", "schedule": "lsb-2-over-mu-t-plus-1",
             "b": 32, "T": 2_000, "seed": 0},
            {"substrate": "covtype-hinge", "schedule": "lsb-2-over-mu-t-plus-1",
             "b": 256, "T": 1_000, "seed": 0},
        ]
    if mode == "smoke_2pt_large":
        return [
            {"substrate": "quad", "schedule": "lsb-2-over-mu-t-plus-1",
             "b": 32, "T": 8_000, "seed": 0},
            {"substrate": "covtype-hinge", "schedule": "lsb-2-over-mu-t-plus-1",
             "b": 256, "T": 4_000, "seed": 0},
        ]
    if mode != "full":
        msg = f"unknown mode {mode!r}"
        raise ValueError(msg)
    cells: list[dict] = []
    for sub in ("quad", "logistic"):
        for b, T in _SYNTH_T.items():
            for seed in _SYNTH_SEEDS:
                cells.append({"substrate": sub,
                              "schedule": "lsb-2-over-mu-t-plus-1",
                              "b": b, "T": T, "seed": seed})
        for sched in ("classic-1-over-mu-t", "cert-greedy-eb"):
            for seed in _SYNTH_SEEDS:
                cells.append({"substrate": sub, "schedule": sched,
                              "b": 32, "T": _SYNTH_T[32], "seed": seed})
    for b, T in _COV_T.items():
        for seed in _COV_SEEDS:
            cells.append({"substrate": "covtype-hinge",
                          "schedule": "lsb-2-over-mu-t-plus-1",
                          "b": b, "T": T, "seed": seed})
    for seed in _COV_SEEDS:
        cells.append({"substrate": "covtype-hinge",
                      "schedule": "classic-1-over-mu-t",
                      "b": 256, "T": _COV_T[256], "seed": seed})
    return cells


def cell_id(cfg: dict) -> str:
    return (
        f"{cfg['substrate']}_b{cfg['b']}_T{cfg['T']}_{cfg['schedule']}"
        f"_seed{cfg['seed']}"
    )


def _build_substrate(cfg: dict):
    if cfg["substrate"] == "quad":
        return make_quadratic(), None, None
    if cfg["substrate"] == "logistic":
        return make_logistic_pool(), None, None
    if cfg["substrate"] == "covtype-hinge":
        pool, receipts = build_covtype_hinge_pool()
        return pool, receipts, R0_PROTOCOL
    msg = f"unknown substrate {cfg['substrate']!r}"
    raise ValueError(msg)


def run_cell(cfg: dict) -> dict:
    """One run + the prefix predictions computed from its own trajectory."""
    t0 = time.time()
    sub, receipts, R0 = _build_substrate(cfg)
    sched = SCHEDULES[cfg["schedule"]]()
    run = run_ledger(
        sub, T=int(cfg["T"]), b=int(cfg["b"]), alpha=ALPHA, schedule=sched,
        mu=MU, seed=int(cfg["seed"]), sub_side=False, R0=R0,
    )
    curves = selfinflation_curves(run, alpha=ALPHA)
    pred = selfinflation_predict(curves, T=int(cfg["T"]), fracs=PREFIX_FRACS)

    # Secondary: prefix-to-final stability of rho_EB / rho_H.
    ratio_ebh = curves["rho_eb"] / curves["rho"]
    eb_stability = {}
    for frac in PREFIX_FRACS:
        t_p = frac * int(cfg["T"])
        idx = int(np.searchsorted(curves["t"], t_p, side="right")) - 1
        if idx >= 0:
            eb_stability[f"{frac:.2f}"] = {
                "ratio_at_prefix": float(ratio_ebh[idx]),
                "ratio_at_T": float(ratio_ebh[-1]),
            }
    measurements = {
        "prediction": pred,
        "eb_over_h_stability": eb_stability,
        "coverage_dist_eb": float(np.mean(run.Z_next <= run.Ueb)),
        "coverage_dist_h": float(np.mean(run.Z_next <= run.Uh)),
        "ident_max_relerr": float(run.ident_max_relerr),
        "final_rho_h": float(curves["rho"][-1]),
        "final_rho_eb": float(curves["rho_eb"][-1]),
        "drift_range": [float(np.nanmin(curves["drift"])),
                        float(np.nanmax(curves["drift"]))],
        "xstar_receipts": receipts,
    }
    trajectory = [
        {"t": int(curves["t"][i]),
         "rho_h": float(curves["rho"][i]),
         "rho_eb": float(curves["rho_eb"][i]),
         "q": float(curves["q"][i]),
         "cbeta": float(curves["cbeta"][i]),
         "barrho": float(curves["barrho"][i]),
         "drift": float(curves["drift"][i]),
         "rho_hat_insample": float(curves["rho_hat"][i])}
        for i in range(len(curves["t"]))
    ]
    return jsonable({
        "cell_id": cell_id(cfg),
        "config": dict(cfg),
        "measurements": measurements,
        "trajectory": trajectory,
        "wall_s": time.time() - t0,
        "exit_status": "ok",
    })


def aggregate(rows: list[dict]) -> dict:
    """Prediction-error distributions per (substrate family, prefix frac),
    tool vs the two baselines, plus the in-sample closure receipt."""
    out: dict = {"per_frac": {}, "insample": {}}
    for frac in PREFIX_FRACS:
        key = f"{frac:.2f}"
        errs = {"tool": [], "persistence": [], "nodrift": []}
        for r in rows:
            p = r["measurements"]["prediction"]["per_frac"].get(key)
            if not p or p.get("status") != "ok":
                continue
            errs["tool"].append(abs(p["err_log10"]))
            errs["persistence"].append(abs(p["err_log10_persistence"]))
            errs["nodrift"].append(abs(p["err_log10_nodrift"]))
        if errs["tool"]:
            out["per_frac"][key] = {
                k: {"median": float(np.median(v)),
                    "q90": float(np.percentile(v, 90)),
                    "n": len(v)}
                for k, v in errs.items()
            }
            wins = [t < p for t, p in
                    zip(errs["tool"], errs["persistence"], strict=True)]
            out["per_frac"][key]["frac_cells_tool_beats_persistence"] = float(
                np.mean(wins))
    med = [r["measurements"]["prediction"]["insample_closure"]["median"]
           for r in rows]
    out["insample"] = {"median_of_medians": float(np.median(med)),
                       "worst": float(np.max(np.abs(np.log(med))))}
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
