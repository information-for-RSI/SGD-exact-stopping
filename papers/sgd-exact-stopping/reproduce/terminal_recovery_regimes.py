"""terminal_recovery_regimes - Terminal-recovery payoff across regimes: where is the terminal-recovery proposition's
validity-free repair worth applying?

The terminal-recovery proposition recovers part of the averaged-side
certificate's discarded terminal term, the fraction LB/Z_{t+1}, through the
observable lower bound LB = ||grad f||^2 / L^2,
at no validity cost. The S4 receipt of sgd_certificate_strengthenings_receipts.py
(stored as results/strengthening_receipts.json) estimates the payoff at 1.46%
of the final averaged-side gap of one logistic-pool run. This experiment
maps the payoff:
the recovered fraction of the averaged-side certificate-to-truth gap
across substrates (the anisotropic quadratic; the ridge-logistic pool;
ridge logistic on the FULL covertype pool — the smooth real-data substrate,
since the anchor's hinge protocol is nonsmooth and sits outside the
proposition's own hypothesis), batch sizes (32, 256), starting envelopes
(the protocol ball-diameter R0 = 8/mu vs the loose default G^2/mu^2),
horizons (log-spaced checkpoints along each run), certificates (H and EB),
and — the tight-regime limit — the ORACLE variants that substitute
the true distance into the boundary (clock and range), which remove the envelope
substitution entirely and show what the recovery is worth once the
dominant slack is addressed.

Instrumentation receipts built into the design: LB <= Z checked at every
checkpoint (validity); L computed exactly per substrate (never estimated);
the terminal_recovery_regimes sub-side engine cross-checked against certificate_ledger's
run_ledger on every synthetic cell (engine-equality receipt for the copied update lines; the two
share the boundary functions and the substrate); coverage of
the CORRECTED certificates (U - recovery) verified per checkpoint.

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
    build_covtype_logistic_pool,
    crosscheck_vs_engine,
    jsonable,
    make_logistic_pool,
    make_quadratic,
    run_terminal_recovery,
)

EID = "terminal_recovery_regimes"
PAPER_ID = "certificate_slack"

_SEEDS = (0, 1, 2)
_BS = (32, 256)
_T = {"quad": 40_000, "logistic": 40_000, "covtype-logistic": 20_000}
_R0_KEYS = ("protocol", "loose")


def _r0_value(key: str, sub) -> float:
    if key == "protocol":
        return R0_PROTOCOL  # ball diameter^2 = 8/mu >= Z_t0 always
    if key == "loose":
        return sub.G * sub.G / (MU * MU)  # the engine's default loose start
    msg = f"unknown R0 key {key!r}"
    raise ValueError(msg)


def build_grid(mode: str = "full") -> list[dict]:
    """Full grid: 3 substrates x 2 batch sizes x 2 R0 x 3 seeds = 36 cells."""
    if mode == "smoke_2pt_small":
        return [
            {"substrate": "quad", "b": 32, "R0": "protocol",
             "T": 4_000, "seed": 0},
            {"substrate": "covtype-logistic", "b": 256, "R0": "protocol",
             "T": 1_000, "seed": 0},
        ]
    if mode == "smoke_2pt_large":
        return [
            {"substrate": "quad", "b": 32, "R0": "protocol",
             "T": 16_000, "seed": 0},
            {"substrate": "covtype-logistic", "b": 256, "R0": "protocol",
             "T": 4_000, "seed": 0},
        ]
    if mode != "full":
        msg = f"unknown mode {mode!r}"
        raise ValueError(msg)
    return [
        {"substrate": sub, "b": b, "R0": r0, "T": _T[sub], "seed": seed}
        for sub in ("quad", "logistic", "covtype-logistic")
        for b in _BS
        for r0 in _R0_KEYS
        for seed in _SEEDS
    ]


def cell_id(cfg: dict) -> str:
    return (
        f"{cfg['substrate']}_b{cfg['b']}_R0-{cfg['R0']}_T{cfg['T']}"
        f"_seed{cfg['seed']}"
    )


def _build_substrate(cfg: dict):
    if cfg["substrate"] == "quad":
        return make_quadratic(), None
    if cfg["substrate"] == "logistic":
        return make_logistic_pool(), None
    if cfg["substrate"] == "covtype-logistic":
        pool, receipts = build_covtype_logistic_pool()
        return pool, receipts
    msg = f"unknown substrate {cfg['substrate']!r}"
    raise ValueError(msg)


def run_cell(cfg: dict) -> dict:
    """One (substrate, b, R0, seed) lsb run -> row with the
    recovered-fraction map along the run."""
    t0 = time.time()
    sub, receipts = _build_substrate(cfg)
    interior_margin = float(np.linalg.norm(sub.xstar)) / sub.radius
    R0 = _r0_value(cfg["R0"], sub)
    res = run_terminal_recovery(
        sub, T=int(cfg["T"]), b=int(cfg["b"]), alpha=ALPHA,
        seed=int(cfg["seed"]), R0=R0,
    )
    measurements = dict(res["measurements"])
    measurements["interior_margin"] = interior_margin
    measurements["interior_hypothesis_holds"] = bool(interior_margin < 1.0)
    measurements["xstar_receipts"] = receipts
    # Engine-equality receipt on the cheap synthetic substrates (the
    # covertype pool's full run_ledger pass is the expensive route). The
    # synthetic cross-checks cover the update lines copied from run_ledger,
    # which are also used by the covertype run. They cannot see an error in
    # code shared by the two engines: the boundary functions, the schedule
    # and the substrate.
    if cfg["substrate"] in ("quad", "logistic"):
        rel = crosscheck_vs_engine(
            sub, T=int(cfg["T"]), b=int(cfg["b"]), alpha=ALPHA,
            seed=int(cfg["seed"]), R0=R0,
        )
        measurements["engine_crosscheck_relerr"] = rel
        measurements["engine_crosscheck_pass"] = bool(rel["max"] <= 1e-8)
    return jsonable({
        "cell_id": cell_id(cfg),
        "config": dict(cfg),
        "measurements": measurements,
        "trajectory": res["trajectory"],
        "wall_s": time.time() - t0,
        "exit_status": "ok",
    })


def aggregate(rows: list[dict]) -> dict:
    """The regime map: recovered fraction per (substrate, b, R0) for the
    observable and oracle certificates, plus the validity receipts."""
    out: dict = {"cells": {}, "validity": {}}
    for r in rows:
        m = r["measurements"]
        key = (f"{r['config']['substrate']}|b{r['config']['b']}"
               f"|R0-{r['config']['R0']}")
        out["cells"].setdefault(key, []).append({
            "seed": r["config"]["seed"],
            "final_rec_frac": {
                tag: m["final"].get(f"rec_frac_{tag}")
                for tag in ("h", "eb", "h_oracle", "eb_oracle")
            },
            "max_rec_frac": m["max_rec_frac"],
        })
    out["validity"] = {
        "lb_valid_all_cells": bool(all(
            r["measurements"]["lb_valid_all_checkpoints"] for r in rows)),
        "corrected_coverage_min": float(min(
            min(r["measurements"]["coverage_corrected"].values())
            for r in rows)),
        "crosscheck_max_relerr": float(max(
            (r["measurements"].get("engine_crosscheck_relerr", {"max": 0.0})
             ["max"]) for r in rows)),
    }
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
