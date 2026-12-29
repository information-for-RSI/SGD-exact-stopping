"""source_replication_control - Source-replication control for the forest-cover protocol.

The source (arXiv:2608.25551) prints numbers that a faithful copy of its
forest-cover protocol must reproduce:

  * b = 256 (its Section 5.2). On the averaged side, with threshold 1e-3,
    its empirical-Bernstein certificate first certifies at 5.1e6 gradient
    lookups, its sub-Gaussian certificate at 2.6e8, and its worst-case
    baseline at 1.6e9.
  * b in {1, 32, 1024}, budget 1e7 lookups each (its Section 5.3). At the
    end of the budget the log-gap share
        rho = log(worst-case / EB) / log(worst-case / truth)
    is 24.8%, 43.6% and 53.8%.

Section 5.2 also prints the two ratios behind the b = 256 counts: the
sub-Gaussian certificate certifies 6.1 times earlier than the worst-case
baseline, and the empirical-Bernstein certificate 312 times earlier.

This experiment runs the certificates alone at those budgets, under two
preprocessings of the same 581,012 rows:

  "dense"  the ten quantitative columns standardized, indicators 0/1
           (the paper's reading of the source's "dense features";
           M = 13.93, G = 14.37);
  "all"    every column standardized, the indicators included (one
           paragraph of the paper's appendices gives values in this mode;
           M = 440.13, G = 440.57).

The engine is certificate_ledger's ``run_ledger``, unchanged. The per-step full-pool
pass is switched off (``LedgerFreeView`` of greedy_classic_power): it feeds the ledger
components only, and the certificates and the realized error do not read
it. The realized averaged-side error is evaluated on the full pool at
every checkpoint.

The worst-case bound depends on the data only through G. ``worst_case_sub``
recomputes it from the engine's own update lines and boundary functions,
and every run checks that recursion against the engine's recorded values.

Cells RETURN rows; a cloud batch runner is the
single persist_per_cell writer. This module performs no science at import.

Run surface:
  --list-cells [--mode full|smoke_2pt_small|smoke_2pt_large]
  --aggregate <per_cell.jsonl>   (local, post-fetch; no science compute)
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
    run_ledger,
    sched_lsb,
    stitched_H_abs,
    stitched_H_ratio,
)
from greedy_classic_power import LedgerFreeView  # noqa: E402

EID = "source_replication_control"
PAPER_ID = "certificate_slack"

EPS = 1e-3  # the source's threshold on the averaged side
T0 = 4      # the engine's and the source's first certified step

# The numbers printed by the source (two or three significant digits).
SOURCE = {
    "eb_lookups_b256": 5.1e6,
    "h_lookups_b256": 2.6e8,
    "wc_lookups_b256": 1.6e9,
    "rho_at_1e7": {1: 0.248, 32: 0.436, 1024: 0.538},
    "budget_lookups": 1e7,
}

# Pre-registered tolerances (written before any run).
TOL_CROSSING_REL = 0.10   # median first-crossing lookups within 10% of the source's
TOL_RHO_ABS = 0.025       # median share within 2.5 percentage points

SEEDS = (8200, 8201, 8202)  # fresh; disjoint from every earlier seed range of this paper
B_CROSS = 256
T_CROSS = 1_250_000         # 3.2e8 lookups: 23% past the source's sub-Gaussian count
T_CROSS_SHORT = 24_000      # 6.1e6 lookups: 20% past the source's EB count
# The sub-Gaussian crossing is read from one long run. The certificate reads
# the trajectory only through sums of squared minibatch-gradient norms, so it
# should vary little with the seed; the three seeds' values at T_CROSS_SHORT
# measure that, and the single-seed reading stands only if they agree to this
# margin.
TOL_H_SEED_SPREAD = 0.01
SOURCE_RATIOS = {"wc_over_h": 6.1, "wc_over_eb": 312.0}  # reported, not gated

# The certificates in the share barely vary across
# seeds: over the three registered seeds the empirical-Bernstein certificate
# moves by about 0.1% and the worst-case bound not at all, while the realized
# error at the end of the budget varies by a factor of about three. So a
# share varies across seeds mainly through the realized error, and three
# seeds do not show how far one trajectory can sit from their median. The
# b = 32 arm is the cheap one: 99 more seeds there measure that spread.
SEEDS_EXT = tuple(range(8300, 8399))
B_EXT = 32
SHARE_ARMS = {1: 10_000_000, 32: 312_500, 1024: 9_766}  # b -> T at 1e7 lookups
T_WC_MAX = 8_000_000        # recursion horizon; the dense crossing sits near 6.3e6


# --------------------------------------------------------------------------- #
# The worst-case averaged-side bound as a function of t alone.                #
# --------------------------------------------------------------------------- #

def worst_case_sub(G: float, b: int, t_max: int, marks=(), eps: float = EPS,
                   stop_at_crossing: bool = False) -> tuple[int | None, dict]:
    """First t with the worst-case averaged-side bound <= eps, and its values
    at ``marks``.

    Mirrors ``run_ledger``'s update lines for I0w, Nwc, Wwc2, Uwc2, Swt,
    Vsub_wc and Uwc_sub, with the engine's own boundary functions. No data
    enters: the bound depends on the pool only through G.
    """
    sigma2 = G * G
    log2A = 0.0
    I0w = R0_PROTOCOL
    Nwc = 0.0
    Wwc2 = 0.0
    Rwc2 = R0_PROTOCOL
    Vsub_wc = 0.0
    Swt = 0.0
    init_term = 0.25 * MU * T0 * (T0 - 1.0)
    marks = set(int(m) for m in marks)
    last_mark = max(marks) if marks else 0
    cross: int | None = None
    out: dict[int, float] = {}
    for t in range(T0, int(t_max) + 1):
        eta = float(min(0.4999 / MU, max(1e-12, 2.0 / (MU * (t + 1)))))
        a_t = 1.0 - 2.0 * MU * eta
        log2A -= math.log2(a_t)
        I0w *= a_t
        Nwc = a_t * Nwc + eta * eta * sigma2
        Wwc2 = a_t * a_t * Wwc2 + (sigma2 / b) * eta * eta * Rwc2
        Uwc2 = I0w + Nwc + 4.0 * stitched_H_ratio(Wwc2, log2A, ALPHA / 2)
        Swt += t
        Vsub_wc += (sigma2 / b) * t * t * Rwc2
        if cross is None or t in marks:
            u_sub = ((t - T0 + 1.0) * sigma2 / MU + init_term * R0_PROTOCOL
                     + 2.0 * stitched_H_abs(Vsub_wc, ALPHA / 2)) / Swt
            if cross is None and u_sub <= eps:
                cross = t
            if t in marks:
                out[t] = u_sub
        Rwc2 = Uwc2
        if stop_at_crossing and cross is not None and t >= last_mark:
            break
    return cross, out


# --------------------------------------------------------------------------- #
# Grid.                                                                       #
# --------------------------------------------------------------------------- #

def _sgd_cell(task: str, standardize: str, b: int, T: int, seed: int,
              n_ckpt: int) -> dict:
    return {"task": task, "standardize": standardize, "b": int(b), "T": int(T),
            "seed": int(seed), "n_ckpt": int(n_ckpt)}


def build_grid(mode: str = "full") -> list[dict]:
    """full: 117 cells. The first 18 are the grid as registered:
      crossing  b=256: dense, one seed to T=1.25e6 (reads both crossings) and
                two seeds to T=24,000 (the EB crossing); all, one seed to
                T=24,000                                                 (4)
      share     b in {1, 32, 1024} at 1e7 lookups: dense x 3 + all x 1 (12)
      worst_case  the deterministic recursion at each mode's G         (2)
    The other 99 are the follow-up: the dense b=32 share arm on SEEDS_EXT.
    The fan-out skips cells already checkpointed, so a re-dispatch after the
    registered grid runs only the follow-up cells.
    smoke_2pt_small / smoke_2pt_large: one dense cell per batch size at two
    horizons. The large b=256 cell runs to T=24,000 (6.1e6
    lookups), past the source's empirical-Bernstein count, so the smoke
    already reads one of the source's numbers.
    """
    if mode in ("smoke_2pt_small", "smoke_2pt_large"):
        small = mode.endswith("small")
        return [
            _sgd_cell("crossing", "dense", 256, 6_000 if small else 24_000, SEEDS[0], 600),
            _sgd_cell("share", "dense", 1024, 150 if small else 600, SEEDS[0], 60),
            _sgd_cell("share", "dense", 1, 100_000 if small else 400_000, SEEDS[0], 120),
            _sgd_cell("share", "dense", 32, 10_000 if small else 40_000, SEEDS[0], 120),
        ]
    if mode != "full":
        msg = f"unknown mode {mode!r}"
        raise ValueError(msg)
    cells = [_sgd_cell("crossing", "dense", B_CROSS, T_CROSS, SEEDS[0], 3000)]
    cells += [_sgd_cell("crossing", "dense", B_CROSS, T_CROSS_SHORT, s, 600)
              for s in SEEDS[1:]]
    cells.append(_sgd_cell("crossing", "all", B_CROSS, T_CROSS_SHORT, SEEDS[0], 600))
    for b, T in SHARE_ARMS.items():
        cells += [_sgd_cell("share", "dense", b, T, s, 400) for s in SEEDS]
        cells.append(_sgd_cell("share", "all", b, T, SEEDS[0], 400))
    cells += [{"task": "worst_case", "standardize": m, "b": B_CROSS, "T": T_WC_MAX}
              for m in ("dense", "all")]
    cells += [_sgd_cell("share", "dense", B_EXT, SHARE_ARMS[B_EXT], s, 400)
              for s in SEEDS_EXT]
    return cells


def cell_id(cfg: dict) -> str:
    if cfg["task"] == "worst_case":
        return f"worst_case_{cfg['standardize']}_b{cfg['b']}_T{cfg['T']}"
    return (f"{cfg['task']}_{cfg['standardize']}_b{cfg['b']}_T{cfg['T']}"
            f"_seed{cfg['seed']}")


# --------------------------------------------------------------------------- #
# Cells.                                                                      #
# --------------------------------------------------------------------------- #

def first_crossing(t: np.ndarray, u: np.ndarray, b: int, eps: float = EPS) -> dict | None:
    """First recorded checkpoint with u <= eps, the checkpoint before it, and
    the log-log interpolated crossing between the two, in steps and lookups."""
    idx = np.nonzero(u <= eps)[0]
    if len(idx) == 0:
        return None
    i = int(idx[0])
    if i == 0 or not (u[i - 1] > eps and u[i - 1] > u[i]):
        t_interp = float(t[i])
        t_prev = None if i == 0 else int(t[i - 1])
    else:
        lo, hi = math.log(t[i - 1]), math.log(t[i])
        frac = (math.log(u[i - 1]) - math.log(eps)) / (math.log(u[i - 1]) - math.log(u[i]))
        t_interp = math.exp(lo + frac * (hi - lo))
        t_prev = int(t[i - 1])
    return {"t_first": int(t[i]), "t_prev": t_prev, "t_interp": t_interp,
            "lookups_first": int(t[i]) * b, "lookups_interp": t_interp * b}


def _loglog_at(t: np.ndarray, u: np.ndarray, t_ref: int) -> float:
    """u at t_ref by log-log interpolation between the two recorded
    checkpoints around it (exact when t_ref is a checkpoint)."""
    i = int(np.searchsorted(t, t_ref))
    if i < len(t) and int(t[i]) == int(t_ref):
        return float(u[i])
    lo, hi = i - 1, i
    w = (math.log(t_ref) - math.log(t[lo])) / (math.log(t[hi]) - math.log(t[lo]))
    return float(math.exp((1.0 - w) * math.log(u[lo]) + w * math.log(u[hi])))


def _decimate(n: int, keep: int = 300) -> np.ndarray:
    if n <= keep:
        return np.arange(n)
    return np.unique(np.round(np.linspace(0, n - 1, keep)).astype(int))


def _run_worst_case(cfg: dict) -> dict:
    t0 = time.time()
    pool, receipts = build_covtype_hinge_pool(standardize=cfg["standardize"])
    b, t_max = int(cfg["b"]), int(cfg["T"])
    t_src = int(round(SOURCE["wc_lookups_b256"] / b))
    cross, vals = worst_case_sub(pool.G, b, t_max, marks=(t_src, t_max))
    measurements = {
        "standardize": cfg["standardize"], "G": pool.G, "M": pool.M,
        "t_first": cross,
        "lookups_first": (None if cross is None else cross * b),
        "t_source": t_src,
        "bound_at_source_time": vals.get(t_src),
        "bound_at_t_max": vals.get(t_max),
        "xstar_receipts": receipts,
    }
    return jsonable({
        "cell_id": cell_id(cfg), "config": dict(cfg),
        "measurements": measurements, "trajectory": [],
        "wall_s": time.time() - t0, "exit_status": "ok",
    })


def run_cell(cfg: dict) -> dict:
    """One cell -> one row."""
    if cfg["task"] == "worst_case":
        return _run_worst_case(cfg)
    t0 = time.time()
    pool, receipts = build_covtype_hinge_pool(standardize=cfg["standardize"])
    b, T = int(cfg["b"]), int(cfg["T"])
    run = run_ledger(
        LedgerFreeView(pool), T=T, b=b, alpha=ALPHA, schedule=sched_lsb(MU),
        mu=MU, seed=int(cfg["seed"]), sub_side=True, R0=R0_PROTOCOL,
        n_ckpt=int(cfg["n_ckpt"]),
    )
    t = run.t
    # Instrument check: the data-free recursion against the engine's own
    # recorded worst-case values, at every recorded checkpoint.
    _, rec = worst_case_sub(pool.G, b, T, marks=[int(v) for v in t])
    rec_arr = np.array([rec[int(v)] for v in t])
    wc_rel_err = float(np.max(np.abs(rec_arr - run.Uwc_sub) / run.Uwc_sub))

    wc, eb, tr = float(run.Uwc_sub[-1]), float(run.Ueb_sub[-1]), float(run.f_gap_avg[-1])
    at_ref = None
    if cfg["task"] == "crossing" and T >= T_CROSS_SHORT:
        at_ref = {"t": T_CROSS_SHORT,
                  "Uh_sub": _loglog_at(t, run.Uh_sub, T_CROSS_SHORT),
                  "Ueb_sub": _loglog_at(t, run.Ueb_sub, T_CROSS_SHORT),
                  "f_gap_avg": _loglog_at(t, run.f_gap_avg, T_CROSS_SHORT)}
    measurements = {
        "standardize": cfg["standardize"], "G": pool.G, "M": pool.M,
        "lookups": T * b,
        "cross_eb": first_crossing(t, run.Ueb_sub, b),
        "cross_h": first_crossing(t, run.Uh_sub, b),
        "cross_wc": first_crossing(t, run.Uwc_sub, b),
        "rho_end": math.log(wc / eb) / math.log(wc / tr),
        "at_ref": at_ref,
        "final": {
            "Uwc_sub": wc, "Ueb_sub": eb, "Uh_sub": float(run.Uh_sub[-1]),
            "f_gap_avg": tr,
            "Uwc": float(run.Uwc[-1]), "Ueb": float(run.Ueb[-1]),
            "Uh": float(run.Uh[-1]), "Z": float(run.Z_next[-1]),
        },
        "coverage_sub_eb": float(np.mean(run.f_gap_avg <= run.Ueb_sub)),
        "coverage_sub_h": float(np.mean(run.f_gap_avg <= run.Uh_sub)),
        "coverage_dist_eb": float(np.mean(run.Z_next <= run.Ueb)),
        "wc_recursion_max_rel_err": wc_rel_err,
        "n_checkpoints": int(len(t)),
        "xstar_receipts": receipts,
    }
    keep = _decimate(len(t))
    trajectory = [
        {"t": int(t[i]), "Ueb_sub": float(run.Ueb_sub[i]),
         "Uh_sub": float(run.Uh_sub[i]), "Uwc_sub": float(run.Uwc_sub[i]),
         "f_gap_avg": float(run.f_gap_avg[i])}
        for i in keep
    ]
    return jsonable({
        "cell_id": cell_id(cfg), "config": dict(cfg),
        "measurements": measurements, "trajectory": trajectory,
        "wall_s": time.time() - t0, "exit_status": "ok",
    })


# --------------------------------------------------------------------------- #
# Pre-registered reading (local post-fetch, and best-effort in the fanout).   #
# --------------------------------------------------------------------------- #

def _med_range(vals: list[float]) -> dict | None:
    vals = [float(v) for v in vals if v is not None]
    if not vals:
        return None
    return {"median": float(np.median(vals)), "min": min(vals), "max": max(vals),
            "n": len(vals)}


def aggregate(rows: list[dict]) -> dict:
    """Per-mode summary and the pre-registered verdict for mode "dense"."""
    out: dict = {"source": SOURCE, "tolerances": {
        "crossing_rel": TOL_CROSSING_REL, "rho_abs": TOL_RHO_ABS}, "modes": {}}
    for mode in ("dense", "all"):
        rs = [r for r in rows if r["config"]["standardize"] == mode]
        if not rs:
            continue
        m: dict = {}
        wc = [r for r in rs if r["config"]["task"] == "worst_case"]
        if wc:
            w = wc[0]["measurements"]
            m["G"], m["M"] = w["G"], w["M"]
            m["wc_lookups_first"] = w["lookups_first"]
            m["wc_bound_at_source_time"] = w["bound_at_source_time"]
        cr = [r["measurements"] for r in rs
              if r["config"]["task"] == "crossing" and r["config"]["b"] == B_CROSS]
        if cr:
            m.setdefault("G", cr[0]["G"])
            m.setdefault("M", cr[0]["M"])
            # Each crossing is read only from runs whose horizon covers the
            # source's count plus the tolerance band.
            eb_runs = [c for c in cr
                       if c["lookups"] >= SOURCE["eb_lookups_b256"] * (1 + TOL_CROSSING_REL)]
            h_runs = [c for c in cr
                      if c["lookups"] >= SOURCE["h_lookups_b256"] * (1 + TOL_CROSSING_REL)]
            m["eb_lookups_interp"] = _med_range(
                [c["cross_eb"]["lookups_interp"] if c["cross_eb"] else None
                 for c in eb_runs])
            m["h_lookups_interp"] = _med_range(
                [c["cross_h"]["lookups_interp"] if c["cross_h"] else None
                 for c in h_runs])
            m["n_eb_runs"], m["n_h_runs"] = len(eb_runs), len(h_runs)
            m["eb_not_reached"] = sum(c["cross_eb"] is None for c in eb_runs)
            m["h_not_reached"] = sum(c["cross_h"] is None for c in h_runs)
            refs = [c["at_ref"]["Uh_sub"] for c in cr if c.get("at_ref")]
            if len(refs) >= 2:
                m["h_seed_spread_at_ref"] = {
                    "t": T_CROSS_SHORT, "n": len(refs),
                    "min": min(refs), "max": max(refs),
                    "rel_spread": max(refs) / min(refs) - 1.0}
            wc_l = m.get("wc_lookups_first")
            if wc_l:
                m["ratios"] = {
                    "wc_over_eb": (wc_l / m["eb_lookups_interp"]["median"]
                                   if m["eb_lookups_interp"] else None),
                    "wc_over_h": (wc_l / m["h_lookups_interp"]["median"]
                                  if m["h_lookups_interp"] else None),
                    "source": SOURCE_RATIOS}
        m["rho_at_1e7"] = {}
        for b, T in SHARE_ARMS.items():
            # the registered reading uses the registered seeds only
            sh = [r["measurements"]["rho_end"] for r in rs
                  if r["config"]["task"] == "share" and r["config"]["b"] == b
                  and r["config"]["T"] == T and r["config"]["seed"] in SEEDS]
            if sh:
                m["rho_at_1e7"][str(b)] = _med_range(sh)
        sg = [r["measurements"] for r in rs if r["config"]["task"] != "worst_case"]
        if sg:
            m["min_coverage_sub_eb"] = min(c["coverage_sub_eb"] for c in sg)
            m["max_wc_recursion_rel_err"] = max(c["wc_recursion_max_rel_err"] for c in sg)
        out["modes"][mode] = m

    d = out["modes"].get("dense")
    if d:
        v: dict = {}
        if d.get("wc_lookups_first") is not None:
            v["worst_case_rounds_to_1.6e9"] = bool(1.55e9 <= d["wc_lookups_first"] < 1.65e9)
        # A run that covers the band and never crosses is a miss.
        if d.get("eb_lookups_interp"):
            v["eb_within_tol"] = bool(abs(
                d["eb_lookups_interp"]["median"] / SOURCE["eb_lookups_b256"] - 1.0)
                <= TOL_CROSSING_REL)
        elif d.get("n_eb_runs"):
            v["eb_within_tol"] = False
        if d.get("h_lookups_interp"):
            v["h_within_tol"] = bool(abs(
                d["h_lookups_interp"]["median"] / SOURCE["h_lookups_b256"] - 1.0)
                <= TOL_CROSSING_REL)
        elif d.get("n_h_runs"):
            v["h_within_tol"] = False
        # The sub-Gaussian reading rests on one seed; it stands only if the
        # seeds agree at the common horizon.
        if d.get("n_h_runs", 0) < len(SEEDS) and d.get("h_seed_spread_at_ref"):
            v["h_single_seed_supported"] = bool(
                d["h_seed_spread_at_ref"]["n"] == len(SEEDS)
                and d["h_seed_spread_at_ref"]["rel_spread"] <= TOL_H_SEED_SPREAD)
        for b, src in SOURCE["rho_at_1e7"].items():
            got = d["rho_at_1e7"].get(str(b))
            if got:
                v[f"rho_b{b}_within_tol"] = bool(abs(got["median"] - src) <= TOL_RHO_ABS)
        out["verdict_dense"] = v
        out["control_passes"] = bool(v) and all(v.values()) and len(v) == 7
    fu = _followup(rows)
    if fu:
        out["followup_seed_spread"] = fu
    return out


def _followup(rows: list[dict]) -> dict | None:
    """The follow-up reading: where the source's shares sit in the
    seed-to-seed spread measured on the dense b = 32 arm."""
    dense = [r for r in rows if r["config"]["standardize"] == "dense"
             and r["config"]["task"] == "share"]
    arm = {b: [r for r in dense if r["config"]["b"] == b
               and r["config"]["T"] == SHARE_ARMS[b]] for b in SHARE_ARMS}
    ext = [r for r in arm[B_EXT] if r["config"]["seed"] in SEEDS_EXT]
    if not ext:
        return None
    out: dict = {"n_followup_seeds": len(ext), "n_expected": len(SEEDS_EXT)}

    def fin(r, k):
        return r["measurements"]["final"][k]

    # (1) direct: the source's b = 32 share against every dense b = 32 seed
    rho32 = sorted(r["measurements"]["rho_end"] for r in arm[B_EXT])
    src = SOURCE["rho_at_1e7"][B_EXT]
    n = len(rho32)
    out["b32_direct"] = {
        "n_seeds": n, "min": rho32[0], "max": rho32[-1],
        "median": float(np.median(rho32)),
        "q05": float(np.quantile(rho32, 0.05)), "q95": float(np.quantile(rho32, 0.95)),
        "source": src, "seeds_at_or_above_source": int(sum(x >= src for x in rho32)),
        "source_within_range": bool(rho32[0] <= src <= rho32[-1]),
        "false_alarm_rate_if_same_protocol": 2.0 / (n + 1),
    }
    # (2) the certificates barely depend on the seed: their relative spread
    spread = {}
    for b, rs in arm.items():
        if len(rs) >= 2:
            spread[str(b)] = {k: float(max(fin(r, k) for r in rs) / min(fin(r, k) for r in rs) - 1.0)
                              for k in ("Ueb_sub", "Uwc_sub")}
    out["certificate_rel_spread_across_seeds"] = spread
    # (3) the realized error at the end of the budget is the seed's, whatever
    # the batch size: compare it across arms on the registered seeds
    common = {}
    for s in SEEDS:
        vals = {b: fin(r, "f_gap_avg") for b, rs in arm.items() for r in rs
                if r["config"]["seed"] == s}
        if len(vals) >= 2:
            common[str(s)] = {str(b): v for b, v in vals.items()}
    out["realized_error_by_seed_and_batch"] = common
    # (4) derived: the share each b = 32 seed's realized error would give at
    # b = 1 and b = 1024 with that arm's own certificates (their median over
    # the registered seeds), and the realized error the source's share
    # implies under them
    tau = sorted(fin(r, "f_gap_avg") for r in arm[B_EXT])
    out["realized_error_b32"] = {"n": len(tau), "min": tau[0], "max": tau[-1],
                                 "median": float(np.median(tau))}
    derived = {}
    for b, rs in arm.items():
        reg = [r for r in rs if r["config"]["seed"] in SEEDS]
        if not reg:
            continue
        wc = float(np.median([fin(r, "Uwc_sub") for r in reg]))
        eb = float(np.median([fin(r, "Ueb_sub") for r in reg]))
        num = math.log(wc / eb)
        rr = sorted(num / math.log(wc / t) for t in tau)
        s_b = SOURCE["rho_at_1e7"][b]
        tau_src = wc * math.exp(-num / s_b)
        derived[str(b)] = {
            "Uwc_sub": wc, "Ueb_sub": eb, "min": rr[0], "max": rr[-1],
            "median": float(np.median(rr)), "source": s_b,
            "source_within_range": bool(rr[0] <= s_b <= rr[-1]),
            "seeds_at_or_above_source": int(sum(x >= s_b for x in rr)),
            "realized_error_implied_by_source": tau_src,
            "seeds_with_realized_error_at_or_above_implied": int(sum(t >= tau_src for t in tau)),
        }
    out["derived_from_b32_realized_error"] = derived
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--list-cells", action="store_true")
    ap.add_argument("--mode", default="full")
    ap.add_argument("--aggregate", metavar="PER_CELL_JSONL")
    args = ap.parse_args()
    if args.list_cells:
        for c in build_grid(args.mode):
            print(cell_id(c), json.dumps(c))
        return
    if args.aggregate:
        rows = [json.loads(line) for line in Path(args.aggregate).read_text().splitlines()
                if line.strip()]
        print(json.dumps(aggregate(rows), indent=1, default=float))
        return
    msg = (
        "This experiment runs on a cloud batch runner; use --list-cells or --aggregate"
    )
    raise SystemExit(msg)


if __name__ == "__main__":
    main()
