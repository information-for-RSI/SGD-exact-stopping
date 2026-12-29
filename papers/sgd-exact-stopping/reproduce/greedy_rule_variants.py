"""greedy_rule_variants - Which greedy rule the schedule benchmarks measure: the 40-point
grid evaluation against a four-candidate evaluation built on the paper's
proposition on greedy stationarity, and against a floor-extended grid.

Every schedule benchmark of this paper (certificate_schedules, schedule_sweep, covertype_schedule_benchmark, greedy_classic_power) runs the
certificate-greedy rule as the engine's ``sched_cert_greedy``: the predicted
next empirical-Bernstein envelope F(eta) is evaluated on a 40-point
logarithmic grid spanning cap*1e-4 .. cap (cap = 0.499/mu) and the grid
argmin is taken.  By that proposition, once the certificate's
clock and range exceed one, every per-step minimizer of the same F is a
stationary point inside a piece, the branch point, a stitching endpoint, or
the cap.  The four-candidate rule takes the best of four stepsizes: the
result of four fixed-point iterations of the stationarity condition on each
of the two branches, the branch point and the cap.  It omits the stitching
endpoints, so it can miss the exact minimizer; in the paper it is called
the finer evaluation.  The S2 receipt of
sgd_certificate_strengthenings_receipts.py (stored in
results/strengthening_receipts.json) checked it against a golden-section
minimizer at recorded states of one golden-section run per substrate
(seed 42); that run's final certificate was 2.98x the grid rule's on the
quadratic and 0.976x on the logistic pool.  The receipts never ran the
four-candidate rule as a schedule.  A second fact about the grid: at
T = 20,000 and mu = 0.1 its lowest point cap*1e-4 equals 0.998/(mu T), and
the grid rule reaches it before the horizon.  In the fresh-seed runs of
greedy_classic_power it first does so at median checkpoint 17,797 on the
quadratic, and 14,093 on the logistic pool and on forest cover with the
dense columns standardized.

This experiment runs, on the seeds whose grid-rule and 1/(mu t) rows are
already persisted (schedule_sweep: 7000..7019 on the quadratic and logistic pool at
b=32; covertype_schedule_benchmark: 7100..7119 on forest cover at b=256; T=20,000 throughout):

  * ``cert-greedy-exact``: the four-candidate rule (despite its label, it
    can miss the exact minimizer), ported verbatim from
    sgd_certificate_strengthenings_receipts.py (``closed_form_eta``);
  * ``cert-greedy-grid60``: the engine's own grid rule with its grid
    extended 20 points below the floor at the same ratio (the original 40
    points are kept as the top of the new grid, so a run is identical to the
    grid rule until the extended grid first chooses below the old floor);

and, in the smokes only, the golden-section continuous rule of the same
receipts (``cert-greedy-golden``) as the positive control that reproduces
S2's stored myopia ratios.  Pairing with the persisted rows is valid: one rng
per seed, consumed only by fixed-shape minibatch draws.

Every run is the unchanged certificate_ledger ``run_ledger``;
the grid60 variant calls the engine's own ``sched_cert_greedy`` with a
pre-seeded grid; the two ported rules are copied line for line from the
receipts file whose S2 check validated them.  Forest-cover runs use the
ledger-free view of greedy_classic_power.  Its positive control, with every
column standardized, reproduced covertype_schedule_benchmark seed 7100's
final realized error and certificate to within a relative 6e-15.

Cells RETURN lists of rows; a cloud batch runner
is the single persist_per_cell writer.  No science at import.
"""

from __future__ import annotations

import argparse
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
    eb_B_ratio,
    jsonable,
    late_slope,
    make_logistic_pool,
    make_quadratic,
    run_ledger,
    sched_cert_greedy,
)
from greedy_classic_power import LedgerFreeView  # noqa: E402

EID = "greedy_rule_variants"
PAPER_ID = "certificate_slack"
T_FULL = 20_000
SYN_B = 32
COV_B = 256
SYN_SEEDS = tuple(range(7000, 7020))  # schedule_sweep's seeds (grid + 1/(mu t) rows persisted)
COV_SEEDS = tuple(range(7100, 7120))  # covertype_schedule_benchmark's seeds (grid + 1/(mu t) rows persisted)
SYN_BLOCK = 5
S2_SEED = 42  # seed of the S2 receipt of sgd_certificate_strengthenings_receipts.py (smoke positive control)
CAP_FRAC = 0.499


# --------------------------------------------------------------------------- #
# The four-candidate rule and the golden-section control,                      #
# copied line for line from sgd_certificate_strengthenings_receipts.py.        #
# --------------------------------------------------------------------------- #

def golden_min(f, lo: float, hi: float, iters: int = 60) -> float:
    invphi = (math.sqrt(5.0) - 1.0) / 2.0
    a, b_ = lo, hi
    c = b_ - invphi * (b_ - a)
    d = a + invphi * (b_ - a)
    fc, fd = f(c), f(d)
    for _ in range(iters):
        if fc < fd:
            b_, d, fd = d, c, fc
            c = b_ - invphi * (b_ - a)
            fc = f(c)
        else:
            a, c, fc = c, d, fd
            d = a + invphi * (b_ - a)
            fd = f(d)
    return 0.5 * (a + b_)


def sched_cert_greedy_cont(mu, cap_frac=CAP_FRAC):
    """Continuous certificate-greedy (golden-section over the same predictor)."""
    def f(t, st):
        cap = cap_frac / mu
        g2 = st.get("g2_hat")
        if g2 is None:
            return cap
        lam_hat = st.get("lam_hat", g2)
        alpha, b, R = st["alpha"], st["b"], st["R_eb"]
        Ng, Web, Bw, log2A, I0w, G = (st["Ng_eb"], st["Web"], st["Bw_eb"],
                                      st["log2A"], st["I0w_eb"], st["G"])

        def U_of(eta):
            a = 1.0 - 2.0 * mu * eta
            l2A = log2A - math.log2(a)
            Ng2 = a * Ng + eta * eta * g2
            Web2 = a * a * Web + 4.0 * b * eta * eta * lam_hat * R
            Bw2 = max(a * Bw, 2.0 * G * eta * math.sqrt(max(R, 0.0)))
            return a * I0w + Ng2 + eb_B_ratio(Web2, Bw2, l2A, b, alpha)
        return golden_min(U_of, cap * 1e-5, cap)
    return f


def closed_form_eta(st, mu: float) -> float:
    """The greedy stepsize from four candidates: on each branch, the result
    of four fixed-point iterations of the stationarity condition of
    the paper's proposition, clipped to that branch's side of the
    branch point; the branch point; and the cap.  Returns the candidate with
    the smallest exact predictor value.  The proposition's stitching
    endpoints are not candidates."""
    g2, lam_hat = st["g2_hat"], st["lam_hat"]
    alpha, b, R = st["alpha"], st["b"], st["R_eb"]
    Ng, Web, log2A, I0w, G = (st["Ng_eb"], st["Web"], st["log2A"],
                              st["I0w_eb"], st["G"])
    Bw = st["Bw_eb"]
    cap = 0.499 / mu
    sqR = math.sqrt(max(R, 0.0))

    def predictor(eta):
        a = 1.0 - 2.0 * mu * eta
        l2A = log2A - math.log2(a)
        Ng2 = a * Ng + eta * eta * g2
        Web2 = a * a * Web + 4.0 * b * eta * eta * lam_hat * R
        Bw2 = max(a * Bw, 2.0 * G * eta * sqR)
        return a * I0w + Ng2 + eb_B_ratio(Web2, Bw2, l2A, b, alpha)

    def foc(branch: str, eta0: float) -> float:
        eta = eta0
        for _ in range(4):
            a = max(1.0 - 2.0 * mu * eta, 1e-9)
            S = a * a * Web + 4.0 * b * eta * eta * lam_hat * R
            l2A_next = log2A - math.log2(a)
            log2V = (math.log2(S) + 2.0 * l2A_next) if S > 0 else 0.0
            k = max(0, math.ceil(log2V))
            Bw2 = max(a * Bw, 2.0 * G * eta * sqR)
            log2B = (math.log2(Bw2) + l2A_next) if Bw2 > 0 else 0.0
            ell = max(0, math.ceil(log2B))
            gam = (math.log(1.0 / alpha) + math.log((k + 1) * (k + 2))
                   + math.log((ell + 1) * (ell + 2)))
            sqG_over_sqS = math.sqrt(gam) / max(math.sqrt(S), 1e-300)
            num = mu * ((I0w + Ng) + 2.0 * a * Web * sqG_over_sqS / b)
            if branch == "active":
                num -= 2.0 * G * sqR * gam / b
            else:
                num += 2.0 * mu * Bw * gam / b
            den = g2 + 4.0 * lam_hat * R * sqG_over_sqS
            eta = min(cap, max(1e-12, num / den))
        return eta

    # branch point: 2 G eta sqrt(R) = (1 - 2 mu eta) Bw
    eta_br = (Bw / (2.0 * G * sqR + 2.0 * mu * Bw)
              if (G * sqR + mu * Bw) > 0 else cap)
    eta_br = min(cap, max(1e-12, eta_br))
    cands = []
    ef = foc("frozen", min(eta_br, cap) * 0.5)
    cands.append(min(ef, eta_br))
    ea = foc("active", min(cap, max(eta_br, 1e-12) * 2.0))
    cands.append(min(cap, max(ea, eta_br)))
    cands.extend([eta_br, cap])
    vals = [predictor(e) for e in cands]
    return cands[int(np.argmin(vals))]


def sched_cert_greedy_exact(mu, cap_frac=CAP_FRAC):
    """The four-candidate rule as a running schedule (predictable: reads only
    the engine's F_{t-1} state)."""
    def f(t, st):
        if st.get("g2_hat") is None:
            return cap_frac / mu
        return closed_form_eta(st, mu)
    return f


def extended_grid(mu, n_base=40, n_extra=20, cap_frac=CAP_FRAC) -> np.ndarray:
    """The engine's 40-point grid with n_extra points prepended below its
    floor at the same ratio; the original 40 points are kept verbatim."""
    cap = cap_frac / mu
    base = np.geomspace(cap * 1e-4, cap, n_base)
    r = base[1] / base[0]
    below = base[0] * r ** (-np.arange(n_extra, 0, -1, dtype=float))
    return np.concatenate([below, base])


def sched_cert_greedy_grid60(mu):
    """The engine's own grid rule, run on the floor-extended grid."""
    base_f = sched_cert_greedy(mu)
    grid = extended_grid(mu)

    def f(t, st):
        if "greedy_grid" not in st:
            st["greedy_grid"] = grid
        return base_f(t, st)
    return f


SCHEDULES: dict[str, object] = {
    "cert-greedy-exact": lambda: sched_cert_greedy_exact(MU),
    "cert-greedy-grid60": lambda: sched_cert_greedy_grid60(MU),
    "cert-greedy-golden": lambda: sched_cert_greedy_cont(MU),
    "cert-greedy-eb": lambda: sched_cert_greedy(MU),  # the benchmarked grid rule
}
OLD_FLOOR = (CAP_FRAC / MU) * 1e-4


# --------------------------------------------------------------------------- #
# Grid.                                                                       #
# --------------------------------------------------------------------------- #

def _blocks(seeds, size):
    return [list(seeds[i:i + size]) for i in range(0, len(seeds), size)]


def build_grid(mode: str = "full") -> list[dict]:
    if mode == "full":
        cells: list[dict] = []
        for sub in ("quad", "logistic"):
            for s in ("cert-greedy-exact", "cert-greedy-grid60"):
                for blk in _blocks(SYN_SEEDS, SYN_BLOCK):
                    cells.append({"substrate": sub, "schedule": s, "seeds": blk,
                                  "T": T_FULL, "b": SYN_B})
        for s in ("cert-greedy-exact", "cert-greedy-grid60"):
            for seed in COV_SEEDS:
                cells.append({"substrate": "covtype", "schedule": s, "seeds": [seed],
                              "T": T_FULL, "b": COV_B})
        return cells
    if mode == "smoke_2pt_small":
        return [{"substrate": "covtype", "schedule": s, "seeds": [COV_SEEDS[0]],
                 "T": 4_000, "b": COV_B}
                for s in ("cert-greedy-exact", "cert-greedy-grid60")]
    if mode == "smoke_2pt_large":
        return [{"substrate": "covtype", "schedule": s, "seeds": [COV_SEEDS[0]],
                 "T": T_FULL, "b": COV_B}
                for s in ("cert-greedy-exact", "cert-greedy-grid60")] + [
            {"substrate": sub, "schedule": s, "seeds": [S2_SEED], "T": T_FULL, "b": SYN_B}
            for sub in ("quad", "logistic")
            for s in ("cert-greedy-eb", "cert-greedy-golden", "cert-greedy-exact")]
    if mode == "smoke_stepcheck":
        # Diagnostic: locate, at step resolution, where the floor-extended
        # grid first departs from the grid rule.
        return [{"substrate": sub, "schedule": s, "seeds": [seed], "T": T_FULL,
                 "b": b, "log_steps": True}
                for sub, seed, b in (("logistic", 7000, SYN_B), ("covtype", 7102, COV_B))
                for s in ("cert-greedy-eb", "cert-greedy-grid60")]
    msg = f"unknown mode {mode!r}"
    raise ValueError(msg)


def cell_label(cfg: dict) -> str:
    seeds = cfg["seeds"]
    span = f"{seeds[0]}" if len(seeds) == 1 else f"{seeds[0]}-{seeds[-1]}"
    return f"{cfg['substrate']}_b{cfg['b']}_T{cfg['T']}_{cfg['schedule']}_seeds{span}"


def row_cell_id(substrate, schedule, seed, T, b) -> str:
    return f"{substrate}_b{b}_T{T}_{schedule}_seed{seed}"


# --------------------------------------------------------------------------- #
# Cells.                                                                      #
# --------------------------------------------------------------------------- #

def _substrate(name: str):
    if name == "quad":
        return make_quadratic(), None, True, None
    if name == "logistic":
        return make_logistic_pool(), None, True, None
    if name == "covtype":
        pool, receipts = build_covtype_hinge_pool()
        return LedgerFreeView(pool), R0_PROTOCOL, False, receipts
    msg = f"unknown substrate {name!r}"
    raise ValueError(msg)


def _one_row(sub, cfg, seed, R0, ledger_on, receipts) -> dict:
    t0 = time.time()
    sched = SCHEDULES[cfg["schedule"]]()
    step_log: list[float] = []
    if cfg.get("log_steps"):
        # Diagnostic (smoke_stepcheck): record the schedule's choice at every
        # step so a divergence between two rules can be located exactly.
        base_sched = sched

        def sched(t, st, _b=base_sched):  # noqa: E306
            eta = _b(t, st)
            step_log.append(float(eta))
            return eta
    run = run_ledger(sub, T=int(cfg["T"]), b=int(cfg["b"]), alpha=ALPHA,
                     schedule=sched, mu=MU, seed=int(seed),
                     sub_side=False, R0=R0)
    below = np.nonzero(run.eta < OLD_FLOOR * (1 - 1e-12))[0]
    measurements = {
        "final_Z": float(run.Z_next[-1]),
        "final_Ueb": float(run.Ueb[-1]),
        "final_Uh": float(run.Uh[-1]),
        "coverage_dist": float(np.mean(run.Z_next <= run.Ueb)),
        "late_slope_eta": late_slope(run.t, run.eta),
        "mu_T_eta_T": float(MU * run.t[-1] * run.eta[-1]),
        "first_ckpt_t_below_old_floor": (int(run.t[below[0]]) if below.size else None),
        "ledger_on": ledger_on,
        "ident_max_relerr": (float(run.ident_max_relerr) if ledger_on else None),
    }
    if receipts is not None:
        measurements["xstar_receipts"] = receipts
    if step_log:
        measurements["eta_steps"] = step_log
    trajectory = [{"t": int(run.t[i]), "Ueb": float(run.Ueb[i]),
                   "Z": float(run.Z_next[i]), "eta": float(run.eta[i])}
                  for i in range(len(run.t))]
    config = {"substrate": cfg["substrate"], "schedule": cfg["schedule"],
              "seed": int(seed), "T": int(cfg["T"]), "b": int(cfg["b"]),
              "R0": R0, "ledger_on": ledger_on}
    return jsonable({
        "cell_id": row_cell_id(cfg["substrate"], cfg["schedule"], int(seed),
                               int(cfg["T"]), int(cfg["b"])),
        "config": config, "measurements": measurements, "trajectory": trajectory,
        "wall_s": time.time() - t0, "exit_status": "ok",
    })


def run_cell(cfg: dict) -> list[dict]:
    sub, R0, ledger_on, receipts = _substrate(cfg["substrate"])
    return [_one_row(sub, cfg, seed, R0, ledger_on, receipts) for seed in cfg["seeds"]]


# --------------------------------------------------------------------------- #
# Best-effort in-fanout summary (the pre-registered analysis runs locally     #
# against the persisted schedule_sweep / covertype_schedule_benchmark rows).                                #
# --------------------------------------------------------------------------- #

def aggregate(rows: list[dict]) -> dict:
    out: dict = {"arms": {}}
    per: dict = {}
    for r in rows:
        c = r["config"]
        per.setdefault((c["substrate"], c["schedule"]), []).append(r["measurements"])
    for (sub, s), ms in sorted(per.items()):
        out["arms"][f"{sub}|{s}"] = {
            "n": len(ms),
            "median_final_Ueb": float(np.median([m["final_Ueb"] for m in ms])),
            "median_final_Z": float(np.median([m["final_Z"] for m in ms])),
            "slope_min_max": [float(np.min([m["late_slope_eta"] for m in ms])),
                              float(np.max([m["late_slope_eta"] for m in ms]))],
            "n_below_old_floor": int(sum(m["first_ckpt_t_below_old_floor"] is not None for m in ms)),
        }
    covs = [r["measurements"]["coverage_dist"] for r in rows]
    out["coverage_all_runs"] = {"min": float(np.min(covs)), "n_runs": len(covs)}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--list-cells", action="store_true")
    ap.add_argument("--mode", default="full")
    args = ap.parse_args()
    if args.list_cells:
        grid = build_grid(args.mode)
        for cfg in grid:
            print(cell_label(cfg))
        print(f"# {len(grid)} cells, {sum(len(c['seeds']) for c in grid)} runs")
        return
    ap.error("no local full-run path: the cells ran on a cloud batch runner that is not in this repository; use --list-cells")


if __name__ == "__main__":
    main()
