"""schedule_sweep - Multi-seed certificate schedule sweep (upgrades certificate_schedules's single seed).

certificate_schedules compared six predictable stepsize schedules under the anytime-valid
EB distance certificate of arXiv:2608.25551 on one shared seed.  This sweep puts
seed distributions under two of its questions: (a) whether the certificate-greedy
rule lands in the classical c/(mu t) family, and (b) by how much its final
certificate and realized error differ from those of the classical schedules.  It
runs 20 seeds x 6 schedules x 2 substrates (the certificate_ledger engine's
ball-projected quadratic cond-50 and finite-pool ridge logistic; substrates FIXED
across seeds, the seed drives the gradient noise and minibatch draws),
T = 20,000 steps, b = 32, alpha = 0.01.

Outputs per (substrate, schedule): median and [2.5, 97.5] percentiles across
seeds of the final certified envelope and final true error; PAIRED per-seed
log-ratios of greedy against 1/(mu t) and against 2/(mu(t+1)) with sign
counts and percentile intervals; the fitted late-run decay-exponent
distribution for the adaptive schedules; coverage over all runs.

Pure numpy. CPU only, ~15-25 min. Writes schedule_sweep_results.json and the draft
figure schedule_sweep_sweep.{pdf,png} to reproduce/output/.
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
    OKABE_ITO, LogisticPool, QuadraticSub, run_ledger,
    sched_cert_greedy, sched_classic, sched_constant, sched_intrinsic,
    sched_lsb,
)

OUT_FIG_DIR = (Path(__file__).resolve().parent / "output").resolve()

MU, ALPHA, B, T, NSEEDS = 0.1, 0.01, 32, 20_000, 20

SCHEDULES = [
    ("1/(mu t)", lambda: sched_classic(MU)),
    ("2/(mu(t+1))", lambda: sched_lsb(MU)),
    ("const 0.03/mu", lambda: sched_constant(MU, 0.03)),
    ("const 0.1/mu", lambda: sched_constant(MU, 0.1)),
    ("intrinsic clock", lambda: sched_intrinsic(MU)),
    ("cert-greedy EB", lambda: sched_cert_greedy(MU)),
]


def late_slope(run) -> float:
    m = run.t >= 2000
    return float(np.polyfit(np.log(run.t[m]), np.log(run.eta[m]), 1)[0])


def main():
    t0 = time.time()
    quad = QuadraticSub(d=20, mu=MU, cond=50.0, noise_scale=1.0, seed=1,
                        radius=math.sqrt(2.0 / MU))
    logi = LogisticPool(n=2000, d=15, mu=MU, seed=3, radius=math.sqrt(2.0 / MU))
    results = {"experiment": "schedule_sweep", "mu": MU, "alpha": ALPHA, "b": B,
               "T": T, "n_seeds": NSEEDS, "runs": {}, "paired": {},
               "coverage_all_runs": None}
    cov_all = []
    per = {}
    for sname, subst in [("quad(cond=50)", quad), ("logistic(n=2000)", logi)]:
        for label, mk in SCHEDULES:
            key = f"{sname}|{label}"
            fin_U, fin_Z, slopes = [], [], []
            for seed in range(NSEEDS):
                run = run_ledger(subst, T=T, b=B, alpha=ALPHA, schedule=mk(),
                                 mu=MU, seed=7000 + seed, sub_side=False)
                fin_U.append(float(run.Ueb[-1]))
                fin_Z.append(float(run.Z_next[-1]))
                slopes.append(late_slope(run))
                cov_all.append(float(np.mean(run.Z_next <= run.Ueb)))
            per[key] = {"U": np.array(fin_U), "Z": np.array(fin_Z),
                        "slope": np.array(slopes)}
            def q(a):
                return [float(np.percentile(a, 2.5)), float(np.median(a)),
                                       float(np.percentile(a, 97.5))]
            results["runs"][key] = {
                "final_Ueb_q": q(per[key]["U"]),
                "final_Z_q": q(per[key]["Z"]),
                "slope_q": q(per[key]["slope"]),
            }
            print(f"[{key}] U med {np.median(fin_U):.3e}  Z med "
                  f"{np.median(fin_Z):.3e}  slope med {np.median(slopes):.3f}  "
                  f"({time.time()-t0:.0f}s)")

    # paired per-seed comparisons: greedy vs each classical, same seed
    for sname in ["quad(cond=50)", "logistic(n=2000)"]:
        g = per[f"{sname}|cert-greedy EB"]
        for ref in ["1/(mu t)", "2/(mu(t+1))"]:
            r = per[f"{sname}|{ref}"]
            for what in ["U", "Z"]:
                lr = np.log(g[what] / r[what])
                results["paired"][f"{sname}|greedy_vs_{ref}|{what}"] = {
                    "log_ratio_q": [float(np.percentile(lr, 2.5)),
                                    float(np.median(lr)),
                                    float(np.percentile(lr, 97.5))],
                    "frac_seeds_greedy_smaller": float(np.mean(lr < 0)),
                    "median_ratio": float(np.exp(np.median(lr))),
                }
    results["coverage_all_runs"] = {
        "min": float(np.min(cov_all)), "mean": float(np.mean(cov_all)),
        "n_runs": len(cov_all)}
    results["per_seed"] = {k: {w: [float(x) for x in v[w]]
                               for w in ("U", "Z", "slope")}
                           for k, v in per.items()}

    # figure: per-schedule seed distributions + paired ratios
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), constrained_layout=True)
    labels = [s[0] for s in SCHEDULES]
    for i, sname in enumerate(["quad(cond=50)", "logistic(n=2000)"]):
        for j, what, ylab in [(0, "U", "final $\\hat U^{\\rm dist,EB}$"),
                              (1, "Z", "final $Z_{T+1}$")]:
            ax = axes[i, j]
            data = [per[f"{sname}|{lb}"][what] for lb in labels]
            ax.boxplot(data, tick_labels=labels, whis=(2.5, 97.5))
            ax.set_yscale("log")
            ax.set_ylabel(f"{sname}\n{ylab}" if j == 0 else ylab)
            ax.tick_params(axis="x", rotation=30, labelsize=7)
        ax = axes[i, 2]
        for k, ref in enumerate(["1/(mu t)", "2/(mu(t+1))"]):
            for m, what in enumerate(["U", "Z"]):
                lr = np.log(per[f"{sname}|cert-greedy EB"][what]
                            / per[f"{sname}|{ref}"][what])
                pos = k * 2 + m + 1
                ax.boxplot([lr], positions=[pos], whis=(2.5, 97.5),
                           widths=0.6)
        ax.axhline(0.0, color=OKABE_ITO["grey"], lw=0.8)
        ax.set_xticks([1, 2, 3, 4],
                      ["vs $1/(\\mu t)$\ncert", "vs $1/(\\mu t)$\ntrue",
                       "vs $2/(\\mu(t{+}1))$\ncert", "vs $2/(\\mu(t{+}1))$\ntrue"],
                      fontsize=7)
        ax.set_ylabel("paired log-ratio (greedy / reference)")
    OUT_FIG_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT_FIG_DIR / f"schedule_sweep_sweep.{ext}", dpi=170)

    results["wall_s"] = time.time() - t0
    (OUT_FIG_DIR / "schedule_sweep_results.json").write_text(
        json.dumps(results, indent=1, default=float))
    print(f"total wall {results['wall_s']:.0f}s; coverage min "
          f"{results['coverage_all_runs']['min']:.4f} over "
          f"{results['coverage_all_runs']['n_runs']} runs")


if __name__ == "__main__":
    main()
