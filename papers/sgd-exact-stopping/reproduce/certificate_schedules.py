"""certificate_schedules - Certificate-driven learning-rate schedules under the exact ledger.

The anchor (arXiv:2608.25551) proves its distance confidence sequence for
ANY predictable stepsize sequence with 0 < eta_t < 1/(2 mu) for t >= t0
(their Theorem 2.3; the empirical-Bernstein form used here is the minibatch
analogue of their Theorem 3.5), which turns the certificate into a schedule-comparison
functional: for each schedule, the first time the observable envelope
crosses a tolerance is a fully certified time-to-accuracy.  This experiment
runs six predictable schedules through the same engine and asks three
questions the certificate makes precise:

  (1) How do certified times-to-epsilon rank across schedules, and how does
      that ranking compare with the oracle (true Z_t) ranking?
  (2) The certificate-greedy schedule -- eta_t chosen each step to minimize
      the predicted next EB envelope, a legal predictable choice -- what
      shape does it discover?  (The paper's proposition on the greedy rule characterizes
      the minimizer.  Along one 20,000-step benchmark run on each synthetic
      problem, the minimizer is almost always the branch point, the largest
      step whose range increment stays within the held range maximum.  On
      those two runs that point decays like 1/t, so the rule lands in the
      classical c/t family through its range term.)
  (3) Which named slack does each schedule pay?  On the stored run the
      envelope substitution carries more than 80% of every
      schedule's final EB gap.  The two constant stepsizes reach their
      smallest recorded certificate within 200 steps and end 2.7 to 5 times
      above it.

Schedules: 1/(mu t); 2/(mu (t+1)); constant 0.03/mu; constant 0.1/mu;
intrinsic-clock eta ~ cap/sqrt(1 + sum ||g||^2) (the square-root stepsize
of global AdaGrad); certificate-greedy EB.

Substrates: ball-projected anisotropic quadratic (cond 50) and finite-pool
ridge logistic, b = 32, T = 20,000 steps each.  All runs share the engine of
certificate_ledger (ratio-form recursions, so the constant arms
cannot overflow).

Pure numpy. CPU only, ~2-4 min. Writes certificate_schedules_results.json and draft
figures certificate-schedules.{pdf,png} and certificate-eta-shapes.{pdf,png} to
reproduce/output/. The paper's figures in figures/ come from the notebooks, and
this script leaves them as they are.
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

MU, ALPHA, B, T = 0.1, 0.01, 32, 20_000

SCHEDULES = [
    ("1/(mu t)", sched_classic(MU), OKABE_ITO["blue"], "-"),
    ("2/(mu(t+1))", sched_lsb(MU), OKABE_ITO["orange"], "-"),
    ("const 0.03/mu", sched_constant(MU, 0.03), OKABE_ITO["bluishgreen"], "--"),
    ("const 0.1/mu", sched_constant(MU, 0.1), OKABE_ITO["bluishgreen"], ":"),
    ("intrinsic clock", sched_intrinsic(MU), OKABE_ITO["reddishpurple"], "-"),
    ("cert-greedy EB", sched_cert_greedy(MU), OKABE_ITO["vermillion"], "-"),
]

EB_KEYS = ["S_init", "S_curv", "S_proj", "S_obs_env_eb", "S_obs_dir_eb",
           "S_bnd_eb"]
EB_LABELS = ["initialization", "curvature", "projection", "substitution",
             "directional", "boundary"]
EB_COLORS = [OKABE_ITO["yellow"], OKABE_ITO["bluishgreen"],
             OKABE_ITO["reddishpurple"], OKABE_ITO["blue"],
             OKABE_ITO["skyblue"], OKABE_ITO["vermillion"]]


def certified_tau(run, eps_grid):
    taus = []
    for eps in eps_grid:
        hit = np.nonzero(run.Ueb <= eps)[0]
        taus.append(float(run.t[hit[0]]) if hit.size else float("nan"))
    return taus


def oracle_tau(run, eps_grid):
    taus = []
    for eps in eps_grid:
        hit = np.nonzero(run.Z_next <= eps)[0]
        taus.append(float(run.t[hit[0]]) if hit.size else float("nan"))
    return taus


def main():
    t_start = time.time()
    quad = QuadraticSub(d=20, mu=MU, cond=50.0, noise_scale=1.0, seed=1,
                        radius=math.sqrt(2.0 / MU))
    logi = LogisticPool(n=2000, d=15, mu=MU, seed=3, radius=math.sqrt(2.0 / MU))
    substrates = [("quad(cond=50)", quad), ("logistic(n=2000)", logi)]

    results = {"experiment": "certificate_schedules", "mu": MU, "alpha": ALPHA, "b": B,
               "T": T, "runs": {}}
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), constrained_layout=True)
    fig2, axes2 = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)

    for i, (sname, subst) in enumerate(substrates):
        eps_grid = np.geomspace(3e-4, 3.0, 24)
        runs = {}
        for label, sched, color, ls in SCHEDULES:
            run = run_ledger(subst, T=T, b=B, alpha=ALPHA, schedule=sched,
                             mu=MU, seed=42, sub_side=False)
            runs[label] = run
            key = f"{sname}|{label}"
            results["runs"][key] = {
                "ident_max_relerr": run.ident_max_relerr,
                "coverage_dist": float(np.mean(run.Z_next <= run.Ueb)),
                "final_Ueb": float(run.Ueb[-1]),
                "final_Z": float(run.Z_next[-1]),
                "certified_tau": dict(zip(
                    [f"{e:.2e}" for e in eps_grid],
                    certified_tau(run, eps_grid), strict=True)),
                "oracle_tau": dict(zip(
                    [f"{e:.2e}" for e in eps_grid],
                    oracle_tau(run, eps_grid), strict=True)),
                "final_shares_eb": {k: float(getattr(run, k)[-1])
                                    for k in EB_KEYS},
            }
            # panel 1: certified envelope + truth
            axes[i, 0].loglog(run.t, run.Ueb, color=color, ls=ls, label=label)
            axes[i, 0].loglog(run.t, run.Z_next, color=color, ls=ls, alpha=0.25)
            # panel 2: certified time-to-eps
            axes[i, 1].loglog(certified_tau(run, eps_grid), eps_grid,
                              color=color, ls=ls, label=label)
            axes[i, 1].loglog(oracle_tau(run, eps_grid), eps_grid,
                              color=color, ls=ls, alpha=0.25)
            # eta shapes: t * eta_t
            axes2[i].semilogx(run.t, run.t * run.eta * MU, color=color, ls=ls,
                              label=label)

        axes[i, 0].set_ylabel(f"{sname}\n$\\hat U^{{\\rm dist,EB}}$ "
                              "(solid) / $Z_{t+1}$ (faint)")
        axes[i, 0].set_xlabel("iteration $t$")
        axes[i, 1].set_xlabel("certified (solid) / oracle (faint) "
                              "time-to-$\\varepsilon$")
        axes[i, 1].set_ylabel("$\\varepsilon$")
        # panel 3: final EB shares per schedule (grouped bars)
        ax = axes[i, 2]
        labels = [s[0] for s in SCHEDULES]
        bottoms = np.zeros(len(labels))
        for k, klab, kcol in zip(EB_KEYS, EB_LABELS, EB_COLORS, strict=True):
            vals = []
            for label in labels:
                sh = results["runs"][f"{sname}|{label}"]["final_shares_eb"]
                tot = sum(max(v, 0.0) for v in sh.values())
                vals.append(max(sh[k], 0.0) / tot if tot > 0 else 0.0)
            ax.bar(range(len(labels)), vals, bottom=bottoms, color=kcol,
                   label=klab if i == 0 else None)
            bottoms += np.asarray(vals)
        ax.set_xticks(range(len(labels)), labels, rotation=30, ha="right",
                      fontsize=7)
        ax.set_ylabel("share of EB certificate$-$truth gap")
        axes2[i].set_xlabel("iteration $t$")
        axes2[i].set_ylabel("$\\mu\\, t\\, \\eta_t$")
        axes2[i].set_title(sname, fontsize=9)
        axes2[i].set_ylim(0, 12)

    axes[0, 0].legend(fontsize=6)
    axes[0, 2].legend(fontsize=6)
    axes2[0].legend(fontsize=6)
    axes2[0].axhline(1.0, color=OKABE_ITO["grey"], lw=0.7)
    axes2[1].axhline(2.0, color=OKABE_ITO["grey"], lw=0.7)
    OUT_FIG_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT_FIG_DIR / f"certificate-schedules.{ext}", dpi=170)
        fig2.savefig(OUT_FIG_DIR / f"certificate-eta-shapes.{ext}", dpi=170)

    results["wall_s"] = time.time() - t_start
    (OUT_FIG_DIR / "certificate_schedules_results.json").write_text(
        json.dumps(results, indent=1, default=float))
    for key, v in results["runs"].items():
        print(f"{key}: cov {v['coverage_dist']:.3f}  Ueb_final "
              f"{v['final_Ueb']:.3e}  Z_final {v['final_Z']:.3e}")
    print(f"wall {results['wall_s']:.0f}s")


if __name__ == "__main__":
    main()
