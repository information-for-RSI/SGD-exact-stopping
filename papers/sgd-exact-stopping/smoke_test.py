"""Reproducibility smoke: two short ledger runs, in a few seconds on one CPU.

Runs the certificate engine on the ridge-logistic pool at T = 3,000, b = 1, and checks three things:
the ledger closes at the float64 floor, the run recovers the stored final certificates, and the
substitution component (the certified envelope substituted into its own variance clock) is the largest
named component of the sub-Gaussian distance gap at the horizon.

Then replays the first 1,000 steps of the momentum runs on the synthetic problem at b = 64 for two seeds,
and checks that every identity of the momentum ledgers closes, that both certificates hold at every step,
and that the run recovers the stored truth and certificates at the recorded steps the two runs share.
"""

import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "reproduce"))

import momentum_certificates as momentum  # noqa: E402
from certificate_ledger import DIST_SHARE_KEYS_H, LogisticPool, run_ledger, sched_lsb  # noqa: E402

MU, ALPHA = 0.1, 0.01
TOLERANCE = 1e-9
MOMENTUM_TOLERANCE = 1e-6


def check_momentum() -> None:
    stored, meta = momentum.load(HERE / "results/momentum_p1_b64.json")
    name, b = momentum.ARMS["p1_b64"]
    problem = momentum.make_problem(name, b, 2, "covertype", False)
    run, _ = momentum.run_arm(problem, 1000, alpha=meta["alpha"], progress=False)
    worst = max(float(run[key].max()) for key in momentum.RESIDUALS)
    assert worst < 1e-10, f"momentum identity residual {worst:.3e}"
    assert run["cov_U"].all() and run["cov_ball"].all(), "a momentum certificate falls below the truth"
    _, here, there = np.intersect1d(run["t"], stored["t"], return_indices=True)
    assert len(here) >= 10, f"only {len(here)} shared steps"
    for key in ("A", "U", "bound_ball"):
        gap = float(np.abs(run[key][here] / stored[key][there][:, :, :2] - 1).max())
        assert gap < MOMENTUM_TOLERANCE, f"{key}: relative gap {gap:.3e} from the stored runs"
    print(f"momentum identity residual {worst:.2e}; {len(here)} recorded steps recovered")


def main():
    stored = json.loads((HERE / "results/certificate_ledger_summary.json").read_text())["cross_check"]
    pool = LogisticPool(n=2000, d=15, mu=MU, seed=3, radius=math.sqrt(2.0 / MU))
    run = run_ledger(pool, T=3000, b=1, alpha=ALPHA, schedule=sched_lsb(MU), mu=MU, seed=11, sub_side=True)

    assert run.ident_max_relerr < 1e-12, f"ledger residual {run.ident_max_relerr:.3e}"
    for name, value in (("final_Uh", run.Uh[-1]), ("final_Ueb", run.Ueb[-1]), ("final_Uh_sub", run.Uh_sub[-1])):
        gap = abs(float(value) - stored[name]) / stored[name]
        assert gap < TOLERANCE, f"{name}: {float(value)!r} against stored {stored[name]!r}"
    shares = {key: float(getattr(run, key)[-1]) for key in DIST_SHARE_KEYS_H}
    largest = max(shares, key=shares.get)
    assert largest == "S_obs_h", f"largest component is {largest}: {shares}"

    print(f"ledger residual {run.ident_max_relerr:.2e}; distance certificate {float(run.Uh[-1]):.6f}")
    check_momentum()
    print("smoke test passed")


if __name__ == "__main__":
    main()
