"""stationary_rule_misses: the steps where the stationary rule ends above the minimum of the envelope.

The stationary rule is the four-candidate rule of closed_form_eta in greedy_rule_variants.py (the
schedule cert-greedy-exact, which the paper calls the finer evaluation). On each side of the branch
point it solves the stationarity condition of the predicted envelope F(eta) by four fixed-point
iterations and clips the result to that side. It adds the branch point and the cap 0.499 / mu, and it
keeps the candidate with the smallest F. The stitching jump points are not candidates, so the rule can
end above the minimum of F.

This script follows the rule for 20,000 steps (seed 7000, b = 32) on each of two synthetic problems,
the ball-projected anisotropic quadratic and the finite-pool ridge-logistic problem. It compares F at
the rule's stepsize with two minima of F, and records a step when F there exceeds the minimum by more
than 1e-7 relative.

- The dense minimum: at every step where the engine has a running estimate of the squared gradient
  norm, F evaluated on 4,001 log-spaced points of [cap * 1e-9, cap]. A record is the list [t, dense
  minimizer, F at the dense minimizer, the rule's stepsize, F at the rule's stepsize, relative excess].
- The exact minimum, from exact_min of greedy_minimizer_scan.py: at every such step where also the
  variance clock and the range of the envelope exceed one, as in that script. A record is the list
  [t, exact minimizer, F at the exact minimizer, the rule's stepsize, F at the rule's stepsize,
  relative excess, kind of the exact minimizer].

The exact minimum lies at or below the dense one, so at a step examined for both, the excess over the
exact minimum is at least the excess over the dense minimum.

Run surface:
  python stationary_rule_misses.py [--substrate logistic|quad|both] [--out-dir DIR]

For each problem it writes stationary_rule_misses_<problem>.json, the dense records in the order of
the steps, and stationary_rule_exact_misses_<problem>.json: the problem, the number of steps examined
for the exact minimum, the number of records, the largest relative excess and the exact records.
<problem> is logistic or quadratic; the quadratic problem is called quad on the command line and in
the "substrate" field. The files go to reproduce/output/, or to the folder --out-dir names. By default
a rerun leaves untouched the stored files of those names in results/, which are read by
notebooks/reported_numbers.py. On another system some values can differ in the trailing digits. Each
problem takes about a minute on one CPU.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from certbench_shared import ALPHA, MU, run_ledger  # noqa: E402
from greedy_minimizer_scan import (  # noqa: E402
    BATCH,
    CAP,
    FILE_SUFFIX,
    OUT,
    SEED,
    SUBSTRATES,
    T_FULL,
    F_vec,
    exact_min,
    predictor,
)
from greedy_rule_variants import sched_cert_greedy_exact  # noqa: E402


def scan(name, T=T_FULL):
    """Follow the stationary rule for T steps on one problem; return its dense records and its exact summary."""
    sub = SUBSTRATES[name]()
    rule = sched_cert_greedy_exact(MU)
    dense = np.geomspace(CAP * 1e-9, CAP, 4001)
    misses = []
    exact = {"substrate": name, "n_examined": 0, "n_misses": 0, "max_rel_excess": 0.0, "misses": []}

    def watch(t, st):
        eta = rule(t, st)
        if st.get("g2_hat") is not None:
            F = F_vec(st, dense)
            i = int(np.argmin(F))
            f_eta = predictor(st, eta)
            if f_eta > F[i] * (1 + 1e-7):
                misses.append((t, float(dense[i]), float(F[i]), float(eta), float(f_eta),
                               float((f_eta - F[i]) / F[i])))
            # The exact minimum, at the steps where greedy_minimizer_scan.py computes it too.
            V0 = st["Web"] * 2.0 ** (2.0 * st["log2A"])
            B0 = st["Bw_eb"] * 2.0 ** st["log2A"]
            if V0 > 1.0 and B0 > 1.0:
                exact["n_examined"] += 1
                e_star, f_star, kind, _ = exact_min(st)
                g = (f_eta - f_star) / f_star
                if g > 1e-7:
                    exact["misses"].append((t, float(e_star), float(f_star), float(eta), float(f_eta), float(g), kind))
        return eta

    run_ledger(sub, T=T, b=BATCH, alpha=ALPHA, schedule=watch, mu=MU, seed=SEED, sub_side=False)
    exact["n_misses"] = len(exact["misses"])
    exact["max_rel_excess"] = max((m[5] for m in exact["misses"]), default=0.0)
    return misses, exact


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--substrate", choices=("logistic", "quad", "both"), default="both",
                    help="which problem to run (default: both)")
    ap.add_argument("--out-dir", type=Path, default=OUT,
                    help="where to write the JSON files (default: reproduce/output/)")
    a = ap.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    for name in ("logistic", "quad") if a.substrate == "both" else (a.substrate,):
        misses, exact = scan(name)
        path = a.out_dir / f"stationary_rule_misses_{FILE_SUFFIX[name]}.json"
        with path.open("w", encoding="utf-8") as fh:
            json.dump(misses, fh)
        epath = a.out_dir / f"stationary_rule_exact_misses_{FILE_SUFFIX[name]}.json"
        with epath.open("w", encoding="utf-8") as fh:
            json.dump(exact, fh, indent=1)
        print(f"{name}: {len(misses)} steps above the dense minimum; {exact['n_misses']} of {exact['n_examined']} "
              f"examined steps above the exact minimum, largest relative excess {exact['max_rel_excess']:.6g}; "
              f"wrote {path} and {epath}", flush=True)


if __name__ == "__main__":
    main()
