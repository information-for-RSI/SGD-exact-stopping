"""covertype_optimizers_per_example: five optimizers on forest cover, certified with one increment per example gradient.

covertype_candidate Part B certified SGD, AdaGrad-norm, Adam, heavy ball and Nesterov on the full forest-cover pool at
b = 256 with one increment per step. This harness reruns those 25 runs (the same five index streams, the same
optimizer constants, covertype_candidate.run_optimizer_b) and certifies each last iterate both ways:
one increment per step (a control that reproduces covertype_candidate) and one increment per example gradient
(candidate_certificate.run_candidate_examples), every example drawn at the step's query point.

Run surface:
  python covertype_optimizers_per_example.py [--workers N] [--arm TAG] [--mode full|smoke]
  python covertype_optimizers_per_example.py --aggregate

--arm TAG only adds TAG to the name of the row file (results/covertype_optimizers_per_example_per_cell.TAG.jsonl in a
full run). It does not choose an optimizer or an index stream: a full run reruns all 25 runs.

--aggregate reads results/covertype_optimizers_per_example_per_cell.jsonl, which a full local run without --arm writes, or else the
stored rows, results/forest_cover_optimizers_per_example_per_cell.jsonl. Rows written with --arm or in smoke mode are not read. It compares them
with covertype_candidate's stored rows, results/recipe_forest_cover_per_cell.jsonl, and writes
reproduce/output/covertype_optimizers_per_example_results.json.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path

import numpy as np

import covertype_candidate  # noqa: E402
import candidate_certificate as CC  # noqa: E402

from persist_rows import persist_per_cell  # noqa: E402

HERE = Path(__file__).resolve().parent
RES = HERE.parent / "results"
EID, PID = "covertype_optimizers_per_example", "certificate_slack"
STORED_ROWS = "forest_cover_optimizers_per_example_per_cell.jsonl"  # the stored rows of this harness


def run_seed(seed, T):
    pool, _ = covertype_candidate.POOLS["covertype"]
    t0 = time.time()
    idx = np.random.default_rng(66970 + seed).integers(0, pool.n, size=(T, covertype_candidate.B_B))
    etas = covertype_candidate.lsb_etas(T)
    cps = sorted(set(CC.checkpoints_log(T, n=25)) | {c for c in (1000, 10000, T) if c <= T})
    per_opt, traj = {}, []
    for opt in covertype_candidate.OPTIMIZERS:
        qs, gs, xs = covertype_candidate.run_optimizer_b(opt, pool, idx, etas)
        A, mu = pool.A, pool.mu

        def grads(s, qs=qs):
            ai = A[idx[s]]
            act = (ai @ qs[s]) <= 1.0
            return mu * qs[s][None, :] - ai * act[:, None]

        g_err = max(float(np.max(np.abs(grads(s).mean(axis=0) - gs[s]))) for s in range(T))
        kw = dict(alpha=covertype_candidate.ALPHA, outputs={"last": xs}, xstar=pool.xstar)
        step = CC.run_candidate(qs, gs, covertype_candidate.MU, pool.G, np.zeros(pool.d), pool.radius, cps, **kw)
        ex = CC.run_candidate_examples(qs, grads, covertype_candidate.MU, pool.G, np.zeros(pool.d), pool.radius, cps, **kw)
        rows = [{"t": rs["t"], "Z_last": float(np.sum((xs[rs["t"] - 1] - pool.xstar) ** 2)),
                 "cert_step": rs["cert_last"], "cert_example": rx["cert_last"],
                 "ball_step": rs["xstar_in_ball"], "ball_example": rx["xstar_in_ball"]}
                for rs, rx in zip(step["rows"], ex["rows"])]
        per_opt[opt] = {"exact_coverage_step": step["exact_coverage"], "exact_coverage_example": ex["exact_coverage"],
                        "example_grads_vs_step_max_abs_err": g_err, "final": rows[-1],
                        "ball_covered_all_checkpoints": all(r["ball_step"] and r["ball_example"] for r in rows)}
        traj.append({"optimizer": opt, "rows": rows})
        f = rows[-1]
        print(f"[seed {seed}] {opt}: Z {f['Z_last']:.3e} step {f['cert_step']:.3e} example {f['cert_example']:.3e} "
              f"cov {step['exact_coverage']['xstar_in_C_t_all_t']} {ex['exact_coverage']['xstar_in_C_t_all_t']} "
              f"grad err {g_err:.1e}", flush=True)
    return {"cell_id": f"optimizers_full_b{covertype_candidate.B_B}_T{T}_seed{seed}",
            "config": {"pool": "covertype", "b": covertype_candidate.B_B, "T": T, "seed": seed, "optimizers": list(covertype_candidate.OPTIMIZERS),
                       "standardize": "dense", "substrate": covertype_candidate.SUBSTRATE},
            "measurements": {"seed": seed, "T": T, "mu": covertype_candidate.MU, "alpha": covertype_candidate.ALPHA, "G": pool.G,
                             "per_optimizer": per_opt, "wall_s": time.time() - t0},
            "trajectory": traj, "wall_s": time.time() - t0, "exit_status": "ok"}


def aggregate():
    rows = RES / f"{EID}_per_cell.jsonl"
    if not rows.is_file():
        rows = RES / STORED_ROWS
    cells = [json.loads(line) for line in rows.read_text().splitlines() if line.strip()]
    ref = {}
    for line in (RES / "recipe_forest_cover_per_cell.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r["cell_id"].startswith("partB_"):
            for tr in r["trajectory"]:
                ref[(r["measurements"]["seed"], tr["optimizer"])] = {x["t"]: x["cert_last"] for x in tr["rows"]}
    out = {"experiment": EID, "optimizers": {}}
    for c in cells:
        seed = c["measurements"]["seed"]
        for tr in c["trajectory"]:
            o = out["optimizers"].setdefault(tr["optimizer"], {"ctrl_max_rel_diff": 0.0, "covered_step": 0,
                                                              "covered_example": 0, "n": 0, "example_over_Z": [],
                                                              "step_over_example": []})
            stored_ref = ref[(seed, tr["optimizer"])]
            for x in tr["rows"]:
                if x["t"] in stored_ref:
                    o["ctrl_max_rel_diff"] = max(o["ctrl_max_rel_diff"], abs(x["cert_step"] - stored_ref[x["t"]]) / stored_ref[x["t"]])
            po = c["measurements"]["per_optimizer"][tr["optimizer"]]
            o["n"] += 1
            o["covered_step"] += po["exact_coverage_step"]["xstar_in_C_t_all_t"]
            o["covered_example"] += po["exact_coverage_example"]["xstar_in_C_t_all_t"]
            f = tr["rows"][-1]
            o["example_over_Z"].append(f["cert_example"] / f["Z_last"])
            o["step_over_example"].append(f["cert_step"] / f["cert_example"])
    for o in out["optimizers"].values():
        o["median_example_over_Z"] = float(np.median(o["example_over_Z"]))
        o["median_step_over_example"] = float(np.median(o["step_over_example"]))
    path = HERE / "output" / f"{EID}_results.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if not isinstance(vv, list)} for k, v in out["optimizers"].items()}, indent=1))
    print(f"wrote {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=int(os.environ.get("N_CPUS", "1")))
    ap.add_argument("--arm", default=None)
    ap.add_argument("--mode", choices=("full", "smoke"), default="full")
    ap.add_argument("--no-persist", action="store_true")
    ap.add_argument("--aggregate", action="store_true")
    a = ap.parse_args()
    if a.arm is not None and not re.fullmatch(r"[a-z0-9][a-z0-9_]{0,31}", a.arm):
        ap.error(f"--arm {a.arm!r}: a row-file tag is 1 to 32 lowercase letters, digits or underscores, and starts with a letter or a digit")
    if a.aggregate:
        aggregate()
        return
    smoke = a.mode == "smoke"
    T = 500 if smoke else covertype_candidate.T_B
    seeds = (0,) if smoke else covertype_candidate.SEEDS_B
    t0 = time.time()
    covertype_candidate.POOLS.update(covertype_candidate.build_pools({"covertype"}))
    print(f"pool ready in {time.time() - t0:.0f}s", flush=True)
    cells = []

    def persist():
        if not a.no_persist:
            res = persist_per_cell(EID, PID, cells, RES, mode="smoke" if smoke else "production", arm=a.arm,
                                   substrate=covertype_candidate.SUBSTRATE)
            print(f"persisted {res.row_count} rows to {res.local_path}", flush=True)

    if a.workers > 1 and len(seeds) > 1:
        import multiprocessing as mp
        with mp.get_context("fork").Pool(min(a.workers, len(seeds))) as pool:
            for cell in pool.starmap(run_seed, [(s, T) for s in seeds]):
                cells.append(cell)
                persist()
    else:
        for s in seeds:
            cells.append(run_seed(s, T))
            persist()


if __name__ == "__main__":
    main()
