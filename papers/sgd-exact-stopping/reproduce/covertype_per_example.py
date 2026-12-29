"""covertype_per_example: the candidate-indexed certificate with one increment per example gradient on the forest-cover runs.

covertype_candidate ran the certificate with one increment per step, the minibatch mean, on the three forest-cover runs
of results/forest_cover_decomposition_per_cell.jsonl.
At b = 1024 it ended 5.4 times above the source's empirical-Bernstein certificate, computed by the ledger engine on the
same run. The diagnosis, made before this harness ran:
the worst-case cap keeps each step's increment small, so the evidence grows with the number of steps, while the
empirical-Bernstein certificate uses the b examples of each step. This harness repeats the three runs through the
ledger engine, records each step's minibatch indices, and runs the same certificate with one increment per example
gradient (candidate_certificate.run_candidate_examples), every example drawn at its step's query point. The
one-increment-per-step certificate runs beside it on the same trajectory as a control.

Run surface:
  python covertype_per_example.py [--workers N] [--arm TAG] [--mode full|smoke]
  python covertype_per_example.py --aggregate

--arm TAG only adds TAG to the name of the row file (results/covertype_per_example_per_cell.TAG.jsonl in a full run). It
does not choose an arm: a full run repeats all three runs above.

--aggregate reads results/covertype_per_example_per_cell.jsonl, which a full local run without --arm writes, or else the
stored rows, results/forest_cover_per_example_per_cell.jsonl. Rows written with --arm or in smoke mode are not read. It compares them
with covertype_candidate's stored rows, results/recipe_forest_cover_per_cell.jsonl, and writes
reproduce/output/covertype_per_example_results.json.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import time
from pathlib import Path

import numpy as np

import covertype_candidate  # noqa: E402  (pools, arms, constants, the recorder)
import candidate_certificate as CC  # noqa: E402
from certificate_ledger import run_ledger, sched_lsb  # noqa: E402

from persist_rows import persist_per_cell  # noqa: E402

HERE = Path(__file__).resolve().parent
RES = HERE.parent / "results"
EID, PID = "covertype_per_example", "certificate_slack"
STORED_ROWS = "forest_cover_per_example_per_cell.jsonl"  # the stored rows of this harness
ARMS = dict(covertype_candidate.ARMS_A)
SMOKE_ARMS = {"subsample_b1": ("covertype50k", 1, 2000), "subsample_b64": ("covertype50k", 64, 1000)}


class IdxRecorder(covertype_candidate.Recorder):
    """covertype_candidate's recorder, also keeping each step's minibatch indices (read by replaying the generator's draw)."""

    def __init__(self, pool, T, b):
        super().__init__(pool, T)
        self.idx = np.zeros((T, b), dtype=np.int64)
        self.n = pool.n

    def sample_grads(self, x, b, rng):
        state = rng.bit_generator.state
        self.idx[self.ns] = rng.integers(0, self.n, size=b)
        rng.bit_generator.state = state
        return super().sample_grads(x, b, rng)


def make_grads(pool, q, idx):
    A, mu = pool.A, pool.mu

    def grads(s):
        ai = A[idx[s]]
        act = (ai @ q[s]) <= 1.0
        return mu * q[s][None, :] - ai * act[:, None]

    return grads


def run_arm(name, arms):
    tag, b, T = arms[name]
    pool, gap = covertype_candidate.POOLS[tag]
    t0 = time.time()
    rec = IdxRecorder(pool, T, b)
    try:
        run = run_ledger(pool, T=T, b=b, alpha=covertype_candidate.ALPHA, schedule=sched_lsb(covertype_candidate.MU), mu=covertype_candidate.MU, seed=1000 + b,
                         sub_side=True, R0=covertype_candidate.R_PRIOR)
    finally:
        del pool.sample_grads, pool.project
    wall_engine = time.time() - t0
    if not (rec.ns == rec.np == T):
        msg = f"{name}: recorded {rec.ns} gradients and {rec.np} projections for T = {T}"
        raise RuntimeError(msg)
    grads = make_grads(pool, rec.q, rec.idx)
    g_err = max(float(np.max(np.abs(grads(s).mean(axis=0) - rec.g[s]))) for s in range(T))
    et = np.asarray(run.t, dtype=int)
    pick = sorted({int(v) for v in et[np.unique(np.round(np.linspace(0, len(et) - 1, 32)).astype(int))]})
    kw = dict(alpha=covertype_candidate.ALPHA, outputs={"last": rec.x}, xstar=pool.xstar)
    t1 = time.time()
    step = CC.run_candidate(rec.q, rec.g, covertype_candidate.MU, pool.G, np.zeros(pool.d), pool.radius, pick, **kw)
    wall_step = time.time() - t1
    t1 = time.time()
    ex = CC.run_candidate_examples(rec.q, grads, covertype_candidate.MU, pool.G, np.zeros(pool.d), pool.radius, pick, **kw)
    wall_ex = time.time() - t1
    pos = {int(t): i for i, t in enumerate(et)}
    rows = []
    for rs, rx in zip(step["rows"], ex["rows"]):
        i = pos[rs["t"]]
        rows.append({"t": rs["t"], "Z": float(run.Z_next[i]), "Ueb": float(run.Ueb[i]), "Uh": float(run.Uh[i]),
                     "cert_step": rs["cert_last"], "cert_example": rx["cert_last"], "rmax_step": rs["rmax"],
                     "rmax_example": rx["rmax"], "ball_step": rs["xstar_in_ball"], "ball_example": rx["xstar_in_ball"]})
    f = rows[-1]
    print(f"[{name}] engine {wall_engine:.0f}s step {wall_step:.0f}s example {wall_ex:.0f}s | Z {f['Z']:.3e} Ueb {f['Ueb']:.3e} "
          f"step {f['cert_step']:.3e} example {f['cert_example']:.3e} | cov {step['exact_coverage']['xstar_in_C_t_all_t']} "
          f"{ex['exact_coverage']['xstar_in_C_t_all_t']} | grad err {g_err:.1e}", flush=True)
    meas = {"arm": name, "pool": tag, "n": pool.n, "d": pool.d, "b": b, "T": T, "seed": 1000 + b, "mu": covertype_candidate.MU,
            "alpha": covertype_candidate.ALPHA, "G": pool.G, "M": pool.M, "radius": pool.radius, "duality_gap": gap,
            "example_grads_vs_engine_max_abs_err": g_err,
            "exact_coverage_step": step["exact_coverage"], "exact_coverage_example": ex["exact_coverage"],
            "ball_covered_all_checkpoints": all(r["ball_step"] and r["ball_example"] for r in rows),
            "final": f, "wall_engine_s": wall_engine, "wall_step_s": wall_step, "wall_example_s": wall_ex}
    return {"cell_id": f"{name}_T{T}_seed{1000 + b}",
            "config": {"arm": name, "pool": tag, "b": b, "T": T, "seed": 1000 + b, "standardize": "dense",
                       "substrate": covertype_candidate.SUBSTRATE},
            "measurements": meas, "trajectory": rows, "wall_s": time.time() - t0, "exit_status": "ok"}


def aggregate():
    rows = RES / f"{EID}_per_cell.jsonl"
    if not rows.is_file():
        rows = RES / STORED_ROWS
    cells = [json.loads(line) for line in rows.read_text().splitlines() if line.strip()]
    ref = {}
    for line in (RES / "recipe_forest_cover_per_cell.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r["cell_id"].startswith("partA_"):
            ref[r["measurements"]["arm"]] = {x["t"]: x for x in r["trajectory"]}
    out = {"experiment": EID, "arms": {}}
    for c in cells:
        m, rows = c["measurements"], c["trajectory"]
        stored_ref = ref.get(m["arm"], {})
        ctrl = max((abs(r["cert_step"] - stored_ref[r["t"]]["cert_last"]) / stored_ref[r["t"]]["cert_last"] for r in rows if r["t"] in stored_ref),
                   default=None)
        at = {}
        for t_ in (1000, 10000, m["T"]):
            if t_ > m["T"]:
                continue
            r = min(rows, key=lambda row: abs(math.log(row["t"] / t_)))
            rw = stored_ref.get(r["t"], {}).get("R_w")
            at[str(t_)] = {"t": r["t"], "Z": r["Z"], "Ueb": r["Ueb"], "R_w": rw, "cert_step": r["cert_step"],
                           "cert_example": r["cert_example"], "example_over_Z": r["cert_example"] / r["Z"],
                           "Ueb_over_example": r["Ueb"] / r["cert_example"],
                           "step_over_example": r["cert_step"] / r["cert_example"],
                           "R_w_over_example": (rw / r["cert_example"]) if rw else None}
        out["arms"][m["arm"]] = {"control_step_vs_covertype_candidate_max_rel_diff": ctrl,
                                 "example_grads_vs_engine_max_abs_err": m["example_grads_vs_engine_max_abs_err"],
                                 "exact_coverage_step": m["exact_coverage_step"],
                                 "exact_coverage_example": m["exact_coverage_example"],
                                 "ball_covered_all_checkpoints": m["ball_covered_all_checkpoints"], "at": at}
    path = HERE / "output" / f"{EID}_results.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1)[:3000])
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
    arms = SMOKE_ARMS if smoke else ARMS
    names = list(arms) if smoke else ["full_b1024", "full_b256", "subsample_b1"]
    t0 = time.time()
    covertype_candidate.POOLS.update(covertype_candidate.build_pools({arms[n][0] for n in names}))
    print(f"pools {sorted(covertype_candidate.POOLS)} ready in {time.time() - t0:.0f}s", flush=True)
    cells = []

    def persist():
        if not a.no_persist:
            res = persist_per_cell(EID, PID, cells, RES, mode="smoke" if smoke else "production", arm=a.arm,
                                   substrate=covertype_candidate.SUBSTRATE)
            print(f"persisted {res.row_count} rows to {res.local_path}", flush=True)

    if a.workers > 1 and len(names) > 1:
        import multiprocessing as mp
        with mp.get_context("fork").Pool(min(a.workers, len(names))) as pool:
            for cell in pool.starmap(run_arm, [(n, arms) for n in names]):
                cells.append(cell)
                persist()
    else:
        for n in names:
            cells.append(run_arm(n, arms))
            persist()


if __name__ == "__main__":
    main()
