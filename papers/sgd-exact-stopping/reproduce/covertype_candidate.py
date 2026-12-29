"""covertype_candidate: the candidate-indexed certificate on the source's forest-cover protocol (real data), against the
recipe's envelopes and the source's empirical-Bernstein certificate, run by the slack ledger, on the same trajectories.

The forest-cover protocol is covertype_decomposition's hinge protocol with only the dense columns standardized,
as in the stored rows of Figure 1: the hinge objective
f(x) = mu/2 ||x||^2 + mean_i max(0, 1 - a_i'x) on covertype.binary with its ten quantitative columns
standardized, mu = 0.1, projected SGD on the radius-sqrt(2/mu) ball, eta_t = 2/(mu (t + 1)) capped below
1/(2 mu), level alpha = 0.01.

Part A. The three forest-cover runs of results/forest_cover_decomposition_per_cell.jsonl (a 50,000-row subsample at
b = 1, T = 1e5; the full pool at b = 256, T = 2e4
and at b = 1024, T = 1e4; seed 1000 + b) are repeated through the ledger engine (run_ledger), with the
pool's sampler and projection wrapped to record each step's query point, minibatch gradient and iterate.
On the recorded steps run the recipe's betting, discrete-mixture and stitching envelopes (adaptive_envelopes
with the forest-cover constants: G = sqrt(2 mu) + max_i ||a_i||, the a priori bound 8/mu that the engine also
starts from, alpha = 0.01; the text's sums and the sub-gamma sums) and the candidate-indexed certificate. The
engine's Ueb, Uh and Uwc and the truth Z come from the same run.

Part B. Five optimizers (SGD, AdaGrad-norm, Adam, heavy ball, Nesterov) on the full pool at b = 256,
T = 2e4, five index streams shared by the optimizers, each projected onto the ball; the candidate-indexed
certificate on the last iterate against the truth.

The Z_next and Ueb stored in results/forest_cover_decomposition_per_cell.jsonl are the reproduction control for Part A,
read by the local --aggregate
step (the cloud payload carries no results directory).

Run surface:
  python covertype_candidate.py [--part a|b|ab] [--workers N] [--arm TAG] [--mode full|smoke]
  python covertype_candidate.py --aggregate

--arm TAG only adds TAG to the name of the row file (results/covertype_candidate_per_cell.TAG.jsonl in a full run). It
does not choose an arm or a seed: a full run runs every arm and seed of the parts chosen by --part.

--aggregate reads every results/covertype_candidate_per_cell*.jsonl that a local full run wrote (files with 'smoke'
in the name are skipped), or else the stored rows, results/recipe_forest_cover_per_cell.jsonl. It writes
reproduce/output/covertype_candidate_results.json.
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

os.environ.setdefault("COVTYPE_STANDARDIZE", "dense")
import adaptive_envelopes as V  # noqa: E402
import candidate_certificate as CC  # noqa: E402
import certbench_shared as cs  # noqa: E402  (the forest-cover loader)
import covertype_decomposition as mod  # noqa: E402
from certificate_ledger import HingePool, run_ledger, sched_lsb  # noqa: E402
from ridge_envelopes import KINDS, Sums  # noqa: E402

from persist_rows import persist_per_cell  # noqa: E402

HERE = Path(__file__).resolve().parent
RES = HERE.parent / "results"
EID, PID = "covertype_candidate", "certificate_slack"
STORED_ROWS = "recipe_forest_cover_per_cell.jsonl"  # the stored rows of this harness
MU, ALPHA = mod.MU, mod.ALPHA
R_PRIOR = 8.0 / MU  # the squared diameter of the projection ball, covertype_decomposition's R0
ARMS_A = {"subsample_b1": ("covertype50k", 1, 100_000),
          "full_b256": ("covertype", 256, 20_000),
          "full_b1024": ("covertype", 1024, 10_000)}
OPTIMIZERS = ("sgd", "adagrad", "adam", "heavyball", "nesterov")
T_B, B_B, SEEDS_B = 20_000, 256, (0, 1, 2, 3, 4)
SUBSTRATE = "real_covertype_dense"
DECOMPOSITION_CELLS = {"subsample_b1": "covertype50k_b1_T100000_seed1001",
                "full_b256": "covertype_b256_T20000_seed1256",
                "full_b1024": "covertype_b1024_T10000_seed2024"}
POOLS: dict = {}


def build_pools(tags):
    cov = cs.load_covertype_signed(allow_download=False, standardize="dense")
    out = {}
    if "covertype50k" in tags:
        idx50 = np.random.default_rng(34215).choice(len(cov), size=50_000, replace=False)
        a50 = np.ascontiguousarray(cov[idx50])
        xs, gap = mod.solve_hinge_xstar(a50, MU, "covertype50k")
        out["covertype50k"] = (HingePool(a50, MU, xs, "covertype50k"), gap)
    if "covertype" in tags:
        xs, gap = mod.solve_hinge_xstar(cov, MU, "covertype")
        out["covertype"] = (HingePool(cov, MU, xs, "covertype"), gap)
    return out


def lsb_etas(T, t0=4):
    t = np.arange(1, T + 1, dtype=float)
    raw = 2.0 / (MU * (t + 1.0))
    return np.where(t < t0, np.minimum(0.499 / MU, raw), np.minimum(0.4999 / MU, np.maximum(1e-12, raw)))


class Recorder:
    """Records each step of run_ledger: the query point, the minibatch mean gradient and the iterate."""

    def __init__(self, pool, T):
        self.q = np.zeros((T, pool.d))
        self.g = np.zeros((T, pool.d))
        self.x = np.zeros((T, pool.d))
        self.ns = self.np = 0
        self._sample, self._project = pool.sample_grads, pool.project
        pool.sample_grads, pool.project = self.sample_grads, self.project

    def sample_grads(self, x, b, rng):
        gs = self._sample(x, b, rng)
        self.q[self.ns] = x
        self.g[self.ns] = gs.mean(axis=0)
        self.ns += 1
        return gs

    def project(self, y):
        x = self._project(y)
        self.x[self.np] = x
        self.np += 1
        return x


def configure_recipe(G, R_star, alpha):
    """Set the constants the recipe's envelope routines read: the gradient bound, the a priori bound, the level."""
    V.G, V.G2, V.R_STAR = G, G * G, R_star
    V.ALPHA, V.LOG20 = alpha, math.log(1.0 / alpha)
    V.LAMBAR = 0.38 / G
    V.LAMS = V.LAMBAR / V.RG ** (V.KIDX + 0.5)


def recipe_envelopes(gs, xs, etas, mu, xstar, cps, kinds=KINDS):
    """The recipe's recursive envelopes on a recorded projected-SGD run from x_0 = 0.

    Step t uses gs[t-1] and etas[t-1] and moves x_{t-1} to xs[t-1]; the loop is the envelope loop of
    ridge_envelopes.run_seed. Returns the envelopes and Z at the checkpoints, and the number of
    steps at which each envelope fell below Z.
    """
    logp, tail, _ = V.howard_weights("scalefree")
    rec = {k: Sums(k, logp, tail) for k in kinds}
    R = dict.fromkeys(kinds, V.R_STAR)
    T, d = gs.shape
    A, Dacc = 1.0, 0.0
    win_x = np.zeros((V.W_WINDOW + 1, d))
    win_c = np.zeros(V.W_WINDOW + 1)
    nwin = wpos = 0
    x = np.zeros(d)
    viol = dict.fromkeys(kinds, 0)
    out = {}
    cpset = set(cps)
    for t in range(1, T + 1):
        g = gs[t - 1]
        eta = float(etas[t - 1])
        gn = math.sqrt(float(g @ g))
        A *= 1.0 - 2.0 * mu * eta
        Dacc += eta * eta * gn * gn / A
        win_x[wpos] = x
        win_c[wpos] = 2.0 * mu * eta / A
        wpos = (wpos + 1) % (V.W_WINDOW + 1)
        nwin = min(nwin + 1, V.W_WINDOW + 1)
        x = xs[t - 1]
        diff = x - xstar
        Zt = float(diff @ diff)
        Dt = V.R_STAR + Dacc
        dwin = np.sqrt(((win_x[:nwin] - x) ** 2).sum(axis=1))
        cwin = win_c[:nwin].copy()
        for k in kinds:
            rec[k].add(2.0 * eta * math.sqrt(R[k]) / A, gn)
            Uk = rec[k].U(A, Dt, dwin, cwin, R[k], t)
            Rn = V.R_STAR if not math.isfinite(Uk) else min(V.R_STAR, A * (Dt + Uk))
            R[k] = max(Rn, 0.0)
            if Zt > R[k]:
                viol[k] += 1
        if t in cpset:
            out[t] = {"Z": Zt, **{f"R_{k}": R[k] for k in kinds}}
    return out, viol


def run_arm_a(name):
    tag, b, T = ARMS_A[name]
    pool, gap = POOLS[tag]
    t0 = time.time()
    rec = Recorder(pool, T)
    try:
        run = run_ledger(pool, T=T, b=b, alpha=ALPHA, schedule=sched_lsb(MU), mu=MU, seed=1000 + b,
                         sub_side=True, R0=R_PRIOR)
    finally:
        del pool.sample_grads, pool.project
    wall_engine = time.time() - t0
    if not (rec.ns == rec.np == T):
        msg = f"{name}: recorded {rec.ns} gradients and {rec.np} projections for T = {T}"
        raise RuntimeError(msg)
    et = np.asarray(run.t, dtype=int)
    zeng = np.asarray(run.Z_next, dtype=float)
    zrec = np.array([float(np.sum((rec.x[t - 1] - pool.xstar) ** 2)) for t in et])
    etas = lsb_etas(T)
    pick = sorted({int(v) for v in et[np.unique(np.round(np.linspace(0, len(et) - 1, 32)).astype(int))]})
    configure_recipe(pool.G, R_PRIOR, ALPHA)
    t1 = time.time()
    env, viol = recipe_envelopes(rec.g, rec.x, etas, MU, pool.xstar, pick)
    wall_env = time.time() - t1
    t1 = time.time()
    cand = CC.run_candidate(rec.q, rec.g, MU, pool.G, np.zeros(pool.d), pool.radius, pick, alpha=ALPHA,
                            outputs={"last": rec.x}, xstar=pool.xstar)
    wall_cand = time.time() - t1
    by_t = {r["t"]: r for r in cand["rows"]}
    pos = {int(t): i for i, t in enumerate(et)}
    rows = []
    for t in pick:
        i, c = pos[t], by_t[t]
        rows.append({"t": t, "Z": float(zeng[i]), "Ueb": float(run.Ueb[i]), "Uh": float(run.Uh[i]),
                     "Uwc": float(run.Uwc[i]), **{k: v for k, v in env[t].items() if k != "Z"},
                     "cert_last": c["cert_last"], "rmax": c["rmax"], "r_hat": c["r_hat"],
                     "xstar_in_ball": c["xstar_in_ball"]})
    meas = {"part": "A", "arm": name, "pool": tag, "n": pool.n, "d": pool.d, "b": b, "T": T, "seed": 1000 + b,
            "mu": MU, "alpha": ALPHA, "G": pool.G, "M": pool.M, "radius": pool.radius, "R_prior": R_PRIOR,
            "duality_gap": gap, "xstar_err2_bound": 2.0 * gap / MU,
            "record_vs_engine_Z_max_rel_err": float(np.max(np.abs(zrec - zeng) / np.maximum(zeng, 1e-300))),
            "eta_vs_engine_max_rel_err": float(np.max(np.abs(etas[et - 1] - np.asarray(run.eta)) / np.asarray(run.eta))),
            "engine_ident_max_relerr": float(run.ident_max_relerr),
            "envelope_coverage_violations": viol,
            "candidate_exact_coverage": cand["exact_coverage"],
            "candidate_ball_covered_all_checkpoints": all(r["xstar_in_ball"] for r in cand["rows"]),
            "engine": {"t": et.tolist(), "Z_next": zeng.tolist(), "Ueb": np.asarray(run.Ueb).tolist(),
                       "Uh": np.asarray(run.Uh).tolist(), "Uwc": np.asarray(run.Uwc).tolist()},
            "final": rows[-1], "wall_engine_s": wall_engine, "wall_envelopes_s": wall_env,
            "wall_candidate_s": wall_cand}
    print(f"[A {name}] engine {wall_engine:.0f}s env {wall_env:.0f}s cand {wall_cand:.0f}s | final Z {rows[-1]['Z']:.3e} "
          f"Ueb {rows[-1]['Ueb']:.3e} R_w {rows[-1]['R_w']:.3e} cand {rows[-1]['cert_last']:.3e} "
          f"cov {cand['exact_coverage']['xstar_in_C_t_all_t']}", flush=True)
    return {"cell_id": f"partA_{name}_T{T}_seed{1000 + b}",
            "config": {"part": "A", "arm": name, "pool": tag, "b": b, "T": T, "seed": 1000 + b,
                       "standardize": "dense", "substrate": SUBSTRATE},
            "measurements": meas, "trajectory": rows, "wall_s": time.time() - t0, "exit_status": "ok"}


def _proj(v, radius):
    n = float(np.linalg.norm(v))
    return v * (radius / n) if n > radius else v


def run_optimizer_b(opt, pool, idx, etas):
    T, d, rad = idx.shape[0], pool.d, pool.radius
    x = np.zeros(d)
    qs = np.zeros((T, d))
    gs = np.zeros((T, d))
    xs = np.zeros((T, d))
    acc = 0.0
    m1 = np.zeros(d)
    m2 = np.zeros(d)
    vel = np.zeros(d)
    for t in range(T):
        q = _proj(x + 0.9 * vel, rad) if opt == "nesterov" else x.copy()
        ai = pool.A[idx[t]]
        act = (ai @ q) <= 1.0
        g = MU * q - (ai * act[:, None]).mean(axis=0)
        qs[t] = q
        gs[t] = g
        if opt == "sgd":
            x = _proj(q - etas[t] * g, rad)
        elif opt == "adagrad":
            acc += float(g @ g)
            x = _proj(q - rad / math.sqrt(acc) * g, rad)
        elif opt == "adam":
            m1 = 0.9 * m1 + 0.1 * g
            m2 = 0.999 * m2 + 0.001 * g * g
            mh = m1 / (1.0 - 0.9 ** (t + 1))
            vh = m2 / (1.0 - 0.999 ** (t + 1))
            x = _proj(q - 0.05 * rad / math.sqrt(t + 1) * mh / (np.sqrt(vh) + 1e-8), rad)
        elif opt == "heavyball":
            vel = 0.9 * vel - 0.1 * etas[t] * g
            x = _proj(q + vel, rad)
        else:  # nesterov
            vel = 0.9 * vel - 0.1 * etas[t] * g
            x = _proj(x + vel, rad)
        xs[t] = x
    return qs, gs, xs


def run_seed_b(seed):
    pool, _ = POOLS["covertype"]
    t0 = time.time()
    idx = np.random.default_rng(66970 + seed).integers(0, pool.n, size=(T_B, B_B))
    etas = lsb_etas(T_B)
    cps = sorted(set(CC.checkpoints_log(T_B, n=25)) | {1000, 10000, T_B})
    per_opt, traj = {}, []
    for opt in OPTIMIZERS:
        qs, gs, xs = run_optimizer_b(opt, pool, idx, etas)
        res = CC.run_candidate(qs, gs, MU, pool.G, np.zeros(pool.d), pool.radius, cps, alpha=ALPHA,
                               outputs={"last": xs}, xstar=pool.xstar)
        rows = [{**r, "Z_last": float(np.sum((xs[r["t"] - 1] - pool.xstar) ** 2))} for r in res["rows"]]
        per_opt[opt] = {"exact_coverage": res["exact_coverage"], "final": rows[-1],
                        "ball_covered_all_checkpoints": all(r["xstar_in_ball"] for r in rows)}
        traj.append({"optimizer": opt, "rows": rows})
        f = rows[-1]
        print(f"[B seed {seed}] {opt}: Z {f['Z_last']:.3e} cert {f['cert_last']:.3e} {res['exact_coverage']}", flush=True)
    return {"cell_id": f"partB_full_b{B_B}_T{T_B}_seed{seed}",
            "config": {"part": "B", "pool": "covertype", "b": B_B, "T": T_B, "seed": seed,
                       "optimizers": list(OPTIMIZERS), "standardize": "dense", "substrate": SUBSTRATE},
            "measurements": {"part": "B", "seed": seed, "mu": MU, "alpha": ALPHA, "G": pool.G,
                             "radius": pool.radius, "per_optimizer": per_opt, "wall_s": time.time() - t0},
            "trajectory": traj, "wall_s": time.time() - t0, "exit_status": "ok"}


def _run_job(job):
    kind, arg = job
    return run_arm_a(arg) if kind == "A" else run_seed_b(arg)


def aggregate():
    prod = sorted(RES.glob(f"{EID}_per_cell*.jsonl"))
    prod = [p for p in prod if "smoke" not in p.name] or [RES / STORED_ROWS]
    cells = [json.loads(line) for p in prod for line in p.read_text().splitlines() if line.strip()]
    ref = {}
    ref_path = RES / "forest_cover_decomposition_per_cell.jsonl"
    for line in ref_path.read_text().splitlines():
        r = json.loads(line)
        ref[r["cell_id"]] = {int(e["t"]): e for e in r["trajectory"]}
    out = {"experiment": EID, "sources": [p.name for p in prod], "part_A": {}, "part_B": {}}
    near = (1000, 10000, 100000)
    for c in cells:
        m = c["measurements"]
        if m["part"] == "A":
            eng = m["engine"]
            stored_ref = ref[DECOMPOSITION_CELLS[m["arm"]]]
            common = [t for t in eng["t"] if t in stored_ref]
            dz = max(abs(z - stored_ref[t]["Z_next"]) / stored_ref[t]["Z_next"] for t, z in zip(eng["t"], eng["Z_next"]) if t in stored_ref)
            du = max(abs(u - stored_ref[t]["Ueb"]) / stored_ref[t]["Ueb"] for t, u in zip(eng["t"], eng["Ueb"]) if t in stored_ref)
            rows = c["trajectory"]
            ratios = {}
            for t_ in (*near, m["T"]):
                if t_ > m["T"]:
                    continue
                r = min(rows, key=lambda row: abs(math.log(row["t"] / t_)))
                ratios[str(t_)] = {"t": r["t"], "Z": r["Z"], "cert": r["cert_last"], "Ueb": r["Ueb"], "R_w": r["R_w"],
                                   "R_dm": r["R_dm"], "R_St": r["R_St"], "R_dmG": r["R_dmG"], "R_StG": r["R_StG"],
                                   "cert_over_Z": r["cert_last"] / r["Z"], "Ueb_over_cert": r["Ueb"] / r["cert_last"],
                                   "R_w_over_cert": r["R_w"] / r["cert_last"]}
            late = [r for r in rows if r["t"] >= 1000]
            out["part_A"][m["arm"]] = {
                "reproduction": {"checkpoints_compared": len(common), "Z_next_max_rel_diff": dz, "Ueb_max_rel_diff": du},
                "record_vs_engine_Z_max_rel_err": m["record_vs_engine_Z_max_rel_err"],
                "eta_vs_engine_max_rel_err": m["eta_vs_engine_max_rel_err"],
                "candidate_exact_coverage": m["candidate_exact_coverage"],
                "candidate_ball_covered_all_checkpoints": m["candidate_ball_covered_all_checkpoints"],
                "envelope_coverage_violations": m["envelope_coverage_violations"],
                "cert_below_R_w_all_t_ge_1000": all(r["cert_last"] < r["R_w"] for r in late),
                "cert_below_Ueb_all_t_ge_1000": all(r["cert_last"] < r["Ueb"] for r in late),
                "at": ratios, "G": m["G"], "M": m["M"], "duality_gap": m["duality_gap"]}
        else:
            for opt, po in m["per_optimizer"].items():
                o = out["part_B"].setdefault(opt, {"seeds": [], "covered": [], "cert_over_Z_final": []})
                o["seeds"].append(m["seed"])
                o["covered"].append(po["exact_coverage"]["xstar_in_C_t_all_t"])
                o["cert_over_Z_final"].append(po["final"]["cert_last"] / po["final"]["Z_last"])
    for o in out["part_B"].values():
        o["n_covered"] = int(sum(o["covered"]))
        o["median_cert_over_Z_final"] = float(np.median(o["cert_over_Z_final"]))
    path = HERE / "output" / f"{EID}_results.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1)[:4000])
    print(f"wrote {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=("a", "b", "ab"), default="ab")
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
    if smoke:  # plumbing on the real pool: the subsample arm at a short horizon
        ARMS_A["subsample_b1"] = ("covertype50k", 1, 3000)
        jobs = [("A", "subsample_b1")]
    else:
        jobs = ([("A", k) for k in ("full_b1024", "full_b256", "subsample_b1")] if "a" in a.part else []) + \
               ([("B", s) for s in SEEDS_B] if "b" in a.part else [])
    tags = {ARMS_A[arg][0] for kind, arg in jobs if kind == "A"} | ({"covertype"} if any(k == "B" for k, _ in jobs) else set())
    t0 = time.time()
    POOLS.update(build_pools(tags))
    print(f"pools {sorted(POOLS)} ready in {time.time() - t0:.0f}s", flush=True)
    cells = []

    def persist():
        if not a.no_persist:
            res = persist_per_cell(EID, PID, cells, RES, mode="smoke" if smoke else "production", arm=a.arm,
                                   substrate=SUBSTRATE)
            print(f"persisted {res.row_count} rows to {res.local_path}", flush=True)

    if a.workers > 1 and len(jobs) > 1:
        import multiprocessing as mp
        with mp.get_context("fork").Pool(min(a.workers, len(jobs))) as pool:
            for cell in pool.imap_unordered(_run_job, jobs):
                cells.append(cell)
                persist()
    else:
        for job in jobs:
            cells.append(_run_job(job))
            persist()


if __name__ == "__main__":
    main()
