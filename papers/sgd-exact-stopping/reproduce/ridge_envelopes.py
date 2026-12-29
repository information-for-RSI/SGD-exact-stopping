"""ridge_envelopes: the data-adaptive envelopes of arXiv:2610.23570 on its own ridge protocol, decomposed by the
slack ledger, against the candidate-indexed certificate on the same trajectories.

Per seed, one projected-SGD run of the recipe's Section 5.1 protocol (d = 5, eta_t = 2/(m(t+32)), ball of
radius 10, G = 118.6254, R_0 = G^2/mu^2), with the recipe's betting (w), discrete-mixture (dm) and
stitching (St) envelopes. The betting envelope is computed under the recipe's betting sums,
psi_{E,1}(lambda M_s ||g_s||). The other two are computed under the sums stated for them in the recipe's text,
psi_{E,G}(lambda M_s) ||g_s||^2, and under the sub-gamma sums psi_{G,G}(lambda M_s) ||g_s||^2 (kinds dmG and StG).
Each envelope's gap R_t - Z_t is partitioned exactly into initialization,
curvature, projection, substitution (its clock fed by R_{s-1} against the true distance Z_{s-1}),
directional (||g_s|| against the gradient's component along x_{s-1} - x*) and boundary components.
Curvature and projection are stored as one sum, curvature_projection.
The candidate-indexed certificate (candidate_certificate.py) runs on the same query points and gradients,
and certifies the last iterate and the running average; its coverage of x* is checked at every step.

Run surface:
  python ridge_envelopes.py --T 1000000 --seeds 0-19 --arm t1e6 [--workers N] [--mode full|smoke]
  python ridge_envelopes.py --T 10000000 --seeds 0-3 --arm t1e7 [--workers N] [--mode full|smoke]
  python ridge_envelopes.py --aggregate   # the summary of both arms

For each of the arms t1e6 and t1e7, --aggregate reads results/ridge_envelopes_per_cell.<arm>.jsonl, which a
run with that --arm and --mode full writes, or else the stored rows, results/recipe_ridge_<arm>_per_cell.jsonl.
--arm only names the file. --aggregate writes results/ridge_envelopes_results.json; from the stored rows,
that file matches results/recipe_ridge_summary.json. --aggregate needs the rows of each arm to reach
t = 10,000: it summarizes the substitution share from t = 10,000 on, and stops with a ValueError on rows from a
run with T below 10,000.
"""
from __future__ import annotations

import argparse
import re
import json
import math
import os
import time
from pathlib import Path

import numpy as np

import adaptive_envelopes as V
import candidate_certificate as CC
from persist_rows import persist_per_cell

HERE = Path(__file__).resolve().parent
RES = HERE.parent / "results"
EID, PID = "ridge_envelopes", "certificate_slack"
STORED_ROWS = {"t1e6": "recipe_ridge_t1e6_per_cell.jsonl",  # the stored rows of each arm
               "t1e7": "recipe_ridge_t1e7_per_cell.jsonl"}
KINDS = ("w", "dm", "St", "dmG", "StG")
PRINTED = {  # the recipe's Table 3 (envelopes for ||x_t - x*||^2), one trajectory
    "Z": {1000: 1.91e-3, 10000: 7.15e-4, 100000: 4.72e-5, 1000000: 7.29e-6, 10000000: 4.68e-7},
    "St": {1000: 8.23, 10000: 0.141, 100000: 4.19e-3, 1000000: 2.39e-4, 10000000: 1.97e-5},
    "dm": {1000: 6.93, 10000: 0.116, 100000: 3.40e-3, 1000000: 1.97e-4, 10000000: 1.65e-5},
    "w": {1000: 6.79, 10000: 0.0869, 100000: 1.89e-3, 1000000: 1.44e-4, 10000000: 1.49e-5},
}


def checkpoints(T):
    base = {10, 30, 100, 193, 300, 1000, 3000, 10000, 30000, 100000, 300000, 1000000, 3000000, 10000000}
    return sorted({c for c in base if c <= T} | set(CC.checkpoints_log(T, n=25)))


def _psi_e1_direct(u):
    """-log(1-u) - u for u < 1 (+inf otherwise); absolute error about 1e-16 u, enough inside an exponent."""
    out = np.full(u.shape, np.inf)
    ok = u < 1.0
    out[ok] = -np.log1p(-u[ok]) - u[ok]
    return out


def _psi_g1_direct(u):
    out = np.full(u.shape, np.inf)
    ok = u < 1.0
    out[ok] = u[ok] * u[ok] / (2.0 * (1.0 - u[ok]))
    return out


def _bet_logW(logp, lams, sums, tail, kmin, A, Dt, dwin, cwin, band=120):
    """adaptive_envelopes.bet_logW_factory with use_H=True. psi_{E,1} of the window bonus is a nine-term power
    series when its largest argument is below 0.05, and the direct formula otherwise."""
    hi = min(len(lams), kmin + band)
    lb = lams[kmin:hi]
    ab = logp[kmin:hi] - sums[kmin:hi]
    lr = lams[hi:]
    ar = logp[hi:] - sums[hi:]

    def logW(z):
        x = z / A - Dt
        sz = math.sqrt(z)
        pos = np.maximum(sz - dwin, 0.0)
        cp = cwin * pos * pos
        amax = float(lb[0] * cp.max()) if lb.size and cp.size else 0.0
        if amax >= 1.0:
            return math.inf
        if amax < 0.05:
            # psi_{E,1}(u) = sum_{j>=2} u^j / j; nine terms leave under 1e-11 in each H_k
            mom = np.array([float(np.sum(cp ** j)) for j in range(2, 11)]) / np.arange(2, 11)
            H = (lb[:, None] ** np.arange(2, 11)[None, :]) @ mom
        else:
            arg = lb[:, None] * cp[None, :]
            H = (-np.log1p(-arg) - arg).sum(axis=1)
        vb = ab + lb * x + H
        vr = ar + lr * x
        vmax = max(vb.max() if vb.size else -math.inf, vr.max() if vr.size else -math.inf)
        if not np.isfinite(vmax):
            return math.log(tail) if tail > 0 else -math.inf
        ssum = np.exp(vb - vmax).sum() + np.exp(vr - vmax).sum() + tail * math.exp(-vmax)
        return vmax + math.log(ssum)

    return logW


class Sums:
    """Mixture sums for one envelope kind under one clock, with its own admissible set."""

    def __init__(self, kind, logp, tail):
        self.kind, self.logp, self.tail = kind, logp, tail
        self.lams = V.LAMS
        self.n = len(self.lams)
        self.S = np.zeros(self.n)
        self.Mmax = 0.0
        self.kmin = 0

    def add(self, M, gnorm):
        self.Mmax = max(self.Mmax, M)
        lim = 1.0 / (V.G * max(1.0, self.Mmax))
        while self.kmin < self.n and self.lams[self.kmin] >= lim:
            self.kmin += 1
        k0 = self.kmin
        lam = self.lams[k0:]
        if self.kind == "w":
            self.S[k0:] += V.psi_e1(lam * (M * gnorm))
        elif self.kind in ("dm", "St"):
            self.S[k0:] += (gnorm * gnorm / V.G2) * V.psi_e1(V.G * lam * M)
        else:
            self.S[k0:] += (gnorm * gnorm / V.G2) * V.psi_gg_unit(V.G * lam * M)

    def add_batch(self, Ms, nus, chunk=20000):
        """The same sums over a block of steps at once (the indices admissible at the block's end)."""
        if len(Ms) == 0:
            return
        self.Mmax = max(self.Mmax, float(Ms.max()))
        lim = 1.0 / (V.G * max(1.0, self.Mmax))
        while self.kmin < self.n and self.lams[self.kmin] >= lim:
            self.kmin += 1
        k0 = self.kmin
        lam = self.lams[k0:]
        if lam.size == 0:
            return
        for a in range(0, len(Ms), chunk):
            M = Ms[a:a + chunk]
            nu = nus[a:a + chunk]
            if self.kind == "w":
                u = (M * nu)[:, None] * lam[None, :]
                self.S[k0:] += _psi_e1_direct(u).sum(axis=0)
            else:
                u = V.G * M[:, None] * lam[None, :]
                psi = _psi_e1_direct(u) if self.kind in ("dm", "St") else _psi_g1_direct(u)
                self.S[k0:] += (nu * nu / V.G2) @ psi

    def U(self, A, Dt, dwin, cwin, z_start, t):
        """The boundary value U_t (so that the envelope is min(R*, A (Dt + U)))."""
        k0 = self.kmin
        if k0 >= self.n:
            return math.inf
        if self.kind == "w":
            logW = _bet_logW(self.logp, self.lams, self.S, self.tail, k0, A, Dt, dwin, cwin)
            z, _ = V.bet_root(logW, z_start, t)
            return z / A - Dt
        a = self.logp[k0:] - self.S[k0:]
        lam = self.lams[k0:]
        vals = (V.LOG20 - a) / lam
        ust = float(vals.min())
        if self.kind in ("St", "StG"):
            return ust
        return V.dm_root(a, lam, self.tail, ust)


def run_seed(seed, T, smoke=False):
    t0 = time.time()
    rng = np.random.default_rng(seed)
    logp, tail, _ = V.howard_weights("scalefree")
    rec = {k: Sums(k, logp, tail) for k in KINDS}        # recursive clock: M_s from R_{s-1}
    lat = {k: Sums(k, logp, tail) for k in KINDS}        # latent clock: M_s from Z_{s-1}
    drc = {k: Sums(k, logp, tail) for k in KINDS}        # latent clock, directional increments
    R = {k: V.R_STAR for k in KINDS}
    Rlast_lat = {k: V.R_STAR for k in KINDS}
    x = np.zeros(V.DIM)
    xs = np.zeros((T + 1, V.DIM))
    gs = np.zeros((T, V.DIM))
    A = 1.0
    Dacc = 0.0
    sum_kp = 0.0      # sum (kappa_s + P_s) / A_s
    Y = 0.0           # sum n_s / A_s, the noise martingale of the exact ledger
    clock_hat = {k: 0.0 for k in KINDS}
    clock_lat = 0.0
    win_x = np.zeros((V.W_WINDOW + 1, V.DIM))
    win_c = np.zeros(V.W_WINDOW + 1)
    nwin = wpos = 0
    cps = set(checkpoints(T))
    Z0 = float(V.XSTAR @ V.XSTAR)
    ident_err = 0.0
    cover_viol = {k: 0 for k in KINDS}
    order_viol = {"w_le_dm": 0, "dm_le_St": 0, "dmG_le_StG": 0}
    rows = []
    Mlat_arr = np.zeros(T)
    gn_arr = np.zeros(T)
    gdir_arr = np.zeros(T)
    last_cp = 0
    BLOCK = 20000
    pos = BLOCK
    Ub = Vb = Eb = None
    for t in range(1, T + 1):
        if pos >= BLOCK:  # draw the next BLOCK steps: directions, Beta(2, 2) norm factors, noise truncated to |e| < 3
            Ub = rng.standard_normal((BLOCK, V.DIM))
            Vb = rng.beta(2.0, 2.0, BLOCK)
            Eb = rng.standard_normal(BLOCK) * V.SIGMA
            bad = np.abs(Eb) >= 3.0
            while bad.any():
                Eb[bad] = rng.standard_normal(int(bad.sum())) * V.SIGMA
                bad = np.abs(Eb) >= 3.0
            pos = 0
        u = Ub[pos]
        u = u / math.sqrt(float(u @ u))
        Xt = (2.7 + 0.3 * Vb[pos]) * u
        yt = float(Xt @ V.XDAG) + Eb[pos]
        pos += 1
        g = Xt * (float(Xt @ x) - yt) + V.LAM_RIDGE * x
        gs[t - 1] = g
        gn2 = float(g @ g)
        gn = math.sqrt(gn2)
        eta = 2.0 / (V.M2 * (t + 32.0))
        dprev = x - V.XSTAR
        Zprev = float(dprev @ dprev)
        grad = V.MU * dprev                      # grad F(x) = mu (x - x*) on the isotropic ridge
        kappa = 2.0 * eta * (float(grad @ dprev) - V.MU * Zprev)
        nse = -2.0 * eta * float((g - grad) @ dprev)
        a_t = 1.0 - 2.0 * V.MU * eta
        A *= a_t
        Dacc += eta * eta * gn2 / A
        c_t = 2.0 * V.MU * eta / A
        win_x[wpos] = x
        win_c[wpos] = c_t
        wpos = (wpos + 1) % (V.W_WINDOW + 1)
        nwin = min(nwin + 1, V.W_WINDOW + 1)
        y = x - eta * g
        nrm = math.sqrt(float(y @ y))
        xn = y * (V.RADIUS / nrm) if nrm > V.RADIUS else y
        P = float((y - V.XSTAR) @ (y - V.XSTAR)) - float((xn - V.XSTAR) @ (xn - V.XSTAR))
        sum_kp += (kappa + P) / A
        Y += nse / A
        x = xn
        xs[t] = x
        diff = x - V.XSTAR
        Zt = float(diff @ diff)
        led = A * (Z0 + Dacc - sum_kp + Y)
        ident_err = max(ident_err, abs(led - Zt) / max(Zt, 1e-300))
        Dt = V.R_STAR + Dacc
        Mlat = 2.0 * eta * math.sqrt(Zprev) / A
        gdir = abs(float(g @ dprev)) / math.sqrt(Zprev) if Zprev > 0 else 0.0
        clock_lat += Mlat * Mlat * gn2
        wx = win_x[:nwin]
        dwin = np.sqrt(((wx - x) ** 2).sum(axis=1))
        cwin = win_c[:nwin].copy()
        Mlat_arr[t - 1] = Mlat
        gn_arr[t - 1] = gn
        gdir_arr[t - 1] = gdir
        for k in KINDS:
            M = 2.0 * eta * math.sqrt(R[k]) / A
            clock_hat[k] += M * M * gn2
            rec[k].add(M, gn)
            Uk = rec[k].U(A, Dt, dwin, cwin, R[k], t)
            Rn = V.R_STAR if not math.isfinite(Uk) else min(V.R_STAR, A * (Dt + Uk))
            R[k] = max(Rn, 0.0)
            if Zt > R[k]:
                cover_viol[k] += 1
        if R["w"] > R["dm"] * (1 + 1e-12):
            order_viol["w_le_dm"] += 1
        if R["dm"] > R["St"] * (1 + 1e-12):
            order_viol["dm_le_St"] += 1
        if R["dmG"] > R["StG"] * (1 + 1e-12):
            order_viol["dmG_le_StG"] += 1
        if t in cps:
            row = {"t": t, "Z": Zt, "logA": math.log(A), "elapsed_s": time.time() - t0, "env": {}}
            blk = slice(last_cp, t)
            for k in KINDS:
                lat[k].add_batch(Mlat_arr[blk], gn_arr[blk])
                drc[k].add_batch(Mlat_arr[blk], gdir_arr[blk])
            last_cp = t
            for k in KINDS:
                U = R[k] / A - Dt
                Ul = lat[k].U(A, Dt, dwin, cwin, Rlast_lat[k], t)
                Rlast_lat[k] = min(V.R_STAR, A * (Dt + Ul))
                Ud = drc[k].U(A, Dt, dwin, cwin, Rlast_lat[k], t)
                comp = {"init": A * (V.R_STAR - Z0), "curvature_projection": A * sum_kp,
                        "substitution": A * (U - Ul), "directional": A * (Ul - Ud), "boundary": A * (Ud - Y)}
                gap = R[k] - Zt
                if not all(math.isfinite(v) for v in comp.values()):
                    comp = {key: (v if math.isfinite(v) else None) for key, v in comp.items()}
                    closure = None
                else:
                    closure = abs(sum(comp.values()) - gap) / max(abs(gap), 1e-300)
                row["env"][k] = {"R": R[k], "R_latent": Rlast_lat[k], "R_latent_directional": min(V.R_STAR, A * (Dt + Ud)),
                                 "components": comp, "closure_rel_err": closure,
                                 "sqrt_rhobar": math.sqrt(clock_hat[k] / clock_lat) if clock_lat > 0 else None,
                                 "U_over_Ulat": U / Ul if (math.isfinite(Ul) and Ul > 0) else None}
            rows.append(row)
            if smoke or t >= 1000:
                print(f"[seed {seed}] t={t} {time.time() - t0:.0f}s Z={Zt:.3e} " +
                      " ".join(f"{k}={R[k]:.4g}" for k in KINDS), flush=True)
    xbar = np.cumsum(xs[1:], axis=0) / np.arange(1, T + 1)[:, None]
    cand = CC.run_candidate(xs[:T], gs, V.MU, V.G, np.zeros(V.DIM), V.RADIUS, checkpoints(T),
                            alpha=V.ALPHA, outputs={"last": xs[1:], "avg": xbar}, xstar=V.XSTAR)
    zbar = {r["t"]: float(np.sum((xbar[r["t"] - 1] - V.XSTAR) ** 2)) for r in cand["rows"]}
    by_t = {r["t"]: r for r in cand["rows"]}
    for row in rows:
        c = by_t.get(row["t"])
        if c is not None:
            row["candidate"] = {**c, "Z_avg": zbar[row["t"]]}
    meas = {"T": T, "seed": seed, "identity_max_rel_err": ident_err, "coverage_violations": cover_viol,
            "order_violations_all_t": order_viol, "candidate_exact_coverage": cand["exact_coverage"],
            "candidate_ball_covered_all_checkpoints": all(r.get("xstar_in_ball", True) for r in cand["rows"]),
            "final": rows[-1], "wall_s": time.time() - t0}
    return {"cell_id": f"ridge_T{T}_seed{seed}",
            "config": {"T": T, "seed": seed, "protocol": "arXiv:2610.23570 Sec. 5.1", "R0": "R_star",
                       "weights": "scale-free", "substrate": "synthetic_ridge_d5"},
            "measurements": meas, "trajectory": rows, "wall_s": time.time() - t0, "exit_status": "ok"}


def aggregate():
    def rows(arm):
        path = RES / f"{EID}_per_cell.{arm}.jsonl"
        if not path.is_file():
            path = RES / STORED_ROWS[arm]
        return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]

    arms = {"t1e6": rows("t1e6"), "t1e7": rows("t1e7")}
    out = {"experiment_id": EID, "printed": PRINTED, "arms": {}}
    for arm, rs in arms.items():
        T = rs[0]["config"]["T"]
        cps = [t for t in (1000, 10000, 100000, 1000000, 10000000) if t <= T]
        at = {t: [next(x for x in r["trajectory"] if x["t"] == t) for r in rs] for t in cps}
        med = {t: {k: float(np.median([x["env"][k]["R"] for x in at[t]])) for k in KINDS} for t in cps}
        shares = {k: [x["env"][k]["components"]["substitution"] / (x["env"][k]["R"] - x["Z"])
                      for r in rs for x in r["trajectory"] if x["t"] >= 10000] for k in KINDS}
        out["arms"][arm] = {
            "runs": len(rs), "T": T, "seeds": sorted(r["config"]["seed"] for r in rs),
            "median_R": med,
            "median_Z": {t: float(np.median([x["Z"] for x in at[t]])) for t in cps},
            "departure_from_print": {t: {k: med[t][k] / PRINTED[k.rstrip("G")][t] - 1
                                         for k in KINDS} for t in cps},
            "order_violations": sum(sum(r["measurements"]["order_violations_all_t"].values()) for r in rs),
            "coverage_violations": sum(sum(r["measurements"]["coverage_violations"].values()) for r in rs),
            "xstar_in_C_t_all_runs": all(r["measurements"]["candidate_exact_coverage"]["xstar_in_C_t_all_t"] for r in rs),
            "closure_max_rel_err": max(x["env"][k]["closure_rel_err"] for r in rs for x in r["trajectory"] for k in KINDS),
            "identity_max_rel_err": max(r["measurements"]["identity_max_rel_err"] for r in rs),
            "substitution_share_from_1e4": {k: {"min": min(v), "median": float(np.median(v)),
                                                "below_0.8": sum(s < 0.8 for s in v), "count": len(v)}
                                            for k, v in shares.items()},
            "certificate_below_Rw_all_checkpoints_from_1e3": all(
                x["candidate"]["cert_last"] < x["env"]["w"]["R"] for r in rs for x in r["trajectory"]
                if x["t"] >= 1000 and "candidate" in x),
            "median_Rw_over_certificate": {t: float(np.median([x["env"]["w"]["R"] / x["candidate"]["cert_last"] for x in at[t]]))
                                           for t in cps},
        }
    (RES / f"{EID}_results.json").write_text(json.dumps(out, indent=1))
    print(f"wrote {RES / f'{EID}_results.json'}")


def _seeds(spec):
    out = []
    for part in spec.split(","):
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--T", type=int, default=1_000_000)
    ap.add_argument("--seeds", default="0-19")
    ap.add_argument("--workers", type=int, default=int(os.environ.get("N_CPUS", "1")))
    ap.add_argument("--arm", default=None)
    ap.add_argument("--mode", choices=("full", "smoke"), default="full")
    ap.add_argument("--no-persist", action="store_true")
    ap.add_argument("--aggregate", action="store_true")
    a = ap.parse_args()
    if a.aggregate:
        aggregate()
        return
    if a.arm is not None and not re.fullmatch(r"[a-z0-9][a-z0-9_]{0,31}", a.arm):
        ap.error(f"--arm {a.arm!r}: an arm name is 1 to 32 lowercase letters, digits or underscores, and starts with a letter or a digit")
    smoke = a.mode == "smoke"
    seeds = _seeds(a.seeds)
    cells = []

    def persist():
        if not a.no_persist:
            res = persist_per_cell(EID, PID, cells, RES, mode="smoke" if smoke else "production", arm=a.arm,
                                   substrate="synthetic_ridge_d5")
            print(f"persisted {res.row_count} rows to {res.local_path}", flush=True)

    if a.workers > 1 and len(seeds) > 1:
        import multiprocessing as mp
        with mp.get_context("fork").Pool(min(a.workers, len(seeds))) as pool:
            for cell in pool.imap_unordered(_run_one, [(s, a.T, smoke) for s in seeds]):
                cells.append(cell)
                persist()
    else:
        for s in seeds:
            cells.append(run_seed(s, a.T, smoke))
            persist()


def _run_one(args):
    return run_seed(*args)


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
