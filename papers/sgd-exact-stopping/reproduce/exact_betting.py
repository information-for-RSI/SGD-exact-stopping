"""The exact certificate of the paper's candidate-indexed (betting) test, per gradient evaluation.

The paper's candidate-indexed set at a checkpoint t is C_t = {c in D_{t-1} : K_t(c) < 1/alpha}, one increment
Y = (mu|q_s - c|^2 - <q_s - c, g>) / Lambda_s per example gradient g drawn at the query point q_s, the cap
Lambda_s = G (|q_s - c_hat| + r_hat) read from the region ball D = B(c_hat, r_hat) in force at step s, and
K_t(c) = sum_k p_k exp(l_k sum Y(c) - psi(l_k) sum Y(c)^2). The paper reports, for the last iterate p = x_{t+1},
min((|p - c1| + r_max)^2, (|p - c_hat| + r_hat)^2) with r_max from the paper's shell bound.

Both sums are exact functions of c from O(d^2) moment sums, because the quartic part is isotropic:
  sum Y(c)   = mu S0 |c|^2 + <H1, c> + K1,
  sum Y(c)^2 = mu^2 T0 |c|^4 + 2 mu |c|^2 (<H2, c> + K2) + c'M2 c + 2 <KH2, c> + KK2,
with h = g - 2 mu q and k = mu|q|^2 - <q, g> per example, and S0, H1, K1 summing 1/Lambda times 1, h, k and T0, H2,
K2, M2, KH2, KK2 summing 1/Lambda^2 times 1, h, k, h h', k h, k^2. So the exact supremum of |p - c|^2 over C_t is
bracketed: an upper bound over B(c1, r_max) intersected with the region (C_t lies in both), rays in the plane of p, c1
and c_hat; and a lower bound from exact-feasible points (exact log K and the region), rays in a Krylov subspace.

The run, the checkpoints (32 of the engine's), the region updates and the level reproduce
covertype_per_example.py and candidate_certificate.run_candidate_examples, so the reproduced paper value is checked
against the stored rows (results/forest_cover_per_example_per_cell.jsonl, cert_example).

Run surface:
  python exact_betting.py [--workers N] [--arm NAME] [--mode full|smoke] [--no-persist]

A full run without --arm rewrites results/exact_betting_per_cell.jsonl, which the notebooks read, after each finished
arm. Pass --no-persist to leave the stored file as it is.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from exact_certificate import ARMS, MU, RADIUS, build, replay  # noqa: E402
from exact_certificate_lib import _orth_basis, farthest_on_rays, sup_by_rays  # noqa: E402

ALPHA = 0.01  # the forest-cover level (covertype_candidate.ALPHA)

# candidate_certificate.py, verbatim: the mixture and the paper's shell bound
lk = 0.99 * 2.0 ** (-np.arange(60) / 2.0)
pk = 1.0 / ((np.arange(60) + 1) * (np.arange(60) + 2))
psiE = -np.log1p(-lk) - lk
logp = np.log(pk)


def base(S, r):
    r2 = r * r
    mu = S["mu"]
    return S["A0"] + 2 * mu * r2 * S["A1"] + mu * mu * r2 * r2 * S["A2"]


def vnorm(S, r):
    return np.linalg.norm(S["va"][None, :] + S["mu"] * (r * r)[:, None] * S["vb"][None, :], axis=1)


def logK_from(s1, s2):
    e = logp[None, :] + lk[None, :] * s1[:, None] - psiE[None, :] * s2[:, None]
    m = e.max(1)
    return m + np.log(np.exp(e - m[:, None]).sum(1))


def scan_rigorous(S, R, thr, n=4000):
    rg = np.concatenate([[0.0], np.logspace(-7, np.log10(R + 1e-9), n)])
    lo, hi = rg[:-1], rg[1:]
    s1 = S["S1min"] + S["mu"] * S["W"] * lo * lo
    bmax = np.maximum(base(S, lo), base(S, hi))
    vmax = np.maximum(vnorm(S, lo), vnorm(S, hi))
    s2 = bmax + 2 * hi * vmax + hi * hi * S["lmax"]
    bad = logK_from(s1, s2) < thr
    if bad.any():
        return hi[np.nonzero(bad)[0][-1]]
    return 0.0


class Sums:
    """Uncentered per-example moment sums (one increment per example gradient)."""

    def __init__(self, d):
        self.S0 = self.K1 = self.T0 = self.K2 = self.KK2 = 0.0
        self.H1, self.H2, self.KH2 = np.zeros(d), np.zeros(d), np.zeros(d)
        self.M2 = np.zeros((d, d))

    def add(self, q, gs, lam):
        h = gs - 2.0 * MU * q[None, :]
        k = MU * float(q @ q) - gs @ q
        i1, i2 = 1.0 / lam, 1.0 / (lam * lam)
        self.S0 += len(gs) * i1
        self.H1 += h.sum(axis=0) * i1
        self.K1 += float(k.sum()) * i1
        self.T0 += len(gs) * i2
        self.H2 += h.sum(axis=0) * i2
        self.K2 += float(k.sum()) * i2
        self.M2 += (h.T @ h) * i2
        self.KH2 += (k @ h) * i2
        self.KK2 += float(k @ k) * i2

    def centred(self):
        """The paper's stats() at c1, from the uncentered sums."""
        c1 = -self.H1 / (2.0 * MU * self.S0)
        n1 = float(c1 @ c1)
        S1min = MU * self.S0 * n1 + float(self.H1 @ c1) + self.K1
        A2 = self.T0
        A1 = MU * n1 * self.T0 + float(self.H2 @ c1) + self.K2
        A0 = ((MU * n1) ** 2 * self.T0 + 2 * MU * n1 * (float(self.H2 @ c1) + self.K2) + float(c1 @ self.M2 @ c1)
              + 2 * float(self.KH2 @ c1) + self.KK2)
        vb = self.H2 + 2 * MU * c1 * self.T0
        va = MU * n1 * self.H2 + self.M2 @ c1 + self.KH2 + 2 * MU * c1 * A1
        M = (self.M2 + 2 * MU * (np.outer(self.H2, c1) + np.outer(c1, self.H2))
             + 4 * MU * MU * self.T0 * np.outer(c1, c1))
        return {"mu": MU, "W": self.S0, "c1": c1, "S1min": S1min, "A0": A0, "A1": A1, "A2": A2, "va": va, "vb": vb,
                "lmax": float(np.linalg.eigvalsh(M)[-1]), "M": M}

    def logK(self, C):
        """Exact log K_t at the candidates C (rows)."""
        C = np.atleast_2d(C)
        cc = np.einsum("ij,ij->i", C, C)
        s1 = MU * self.S0 * cc + C @ self.H1 + self.K1
        s2 = (MU * MU * self.T0 * cc * cc + 2 * MU * cc * (C @ self.H2 + self.K2)
              + np.einsum("ij,jk,ik->i", C, self.M2, C) + 2 * (C @ self.KH2) + self.KK2)
        return logK_from(s1, s2)


def run_arm(arm: str, smoke: bool = False) -> dict:
    args = argparse.Namespace(arm=arm, smoke=smoke)
    kind, b, T, seed = ARMS[args.arm]
    if args.smoke:
        T = min(T, 600)
    t_start = time.time()
    sub, R0, prov = build(kind)
    d, G = sub.d, sub.G
    thr = math.log(1.0 / ALPHA)
    t0 = 4
    et = sorted(set(np.unique(np.geomspace(t0, T, 220).astype(int))) | {T})
    pick = sorted({int(v) for v in np.asarray(et)[np.unique(np.round(np.linspace(0, len(et) - 1, 32)).astype(int))]})
    reg = {"c": np.zeros(d), "r": float(RADIUS)}
    S = Sums(d)
    rows = []
    rng = np.random.default_rng(0)

    def on_sample(t, x, gs, x_next):
        lam = G * (float(np.linalg.norm(x - reg["c"])) + reg["r"])
        S.add(x, gs, lam)
        if t not in pick:
            return
        st = S.centred()
        c1 = st["c1"]
        c_hat, r_hat = reg["c"].copy(), reg["r"]
        Rscan = r_hat + float(np.linalg.norm(c1 - c_hat))
        rmax = float(scan_rigorous(st, Rscan, thr))
        p = x_next
        paper = min((float(np.linalg.norm(p - c1)) + rmax) ** 2, (float(np.linalg.norm(p - c_hat)) + r_hat) ** 2)
        # upper bound: sup over B(c1, rmax) and the region, rays in the plane of p, c1, c_hat
        Q = _orth_basis([c1 - p, c_hat - p], target=2)
        z1, zh = Q.T @ (c1 - p), Q.T @ (c_hat - p)

        def Fz_up(Z):
            a = np.einsum("ij,ij->i", Z - z1, Z - z1) - rmax * rmax
            bb = np.einsum("ij,ij->i", Z - zh, Z - zh) - r_hat * r_hat
            return np.maximum(a, bb)

        r_hi = float(np.linalg.norm(p - c_hat)) + r_hat
        ru, _ = sup_by_rays(Fz_up, Q.shape[1], r_hi, n_dirs=4000)
        upper = ru * ru if ru >= 0 else float("nan")
        # lower bound: exact log K and the region, rays in a Krylov subspace of M2
        ev, evec = np.linalg.eigh(S.M2)
        vecs = [c1 - p, c_hat - p, -p, st["va"], st["vb"], S.M2 @ (c1 - p)] + [evec[:, -j] for j in range(1, min(6, d) + 1)]
        K = _orth_basis(vecs)
        kd = K.shape[1]

        def Fz_lo(Z):
            C = p[None, :] + Z @ K.T
            F = S.logK(C) - thr
            out = np.einsum("ij,ij->i", C - c_hat[None, :], C - c_hat[None, :]) > r_hat * r_hat
            return np.where(out, np.maximum(F, 1.0), F)

        dirs = rng.standard_normal((1500, kd))
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
        rr = np.concatenate([farthest_on_rays(Fz_lo, dirs[i:i + 250], r_hi, n_scan=300, n_bis=50)
                             for i in range(0, len(dirs), 250)])
        j = int(np.argmax(rr))
        best_r, best_d = float(rr[j]), dirs[j]
        step = 0.3
        for _ in range(25):
            cand = best_d[None, :] + step * rng.standard_normal((50, kd))
            cand /= np.linalg.norm(cand, axis=1, keepdims=True)
            rc = farthest_on_rays(Fz_lo, cand, r_hi, n_scan=300, n_bis=50)
            jj = int(np.argmax(rc))
            if rc[jj] > best_r:
                best_r, best_d = float(rc[jj]), cand[jj]
            else:
                step *= 0.7
        lower = best_r * best_r if best_r >= 0 else float("nan")
        xs = sub.xstar
        rows.append({"t": t, "Z": float((x_next - xs) @ (x_next - xs)), "paper": paper, "rmax": rmax,
                     "r_hat": r_hat, "exact_upper": upper, "exact_lower": lower,
                     "logK_xstar": float(S.logK(xs[None, :])[0]),
                     "xstar_in_region": bool(np.linalg.norm(xs - c_hat) <= r_hat + 1e-12)})
        if rmax < reg["r"]:
            reg["c"], reg["r"] = c1.copy(), rmax

    def no_op(*a, **k):
        return None

    replay(sub, T, b, seed, R0, et, no_op, None, with_curv=False, on_sample=on_sample)
    out = {"arm": args.arm, "T": T, "b": b, "d": d, "G": G, "alpha": ALPHA, "wall_s": time.time() - t_start,
           "rows": rows}
    f = rows[-1]
    print(f"{args.arm}: t={f['t']} Z={f['Z']:.3e} paper={f['paper']:.3e} exact=[{f['exact_lower']:.3e}, "
          f"{f['exact_upper']:.3e}] logK(x*)={f['logK_xstar']:.2f} (thr {thr:.2f}) wall {out['wall_s']:.0f}s", flush=True)
    return {"cell_id": f"{arm}_T{T}_seed{seed}", "config": {"arm": arm, "b": b, "T": T, "seed": seed, "alpha": ALPHA},
            "exit_status": "ok", "measurements": {"d": d, "G": G, "horizon": f}, "wall_s": float(out["wall_s"]),
            "trajectory": rows}


EID, PID = "exact_betting", "certificate_slack"
RES = HERE.parent / "results"


def main():
    import os
    import re
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--arm", default=None, choices=["cov50k_b1", "cov_b256", "cov_b1024", "quad_b32"])
    ap.add_argument("--mode", choices=("full", "smoke"), default="full")
    ap.add_argument("--no-persist", action="store_true")
    a = ap.parse_args()
    smoke = a.mode == "smoke"
    names = [a.arm] if a.arm else ["cov_b1024", "cov_b256", "cov50k_b1"]
    from persist_rows import persist_per_cell
    cells = []

    def persist():
        if not a.no_persist:
            tok = a.arm if a.arm and re.fullmatch(r"[a-z0-9][a-z0-9_]{0,31}", a.arm) else None
            res = persist_per_cell(EID, PID, cells, RES, mode="smoke" if smoke else "production", arm=tok)
            print(f"persisted {res.row_count} rows to {res.local_path}", flush=True)

    if a.workers > 1 and len(names) > 1:
        import multiprocessing as mp
        with mp.get_context("fork").Pool(min(a.workers, len(names))) as pool:
            for cell in pool.imap_unordered(_run_one, [(n, smoke) for n in names]):
                cells.append(cell)
                persist()
    else:
        for n in names:
            cells.append(run_arm(n, smoke))
            persist()


def _run_one(args):
    return run_arm(*args)


if __name__ == "__main__":
    main()
