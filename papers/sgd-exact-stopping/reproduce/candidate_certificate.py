"""Candidate-indexed certificate for stochastic-gradient runs.

For a candidate optimum c, X_s(c) = mu ||q_s - c||^2 - <q_s - c, g_s> has conditional mean at most zero at
c = x* under the restricted secant inequality. With the predictable cap B_s = G_s (||q_s - c_hat|| + r_hat),
Y_s = X_s / B_s >= -1 at c = x*, and the mixture over Fan bets
K_t(c) = sum_k p_k exp(l_k sum_s Y_s(c) - psi_E(l_k) sum_s Y_s(c)^2) is a supermartingale there.
C_t = {c in the region : K_t(c) < 1/alpha} holds x* at every t with probability at least 1 - alpha.

sum_s Y_s(c) is an isotropic quadratic around c1; sum_s Y_s(c)^2 is bounded on spheres around c1 from
O(d^2) moment sums (stats). The certified radius uses the per-cell lower bound scan_rigorous (cells
[r_j, r_{j+1}] with r_0 = 0), which bounds C_t inside B(c1, r_max) exactly.

run_candidate runs the certificate along a recorded trajectory, with the rigorous radius at each checkpoint
and, when x* is given, an exact coverage record.
"""

from __future__ import annotations

import numpy as np

lk = 0.99 * 2.0 ** (-np.arange(60) / 2.0)
pk = 1.0 / ((np.arange(60) + 1) * (np.arange(60) + 2))
psiE = -np.log1p(-lk) - lk
logp = np.log(pk)


def stats(q, g, B, mu):
    iB = 1 / B
    iB2 = iB * iB
    W = iB.sum()
    P = iB @ q
    Q = iB @ g
    c1 = (2 * mu * P - Q) / (2 * mu * W)
    a = mu * np.sum((q - c1) ** 2, 1) - np.sum((q - c1) * g, 1)
    gam = g - 2 * mu * (q - c1)
    M = (gam * iB2[:, None]).T @ gam
    return dict(
        mu=mu,
        W=W,
        c1=c1,
        S1min=np.sum(a * iB),
        A0=np.sum(a * a * iB2),
        A1=np.sum(a * iB2),
        A2=np.sum(iB2),
        va=(a * iB2) @ gam,
        vb=iB2 @ gam,
        lmax=np.linalg.eigvalsh(M)[-1],
        q=q,
        g=g,
        B=B,
    )


def base(S, r):
    r2 = r * r
    mu = S["mu"]
    return S["A0"] + 2 * mu * r2 * S["A1"] + mu * mu * r2 * r2 * S["A2"]


def vnorm(S, r):
    return np.linalg.norm(
        S["va"][None, :] + S["mu"] * (r * r)[:, None] * S["vb"][None, :], axis=1
    )


def logK_from(s1, s2):
    e = logp[None, :] + lk[None, :] * s1[:, None] - psiE[None, :] * s2[:, None]
    m = e.max(1)
    return m + np.log(np.exp(e - m[:, None]).sum(1))


def logKlow(S, r):
    r = np.atleast_1d(np.asarray(r, float))
    s1 = S["S1min"] + S["mu"] * S["W"] * r * r
    s2 = base(S, r) + 2 * r * vnorm(S, r) + r * r * S["lmax"]
    return logK_from(s1, s2)


def logK_true(S, c):
    X = S["mu"] * np.sum((S["q"] - c) ** 2, 1) - np.sum((S["q"] - c) * S["g"], 1)
    Y = X / S["B"]
    return logK_from(np.array([Y.sum()]), np.array([np.sum(Y * Y)]))[0]


def scan_rigorous(S, R, thr, n=4000):
    """Per-cell lower bound on [r_j, r_{j+1}] with r_0 = 0: the S1 term is increasing in r;
    base(r) is convex in u = r^2 and ||va + mu u vb|| is convex in u, so both are bounded by
    their endpoint maxima; 2r and r^2 lmax by the right endpoint. Returns the right end of the
    last cell whose bound is < thr (R if the last cell fails, 0 never)."""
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


def checkpoints_log(T, n=25, start=10):
    return sorted(
        {
            int(v)
            for v in np.unique(np.logspace(np.log10(start), np.log10(T), n).astype(int))
        }
    )


def run_candidate(
    q,
    g,
    mu,
    G,
    c0,
    r0,
    checkpoints,
    alpha=0.05,
    outputs=None,
    xstar=None,
    chunk=200_000,
):
    """Run the certificate over query points q[s] and gradients g[s] (s = 0..T-1).

    G is a scalar or an array of predictable gradient bounds G_s. The region starts at B(c0, r0), which
    must hold x*, and is replaced by B(c1, r_max) at a checkpoint when r_max < r_hat. outputs maps a
    name to an array p[t] (t = 1..T, index t - 1) of output points certified at each checkpoint.
    Returns per-checkpoint rows and, when xstar is given, the exact coverage record: whether x* lies
    in C_t at every step t <= T, and the first step at which it does not.
    """
    T, d = q.shape
    thr = float(np.log(1.0 / alpha))
    Gs = np.full(T, float(G)) if np.isscalar(G) else np.asarray(G, float)
    cps = set(checkpoints)
    c_hat = np.asarray(c0, float).copy()
    r_hat = float(r0)
    B = np.empty(T)
    reg_c = np.empty((T, d))
    reg_r = np.empty(T)
    rows = []
    for t in range(T):
        reg_c[t] = c_hat
        reg_r[t] = r_hat
        B[t] = Gs[t] * (np.linalg.norm(q[t] - c_hat) + r_hat)
        tt = t + 1
        if tt in cps:
            S = stats(q[:tt], g[:tt], B[:tt], mu)
            c1 = S["c1"]
            R = r_hat + float(np.linalg.norm(c1 - c_hat))
            rmax = float(scan_rigorous(S, R, thr))
            row = {
                "t": tt,
                "rmax": rmax,
                "r_hat": r_hat,
                "c1_to_c_hat": float(np.linalg.norm(c1 - c_hat)),
            }
            for name, p in (outputs or {}).items():
                pt = p[tt - 1]
                row[f"cert_{name}"] = float(
                    min(
                        (np.linalg.norm(pt - c1) + rmax) ** 2,
                        (np.linalg.norm(pt - c_hat) + r_hat) ** 2,
                    )
                )
            if xstar is not None:
                row["xstar_in_ball"] = bool(np.linalg.norm(xstar - c1) <= rmax + 1e-12)
            rows.append(row)
            if rmax < r_hat:
                c_hat, r_hat = c1.copy(), rmax
    out = {"rows": rows, "final_c_hat": c_hat.tolist(), "final_r_hat": r_hat}
    if xstar is not None:
        X = mu * np.sum((q - xstar) ** 2, axis=1) - np.sum((q - xstar) * g, axis=1)
        Y = X / B
        in_region = np.linalg.norm(reg_c - xstar, axis=1) <= reg_r + 1e-12
        s1 = np.cumsum(Y)
        s2 = np.cumsum(Y * Y)
        first_bad = None
        for a in range(0, T, chunk):
            lK = logK_from(s1[a : a + chunk], s2[a : a + chunk])
            bad = (lK >= thr) | ~in_region[a : a + chunk]
            if bad.any():
                first_bad = int(a + np.nonzero(bad)[0][0] + 1)
                break
        out["exact_coverage"] = {
            "xstar_in_C_t_all_t": first_bad is None,
            "first_exclusion_t": first_bad,
            "min_Y_xstar": float(Y.min()),
        }
    return out


def stats_examples(q, grads, B, mu, W, P, Q):
    """stats() over one increment per example gradient: step s contributes the rows of grads(s), all drawn
    at the query point q[s] with the cap B[s]. W, P and Q are the first-pass sums over the same increments."""
    d = q.shape[1]
    c1 = (2 * mu * P - Q) / (2 * mu * W)
    S1 = A0 = A1 = A2 = 0.0
    va = np.zeros(d)
    vb = np.zeros(d)
    M = np.zeros((d, d))
    for s in range(len(q)):
        gs = grads(s)
        iB = 1.0 / B[s]
        iB2 = iB * iB
        dq = q[s] - c1
        a = mu * float(dq @ dq) - gs @ dq
        gam = gs - 2 * mu * dq
        S1 += float(a.sum()) * iB
        A0 += float(a @ a) * iB2
        A1 += float(a.sum()) * iB2
        A2 += len(a) * iB2
        va += (a @ gam) * iB2
        vb += gam.sum(axis=0) * iB2
        M += (gam.T @ gam) * iB2
    return dict(
        mu=mu,
        W=W,
        c1=c1,
        S1min=S1,
        A0=A0,
        A1=A1,
        A2=A2,
        va=va,
        vb=vb,
        lmax=np.linalg.eigvalsh(M)[-1],
    )


def run_candidate_examples(
    q,
    grads,
    mu,
    G,
    c0,
    r0,
    checkpoints,
    alpha=0.05,
    outputs=None,
    xstar=None,
    chunk=200_000,
):
    """run_candidate with one increment per example gradient instead of one per step.

    grads(s) returns the per-example gradients of step s (b x d), all drawn at q[s], whose mean is the step's
    gradient. In the filtration that reveals the examples one at a time each is an increment, with the cap
    B_s of its step. The region is updated at checkpoints, which fall at step boundaries. The exact coverage
    record reports the step of the first excluding increment.
    """
    T, d = q.shape
    thr = float(np.log(1.0 / alpha))
    Gs = np.full(T, float(G)) if np.isscalar(G) else np.asarray(G, float)
    cps = set(checkpoints)
    c_hat = np.asarray(c0, float).copy()
    r_hat = float(r0)
    B = np.empty(T)
    reg_c = np.empty((T, d))
    reg_r = np.empty(T)
    W = 0.0
    P = np.zeros(d)
    Q = np.zeros(d)
    rows = []
    for t in range(T):
        reg_c[t] = c_hat
        reg_r[t] = r_hat
        B[t] = Gs[t] * (np.linalg.norm(q[t] - c_hat) + r_hat)
        gs = grads(t)
        W += len(gs) / B[t]
        P += len(gs) * q[t] / B[t]
        Q += gs.sum(axis=0) / B[t]
        tt = t + 1
        if tt in cps:
            S = stats_examples(q[:tt], grads, B[:tt], mu, W, P, Q)
            c1 = S["c1"]
            R = r_hat + float(np.linalg.norm(c1 - c_hat))
            rmax = float(scan_rigorous(S, R, thr))
            row = {
                "t": tt,
                "rmax": rmax,
                "r_hat": r_hat,
                "c1_to_c_hat": float(np.linalg.norm(c1 - c_hat)),
            }
            for name, p in (outputs or {}).items():
                pt = p[tt - 1]
                row[f"cert_{name}"] = float(
                    min(
                        (np.linalg.norm(pt - c1) + rmax) ** 2,
                        (np.linalg.norm(pt - c_hat) + r_hat) ** 2,
                    )
                )
            if xstar is not None:
                row["xstar_in_ball"] = bool(np.linalg.norm(xstar - c1) <= rmax + 1e-12)
            rows.append(row)
            if rmax < r_hat:
                c_hat, r_hat = c1.copy(), rmax
    out = {"rows": rows, "final_c_hat": c_hat.tolist(), "final_r_hat": r_hat}
    if xstar is not None:
        Ys, steps = [], []
        for s in range(T):
            dq = q[s] - xstar
            Ys.append((mu * float(dq @ dq) - grads(s) @ dq) / B[s])
            steps.append(np.full(len(Ys[-1]), s, dtype=np.int64))
        Y = np.concatenate(Ys)
        step_of = np.concatenate(steps)
        in_region = (np.linalg.norm(reg_c - xstar, axis=1) <= reg_r + 1e-12)[step_of]
        s1 = np.cumsum(Y)
        s2 = np.cumsum(Y * Y)
        first_bad = None
        for a in range(0, len(Y), chunk):
            lK = logK_from(s1[a : a + chunk], s2[a : a + chunk])
            bad = (lK >= thr) | ~in_region[a : a + chunk]
            if bad.any():
                first_bad = int(step_of[a + np.nonzero(bad)[0][0]] + 1)
                break
        out["exact_coverage"] = {
            "xstar_in_C_t_all_t": first_bad is None,
            "first_exclusion_t": first_bad,
            "min_Y_xstar": float(Y.min()),
            "n_increments": int(len(Y)),
        }
    return out
