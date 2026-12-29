"""The certificates of the distance on forest cover, in nats.

The runs are those of forest_cover_stopping.py, seed by seed: projected SGD on the hinge objective of forest cover with
mu = 0.1, alpha = 0.01 and stepsizes 2 / (mu (t + 1)).

Evidence. For a candidate x and a step s let Delta_s(x) = mu |q_s - x|^2 - <q_s - x, g>, with g a sampled gradient at the
query q_s. If x is the optimum, Delta_s(x) has conditional mean at most 0, and it is at least -c_s with
c_s = G |q_s - x| - mu |q_s - x|^2. The gradient's true law P_s is uniform over the rows, so the run's evidence against x,

    I_t(x) = b sum_{s <= t} KL_inf,s(x),   KL_inf,s(x) = max_{0 <= l <= 1/c_s} E_{P_s} log(1 + l Delta_s(x)),

can be computed. KL_inf,s(x) is the smallest relative entropy from P_s to a law under which x could be the optimum.

What is computed on each run:

(1) the evidence at the edge of every certificate: the least I_t(x) over the sphere of the certified radius about the
    iterate, at the last step and at the step where the certificate stops the run at a tolerance on the distance;
(2) the account of the candidate-indexed certificate at its edge x_e, the farthest point of its set from the iterate:
        I(x_e) = log(1/alpha) + KL(rho | pi) + closed form + wrong bets - luck,
    with rho the posterior over the bets at x_e;
(3) the least radius about x* at which I_t reaches kl(1 - beta, alpha), and the first step at which I_t reaches it on the
    sphere of a tolerance. A rule whose guarantee holds for every law under which strong convexity holds at one query at a
    time has collected this much evidence, on average over runs, against a fixed point that it rules out.

I_t is computed in two parts. Every step kept enters through its exact mean and a covariance taken from the nearest of a
grid of steps, in the approximation m^2 / (2 (v + m^2)). A stratified subsample of steps gives the exact KL_inf over all
rows, and the difference between the two on the subsample corrects the sum.

    python evidence_accounts.py --jobs b1:8200 b32:8200 b256:8200 b256:8201 b256:8202 b1024:8200 --workers 4 \
        --allow-download --out ../results/evidence_accounts.json
"""

from __future__ import annotations

import os

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"

import argparse
import json
import math
import multiprocessing
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

HERE = Path(__file__).resolve().parent
import adaptive_envelopes  # noqa: E402, F401
import candidate_certificate as CC  # noqa: E402
import certbench_shared  # noqa: E402, F401
import covertype_decomposition  # noqa: E402, F401
import forest_cover_stopping as F  # noqa: E402
import ridge_envelopes  # noqa: E402, F401
from certificate_ledger import HingePool  # noqa: E402

MU, ALPHA, T0, LEVEL = F.MU, F.ALPHA, F.T0, F.THRESHOLD
HORIZON = {"b1": (1, 1_000_000), "b32": (32, 312_500), "b256": (256, 39_063), "b1024": (1024, 9_766), "smoke": (4, 900)}
TOLERANCES = (0.5, 0.3, 0.2, 0.15, 0.1, 0.07, 0.05)
RULES = ("h", "eb", "recipe", "ours")
KEEP = 3000  # steps up to KEEP are all kept, later ones thin out so that a block is 1 / KEEP of the time


def kl(p: float, q: float) -> float:
    return p * math.log(p / q) + (1 - p) * math.log((1 - p) / (1 - q))


LIMITS = {"half": kl(0.5, ALPHA), "power95": kl(0.95, ALPHA), "valid": kl(1 - ALPHA, ALPHA), "log": LEVEL}


# ---------------------------------------------------------------------------------------------------------------------
# The run
# ---------------------------------------------------------------------------------------------------------------------


def follow(pool: HingePool, b: int, T: int, seed: int) -> dict:
    """The run of forest_cover_stopping.one_run with its draws, caps and distance certificates."""
    A, n, d, G = pool.A, pool.n, pool.d, pool.G
    rng = np.random.default_rng(seed)
    published, betting, ours = F.Published(b, G), F.Recipe(G, d), F.Candidate(MU, G, d, pool.radius)
    due_steps = np.union1d(F.grid(T, F.RATIO), F.grid(T, 1.025))
    due, k = int(due_steps[0]), 0
    q, idx = np.zeros((T + 1, d)), np.zeros((T, b), dtype=np.int32)
    value = {rule: np.full(T, np.inf) for rule in RULES}
    caps, lam_hat = np.zeros(T), np.zeros(T)
    block_q, block_g, x = [], [], np.zeros(d)
    for t in range(1, T + 1):
        eta = min((0.499 if t < T0 else 0.4999) / MU, 2.0 / (MU * (t + 1)))
        idx[t - 1] = rng.integers(0, n, size=b)
        rows = A[idx[t - 1]]
        gs = MU * x[None, :] - rows * ((rows @ x) <= 1.0)[:, None]
        gbar = gs.mean(axis=0) if b > 1 else gs[0]
        gn2 = float(gbar @ gbar)
        y = x - eta * gbar
        norm = math.sqrt(float(y @ y))
        x_next = y if norm <= pool.radius else y * (pool.radius / norm)
        block_q.append(x)
        block_g.append(gs)
        value["recipe"][t - 1] = betting.step(eta, gn2, x, x_next)
        if t >= T0:
            lam = gn2 if b == 1 else float(np.linalg.eigvalsh(gs.T @ gs / b)[-1])
            lam_hat[t - 1] = lam
            distance, _ = published.step(t, eta, gn2, lam)
            value["h"][t - 1], value["eb"][t - 1] = distance["h"], distance["eb"]
        if t == due:
            caps[t - len(block_q):t] = ours.add(np.array(block_q), np.concatenate(block_g), b)
            block_q, block_g = [], []
            value["ours"][t - 1] = ours.distance(x_next)
            k += 1
            due = int(due_steps[k]) if k < len(due_steps) else 0
        q[t] = x = x_next
    return dict(q=q, idx=idx, value=value, caps=caps, lam_hat=lam_hat, sums=ours.recenter(), codes=code_lengths(published))


def code_lengths(pub: F.Published) -> dict:
    """What the published boundaries spend on the level and on the codes of their clock and range, at the last step."""
    log2 = lambda v: math.log2(v) if v > 0 else 0.0  # noqa: E731
    code = lambda k: math.log((k + 1) * (k + 2))  # noqa: E731
    k_h = max(0, math.ceil(log2(pub.Wh) + 2 * pub.log2A))
    k_v, k_b = max(0, math.ceil(log2(pub.Web) + 2 * pub.log2A)), max(0, math.ceil(log2(pub.Bw) + pub.log2A))
    gamma = LEVEL + code(k_v) + code(k_b)
    head = pub.I0w + pub.Ng
    return dict(h=dict(level=LEVEL, clock=code(k_h), head_share=head / pub.Rh),
                eb=dict(level=LEVEL, clock=code(k_v), range=code(k_b), head_share=head / pub.Reb,
                        linear_share=2 * pub.Bw * gamma / pub.b / pub.Reb))


# ---------------------------------------------------------------------------------------------------------------------
# Evidence
# ---------------------------------------------------------------------------------------------------------------------


def kept_steps(T: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Kept steps (0-based) and the number of steps each stands for."""
    edges = [0]
    while edges[-1] < T:
        edges.append(min(T, edges[-1] + max(1, edges[-1] // KEEP)))
    edges = np.array(edges)
    length = np.diff(edges)
    return edges[:-1] + (rng.random(len(length)) * length).astype(int), length


def mean_gradients(pool: HingePool, queries: np.ndarray, block: int = 48) -> np.ndarray:
    out = np.empty_like(queries)
    for a in range(0, len(queries), block):
        Q = queries[a:a + block]
        active = (pool.A @ Q.T <= 1.0).astype(np.float64)
        out[a:a + block] = MU * Q - (pool.A.T @ active).T / pool.n
    return out


def covariance(pool: HingePool, q: np.ndarray) -> np.ndarray:
    rows = pool.A[pool.A @ q <= 1.0]
    mean = rows.sum(axis=0) / pool.n
    return rows.T @ rows / pool.n - np.outer(mean, mean)


class Evidence:
    """I_t(x) for any x, from the kept steps."""

    def __init__(self, pool: HingePool, q: np.ndarray, b: int, rng: np.random.Generator, n_cov: int = 90):
        T = len(q) - 1
        self.pool, self.b = pool, b
        self.step, self.weight = kept_steps(T, rng)
        self.q = q[self.step]
        self.g = mean_gradients(pool, self.q)
        at = np.unique(np.concatenate([np.round(np.geomspace(1, len(self.step), n_cov // 2)), np.linspace(1, len(self.step), n_cov // 2)]).astype(int)) - 1
        self.cov = np.stack([covariance(pool, self.q[i]) for i in at])
        cell = np.searchsorted((at[1:] + at[:-1]) / 2.0, np.arange(len(self.step)))
        self.cells = [(c, np.nonzero(cell == c)[0]) for c in range(len(at))]
        self.cells = [(c, slice(i[0], i[-1] + 1)) for c, i in self.cells if len(i)]

    def parts(self, x: np.ndarray, upto: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        dq = self.q[:upto] - x
        m = MU * np.einsum("ij,ij->i", dq, dq) - np.einsum("ij,ij->i", dq, self.g[:upto])
        cd = np.empty_like(dq)
        for c, s in self.cells:
            if s.start < upto:
                cd[s.start:min(s.stop, upto)] = dq[s.start:min(s.stop, upto)] @ self.cov[c]
        return dq, m, np.einsum("ij,ij->i", dq, cd), cd

    def count(self, t: int) -> int:
        """The number of kept steps whose block lies within the first t steps."""
        return int(np.searchsorted(np.cumsum(self.weight), t, side="right"))

    def total(self, x: np.ndarray, t: int, grad: bool = False):
        upto = max(self.count(t), 1)
        dq, m, v, cd = self.parts(x, upto)
        w = self.b * self.weight[:upto]
        mp, s = np.maximum(m, 0.0), v + m * m + 1e-300
        value = float(w @ (mp * mp / (2.0 * s)))
        if not grad:
            return value
        dm, dv = w * mp * v / s**2, -w * mp * mp / (2.0 * s**2)
        return value, dm @ (self.g[:upto] - 2.0 * MU * dq) - 2.0 * (dv @ cd)

    def least(self, center: np.ndarray, radius: float, t: int, starts: np.ndarray, maxiter: int = 60) -> tuple[float, np.ndarray]:
        """The least evidence over the sphere, by descent from every start direction."""

        def f(y):
            size = np.linalg.norm(y)
            u = y / size
            value, gx = self.total(center + radius * u, t, grad=True)
            return value, radius / size * (gx - (gx @ u) * u)

        best = (np.inf, None)
        for start in starts:
            res = minimize(f, start / np.linalg.norm(start), jac=True, method="L-BFGS-B", options=dict(maxiter=maxiter))
            if res.fun < best[0]:
                best = (float(res.fun), center + radius * res.x / np.linalg.norm(res.x))
        return best


def kl_inf(delta: np.ndarray, floor: float) -> tuple[float, float]:
    """max over 0 <= l <= 1 / floor of the mean of log(1 + l delta), by Newton's method."""
    m = float(delta.mean())
    if m <= 0.0:
        return 0.0, 0.0
    top = (1.0 - 1e-12) / floor
    l = min(m / float(delta @ delta / len(delta)), 0.5 * top)
    for _ in range(50):
        z = delta / (1.0 + l * delta)
        first, second = float(z.mean()), float(z @ z) / len(z)
        new = min(max(l + first / second, 0.0), top)
        if abs(new - l) <= 1e-13 * l:
            l = new
            break
        l = new
    return float(np.log1p(l * delta).mean()), l


def exact_rows(ev: Evidence, points: dict[str, tuple[np.ndarray, int]], rng: np.random.Generator, size: int, bets=None, caps=None, x_bets=None):
    """The exact evidence at the points (each with its time t), and with bets the mean log factors at x_bets."""
    pool, out = ev.pool, {}
    Ax = {name: pool.A @ x for name, (x, _) in points.items()}
    cum = np.cumsum(ev.weight)
    cut = {name: ev.count(t) for name, (_, t) in points.items()}
    approx = {name: ev.parts(x, max(cut[name], 1)) for name, (x, _) in points.items()}
    strata = {}
    for name, c in cut.items():
        strata.setdefault(c, []).append(name)
    extra = None
    for c, names in strata.items():
        # a systematic sample of the c kept steps, with probability proportional to their weight
        total, m_size = cum[c - 1], min(size, c)
        ticks = (np.arange(m_size) + rng.random(m_size)) * total / m_size
        pick = np.minimum(np.searchsorted(cum[:c], ticks, side="right"), c - 1)
        rows = {name: np.zeros(m_size) for name in names}
        fine = np.zeros((m_size, len(bets))) if bets is not None and x_bets in names else None
        for a in range(0, m_size, 32):
            part = pick[a:a + 32]
            AQ = pool.A @ ev.q[part].T
            for j, s in enumerate(part):
                aq = AQ[:, j]
                active = aq <= 1.0
                for name in names:
                    dq = ev.q[s] - points[name][0]
                    r2 = float(dq @ dq)
                    delta = MU * r2 - MU * float(dq @ ev.q[s]) + (aq - Ax[name]) * active
                    rows[name][a + j], _ = kl_inf(delta, pool.G * math.sqrt(r2) - MU * r2)
                    if fine is not None and name == x_bets:
                        cap = caps[ev.step[s]]
                        for i, l in enumerate(bets):
                            fine[a + j, i] = np.log1p(l / cap * delta).mean()
        for name in names:
            _, m, v, _ = approx[name]
            near = np.maximum(m, 0.0)**2 / (2.0 * (v + m * m + 1e-300))
            whole = float(ev.b * (ev.weight[:c] @ near[:c]))
            diff = ev.b * total * (rows[name] - near[pick])
            out[name] = dict(evidence=whole + float(diff.mean()), quadratic=whole, correction_se=float(diff.std() / math.sqrt(m_size)))
        if fine is not None:
            _, m, v, _ = approx[x_bets]
            lam = np.array(bets)[None, :] / caps[ev.step[:c]][:, None]
            near = lam * m[:c, None] - 0.5 * lam**2 * (v + m * m)[:c, None]
            diff = ev.b * total * (fine - near[pick])
            extra = dict(mean_log=(ev.b * (ev.weight[:c] @ near)) + diff.mean(axis=0), se=diff.std(axis=0) / math.sqrt(m_size))
    return out, extra


# ---------------------------------------------------------------------------------------------------------------------
# The account of the candidate-indexed certificate at its edge
# ---------------------------------------------------------------------------------------------------------------------


def log_mixture(S: dict, x: np.ndarray, grad: bool = False):
    """log K_t(x) from the moment sums, with its gradient and the posterior over the bets."""
    m, z = S["mu"], x - S["c1"]
    z2, Mz, vz = float(z @ z), S["M"] @ z, float(S["vb"] @ z)
    s1 = S["S1min"] + m * S["W"] * z2
    s2 = S["A0"] + 2 * float(S["va"] @ z) + float(z @ Mz) + 2 * m * z2 * (S["A1"] + vz) + m * m * z2 * z2 * S["A2"]
    e = CC.logp + CC.lk * s1 - CC.psiE * s2
    top = e.max()
    rho = np.exp(e - top)
    value = top + math.log(rho.sum())
    rho /= rho.sum()
    if not grad:
        return value, rho, s1, s2
    d1 = 2 * m * S["W"] * z
    d2 = 2 * S["va"] + 2 * Mz + 4 * m * (S["A1"] + vz) * z + 2 * m * z2 * S["vb"] + 4 * m * m * z2 * S["A2"] * z
    return value, float(rho @ CC.lk) * d1 - float(rho @ CC.psiE) * d2


def farthest(S: dict, p: np.ndarray, outer: float, starts: np.ndarray) -> np.ndarray:
    """The farthest point from p with log K below the level, by ascent from every start direction."""

    def reach(u):
        grid = np.linspace(outer * 1.05, 0.0, 400)
        prev = grid[0]
        for r in grid:
            if log_mixture(S, p + r * u)[0] < LEVEL:
                lo, hi = r, prev
                for _ in range(60):
                    mid = 0.5 * (lo + hi)
                    lo, hi = (mid, hi) if log_mixture(S, p + mid * u)[0] < LEVEL else (lo, mid)
                return lo
            prev = r
        return 0.0

    def f(y):
        size = np.linalg.norm(y)
        u = y / size
        r = reach(u)
        if r <= 0.0:
            return 0.0, np.zeros_like(y)
        _, g = log_mixture(S, p + r * u, grad=True)
        slope = float(g @ u)
        dr = -r * (g - slope * u) / slope
        return -r / outer, -(dr / size) / outer

    best = (0.0, None)
    for start in starts:
        res = minimize(f, start / np.linalg.norm(start), jac=True, method="L-BFGS-B", options=dict(maxiter=80))
        u = res.x / np.linalg.norm(res.x)
        r = reach(u)
        if r > best[0]:
            best = (r, p + r * u)
    return best[1]


def realized(pool: HingePool, run: dict, x: np.ndarray, bets: np.ndarray, block: int = 200_000) -> dict:
    """The two sums and the log factors of the drawn gradients at x."""
    q, idx, caps = run["q"][:-1], run["idx"], run["caps"]
    T, b = idx.shape
    s1 = s2 = 0.0
    logs, low = np.zeros(len(bets)), np.inf
    per = max(1, block // b)
    for a in range(0, T, per):
        Q = q[a:a + per]
        rows = pool.A[idx[a:a + per].ravel()].reshape(len(Q), b, -1)
        aq = np.einsum("sbd,sd->sb", rows, Q)
        dq = Q - x
        delta = (MU * np.einsum("ij,ij->i", dq, dq) - MU * np.einsum("ij,ij->i", dq, Q))[:, None] + np.einsum("sbd,sd->sb", rows, dq) * (aq <= 1.0)
        Y = (delta / caps[a:a + per, None]).ravel()
        s1, s2, low = s1 + float(Y.sum()), s2 + float(Y @ Y), min(low, float(Y.min()))
        logs += np.array([np.log1p(l * Y).sum() for l in bets])
    return dict(s1=s1, s2=s2, logs=logs, min_increment=low)


def account(pool: HingePool, run: dict, ev: Evidence, starts: np.ndarray, rng: np.random.Generator, size: int) -> dict:
    T = len(run["caps"])
    S, p = run["sums"], run["q"][T]
    S = dict(S, M=run["M"])
    outer = math.sqrt(run["value"]["ours"][T - 1])
    x_e = farthest(S, p, outer, np.vstack([S["c1"] - p, starts]))
    value, rho, s1, s2 = log_mixture(S, x_e)
    use = np.nonzero(rho > 1e-7)[0]
    bets, r = CC.lk[use], rho[use] / rho[use].sum()
    got = realized(pool, run, x_e, bets)
    rows, extra = exact_rows(ev, {"edge": (x_e, T)}, rng, size, bets=bets, caps=run["caps"], x_bets="edge")
    info = rows["edge"]["evidence"]
    closed = got["logs"] - (bets * got["s1"] - CC.psiE[use] * got["s2"])
    luck = got["logs"] - extra["mean_log"]
    terms = dict(level=LEVEL, excess=value - LEVEL, code=float(r @ np.log(r / CC.pk[use])), closed_form=float(r @ closed),
                 wrong_bets=float(r @ (info - extra["mean_log"])), minus_luck=-float(r @ luck))
    dq, m, v, _ = ev.parts(x_e, len(ev.step))
    lam = float(r @ bets) / run["caps"][ev.step]
    single = float(ev.b * (ev.weight @ (lam * m)))**2 / (2 * float(ev.b * (ev.weight @ (lam**2 * (v + m * m)))))
    return dict(radius=float(np.linalg.norm(x_e - p)), shell_radius=outer, evidence=info, quadratic=rows["edge"]["quadratic"],
                correction_se=rows["edge"]["correction_se"], terms=terms, terms_sum=sum(terms.values()),
                realized_vs_moment_sums=[abs(got["s1"] - s1) / max(abs(s1), 1e-300), abs(got["s2"] - s2) / s2],
                min_increment=got["min_increment"], best_bet=float(bets[np.argmax(r)]), posterior_top=float(r.max()), n_bets=int(len(use)),
                mean_log_se=[float(v) for v in extra["se"]], evidence_of_these_weights=single,
                luck_sd=math.sqrt(float(ev.b * (ev.weight @ (lam**2 * v)))),
                distance_to_optimum=float(np.linalg.norm(x_e - pool.xstar)))


# ---------------------------------------------------------------------------------------------------------------------


def limit_radius(ev: Evidence, xstar: np.ndarray, t: int, need: float, starts: np.ndarray, guess: float) -> float:
    lo, hi = 0.0, guess
    while ev.least(xstar, hi, t, starts)[0] < need:
        lo, hi = hi, 2 * hi
    for _ in range(14):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if ev.least(xstar, mid, t, starts)[0] < need else (lo, mid)
    return hi


def limit_stop(ev: Evidence, xstar: np.ndarray, T: int, radius: float, need: float, starts: np.ndarray) -> int:
    if ev.least(xstar, radius, T, starts)[0] < need:
        return 0
    lo, hi = 0, T
    while hi - lo > max(1, 0.002 * hi):
        mid = (lo + hi) // 2
        lo, hi = (lo, mid) if ev.least(xstar, radius, mid, starts)[0] >= need else (mid, hi)
    return hi


def one_job(job: tuple) -> dict:
    folder, arm, seed, size = job
    b, T = HORIZON[arm]
    clock = time.time()
    pool = HingePool(np.load(Path(folder) / "rows.npy", mmap_mode="r"), MU, np.load(Path(folder) / "xstar.npy"), "covertype")
    ours_sums = {}
    original = F.Candidate.recenter

    def keep(self):
        out = original(self)
        ours_sums["M"] = self.M.copy()
        return out

    F.Candidate.recenter = keep
    run = follow(pool, b, T, seed)
    run["M"] = ours_sums["M"]
    t_run = time.time() - clock
    rng = np.random.default_rng([268, seed, b])
    ev = Evidence(pool, run["q"], b, rng)
    t_ev = time.time() - clock
    cov = covariance(pool, pool.xstar)
    w, V = np.linalg.eigh(cov)
    starts = np.vstack([V[:, -1], -V[:, -1], V[:, -2], -V[:, -2], rng.standard_normal((2, pool.d))])
    truth = np.linalg.norm(run["q"][1:] - pool.xstar, axis=1)
    out = dict(arm=arm, b=b, T=T, seed=seed, G=pool.G, top_variance=float(w[-1]), trace=float(w.sum()), kept=len(ev.step),
               mean_top_eigenvalue_hat=float(run["lam_hat"][T // 2:].mean()), truth=float(truth[-1]),
               certified={r: math.sqrt(run["value"][r][T - 1]) for r in RULES}, limits=LIMITS, codes=run["codes"])
    points = {}
    for rule in RULES:
        value, x = ev.least(run["q"][T], out["certified"][rule], T, starts)
        points[f"end_{rule}"] = (x, T)
    value, x = ev.least(run["q"][T], float(truth[-1]), T, starts)
    out["evidence_at_truth_radius"] = value
    out["stops"] = {}
    for tol in TOLERANCES:
        row = {"truth": int(np.argmax(truth <= tol) + 1) if (truth <= tol).any() else 0}
        for rule in RULES:
            hit = run["value"][rule] <= tol * tol
            row[rule] = int(np.argmax(hit) + 1) if hit.any() else 0
            if row[rule]:
                _, x = ev.least(run["q"][row[rule]], tol, row[rule], starts)
                points[f"stop_{tol}_{rule}"] = (x, row[rule])
        for name in ("half", "valid"):
            row[f"limit_{name}"] = limit_stop(ev, pool.xstar, T, tol, LIMITS[name], starts[:2])
        row["limit_two_point"] = limit_stop(ev, pool.xstar, T, 2 * tol, LIMITS["valid"], starts[:2])
        out["stops"][str(tol)] = row
    guess = math.sqrt(2 * w[-1] * LEVEL / (T * b)) / MU
    out["limit_radius"] = {name: limit_radius(ev, pool.xstar, T, need, starts[:2], guess) for name, need in LIMITS.items()}
    t_search = time.time() - clock
    rows, _ = exact_rows(ev, points, rng, size)
    out["evidence"] = rows
    out["account"] = account(pool, run, ev, starts, rng, size)
    out["seconds"] = dict(run=round(t_run, 1), means=round(t_ev, 1), search=round(t_search, 1), all=round(time.time() - clock, 1))
    print(f"{arm} seed {seed}: {out['seconds']}", flush=True)
    return out


def smoke_rows(n: int = 4000, d: int = 6) -> np.ndarray:
    rng = np.random.default_rng(1)
    X = np.column_stack([rng.standard_normal((n, d - 1)) * np.linspace(0.5, 1.5, d - 1), np.ones(n)])
    y = np.where(X @ rng.standard_normal(d) + rng.standard_normal(n) > 0, 1.0, -1.0)
    return X * y[:, None]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--jobs", nargs="+", default=["b256:8200"])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--size", type=int, default=600, help="steps in the exact subsample")
    ap.add_argument("--allow-download", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="a small synthetic pool, for a check of the code in seconds")
    ap.add_argument("--out", type=Path, default=HERE / "evidence_accounts.json")
    args = ap.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        if args.smoke:
            rows = smoke_rows()
            xstar, gap = covertype_decomposition.solve_hinge_xstar(rows, MU, "smoke")
            np.save(Path(tmp) / "rows.npy", rows)
            np.save(Path(tmp) / "xstar.npy", xstar)
            print(json.dumps(one_job((tmp, "smoke", 1, 200)), indent=1))
            return
        source = F.prepare(Path(tmp), args.allow_download)
        print("ready", source, flush=True)
        jobs = [(tmp, j.split(":")[0], int(j.split(":")[1]), args.size) for j in args.jobs]
        done = []
        with multiprocessing.get_context("spawn").Pool(args.workers) as workers:
            for res in workers.imap_unordered(one_job, jobs):
                done.append(res)
                args.out.parent.mkdir(parents=True, exist_ok=True)
                args.out.write_text(json.dumps(dict(source=source, alpha=ALPHA, mu=MU, runs=done), indent=1) + "\n")


if __name__ == "__main__":
    main()
