"""How early each certificate stops projected SGD on forest cover: the stopping step at every tolerance.

The runs follow the forest-cover protocol of arXiv:2608.25551: the hinge objective with mu = 0.1 on the 581,012 rows,
projected SGD with stepsizes 2 / (mu (t + 1)), level alpha = 0.01, and a budget of 10^7 gradient evaluations.

A certificate that holds at every step at once gives a stopping rule: stop at the first step at which it is at most the
tolerance. Two errors are certified.

    distance        |x_{t+1} - x*|^2, the squared distance of the iterate. Rules: the empirical-Bernstein, sub-Gaussian
                    and worst-case certificates of arXiv:2608.25551 (eb, h, wc), the betting envelope of
                    arXiv:2610.23570 (recipe), and the candidate-indexed certificate (ours).
    suboptimality   f(average) - f(x*). Rules: the three averaged-side certificates of arXiv:2608.25551 for its average
                    with weights s (eb, h, wc), and the candidate-indexed certificate for the average with weights
                    1 / Lambda_s (ours).

The published rules and the recipe's are evaluated at every step. The candidate-indexed certificates are evaluated at
every step up to 1 / (RATIO - 1) and then on a grid with ratio RATIO, so a stop comes at most one grid step late.
Their moment sums are kept as running sums (class Candidate), and the region is updated at every evaluation.

The arm b256_long follows one run of b = 256 to 3.2 x 10^8 gradient evaluations and the worst-case certificates, which
read the data only through G, to 2 x 10^9.

    python forest_cover_stopping.py --arms b32 b256 --results results
"""

from __future__ import annotations

import os

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import argparse
import json
import math
import multiprocessing
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import adaptive_envelopes as V  # noqa: E402
import candidate_certificate as CC  # noqa: E402
from certificate_ledger import HingePool, eb_B_abs, eb_B_ratio, stitched_H_abs, stitched_H_ratio  # noqa: E402
from ridge_envelopes import Sums, _bet_logW  # noqa: E402

MU, ALPHA, T0 = 0.1, 0.01, 4
R_PRIOR = 8.0 / MU
ARMS = {"b1": (1, 10_000_000), "b32": (32, 312_500), "b256": (256, 39_063), "b1024": (1024, 9_766),
        "b256_long": (256, 1_250_000)}
SEEDS = (8200, 8201, 8202, 8203, 8204)
RATIO = 1.002
WORST_CASE_STEPS = 8_000_000
THRESHOLD = math.log(1.0 / ALPHA)


def tolerance_grid(high: int, low: int, per_decade: int = 40) -> np.ndarray:
    """Powers of ten from 10^high down to 10^low, per_decade to the decade, and the round numbers between them."""
    powers = 10.0 ** (np.arange(low * per_decade, high * per_decade + 1) / per_decade)
    rounds = [v * 10.0**k for k in range(low, high) for v in (1, 1.5, 2, 3, 5, 7)] + [10.0**high]
    values = np.sort(np.concatenate([powers, rounds]))[::-1]
    return values[np.append(True, values[:-1] / values[1:] > 1 + 1e-9)]


TOLERANCES = {"distance": tolerance_grid(2, -5), "suboptimality": tolerance_grid(1, -6)}


class First:
    """The first step at which a bound is at most each tolerance (0: not within the run)."""

    def __init__(self, tolerances: np.ndarray):
        self.tol = [float(v) for v in tolerances] + [-math.inf]
        self.at = [0] * len(tolerances)
        self.k = 0

    def see(self, t: int, value: float) -> None:
        while value <= self.tol[self.k]:
            self.at[self.k] = t
            self.k += 1


class Published:
    """The three distance certificates and the three averaged-side certificates of arXiv:2608.25551, one step at a time.

    The updates are those of certificate_ledger.run_ledger, with the terms that only its slack ledger reads left out.
    """

    def __init__(self, b: int, G: float, level: float = ALPHA):
        self.b, self.G, self.level = b, G, level
        self.log2A, self.I0w, self.Ng, self.Nwc = 0.0, R_PRIOR, 0.0, 0.0
        self.Rh = self.Reb = self.Rwc = self.Rh2 = self.Reb2 = self.Rwc2 = R_PRIOR
        self.Wh = self.Web = self.Wwc = self.Bw = self.Wh2 = self.Web2 = self.Wwc2 = self.Bw2 = 0.0
        self.S = self.sub_g = self.Vh = self.Veb = self.Vwc = self.Bsub = 0.0
        self.init = 0.25 * MU * T0 * (T0 - 1.0) * R_PRIOR

    def step(self, t: int, eta: float, gn2: float, lam: float) -> tuple[dict, dict]:
        b, G, level = self.b, self.G, self.level
        s2, a, e2 = G * G, 1.0 - 2.0 * MU * eta, eta * eta
        a2, v = a * a, s2 / b * e2
        self.log2A -= math.log2(a)
        self.I0w *= a
        self.Ng = a * self.Ng + e2 * gn2
        self.Nwc = a * self.Nwc + e2 * s2
        self.Wh = a2 * self.Wh + v * self.Rh
        self.Web = a2 * self.Web + 4.0 * b * e2 * lam * self.Reb
        self.Wwc = a2 * self.Wwc + v * self.Rwc
        self.Bw = max(a * self.Bw, 2.0 * G * eta * math.sqrt(max(self.Reb, 0.0)))
        self.Wh2 = a2 * self.Wh2 + v * self.Rh2
        self.Web2 = a2 * self.Web2 + 4.0 * b * e2 * lam * self.Reb2
        self.Wwc2 = a2 * self.Wwc2 + v * self.Rwc2
        self.Bw2 = max(a * self.Bw2, 2.0 * G * eta * math.sqrt(max(self.Reb2, 0.0)))
        self.S += t
        self.sub_g += gn2 / MU
        self.Vh += s2 / b * t * t * self.Rh2
        self.Veb += b * t * t * lam * self.Reb2
        self.Vwc += s2 / b * t * t * self.Rwc2
        self.Bsub = max(self.Bsub, G * t * math.sqrt(max(self.Reb2, 0.0)))
        head, L = self.I0w + self.Ng, self.log2A
        self.Rh = head + 4.0 * stitched_H_ratio(self.Wh, L, level)
        self.Reb = head + eb_B_ratio(self.Web, self.Bw, L, b, level)
        self.Rwc = self.I0w + self.Nwc + 4.0 * stitched_H_ratio(self.Wwc, L, level)
        self.Rh2 = head + 4.0 * stitched_H_ratio(self.Wh2, L, level / 2)
        self.Reb2 = head + eb_B_ratio(self.Web2, self.Bw2, L, b, level / 2)
        self.Rwc2 = self.I0w + self.Nwc + 4.0 * stitched_H_ratio(self.Wwc2, L, level / 2)
        sub = {"eb": (self.sub_g + self.init + eb_B_abs(self.Veb, self.Bsub, level / 2) / b) / self.S,
               "h": (self.sub_g + self.init + 2.0 * stitched_H_abs(self.Vh, level / 2)) / self.S,
               "wc": ((t - T0 + 1.0) * s2 / MU + self.init + 2.0 * stitched_H_abs(self.Vwc, level / 2)) / self.S}
        return {"eb": self.Reb, "h": self.Rh, "wc": self.Rwc}, sub


class Recipe:
    """The betting envelope of arXiv:2610.23570, one step at a time (covertype_candidate.recipe_envelopes, kind "w").

    log W is convex and increasing in the candidate value z, so Newton's method started right of the root decreases to
    it. The iteration starts from the envelope of the step before; bet_root takes over where the start is inadmissible.
    """

    BAND = 120

    def __init__(self, G: float, d: int):
        V.G, V.G2, V.R_STAR, V.ALPHA, V.LOG20 = G, G * G, R_PRIOR, ALPHA, THRESHOLD
        V.LAMBAR = 0.38 / G
        V.LAMS = V.LAMBAR / V.RG ** (V.KIDX + 0.5)
        self.logp, self.tail, _ = V.howard_weights("scalefree")
        self.sums = Sums("w", self.logp, self.tail)
        self.R, self.A, self.acc = R_PRIOR, 1.0, 0.0
        self.win_x, self.win_c = np.zeros((V.W_WINDOW + 1, d)), np.zeros(V.W_WINDOW + 1)
        self.n = self.pos = 0
        self.powers_at, self.powers = None, None

    def step(self, eta: float, gn2: float, x: np.ndarray, x_next: np.ndarray) -> float:
        self.A *= 1.0 - 2.0 * MU * eta
        self.acc += eta * eta * gn2 / self.A
        self.win_x[self.pos], self.win_c[self.pos] = x, 2.0 * MU * eta / self.A
        self.pos = (self.pos + 1) % (V.W_WINDOW + 1)
        self.n = min(self.n + 1, V.W_WINDOW + 1)
        diff = self.win_x[:self.n] - x_next
        dwin, cwin = np.sqrt(np.einsum("ij,ij->i", diff, diff)), self.win_c[:self.n]
        self.sums.add(2.0 * eta * math.sqrt(self.R) / self.A, math.sqrt(gn2))
        self.R = max(min(R_PRIOR, self.root(dwin, cwin)), 0.0)
        return self.R

    def root(self, dwin: np.ndarray, cwin: np.ndarray) -> float:
        k, S, A, Dt = self.sums.kmin, self.sums, self.A, R_PRIOR + self.acc
        if k >= S.n:
            return R_PRIOR
        lb, lr = S.lams[k:k + self.BAND], S.lams[k + self.BAND:]
        ab, ar = self.logp[k:k + self.BAND] - S.S[k:k + self.BAND], self.logp[k + self.BAND:] - S.S[k + self.BAND:]
        if self.powers_at != k:
            self.powers_at, self.powers = k, lb[:, None] ** np.arange(2, 11)[None, :]
        z = min(self.R, R_PRIOR)
        for _ in range(60):
            sz = math.sqrt(z)
            pos = np.maximum(sz - dwin, 0.0)
            cp, dcp = cwin * pos * pos, cwin * pos / sz
            top = float(lb[0] * cp.max())
            if top >= 1.0:
                break
            if top < 0.05:
                rows = cp[None, :] ** np.arange(1, 10)[:, None]
                H, dH = self.powers @ ((rows @ cp) / np.arange(2, 11)), self.powers @ (rows @ dcp)
            else:
                arg = lb[:, None] * cp[None, :]
                H, dH = (-np.log1p(-arg) - arg).sum(axis=1), lb * ((arg / (1.0 - arg)) @ dcp)
            x = z / A - Dt
            vb, vr = ab + lb * x + H, ar + lr * x
            m = max(float(vb.max()), float(vr.max()) if vr.size else -math.inf)
            eb, er = np.exp(vb - m), np.exp(vr - m)
            total = float(eb.sum() + er.sum()) + self.tail * math.exp(-m)
            h = m + math.log(total) - THRESHOLD
            step = h * total / float(eb @ (lb / A + dH) + (er @ lr) / A)
            if z >= R_PRIOR and h <= 0.0:
                return R_PRIOR
            z_new = min(z - step, R_PRIOR)
            if z_new <= 0.0:
                break
            if abs(z_new - z) <= 1e-12 * z:
                return z_new
            z = z_new
        z, _ = V.bet_root(_bet_logW(self.logp, S.lams, S.S, self.tail, k, A, Dt, dwin, cwin), self.R, self.sums.n)
        return z


class Candidate:
    """The candidate-indexed test, one increment per gradient evaluation, on running moment sums.

    The increment of a gradient g drawn at q is (m |q - x|^2 - <q - x, g>) / cap, with m = mu for the distance and
    m = mu / 2 for the suboptimality, and cap = G (|q - center| + radius) for the region in force. The sums are those of
    candidate_certificate.stats, kept around a moving reference point.
    """

    def __init__(self, m: float, G: float, d: int, radius: float):
        self.m, self.G, self.center, self.radius = m, G, np.zeros(d), radius
        self.ref = np.zeros(d)
        self.W = self.S1 = self.A0 = self.A1 = self.A2 = 0.0
        self.S1g, self.va, self.vb, self.M = np.zeros(d), np.zeros(d), np.zeros(d), np.zeros((d, d))

    def add(self, q: np.ndarray, g: np.ndarray, b: int) -> np.ndarray:
        """Add a block of steps under one region: queries q (steps x d) and gradients g (b per step). Returns the caps."""
        cap = self.G * (np.sqrt(np.einsum("ij,ij->i", q - self.center, q - self.center)) + self.radius)
        dq = q - self.ref
        i, square = 1.0 / cap, np.einsum("ij,ij->i", dq, dq)
        if b > 1:
            i, square, dq = np.repeat(i, b), np.repeat(square, b), np.repeat(dq, b, axis=0)
        a = (self.m * square - np.einsum("ij,ij->i", g, dq)) * i
        gam = (g - 2.0 * self.m * dq) * i[:, None]
        self.W += float(i.sum())
        self.S1 += float(a.sum())
        self.S1g += gam.sum(axis=0)
        self.A0 += float(a @ a)
        self.A1 += float(a @ i)
        self.A2 += float(i @ i)
        self.va += a @ gam
        self.vb += i @ gam
        self.M += gam.T @ gam
        return cap

    def recenter(self) -> dict:
        """Move the reference to the minimizer of the first sum and return the sums there."""
        m, W = self.m, self.W
        d0 = -self.S1g / (2.0 * m * W)
        rho, Md = m * float(d0 @ d0), self.M @ d0
        self.S1 += float(self.S1g @ d0) + rho * W
        self.A0 += float(d0 @ Md) + rho * rho * self.A2 + 2.0 * float(self.va @ d0) + 2.0 * rho * self.A1 + 2.0 * rho * float(self.vb @ d0)
        A1 = self.A1 + float(self.vb @ d0) + rho * self.A2
        self.va = self.va + Md + rho * self.vb + 2.0 * m * A1 * d0
        self.M = self.M + 2.0 * m * (np.outer(self.vb, d0) + np.outer(d0, self.vb)) + 4.0 * m * m * self.A2 * np.outer(d0, d0)
        self.vb = self.vb + 2.0 * m * self.A2 * d0
        self.A1, self.S1g, self.ref = A1, np.zeros_like(d0), self.ref + d0
        return dict(mu=m, W=W, c1=self.ref.copy(), S1min=self.S1, A0=self.A0, A1=self.A1, A2=self.A2, va=self.va, vb=self.vb,
                    lmax=float(np.linalg.eigvalsh(self.M)[-1]))

    def shrink(self, S: dict, radius: float) -> None:
        if radius < self.radius:
            self.center, self.radius = S["c1"].copy(), radius

    def distance(self, x: np.ndarray) -> float:
        """The certificate of |x - x*|^2; the region is then updated."""
        S = self.recenter()
        r = float(CC.scan_rigorous(S, self.radius + float(np.linalg.norm(S["c1"] - self.center)), THRESHOLD))
        value = min((np.linalg.norm(x - S["c1"]) + r) ** 2, (np.linalg.norm(x - self.center) + self.radius) ** 2)
        self.shrink(S, r)
        return float(value)

    def excess(self) -> float:
        """The certificate of the sum of (f(q) - f(x*)) / cap over the gradient evaluations; the region is then updated."""
        S = self.recenter()
        R = self.radius + float(np.linalg.norm(S["c1"] - self.center))
        edges = np.concatenate([[0.0], np.logspace(-7, math.log10(R + 1e-9), 4000)])
        lo, hi = edges[:-1], edges[1:]
        s1 = S["S1min"] + S["mu"] * S["W"] * lo * lo
        s2 = (np.maximum(CC.base(S, lo), CC.base(S, hi)) + 2.0 * hi * np.maximum(CC.vnorm(S, lo), CC.vnorm(S, hi))
              + hi * hi * S["lmax"])
        inside = np.nonzero(CC.logK_from(s1, s2) < THRESHOLD)[0]
        if len(inside) == 0:
            self.shrink(S, 0.0)
            return 0.0
        last = inside[-1] + 1
        self.shrink(S, float(hi[last - 1]))
        return float((mixture_root(s2[:last]) - s1[:last]).max())


def mixture_root(v: np.ndarray) -> np.ndarray:
    """sup{z : log sum_k pi_k exp(l_k z - phi(l_k) v) < log(1/alpha)}, entrywise.

    The left side is convex and increasing in z. Newton's method starts where one term alone reaches the level, which
    is right of the root, and decreases to it, so every iterate is an upper bound.
    """
    z = ((THRESHOLD - CC.logp[None, :] + CC.psiE[None, :] * v[:, None]) / CC.lk[None, :]).min(axis=1)
    for _ in range(100):
        e = CC.logp[None, :] + CC.lk[None, :] * z[:, None] - CC.psiE[None, :] * v[:, None]
        m = e.max(axis=1)
        w = np.exp(e - m[:, None])
        total = w.sum(axis=1)
        step = np.maximum((m + np.log(total) - THRESHOLD) * total / (w @ CC.lk), 0.0)
        z = z - step
        if (step <= 1e-12 * np.maximum(1.0, np.abs(z))).all():
            break
    return z


def grid(T: int, ratio: float) -> np.ndarray:
    """Every step up to 1 / (ratio - 1), then steps with the given ratio, and the last step."""
    dense = min(T, int(round(1.0 / (ratio - 1.0))))
    more = np.round(dense * ratio ** np.arange(1, math.ceil(math.log(max(T / dense, 1.0)) / math.log(ratio)) + 1)).astype(int)
    return np.unique(np.concatenate([np.arange(1, dense + 1), more[more <= T], [T]]))


def one_run(pool: HingePool, b: int, T: int, seed: int, recipe: bool = True) -> dict:
    start = time.time()
    A, n, d, G = pool.A, pool.n, pool.d, pool.G
    rng = np.random.default_rng(seed)
    published = Published(b, G)
    betting = Recipe(G, d) if recipe else None
    ours = {"distance": Candidate(MU, G, d, pool.radius), "suboptimality": Candidate(MU / 2, G, d, pool.radius)}
    rules = {"distance": ("truth", "eb", "h", "wc", "ours") + (("recipe",) if recipe else ()),
             "suboptimality": ("truth_source", "truth_ours", "eb", "h", "wc", "ours")}
    first = {side: {rule: First(TOLERANCES[side]) for rule in names} for side, names in rules.items()}
    see = lambda side, rule, t, value: first[side][rule].see(t, value)  # noqa: E731
    recorded = grid(T, 1.025)
    evaluate, record = np.union1d(grid(T, RATIO), recorded), set(recorded.tolist())
    due, k = int(evaluate[0]), 0
    eval_values = {side: np.zeros(len(evaluate)) for side in ours}
    x = np.zeros(d)
    src_sum, our_sum, our_weight = np.zeros(d), np.zeros(d), 0.0
    block_q, block_g, rows = [], [], []
    held = {"region_distance": True, "region_suboptimality": True, "distance": True, "suboptimality": True, "published": True}
    now = {"distance": {}, "suboptimality": {}}
    for t in range(1, T + 1):
        eta = min((0.499 if t < T0 else 0.4999) / MU, 2.0 / (MU * (t + 1)))
        rows_t = A[rng.integers(0, n, size=b)]
        gs = MU * x[None, :] - rows_t * ((rows_t @ x) <= 1.0)[:, None]
        gbar = gs.mean(axis=0) if b > 1 else gs[0]
        gn2 = float(gbar @ gbar)
        y = x - eta * gbar
        norm = math.sqrt(float(y @ y))
        x_next = y if norm <= pool.radius else y * (pool.radius / norm)
        block_q.append(x)
        block_g.append(gs)
        diff = x_next - pool.xstar
        Z = float(diff @ diff)
        see("distance", "truth", t, Z)
        if betting is not None:
            now["distance"]["recipe"] = R = betting.step(eta, gn2, x, x_next)
            see("distance", "recipe", t, R)
            held["published"] &= R >= Z
        if t >= T0:
            lam = gn2 if b == 1 else float(np.linalg.eigvalsh(gs.T @ gs / b)[-1])
            distance, sub = published.step(t, eta, gn2, lam)
            src_sum += t * x
            for rule in ("eb", "h", "wc"):
                see("distance", rule, t, distance[rule])
                see("suboptimality", rule, t, sub[rule])
            held["published"] &= distance["eb"] >= Z
            now["distance"].update(distance)
            now["suboptimality"].update(sub)
        if t == due:
            q, g = np.array(block_q), np.concatenate(block_g)
            block_q, block_g = [], []
            for side, test in ours.items():
                held["region_" + side] &= bool(np.linalg.norm(test.center - pool.xstar) <= test.radius + 1e-12)
                caps = test.add(q, g, b)
                if side == "suboptimality":
                    our_sum += b * ((1.0 / caps) @ q)
                    our_weight += b * float((1.0 / caps).sum())
            value = {"distance": ours["distance"].distance(x_next), "suboptimality": ours["suboptimality"].excess() / our_weight}
            held["distance"] &= value["distance"] >= Z
            for side in ours:
                see(side, "ours", t, value[side])
                eval_values[side][k] = now[side]["ours"] = value[side]
            if t in record:
                gap = lambda total, weight: pool.f(total / weight) - pool.f_star  # noqa: E731
                truth = gap(our_sum, our_weight)
                see("suboptimality", "truth_ours", t, truth)
                held["suboptimality"] &= value["suboptimality"] >= truth - 1e-11
                row = {"t": t, "Z": Z, "f_gap_ours": truth}
                if t >= T0:
                    row["f_gap_source"] = gap(src_sum, published.S)
                    see("suboptimality", "truth_source", t, row["f_gap_source"])
                row.update({f"{side}_{rule}": v for side in now for rule, v in now[side].items()})
                rows.append({key: v if key == "t" else float(f"{v:.7g}") for key, v in row.items()})
            k += 1
            due = int(evaluate[k]) if k < len(evaluate) else 0
        x = x_next
    at_stop = {}
    for side in ours:
        for rule in ("eb", "h", "wc", "recipe"):
            if rule in first[side]:
                stops = np.array(first[side][rule].at)
                last = np.maximum(np.searchsorted(evaluate, stops, side="right") - 1, 0)
                at_stop[f"{side}_{rule}"] = [float(f"{v:.6g}") if s else None for v, s in zip(eval_values[side][last], stops)]
    seconds = time.time() - start
    return dict(b=b, T=T, seed=seed, G=G, M=pool.M, n=n, first={side: {r: f.at for r, f in v.items()} for side, v in first.items()},
                ours_at_stop_of=at_stop, held={key: bool(v) for key, v in held.items()}, evaluations=len(evaluate), rows=rows, seconds=round(seconds, 1))


def worst_case(G: float, b: int, T: int) -> dict:
    """The first steps of the two worst-case certificates over a longer horizon: they read the data only through G."""
    bound = Published(b, G)
    first = {side: First(TOLERANCES[side]) for side in TOLERANCES}
    for t in range(T0, T + 1):
        distance, sub = bound.step(t, min(0.4999 / MU, 2.0 / (MU * (t + 1))), G * G, G * G / b)
        first["distance"].see(t, distance["wc"])
        first["suboptimality"].see(t, sub["wc"])
    return {side: f.at for side, f in first.items()}


def prepare(folder: Path, allow_download: bool) -> dict:
    """The signed and standardized rows and the certified minimizer, stored once for the workers to map."""
    import certbench_shared as cs
    import covertype_decomposition as cd
    rows = cs.load_covertype_signed(allow_download=allow_download, standardize="dense")
    xstar, gap = cd.solve_hinge_xstar(rows, MU, "covertype")
    np.save(folder / "rows.npy", rows)
    np.save(folder / "xstar.npy", xstar)
    return dict(duality_gap=float(gap), n=len(rows))


def _job(job: tuple) -> dict:
    arm, folder, b, T, seed = job
    pool = HingePool(np.load(Path(folder) / "rows.npy", mmap_mode="r"), MU, np.load(Path(folder) / "xstar.npy"), "covertype")
    if seed is None:
        return dict(arm=arm, b=b, T=T, seed=None, worst_case=worst_case(pool.G, b, T))
    out = dict(arm=arm, **one_run(pool, b, T, seed))
    print(f"{arm} seed {seed}: {out['seconds']:.0f} s, held {out['held']}", flush=True)
    return out


def jobs_of(arm: str, folder: Path) -> list[tuple]:
    b, T = ARMS[arm]
    if arm == "b256_long":
        return [(arm, str(folder), b, T, SEEDS[0]), (arm, str(folder), b, WORST_CASE_STEPS, None)]
    return [(arm, str(folder), b, T, seed) for seed in SEEDS]


def document(arm: str, runs: list[dict], planned: int, wall: float, source: dict) -> dict:
    meta = dict(arm=arm, alpha=ALPHA, mu=MU, t0=T0, r_prior=R_PRIOR, ratio=RATIO, finished=len(runs), planned=planned,
                wall_s=round(wall, 1), numpy=np.__version__, **source)
    order = sorted(runs, key=lambda r: (r["seed"] is None, r["seed"] or 0))
    return dict(meta=meta, tolerances={side: v.tolist() for side, v in TOLERANCES.items()}, runs=order)


def run_arms(arms: list[str], workers: int, store, allow_download: bool) -> None:
    """Run the arms, longest jobs first, and call store(arm, document) after every finished job."""
    start, runs = time.time(), {arm: [] for arm in arms}
    with tempfile.TemporaryDirectory() as tmp:
        source = prepare(Path(tmp), allow_download)
        print(f"rows and minimizer ready after {time.time() - start:.0f} s, duality gap {source['duality_gap']:.1e}", flush=True)
        jobs = {arm: jobs_of(arm, Path(tmp)) for arm in arms}
        order = sorted((job for batch in jobs.values() for job in batch), key=lambda job: -job[3] * (0.05 if job[4] is None else 1))
        with multiprocessing.get_context("spawn").Pool(workers) as pool:
            for run in pool.imap_unordered(_job, order):
                arm = run["arm"]
                runs[arm].append(run)
                store(arm, document(arm, runs[arm], len(jobs[arm]), time.time() - start, source))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--arms", nargs="+", choices=sorted(ARMS), default=sorted(ARMS))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--allow-download", action="store_true", help="let scikit-learn fetch forest cover")
    ap.add_argument("--results", type=Path, default=Path(__file__).resolve().parent.parent / "results")
    args = ap.parse_args()
    args.results.mkdir(parents=True, exist_ok=True)

    def store(arm: str, doc: dict) -> None:
        (args.results / f"forest_cover_stopping_{arm}.json").write_text(json.dumps(doc, separators=(",", ":")) + "\n")

    run_arms(args.arms, args.workers, store, args.allow_download)


if __name__ == "__main__":
    main()
