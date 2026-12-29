"""Float64 receipts for four strengthenings of the SGD stopping-certificate ledger.

The certificates are those of arXiv:2608.25551.  Each receipt checks one
result built on the exact ledger and prints PASS or FAIL.

  S1  The conservatism relation and its closure (the paper's appendix on
      the conservatism relation).  With latent ratios
      beta = 4 H_a(V)/(A Z), gamma = (initialization + curvature + projection)/Z,
      xi = Xbar/(A Z), and the exact clock ratio rhobar_w = Vhat/V, the
      ledger gives the exact relation
          rho = 1 + gamma - xi + c_m sqrt(rhobar_w) beta
      (c_m the stitching-index correction, computed exactly).  Closing it with
      rhobar_w -> rho yields the quadratic
          sqrt(rho_hat) = [ c_m beta + sqrt(c_m^2 beta^2 + 4(1+gamma-xi)) ] / 2 .
      The EXACT relation is checked to float64.  Where the boundary term
      dominates, the closure misses rho by the clock drift
      d = rho / rhobar_w, so the check is on rho_hat / (rho d): from t = 100
      its median must lie between 0.8 and 1.25, and 90% of its values within
      a factor 1.6 of 1.  On the logistic pool the median of rho_hat / rho
      must also lie between 0.8 and 1.3.  On the stored quadratic run
      rho_hat / rho ranges from 0.50 to 20.1.
  S2  The certificate-greedy stepsize admits a first-order-condition
      characterization.  A continuous (golden-section) minimizer of the
      predicted next EB envelope runs beside the 40-point log-grid greedy
      used in certificate_schedules, on the same seed.  Checked: (a) each
      run's stepsize decays with a log-log slope in (-1.15, -0.85) from
      t = 2000; (b) a closed-form rule, the first-order condition solved by
      four fixed-point steps on each of two branches and the best of four
      candidates on the exact predicted envelope, tracks the golden-section
      step: over 201 states from t = 500 the median ratio lies in
      (0.75, 1.30) and 90% of the ratios lie within a factor 1.6; (c) on the
      golden-section run the ledger identity holds to a relative error of
      1e-10 and the EB certificate covers Z_{t+1} at every checkpoint.  The
      two rules' stepsizes are not compared directly; the ratio of their
      final EB envelopes is recorded without a gate.
  S3  The general-weights leak identity: for ANY weights {w_s} and
      predictable steps {eta_s},
          sum w_s D_s = sum lambda_s Z_s - (w_t/(2 eta_t)) Z_{t+1}
                        + Ebar_w + (1/2) sum w_s eta_s ||g_s||^2
                        - sum w_s beta_s - sum (w_s/(2 eta_s)) P_s ,
      with leak  lambda_s = w_s(1 - mu eta_s)/(2 eta_s) - w_{s-1}/(2 eta_{s-1})
      (convention w_{t0-1}/(2 eta_{t0-1}) = 0).  Checked to float64 for
      three (w, eta) families; the Lacoste-Julien--Schmidt--Bach pair
      (w_s = s, eta_s = 2/(mu(s+1))) must give lambda_s = 0 for s > t0 and
      lambda_{t0} = mu t0 (t0-1)/4 (the paper's initialization term, exactly), and
      uniform weights must give the constant negative leak -mu/4 whose
      accumulated cost is the known log-factor of uniform averaging.
  S4  Terminal-term recovery: on an L-smooth strongly convex objective
      whose minimizer x* is interior to the projection ball (so grad f(x*) = 0),
      LB_t = ||grad f(x_{t+1})||^2 / L^2  satisfies 0 <= LB_t <= Z_{t+1},
      so  Uhat'_sub = Uhat_sub - (mu/(4 S_t)) t(t+1) LB_t  is again a
      valid upper confidence sequence and is pointwise tighter.  Checked:
      0 <= LB <= Z at every 40th step (100 states) of a separate
      4,000-step run; and at the main run's final checkpoint the recovered
      term, estimated as the terminal term times the median LB/Z of the
      separate run, lies strictly between 0 and the final gap of the
      averaged-side EB certificate (Ueb_sub minus f(xbar) - f*).  The
      improved certificate itself is not formed.

Run:  python sgd_certificate_strengthenings_receipts.py
Writes: sgd_certificate_strengthenings_receipts.json, beside this file
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from certificate_ledger import (  # noqa: E402
    LogisticPool, QuadraticSub, eb_B_ratio, run_ledger, sched_lsb,
    stitched_H_ratio,
)

OUT = Path(__file__).with_suffix(".json")
RESULTS: dict[str, dict] = {}
MU = 0.1


# ----------------------------------------------------------------------------
# S1 -- the conservatism relation and its closure
# ----------------------------------------------------------------------------

def receipt_S1(tag: str, sub, T: int = 40_000, b: int = 32,
               gate_closure: bool = False) -> None:
    run = run_ledger(sub, T=T, b=b, alpha=0.01, schedule=sched_lsb(MU), mu=MU,
                     seed=100 if "quad" in tag else 101, sub_side=False)
    ex = run.extras
    t, Z = run.t, run.Z_next
    Wh, Wh_lat, Xw, l2A = ex["Wh"], ex["Wh_lat"], ex["Xw"], ex["log2A"]
    rho = run.Uh / Z
    bnd_lat = np.array([4.0 * stitched_H_ratio(w, a, 0.01)
                        for w, a in zip(Wh_lat, l2A, strict=True)])
    bnd_obs = np.array([4.0 * stitched_H_ratio(w, a, 0.01)
                        for w, a in zip(Wh, l2A, strict=True)])
    beta = bnd_lat / Z
    gamma = (run.S_init + run.S_curv + run.S_proj) / Z
    xi = Xw / Z
    rhobar_w = Wh / Wh_lat                      # exact clock ratio Vhat/V
    c_m = bnd_obs / (np.sqrt(rhobar_w) * bnd_lat)   # exact stitching correction
    # (a) exact relation -- an identity, must hold at float64:
    rho_exact = 1.0 + gamma - xi + c_m * np.sqrt(rhobar_w) * beta
    e_exact = float(np.max(np.abs(rho_exact - rho) / rho))
    # (b) beta-dominant reduction: the closure, solved with rhobar_w -> rho,
    # must miss by exactly the clock drift d = rho / rhobar_w, i.e.
    # rho_hat / rho ~= d, since in the beta-dominant regime
    # rho ~= c_m beta sqrt(rhobar_w) and rho_hat ~= (c_m beta)^2.
    B = c_m * beta
    disc = B * B + 4.0 * (1.0 + gamma - xi)
    rho_hat = (0.5 * (B + np.sqrt(np.maximum(disc, 0.0)))) ** 2
    sel = t >= 100
    closure = rho_hat[sel] / rho[sel]
    drift = rho[sel] / rhobar_w[sel]
    red = closure / drift                        # should be ~1 when beta dominates
    beta_dom = (c_m * beta * np.sqrt(rhobar_w) / rho)[sel]  # boundary share of rho
    ok_a = e_exact < 1e-10
    ok_b = 0.8 < float(np.median(red)) < 1.25 and float(np.quantile(np.abs(np.log(red)), 0.9)) < math.log(1.6)
    ok = ok_a and ok_b
    res = {"pass": bool(ok), "exact_relation_max_relerr": e_exact,
           "reduction_ratio_median": float(np.median(red)),
           "reduction_ratio_q10_q90": [float(np.quantile(red, 0.1)),
                                        float(np.quantile(red, 0.9))],
           "closure_ratio_median": float(np.median(closure)),
           "closure_ratio_range": [float(closure.min()), float(closure.max())],
           "drift_range": [float(drift.min()), float(drift.max())],
           "beta_dominance_median": float(np.median(beta_dom)),
           "rho_range": [float(rho[sel].min()), float(rho[sel].max())]}
    if gate_closure:
        ok_c = 0.8 < float(np.median(closure)) < 1.3
        res["pass"] = bool(ok and ok_c)
        ok = res["pass"]
    RESULTS[f"S1_{tag}"] = res
    print(f"[S1 {tag}] exact relerr {e_exact:.2e}; reduction rho_hat/(rho*d) "
          f"median {np.median(red):.3f} [q10 {np.quantile(red,0.1):.3f}, "
          f"q90 {np.quantile(red,0.9):.3f}]; closure median "
          f"{np.median(closure):.3f} (drift {drift.min():.2f}-{drift.max():.2f}); "
          f"beta-dominance {np.median(beta_dom):.3f} -> {'PASS' if ok else 'FAIL'}")


# ----------------------------------------------------------------------------
# S2 -- greedy stepsize: continuous vs grid vs closed form
# ----------------------------------------------------------------------------

def golden_min(f, lo: float, hi: float, iters: int = 60) -> float:
    invphi = (math.sqrt(5.0) - 1.0) / 2.0
    a, b_ = lo, hi
    c = b_ - invphi * (b_ - a)
    d = a + invphi * (b_ - a)
    fc, fd = f(c), f(d)
    for _ in range(iters):
        if fc < fd:
            b_, d, fd = d, c, fc
            c = b_ - invphi * (b_ - a)
            fc = f(c)
        else:
            a, c, fc = c, d, fd
            d = a + invphi * (b_ - a)
            fd = f(d)
    return 0.5 * (a + b_)


def sched_cert_greedy_cont(mu, cap_frac=0.499):
    """Continuous certificate-greedy (golden-section over the same predictor)."""
    def f(t, st):
        cap = cap_frac / mu
        g2 = st.get("g2_hat")
        if g2 is None:
            return cap
        lam_hat = st.get("lam_hat", g2)
        alpha, b, R = st["alpha"], st["b"], st["R_eb"]
        Ng, Web, Bw, log2A, I0w, G = (st["Ng_eb"], st["Web"], st["Bw_eb"],
                                      st["log2A"], st["I0w_eb"], st["G"])
        def U_of(eta):
            a = 1.0 - 2.0 * mu * eta
            l2A = log2A - math.log2(a)
            Ng2 = a * Ng + eta * eta * g2
            Web2 = a * a * Web + 4.0 * b * eta * eta * lam_hat * R
            Bw2 = max(a * Bw, 2.0 * G * eta * math.sqrt(max(R, 0.0)))
            return a * I0w + Ng2 + eb_B_ratio(Web2, Bw2, l2A, b, alpha)
        return golden_min(U_of, cap * 1e-5, cap)
    return f


def closed_form_eta(st, mu: float) -> float:
    """Piecewise stationarity characterization of the greedy stepsize.

    The predicted envelope is smooth except at the range-term branch point
    eta_br where 2 G eta sqrt(R) = a(eta) Bw (i.e. the running range max
    switches from its frozen historical value to the new increment) and at
    the endpoints of the Gamma staircase, where it jumps up.  With Gamma
    held fixed, on each branch the first-order condition is
        eta [g2 + 4 lam R sqrt(Gam)/sqrt(S)]
          = mu (I0w + Ng) + 2 mu a Web sqrt(Gam)/(b sqrt(S)) + r(eta) ,
    with r = +2 mu Bw Gam / b on the frozen branch (d(a Bw)/deta = -2 mu Bw)
    and r = -2 G sqrt(R) Gam / b on the active branch.  The minimizer is a
    branch-interior FOC solution, the branch point, a staircase endpoint
    or the cap.  The candidate set {eta*_frozen clipped to its branch,
    eta*_active clipped to its branch, eta_br, cap} is evaluated on the
    exact predictor and the argmin returned.  The set omits the staircase
    endpoints, so the returned step can miss the exact minimum.
    (Generically the frozen branch wins: growing the range max is never
    worth it at one step.)
    """
    g2, lam_hat = st["g2_hat"], st["lam_hat"]
    alpha, b, R = st["alpha"], st["b"], st["R_eb"]
    Ng, Web, log2A, I0w, G = (st["Ng_eb"], st["Web"], st["log2A"],
                              st["I0w_eb"], st["G"])
    Bw = st["Bw_eb"]
    cap = 0.499 / mu
    sqR = math.sqrt(max(R, 0.0))

    def predictor(eta):
        a = 1.0 - 2.0 * mu * eta
        l2A = log2A - math.log2(a)
        Ng2 = a * Ng + eta * eta * g2
        Web2 = a * a * Web + 4.0 * b * eta * eta * lam_hat * R
        Bw2 = max(a * Bw, 2.0 * G * eta * sqR)
        return a * I0w + Ng2 + eb_B_ratio(Web2, Bw2, l2A, b, alpha)

    def foc(branch: str, eta0: float) -> float:
        eta = eta0
        for _ in range(4):
            a = max(1.0 - 2.0 * mu * eta, 1e-9)
            S = a * a * Web + 4.0 * b * eta * eta * lam_hat * R
            l2A_next = log2A - math.log2(a)
            log2V = (math.log2(S) + 2.0 * l2A_next) if S > 0 else 0.0
            k = max(0, math.ceil(log2V))
            Bw2 = max(a * Bw, 2.0 * G * eta * sqR)
            log2B = (math.log2(Bw2) + l2A_next) if Bw2 > 0 else 0.0
            ell = max(0, math.ceil(log2B))
            gam = (math.log(1.0 / alpha) + math.log((k + 1) * (k + 2))
                   + math.log((ell + 1) * (ell + 2)))
            sqG_over_sqS = math.sqrt(gam) / max(math.sqrt(S), 1e-300)
            num = mu * ((I0w + Ng) + 2.0 * a * Web * sqG_over_sqS / b)
            if branch == "active":
                num -= 2.0 * G * sqR * gam / b
            else:
                num += 2.0 * mu * Bw * gam / b
            den = g2 + 4.0 * lam_hat * R * sqG_over_sqS
            eta = min(cap, max(1e-12, num / den))
        return eta

    # branch point: 2 G eta sqrt(R) = (1 - 2 mu eta) Bw
    eta_br = (Bw / (2.0 * G * sqR + 2.0 * mu * Bw)
              if (G * sqR + mu * Bw) > 0 else cap)
    eta_br = min(cap, max(1e-12, eta_br))
    cands = []
    ef = foc("frozen", min(eta_br, cap) * 0.5)
    cands.append(min(ef, eta_br))
    ea = foc("active", min(cap, max(eta_br, 1e-12) * 2.0))
    cands.append(min(cap, max(ea, eta_br)))
    cands.extend([eta_br, cap])
    vals = [predictor(e) for e in cands]
    return cands[int(np.argmin(vals))]


def receipt_S2(tag: str, sub, T: int = 20_000, b: int = 32) -> None:
    from certificate_ledger import sched_cert_greedy

    run_grid = run_ledger(sub, T=T, b=b, alpha=0.01,
                          schedule=sched_cert_greedy(MU), mu=MU, seed=42)
    run_cont = run_ledger(sub, T=T, b=b, alpha=0.01,
                          schedule=sched_cert_greedy_cont(MU), mu=MU, seed=42)
    late_g = run_grid.t >= 2000
    late_c = run_cont.t >= 2000
    slope_g = float(np.polyfit(np.log(run_grid.t[late_g]),
                               np.log(run_grid.eta[late_g]), 1)[0])
    slope_c = float(np.polyfit(np.log(run_cont.t[late_c]),
                               np.log(run_cont.eta[late_c]), 1)[0])
    # pointwise: corrected FOC vs golden optimum on the SAME states
    records = {"cf": [], "opt": [], "t": []}
    base = sched_cert_greedy_cont(MU)

    def recording(t, st):
        eta_opt = base(t, st)
        if st.get("g2_hat") is not None and t % 97 == 0:
            records["cf"].append(closed_form_eta(st, MU))
            records["opt"].append(eta_opt)
            records["t"].append(t)
        return eta_opt

    run_ledger(sub, T=T, b=b, alpha=0.01, schedule=recording, mu=MU, seed=42)
    cf, opt, tt = (np.array(records[k]) for k in ("cf", "opt", "t"))
    m = tt >= 500
    cf_ratio = cf[m] / opt[m]
    env_ratio = float(run_cont.Ueb[-1] / run_grid.Ueb[-1])
    ok = (-1.15 < slope_g < -0.85 and -1.15 < slope_c < -0.85
          and 0.75 < float(np.median(cf_ratio)) < 1.30
          and float(np.quantile(np.abs(np.log(cf_ratio)), 0.9)) < math.log(1.6)
          and run_cont.ident_max_relerr < 1e-10
          and float(np.mean(run_cont.Z_next <= run_cont.Ueb)) == 1.0)
    RESULTS[f"S2_{tag}"] = {
        "pass": bool(ok), "slope_grid": slope_g, "slope_cont": slope_c,
        "closed_form_over_optimum": [float(cf_ratio.min()),
                                     float(np.median(cf_ratio)),
                                     float(cf_ratio.max())],
        "final_env_cont_over_grid_myopia": env_ratio,
        "coverage": float(np.mean(run_cont.Z_next <= run_cont.Ueb))}
    print(f"[S2 {tag}] slopes grid {slope_g:.3f} cont {slope_c:.3f}; "
          f"FOC/optimum median {np.median(cf_ratio):.3f} "
          f"[{cf_ratio.min():.3f},{cf_ratio.max():.3f}]; myopia env ratio "
          f"{env_ratio:.2f} -> {'PASS' if ok else 'FAIL'}")


# ----------------------------------------------------------------------------
# S3 -- general-weights leak identity
# ----------------------------------------------------------------------------

def receipt_S3(tag: str, sub, T: int = 2000, b: int = 8) -> None:
    """Run SGD once (eta = 2/(mu(t+1))), replay the leak identity for three
    weight families against directly-accumulated sums."""
    rng = np.random.default_rng(3003)
    mu = MU
    t0 = 4
    x = np.zeros(sub.d)
    xstar, fstar = sub.xstar, sub.f_star
    rows = []
    for t in range(1, T + 1):
        eta = 2.0 / (mu * (t + 1))
        gs = sub.sample_grads(x, b, rng)
        gbar = gs.mean(axis=0)
        if t >= t0:
            Zt = float((x - xstar) @ (x - xstar))
            direction = xstar - x
            f_x, dirgrad = sub.f_and_dirgrad(x, direction)
            D_t = f_x - fstar
            Bgm = fstar - f_x - dirgrad
            beta_t = Bgm - 0.5 * mu * Zt
            noise = float(direction @ gbar) - dirgrad
            y = x - eta * gbar
            x_next = sub.project(y)
            P_t = (float((y - xstar) @ (y - xstar))
                   - float((x_next - xstar) @ (x_next - xstar)))
            rows.append((t, eta, Zt, D_t, beta_t, noise,
                         float(gbar @ gbar), P_t))
            x = x_next
        else:
            x = sub.project(x - eta * gbar)
    Zfinal = float((x - xstar) @ (x - xstar))

    fams = {"lsb_w=s": lambda t: float(t),
            "uniform_w=1": lambda t: 1.0,
            "quadratic_w=s^2": lambda t: float(t * t)}
    errs, leaks = {}, {}
    for name, wfun in fams.items():
        lhs = sum(wfun(t) * D for t, _, _, D, _, _, _, _ in rows)
        prev_half = 0.0
        rhs = 0.0
        lam_list = []
        for (t, eta, Zt, D, bta, noise, g2, P) in rows:
            half = wfun(t) / (2.0 * eta)
            lam = half * (1.0 - mu * eta) - prev_half
            lam_list.append(lam)
            rhs += (lam * Zt + wfun(t) * noise + 0.5 * wfun(t) * eta * g2
                    - wfun(t) * bta - half * P)
            prev_half = half
        rhs -= prev_half * Zfinal  # terminal -(w_T/(2 eta_T)) Z_{T+1}
        errs[name] = abs(lhs - rhs) / max(abs(lhs), 1e-30)
        leaks[name] = lam_list
    # structural checks on the leaks
    lsb = np.array(leaks["lsb_w=s"])
    ok_lsb = (abs(lsb[0] - mu * 4 * 3 / 4.0) < 1e-12
              and float(np.max(np.abs(lsb[1:]))) < 1e-9)
    uni = np.array(leaks["uniform_w=1"])
    ok_uni = float(np.max(np.abs(uni[1:] + mu / 4.0))) < 1e-12
    ok = all(e < 1e-10 for e in errs.values()) and ok_lsb and ok_uni
    RESULTS[f"S3_{tag}"] = {
        "pass": bool(ok), "identity_relerr": {k: float(v) for k, v in errs.items()},
        "lsb_leak_max_abs_after_t0": float(np.max(np.abs(lsb[1:]))),
        "lsb_leak_t0": float(lsb[0]), "uniform_leak_value": float(np.median(uni[1:]))}
    print(f"[S3 {tag}] identity relerr "
          + " ".join(f"{k}:{v:.1e}" for k, v in errs.items())
          + f"; LSB leak after t0 {np.max(np.abs(lsb[1:])):.1e} "
          f"(t0 term {lsb[0]:.6f} vs mu t0(t0-1)/4 = {mu*4*3/4.0:.6f}); "
          f"uniform leak {np.median(uni[1:]):.6f} (= -mu/4 = {-mu/4.0}) -> "
          f"{'PASS' if ok else 'FAIL'}")


# ----------------------------------------------------------------------------
# S4 -- terminal-term recovery on a smooth pool
# ----------------------------------------------------------------------------

def receipt_S4(tag: str, T: int = 20_000, b: int = 32) -> None:
    sub = LogisticPool(n=2000, d=15, mu=MU, seed=3, radius=math.sqrt(2.0 / MU))
    # smoothness constant of the pool objective: mu + lam_max(A'A)/(4n)
    L = MU + float(np.linalg.eigvalsh(sub.A.T @ sub.A).max()) / (4.0 * sub.n)
    run = run_ledger(sub, T=T, b=b, alpha=0.01, schedule=sched_lsb(MU), mu=MU,
                     seed=11, sub_side=True)
    # replay iterates? cheaper: rerun recording ||grad f(x_{t+1})|| at ckpts
    # via a wrapper substrate is invasive; instead verify the LB property on
    # an independent short run with explicit tracking:
    rng = np.random.default_rng(44)
    x = np.zeros(sub.d)
    lbs, zs = [], []
    for t in range(1, 4001):
        eta = 2.0 / (MU * (t + 1))
        gs = sub.sample_grads(x, b, rng)
        x = sub.project(x - eta * gs.mean(axis=0))
        if t % 40 == 0:
            m = sub.A @ x
            with np.errstate(over="ignore"):
                p = 1.0 / (1.0 + np.exp(m))
            grad = MU * x - sub.A.T @ p / sub.n
            lbs.append(float(grad @ grad) / (L * L))
            zs.append(float((x - sub.xstar) @ (x - sub.xstar)))
    lbs, zs = np.array(lbs), np.array(zs)
    ok_lb = bool(np.all(lbs <= zs * (1 + 1e-12)) and np.all(lbs >= 0))
    # the recovered term at the main run's final checkpoint, as a fraction
    # of the averaged-side EB gap. LB on the main run's final iterate is
    # not recorded, so the term is estimated as the terminal term times the
    # median LB/Z of the short run. The improved certificate is not formed.
    lb_over_z = lbs / zs
    t_fin = float(run.t[-1])
    Swt = (t_fin * (t_fin + 1) - 4 * 3) / 2.0
    term_final = 0.25 * MU * t_fin * (t_fin + 1) * float(run.Z_next[-1]) / Swt
    gap_final = float(run.Ueb_sub[-1] - run.f_gap_avg[-1])
    recoverable_frac = term_final * float(np.median(lb_over_z)) / gap_final
    ok = ok_lb and 0.0 < recoverable_frac < 1.0
    RESULTS[f"S4_{tag}"] = {
        "pass": bool(ok), "L": L, "lb_valid_frac": float(np.mean(lbs <= zs)),
        "lb_over_z_median": float(np.median(lb_over_z)),
        "lb_over_z_range": [float(lb_over_z.min()), float(lb_over_z.max())],
        "terminal_term_final": term_final,
        "eb_sub_gap_final": gap_final,
        "recoverable_gap_fraction": recoverable_frac}
    print(f"[S4 {tag}] LB valid {np.mean(lbs <= zs):.3f}; LB/Z median "
          f"{np.median(lb_over_z):.3f} range [{lb_over_z.min():.3f},"
          f"{lb_over_z.max():.3f}]; recoverable fraction of final sub-gap "
          f"{recoverable_frac:.2e} -> {'PASS' if ok else 'FAIL'}")


def main() -> None:
    quad = QuadraticSub(d=20, mu=MU, cond=50.0, noise_scale=1.0, seed=1,
                        radius=math.sqrt(2.0 / MU))
    logi = LogisticPool(n=2000, d=15, mu=MU, seed=3, radius=math.sqrt(2.0 / MU))
    receipt_S1("quad", quad)
    receipt_S1("logistic", logi, gate_closure=True)
    receipt_S2("logistic", logi)
    receipt_S2("quad", quad)
    receipt_S3("quad", quad)
    receipt_S3("logistic", logi)
    receipt_S4("logistic")
    n = sum(1 for v in RESULTS.values() if v.get("pass"))
    print(f"\n{n}/{len(RESULTS)} receipts PASS")
    OUT.write_text(json.dumps(RESULTS, indent=1, default=float))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
