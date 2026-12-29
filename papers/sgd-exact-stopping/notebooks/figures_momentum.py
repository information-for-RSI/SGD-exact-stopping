# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Certificates for momentum and Muon: how far each is from the truth, and why
#
# The certificate of Aolaritei, Dupuis, Haddouche and Rebeschini (arXiv:2612.39558) bounds the average gradient norm
# $\mathcal N_t = \frac1t \sum_{s \le t} \|\nabla f(x_s)\|$ of momentum methods from the run alone. On a problem whose
# gradient is known, every term of certificate minus truth is a number. This notebook reads those numbers for four
# methods on two matrix-factorization problems, at two minibatch sizes and ten seeds.
#
# **What it reads.** For each of the four arms (problem and minibatch size), `../results/momentum_<arm>.json`: the
# truth, the published certificate, the ball certificate and every component of the ledger at 61 log-spaced steps,
# written by `../reproduce/momentum_certificates.py`. And `../results/momentum_exact_<arm>.json`: a bracket of the exact
# momentum certificate at $10^3$, $10^4$ and $10^5$ steps, written by `../reproduce/momentum_exact_certificate.py`. And
# `../results/momentum_boundaries_<arm>.json`: the ball certificate with five concentration boundaries in place of one,
# written by `../reproduce/momentum_boundaries.py`. The weights, the stepsizes and the
# Newton-Schulz coefficients are read from the first script. No experiment is re-run.
#
# **What it writes.** `../figures/certificate-momentum.pdf`, `../tables/momentum_certificates.tex` and
# `../results/numbers_momentum.json`.
#
# **What it costs.** A few seconds on a CPU.

# %%
import math
import sys

import matplotlib.pyplot as plt
import numpy as np
import plot_style as S
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from number_records import Numbers, read_json
from table_helpers import fixed, row, significant, tabular

sys.path.insert(0, str(S.ROOT / "reproduce"))
import momentum_certificates as harness  # noqa: E402

ARMS = ("p2_b512", "p2_b64", "p1_b512", "p1_b64")  # forest cover (p2), then the synthetic problem (p1)
PROBLEM = {"p2": "forest cover", "p1": "synthetic"}
METHODS = ("sgdm", "muon", "ns_muon", "rsd")
NAMES = {"sgdm": "SGD with momentum", "muon": "Muon", "ns_muon": "Muon, Newton–Schulz", "rsd": "steepest descent"}
HORIZON = 100_000
STEPS = (1_000, 10_000, HORIZON)

runs, meta = {}, {}
for arm in ARMS:
    stored = read_json(S.RESULTS / f"momentum_{arm}.json")
    assert tuple(stored["meta"]["algorithms"]) == METHODS and stored["t"][-1] == HORIZON
    meta[arm] = stored["meta"]
    runs[arm] = {key: np.array(value, dtype=float) for key, value in stored["values"].items()}
    runs[arm]["t"] = np.array(stored["t"])

# %% [markdown]
# ## The bracket of the exact momentum certificate
#
# The stored upper end is the best value that the search over the multipliers found. The ball certificate and the
# published certificate hold on the same event, so the upper end reported here is the smallest of the three. The cap
# binds on the runs printed below. The lower end is the average norm of a sequence of gradients that satisfies every
# inequality.

# %%
upper = {arm: np.full((len(STEPS), len(METHODS), 10), np.nan) for arm in ARMS}
lower = {arm: np.full((len(STEPS), len(METHODS), 10), np.nan) for arm in ARMS}
capped = []
for arm in ARMS:
    at = [int(np.flatnonzero(runs[arm]["t"] == n)[0]) for n in STEPS]
    for one in read_json(S.RESULTS / f"momentum_exact_{arm}.json")["runs"]:
        a, seed = METHODS.index(one["algorithm"]), one["seed"]
        for i, r in enumerate(one["rows"]):
            assert r["t"] == STEPS[i] and r["event"]
            for key, stored in (("A", "A"), ("U", "U"), ("ball", "bound_ball")):
                assert math.isclose(r[key], runs[arm][stored][at[i], a, seed], rel_tol=1e-9)
            cap = min(r["upper"], r["ball"], r["U"])
            if cap < r["upper"]:
                capped.append((arm, one["algorithm"], seed, r["t"], r["upper"] / cap - 1))
            assert r["A"] <= cap * (1 + 1e-12) and r["lower"] <= cap
            upper[arm][i, a, seed], lower[arm][i, a, seed] = cap, r["lower"]
    assert np.isfinite(upper[arm]).all() and np.isfinite(lower[arm]).all()
width = max(float(((upper[arm] - lower[arm]) / upper[arm]).max()) for arm in ARMS)
print(f"rows: {sum(u.size for u in upper.values())}; widest bracket {width:.2%} of its upper end")
print(f"rows on which the cap binds: {len(capped)}")
for arm, name, seed, t, excess in capped:
    print(f"   {arm} {name} seed {seed} t={t}: the search ended {excess:.1e} (relative) above the ball certificate")

# %% [markdown]
# ## Five concentration boundaries in place of one
#
# The ball behind the certificates comes from one concentration boundary. The stored runs repeat the measurement with
# five boundaries fixed in advance, each at a fifth of the level, whose event holds at the same level. Each run stores
# the ball certificate with one boundary and the smallest of the five, so the two are compared on the same trajectory.
# Each run also stores the average norm of a sequence that satisfies the five balls and the other inequalities, the
# lower end of the exact certificate with five balls, and an upper end from a search in the multipliers.
# These runs repeat those above from the same seeds. A processor of another kind changes the last digits of a step, and
# after $10^5$ steps of Muon the average gradient norm of such a repeat can differ in the third digit.

# %%
five_gain = {arm: np.full((len(STEPS), len(METHODS), 10), np.nan) for arm in ARMS}
five_truth = {arm: np.full((len(STEPS), len(METHODS), 10), np.nan) for arm in ARMS}
five_allowed = {arm: np.full((len(STEPS), len(METHODS), 10), np.nan) for arm in ARMS}
five_upper = {arm: np.full((len(STEPS), len(METHODS), 10), np.nan) for arm in ARMS}
chosen, apart = [], 0.0
for arm in ARMS:
    at = [int(np.flatnonzero(runs[arm]["t"] == n)[0]) for n in STEPS]
    stored = read_json(S.RESULTS / f"momentum_boundaries_{arm}.json")
    five_weights = stored["meta"]["weights"]
    assert stored["meta"]["finished"] == 40 and stored["meta"]["alpha"] == meta[arm]["alpha"]
    assert all(math.isclose(w, (1 + 3.0**-j) / 2) for j, w in enumerate(five_weights, start=1))
    for one in stored["runs"]:
        a, seed = METHODS.index(one["algorithm"]), one["seed"]
        assert one["event_every_step"] and one["covered_every_step"]
        for i, r in enumerate(one["rows"]):
            assert r["t"] == STEPS[i] and r["event"] and r["A"] <= r["five"]
            apart = max(apart, *(abs(r[key] / runs[arm][name][at[i], a, seed] - 1)
                                 for key, name in (("A", "A"), ("U", "U"), ("ball", "bound_ball"))))
            five_gain[arm][i, a, seed], five_truth[arm][i, a, seed] = 1 - r["five"] / r["ball"], r["five"] / r["A"]
            five_allowed[arm][i, a, seed] = r["lower"] / r["A"]
            five_upper[arm][i, a, seed] = min(r["upper"], r["five"]) / r["A"]
        chosen.append(one["rows"][-1]["weight"])
    assert np.isfinite(five_gain[arm]).all()
assert apart < 0.005
print(f"weights {[round(w, 4) for w in five_weights]}; the one that gives the smallest bound after 10^5 steps: "
      f"{ {j: chosen.count(j) for j in sorted(set(chosen))} }")
print(f"largest relative difference between a repeated run and the run above: {apart:.1e}")
for arm in ARMS:
    five_width = float((1 - five_allowed[arm][-1] / five_upper[arm][-1]).max())
    print(f"{arm}: after 10^5 steps the bracket of the exact certificate with five balls is at most {five_width:.2%} "
          "of its upper end wide")
gains = {n: [float(np.median(five_gain[arm][i, a])) for arm in ARMS for a in range(len(METHODS))] for i, n in enumerate(STEPS)}
for n, of_case in gains.items():
    print(f"after {n} steps five boundaries lower the ball certificate by {min(of_case):.1%} to {max(of_case):.1%} "
          "(medians over seeds, sixteen cases)")

# %% [markdown]
# ## The runs: constants, identities and the event
#
# Four identities are checked at every recorded step of every run: the noise energy, the ledger of each of the two
# radii, the split of the whole gap, and the event as a ball. The event and every certificate are checked at every step.

# %%
IDENTITIES = ("res_noise", "res_ledger_B", "res_ledger_C", "res_gap", "res_ball")
HELD = ("event_all", "cov_U", "cov_ball")
for arm in ARMS:
    m, v = meta[arm], runs[arm]
    worst = max(float(v[key].max()) for key in IDENTITIES)
    print(f"{arm}: d={m['d']} k={m['k']} b={m['b']} L={m['L']:g} B={m['B']:.5g} sigma^2/b={m['sigma2']:.5g} "
          f"alpha={m['alpha']:g} D_0={min(m['Delta']):.4f}..{max(m['Delta']):.4f}")
    print(f"   worst relative residual {worst:.1e}; runs on which the event and the certificates held at every step: "
          f"{int(np.all([v[key].all(axis=0) for key in HELD], axis=0).sum())} of 40; largest |W|_op "
          f"{max(map(max, m['max_op_norm'])):.4f}; runs that left the ball: "
          f"{sum(step >= 0 for one in m['first_exit_step'] for step in one)}")
    assert worst < 1e-10 and all(v[key].all() for key in HELD)

# The ball certificate against the published one at every recorded step, and what the descent bound adds to the ball for
# the best of the eight stored multipliers.
below = min(float((v["U"] / v["bound_ball"]).min()) for v in runs.values())
descent_horizon = max(float(1 - (v["bound_min"] / v["bound_ball"])[-1].min()) for v in runs.values())
descent_any = max(float(1 - (v["bound_min"] / v["bound_ball"]).min()) for v in runs.values())
second_radius = min(float((v["U_C"] / v["U_B"]).min()) for v in runs.values())
print(f"published over ball certificate, smallest over all runs and recorded steps: {below:.4f}")
print(f"with the best of the multipliers {meta['p2_b512']['kappa_over_L']} times L, the descent bound lowers the ball "
      f"certificate by at most {descent_horizon:.4%} at the horizon and {descent_any:.2%} at any recorded step")
print(f"certificate from the second radius over that from the first, smallest: {second_radius:.3f}")

# %% [markdown]
# ## Values at the horizon
#
# Medians over the ten seeds of each ratio.

# %%
final, spread = {}, {}
for arm in ARMS:
    v = runs[arm]
    truth = v["A"][-1]
    for a, name in enumerate(METHODS):
        up, lo = upper[arm][-1, a], lower[arm][-1, a]
        final[arm, name] = {
            "truth": float(np.median(truth[a])),
            "published": float(np.median(v["U"][-1, a] / truth[a])),
            "ball": float(np.median(v["bound_ball"][-1, a] / truth[a])),
            "exact": float(np.median(up / truth[a])),
            "exact_lower": float(np.median(lo / truth[a])),
            "published_over_exact": float(np.median(v["U"][-1, a] / up)),
            "published_over_exact_lower": float(np.median(v["U"][-1, a] / lo)),
            "five": float(np.median(five_truth[arm][-1, a])),
            "five_allowed": float(np.median(five_allowed[arm][-1, a])),
            "five_upper": float(np.median(five_upper[arm][-1, a])),
        }
        spread[arm, name] = {key: (float(x.min()), float(x.max())) for key, x in (("published", v["U"][-1, a] / truth[a]), ("ball", v["bound_ball"][-1, a] / truth[a]), ("exact", up / truth[a]))}
        print(f"{arm:8s} {name:8s} range over the seeds: " + " ".join(f"{key}={lo:.4g}..{hi:.4g}" for key, (lo, hi) in spread[arm, name].items()))
        print(f"{arm:8s} {name:8s} " + " ".join(f"{key}={x:.4g}" for key, x in final[arm, name].items()))
removable_every_run = min(float((1 - upper[arm][-1] / runs[arm]["U"][-1]).min()) for arm in ARMS)
print(f"share of the published certificate that the exact one removes, smallest over all runs: {removable_every_run:.4f}")

# %% [markdown]
# ## What the gap is made of
#
# The published certificate minus the truth is a triangle part, a Jensen part and a radius part. The radius part splits
# in proportion to the three components of the momentum ledger: smoothness, worst-case bias and boundary. On every run
# the first of the two published radii is the smaller, so its ledger is the one that applies. Shares are taken seed by
# seed and averaged, so the five shares of a cell sum to one.

# %%
PARTS = [("triangle", "triangle", "skyblue"), ("jensen", "Jensen", "black"), ("smoothness", "smoothness", "bluishgreen"),
         ("bias", "worst-case bias", "blue"), ("boundary", "boundary", "vermillion")]
share, of_radius = {}, {}
for arm in ARMS:
    v = {key: value[-1] for key, value in runs[arm].items() if key != "t"}
    assert (v["B"] <= v["C"]).all()
    components = {"smoothness": v["gap_terminal"] + v["gap_initial"] + v["gap_smooth"], "bias": v["gap_square"],
                  "boundary": v["gap_boundary"]}
    total, gap = v["B"] - v["N"], v["U"] - v["A"]
    assert np.allclose(sum(components.values()), total, rtol=1e-9)
    parts = {key: x / total * v["radius"] / gap for key, x in components.items()}
    parts |= {"triangle": v["triangle"] / gap, "jensen": v["jensen"] / gap}
    assert np.allclose(sum(parts.values()), 1, rtol=1e-9) and min(x.min() for x in parts.values()) > -1e-12
    for a, name in enumerate(METHODS):
        share[arm, name] = {key: float(parts[key][a].mean()) for key, _, _ in PARTS}
        of_radius[arm, name] = {key: float((x / total)[a].mean()) for key, x in components.items()}
        print(f"{arm:8s} {name:8s} gap: " + " ".join(f"{key}={x:.3f}" for key, x in share[arm, name].items())
              + " | of Q minus its value at the truth: "
              + " ".join(f"{key}={x:.3f}" for key, x in of_radius[arm, name].items()))

# %% [markdown]
# ## The figure
#
# Left: Muon on forest cover at $b = 512$, medians over seeds, with a curve's name beside its end. Middle and right: the
# four methods on forest cover at both minibatch sizes, after $10^5$ steps; in the middle each line spans the seeds.
# Drawn at the printed width.

# %%
plt.rcParams.update(S.text_sizes(8.0))
plt.rcParams.update({"savefig.bbox": None, "lines.solid_capstyle": "butt"})
C = S.OKABE_ITO
CERTIFICATES = {  # key: (label, marker, colour, filled)
    "truth": ("truth", None, "grey", True), "exact": ("exact", "D", "orange", False),
    "ball": ("ball", "s", "reddishpurple", True), "published": ("published", "o", "orange", True)}

fig, (curves, ratio, bars) = plt.subplots(1, 3, figsize=(6.5, 2.75), layout="constrained",
                                          gridspec_kw={"width_ratios": [1.05, 0.95, 1.0]})

v, a = runs["p2_b512"], METHODS.index("muon")
t = v["t"]
ends = {}
for key, stored in (("published", "U"), ("ball", "bound_ball"), ("truth", "A")):
    median = np.median(v[stored][:, a], axis=1)
    curves.loglog(t, median, color=C[CERTIFICATES[key][2]], lw=1.4, ls=(0, (1.5, 1)) if key == "ball" else "-")
    ends[key] = median[-1]
median = np.median(upper["p2_b512"][:, a], axis=1)
curves.loglog(STEPS, median, color=C["orange"], lw=0.9, ls=(0, (4, 2)), marker="D", ms=4.0, mfc="white", mew=1.1,
              clip_on=False, zorder=5)
ends["exact"] = median[-1]
at = None
for key in sorted(ends, key=ends.get, reverse=True):  # names from the top down, at least 0.36 decades apart
    at = ends[key] * 1.3 if at is None else min(ends[key], at / 10**0.36)
    colour = "#B87A00" if CERTIFICATES[key][2] == "orange" else C[CERTIFICATES[key][2]]
    curves.annotate(CERTIFICATES[key][0], (HORIZON, at), xytext=(6, 0), textcoords="offset points", color=colour,
                    ha="left", va="center", annotation_clip=False)
curves.set_xlim(1, HORIZON)
curves.set_xticks([1, 10, 10**2, 10**3, 10**4, 10**5], ["$10^0$", "", "$10^2$", "", "$10^4$", ""])
for side in ("top", "right"):
    curves.spines[side].set_visible(False)
curves.xaxis.set_minor_locator(plt.NullLocator())
curves.set_xlabel("step $t$")
curves.set_ylabel("average gradient norm")
curves.set_title("Muon, forest cover, $b = 512$", loc="left")

rows, y = [], 0.0
ticks = []
for arm in ("p2_b512", "p2_b64"):
    ticks.append((y, f"$b = {meta[arm]['b']}$", True))
    y += 0.95
    for name in METHODS:
        rows.append((y, arm, name))
        ticks.append((y, NAMES[name], False))
        y += 1.0
    y += 0.25
for yy, arm, name in rows:
    f = final[arm, name]
    for key, lane in (("published", -0.27), ("ball", 0.0), ("exact", 0.27)):
        _, marker, colour, filled = CERTIFICATES[key]
        ratio.plot(spread[arm, name][key], [yy + lane, yy + lane], color=C[colour], lw=0.9, zorder=1)
        ratio.plot(f[key], yy + lane, marker=marker, ms=4.4, color=C[colour], mfc=C[colour] if filled else "white", mew=1.1,
                   ls="none", zorder=2)
    left_edge = 0.0
    for key, _, colour in PARTS:
        bars.barh(yy, share[arm, name][key], left=left_edge, height=0.72, color=C[colour], lw=0)
        left_edge += share[arm, name][key]
ratio.set_xscale("log")
ratio.set_xlim(1, 60)
ratio.set_xticks([1, 2, 5, 10, 20, 50], ["1", "2", "5", "10", "20", "50"])
ratio.xaxis.set_minor_locator(plt.NullLocator())
ratio.set_yticks([yy for yy, _, _ in ticks], [lab for _, lab, _ in ticks])
ratio.tick_params(axis="y", length=0)
ratio.set_xlabel("certificate over truth")
ratio.set_title("forest cover, $t = 10^5$", loc="left")
bars.set_yticks([])
bars.set_xlim(0, 1)
bars.set_xticks([0, 0.5, 1], ["0", "0.5", "1"])
bars.set_xlabel("share of the gap")
bars.set_title(r"published certificate$\,$", loc="left")  # the empty formula gives the three titles one baseline
for ax in (ratio, bars):
    ax.set_ylim(y - 0.55, -0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
handles = [Line2D([], [], ls="none", marker=CERTIFICATES[key][1], color=C[CERTIFICATES[key][2]], ms=4.4, mew=1.1,
                  mfc=C[CERTIFICATES[key][2]] if CERTIFICATES[key][3] else "white", label=CERTIFICATES[key][0])
           for key in ("exact", "ball", "published")]
fig.legend(handles=handles + [Patch(color=C[colour], label=label) for _, label, colour in PARTS],
           loc="outside lower center", ncols=8, frameon=False, handlelength=0.9, columnspacing=1.0, handletextpad=0.4)
S.FIGURES.mkdir(exist_ok=True)
fig.savefig(S.FIGURES / "certificate-momentum.pdf", metadata={"CreationDate": None})
plt.close(fig)
print("wrote figures/certificate-momentum.pdf")

# %% [markdown]
# ## The table
#
# Every cell after $10^5$ steps: the truth, each certificate over the truth, the published certificate over the exact one,
# and the two largest shares of the gap of the published certificate. Both columns of the exact one span its bracket.

# %%
header = [r" & & & & \multicolumn{3}{c}{certificate over truth} & published & \multicolumn{2}{c}{share of the gap} \\",
          r"\cmidrule(lr){5-7}\cmidrule(l){9-10}",
          row("problem", "$b$", "method", r"$\mathcal N_t$", "published", "ball", "exact", "over exact",
              "worst-case bias", "Jensen")]
TEX_NAMES = {"sgdm": "SGD with momentum", "muon": "Muon", "ns_muon": "Muon, Newton--Schulz", "rsd": "steepest descent"}
body = []
for arm in ARMS:
    if body:
        body.append(r"\midrule")
    for i, name in enumerate(METHODS):
        f, s = final[arm, name], share[arm, name]
        body.append(row(PROBLEM[arm[:2]] if i == 0 else "", f"${meta[arm]['b']}$" if i == 0 else "", TEX_NAMES[name],
                        significant(f["truth"], 3), fixed(f["published"], 1), fixed(f["ball"], 1),
                        f"${f['exact_lower']:.2f}$--${f['exact']:.2f}$",
                        f"${f['published_over_exact']:.1f}$--${f['published_over_exact_lower']:.1f}$",
                        fixed(s["bias"], 2), fixed(s["jensen"], 2)))
S.ROOT.joinpath("tables").mkdir(exist_ok=True)
table = tabular("@{}lllrrrrrrr@{}", header, body)
(S.ROOT / "tables" / "momentum_certificates.tex").write_text(table)
print(table)

# %% [markdown]
# ## The reported numbers
#
# Each group carries the words that stand just before its printed numbers.

# %%
numbers = Numbers()
MUON = [final[arm, name] for arm in ARMS for name in ("muon", "ns_muon")]  # both forms of Muon
b512, b64 = final["p2_b512", "muon"], final["p2_b64", "muon"]

numbers.group("momentum_published_muon_forest_cover", "the published certificate ends", "above the truth at $b = 512$ and")
numbers.put("momentum_published_muon_forest_cover", "b512", b512["published"])
numbers.put("momentum_published_muon_forest_cover", "b64", b64["published"])
numbers.group("momentum_ball_muon_forest_cover", "the ball certificate ends")
numbers.put("momentum_ball_muon_forest_cover", "b512", b512["ball"])
numbers.put("momentum_ball_muon_forest_cover", "b64", b64["ball"])
numbers.group("momentum_exact_muon_forest_cover", "the exact momentum certificate ends", "the smallest bound ends",
              "the inequalities behind it ends", "where one ball gives", "above the truth at $b = 512$ and")
for name, f in (("b512", b512), ("b64", b64)):  # the two ends of the bracket
    numbers.put("momentum_exact_muon_forest_cover", f"{name}_lower", f["exact_lower"])
    numbers.put("momentum_exact_muon_forest_cover", f"{name}_upper", f["exact"])
# Both forms of Muon on both problems at both minibatch sizes, over the brackets of the exact certificate.
numbers.group("momentum_published_over_exact_muon", "for muon it ends", "both minibatch sizes, the exact momentum certificate lies")
numbers.put("momentum_published_over_exact_muon", "smallest", min(f["published_over_exact"] for f in MUON))
numbers.put("momentum_published_over_exact_muon", "largest", max(f["published_over_exact_lower"] for f in MUON))
numbers.group("momentum_exact_muon", "below the published bound and", "times below the published certificate and")
numbers.put("momentum_exact_muon", "smallest", min(f["exact_lower"] for f in MUON))
numbers.put("momentum_exact_muon", "largest", max(f["exact"] for f in MUON))
for group, anchor, low, high in (
    ("momentum_published_all", "the published certificate ends between", "published", "published"),
    ("momentum_exact_all", "exact momentum certificate between", "exact_lower", "exact"),
):
    numbers.group(group, anchor)
    numbers.put(group, "smallest", min(f[low] for f in final.values()))
    numbers.put(group, "largest", max(f[high] for f in final.values()))
numbers.group("momentum_removable_all", "runs at least", "runs, at least")
numbers.put_lower_bound("momentum_removable_all", "smallest", removable_every_run, 2)
numbers.group("momentum_bias_share_of_radius", "worst-case bias makes up between")
numbers.put("momentum_bias_share_of_radius", "smallest", min(s["bias"] for s in of_radius.values()))
numbers.put("momentum_bias_share_of_radius", "largest", max(s["bias"] for s in of_radius.values()))
assert all(max(s, key=s.get) == "bias" for s in of_radius.values())  # the largest of the three components in every cell
MUON_SHARES = [share[arm, name]["bias"] for arm in ARMS for name in ("muon", "ns_muon")]
numbers.group("momentum_bias_share_muon", "this worst case is")
numbers.put("momentum_bias_share_muon", "smallest", min(MUON_SHARES))
numbers.put("momentum_bias_share_muon", "largest", max(MUON_SHARES))
for group, anchor, key in (("momentum_jensen_share_muon_forest_cover", "the jensen term is", "jensen"),
                           ("momentum_bias_share_muon_forest_cover", "and the worst-case bias is", "bias")):
    numbers.group(group, anchor)
    numbers.put(group, "b512", share["p2_b512", "muon"][key])
    numbers.put(group, "b64", share["p2_b64", "muon"][key])
numbers.group("momentum_boundary_share", "boundary component is at most")
numbers.put_upper_bound("momentum_boundary_share", "largest", max(s["boundary"] for s in share.values()), 2)
numbers.group("momentum_bracket_width", "the bracket is at most", "a bracket at most")
numbers.put_upper_bound("momentum_bracket_width", "largest", width, 2)
# Five boundaries in place of one: the ball certificate, after 10^5 steps and after 10^3.
numbers.group("momentum_five_ball_gain", "lower the ball certificate by")
numbers.put("momentum_five_ball_gain", "smallest", min(gains[HORIZON]))
numbers.put("momentum_five_ball_gain", "largest", max(gains[HORIZON]))
numbers.group("momentum_five_ball_muon_forest_cover", "it then ends", "above the truth at $b = 512$ and")
numbers.put("momentum_five_ball_muon_forest_cover", "b512", b512["five"])
numbers.put("momentum_five_ball_muon_forest_cover", "b64", b64["five"])
# With five balls the bracket is tight on forest cover at b = 512, and there both of its ends are printed.
assert (1 - five_allowed["p2_b512"][-1] / five_upper["p2_b512"][-1]).max() < 0.05
numbers.group("momentum_five_exact_muon_forest_cover", "certificate with the five balls ends")
numbers.put("momentum_five_exact_muon_forest_cover", "b512_lower", b512["five_allowed"])
numbers.put("momentum_five_exact_muon_forest_cover", "b512_upper", b512["five_upper"])
numbers.group("momentum_five_allowed_muon", "still allow an average norm at least")
numbers.put_lower_bound("momentum_five_allowed_muon", "smallest", min(f["five_allowed"] for f in MUON), 1)
assert min(gains[STEPS[0]]) < 0 < max(gains[STEPS[0]])  # a gain in some cases and a loss in others
numbers.group("momentum_five_ball_short_run", "the ball certificate ends between")
numbers.put("momentum_five_ball_short_run", "lower_by", max(gains[STEPS[0]]))
numbers.put("momentum_five_ball_short_run", "higher_by", -min(gains[STEPS[0]]))

# Settings of the runs. The printed forms of the weights and the stepsizes are checked against the harness.
one = meta["p2_b512"]
weight, power = harness.momentum_weight(1), {name: harness.stepsize(name, 0) for name in METHODS}
steps = runs["p2_b512"]["t"]
assert all(math.isclose(harness.momentum_weight(s), weight * ((1 + harness.TAU) / (s + harness.TAU)) ** 0.5) for s in steps)
for name in METHODS:
    exponent = -3 / 4 if name in ("muon", "ns_muon") else -1 / 2
    assert all(math.isclose(harness.stepsize(name, s), power[name] * (1 + s) ** exponent) for s in steps)
assert all(m["alpha"] == one["alpha"] and m["L"] == 12 and m["R"] == 2 and m["T"] == HORIZON for m in meta.values())
assert all(math.isclose(m["sigma2"], 4 * m["B"] ** 2 / m["b"]) for m in meta.values())
numbers.group("momentum_level", "at level $\\alpha =")
numbers.put("momentum_level", "level", one["alpha"])
numbers.group("momentum_weights", "the weights are", "with $\\tau =")
numbers.put("momentum_weights", "first", weight)
numbers.put("momentum_weights", "tau", harness.TAU)
numbers.group("momentum_stepsizes", "the stepsizes are", "both forms of muon and")
numbers.put("momentum_stepsizes", "muon", power["muon"])
numbers.put("momentum_stepsizes", "others", power["sgdm"])
numbers.group("momentum_newton_schulz", "with the coefficients")
for i, value in enumerate(harness.NS_COEF):
    numbers.put("momentum_newton_schulz", f"coefficient_{i + 1}", value)
numbers.group("momentum_example_norm_bound", "on forest cover and $b =")
numbers.put("momentum_example_norm_bound", "synthetic", meta["p1_b512"]["B"])
numbers.group("momentum_operator_norm", "largest operator norm is below")
numbers.put_upper_bound("momentum_operator_norm", "largest",
                        max(max(map(max, m["max_op_norm"])) for m in meta.values()), 2)
numbers.write(S.RESULTS / "numbers_momentum.json")
for name, group in numbers.groups.items():
    print(name, {key: value for key, value in group.items() if key != "at"})
