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
# # How much evidence a stop takes
#
# A certificate rules out a wrong optimum once the sampled gradients hold enough evidence against it. The evidence of one
# gradient is the relative entropy from its law to the nearest law under which the wrong point could be the optimum. On
# forest cover the gradient of a step comes from a row drawn from a finite pool, so its law and the evidence are computed.
# This notebook reads the evidence that each certificate of the distance held when it ruled a point out, the account of the
# candidate-indexed certificate, and a bound on how early any rule can stop that uses strong convexity at one query at a
# time. It also reads the momentum certificates in nats.
#
# **What it reads.** `../results/evidence_fixed_points.json`, `../results/evidence_accounts.json`,
# `../results/evidence_stop_limit_<arm>.json` and `../results/evidence_limit_check.json`, written by the programs
# `../reproduce/evidence_*.py`: projected SGD on the forest-cover protocol of arXiv:2608.25551. The stopping steps of the
# certificates come from `../results/forest_cover_stopping_b256.json` and `..._b256_long.json`, and the momentum runs from
# `../results/momentum_<arm>.json`. No experiment is re-run.
#
# **What it writes.** `../figures/certificate-evidence.pdf`, `../tables/evidence_fixed_points.tex`,
# `../tables/evidence_edges.tex`, `../tables/evidence_account.tex`, `../tables/evidence_bound.tex` and
# `../results/numbers_evidence.json`.
#
# **What it costs.** A few seconds on a CPU.

# %%
import math

import matplotlib.pyplot as plt
import numpy as np
import plot_style as S
from number_records import Numbers, read_json
from scipy import stats
from table_helpers import row, tabular

fixed = read_json(S.RESULTS / "evidence_fixed_points.json")
accounts = read_json(S.RESULTS / "evidence_accounts.json")
LIMIT_ARMS = {0.2: ("0p2",), 0.1: ("0p1",), 0.05: ("0p05_a", "0p05_b", "0p05_c", "0p05_d")}
limits = {eps: [run for arm in arms for run in read_json(S.RESULTS / f"evidence_stop_limit_{arm}.json")["runs"]] for eps, arms in LIMIT_ARMS.items()}
ALPHA = fixed["alpha"]
LEVEL = math.log(1 / ALPHA)  # the least evidence that rules out a fixed wrong point on every run
assert accounts["alpha"] == ALPHA and all(len({run["seed"] for run in runs}) == 32 for runs in limits.values())

# %% [markdown]
# ## The evidence held when a certificate rules out a fixed point
#
# The points were fixed before the runs: seven distances from the optimum, along the two directions of most noise with both
# signs, and along four directions drawn once. A cell is the mean over 32 runs and four points of the evidence held at the
# first step at which the point lies outside the certified set. It is given only where the certificate ruled out all four
# points on all 32 runs within 5.4 million gradient evaluations.
#
# Each value is a sum over the steps in a second-order approximation, corrected by the exact evidence at every step up to 300
# and at one step in every block of t/150 steps after that.

# %%
DISTANCES = sorted({r["distance"] for r in fixed["runs"][0]["rows"]}, reverse=True)
GROUPS = {"noisiest": ("+first", "-first", "+second", "-second"), "drawn": ("drawn0", "drawn1", "drawn2", "drawn3")}
FIXED_RULES = ("ours", "ours_ball", "eb_ball", "recipe_ball", "h_ball")


def nats_at_exclusion(rule: str, group: str) -> np.ndarray:
    """Mean evidence by distance, and nan where some point is still in the set at the end of some run."""
    out = []
    for distance in DISTANCES:
        cells = [r[rule] for run in fixed["runs"] for r in run["rows"] if r["distance"] == distance and r["direction"] in GROUPS[group]]
        assert len(cells) == 4 * len(fixed["runs"])
        out.append(np.mean([nats for _, nats in cells]) if all(step for step, _ in cells) else np.nan)
    return np.array(out)


def half_interval(rule: str, group: str) -> np.ndarray:
    """Half the width of the 95% interval of each mean above, from the spread of the means of the 32 runs, relative to the mean."""
    out = []
    for distance in DISTANCES:
        of_run = [np.mean([r[rule][1] if r[rule][0] else np.nan for r in run["rows"] if r["distance"] == distance and r["direction"] in GROUPS[group]]) for run in fixed["runs"]]
        out.append(stats.t.ppf(0.975, len(of_run) - 1) * np.std(of_run, ddof=1) / math.sqrt(len(of_run)) / np.mean(of_run))
    return np.array(out)


held = {(rule, group): nats_at_exclusion(rule, group) for rule in FIXED_RULES for group in GROUPS}
widest = max(np.nanmax(half_interval(rule, "noisiest")) for rule in ("ours", "eb_ball", "recipe_ball"))
print(f"the 95% intervals of the means drawn in the figure reach at most {widest:.1%} to each side")
assert len(fixed["runs"]) == 32 and not np.isfinite(held["h_ball", "noisiest"]).any()
for key, values in held.items():
    print(key, np.round(values, 1))
excluded = [(r[rule][1], r["second_order"][rule], r["standard_error"][rule]) for run in fixed["runs"] for r in run["rows"] for rule in FIXED_RULES if r[rule][0]]
fixed_move = max(abs(value / second_order - 1) for value, second_order, _ in excluded)
fixed_error = max(error / value for value, _, error in excluded)
print(f"{len(excluded)} exclusions: the exact evidence moves a sum by at most {fixed_move:.2%}, standard error at most {fixed_error:.2%}")

# %% [markdown]
# ## The evidence at the edge of each certificate after ten million gradient evaluations
#
# At the end of a run the least evidence over the sphere of the certified radius about the iterate, and for the two
# published certificates their closed form: 16/3 times the variance the certificate allows for, over the largest variance
# of the noise in one direction, times the level with the codes of clock and range.

# %%
runs = sorted(accounts["runs"], key=lambda r: (r["b"], r["seed"]))
edges = []
for r in runs:
    v, codes = r["top_variance"], r["codes"]
    edges.append({"b": r["b"], "seed": r["seed"],
                  **{rule: r["evidence"][f"end_{rule}"]["evidence"] for rule in ("h", "eb", "recipe", "ours")},
                  "h_closed": 16 / 3 * r["G"] ** 2 / v * (LEVEL + codes["h"]["clock"]),
                  "eb_closed": 16 / 3 * r["mean_top_eigenvalue_hat"] / v * (LEVEL + codes["eb"]["clock"] + codes["eb"]["range"])})
    print({k: round(x, 1) for k, x in edges[-1].items()})
# the second-order sums of the accounts, against the sums that the exact evidence corrects
approximation = max(abs(e["quadratic"] / e["evidence"] - 1) for r in runs for e in r["evidence"].values())
print(f"approximation within {approximation:.2%}")

# %% [markdown]
# ## The account of the candidate-indexed certificate at its edge
#
# At the farthest point of the set from the last iterate the evidence is the level, plus the code of the bet, plus the
# price of the closed form, plus the price of the fixed bets, minus the luck of the draws. The five terms add up to the
# evidence.

# %%
TERMS = ("level", "code", "closed_form", "wrong_bets")
for r in runs:
    a = r["account"]
    assert abs(a["terms_sum"] - a["evidence"]) < 1e-6 and abs(a["terms"]["excess"]) < 1e-6
    print(r["b"], r["seed"], {k: round(x, 2) for k, x in a["terms"].items()}, "evidence", round(a["evidence"], 2))

# %% [markdown]
# ## How early any rule of the kind can stop
#
# For every tolerance, 32 runs recorded the first step at which the weighted likelihood ratio over 2,400 points beyond the
# tolerance falls below four times the level. The fourth smallest of the 32 is, with confidence of about 97%, no later than
# the step by which that happens with probability one quarter. A rule that is valid query by query then stops at that step
# or later on at least half of the runs.

# %%
SMALLEST = 4
confidence = 1 - stats.binom.cdf(SMALLEST - 1, 32, 0.25)
bound = {}
for eps, done in limits.items():
    first = [run["rows"][0]["stops"]["all"]["4alpha"] for run in done]
    assert all(run["rows"][0]["eps"] == eps for run in done)
    ordered = np.sort([step if step else np.inf for step in first])  # a stored 0 is a run that did not cross
    bound[eps] = float(ordered[SMALLEST - 1])
    print(f"tolerance {eps}: {np.isfinite(ordered).sum()} of 32 runs cross; least {ordered[0]:.0f}, fourth {ordered[3]:.0f}, median {np.median(ordered):.0f}")
print(f"confidence {confidence:.4f}")

# %% [markdown]
# The bets behind that ratio come from four moments, two of them estimated from a sample of the rows. On eight of the runs
# at the tolerance 0.1, with the ratio over 64 of the points, a second program also computed every bet from all rows. The
# two first steps are compared here.

# %%
check = read_json(S.RESULTS / "evidence_limit_check.json")["runs"]
CHECKED_POINTS = check[0]["points"]
moves = [abs(run["first"]["all_rows"]["4alpha"] / run["first"]["moments"]["4alpha"] - 1) for run in check]
assert all(run["points"] == CHECKED_POINTS and run["eps"] == 0.1 and run["first"]["all_rows"]["4alpha"] for run in check)
print(f"{len(check)} runs, {CHECKED_POINTS} points: the first step moves by " + ", ".join(f"{100 * move:.2f}%" for move in moves))

# %% [markdown]
# ## The momentum as a forecast
#
# In units of twice the noise proxy per minibatch, the squared differences between the drawn gradients and the momentum add
# up to a loss in nats. It splits into the loss of the noise, the loss due to the bias and a term of mean zero.

# %%
forecast = {}
for arm in ("p2_b512", "p2_b64"):
    doc = read_json(S.RESULTS / f"momentum_{arm}.json")
    k = doc["meta"]["algorithms"].index("muon")
    unit = 2 * doc["meta"]["sigma2"]
    forecast[arm] = {name: float(np.median(np.array(doc["values"][key], dtype=float)[-1][k])) / unit
                     for name, key in (("loss", "h2"), ("noise", "xi2"), ("bias", "v2"), ("cross", "vx"))}
    assert doc["t"][-1] == 100_000
    print(arm, {name: round(x, 1) for name, x in forecast[arm].items()})

# %% [markdown]
# ## The figure
#
# Left: the nats at which each certificate rules out a fixed point. Middle: the account of the candidate-indexed
# certificate, one column per run. Right: the gradient evaluations at which each rule stops, one line per seed, and the
# bound of the previous section. Drawn at the printed width.

# %%
plt.rcParams.update(S.text_sizes(8.0))
plt.rcParams.update({"savefig.bbox": None, "lines.solid_capstyle": "butt", "lines.dash_capstyle": "butt"})
C = S.OKABE_ITO | {"brown": "#663300", "dark orange": "#B87A00"}
RULES = {"h": ("sub-Gaussian", "orange", 0.8), "recipe_ball": ("betting envelope", "brown", 0.8),
         "eb": ("empirical Bernstein", "vermillion", 0.8), "ours": ("candidate-indexed", "black", 1.1), "truth": ("truth", "grey", 0.9)}


def clean(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(True, axis="y", lw=0.4, color="0.9", zorder=0)
    ax.set_axisbelow(True)
    ax.xaxis.set_minor_locator(plt.NullLocator())
    ax.yaxis.set_minor_locator(plt.NullLocator())


fig, (left, middle, right) = plt.subplots(1, 3, figsize=(6.5, 2.2), layout="constrained", gridspec_kw={"width_ratios": [1.0, 0.95, 1.05]})

ax = left
ax.set_xscale("log")
ax.set_yscale("log")
clean(ax)
for rule, key in (("ours", "ours"), ("eb_ball", "eb"), ("recipe_ball", "recipe_ball")):
    ax.plot(DISTANCES, held[rule, "noisiest"], color=C[RULES[key][1]] if key != "ours" else "black", lw=1.1, marker="o", ms=2.6)
closed_form = float(np.mean([e["h_closed"] for e in edges if e["b"] == 256]))
ax.axhline(closed_form, color=C["orange"], lw=1.1, ls=(0, (4, 2)))
ax.axhline(LEVEL, color=C["bluishgreen"], lw=1.1)
ax.set_xlim(0.62, 0.042)
ax.set_xticks([0.5, 0.2, 0.1, 0.05], ["0.5", "0.2", "0.1", "0.05"])
ax.set_ylim(1.4, 3e4)
assert math.log10(1 + widest) / math.log10(3e4 / 1.4) * 72 * 2.2 < 1.3  # an interval stays inside a mark, whose radius is 1.3 points
ax.set_yticks([1e1, 1e2, 1e3, 1e4], ["$10$", "$10^2$", "$10^3$", "$10^4$"])
for x, y, side, words, colour in ((0.044, 1.35e4, "right", "sub-Gaussian", C["dark orange"]), (0.43, 2.2e3, "left", "betting envelope", C["brown"]),
                                  (0.044, 330, "right", "empirical Bernstein", C["vermillion"]), (0.044, 11, "right", "candidate-indexed", "black"),
                                  (0.044, 2.4, "right", "least average", C["bluishgreen"])):
    ax.text(x, y, words, color=colour, ha=side, va="center")
ax.set_xlabel("distance of the wrong optimum")
ax.set_ylabel("nats when it is ruled out")
ax.set_title("evidence taken", loc="left")

ax = middle
clean(ax)
PLACES = dict(zip([(r["b"], r["seed"]) for r in runs], (0.0, 1.35, 2.7, 3.36, 4.02, 5.37)))  # the three runs at b = 256 side by side
PARTS = [(("level",), "level", C["bluishgreen"], 0.65), (("code", "closed_form"), "code", C["skyblue"], 0.8), (("wrong_bets",), "fixed bets", C["yellow"], 1.0)]
tops = {}
for r in runs:
    start, x = 0.0, PLACES[r["b"], r["seed"]]
    for keys, words, colour, alpha in PARTS:
        height = sum(r["account"]["terms"][k] for k in keys)
        ax.bar(x, height, bottom=start, width=0.62, color=colour, alpha=alpha, lw=0, zorder=2)
        tops[words] = start + height / 2
        start += height
    ax.plot([x, x], [start, r["account"]["evidence"]], color="black", lw=0.8, zorder=3)
    ax.plot(x, r["account"]["evidence"], "o", ms=3.4, color="black", zorder=4)
    if r["seed"] == 8201:
        ax.annotate("evidence", (x, r["account"]["evidence"]), xytext=(4, 1), textcoords="offset points", va="center")
for words, y in tops.items():  # beside the last column
    ax.text(5.78, y, words, va="center", ha="left")
ax.set_xlim(-0.5, 8.3)
ax.set_xticks([0.0, 1.35, 3.36, 5.37], ["1", "32", "256", "1024"])
ax.plot([2.39, 4.33], [-0.022, -0.022], color="black", lw=0.8, transform=ax.get_xaxis_transform(), clip_on=False)  # over the label 256
ax.set_ylim(0, 37)
ax.set_yticks([0, 10, 20, 30])
ax.set_xlabel("minibatch size")
ax.set_ylabel("nats at the farthest point")
ax.set_title("candidate-indexed account", loc="left")

ax = right
ax.set_xscale("log")
ax.set_yscale("log")
clean(ax)
stopping = {}
for arm in ("b256", "b256_long"):
    doc = read_json(S.RESULTS / f"forest_cover_stopping_{arm}.json")
    seeds = [r for r in doc["runs"] if r["seed"] is not None]
    tolerances = np.sqrt(np.array(doc["tolerances"]["distance"]))
    stopping[arm] = {rule: np.array([[s * r["b"] if s else np.nan for s in r["first"]["distance"][rule]] for r in seeds]) for rule in ("truth", "h", "eb", "ours")}
    for rule, steps in stopping[arm].items():
        _, colour, lw = RULES[rule]
        for one in steps:
            ax.plot(tolerances, one, color="black" if colour == "black" else C[colour], lw=lw, zorder=3)
LEFT, RIGHT, LOW, HIGH = 1.0, 10**-1.5, 3e2, 3e9
ax.set_xlim(LEFT, RIGHT)
ax.set_xticks([1, 0.3, 0.1], ["1", "0.3", "0.1"])
ax.set_ylim(LOW, HIGH)
ax.set_yticks([10.0**k for k in range(3, 10)], [f"$10^{k}$" if k % 2 else "" for k in range(3, 10)])
for eps, step in bound.items():
    ax.plot([eps, eps], [LOW, step], color=C["bluishgreen"], lw=6, alpha=0.25, zorder=2)
    ax.plot([eps * 1.12, eps / 1.12], [step, step], color=C["bluishgreen"], lw=1.6, zorder=4)
fig.canvas.draw()  # settles the layout, so that a name can follow its line
for rule, at in (("h", 0.85), ("eb", 0.62), ("ours", 0.62)):
    words, colour, _ = RULES[rule]
    line = stopping["b256_long"][rule][0]  # its one run
    a, b = (int(np.argmin(np.abs(tolerances - v))) for v in (at, at / 3))
    p, q = ax.transData.transform([(tolerances[a], line[a]), (tolerances[b], line[b])])
    ax.annotate(words, (tolerances[a], line[a]), xytext=(-2, 4), textcoords="offset points", rotation=math.degrees(math.atan2(*(q - p)[::-1])),
                rotation_mode="anchor", color={"orange": C["dark orange"], "black": "black"}.get(colour, C.get(colour)))
ax.text(0.9, 6e2, "truth", color="0.4", ha="left", va="center")
ax.text(0.245, 2.6e4, "bound", color=C["bluishgreen"], ha="right", va="center")
ax.set_xlabel("tolerance on the distance")
ax.set_ylabel("gradient evaluations")
ax.set_title("time of the stop", loc="left")
S.FIGURES.mkdir(exist_ok=True)
fig.savefig(S.FIGURES / "certificate-evidence.pdf", metadata={"CreationDate": None})
plt.close(fig)
print("wrote figures/certificate-evidence.pdf")

# %% [markdown]
# ## The tables of the appendix


# %%
def nats(value: float) -> str:
    """Nats at one decimal, and whole numbers from 1,000 on; a dash where a point is still in the set."""
    if not np.isfinite(value):
        return "--"
    text = f"{value:.1f}" if value < 1000 else f"{value:,.0f}".replace(",", "{,}")
    return f"${text}$"


GROUP_TEXT = {"noisiest": "two noisiest directions, both signs", "drawn": "four drawn directions"}
RULE_TEXT = {"ours": "candidate-indexed, set", "ours_ball": "candidate-indexed, ball", "eb_ball": "empirical Bernstein", "recipe_ball": "betting envelope"}
lines = []
for group, words in GROUP_TEXT.items():
    if lines:
        lines.append(r"\midrule")
    for rule, name in RULE_TEXT.items():
        lines.append(row(words if rule == "ours" else "", name, *(nats(v) for v in held[rule, group])))
header = [r" & & \multicolumn{7}{c}{distance of the point from $x^\star$} \\", r"\cmidrule(l){3-9}", row("points", "certificate", *(f"${d:g}$" for d in DISTANCES))]
(S.ROOT / "tables").mkdir(exist_ok=True)
(S.ROOT / "tables" / "evidence_fixed_points.tex").write_text(tabular("@{}llrrrrrrr@{}", header, lines))
print("\n".join(lines))

lines = []
for k, e in enumerate(edges):
    if k and e["b"] != edges[k - 1]["b"]:
        lines.append(r"\midrule")
    lines.append(row(f"${e['b']}$" if not k or e["b"] != edges[k - 1]["b"] else "", *(nats(e[c]) for c in ("h", "h_closed", "eb", "eb_closed", "recipe", "ours"))))
header = [r" & \multicolumn{2}{c}{sub-Gaussian} & \multicolumn{2}{c}{empirical Bernstein} & betting & candidate- \\", r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
          row("$b$", "measured", "closed form", "measured", "closed form", "envelope", "indexed")]
(S.ROOT / "tables" / "evidence_edges.tex").write_text(tabular("@{}rrrrrrr@{}", header, lines))
print("\n".join(lines))

lines = []
for k, r in enumerate(runs):
    a, new = r["account"]["terms"], not k or r["b"] != runs[k - 1]["b"]
    if k and new:
        lines.append(r"\midrule")
    lines.append(row(f"${r['b']}$" if new else "", *(f"${v:.1f}$" for v in (a["level"], a["code"], a["closed_form"], a["wrong_bets"], -a["minus_luck"], r["account"]["evidence"]))))
header = [row("$b$", "level", "code of the bet", "closed form", "fixed bets", "luck", "evidence")]
(S.ROOT / "tables" / "evidence_account.tex").write_text(tabular("@{}rrrrrrr@{}", header, lines))
print("\n".join(lines))


def thousands(value: float) -> str:
    """Thousands of gradient evaluations, at one decimal below 1,000; a whole number is rounded up, as in the tables of stops."""
    text = f"{value / 1e3:.1f}" if value < 1e6 else f"{math.ceil(value / 1e3):,}".replace(",", "{,}")
    return f"${text}$"


grid = np.sqrt(np.array(read_json(S.RESULTS / "forest_cover_stopping_b256.json")["tolerances"]["distance"]))
at_grid = {eps: int(np.argmin(np.abs(np.log(grid / eps)))) for eps in bound}
stops, lines = {}, []
for eps, done in limits.items():
    first = np.sort([run["rows"][0]["stops"]["all"]["4alpha"] for run in done])
    i = at_grid[eps]
    eb = np.median(stopping["b256"]["eb"][:, i])
    stops[eps] = {"truth": float(np.median([run["truth"][str(eps)] for run in fixed["runs"]])), "least": float(first[0]), "bound": bound[eps], "median": float(np.median(first)),
                  "ours": float(np.median(stopping["b256"]["ours"][:, i])), "eb": float(eb if np.isfinite(eb) else stopping["b256_long"]["eb"][0, i])}
    if lines:
        lines.append(r"\midrule")
    lines.append(row(f"${eps:g}$", *(thousands(stops[eps][key]) for key in ("truth", "least", "bound", "median", "ours", "eb"))))
header = [r"tolerance & & \multicolumn{3}{c}{first step with $\mathsf W_t < 4\alpha$} & candidate- & empirical \\", r"\cmidrule(lr){3-5}",
          row(r"$\varepsilon$", "truth", "least", "fourth", "median", "indexed", "Bernstein")]
(S.ROOT / "tables" / "evidence_bound.tex").write_text(tabular("@{}rrrrrrr@{}", header, lines))
print("\n".join(lines))
print({eps: round(s["ours"] / s["bound"], 2) for eps, s in stops.items()})

# %% [markdown]
# ## The numbers in the text
#
# A whole number is recorded as printed, in a group of its own whose anchors are the words right before it. A bound is
# recorded with the extreme that it rounds outward.

# %%
numbers = Numbers()


def whole(name: str, value: float, *anchors: str, digits: int = 0) -> None:
    """A number that the text prints as an integer, rounded at ``digits`` places before the point."""
    numbers.group(name, *anchors)
    numbers.put(name, "rounded", round(value, -digits))


# the level, and the least evidence that rules out a fixed wrong point on every run
numbers.group("evidence_level", "on every run, $", "where at", "valid query by query at least", "the level $")
numbers.put("evidence_level", "nats", LEVEL)
numbers.put("evidence_level", "alpha", ALPHA)

# the fixed points in the two noisiest directions, from a distance of 0.15 to 0.5
near, far = DISTANCES.index(0.15), DISTANCES.index(0.5)
span = {rule: held[rule, "noisiest"][far:near + 1] for rule in ("eb_ball", "ours")}
EB_SITES = ("noisiest directions, the best published certificate takes", "the source's empirical-bernstein certificate takes",
            "noisiest directions, the empirical-bernstein certificate takes",
            "directions of forest cover, the best published certificate takes")
OUR_SITES = ("each sampled gradient, takes", "nats and the new one", "nats on average, the candidate-indexed one", "on average and the candidate-indexed set")
for name, sites in (("eb_ball", EB_SITES), ("ours", OUR_SITES)):
    low, high = round(float(span[name].min())), round(float(span[name].max()))
    whole(f"evidence_{name}_least", low, *sites)
    whole(f"evidence_{name}_most", high, *(f"{words} ${low}$ to" for words in sites))
ball = held["ours_ball", "noisiest"][far:near + 1]
ours_words = "and the candidate-indexed set $%d$ to $%d$ (" % tuple(round(float(f(span["ours"]))) for f in (np.min, np.max))
whole("evidence_ours_ball_least", ball.min(), ours_words)
whole("evidence_ours_ball_most", ball.max(), f"{ours_words}${round(float(ball.min()))}$ to")
numbers.group("evidence_distances", "for wrong optima", "to rule out a wrong optimum")
for key, k in (("nearest", near), ("farthest", far)):
    numbers.put("evidence_distances", key, DISTANCES[k])
whole("evidence_betting_envelope", held["recipe_ball", "noisiest"][far], "the betting envelope takes")
numbers.group("evidence_betting_distance", "nats at")
numbers.put("evidence_betting_distance", "distance", DISTANCES[far])
whole("evidence_sub_gaussian_closed_form", closed_form, "variance of the noise, takes about")

# the price of the fixed bets
prices = [r["account"]["terms"]["wrong_bets"] for r in runs]
whole("evidence_fixed_bets_least", min(prices), "is the price of its fixed bets,")
whole("evidence_fixed_bets_most", max(prices), f"is the price of its fixed bets, ${round(min(prices))}$ to")
for r in runs:  # the largest term, and more than half of the excess over the level
    terms = r["account"]["terms"]
    assert terms["wrong_bets"] == max(terms.values()) and terms["wrong_bets"] > 0.5 * (r["account"]["evidence"] - terms["level"])

# the bound on the stopping time
numbers.group("evidence_bound_time", "at least half of the runs, more than")
numbers.put_lower_bound("evidence_bound_time", "gradient_evaluations", bound[0.1], -4)
numbers.group("evidence_bound_reading", "until all candidates left lie within", "with confidence", "in the shaded part on at most half of the runs",
              "on eight of the runs at the tolerance")
numbers.put("evidence_bound_reading", "tolerance", 0.1)
numbers.put("evidence_bound_reading", "confidence", confidence)
numbers.group("evidence_binomial_tail", "is at most $3$ with probability")
numbers.put("evidence_binomial_tail", "probability", 1 - confidence)
numbers.group("evidence_stops", "the candidate-indexed certificate takes", "and the empirical-bernstein one")
numbers.put("evidence_stops", "candidate_indexed", stops[0.1]["ours"])
numbers.put("evidence_stops", "empirical_bernstein", stops[0.1]["eb"])
ratios = [s["ours"] / s["bound"] for s in stops.values()]
whole("evidence_stop_over_bound", stops[0.1]["ours"] / stops[0.1]["bound"], "the new certificate stops about")
numbers.group("evidence_stop_over_bound_range", "the candidate-indexed certificate stops")
for key, value in (("least", min(ratios)), ("most", max(ratios))):
    numbers.put("evidence_stop_over_bound_range", key, value)
numbers.group("evidence_recorded_tolerances", "at the nearest recorded tolerances,")
for eps in stops:
    numbers.put("evidence_recorded_tolerances", f"nearest_to_{eps:g}", grid[at_grid[eps]])
numbers.group("evidence_long_run", "for the empirical-bernstein one at")
numbers.put("evidence_long_run", "tolerance", 0.05)

# the protocol
numbers.group("evidence_correction", "moves a value by at most", "standard error of at most")
numbers.put_upper_bound("evidence_correction", "largest_move", approximation, 3)
numbers.put_upper_bound("evidence_correction", "largest_relative_standard_error",
                        max(e["correction_se"] / e["evidence"] for r in runs for e in r["evidence"].values()), 3)
numbers.group("evidence_fixed_correction", "the correction changes a sum by at most", "and the standard error of a value is at most", "the standard error of a value is at most")
numbers.put_upper_bound("evidence_fixed_correction", "largest_move", fixed_move, 2)
numbers.put_upper_bound("evidence_fixed_correction", "largest_relative_standard_error", fixed_error, 3)
numbers.group("evidence_fixed_interval", "in the two noisiest directions, with", "averages drawn there, at confidence")
numbers.put("evidence_fixed_interval", "confidence", 0.95)
numbers.group("evidence_fixed_interval_width", "from the spread over the runs, reach at most")
numbers.put_upper_bound("evidence_fixed_interval_width", "largest_half_width", float(widest), 3)
gap = {rule: max(abs(e[rule] / e[f"{rule}_closed"] - 1) for e in edges) for rule in ("h", "eb")}
numbers.group("evidence_closed_forms", "measured values lie within", "sub-gaussian certificate and within")
numbers.put_upper_bound("evidence_closed_forms", "sub_gaussian", gap["h"], 2)
numbers.put_upper_bound("evidence_closed_forms", "empirical_bernstein", gap["eb"], 1)
numbers.group("evidence_edge_sub_gaussian", "sphere of the certified radius is above")
numbers.put("evidence_edge_sub_gaussian", "least_rounded_down", math.floor(min(e["h"] for e in edges) / 1000) * 1000)
numbers.group("evidence_edge_ours", "nats for the sub-gaussian certificate and below")
numbers.put("evidence_edge_ours", "most_rounded_up", math.ceil(max(e["ours"] for e in edges)))
whole("evidence_pool", fixed["source"]["n"], "from a row drawn uniformly from")
numbers.group("evidence_fixed_point_runs", "runs at $b = 256$ of")
numbers.put("evidence_fixed_point_runs", "gradient_evaluations", fixed["runs"][0]["T"] * fixed["runs"][0]["b"])
whole("evidence_points", limits[0.1][0]["rows"][0]["candidates"], "every run has its own")
whole("evidence_checked_points", CHECKED_POINTS, "with $\\mathsf w_t$ over")
numbers.group("evidence_checked_bets", "move the first step below $4\\alpha$ by at most")
numbers.put_upper_bound("evidence_checked_bets", "largest_move", max(moves), 3)
# settings of the three programs that their results do not store
for name, value, words in (("every_step_to", 6000, "they include every step of sgd up to"), ("exact_steps", 600, "the exact maximum at"),
                           ("fixed_exact_steps", 300, "computed exactly at every step up to"),
                           ("covariance_steps", 90, "and $v$ from the covariance of the gradient at the nearest of at most"),
                           ("bound_covariance_steps", 70, "at every step, the covariance of the gradient at the nearest of at most"),
                           ("bound_moment_rows", 60_000, "and the higher two from"), ("bound_solved_rows", 20_000, "it is solved for on")):
    whole(f"evidence_{name}", value, words)
numbers.group("evidence_shells", "shells between $1$ and")
numbers.put("evidence_shells", "outer_edge", 1.35)

# the momentum as a forecast
whole("momentum_forecast_loss", forecast["p2_b512"]["loss"], "for muon on forest cover at $b = 512$,")
whole("momentum_forecast_noise", forecast["p2_b512"]["noise"], "steps, of which")
whole("momentum_forecast_bias", forecast["p2_b512"]["bias"], "are noise and")
numbers.write(S.RESULTS / "numbers_evidence.json")
print({k: {q: (round(v, 4) if isinstance(v, float) else v) for q, v in group.items()} for k, group in numbers.groups.items()})
