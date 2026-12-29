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
# # How early a run can stop: the stopping step of every certificate at every tolerance
#
# A certificate that holds at every step at once gives a stopping rule: stop at the first step at which it is at most a
# tolerance. This notebook reads the stopping steps of the published rules and of the paper's certificates, on the same
# runs and for every tolerance on a fine grid, and compares two gains. The gain in time is the published stopping step
# over the paper's. The gain in width is the published certificate over the paper's at the step where the published rule
# stops.
#
# **What it reads.** `../results/forest_cover_stopping_<arm>.json`, written by `../reproduce/forest_cover_stopping.py`:
# projected SGD on the forest-cover protocol of arXiv:2608.25551 at four minibatch sizes, five seeds each, and one long
# run at $b = 256$. And `../results/momentum_stopping_<arm>.json`, written by `../reproduce/momentum_stopping.py`: four
# momentum methods on two problems at two minibatch sizes, ten seeds each. No experiment is re-run.
#
# **What it writes.** `../figures/certificate-stopping.pdf`, `../figures/certificate-stopping-all.pdf`,
# `../tables/stopping_sgd.tex`, `../tables/stopping_momentum.tex` and `../results/numbers_stopping.json`.
#
# **What it costs.** A few seconds on a CPU.

# %%
import math

import matplotlib.pyplot as plt
import numpy as np
import plot_style as S
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from number_records import Numbers, read_json
from table_helpers import row, tabular

SGD_ARMS = ("b1", "b32", "b256", "b1024")
MOMENTUM_ARMS = ("p2_b512", "p2_b64", "p1_b512", "p1_b64")  # forest cover (p2), then the synthetic problem (p1)
METHODS = ("sgdm", "muon", "ns_muon", "rsd")
NAMES = {"sgdm": "SGD with momentum", "muon": "Muon", "ns_muon": "Muon, Newton–Schulz", "rsd": "steepest descent"}
PUBLISHED = {"distance": ("eb", "h", "wc", "recipe"), "suboptimality": ("eb", "h", "wc")}
SIDES = tuple(PUBLISHED)


def steps(values, scale: int = 1) -> np.ndarray:
    """Stored first steps as numbers, with infinity where a rule does not stop within the run."""
    v = np.array(values, dtype=float)
    return np.where(v > 0, v * scale, np.inf)


# %% [markdown]
# ## Projected SGD on forest cover
#
# Steps are counted in gradient evaluations, $b$ per step. Every certificate of every run held at every step at which it
# was checked against the truth. The programs certify the squared distance to the optimum. Here its square root, the
# distance, is the error, so the stored tolerances and values on that side are square roots. The stopping steps are the
# same.

# %%
sgd, tolerances = {}, {}
for arm in (*SGD_ARMS, "b256_long"):
    doc = read_json(S.RESULTS / f"forest_cover_stopping_{arm}.json")
    runs = [r for r in doc["runs"] if r["seed"] is not None]
    assert doc["meta"]["finished"] == doc["meta"]["planned"] and all(all(r["held"].values()) for r in runs)
    b = runs[0]["b"]
    for side in SIDES:
        unit = np.sqrt if side == "distance" else np.asarray
        tolerances[side] = unit(np.array(doc["tolerances"][side]))
        stop = {rule: np.array([steps(r["first"][side][rule], b) for r in runs]) for rule in runs[0]["first"][side]}
        ours_there = {rule: unit(np.array([[np.nan if v is None else v for v in r["ours_at_stop_of"][f"{side}_{rule}"]] for r in runs]))
                      for rule in PUBLISHED[side]}
        sgd[arm, side] = {"b": b, "stop": stop, "ours_there": ours_there, "horizon": b * runs[0]["T"]}
    worst = [r for r in doc["runs"] if r["seed"] is None]
    if worst:
        for side in SIDES:
            sgd[arm, side]["stop"]["wc"] = steps(worst[0]["worst_case"][side], b)[None, :]
    print(f"{arm}: {len(runs)} runs of {runs[0]['T']} steps, {b} gradient evaluations a step")


def quotient(above: np.ndarray, below: np.ndarray, seen: np.ndarray) -> np.ndarray:
    """above / below where ``seen``, and nan elsewhere."""
    return np.divide(above, below, out=np.full(seen.shape, np.nan), where=seen)


def sgd_gains(arm: str, side: str) -> dict:
    """Per seed and tolerance: the earliest published stop, the paper's, and the gains in time and in width.

    The width gain divides the tolerance, which the published certificate has just reached, by the paper's certificate at
    that step. The published certificate is at most the tolerance there, so the quotient is not below the gain in width.
    """
    r = sgd[arm, side]
    every = np.array([r["stop"][rule] for rule in PUBLISHED[side]])
    best = every.argmin(axis=0)
    published = every.min(axis=0)
    there = np.take_along_axis(np.array([r["ours_there"][rule] for rule in PUBLISHED[side]]), best[None], axis=0)[0]
    seen = np.isfinite(published)
    time = quotient(published, r["stop"]["ours"], seen)
    width = quotient(tolerances[side], there, seen)
    return {"published": published, "which": best, "time": time, "width": width}


# %% [markdown]
# ## Momentum and Muon
#
# The exact momentum certificate is evaluated on a grid of steps about 10% apart. Its value at the step where the
# published rule stops is read between the two grid steps around it, on logarithmic scales.

# %%
momentum = {}
for arm in MOMENTUM_ARMS:
    doc = read_json(S.RESULTS / f"momentum_stopping_{arm}.json")
    assert doc["meta"]["finished"] == doc["meta"]["planned"] and all(r["above_truth_every_step"] for r in doc["runs"])
    tolerances["momentum"] = np.array(doc["tolerances"])
    for name in METHODS:
        runs = [r for r in doc["runs"] if r["algorithm"] == name]
        stop = {rule: np.array([steps(r["first"][rule]) for r in runs]) for rule in runs[0]["first"]}
        there = {rule: np.array([[np.nan if v is None else v for v in r["at_published_stop"][rule]] for r in runs])
                 for rule in ("published", "ball", "five")}
        exact = []
        for i, r in enumerate(runs):
            at = np.where(np.isfinite(stop["published"][i]), stop["published"][i], np.nan)
            upper = np.exp(np.interp(np.log(at), np.log(r["exact_t"]), np.log(r["exact_upper"]), left=np.nan))
            exact.append(np.fmin(np.fmin(upper, there["ball"][i]), there["published"][i]))
        there["exact"] = np.array(exact)
        momentum[arm, name] = {"stop": stop, "there": there, "horizon": doc["meta"]["T"]}
    print(f"{arm}: {len(doc['runs'])} runs of {doc['meta']['T']} steps")


def momentum_gains(arm: str, name: str, rule: str) -> dict:
    """Per seed and tolerance: the gains of one of the paper's rules over the published one, in time and in width."""
    r = momentum[arm, name]
    seen = np.isfinite(r["stop"]["published"])
    return {"time": quotient(r["stop"]["published"], r["stop"][rule], seen),
            "width": r["there"]["published"] / r["there"][rule]}


def middle(values: np.ndarray) -> np.ndarray:
    """The median over seeds, at the tolerances at which every seed has a value."""
    out = np.full(values.shape[1], np.nan)
    whole = np.isfinite(values).all(axis=0)
    out[whole] = np.median(values[:, whole], axis=0)
    return out


def at(name: str, tolerance: float) -> int:
    """The index of a tolerance of the grid."""
    i = int(np.argmin(np.abs(np.log(tolerances[name] / tolerance))))
    assert abs(tolerances[name][i] / tolerance - 1) < 1e-9
    return i

# %% [markdown]
# ## What the two gains have to do with each other
#
# Let the published rule stop at step $\tau$ and one of the paper's rules at $\hat\tau \le \tau$, and let the paper's
# certificate be smaller by a factor $w$ at step $\tau$. If it fell on average like $t^{-p}$ between the two steps, then
# $\tau/\hat\tau = w^{1/p}$ up to the last step of each rule. The rate is therefore $\log w / \log(\tau/\hat\tau)$.

# %%
def rate(gains: dict, floor: float = 1.5) -> np.ndarray:
    """The average rate p per seed and tolerance, where the gain in time is at least ``floor``."""
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.log(gains["width"]) / np.log(gains["time"])
    return np.where(np.nan_to_num(gains["time"]) >= floor, out, np.nan)


for (arm, side) in sgd:
    p = rate(sgd_gains(arm, side))
    if np.isfinite(p).any():
        print(f"{arm:10s} {side:14s} rate {np.nanquantile(p, 0.05):.2f} to {np.nanquantile(p, 0.95):.2f}")
for (arm, name) in momentum:
    for rule in ("ball", "exact"):
        p = rate(momentum_gains(arm, name, rule))
        if np.isfinite(p).any():
            print(f"{arm:10s} {name:8s} {rule:6s} rate {np.nanquantile(p, 0.05):.2f} to {np.nanquantile(p, 0.95):.2f}")

# %% [markdown]
# ## The figure of the body
#
# Top: the step at which each rule stops, against the tolerance, one line per seed. Bottom: the gain in time and the gain
# in width over the earliest published rule. The dotted lines mark the tolerances at which arXiv:2608.25551 and
# arXiv:2612.39558 report stopping times, with the median gain in time there. In the shaded part of a panel the published
# rule does not stop within the run. Drawn at the printed width.

# %%
plt.rcParams.update(S.text_sizes(8.0))
plt.rcParams.update({"savefig.bbox": None, "lines.solid_capstyle": "butt", "lines.dash_capstyle": "butt"})
C = S.OKABE_ITO | {"brown": "#663300", "dark orange": "#B87A00"}
DOTS, DASHES = (0, (1.5, 1)), (0, (3, 1.5))
RULES = {  # key: (label, colour, line style, width); the published Muon rule is a sub-Gaussian one too
    "wc": ("worst case", "blue", "-.", 0.8), "h": ("sub-Gaussian", "orange", "-", 0.8),
    "recipe": ("betting envelope", "brown", (0, (4, 1, 1, 1)), 0.8), "eb": ("empirical Bernstein", "vermillion", "-", 0.8),
    "ours": ("candidate-indexed", "black", "-", 1.1), "published": ("sub-Gaussian", "orange", "-", 0.8),
    "ball": ("ball", "reddishpurple", DOTS, 1.1), "exact": ("exact", "orange", (0, (4, 2)), 0.9),
    "truth": ("truth", "grey", "-", 0.9)}
GAIN_COLOUR = {"ours": "black", "ball": "reddishpurple", "exact": "dark orange"}
STYLE = dict(frameon=False, handlelength=1.8, columnspacing=1.0, handletextpad=0.4, labelspacing=0.3, borderpad=0.1)


def decades(ax, axis: str, low: int, high: int, every: int = 1) -> None:
    """Ticks at powers of ten, a label at every ``every``-th one."""
    ticks = [10.0**k for k in range(low, high + 1)]
    labels = [f"$10^{{{k}}}$" if (k - low) % every == 0 else "" for k in range(low, high + 1)]
    (ax.set_xticks if axis == "x" else ax.set_yticks)(ticks, labels)
    (ax.xaxis if axis == "x" else ax.yaxis).set_minor_locator(plt.NullLocator())


def seeds(ax, x: np.ndarray, values: np.ndarray, **style) -> None:
    """One line per seed; a tolerance at which the rule does not stop leaves a gap."""
    for one in values:
        ax.plot(x, np.where(np.isfinite(one), one, np.nan), **style)


def clean(ax) -> None:
    ax.set_xscale("log")
    ax.set_yscale("log")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(True, axis="y", lw=0.4, color="0.9", zorder=0)
    ax.set_axisbelow(True)


def gain_axis(ax, high: float) -> None:
    shown = [v for v in (1, 2, 5, 10, 20, 50, 100) if v <= high]
    ax.set_ylim(1, high)
    ax.set_yticks(shown, [str(v) for v in shown])
    ax.yaxis.set_minor_locator(plt.NullLocator())


def last_stop(stop: np.ndarray, x: np.ndarray) -> float:
    """The strictest tolerance at which a rule stops within the run, on some seed."""
    return float(x[np.isfinite(stop).any(axis=0)].min())


def key_of(rule: str, label: str | None = None) -> Line2D:
    name, colour, ls, lw = RULES[rule]
    return Line2D([], [], color=C[colour], ls=ls, lw=lw + 0.2, label=label or name)


fig, axes = plt.subplots(2, 4, figsize=(6.5, 3.55), layout="constrained", sharex="col", gridspec_kw={"height_ratios": [1.3, 1.0]})
PANELS = [("distance", "SGD, forest cover:\ndistance", (0.5, -1.5), None, 1),
          ("suboptimality", "SGD, forest cover:\nsuboptimality", (0, -4), 1e-3, 2),
          ("p2_b512", "Muon, forest cover:\ngradient norm", (0, -2), 0.1, 1),
          ("p1_b512", "Muon, synthetic:\ngradient norm", (0, -2), 0.1, 1)]
NAMED = [((0.9, 8.2), (0.9, 1.85)), ((0.17, 3.6), (0.17, 12.6)), ((0.45, 4.3), (0.45, 1.33)), ((0.27, 4.0), (0.3, 1.18))]
BESIDE = {(1, "ours"): (4, -10, "left"), (2, "exact"): (-3, 3, "right"), (3, "exact"): (-3, 3, "right"), (3, "ball"): (5, -4, "left")}
for col, (what, title, (left, right), mark, every) in enumerate(PANELS):
    top, bottom = axes[:, col]
    for ax in (top, bottom):
        clean(ax)
        ax.set_xlim(10.0**left, 10.0**right)
        if mark:
            ax.axvline(mark, color="0.45", lw=0.7, ls=(0, (1, 2)), zorder=1)
    decades(bottom, "x", math.ceil(right), math.floor(left), every)
    top.set_title(title, loc="left")
    if what in SIDES:
        x, arms, gains = tolerances[what], ("b256", "b256_long"), {"ours": lambda arm: sgd_gains(arm, what)}  # noqa: B023
        stops = [sgd[arm, what]["stop"] for arm in arms]
        stops = [{**stop, "truth": stop["truth" if what == "distance" else "truth_source"]} for stop in stops]
        rules = ("truth", "wc", "h", "recipe", "eb", "ours")
        top.set_ylim(100, 1e10)
        decades(top, "y", 2, 10, 2)
    else:
        x, arms, stops = tolerances["momentum"], (what,), [momentum[what, "muon"]["stop"]]
        gains = {rule: lambda arm, rule=rule: momentum_gains(arm, "muon", rule) for rule in ("ball", "exact")}
        rules = ("truth", "published", "ball", "exact")
        for ax in (top, bottom):
            ax.axvspan(last_stop(stops[0]["published"], x), 10.0**right, color="0.93", lw=0, zorder=0)
        top.set_ylim(10, 1e5)
        decades(top, "y", 1, 5)
    for stop in stops:
        for rule in rules:
            if rule in stop:
                _, colour, ls, lw = RULES[rule]
                seeds(top, x, stop[rule], color=C[colour], ls=ls, lw=lw, zorder=4 if rule == "ours" else 3)
    for rule, gain in gains.items():
        for arm in arms:
            g = gain(arm)
            seeds(bottom, x, g["width"], color=C[GAIN_COLOUR[rule]], lw=0.7, ls=DASHES, zorder=3)
            seeds(bottom, x, g["time"], color=C[GAIN_COLOUR[rule]], lw=0.9, zorder=4)
        if (col, rule) in BESIDE:
            value = middle(gain(arms[0])["time"])[at(what if what in SIDES else "momentum", mark)]
            dx, dy, ha = BESIDE[col, rule]
            bottom.plot(mark, value, "o", ms=3.2, color=C[GAIN_COLOUR[rule]], zorder=5)
            bottom.annotate(f"{value:.1f}", (mark, value), xytext=(dx, dy), textcoords="offset points", ha=ha, color="0.15")
        if rule == "exact":  # the strictest tolerance that the published rule reaches on every seed
            typical = middle(gain(arms[0])["time"])
            i = np.flatnonzero(np.isfinite(typical))[-1]
            bottom.annotate(f"{typical[i]:.1f}", (x[i], typical[i]), xytext=(4, -3), textcoords="offset points", color="0.15")
    for name, place in zip(("time", "width"), NAMED[col]):
        bottom.text(*place, name, color="0.15", ha="center", va="center")
    gain_axis(bottom, 20)
    bottom.set_xlabel("tolerance")
axes[0, 0].set_ylabel("gradient evaluations")
axes[0, 2].set_ylabel("steps")
axes[1, 0].set_ylabel("gain over the\npublished rule")
fig.legend(handles=[key_of(r) for r in ("wc", "h", "recipe", "eb", "ours", "ball", "exact", "truth")]
           + [Patch(color="0.9", label="no published stop")], loc="outside lower center", ncols=5, **STYLE)
S.FIGURES.mkdir(exist_ok=True)
fig.savefig(S.FIGURES / "certificate-stopping.pdf", metadata={"CreationDate": None})
plt.close(fig)
print("wrote figures/certificate-stopping.pdf")

# %% [markdown]
# ## The figure of the appendix: both gains in every case
#
# Medians over seeds, at the tolerances that the published rule reaches on every seed, after at least 50 steps. Top: SGD on forest cover at the four minibatch
# sizes, on the distance and on the suboptimality. Bottom: the exact momentum certificate for the four momentum
# methods, on both problems and at both minibatch sizes. The shading spans the gain in time over the seeds.

# %%
fig, axes = plt.subplots(2, 4, figsize=(6.5, 3.9), layout="constrained", sharey="row")
OPEN = {"marker": "o", "ms": 3.2, "mfc": "white", "mew": 0.8, "markevery": 0.14}  # the marks of the suboptimality
SIDE_STYLE = {"distance": ("distance", {}), "suboptimality": ("suboptimality", OPEN)}  # the two errors of SGD, both of the black certificate
METHOD_COLOUR = {"sgdm": "skyblue", "muon": "dark orange", "ns_muon": "blue", "rsd": "bluishgreen"}
for ax, arm in zip(axes[0], SGD_ARMS):
    clean(ax)
    for side, (_, marks) in SIDE_STYLE.items():
        g = sgd_gains(arm, side)
        late = middle(np.where(np.isfinite(g["published"]), g["published"], np.nan)) >= 50 * sgd[arm, side]["b"]
        for key, style in (("width", dict(lw=0.8, ls=DASHES)), ("time", dict(lw=1.1))):
            drawn = late & np.isfinite(middle(g[key]))  # marks at equal distances along the drawn part
            ax.plot(tolerances[side][drawn], middle(g[key])[drawn], color="black", **style, **marks)
            if key == "time":
                ax.fill_between(tolerances[side][drawn], g[key][:, drawn].min(axis=0), g[key][:, drawn].max(axis=0), color="black", alpha=0.2, lw=0)
    ax.set_xlim(1, 1e-4)
    decades(ax, "x", -4, 0, 2)
    ax.set_title(f"SGD, $b = {sgd[arm, 'distance']['b']}$", loc="left")
for ax, arm in zip(axes[1], MOMENTUM_ARMS):
    clean(ax)
    for name in METHODS:
        g = momentum_gains(arm, name, "exact")
        ax.plot(tolerances["momentum"], middle(g["width"]), color=C[METHOD_COLOUR[name]], lw=0.8, ls=DASHES)
        ax.plot(tolerances["momentum"], middle(g["time"]), color=C[METHOD_COLOUR[name]], lw=1.1)
        on = np.isfinite(g["time"]).all(axis=0)
        ax.fill_between(tolerances["momentum"][on], g["time"][:, on].min(axis=0), g["time"][:, on].max(axis=0), color=C[METHOD_COLOUR[name]], alpha=0.2, lw=0)
        of_median = g["time"][:, on] / middle(g["time"])[on]
        print(f"{arm} {name}: the gain in time of a seed over the median, {of_median.min():.2f} to {of_median.max():.2f}")
    ax.set_xlim(1, 0.03)
    ax.set_xticks([1, 0.3, 0.1, 0.03], ["1", "0.3", "0.1", "0.03"])
    ax.xaxis.set_minor_locator(plt.NullLocator())
    ax.set_title(f"{'forest cover' if arm[:2] == 'p2' else 'synthetic'}, $b = {arm.split('_b')[1]}$", loc="left")
    ax.set_xlabel("tolerance")
for ax in axes[:, 0]:
    gain_axis(ax, 60)
    ax.set_ylabel("gain over the\npublished rule")
fig.legend(handles=[Line2D([], [], color="black", lw=1.3, label=label, **{k: v for k, v in marks.items() if k != "markevery"}) for label, marks in SIDE_STYLE.values()]
           + [Line2D([], [], color=C[METHOD_COLOUR[name]], lw=1.3, label=NAMES[name]) for name in METHODS]
           + [Line2D([], [], color="0.2", lw=1.1, label="time"), Line2D([], [], color="0.2", lw=0.9, ls=DASHES, label="width")],
           loc="outside lower center", ncols=4, **STYLE)
fig.savefig(S.FIGURES / "certificate-stopping-all.pdf", metadata={"CreationDate": None})
plt.close(fig)
print("wrote figures/certificate-stopping-all.pdf")

# %% [markdown]
# ## The two tables of the appendix
#
# Median stopping steps over seeds, with a dash where the median run does not stop within its horizon. For SGD the counts
# are in thousands of gradient evaluations. At $b = 256$ the counts of the worst case, the sub-Gaussian certificate and the
# betting envelope come from the longer runs, since most of them lie beyond the horizon of the five seeds.

# %%
def count(values: np.ndarray, unit: float = 1.0) -> str:
    """The median of stopping steps, rounded up to a whole number of the unit, or a dash."""
    typical = float(np.median(values)) / unit
    if not np.isfinite(typical):
        return "--"
    return f"${typical:.1f}$" if unit > 1 and typical < 100 else f"${np.ceil(typical):,.0f}$".replace(",", "{,}")


def gain_cell(values: np.ndarray) -> str:
    return f"${np.median(values):.1f}$" if np.isfinite(values).all() else "--"


TOLERANCE_TEXT = {1.0: "$1$", 0.1: "$0.1$", 0.01: "$0.01$", 0.001: "$10^{-3}$"}
SGD_ROWS = [("distance", 1.0), ("distance", 0.1), ("suboptimality", 0.1), ("suboptimality", 0.001)]
lines = []
for arm in SGD_ARMS:
    if lines:
        lines.append(r"\midrule")
    for k, (side, tolerance) in enumerate(SGD_ROWS):
        i, r, g = at(side, tolerance), sgd[arm, side], sgd_gains(arm, side)
        stop = dict(r["stop"])
        if arm == "b256":
            stop |= {rule: sgd["b256_long", side]["stop"][rule] for rule in ("wc", "h", "recipe") if rule in stop}
        truth = stop["truth" if side == "distance" else "truth_source"]
        cells = [count(stop[rule][:, i], 1000) if rule in stop else "" for rule in ("wc", "h", "recipe", "eb", "ours")]
        lines.append(row(f"${r['b']}$" if k == 0 else "", side, TOLERANCE_TEXT[tolerance], *cells, count(truth[:, i], 1000), gain_cell(g["time"][:, i]), gain_cell(g["width"][:, i])))
header = [r" & & & \multicolumn{4}{c}{published} & candidate- & & \multicolumn{2}{c}{gain in} \\",
          r"\cmidrule(lr){4-7}\cmidrule(l){10-11}",
          r"$b$ & error & tolerance & worst case & sub-Gaussian & envelope & emp.\ Bernstein & indexed & truth & time & width \\"]
(S.ROOT / "tables").mkdir(exist_ok=True)
(S.ROOT / "tables" / "stopping_sgd.tex").write_text(tabular("@{}llrrrrrrrrr@{}", header, lines))

lines, i = [], at("momentum", 0.1)
for arm in MOMENTUM_ARMS:
    if lines:
        lines.append(r"\midrule")
    for k, name in enumerate(METHODS):
        stop, g = momentum[arm, name]["stop"], momentum_gains(arm, name, "exact")
        last = np.flatnonzero(np.isfinite(g["time"]).all(axis=0))[-1]
        first = ["forest cover" if arm[:2] == "p2" else "synthetic", f"${arm.split('_b')[1]}$"] if k == 0 else ["", ""]
        lines.append(row(*first, NAMES[name].replace("–", "--"), *(count(stop[rule][:, i]) for rule in ("published", "ball", "exact", "truth")),
                         gain_cell(g["time"][:, i]), gain_cell(g["width"][:, i]),
                         f"${tolerances['momentum'][last]:.3f}$", gain_cell(g["time"][:, last]), gain_cell(g["width"][:, last])))
header = [r" & & & \multicolumn{4}{c}{stopping step at $0.1$} & \multicolumn{2}{c}{gain in} & strictest & \multicolumn{2}{c}{gain in} \\",
          r"\cmidrule(lr){4-7}\cmidrule(lr){8-9}\cmidrule(l){11-12}",
          r"problem & $b$ & method & published & ball & exact & truth & time & width & tolerance & time & width \\"]
(S.ROOT / "tables" / "stopping_momentum.tex").write_text(tabular("@{}lllrrrrrrrrr@{}", header, lines))
print("wrote tables/stopping_sgd.tex and tables/stopping_momentum.tex")

# %% [markdown]
# ## The numbers in the text
#
# Medians over seeds. A stopping step that is a median of two seeds is printed rounded up.

# %%
numbers = Numbers()
SOURCE_TEST, MUON_TEST = 1e-3, 0.1  # the tolerances of the stopping tests of arXiv:2608.25551 and arXiv:2612.39558
one = sgd["b256", "suboptimality"]["stop"]
long_run = sgd["b256_long", "suboptimality"]["stop"]
i, g = at("suboptimality", SOURCE_TEST), sgd_gains("b256", "suboptimality")
numbers.group("stopping_sgd_source_test_published", "certificates stop sgd after")
for rule, stop in (("worst_case", long_run["wc"]), ("sub_gaussian", long_run["h"]), ("empirical_bernstein", one["eb"])):
    numbers.put("stopping_sgd_source_test_published", rule, np.median(stop[:, i]))
numbers.group("stopping_sgd_source_test_ours", "stops it after")
numbers.put("stopping_sgd_source_test_ours", "evaluations", np.median(one["ours"][:, i]))
numbers.group("stopping_sgd_source_test_gain", "stop sgd", "stops sgd", "a gain of")
numbers.put("stopping_sgd_source_test_gain", "time", np.median(g["time"][:, i]))
numbers.put("stopping_sgd_source_test_gain", "width", np.median(g["width"][:, i]))
numbers.group("stopping_sgd_source_test_minibatch", "gain in time at this tolerance is")
for arm in ("b32", "b1024"):
    numbers.put("stopping_sgd_source_test_minibatch", arm, np.median(sgd_gains(arm, "suboptimality")["time"][:, i]))
single = sgd["b1", "suboptimality"]["stop"]
assert not np.isfinite(np.array([single[rule][:, i] for rule in ("eb", "h", "wc")])).any()
numbers.group("stopping_sgd_source_test_single", "while the new one stops after")
numbers.put("stopping_sgd_source_test_single", "evaluations", np.median(single["ours"][:, i]))
i, g = at("distance", 0.1), sgd_gains("b256", "distance")
numbers.group("stopping_sgd_distance_gain", "candidate-indexed certificate gains")
numbers.put("stopping_sgd_distance_gain", "time", np.median(g["time"][:, i]))
numbers.put("stopping_sgd_distance_gain", "width", np.median(g["width"][:, i]))
for arm in SGD_ARMS + ("b256_long",):  # no published rule stops earlier on any run at any tolerance
    assert all(np.nanmin(sgd_gains(arm, side)["time"]) >= 1 for side in SIDES)
    g, usual = sgd_gains(arm, "distance"), tolerances["distance"] <= 1 + 1e-9
    assert np.nanmin((g["time"] / g["width"])[:, usual]) > 1  # on the distance the gain in time is the larger one, on every run

i = at("momentum", MUON_TEST)
test, gains = momentum["p1_b512", "muon"]["stop"], {rule: momentum_gains("p1_b512", "muon", rule) for rule in ("ball", "exact")}
for rule, anchor in (("published", "published certificate stops muon after"), ("ball", "the ball certificate after"),
                     ("exact", "exact momentum certificate after")):
    numbers.group(f"stopping_muon_test_{rule}", anchor)
    numbers.put(f"stopping_muon_test_{rule}", "median_step_rounded_up", np.ceil(np.median(test[rule][:, i])))
numbers.group("stopping_muon_test_gain", "gains of", "become gains of", "bound stops muon", "a gain of", "for muon, a bound")
for rule in ("ball", "exact"):
    for key in ("width", "time"):
        numbers.put("stopping_muon_test_gain", f"{rule}_{key}", np.median(gains[rule][key][:, i]))
numbers.group("stopping_muon_caption", "and muon")
numbers.put("stopping_muon_caption", "forest_cover", np.median(momentum_gains("p2_b512", "muon", "exact")["time"][:, i]))
numbers.put("stopping_muon_caption", "synthetic", np.median(gains["exact"]["time"][:, i]))
numbers.group("stopping_muon_over_truth", "meets the tolerance")
numbers.put("stopping_muon_over_truth", "median", np.median(test["exact"][:, i] / test["truth"][:, i]))
strict = {}
for arm in MOMENTUM_ARMS:
    g = momentum_gains(arm, "muon", "exact")
    last = np.flatnonzero(np.isfinite(g["time"]).all(axis=0))[-1]
    strict[arm] = {key: np.median(g[key][:, last]) for key in ("time", "width")}
numbers.group("stopping_muon_strictest", "certificate stops muon", "minibatch sizes, from gains of")
for key in ("time", "width"):
    numbers.put("stopping_muon_strictest", f"smallest_{key}", min(v[key] for v in strict.values()))
    numbers.put("stopping_muon_strictest", f"largest_{key}", max(v[key] for v in strict.values()))
noisy = momentum["p1_b64", "muon"]["stop"]
assert not np.isfinite(noisy["published"][:, at("momentum", 0.2)]).any()
numbers.group("stopping_muon_noisy", "momentum certificate reaches")
for tolerance in (0.2, 0.05):
    numbers.put("stopping_muon_noisy", f"median_step_at_{tolerance}", np.ceil(np.median(noisy["exact"][:, at("momentum", tolerance)])))
early = tolerances["momentum"] <= 1 + 1e-9
rates = []
for arm in MOMENTUM_ARMS:
    for name in METHODS:
        for rule in ("ball", "exact"):
            g = momentum_gains(arm, name, rule)
            assert np.nanmin((g["time"] / g["width"])[:, early]) > 1  # more in time than in width, on every run
            rates.append(np.nanmax(rate(g, 1.0 + 1e-9)[:, early]))
numbers.group("stopping_rate", "$p$ is at most")
numbers.put_upper_bound("stopping_rate", "largest", max(rates), 2)
numbers.group("stopping_tolerances", "a tolerance of", "at every tolerance up to", "it stays above", "momentum certificate reaches", "steps and")
for tolerance in (SOURCE_TEST, MUON_TEST, 1.0, 0.2, 0.05):
    numbers.put("stopping_tolerances", f"tolerance_{tolerance:g}", tolerance)
numbers.group("stopping_grids", "at steps")
numbers.put("stopping_grids", "exact_momentum_spacing", 0.1)
numbers.put("stopping_grids", "candidate_indexed_spacing", 0.002)
numbers.group("stopping_exact_cost", "together cost at most")
numbers.put("stopping_exact_cost", "sum_over_last", 1.1 / 0.1)
numbers.group("stopping_protocol", "gradient evaluations", "and one run at $b = 256$ for", "computed alone, to", "every step up to", "after at least",
              "seeds at each of")
for key, value in (("evaluations", 1e7), ("long_run", sgd["b256_long", "distance"]["horizon"]), ("worst_case_run", 2e9), ("every_step_to", 500),
                   ("first_steps_left_out", 50)):
    numbers.put("stopping_protocol", key, value)
numbers.write(S.RESULTS / "numbers_stopping.json")
print({k: {q: (round(v, 4) if isinstance(v, float) else v) for q, v in group.items()} for k, group in numbers.groups.items()})
