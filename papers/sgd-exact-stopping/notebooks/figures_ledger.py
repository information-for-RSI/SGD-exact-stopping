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
# # Figures of the ledger
#
# This notebook draws six of the paper's figures: the forest-cover protocol decomposed, the composition of the gap in
# nats (the final certificates on the synthetic substrates, split two ways), the conservatism relation along a run, the
# recipe envelopes against the candidate-indexed certificate, six schedules under the certificate, and the exact
# certificates against the source's.
#
# Every figure replots persisted rows from `results/`. No experiment is re-run and nothing here draws a random
# number. Every PDF is saved without a creation date, so a rerun in the same environment writes the same bytes. The
# shared palette, names and loaders are in `plot_style.py`. Each section prints the values its caption reports.

# %%
import math

import matplotlib.pyplot as plt
import numpy as np
import plot_style as S
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

# %% [markdown]
# ## The forest-cover protocol, decomposed
#
# Three forest-cover arms, with the ten quantitative columns standardized (the paper's reading of the source's
# "dense features"): $b=1$ on the 50,000-example pool ($T=100{,}000$), $b=256$ ($T=20{,}000$) and $b=1024$
# ($T=10{,}000$) on the full pool. Rows: the distance-side levels, the averaged-side levels, and the
# empirical-Bernstein distance certificate at the horizon in nats, split two ways (see `split_bars` below).
#
# At the horizon of each panel of the first two rows a bracket spans the empirical-Bernstein certificate and the
# realized error, and the factor between the two is printed below the curves. The x-axis runs a hair past the horizon,
# so that the bracket's end bars stay inside the frame. The cell prints the orders of magnitude between the worst-case
# bound and the empirical-Bernstein certificate, all six component shares of the final empirical-Bernstein distance gap
# of each arm, and the split of each final certificate.
#
# Two bars per arm show the final certificate in nats (unit covariance: a squared distance $z$ is $z/2$ nats), both
# topped by the source certificate. The left bar is the ledger of the paper's recursive-envelope theorem at the
# optimizer: the realized error and the six components. The right bar splits the same certificate at the farthest
# optimum the observations cannot exclude: the realized error, the curvature and boundary components (the ledger's own),
# the displacement to that optimum, and the removable part, which is the source certificate minus the exact one. The
# exact certificate is known to a bracket, drawn cross-hatched between the two; for the sub-Gaussian boundary the
# bracket is below one percent of the certificate wide, too thin to see. The ledger
# is read from the decomposition rows; the exact certificate and the candidate test at the optimizer from the
# exact-certificate rows. The cell checks that this test at the optimizer equals the ledger's curvature plus boundary.
#
# Inputs: `results/forest_cover_decomposition_per_cell.jsonl`, `results/exact_certificate_per_cell.jsonl`.

# %%
FOREST_ARMS = [("covertype50k_b1", "$b=1$, 50,000-example pool"), ("covertype_b256", "$b=256$, full pool"),
               ("covertype_b1024", "$b=1024$, full pool")]
forest = S.forest_cover_runs()
PAST_HORIZON = 10 ** 0.08  # the right end of the x-axis over the horizon, so the bracket's end bars fit
NAT = 0.5  # nats per unit of squared distance under unit covariance
ex_rows = {r["config"]["arm"]: r for r in S.read_rows("exact_certificate_per_cell.jsonl")}
# The keys of each distance certificate in the ledger rows and in the exact-certificate rows.
SIDES = {"sg": {"src": "Uh", "sub": "S_obs_h", "bnd": "S_bnd_h", "dir": None, "lo": "exact_sg_lower",
                "up": "exact_sg_upper", "F": "F_sg_xstar"},
         "eb": {"src": "Ueb", "sub": "S_obs_env_eb", "bnd": "S_bnd_eb", "dir": "S_obs_dir_eb", "lo": "exact_eb_lower",
                "up": "exact_eb_upper", "F": "F_eb_xstar"}}
COMMON_SEGMENTS = [("Z_next", "realized error", "grey"), ("S_curv", "curvature", "bluishgreen"),
                   ("bnd", "boundary", "vermillion")]
LEDGER_SEGMENTS = [("S_init", "initialization", "yellow"), ("S_proj", "projection", "reddishpurple"),
                   ("dir", "directional", "skyblue"), ("sub", "substitution", "blue")]
DISPLACEMENT = (r"displacement to $\tilde x$", "black", None)
BRACKET = ("exact certificate's bracket", "black", "xxxx")
REMOVABLE = ("removable part", "blue", "////")


def split_values(r: dict, h: dict, side: str) -> tuple[dict, list, list]:
    k = SIDES[side]
    last = lambda key: float(S.arr(r, k.get(key, key))[-1])  # noqa: E731
    src, z = last("src"), last("Z_next")
    common = [(last(key), col, None) for key, _, col in COMMON_SEGMENTS]
    ledger = common + [(last(key), col, None) for key, _, col in LEDGER_SEGMENTS if k.get(key, key) is not None]
    lo, up = h[k["lo"]], h[k["up"]]
    cb = sum(v for v, _, _ in common[1:])
    exact = common + [(lo - z - cb, DISPLACEMENT[1], None), (up - lo, BRACKET[1], BRACKET[2]),
                      (src - up, REMOVABLE[1], REMOVABLE[2])]
    values = {"src": src, "z": z, "lo": lo, "up": up, "sub": last("sub"), "removable_lo": src - up,
              "displacement_lo": lo - z - cb, "displacement_up": up - z - cb,
              "removable_up": src - lo, "test_closure": abs(cb + h[k["F"]]) / cb,
              "ledger_closure": abs(sum(v for v, _, _ in ledger) - src) / (src - z)}
    return values, ledger, exact


def split_bars(ax, r: dict, h: dict, side: str) -> dict:
    """The final certificate in nats as two bars of equal height: the ledger at the optimizer (left) and the split at
    the farthest candidate (right)."""
    values, ledger, exact = split_values(r, h, side)
    src = values["src"]
    assert max(S.arr(r, key)[-1] for key in ("S_init", "S_proj")) < 1e-4 * src  # the two components without a key
    for x, segments in ((0.0, ledger), (1.0, exact)):
        base = 0.0
        for v, col, hatch in segments:
            assert v >= -1e-9 * src, "a negative component would need a signed display"
            ax.bar(x, v * NAT, bottom=base, width=0.7, facecolor="white" if hatch else S.OKABE_ITO[col],
                   edgecolor=S.OKABE_ITO[col], hatch=hatch, linewidth=0)
            base += v * NAT
    ax.set_xlim(-0.65, 1.65)
    ax.set_xticks([0, 1], [r"$x^\star$", r"$\tilde x$"])
    ax.tick_params(axis="x", length=0, pad=2)
    ax.yaxis.set_major_locator(plt.MaxNLocator(3))
    ax.ticklabel_format(axis="y", style="sci", scilimits=(-2, 3), useMathText=True)
    return values


def split_handles(side: str) -> list:
    # The initialization and projection components have no key: each is below 1e-4 of the certificate on every run drawn.
    keys = [(lab, col, None) for key, lab, col in COMMON_SEGMENTS + LEDGER_SEGMENTS
            if key not in ("S_init", "S_proj") and not (side == "sg" and key == "dir")]
    keys += [DISPLACEMENT] + ([BRACKET] if side == "eb" else []) + [REMOVABLE]
    return [Patch(facecolor="white" if hatch else S.OKABE_ITO[col], edgecolor=S.OKABE_ITO[col], hatch=hatch,
                  linewidth=0, label=lab) for lab, col, hatch in keys]


def split_line(title: str, v: dict, side: str) -> str:
    name = "sub-Gaussian" if side == "sg" else "empirical Bernstein"
    return (f"{title}, {name}: source {v['src'] * NAT:.4g} nats, exact [{v['lo'] * NAT:.4g}, {v['up'] * NAT:.4g}] "
            f"nats; source over exact {v['src'] / v['up']:.4f}-{v['src'] / v['lo']:.4f}; removable share of the "
            f"source {v['removable_lo'] / v['src']:.4f}-{v['removable_up'] / v['src']:.4f}; removable over the "
            f"ledger's substitution {v['removable_lo'] / v['sub']:.4f}-{v['removable_up'] / v['sub']:.4f}; displacement "
            f"over the ledger's substitution {v['displacement_lo'] / v['sub']:.4f}-{v['displacement_up'] / v['sub']:.4f}; candidate "
            f"test at the optimizer against curvature plus boundary {v['test_closure']:.1e}; ledger closure "
            f"{v['ledger_closure']:.1e}")


def gap_bracket(ax, r: dict, side: int) -> None:
    """The bracket from the empirical-Bernstein certificate down to the realized error at the horizon. The factor between
    the two, at two significant digits, stands in the corner that the curves leave empty."""
    _, _, certificate, truth = [S.arr(r, keys[side])[-1] for keys in S.LEVELS]
    end = S.arr(r, "t")[-1]
    ax.annotate("", xy=(end, truth), xytext=(end, certificate), zorder=4,
                arrowprops={"arrowstyle": "|-|, widthA=0.35, widthB=0.35", "lw": 0.9, "color": "black",
                            "shrinkA": 0, "shrinkB": 0})
    ax.set_ylim(bottom=ax.get_ylim()[0] / 5)  # room for the words below the curves
    ax.text(0.03, 0.05, f"{float(f'{certificate / truth:.2g}'):,.0f}\u00d7 the truth", transform=ax.transAxes, ha="left",
            va="bottom", zorder=4)


FOREST_EXACT = {"covertype50k_b1": "cov50k_b1", "covertype_b256": "cov_b256", "covertype_b1024": "cov_b1024"}
fig = plt.figure(figsize=(6.45, 3.88))
outer = fig.add_gridspec(3, 1, left=0.118, right=0.995, top=0.95, bottom=0.005, height_ratios=[2.3, 0.84, 0.92],
                         hspace=0.36)
levels_grid = outer[0].subgridspec(2, 3, hspace=0.14, wspace=0.32)
bars_grid = outer[1].subgridspec(1, 3, wspace=0.32)
axes = np.empty((3, 3), dtype=object)
for j in range(3):
    axes[0, j] = fig.add_subplot(levels_grid[0, j])
    axes[1, j] = fig.add_subplot(levels_grid[1, j], sharex=axes[0, j])
    axes[2, j] = fig.add_subplot(bars_grid[0, j])
legax = fig.add_subplot(outer[2])
legax.axis("off")
forest_split = {}
for j, (key, title) in enumerate(FOREST_ARMS):
    r = forest[key]
    S.level_lines(axes[0, j], r, 0)
    S.level_lines(axes[1, j], r, 1)
    forest_split[key] = split_bars(axes[2, j], r, ex_rows[FOREST_EXACT[key]]["trajectory"][-1], "eb")
    t = S.arr(r, "t")
    axes[0, j].set_xlim(t[0], t[-1] * PAST_HORIZON)
    plt.setp(axes[0, j].get_xticklabels(), visible=False)
    for side in (0, 1):
        gap_bracket(axes[side, j], r, side)
    axes[0, j].set_title(f"forest cover\n{title}", pad=3)
    axes[1, j].set_xlabel("iteration $t$", labelpad=1)
axes[0, 0].set_ylabel(f"distance\n{S.DIST_LABEL}")
axes[1, 0].set_ylabel(f"averaged side\n{S.AVG_LABEL}")
axes[2, 0].set_ylabel("final empirical-\nBernstein\ncertificate (nats)")
fig.align_ylabels(axes[:, 0])
for ax in axes.flat:
    ax.tick_params(length=2, pad=1.5)
kw = {"frameon": False, "handlelength": 1.6, "columnspacing": 1.0, "handletextpad": 0.4, "borderaxespad": 0.0,
      "labelspacing": 0.3}
first = legax.legend(handles=S.level_handles(), ncol=2, loc="upper left", bbox_to_anchor=(-0.02, 1.0), **kw)
legax.add_artist(first)
legax.legend(handles=split_handles("eb"), ncol=4, loc="upper left", bbox_to_anchor=(-0.02, 0.56), **kw)
S.save(fig, "certificate-covertype")

for key, title in FOREST_ARMS:
    r = forest[key]
    levels = [float(S.arr(r, k)[-1]) for k, *_ in S.LEVELS]
    parts = np.array([S.arr(r, k)[-1] for k, _, _ in S.EB_SHARES])
    shares = parts / parts.sum()
    print(f"{title}: worst case over empirical Bernstein = 10^{math.log10(levels[0] / levels[2]):.4f}; empirical Bernstein over realized error = "
          f"{levels[2] / levels[3]:.1f} (the label of the bracket)")
    print("    shares of the final empirical-Bernstein distance gap: "
          + ", ".join(f"{lab} {s:.4f}" for (_, lab, _), s in zip(S.EB_SHARES, shares)))
for key, title in FOREST_ARMS:
    print(split_line(title, forest_split[key], "eb"))
    print(split_line(title, split_values(forest[key], ex_rows[FOREST_EXACT[key]]["trajectory"][-1], "sg")[0], "sg"))
r = forest["covertype50k_b1"]
print(f"b = 1: sub-Gaussian certificate over worst-case bound runs from {np.min(S.arr(r, 'Uh') / S.arr(r, 'Uwc')):.4f} "
      f"to {np.max(S.arr(r, 'Uh') / S.arr(r, 'Uwc')):.4f}")

# %% [markdown]
# ## The composition of the gap, in nats
#
# The final certificates on the synthetic substrates, in nats, each split two ways by `split_bars` (defined in the
# forest-cover cell): the ledger at the optimizer, and the split at the farthest candidate. Rows: the
# sub-Gaussian and the empirical-Bernstein distance certificates, then the levels on the distance side along the run.
# On the quadratic run at $b=1$ the projection ball stops the farthest candidate of the sub-Gaussian test before any
# step's test does, so its removable part also carries the time-$t$ test's slack there.
# The cell prints each split, the closure checks, and the substitution's share of each gap at the horizon for the
# distance and averaged sides. The averaged-side gap is drawn nowhere: at the horizon its substitution component is
# at least $98\%$ of it on every run, and the cell prints that share.
#
# Inputs: `results/certificate_ledger_trajectories.json`, `results/exact_certificate_per_cell.jsonl`.

# %%
DIST_LEVELS = [("Uwc", "worst-case bound", "blue", "-."), ("Uh", "sub-Gaussian certificate", "orange", "-"),
               ("Ueb", "empirical-Bernstein certificate", "vermillion", "-"), ("Z_next", "realized error", "grey", "-")]
SPLIT_ROWS = [("sg", "final sub-\nGaussian\ncertificate\n(nats)"), ("eb", "final empirical-\nBernstein\ncertificate\n(nats)")]


def exact_arm(c: dict) -> str:
    return {"quad(cond=50)": "quad", "logistic(n=2000)": "logi"}[c["substrate"]] + f"_b{c['b']}"


ledger = S.ledger_runs()
fig = plt.figure(figsize=(6.5, 4.24))
outer = fig.add_gridspec(2, 1, left=0.14, right=0.995, top=0.905, bottom=0.005, height_ratios=[3.45, 1.0],
                         hspace=0.2)
grid = outer[0].subgridspec(3, 6, hspace=0.5, wspace=0.78)
legax = fig.add_subplot(outer[1])
legax.axis("off")
synthetic_split = {}
level_axes = []
first_column = []
for j, r in enumerate(ledger):
    t = S.arr(r, "t")
    c = r["_call"]
    h = ex_rows[exact_arm(c)]["trajectory"][-1]
    for i, (side, ylab) in enumerate(SPLIT_ROWS):
        ax = fig.add_subplot(grid[i, j])
        synthetic_split[(exact_arm(c), side)] = split_bars(ax, r, h, side)
        if i == 0:
            ax.set_title(f"{S.SUBSTRATE_NAMES[c['substrate']]}\n$b={c['b']}$", y=1.0, pad=13)
        if j == 0:
            ax.set_ylabel(ylab)
            first_column.append(ax)
        ax.tick_params(length=2, pad=1.5)
    axL = fig.add_subplot(grid[2, j], sharey=level_axes[0] if level_axes else None)
    level_axes.append(axL)
    for key, _, col, ls in DIST_LEVELS:
        # The worst-case bound is drawn over the sub-Gaussian certificate, as in the forest-cover figure.
        axL.loglog(t, r[key], color=S.OKABE_ITO[col], ls=ls, lw=1.1, zorder=2.5 if key == "Uwc" else 2)
    axL.set_xlim(t[0], t[-1])
    axL.set_xticks([1e1, 1e3])
    axL.set_xlabel("iteration $t$", labelpad=1)
    axL.tick_params(length=2, pad=1.5)
    if j:
        plt.setp(axL.get_yticklabels(), visible=False)
level_axes[0].set_ylabel(f"distance\n{S.DIST_LABEL}")
level_axes[0].set_ylim(3e-7, 1e8)
level_axes[0].set_yticks([1e-5, 1e0, 1e5])
fig.align_ylabels(first_column + level_axes[:1])

lev = [Line2D([], [], color=S.OKABE_ITO[c], ls=ls, lw=1.1, label=lab) for _, lab, c, ls in DIST_LEVELS]
kw = {"frameon": False, "handlelength": 1.3, "columnspacing": 1.0, "handletextpad": 0.4, "borderaxespad": 0.0,
      "labelspacing": 0.3}
first = legax.legend(handles=split_handles("eb"), ncol=4, loc="upper left", bbox_to_anchor=(-0.02, 1.0), **kw)
legax.add_artist(first)
legax.legend(handles=lev, ncol=2, loc="lower left", bbox_to_anchor=(-0.02, 0.1), **kw)

S.save(fig, "certificate-slack-nats")

for r in ledger:
    c = r["_call"]
    head = f"{S.SUBSTRATE_NAMES[c['substrate']]}, b = {c['b']}"
    for side in ("sg", "eb"):
        print(split_line(head, synthetic_split[(exact_arm(c), side)], side))
    gap_h = np.array([S.arr(r, k)[-1] for k, _, _ in S.DIST_H_SHARES])
    gap_eb = np.array([S.arr(r, k)[-1] for k, _, _ in S.EB_SHARES])
    gap_avg = np.array([S.arr(r["sub_shares"], k)[-1] for k, _, _ in S.AVG_SHARES])
    print(" " * len(head), f"substitution share at the horizon {gap_h[3] / gap_h.sum():.4f} (sub-Gaussian distance), "
          f"{gap_eb[3] / gap_eb.sum():.4f} (empirical-Bernstein distance), "
          f"{gap_avg[6] / gap_avg.sum():.4f} (sub-Gaussian averaged side)")
    avg_closure = abs(gap_avg.sum() - (r["Uh_sub"][-1] - r["f_gap_avg"][-1])) / gap_avg.sum()
    print(" " * len(head), f"averaged-side components against the averaged-side gap: relative difference "
          f"{avg_closure:.1e}")
h = ex_rows["quad_b1"]["trajectory"][-1]
print(f"quadratic, b = 1: exact sub-Gaussian certificate {h['exact_sg_upper']:.4g} against a source of {h['Uh']:.4g} "
      f"(squared distance); the time-t test's slack at the maximizer is {h['sg_split_resid']:.4g}")

# %% [markdown]
# ## The conservatism relation along a run
#
# Two recorded series per run at $b=32$ on both synthetic substrates: the measured substitution component of the
# sub-Gaussian certificate, and $(\sqrt{\bar\rho}-1)$ times the boundary at the latent clock, which the legend names
# the relation with $\zeta = 1$: the conservatism relation with its stitching correction set to one. The lower row
# is their ratio. Printed at three quarters of the text width from a figure
# a little narrower than that, so the type is set at 8.5 pt.
#
# Input: `results/certificate_ledger_trajectories.json`.

# %%
T_FROM = 40.0  # the last three decades of the runs to 40,000

with plt.rc_context(S.text_sizes(8.5)):
    runs = [r for r in ledger if r["_call"]["b"] == 32]
    runs.sort(key=lambda r: list(S.SUBSTRATE_NAMES).index(r["_call"]["substrate"]))
    fig, axes = plt.subplots(2, 2, figsize=(5.33, 3.3), sharex="col",
                             gridspec_kw={"height_ratios": [2.2, 1.0], "hspace": 0.08, "wspace": 0.28})
    for j, r in enumerate(runs):
        t = S.arr(r, "t")
        meas = S.arr(r, "S_obs_h")
        pred = np.asarray(r["extras"]["obs_pred_h"], dtype=float)
        top, bot = axes[0, j], axes[1, j]
        top.loglog(t, meas, color=S.OKABE_ITO["blue"], lw=1.4, label="measured")
        top.loglog(t, pred, color=S.OKABE_ITO["orange"], lw=1.4, ls="--", label=r"relation with $\zeta = 1$")
        name = S.SUBSTRATE_NAMES[r["_call"]["substrate"]]
        top.set_title(f"{name}, $b=32$", pad=3)
        ratio = meas / pred
        bot.semilogx(t, ratio, color="black", lw=1.1)
        bot.axhline(1.0, color=S.OKABE_ITO["grey"], lw=0.7)
        bot.axvspan(t[0], T_FROM, color=S.OKABE_ITO["grey"], alpha=0.15, lw=0)
        late = t >= T_FROM
        bot.set_ylim(0.99, 1.15)
        bot.set_xlim(t[0], t[-1])
        bot.set_xlabel("iteration $t$", labelpad=1)
        print(f"{name}: ratio over t >= {T_FROM:g} in [{ratio[late].min():.5f}, {ratio[late].max():.5f}], "
              f"overall largest {ratio.max():.5f} at t = {t[ratio.argmax()]:g}")
    axes[0, 0].set_ylabel("substitution component\n(squared distance)")
    axes[1, 0].set_ylabel("ratio")
    # One row above the panels: inside a panel the legend's longer name meets the curve, which crosses every corner.
    # The figure's height allows for the legend row above the panels.
    handles, names = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", bbox_to_anchor=(0.5, 0.95), ncol=2, frameon=False,
               handlelength=2.2, columnspacing=1.6, borderaxespad=0.0)
    for ax in axes.flat:
        ax.tick_params(length=2.5, pad=1.5)
    S.save(fig, "certificate-self-inflation")

# %% [markdown]
# ## The recipe envelopes against the candidate-indexed certificate
#
# Left: the ridge problem of the recipe, 20 seeds to $10^6$. Middle: TD(0) on FrozenLake under the gradient bound
# $G=1$, 10 seeds to $10^6$. Each curve on these two panels is the seed median, with the 10th to 90th percentile band.
# Right: one forest-cover run at $b=256$, with the empirical-Bernstein certificate on the same trajectory and the
# candidate-indexed certificate indexed by gradient evaluations (solid) and by steps (dashed).
#
# On the left and right the mixture and stitching curves use the sums of the recipe's text (`dm`, `St`). The rows also
# hold the sub-gamma forms (`dmG`, `StG`), which are not drawn here. In the middle the stitching curve uses sub-gamma
# sums in the per-step form (`st`); the rows also hold the running-maximum form (`st_rm`), not drawn.
#
# Inputs: `results/recipe_ridge_t1e6_per_cell.jsonl`, `results/recipe_td_frozenlake_g1_per_cell.jsonl`,
# `results/recipe_forest_cover_per_cell.jsonl` and `results/forest_cover_per_example_per_cell.jsonl`.

# %%
# key -> (label, colour, linestyle, width, marker, marker size, first marked checkpoint)
RECIPE = {"w": ("betting envelope", "#663300", "-", 1.0, "o", 3.4, 1),
          "dm": ("discrete-mixture envelope", "#00868B", (0, (4, 2)), 1.0, "D", 3.0, 3),
          "St": ("stitching envelope", "#7B3F8C", (0, (1, 1.5)), 1.2, "v", 3.6, 5),
          "Z": ("realized error", S.OKABE_ITO["grey"], "-", 1.1, None, None, None),
          "Ueb": ("empirical-Bernstein certificate", S.OKABE_ITO["vermillion"], "-", 1.1, None, None, None),
          "cand": ("candidate-indexed certificate", "black", "-", 1.6, None, None, None),
          "cand_step": ("the same, indexed by steps", "black", "--", 0.9, None, None, None)}


def line_style(key: str) -> dict:
    _, color, ls, lw, marker, ms, _ = RECIPE[key]
    style = {"color": color, "ls": ls, "lw": lw}
    if marker:
        style.update(marker=marker, ms=ms, mfc=color, mec="white", mew=0.3)
    return style


def series(rows, get):
    """(t, values): one row per seed, one column per checkpoint the first run recorded."""
    ts = [x["t"] for x in rows[0]["trajectory"]]
    vals = np.array([[get(next(x for x in r["trajectory"] if x["t"] == t)) for t in ts] for r in rows])
    return np.array(ts), vals


def draw(ax, t, vals, key):
    """The seed median with its 10th to 90th percentile band, or the one run."""
    if vals.shape[0] > 1:
        lo, hi = np.percentile(vals, [10, 90], axis=0)
        ax.fill_between(t, lo, hi, color=RECIPE[key][1], alpha=0.18, lw=0)
    first_mark = RECIPE[key][6]
    ax.plot(t, np.median(vals, axis=0), markevery=None if first_mark is None else (first_mark, 6), **line_style(key))


ridge = S.read_rows("recipe_ridge_t1e6_per_cell.jsonl")
td = S.read_rows("recipe_td_frozenlake_g1_per_cell.jsonl")
fc = [r for r in S.read_rows("recipe_forest_cover_per_cell.jsonl") if r["cell_id"].startswith("partA_full_b256")]
fx = [r for r in S.read_rows("forest_cover_per_example_per_cell.jsonl") if r["cell_id"].startswith("full_b256")]
assert (len(ridge), len(td), len(fc), len(fx)) == (20, 10, 1, 1)

# The axes' height and the drop from their lower edge to the top of the legend, in points.
AXES_HEIGHT, LEGEND_DROP = 141.3921988856, 23.8750827261
FIG_HEIGHT = 3.4
bottom = 0.88 - AXES_HEIGHT / (72 * FIG_HEIGHT)
fig = plt.figure(figsize=(6.5, FIG_HEIGHT))
grid = fig.add_gridspec(1, 3, wspace=0.3, bottom=bottom)
axes = grid.subplots()

ax = axes[0]
for key in ("w", "dm", "St"):
    draw(ax, *series(ridge, lambda x, k=key: x["env"][k]["R"]), key)
draw(ax, *series(ridge, lambda x: x["Z"]), "Z")
with_candidate = [{"trajectory": [x for x in r["trajectory"] if "candidate" in x]} for r in ridge]
draw(ax, *series(with_candidate, lambda x: x["candidate"]["cert_last"]), "cand")
ax.set_title("ridge problem of the recipe\n$d = 5$, 20 seeds", pad=3)

ax = axes[1]
for key, field in (("w", "bet"), ("St", "st"), ("Z", "Z")):
    draw(ax, *series(td, lambda x, f=field: x[f]), key)
draw(ax, *series(td, lambda x: x["candidate"]["cert_last"]), "cand")
ax.set_title("TD(0) on FrozenLake\n$G = 1$, 10 seeds", pad=3)

ax = axes[2]
for key, field in (("w", "R_w"), ("dm", "R_dm"), ("St", "R_St"), ("Ueb", "Ueb"), ("Z", "Z")):
    draw(ax, *series(fc, lambda x, f=field: x[f]), key)
for key, field in (("cand_step", "cert_step"), ("cand", "cert_example")):
    draw(ax, *series(fx, lambda x, f=field: x[f]), key)
ax.set_title("forest cover, $b = 256$\none run", pad=3)

for ax in axes:
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("iteration $t$", labelpad=1)
    ax.tick_params(length=2, pad=1.5)
axes[0].set_ylabel(r"bound on $\|x_{t+1}-x^\star\|^2$")
handles = [Line2D([], [], label=RECIPE[k][0], **line_style(k)) for k in ("w", "dm", "St", "Z", "Ueb", "cand", "cand_step")]
fig.legend(handles=handles, ncol=3, loc="upper center", bbox_to_anchor=(0.5125, bottom - LEGEND_DROP / (72 * FIG_HEIGHT)),
           frameon=False, handlelength=2.0, columnspacing=1.0, handletextpad=0.5, borderaxespad=0.0, labelspacing=0.35)
S.save(fig, "certificate-recipe-envelopes")

final = {"ridge": {k: float(np.median([r["measurements"]["final"]["env"][k]["R"] for r in ridge])) for k in ("w", "dm", "St")},
         "TD(0)": {k: float(np.median([r["measurements"]["final"][k] for r in td])) for k in ("bet", "st")},
         "forest cover": {k: float(fc[0]["measurements"]["final"][k]) for k in ("R_w", "R_dm", "R_St")}}
cert = {"ridge": float(np.median([r["measurements"]["final"]["candidate"]["cert_last"] for r in ridge])),
        "TD(0)": float(np.median([r["measurements"]["final"]["candidate"]["cert_last"] for r in td])),
        "forest cover": float(fx[0]["measurements"]["final"]["cert_example"])}
for name, envelopes in final.items():
    print(f"{name}: final envelope over candidate-indexed certificate, "
          + ", ".join(f"{k} {v / cert[name]:.2f}" for k, v in envelopes.items()))

# %% [markdown]
# ## Six predictable schedules under the certificate
#
# Six schedules on the two synthetic substrates at $b=32$ to $T=20{,}000$. Left: the certified empirical-Bernstein
# envelope (opaque) and the realized error (faint). Right: the scaled stepsize $\mu t\eta_t$ of the same runs, from
# the recorded stepsizes. Its vertical range is narrowed to the classical family, so the constant stepsizes and the
# square-root stepsize leave the frame upward.
#
# The cell prints each run's smallest and final certified envelope, the greedy rule's scaled stepsize over the last
# decade with its fitted late-run decay exponent, and the smallest final share of the substitution component, measured
# at the optimizer, in the empirical-Bernstein gap over the twelve runs. No share is drawn: the split of these runs'
# certificates at the farthest candidate is not computed.
#
# Input: `results/certificate_schedules_trajectories.json`.

# %%
T_LATE = 2000.0  # the last decade of the runs

sched = S.schedule_runs()
fig, axes = plt.subplots(2, 2, figsize=(6.9, 3.75), gridspec_kw={"hspace": 0.12, "wspace": 0.3})
substitution_shares = []
for i, (skey, sname) in enumerate(S.SUBSTRATES):
    axU, axE = axes[i]
    for _, _, lab, col, ls in S.SCHEDULES:
        r = sched[(skey, lab)]
        t = S.arr(r, "t")
        U = S.arr(r, "Ueb")
        axU.loglog(t, U, color=S.OKABE_ITO[col], ls=ls, lw=1.1)
        axU.loglog(t, S.arr(r, "Z_next"), color=S.OKABE_ITO[col], ls=ls, lw=0.8, alpha=0.3)
        axE.semilogx(t, S.MU * t * S.arr(r, "eta"), color=S.OKABE_ITO[col], ls=ls, lw=1.35 if lab == "greedy" else 1.1)
        parts = np.array([float(S.arr(r, k)[-1]) for k, _, _ in S.EB_SHARES])
        substitution_shares.append((parts[3] / parts.sum(), sname, lab))
        print(f"{sname}, {lab}: smallest certified envelope {U.min():.4g} at t = {t[U.argmin()]:g}, final certified "
              f"envelope {U[-1]:.3g}, final realized error {r['Z_next'][-1]:.3g}")
    g = sched[(skey, "greedy")]
    t, eta = S.arr(g, "t"), S.arr(g, "eta")
    late = t >= T_LATE
    scaled = S.MU * t[late] * eta[late]
    slope = np.polyfit(np.log(t[late]), np.log(eta[late]), 1)[0]
    print(f"{sname}: greedy mu t eta_t over t >= {T_LATE:g} in [{scaled.min():.4f}, {scaled.max():.4f}], median "
          f"{np.median(scaled):.4f}, late slope {slope:.4f}")
    axU.set_xlim(4, 2e4)
    axU.set_ylabel(f"{sname}\ncertified envelope,\nrealized error (faint)")
    axE.set_xlim(4, 2e4)
    axE.set_ylim(0, 2.6)
    axE.set_yticks([0, 1, 2])
    axE.set_ylabel(r"$\mu\,t\,\eta_t$")
    if i == 1:
        axU.set_xlabel("iteration $t$", labelpad=1)
        axE.set_xlabel("iteration $t$", labelpad=1)
    else:
        axU.set_xticklabels([])
        axE.set_xticklabels([])
    for ax in axes[i]:
        ax.tick_params(length=2, pad=1.5)
sched_h = [Line2D([], [], color=S.OKABE_ITO[col], ls=ls, lw=1.1, label=lab) for _, _, lab, col, ls in S.SCHEDULES]
kw = {"frameon": False, "handlelength": 1.8, "columnspacing": 1.0, "handletextpad": 0.4, "borderaxespad": 0.0,
      "labelspacing": 0.3}
axes[1, 0].legend(handles=sched_h, ncol=3, loc="upper left", bbox_to_anchor=(-0.25, -0.3), **kw)
S.save(fig, "certificate-schedules")

share, sname, lab = min(substitution_shares)
print(f"smallest final substitution share over the twelve runs: {share:.4f} ({sname}, {lab})")

# %% [markdown]
# ## The exact certificates against the source's, in nats
#
# Each certificate bounds the squared distance of the last iterate to the optimizer. Read as information under the
# Gaussian reading of SGD with unit covariance, a squared distance $z$ is $z/2$ nats of comparator information, so
# every curve here is halved. For each forest-cover run: the source's sub-Gaussian and empirical-Bernstein
# certificates; their exact certificates, the smallest certificate each boundary allows (the sub-Gaussian one exact,
# the empirical-Bernstein one as a bracket); the exact certificate of the candidate-indexed betting test, indexed by
# gradient evaluations (a bracket whose upper end is the value the paper's shell bound computes); and the realized
# error. The band between a source certificate and its exact certificate is the slack a certificate with that boundary
# can remove. The cell prints the horizon values and ratios the text quotes.
#
# Inputs: `results/exact_certificate_per_cell.jsonl`, `results/exact_betting_per_cell.jsonl`.

# %%
EXACT_ARMS = [("cov50k_b1", "$b=1$, 50,000-example pool"), ("cov_b256", "$b=256$, full pool"),
              ("cov_b1024", "$b=1024$, full pool")]
bet_rows = {r["config"]["arm"]: r for r in S.read_rows("exact_betting_per_cell.jsonl")}

fig = plt.figure(figsize=(6.9, 3.0))
outer = fig.add_gridspec(2, 1, height_ratios=[2.55, 0.42], hspace=0.42)
axes = outer[0].subgridspec(1, 3, wspace=0.3).subplots()
legax = fig.add_subplot(outer[1])
legax.axis("off")
for ax, (arm, title) in zip(axes, EXACT_ARMS):
    tr = ex_rows[arm]["trajectory"]
    t = np.array([p["t"] for p in tr], dtype=float)
    col = lambda k: np.array([p.get(k, np.nan) for p in tr], dtype=float) * NAT  # noqa: E731
    ax.loglog(t, col("Uh"), color=S.OKABE_ITO["orange"], lw=1.1, label="sub-Gaussian, source")
    ax.fill_between(t, col("exact_sg_lower"), col("exact_sg_upper"), color=S.OKABE_ITO["orange"], alpha=0.35, lw=0)
    ax.loglog(t, col("exact_sg_upper"), color=S.OKABE_ITO["orange"], lw=1.1, ls="--", label="sub-Gaussian, exact")
    ax.loglog(t, col("Ueb"), color=S.OKABE_ITO["vermillion"], lw=1.3, label="empirical Bernstein, source")
    eb = [p for p in tr if "exact_eb_upper" in p and p.get("exact_eb_lower") is not None]
    teb = np.array([p["t"] for p in eb], dtype=float)
    lo = np.array([p["exact_eb_lower"] for p in eb]) * NAT
    up = np.array([p["exact_eb_upper"] for p in eb]) * NAT
    ax.fill_between(teb, lo, up, color=S.OKABE_ITO["vermillion"], alpha=0.35, lw=0)
    ax.loglog(teb, up, color=S.OKABE_ITO["vermillion"], lw=1.3, ls="--", label="empirical Bernstein, exact")
    ax.fill_between(teb, up, np.interp(teb, t, col("Ueb")), color=S.OKABE_ITO["vermillion"], alpha=0.08, lw=0)
    bt = bet_rows[arm]["trajectory"]
    tb = np.array([p["t"] for p in bt], dtype=float)
    # Black, as the candidate-indexed certificate is drawn in the recipe-envelope figure.
    ax.fill_between(tb, np.array([p["exact_lower"] for p in bt]) * NAT, np.array([p["exact_upper"] for p in bt]) * NAT,
                    color="black", alpha=0.25, lw=0)
    ax.loglog(tb, np.array([p["exact_upper"] for p in bt]) * NAT, color="black", lw=1.1, ls=":",
              label="candidate-indexed, shell bound")
    ax.loglog(t, col("Z_next"), color=S.OKABE_ITO["grey"], lw=1.0, label="realized error")
    ax.set_xlim(t[0], t[-1])
    ax.set_title(f"forest cover\n{title}", pad=3)
    ax.set_xlabel("iteration $t$", labelpad=1)
    ax.tick_params(length=2, pad=1.5)
axes[0].set_ylabel("comparator information\n(nats, unit covariance)")
handles, labels = axes[-1].get_legend_handles_labels()
legax.legend(handles, labels, ncol=3, loc="upper left", bbox_to_anchor=(-0.02, 1.0), frameon=False, handlelength=1.6,
             columnspacing=1.0, handletextpad=0.4, borderaxespad=0.0, labelspacing=0.3)
S.save(fig, "certificate-exact")

for arm, title in EXACT_ARMS:
    h = ex_rows[arm]["trajectory"][-1]
    b = bet_rows[arm]["trajectory"][-1]
    print(f"{title}: realized {h['Z_next'] * NAT:.4g} nats | sub-Gaussian {h['Uh'] * NAT:.4g} -> exact "
          f"[{h['exact_sg_lower'] * NAT:.4g}, {h['exact_sg_upper'] * NAT:.4g}] (ratio "
          f"{h['Uh'] / h['exact_sg_upper']:.4f}-{h['Uh'] / h['exact_sg_lower']:.4f}) | empirical Bernstein "
          f"{h['Ueb'] * NAT:.4g} -> exact [{h['exact_eb_lower'] * NAT:.4g}, {h['exact_eb_upper'] * NAT:.4g}] (ratio "
          f"{h['Ueb'] / h['exact_eb_upper']:.3f}-{h['Ueb'] / h['exact_eb_lower']:.3f}) | betting exact "
          f"[{b['exact_lower'] * NAT:.4g}, {b['exact_upper'] * NAT:.4g}] (paper's value {b['paper'] * NAT:.4g})")
    print(" " * len(title), f"  shell bound over the betting test's exact lower end {b['paper'] / b['exact_lower']:.4f}; "
          f"exact empirical-Bernstein lower end over the shell bound {h['exact_eb_lower'] / b['paper']:.4f}")
