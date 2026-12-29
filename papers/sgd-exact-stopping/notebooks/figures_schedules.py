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
# # The schedule figures
#
# This notebook draws four figures of the paper from stored rows.
#
# 1. `certificate-covertype-schedule-benchmark.pdf`: the six schedules on the forest-cover protocol.
# 2. `certificate-terminal-recovery.pdf`: the terminal-recovery regime map.
# 3. `certificate-separability.pdf`: the three separability pools.
# 4. `certificate-schedule-seeds.pdf`: the twenty-seed schedule sweep.
#
# The scaled stepsize $\mu t \eta_t$ of the six schedules is drawn in the right column of the six-schedule
# figure, by the ledger notebook, which also prints its late-run range and decay exponent.
#
# **What it reads.** Stored rows in `../results/`, named in each section below. No run is repeated
# here. It computes summaries of those rows, such as medians and paired per-seed ratios. The marks of
# the two schedule benchmarks are jittered sideways with seeded random generators. Both benchmark
# figures list the six schedules in the order of the six-schedule figure (`SCHEDULES`).
#
# **What it writes.** The four PDFs in `../figures/`, without a timestamp. Each is drawn at its printed
# width, so its text prints at 8.3 pt and its line widths are printed widths.
#
# **What it costs.** Seconds on a CPU, with NumPy and Matplotlib.

# %%
import json

import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
from matplotlib.gridspec import GridSpec
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D

from plot_style import (
    AVG_LABEL,
    DIST_LABEL,
    OKABE_ITO,
    RESULTS,
    SCHEDULES,
    SUBSTRATES,
    all_columns_runs,
    arr,
    read_rows,
    save,
)


# %% [markdown]
# ## The forest-cover schedule benchmark
#
# `forest_cover_schedule_benchmark_per_cell.jsonl` holds 120 rows: six schedules by twenty seeds, on the
# forest-cover protocol with the ten quantitative columns standardized and the binary indicators left as
# they are (the paper's reading of the source's "dense features"), at $b = 256$ and $T = 20{,}000$.
#
# Left: the final certified empirical-Bernstein envelope (schedule color, filled) and the final
# realized error (gray, open), one mark per seed. Each certified median is printed above its marks.
# Right: paired per-seed ratios of the greedy rule against the two classical schedules.

# %%
per: dict[str, dict[int, dict]] = {}
for row in read_rows("forest_cover_schedule_benchmark_per_cell.jsonl"):
    per.setdefault(row["config"]["schedule"], {})[row["config"]["seed"]] = row["measurements"]
seeds = sorted(next(iter(per.values())))

# (row key, display label, color), in the order of the six-schedule figure, which `SCHEDULES` fixes.
BENCHMARK_KEYS = {
    r"$1/(\mu t)$": "classic-1-over-mu-t",
    r"$2/(\mu(t+1))$": "lsb-2-over-mu-t-plus-1",
    r"constant $0.03/\mu$": "const-0.03-over-mu",
    r"constant $0.1/\mu$": "const-0.1-over-mu",
    "square-root stepsize": "intrinsic-clock",
    "greedy": "cert-greedy-eb",
}
BENCHMARK = [(BENCHMARK_KEYS[label], label, OKABE_ITO[color]) for _, _, label, color, _ in SCHEDULES]
MARK_S, BAR_LW, EDGE_LW = 8.8, 1.75, 0.71
rng = np.random.default_rng(0)

fig, (axl, axr) = plt.subplots(1, 2, figsize=(6.54, 2.87), constrained_layout=True,
                               gridspec_kw={"width_ratios": [1.45, 1.0]})

for i, (key, _label, color) in enumerate(BENCHMARK):
    u = np.array([per[key][s]["final_Ueb"] for s in seeds])
    z = np.array([per[key][s]["final_Z"] for s in seeds])
    jit = rng.uniform(-0.10, 0.10, size=len(seeds))
    axl.scatter(i - 0.17 + jit, u, s=MARK_S, color=color, alpha=0.75, linewidths=0, zorder=3)
    axl.scatter(i + 0.17 + jit, z, s=MARK_S, facecolors="none", edgecolors=OKABE_ITO["grey"],
                linewidths=EDGE_LW, zorder=3)
    for x0, vals, c in [(i - 0.17, u, color), (i + 0.17, z, OKABE_ITO["grey"])]:
        axl.hlines(np.median(vals), x0 - 0.14, x0 + 0.14, color=c, lw=BAR_LW, zorder=4)

# Each certified median, to three significant figures in plain digits, above the highest mark of its
# schedule.
lift = {i: 2.2 for i in range(len(BENCHMARK))}
for i, (key, _label, _color) in enumerate(BENCHMARK):
    u = np.array([per[key][s]["final_Ueb"] for s in seeds])
    med = float(np.median(u))
    e = int(np.floor(np.log10(med)))
    r = round(med, -e + 2)
    txt = f"{r:.{max(0, -e + 2)}f}" if r < 1000 else f"{int(round(r)):,}"
    print(f"{key}: certified median {med:.6g}, printed {txt}")
    # A white outline keeps the label clear of the gridline behind it. It is a white copy drawn
    # underneath, so the label itself stays text in the PDF.
    axl.text(i - 0.17, u.max() * lift[i], txt, color="white", ha="center", va="bottom", zorder=4.9,
             path_effects=[pe.withStroke(linewidth=2.4, foreground="white")])
    axl.text(i - 0.17, u.max() * lift[i], txt, color="black", ha="center", va="bottom", zorder=5)

axl.set_yscale("log")
axl.yaxis.set_major_locator(matplotlib.ticker.LogLocator(numticks=12))
axl.yaxis.set_minor_locator(matplotlib.ticker.LogLocator(subs="auto", numticks=12))
lo, hi = axl.get_ylim()
axl.set_ylim(lo, hi * 12)
axl.set_xlim(-0.85, len(BENCHMARK) - 0.4)
axl.set_xticks(range(len(BENCHMARK)))
axl.set_xticklabels([b[1] for b in BENCHMARK], rotation=28, ha="right")
axl.set_ylabel("final value at $T = 20{,}000$")
axl.grid(True, axis="y", which="major", lw=0.32, alpha=0.35)
# The legend sits above the panel, in one row: inside it would cover the marks and labels of the constant
# stepsizes, which stand third and fourth in the shared schedule order.
axl.legend(handles=[
    Line2D([], [], marker="o", ls="none", color=OKABE_ITO["black"], markersize=4,
           label="certified envelope (EB)"),
    Line2D([], [], marker="o", ls="none", markerfacecolor="none",
           markeredgecolor=OKABE_ITO["grey"], markersize=4, label="realized error"),
], loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, frameon=False, borderaxespad=0.2,
    handletextpad=0.3, columnspacing=1.2)

comparisons = [("classic-1-over-mu-t", "final_Ueb", 0.0, True),
               ("classic-1-over-mu-t", "final_Z", 1.0, False),
               ("lsb-2-over-mu-t-plus-1", "final_Ueb", 2.6, True),
               ("lsb-2-over-mu-t-plus-1", "final_Z", 3.6, False)]
ref_color = {"classic-1-over-mu-t": OKABE_ITO["blue"], "lsb-2-over-mu-t-plus-1": OKABE_ITO["orange"]}
for ref, what, x0, certified in comparisons:
    ratio = (np.array([per["cert-greedy-eb"][s][what] for s in seeds])
             / np.array([per[ref][s][what] for s in seeds]))
    jit = rng.uniform(-0.10, 0.10, size=len(seeds))
    c = ref_color[ref]
    if certified:
        axr.scatter(x0 + jit, ratio, s=10.0, color=c, alpha=0.8, linewidths=0, zorder=3)
    else:
        axr.scatter(x0 + jit, ratio, s=10.0, facecolors="none", edgecolors=c, linewidths=EDGE_LW, zorder=3)
    axr.hlines(np.median(ratio), x0 - 0.18, x0 + 0.18, color=c, lw=BAR_LW, zorder=4)
axr.axhline(1.0, color=OKABE_ITO["grey"], lw=0.71, ls="--", zorder=2)
axr.set_yscale("log")
axr.set_yticks([0.25, 0.5, 1.0, 2.0])
axr.set_yticklabels(["0.25", "0.5", "1", "2"])
axr.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
axr.set_xlim(-0.6, 4.2)
axr.set_xticks([0.5, 3.1])
axr.set_xticklabels([r"vs $1/(\mu t)$", r"vs $2/(\mu(t+1))$"])
axr.set_ylabel("per-seed ratio, greedy / reference")
axr.grid(True, axis="y", which="major", lw=0.32, alpha=0.35)
save(fig, "certificate-covertype-schedule-benchmark")

# %% [markdown]
# ## The terminal-recovery regime map
#
# Three substrates, two minibatch sizes, two starting envelopes and three seeds, at the matched
# stepsize. The synthetic rows are in `terminal_recovery_per_cell.jsonl`. The rows of ridge logistic
# on the forest-cover pool, with the ten quantitative columns standardized, are in
# `forest_cover_terminal_recovery_per_cell.jsonl`; the figure names that problem ridge logistic, as the
# paper does.
# Each marker is one seed's maximum recovered fraction of the averaged-side gap over its recorded
# checkpoints. Within a row each of the four variants has its own lane, and the three seeds of a
# variant share it.

# %%
SUBSTRATE_LABEL = {"quad": "quadratic", "logistic": "logistic pool", "covtype-logistic": "ridge logistic"}
MAP_SUBSTRATES = ["quad", "logistic", "covtype-logistic"]
ARMS = [(sub, b, r0) for sub in MAP_SUBSTRATES for b in (32, 256) for r0 in ("protocol", "loose")]
VARIANTS = [("h", "observable sub-Gaussian", OKABE_ITO["orange"], "s", True),
            ("eb", "observable EB", OKABE_ITO["vermillion"], "^", True),
            ("h_oracle", "oracle sub-Gaussian", OKABE_ITO["orange"], "s", False),
            ("eb_oracle", "oracle EB", OKABE_ITO["vermillion"], "^", False)]
LANES = (-0.33, -0.11, 0.11, 0.33)
FILLED_S, OPEN_S, OPEN_LW = 10.6, 7.9, 0.61

cells: dict[tuple, list[dict]] = {a: [] for a in ARMS}
for name, kept in [("terminal_recovery_per_cell.jsonl", ("quad", "logistic")),
                   ("forest_cover_terminal_recovery_per_cell.jsonl", ("covtype-logistic",))]:
    for row in read_rows(name):
        cfg = row["config"]
        if cfg["substrate"] in kept:
            cells[(cfg["substrate"], cfg["b"], cfg["R0"])].append(row["measurements"]["max_rec_frac"])
assert all(len(v) == 3 for v in cells.values())

fig, ax = plt.subplots(figsize=(5.89, 4.35), constrained_layout=True)
ypos, ylabels = [], []
y = 0.0
for sub in MAP_SUBSTRATES:
    for b in (32, 256):
        for r0 in ("protocol", "loose"):
            for lane, (vkey, _lab, color, marker, filled) in zip(LANES, VARIANTS):
                xs = np.array([v[vkey] for v in cells[(sub, b, r0)]])
                ys = np.full(len(xs), y + lane)
                if filled:
                    ax.scatter(xs, ys, s=FILLED_S, color=color, alpha=0.85, linewidths=0, marker=marker, zorder=3)
                else:
                    ax.scatter(xs, ys, s=OPEN_S, facecolors="none", edgecolors=color, linewidths=OPEN_LW,
                               marker=marker, zorder=3)
            ypos.append(y)
            ylabels.append(f"{SUBSTRATE_LABEL[sub]}, $b={b}$, $R_0$ {r0}")
            y += 1
    y += 0.6
ax.axvline(0.05, color=OKABE_ITO["grey"], lw=0.81, ls="--", zorder=2)
ax.set_xscale("log")
ax.set_xlim(1e-7, 0.6)
ax.set_ylim(-0.7, y - 0.9)
ax.invert_yaxis()
ax.set_yticks(ypos)
ax.set_yticklabels(ylabels)
ax.set_xlabel("maximum recovered fraction of the averaged-side gap")
ax.grid(True, axis="x", which="major", lw=0.32, alpha=0.35)
handles = []
for _vkey, lab, color, marker, filled in VARIANTS:
    if filled:
        handles.append(Line2D([], [], marker=marker, ls="none", color=color, markersize=4.9, label=lab))
    else:
        handles.append(Line2D([], [], marker=marker, ls="none", markerfacecolor="none",
                              markeredgecolor=color, markersize=4.9, label=lab))
# The 5% line is named in the legend: a label beside the line would sit on the ridge-logistic markers.
handles.append(Line2D([], [], color=OKABE_ITO["grey"], lw=0.81, ls="--", label="5% of the gap"))
ax.legend(handles=handles, loc="upper left", frameon=True, framealpha=1.0, facecolor="white",
          edgecolor="none", borderaxespad=0.15, ncol=1)
save(fig, "certificate-terminal-recovery")

# %% [markdown]
# ## The separability pools
#
# Three synthetic classification pools, of increasing class separability, rescaled to one shared
# gradient bound, at $b = 256$ and $T = 20{,}000$, from
# `forest_cover_decomposition_all_columns_trajectories.json`.
#
# The empirical-Bernstein certificate and the realized error on both performance measures, shading
# darkening with separability, against the shared worst-case bound. The cell prints the substitution
# component's share of each pool's final empirical-Bernstein distance gap, measured at the optimizer.
# No share is drawn: the split of these runs' certificates at the worst consistent optimum is not
# computed.

# %%
trajectories = all_columns_runs()

POOLS = [("A", "pool A (least separable)", 0.35), ("B", "pool B", 0.65), ("C", "pool C (most separable)", 1.0)]

fig = plt.figure(figsize=(7.65, 3.95))
outer = GridSpec(2, 1, figure=fig, height_ratios=[1.3, 0.42], hspace=0.42)
gtop = outer[0].subgridspec(1, 2, wspace=0.32)
legax = fig.add_subplot(outer[1])
legax.axis("off")
top = [fig.add_subplot(gtop[0, 0]), fig.add_subplot(gtop[0, 1])]
for side, (ax, ukey, zkey, ylab) in enumerate(zip(top, ("Ueb", "Ueb_sub"), ("Z_next", "f_gap_avg"),
                                                  (DIST_LABEL, AVG_LABEL))):
    for nm, _, shade in POOLS:
        r = trajectories[f"{nm}_b256"]
        t = arr(r, "t")
        ax.loglog(t, arr(r, ukey), color=OKABE_ITO["vermillion"], alpha=shade, lw=1.32)
        ax.loglog(t, arr(r, zkey), color=OKABE_ITO["grey"], alpha=shade, lw=1.1)
    r0 = trajectories["B_b256"]
    ax.loglog(arr(r0, "t"), arr(r0, "Uwc" if side == 0 else "Uwc_sub"), color=OKABE_ITO["blue"], ls="-.", lw=1.21)
    ax.set_xlim(arr(r0, "t")[0], arr(r0, "t")[-1])
    ax.set_xlabel("iteration $t$", labelpad=1)
    ax.set_ylabel(ylab)
    ax.set_title("distance" if side == 0 else "averaged side", pad=3)
    ax.tick_params(length=2.2, pad=1.65)
handles = [Line2D([], [], color=OKABE_ITO["blue"], ls="-.", lw=1.21, label="shared worst-case bound"),
           Line2D([], [], color=OKABE_ITO["vermillion"], lw=1.32, label="empirical-Bernstein certificate"),
           Line2D([], [], color=OKABE_ITO["grey"], lw=1.1, label="realized error")]
# The key of a pool shows the shades of its two curves, the certificate and the realized error.
handles += [(Line2D([], [], color=OKABE_ITO["vermillion"], alpha=s, lw=1.32), Line2D([], [], color=OKABE_ITO["grey"], alpha=s, lw=1.1)) for *_, s in POOLS]
names = [h.get_label() for h in handles[:3]] + [lab for _, lab, _ in POOLS]
legend_kw = {"frameon": False, "handlelength": 1.6, "columnspacing": 1.0, "handletextpad": 0.4,
             "borderaxespad": 0.0, "labelspacing": 0.3}
legax.legend(handles, names, ncol=2, loc="upper left", bbox_to_anchor=(-0.02, 1.0), handler_map={tuple: HandlerTuple(ndivide=None, pad=0.0)},
             **(legend_kw | {"handlelength": 2.4}))
save(fig, "certificate-separability")
for nm, lab, _ in POOLS:
    r = trajectories[f"{nm}_b256"]
    parts = np.array([arr(r, k)[-1] for k in ("S_init", "S_curv", "S_proj", "S_obs_env_eb", "S_obs_dir_eb", "S_bnd_eb")])
    print(f"{lab}: substitution share of the final empirical-Bernstein distance gap {parts[3] / parts.sum():.4f}")

# %% [markdown]
# ## The twenty-seed sweep
#
# The final certified envelope and the final realized error at twenty seeds, for the six schedules on
# the two synthetic substrates, at $b = 32$ and $T = 20{,}000$, from `schedule_sweep_seeds_summary.json`.
# One row per substrate, drawn as the forest-cover schedule benchmark is drawn.
#
# Left: the final certified empirical-Bernstein envelope (schedule color, filled) and the final
# realized error (gray, open), one mark per seed, with each median as a bar. Right: paired per-seed
# ratios of the greedy rule against the two classical schedules, certified (filled) and realized (open),
# on a logarithmic axis. Every seed's value is drawn. The cell prints the medians and, for each ratio,
# its range and the number of seeds on each side of one.

# %%
sweep = json.loads((RESULTS / "schedule_sweep_seeds_summary.json").read_text())["per_seed"]
# (stored name, display label, color), in the order of the six-schedule figure.
SWEEP_KEYS = {
    r"$1/(\mu t)$": "1/(mu t)",
    r"$2/(\mu(t+1))$": "2/(mu(t+1))",
    r"constant $0.03/\mu$": "const 0.03/mu",
    r"constant $0.1/\mu$": "const 0.1/mu",
    "square-root stepsize": "intrinsic clock",
    "greedy": "cert-greedy EB",
}
SWEEP = [(SWEEP_KEYS[label], label, OKABE_ITO[color]) for _, _, label, color, _ in SCHEDULES]
SWEEP_COMPARISONS = [("1/(mu t)", "U", 0.0, True), ("1/(mu t)", "Z", 1.0, False),
                     ("2/(mu(t+1))", "U", 2.6, True), ("2/(mu(t+1))", "Z", 3.6, False)]
SWEEP_REF_COLOR = {"1/(mu t)": OKABE_ITO["blue"], "2/(mu(t+1))": OKABE_ITO["orange"]}
sweep_rng = np.random.default_rng(1)

fig, axes = plt.subplots(2, 2, figsize=(6.54, 4.6), sharex="col", constrained_layout=True,
                         gridspec_kw={"width_ratios": [1.45, 1.0]})
for i, (skey, sname) in enumerate(SUBSTRATES):
    axl, axr = axes[i]
    for k, (key, label, color) in enumerate(SWEEP):
        u = np.array(sweep[f"{skey}|{key}"]["U"])
        z = np.array(sweep[f"{skey}|{key}"]["Z"])
        jit = sweep_rng.uniform(-0.10, 0.10, size=len(u))
        axl.scatter(k - 0.17 + jit, u, s=MARK_S, color=color, alpha=0.75, linewidths=0, zorder=3)
        axl.scatter(k + 0.17 + jit, z, s=MARK_S, facecolors="none", edgecolors=OKABE_ITO["grey"],
                    linewidths=EDGE_LW, zorder=3)
        for x0, vals, c in [(k - 0.17, u, color), (k + 0.17, z, OKABE_ITO["grey"])]:
            axl.hlines(np.median(vals), x0 - 0.14, x0 + 0.14, color=c, lw=BAR_LW, zorder=4)
        print(f"{sname}, {key}: certified median {np.median(u):.4g} over [{u.min():.4g}, {u.max():.4g}], "
              f"realized median {np.median(z):.4g} over [{z.min():.4g}, {z.max():.4g}]")
    axl.set_yscale("log")
    axl.yaxis.set_major_locator(matplotlib.ticker.LogLocator(numticks=12))
    axl.yaxis.set_minor_locator(matplotlib.ticker.LogLocator(subs="auto", numticks=12))
    axl.set_xlim(-0.6, len(SWEEP) - 0.4)
    axl.set_ylabel(f"{sname}\nfinal value at $T = 20{{,}}000$")
    axl.grid(True, axis="y", which="major", lw=0.32, alpha=0.35)

    for ref, what, x0, certified in SWEEP_COMPARISONS:
        ratio = np.array(sweep[f"{skey}|cert-greedy EB"][what]) / np.array(sweep[f"{skey}|{ref}"][what])
        jit = sweep_rng.uniform(-0.10, 0.10, size=len(ratio))
        c = SWEEP_REF_COLOR[ref]
        if certified:
            axr.scatter(x0 + jit, ratio, s=10.0, color=c, alpha=0.8, linewidths=0, zorder=3)
        else:
            axr.scatter(x0 + jit, ratio, s=10.0, facecolors="none", edgecolors=c, linewidths=EDGE_LW, zorder=3)
        axr.hlines(np.median(ratio), x0 - 0.18, x0 + 0.18, color=c, lw=BAR_LW, zorder=4)
        print(f"{sname}, greedy over {ref}, {'certified' if certified else 'realized'}: range "
              f"[{ratio.min():.4f}, {ratio.max():.4f}], median {np.median(ratio):.4f}, below one on "
              f"{int(np.sum(ratio < 1))} seeds, above one on {int(np.sum(ratio > 1))}")
    axr.axhline(1.0, color=OKABE_ITO["grey"], lw=0.71, ls="--", zorder=2)
    axr.set_yscale("log")
    axr.set_ylim(0.22, 2.2)
    axr.set_yticks([0.25, 0.5, 1.0, 2.0])
    axr.set_yticklabels(["0.25", "0.5", "1", "2"])
    axr.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    axr.set_xlim(-0.6, 4.2)
    axr.set_ylabel("per-seed ratio,\ngreedy / reference")
    axr.grid(True, axis="y", which="major", lw=0.32, alpha=0.35)
axes[1, 0].set_xticks(range(len(SWEEP)))
axes[1, 0].set_xticklabels([label for _, label, _ in SWEEP], rotation=28, ha="right")
axes[1, 1].set_xticks([0.5, 3.1])
axes[1, 1].set_xticklabels([r"vs $1/(\mu t)$", r"vs $2/(\mu(t+1))$"])
# Above the top panel, as in the forest-cover benchmark.
axes[0, 0].legend(handles=[
    Line2D([], [], marker="o", ls="none", color=OKABE_ITO["black"], markersize=4,
           label="certified envelope (EB)"),
    Line2D([], [], marker="o", ls="none", markerfacecolor="none",
           markeredgecolor=OKABE_ITO["grey"], markersize=4, label="realized error"),
], loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, frameon=False, borderaxespad=0.2,
    handletextpad=0.3, columnspacing=1.2)
save(fig, "certificate-schedule-seeds")
