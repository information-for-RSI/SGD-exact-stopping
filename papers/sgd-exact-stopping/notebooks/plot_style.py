"""Shared names, styles and loaders for the paper's figures.

The sizes set here are those of the saved figures. Four figures are saved narrower than their printed width and print 3
to 6% larger: certificate-exact, certificate-recipe-envelopes, certificate-schedules and certificate-self-inflation. Every
other figure is saved at its printed width, to within 0.4%, and prints at these sizes. One colour names one mechanism
wherever it appears. Every loader reads persisted rows from `results/`; nothing here re-runs an experiment.

Inputs by loader:

- `ledger_runs`: `results/certificate_ledger_trajectories.json`, the per-checkpoint arrays of the ledger runs on the
  two synthetic substrates.
- `forest_cover_runs`: `results/forest_cover_decomposition_per_cell.jsonl`, the forest-cover arms with the ten
  quantitative columns standardized and the binary indicators left as they are. This is the paper's reading of the
  source's "dense features" (the paper's appendix on the source's measurements).
- `pool_runs`: the same file, the three pools of the separability triplet.
- `all_columns_runs`: `results/forest_cover_decomposition_all_columns_trajectories.json`, the same arms with all 54
  columns standardized, and the three pools again, which do not depend on that standardization.
- `schedule_runs`: `results/certificate_schedules_trajectories.json`, six predictable schedules on the two synthetic
  substrates.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"

MU = 0.1  # the strong-convexity constant of the two synthetic substrates

OKABE_ITO = {"orange": "#E69F00", "skyblue": "#56B4E9", "bluishgreen": "#009E73",
             "yellow": "#F0E442", "blue": "#0072B2", "vermillion": "#D55E00",
             "reddishpurple": "#CC79A7", "black": "#000000", "grey": "#7F7F7F"}


def text_sizes(pt: float) -> dict:
    """The rc settings for one text size, with the thin spines of every figure."""
    return {"font.size": pt, "axes.titlesize": pt, "axes.labelsize": pt, "xtick.labelsize": pt, "ytick.labelsize": pt,
            "legend.fontsize": pt, "legend.title_fontsize": pt, "axes.linewidth": 0.6}


plt.rcParams.update(text_sizes(8.3))

# The sub-Gaussian distance ledger, the empirical-Bernstein distance ledger and the sub-Gaussian averaged-side ledger:
# (key in the persisted rows, the paper's name, colour).
DIST_H_SHARES = [("S_init", "initialization", "yellow"), ("S_curv", "curvature", "bluishgreen"),
                 ("S_proj", "projection", "reddishpurple"), ("S_obs_h", "substitution", "blue"),
                 ("S_bnd_h", "boundary", "vermillion")]
EB_SHARES = [("S_init", "initialization", "yellow"), ("S_curv", "curvature", "bluishgreen"),
             ("S_proj", "projection", "reddishpurple"), ("S_obs_env_eb", "substitution", "blue"),
             ("S_obs_dir_eb", "directional", "skyblue"), ("S_bnd_eb", "boundary", "vermillion")]
AVG_SHARES = [("initS", "initialization", "yellow"), ("round", "rounding", "grey"),
              ("terminal", "terminal distance", "orange"), ("breg", "Bregman excess", "bluishgreen"),
              ("projS", "projection", "reddishpurple"), ("jensen", "averaging (Jensen)", "black"),
              ("bnd_obs_s", "substitution", "blue"), ("bnd_noise_s", "boundary", "vermillion")]

# (distance key, averaged-side key, label, colour, linestyle, marker)
LEVELS = [("Uwc", "Uwc_sub", "worst-case bound", "blue", "-.", None),
          ("Uh", "Uh_sub", "sub-Gaussian certificate", "orange", "-", "s"),
          ("Ueb", "Ueb_sub", "empirical-Bernstein certificate", "vermillion", "-", None),
          ("Z_next", "f_gap_avg", "realized error", "grey", "-", None)]
DIST_LABEL = r"$\|x_{t+1}-x^\star\|^2$"
AVG_LABEL = r"$f(\bar x_t)-f(x^\star)$"

SUBSTRATE_NAMES = {"quad(cond=50)": "quadratic", "logistic(n=2000)": "logistic pool"}

# (schedule name in the rows, constant, display label, colour, linestyle); the two constant arms share a name and are
# told apart by their recorded stepsize.
SCHEDULES = [
    ("sched_classic", None, r"$1/(\mu t)$", "blue", "-"),
    ("sched_lsb", None, r"$2/(\mu(t+1))$", "orange", "-"),
    ("sched_constant", 0.03, r"constant $0.03/\mu$", "bluishgreen", "--"),
    ("sched_constant", 0.1, r"constant $0.1/\mu$", "bluishgreen", ":"),
    ("sched_intrinsic", None, "square-root stepsize", "reddishpurple", "-"),
    ("sched_cert_greedy", None, "greedy", "vermillion", "-"),
]
SUBSTRATES = [("quad(cond=50)", "quadratic"), ("logistic(n=2000)", "logistic pool")]


def read_rows(name: str) -> list[dict]:
    """The rows of one per-cell file in `results/`."""
    return [json.loads(line) for line in (RESULTS / name).read_text().splitlines() if line.strip()]


def arr(r: dict, key: str) -> np.ndarray:
    return np.asarray(r[key], dtype=float)


def ledger_runs() -> list[dict]:
    """The six ledger runs, quadratic then logistic pool, at b = 1, 32, 256."""
    runs = [r for r in json.loads((RESULTS / "certificate_ledger_trajectories.json").read_text())["runs"]
            if r["_call"]["T"] != 3000]
    assert len(runs) == 6
    return runs


def forest_cover_runs() -> dict[str, dict]:
    """The dense-standardized forest-cover arms, by `<pool>_b<b>`, as one array per recorded field."""
    out = {}
    for row in read_rows("forest_cover_decomposition_per_cell.jsonl"):
        c = row["config"]
        if c["covtype_standardize"] != "dense":
            continue
        traj = row["trajectory"]
        out[f"{c['substrate']}_b{c['b']}"] = {k: [p[k] for p in traj] for k in traj[0]}
    return out


def pool_runs() -> dict[str, dict]:
    """The runs of the separability triplet, pools A, B and C, by `<pool>_b<b>`."""
    out = {}
    for row in read_rows("forest_cover_decomposition_per_cell.jsonl"):
        c = row["config"]
        if c["covtype_standardize"] is not None:
            continue
        traj = row["trajectory"]
        out[f"{c['substrate']}_b{c['b']}"] = {k: [p[k] for p in traj] for k in traj[0]}
    return out


def all_columns_runs() -> dict[str, dict]:
    """The runs of the all-columns file, by `<pool>_b<b>`: the forest-cover arms with all 54 columns standardized, and
    pools A, B and C, which do not depend on that standardization."""
    data = json.loads((RESULTS / "forest_cover_decomposition_all_columns_trajectories.json").read_text())
    return {f"{r['_call']['substrate']}_b{r['_call']['b']}": r for r in data["runs"]}


def schedule_runs() -> dict[tuple[str, str], dict]:
    """(substrate key, display label) -> recorded run."""
    out = {}
    for r in json.loads((RESULTS / "certificate_schedules_trajectories.json").read_text())["runs"]:
        c = r["_call"]
        q = c["schedule"].split(".")[0]
        const = round(float(r["eta"][-1]) * MU, 6) if q == "sched_constant" else None
        (label,) = [lab for pre, k, lab, _, _ in SCHEDULES if pre == q and k == const]
        out[(c["substrate"], label)] = r
    assert len(out) == 12
    return out


def level_lines(ax, r: dict, side: int) -> None:
    """The four levels of one run; side 0 is the distance, side 1 the averaged side."""
    t = arr(r, "t")
    for keys in LEVELS:
        key, lab, col, ls, mk = keys[side], keys[2], keys[3], keys[4], keys[5]
        # The worst-case bound is drawn over the sub-Gaussian certificate: at b = 1 the two lie within plotting width
        # of each other, and the dash-dot line stays visible on top.
        ax.loglog(t, arr(r, key), color=OKABE_ITO[col], ls=ls, lw=1.1, marker=mk, markevery=0.2, ms=3.5, label=lab,
                  zorder=2.5 if key.startswith("Uwc") else 2)
    ax.set_xlim(t[0], t[-1])


def level_handles() -> list:
    return [Line2D([], [], color=OKABE_ITO[col], ls=ls, lw=1.1, marker=mk, ms=3.5, label=lab)
            for _, _, lab, col, ls, mk in LEVELS]


def save(fig, name: str) -> None:
    """Write `figures/<name>.pdf` with no timestamp, so a rerun in the same environment writes the same bytes."""
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f"{name}.pdf", dpi=220, bbox_inches="tight", pad_inches=0.02,
                metadata={"CreationDate": None})
    plt.close(fig)
    print(f"wrote figures/{name}.pdf")
