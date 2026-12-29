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
# # The results tables
#
# This notebook writes the paper's nine results tables, in the order the paper
# prints them:
#
# 1. the prefix forecast of the final conservatism ratio;
# 2. the exact certificates on the nine decomposition runs;
# 3. the log-gap shares against the source;
# 4. the finer evaluation of the greedy rule against the grid rule and $1/(\mu t)$;
# 5. the fitted decay exponents of the greedy rule;
# 6. the recipe's envelopes on its ridge problem;
# 7. the recipe's envelopes on TD(0);
# 8. the final values on the three forest-cover runs;
# 9. the certificate on five optimizers.
#
# **What it reads.** The stored per-cell rows and summaries in `../results/`.
# No experiment is re-run.
#
# **What it writes.** One `tabular` per table in `../tables/`. Each caption stays
# in the paper.
#
# **What it costs.** A few seconds on a CPU, with NumPy.

# %% [markdown]
# ## Install
#
# In a fresh environment, from the folder: `pip install -r requirements.txt`.

# %%
import json
from pathlib import Path

import numpy as np
from table_helpers import (
    fixed,
    geometric_mean,
    median,
    percent,
    power_of_ten,
    read_rows,
    read_summary,
    reported,
    row,
    row_at,
    scientific,
    significant,
    tabular,
)

# Under Jupyter there is no __file__, so fall back to the working directory. Run
# as a plain script, the file's own location resolves from any working directory.
try:
    ROOT = Path(__file__).resolve().parents[1]
except NameError:
    ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()

RESULTS = ROOT / "results"
TABLES = ROOT / "tables"
TABLES.mkdir(exist_ok=True)

# Every cell's value at full precision, by table. The last cell prints them.
VALUES: dict[str, dict[str, float]] = {}


def cell(table: str, key: str, value: float) -> float:
    """Keep a cell's value at full precision and hand it on to its formatter."""
    VALUES.setdefault(table, {})[key] = float(value)
    return float(value)


def write_table(name: str, text: str) -> None:
    (TABLES / f"{name}.tex").write_text(text)
    print(f"tables/{name}.tex: {len(VALUES[name])} cells, {len(text.encode())} bytes")


def synthetic(runs: list[dict]) -> list[dict]:
    """The runs on the two synthetic substrates."""
    return [run for run in runs if run["config"]["substrate"] in ("quad", "logistic")]


# %% [markdown]
# ## 1. The prefix forecast of the final conservatism ratio
#
# Each run stores three forecasts of its final ratio at each prefix fraction:
# the closure with fitted drift, the ratio read at the prefix end, and the closure
# without drift. Each stored error is $\log_{10}(\rho_{\mathrm{pred}}/\rho_T)$. The
# table prints the median over runs of its absolute value, with the interquartile
# range over the runs in the row beneath, and the share of runs on which the closure
# with fitted drift has the smaller error.
#
# The table pools fifty synthetic runs and nine forest-cover runs. The forest-cover
# runs standardize the ten quantitative columns and leave the binary indicators as
# they are. This is the paper's reading of the source's "dense features". The first
# results file also holds nine forest-cover runs with every column standardized.
# They are left out here.

# %%
TABLE = "prefix_forecast_errors"
PREFIX_FRACTIONS = (0.02, 0.05, 0.10, 0.20)

forecast_runs = [
    *synthetic(read_rows(RESULTS / "conservatism_forecast_per_cell.jsonl")),
    *read_rows(RESULTS / "forest_cover_conservatism_forecast_per_cell.jsonl"),
]
assert len(forecast_runs) == 59


def forecast_errors(fraction: float, field: str) -> list[float]:
    """The absolute forecast error of each run at one prefix fraction."""
    key = f"{fraction:.2f}"
    stored = [run["measurements"]["prediction"]["per_frac"][key] for run in forecast_runs]
    return [abs(forecast[field]) for forecast in stored]


def closure_wins(fraction: float) -> float:
    """The percentage of runs on which the closure with fitted drift beats persistence."""
    closure = forecast_errors(fraction, "err_log10")
    persistence = forecast_errors(fraction, "err_log10_persistence")
    return 100 * sum(c < p for c, p in zip(closure, persistence, strict=True)) / len(closure)


forecasters = (
    (r"closure $+$ fitted drift", "err_log10"),
    (r"persistence (read $\rho$ at the prefix)", "err_log10_persistence"),
    ("closure without drift", "err_log10_nodrift"),
)
IQR_LABEL = r"\quad interquartile range"


def interquartile(label: str, fraction: float, field: str) -> str:
    """The 25th and 75th percentiles over runs of one forecaster's absolute error."""
    low, high = np.percentile(forecast_errors(fraction, field), [25, 75])
    low = cell(TABLE, f"{label} | {fraction:.2f} | 25th percentile", low)
    high = cell(TABLE, f"{label} | {fraction:.2f} | 75th percentile", high)
    return f"{fixed(low, 2)}--{fixed(high, 2)}"


body = []
for label, field in forecasters:
    body.append(
        row(
            label,
            *(
                fixed(cell(TABLE, f"{label} | {f:.2f}", median(forecast_errors(f, field))), 2)
                for f in PREFIX_FRACTIONS
            ),
        )
    )
    body.append(row(IQR_LABEL, *(interquartile(label, f, field) for f in PREFIX_FRACTIONS)))
body.append(r"\midrule")
wins_label = "runs where the closure with fitted drift beats persistence"
body.append(
    row(
        wins_label,
        *(
            percent(cell(TABLE, f"{wins_label} | {f:.2f}", closure_wins(f)), 0)
            for f in PREFIX_FRACTIONS
        ),
    )
)
header = [row("Prefix fraction", *(percent(100 * f, 0) for f in PREFIX_FRACTIONS))]
write_table(TABLE, tabular("@{}lcccc@{}", header, body))

# %% [markdown]
# ## 2. The exact certificates on the nine decomposition runs
#
# Each run stores, at its horizon, the source's sub-Gaussian and empirical-Bernstein
# certificates and the bracket of each exact certificate: a lower end, a point of the
# exact set, and an upper end, a supremum over the last step's test alone. For each
# boundary the table prints the source's certificate over its exact certificate, the
# removable part, the source's certificate minus the exact one as a share of the
# source's, and the exact certificate over the realized error. Each entry spans the
# bracket. An entry whose two ends print alike prints once. From 1,000 on, a ratio to
# the realized error prints at two significant figures.
#
# The forest-cover run at $b = 1$ uses the $50{,}000$-example pool. On the quadratic
# at $b = 1$ the projection ball determines the farthest candidate of the
# sub-Gaussian test.

# %%
TABLE = "exact_certificates"
EXACT_PROBLEMS = (
    ("quadratic", ("quad_b1", "quad_b32", "quad_b256")),
    ("logistic pool", ("logi_b1", "logi_b32", "logi_b256")),
    ("forest cover", ("cov50k_b1", "cov_b256", "cov_b1024")),
)
EXACT_SIDES = (("Sub-Gaussian", "Uh", "sg"), ("Empirical-Bernstein", "Ueb", "eb"))

exact_final = {
    run["config"]["arm"]: run["trajectory"][-1]
    for run in read_rows(RESULTS / "exact_certificate_per_cell.jsonl")
}
assert sorted(exact_final) == sorted(arm for _, arms in EXACT_PROBLEMS for arm in arms)


def spanned(label: str, low: float, high: float, decimals: int) -> str:
    """The two ends of a span, printed once when they print alike."""
    low_text = fixed(cell(TABLE, f"{label}, upper end", low), decimals)
    high_text = fixed(cell(TABLE, f"{label}, lower end", high), decimals)
    return low_text if low_text == high_text else f"{low_text}--{high_text}"


def over_truth(label: str, low: float, high: float) -> str:
    """The two ends of a ratio to the realized error, printed once when they print alike."""
    texts = [fixed(value, 0) if value < 1000 else scientific(value, 2)
             for value in (cell(TABLE, f"{label}, lower end", low), cell(TABLE, f"{label}, upper end", high))]
    return texts[0] if texts[0] == texts[1] else "--".join(texts)


body = []
for problem, arms in EXACT_PROBLEMS:
    for first, arm in zip((True, False, False), arms, strict=True):
        point = exact_final[arm]
        b = int(arm.rsplit("_b", 1)[1])
        cells = []
        for side, source_key, key in EXACT_SIDES:
            source = point[source_key]
            lower, upper = point[f"exact_{key}_lower"], point[f"exact_{key}_upper"]
            assert 0.0 < lower <= upper and lower <= source
            label = f"{problem} | b={b} | {side}"
            cells.append(spanned(f"{label} | ratio", source / upper, source / lower, 2))
            cells.append(spanned(f"{label} | removable, %", 100 * (source - upper) / source, 100 * (source - lower) / source, 0))
            cells.append(over_truth(f"{label} | over truth", lower / point["Z_next"], upper / point["Z_next"]))
        body.append(row(problem if first else "", f"${b}$", *cells))
header = [
    row("", "", *(rf"\multicolumn{{3}}{{c}}{{{side}}}" for side, _, _ in EXACT_SIDES)),
    r"\cmidrule(lr){3-5}\cmidrule(l){6-8}",
    row("Problem", "$b$", *(["Source/exact", r"Removable (\%)", "Exact/realized"] * 2)),
]
write_table(TABLE, tabular("@{}llcccccc@{}", header, body))

# %% [markdown]
# ## 3. The log-gap shares against the source
#
# The share is the fraction of the logarithmic gap between the worst-case bound and
# the realized suboptimality that the empirical-Bernstein certificate recovers.
#
# The first row quotes the source's values. Aolaritei, Lévy, Bach and Jordan
# (arXiv:2608.25551, Section 5.3) print them as percentages for a budget of $10^{7}$
# gradient lookups. No stored row holds them, so they are constants here.
#
# The next two rows read the replication runs at that budget on the three seeds fixed
# before the runs. The stored rows at $b = 32$ also hold a later follow-up over more
# seeds, which these two rows leave out. The last row reads the forest-cover
# decomposition runs, which have their own budgets.

# %%
TABLE = "log_gap_shares"
SOURCE_SHARES = {1: 0.248, 32: 0.436, 1024: 0.538}
REPLICATION_SEEDS = (8200, 8201, 8202)
SHARE_LOOKUPS = 1e7
MINIBATCH_SIZES = (1, 32, 256, 1024)
DECOMPOSITION_SIZES = (1, 256, 1024)
DASH = "--"

replication = read_rows(RESULTS / "forest_cover_source_replication_per_cell.jsonl")
decomposition = read_rows(RESULTS / "forest_cover_decomposition_per_cell.jsonl")


def replication_shares(b: int) -> list[float]:
    """The three seeds' shares at minibatch size ``b``, with the ten quantitative columns
    standardized."""
    runs = [
        run
        for run in replication
        if run["config"]["task"] == "share"
        and run["config"]["standardize"] == "dense"
        and run["config"]["b"] == b
        and run["config"]["seed"] in REPLICATION_SEEDS
    ]
    assert len(runs) == len(REPLICATION_SEEDS)
    assert all(abs(run["measurements"]["lookups"] / SHARE_LOOKUPS - 1) < 1e-3 for run in runs)
    return [run["measurements"]["rho_end"] for run in runs]


def decomposition_share(b: int) -> float:
    """The share of the forest-cover decomposition run at minibatch size ``b``."""
    runs = [
        run
        for run in decomposition
        if run["config"]["substrate"] in ("covertype50k", "covertype") and run["config"]["b"] == b
    ]
    assert len(runs) == 1
    return runs[0]["measurements"]["rho_loggap_recovered_sub"]


def share(label: str, b: int, value: float) -> str:
    return fixed(cell(TABLE, f"{label} | b={b}", value), 3)


source_label = r"reported by the source at $10^{7}$ gradient evaluations"
median_label = r"measured at $10^{7}$ gradient evaluations, median of three seeds"
range_label = r"measured at $10^{7}$ gradient evaluations, range over the three seeds"
decomposition_label = "measured in the forest-cover decomposition runs"


def share_range(b: int) -> str:
    shares = replication_shares(b)
    lowest = share(f"{range_label}, lowest", b, min(shares))
    highest = share(f"{range_label}, highest", b, max(shares))
    return f"{lowest}--{highest}"


def shares_row(label: str, value_at, printed_at) -> str:
    """A row with a share at each size in ``printed_at`` and a dash at the others."""
    cells = (share(label, b, value_at(b)) if b in printed_at else DASH for b in MINIBATCH_SIZES)
    return row(label, *cells)


body = [
    shares_row(source_label, SOURCE_SHARES.get, SOURCE_SHARES),
    shares_row(median_label, lambda b: median(replication_shares(b)), SOURCE_SHARES),
    row(range_label, *(share_range(b) if b in SOURCE_SHARES else DASH for b in MINIBATCH_SIZES)),
    shares_row(decomposition_label, decomposition_share, DECOMPOSITION_SIZES),
]
header = [row("Minibatch size $b$", *(f"${b}$" for b in MINIBATCH_SIZES))]
write_table(TABLE, tabular("@{}lcccc@{}", header, body))

# %% [markdown]
# ## 4. The finer evaluation of the greedy rule
#
# Each entry is the geometric mean, over the twenty seeds of a substrate, of the
# per-seed ratio of final certified envelopes. The finer evaluation is the stored
# schedule `cert-greedy-exact`. The cell also prints the per-seed ratios' spread
# around each entry: the largest relative departure of a seed's ratio from its entry,
# and whether every seed lies on the entry's side of one.
#
# The two comparison schedules come from the schedule sweep on the synthetic
# substrates, whose seeds run from 7000 in list order, and from the schedule benchmark
# on forest cover. All forest-cover rows here standardize only the ten quantitative
# columns. The first variants file also holds forest-cover runs with every column
# standardized, which are left out.

# %%
TABLE = "finer_evaluation_ratios"
FACTOR_FROM = 2.0  # a ratio from here on reads as a factor, below it as a percentage
FIRST_SWEEP_SEED = 7000

variants = [
    *synthetic(read_rows(RESULTS / "greedy_rule_variants_per_cell.jsonl")),
    *read_rows(RESULTS / "forest_cover_greedy_rule_variants_per_cell.jsonl"),
]
sweep = read_summary(RESULTS / "schedule_sweep_seeds_summary.json")["per_seed"]
benchmark = read_rows(RESULTS / "forest_cover_schedule_benchmark_per_cell.jsonl")


def variant_envelopes(substrate: str, schedule: str) -> dict[int, float]:
    return {
        run["config"]["seed"]: run["measurements"]["final_Ueb"]
        for run in variants
        if run["config"]["substrate"] == substrate and run["config"]["schedule"] == schedule
    }


def sweep_envelopes(substrate: str, schedule: str) -> dict[int, float]:
    stored = sweep[f"{substrate}|{schedule}"]["U"]
    return {FIRST_SWEEP_SEED + i: value for i, value in enumerate(stored)}


def benchmark_envelopes(schedule: str) -> dict[int, float]:
    return {
        run["config"]["seed"]: run["measurements"]["final_Ueb"]
        for run in benchmark
        if run["config"]["schedule"] == schedule
    }


def mean_ratio(finer: dict[int, float], other: dict[int, float]) -> float:
    assert finer.keys() == other.keys() and len(finer) == 20
    return geometric_mean(finer[seed] / other[seed] for seed in finer)


def against_grid(ratio: float) -> str:
    if ratio >= FACTOR_FROM:
        return f"a factor {fixed(ratio, 2)} looser"
    if ratio >= 1:
        return f"{percent(100 * (ratio - 1), 1)} looser"
    return f"{percent(100 * (1 - ratio), 1)} tighter"


def against_classical(ratio: float) -> str:
    if ratio >= 1:
        return f"a factor {fixed(ratio, 2)} above"
    return f"a factor {fixed(1 / ratio, 2)} below"


substrates = (
    (
        "quadratic",
        variant_envelopes("quad", "cert-greedy-exact"),
        sweep_envelopes("quad(cond=50)", "cert-greedy EB"),
        sweep_envelopes("quad(cond=50)", "1/(mu t)"),
    ),
    (
        "logistic pool",
        variant_envelopes("logistic", "cert-greedy-exact"),
        sweep_envelopes("logistic(n=2000)", "cert-greedy EB"),
        sweep_envelopes("logistic(n=2000)", "1/(mu t)"),
    ),
    (
        "forest cover",
        variant_envelopes("covtype", "cert-greedy-exact"),
        benchmark_envelopes("cert-greedy-eb"),
        benchmark_envelopes("classic-1-over-mu-t"),
    ),
)
body = [
    row(
        label,
        against_grid(cell(TABLE, f"{label} | against the grid rule", mean_ratio(finer, grid))),
        against_classical(cell(TABLE, f"{label} | against 1/(mu t)", mean_ratio(finer, classical))),
    )
    for label, finer, grid, classical in substrates
]
header = [row("Problem", "Against the grid rule", r"Against $1/(\mu t)$")]
write_table(TABLE, tabular("@{}lcc@{}", header, body))

largest_departure, one_side = 0.0, True
for label, finer, grid, classical in substrates:
    for name, other in (("the grid rule", grid), ("1/(mu t)", classical)):
        entry = mean_ratio(finer, other)
        ratios = [finer[seed] / other[seed] for seed in finer]
        departure = max(abs(ratio / entry - 1) for ratio in ratios)
        same_side = all((ratio > 1) == (entry > 1) for ratio in ratios)
        largest_departure = max(largest_departure, departure)
        one_side = one_side and same_side
        print(f"{label} against {name}: per-seed ratios {min(ratios):.5f}-{max(ratios):.5f} around {entry:.5f}, "
              f"largest departure {departure:.5f}, every seed on the entry's side of one: {same_side}")
print(f"largest departure of a per-seed ratio from its entry: {largest_departure:.5f}; "
      f"every seed on its entry's side of one: {one_side}")

# %% [markdown]
# ## 5. The fitted decay exponents of the greedy rule
#
# A run stores the slope of $\log\eta_t$ against $\log t$ fitted over its late
# checkpoints. The table prints the lowest and the highest slope under each evaluation.
#
# The finer evaluation and the floor-extended grid have 60 runs each, twenty on each
# substrate. The grid rule on fresh seeds has 500 runs: 200 on each synthetic substrate
# and 100 on forest cover. The forest-cover runs again standardize only the ten
# quantitative columns.

# %%
TABLE = "greedy_decay_exponents"

fresh_runs = [
    *synthetic(read_rows(RESULTS / "greedy_power_per_cell.jsonl")),
    *read_rows(RESULTS / "forest_cover_greedy_power_per_cell.jsonl"),
]


def slopes(runs: list[dict], schedule: str) -> list[float]:
    return [
        run["measurements"]["late_slope_eta"]
        for run in runs
        if run["config"]["schedule"] == schedule
    ]


evaluations = (
    ("finer evaluation", slopes(variants, "cert-greedy-exact"), 60),
    ("floor-extended grid", slopes(variants, "cert-greedy-grid60"), 60),
    ("grid rule, fresh seeds", slopes(fresh_runs, "cert-greedy-eb"), 500),
)
body = []
for label, fitted, n_runs in evaluations:
    assert len(fitted) == n_runs
    lowest = fixed(cell(TABLE, f"{label} | lowest", min(fitted)), 2)
    highest = fixed(cell(TABLE, f"{label} | highest", max(fitted)), 2)
    body.append(row(label, lowest, highest))
header = [row("Evaluation", "Lowest", "Highest")]
write_table(TABLE, tabular("@{}lcc@{}", header, body))

# %% [markdown]
# ## 6. The recipe's envelopes on its ridge problem
#
# Each entry is a median over the seeds of the stored runs: twenty runs to $10^{6}$,
# and four of them to $10^{7}$ for the last column. An envelope's stored keys name its
# kind: `w` is betting, `dm` the discrete mixture and `St` stitching. The suffix `G`
# marks the sub-gamma sums. Without it the sums are those of the recipe's text.
#
# The rows marked "printed" quote one run printed by the recipe
# (Bonnerjee and Ramdas, arXiv:2610.23570). The stored summary holds them.
#
# The last two rows give ranges over the seeds and the five constructions: the substitution
# component's share of each envelope's gap, which the components sum to, and the factor
# $\zeta$ of the corollary, the envelope's boundary inflation over $\sqrt{\bar\rho}$.

# %%
TABLE = "recipe_ridge_envelopes"
RIDGE_CHECKPOINTS = (10**3, 10**4, 10**5, 10**6, 10**7)

ridge_to_1e6 = read_rows(RESULTS / "recipe_ridge_t1e6_per_cell.jsonl")
ridge_to_1e7 = read_rows(RESULTS / "recipe_ridge_t1e7_per_cell.jsonl")
ridge_printed = read_summary(RESULTS / "recipe_ridge_summary.json")["printed"]
assert (len(ridge_to_1e6), len(ridge_to_1e7)) == (20, 4)


def ridge_median(t: int, read) -> float:
    """The median over seeds of one stored reading at checkpoint ``t``."""
    runs = ridge_to_1e6 if t <= 10**6 else ridge_to_1e7
    return median(read(row_at(run, t)) for run in runs)


def ridge_envelope(kind: str):
    return lambda t: ridge_median(t, lambda stored: stored["env"][kind]["R"])


def printed_by_recipe(kind: str):
    return lambda t: ridge_printed[kind][str(t)]


ridge_rows = (
    ("realized error", lambda t: ridge_median(t, lambda stored: stored["Z"])),
    ("betting envelope", ridge_envelope("w")),
    ("betting envelope, printed", printed_by_recipe("w")),
    ("mixture, sums of the recipe's text", ridge_envelope("dm")),
    ("mixture, sub-gamma sums", ridge_envelope("dmG")),
    ("mixture, printed", printed_by_recipe("dm")),
    ("stitching, sums of the recipe's text", ridge_envelope("St")),
    ("stitching, sub-gamma sums", ridge_envelope("StG")),
    ("stitching, printed", printed_by_recipe("St")),
    (
        "candidate-indexed certificate",
        lambda t: ridge_median(t, lambda stored: stored["candidate"]["cert_last"]),
    ),
)
body = [
    row(label, *(reported(cell(TABLE, f"{label} | t={t}", read(t))) for t in RIDGE_CHECKPOINTS))
    for label, read in ridge_rows
]
RIDGE_ENVELOPES = ("w", "dm", "St", "dmG", "StG")


def ridge_spread(t: int, read) -> tuple[float, float]:
    """The smallest and largest reading at ``t`` over the seeds and the five constructions."""
    runs = ridge_to_1e6 if t <= 10**6 else ridge_to_1e7
    values = [read(row_at(run, t)["env"][kind]) for run in runs for kind in RIDGE_ENVELOPES]
    return min(values), max(values)


def substitution_share(envelope: dict) -> float:
    parts = envelope["components"]
    return parts["substitution"] / sum(parts.values())


def zeta(envelope: dict) -> float:
    return envelope["U_over_Ulat"] / envelope["sqrt_rhobar"]


def share_range(t: int) -> str:
    low, high = ridge_spread(t, substitution_share)
    cell(TABLE, f"substitution share, lowest | t={t}", low)
    cell(TABLE, f"substitution share, highest | t={t}", high)
    return rf"${100 * low:.0f}$--${100 * high:.0f}\%$"


def zeta_range(t: int) -> str:
    low, high = ridge_spread(t, zeta)
    cell(TABLE, f"zeta, lowest | t={t}", low)
    cell(TABLE, f"zeta, highest | t={t}", high)
    return f"{fixed(low, 2)}--{fixed(high, 2)}"


body += [
    row("substitution share of each gap", *(share_range(t) for t in RIDGE_CHECKPOINTS)),
    row(r"factor $\zeta$", *(zeta_range(t) for t in RIDGE_CHECKPOINTS)),
]
header = [row("Iteration $t$", *(power_of_ten(t) for t in RIDGE_CHECKPOINTS))]
write_table(TABLE, tabular("@{}lccccc@{}", header, body))

# %% [markdown]
# ## 7. The recipe's envelopes on TD(0)
#
# Each entry is a median over ten seeds. The runs under the two gradient bounds share
# their trajectories, so the realized error and the candidate-indexed certificate read
# the same under either. The stored keys are `bet` for betting, `st` for per-step
# sub-gamma stitching and `st_rm` for its running-maximum form.

# %%
TABLE = "recipe_td_envelopes"
TD_CHECKPOINTS = (10**3, 10**4, 10**5, 10**6)

td_unit_bound = read_rows(RESULTS / "recipe_td_frozenlake_g1_per_cell.jsonl")
td_mixture_constant = read_rows(RESULTS / "recipe_td_frozenlake_g21p9_per_cell.jsonl")
assert len(td_unit_bound) == len(td_mixture_constant) == 10


def gradient_bound(runs: list[dict]) -> str:
    """The gradient bound of a set of runs, as the row label prints it."""
    bounds = {run["config"]["G"] for run in runs}
    assert len(bounds) == 1
    return f"$G = {bounds.pop():g}$"


def td_median(runs: list[dict], read):
    return lambda t: median(read(row_at(run, t)) for run in runs)


unit, constant = gradient_bound(td_unit_bound), gradient_bound(td_mixture_constant)
td_rows = (
    ("realized error", td_median(td_unit_bound, lambda stored: stored["Z"])),
    (f"betting envelope, {unit}", td_median(td_unit_bound, lambda stored: stored["bet"])),
    (f"betting envelope, {constant}", td_median(td_mixture_constant, lambda stored: stored["bet"])),
    (f"stitching, sub-gamma sums, {unit}", td_median(td_unit_bound, lambda stored: stored["st"])),
    (
        f"stitching, running-maximum sums, {unit}",
        td_median(td_unit_bound, lambda stored: stored["st_rm"]),
    ),
    (
        "candidate-indexed certificate",
        td_median(td_unit_bound, lambda stored: stored["candidate"]["cert_last"]),
    ),
)
body = [
    row(label, *(reported(cell(TABLE, f"{label} | t={t}", read(t))) for t in TD_CHECKPOINTS))
    for label, read in td_rows
]
header = [row("Iteration $t$", *(power_of_ten(t) for t in TD_CHECKPOINTS))]
write_table(TABLE, tabular("@{}lcccc@{}", header, body))

# %% [markdown]
# ## 8. The final values on the three forest-cover runs
#
# Each entry is the stored value at a run's last iteration. The mixture and stitching
# columns use the sums of the recipe's text. The certificate indexed by steps comes
# from the same run as the envelopes. The certificate indexed by gradient evaluations
# comes from the repeat of that run with one increment per example gradient.

# %%
TABLE = "recipe_forest_cover_final_values"
FOREST_MINIBATCH_SIZES = (1, 256, 1024)

recipe_runs = {
    run["config"]["b"]: run
    for run in read_rows(RESULTS / "recipe_forest_cover_per_cell.jsonl")
    if run["config"]["part"] == "A"
}
per_example_runs = {
    run["config"]["b"]: run
    for run in read_rows(RESULTS / "forest_cover_per_example_per_cell.jsonl")
}


def final_row(run: dict) -> dict:
    last = run["trajectory"][-1]
    assert last["t"] == run["config"]["T"]
    return last


forest_columns = (
    ("Realized", "Z"),
    ("EB", "Ueb"),
    ("Betting", "R_w"),
    ("Mixture", "R_dm"),
    ("Stitching", "R_St"),
    ("Steps", "cert_last"),
)
body = []
for b in FOREST_MINIBATCH_SIZES:
    last = final_row(recipe_runs[b])
    values = [(name, last[key]) for name, key in forest_columns]
    values.append(("Evaluations", final_row(per_example_runs[b])["cert_example"]))
    cells = (reported(cell(TABLE, f"{name} | b={b}", value)) for name, value in values)
    body.append(row(f"$b = {b}$", *cells))
header = [
    r" & & & \multicolumn{3}{c}{Recipe envelopes} & \multicolumn{2}{c}{Candidate-indexed} \\",
    r"\cmidrule(lr){4-6}\cmidrule(lr){7-8}",
    row("Run", *(name for name, _ in forest_columns), "Evaluations"),
]
write_table(TABLE, tabular("@{}lccccccc@{}", header, body))

# %% [markdown]
# ## 9. The certificate on five optimizers
#
# The first two columns are medians over seeds of the ratio of the certificate of the
# last iterate to the realized squared distance, each with the lowest and the highest
# seed in parentheses. The ridge problem has twenty seeds and ends at $t = 10^{6}$.
# Forest cover has five seeds, runs at $b = 256$, ends at $T = 2\times10^{4}$, and is
# indexed by gradient evaluations. The last column is the median factor by which
# indexing by steps enlarges the forest-cover certificate. Its seeds lie close to their
# median, and the cell prints the largest relative departure.

# %%
TABLE = "adaptive_optimizer_ratios"
OPTIMIZERS = (
    ("sgd", "SGD"),
    ("adagrad", "AdaGrad-norm"),
    ("adam", "Adam"),
    ("heavyball", "heavy-ball momentum"),
    ("nesterov", "Nesterov momentum"),
)
OPTIMIZER_COLUMNS = ("Ridge", "Forest cover", "Steps over evaluations")

ridge_optimizers = read_rows(RESULTS / "adaptive_optimizers_per_cell.jsonl")
forest_optimizers = read_rows(RESULTS / "forest_cover_optimizers_per_example_per_cell.jsonl")
assert (len(ridge_optimizers), len(forest_optimizers)) == (20, 5)


def final_values(runs: list[dict], optimizer: str) -> list[dict]:
    return [run["measurements"]["per_optimizer"][optimizer]["final"] for run in runs]


def with_range(label: str, column: str, values: list[float]) -> str:
    """The median over seeds, with the lowest and the highest seed in parentheses."""
    middle = significant(cell(TABLE, f"{label} | {column}", median(values)), 2)
    lowest = significant(cell(TABLE, f"{label} | {column} | lowest seed", min(values)), 2)
    highest = significant(cell(TABLE, f"{label} | {column} | highest seed", max(values)), 2)
    return f"{middle} ({lowest}--{highest})"


body = []
steps_departure = 0.0
for optimizer, label in OPTIMIZERS:
    ridge = final_values(ridge_optimizers, optimizer)
    forest = final_values(forest_optimizers, optimizer)
    assert {final["t"] for final in ridge} == {10**6}
    assert {final["t"] for final in forest} == {20_000}
    ridge_ratios = [final["cert_last"] / final["Z_last"] for final in ridge]
    forest_ratios = [final["cert_example"] / final["Z_last"] for final in forest]
    steps = [final["cert_step"] / final["cert_example"] for final in forest]
    steps_median = median(steps)
    steps_departure = max(steps_departure, max(abs(s / steps_median - 1) for s in steps))
    print(f"{label}: steps over evaluations from {min(steps):.4f} to {max(steps):.4f} around the median {steps_median:.4f}")
    cells = (
        with_range(label, OPTIMIZER_COLUMNS[0], ridge_ratios),
        with_range(label, OPTIMIZER_COLUMNS[1], forest_ratios),
        significant(cell(TABLE, f"{label} | {OPTIMIZER_COLUMNS[2]}", steps_median), 2),
    )
    body.append(row(label, *cells))
print(f"largest relative departure of a seed's steps-over-evaluations factor from its median: {steps_departure:.4f}")
header = [row("Method", *OPTIMIZER_COLUMNS)]
write_table(TABLE, tabular("@{}lccc@{}", header, body))

# %% [markdown]
# ## Every cell at full precision

# %%
print(json.dumps(VALUES, indent=1))
