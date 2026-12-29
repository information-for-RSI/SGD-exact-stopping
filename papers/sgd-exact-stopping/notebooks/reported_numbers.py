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
# # The reported numbers
#
# This notebook computes the numbers the paper reports in its text and captions, at full
# precision, from the stored rows. The tables have their own notebook.
#
# **What it reads.** The stored per-cell rows and summaries in `../results/`. No experiment is
# re-run.
#
# **What it writes.** `../results/numbers.json`. Each value sits in a group named for the
# passage that prints it. Each group carries the text that stands just before its printed numbers,
# so that a value counts only where it prints.
#
# **Printed bounds.** Some stated bounds are printed rounded outward: an upper end or an "at most"
# bound rounded up, a lower end or a "more than" bound rounded down, at the printed precision. Such a
# value is computed from the rows by that rule. Its key ends in `_rounded_up` or `_rounded_down`, and
# the exact extreme stands beside it under the key without the ending. Other ends of ranges are
# printed at the nearest digit.
#
# **What it costs.** A few seconds on a CPU, with NumPy and SciPy.
#
# Settings of the harnesses that no stored row holds (the stepsize constants of the recipe's
# problems, the discount factor of FrozenLake, the margins fixed before the replication runs) are
# not recorded here. Neither are numbers quoted from the two sources. A setting that a stored row
# does hold (a level, a strong-convexity constant, a horizon) is read from the row.
#
# Three measured values are not recorded either. The factors 47 to 384, the betting envelope over the
# certificate on FrozenLake under $G = 21.9$ (the appendix on the recipe's envelopes), are computed and
# checked below. The greedy rule's final certificate on the logistic pool, a third below the matched
# schedule's (the appendix on schedules), and the initialization component, below $10^{-6}$ of each gap
# from $t = 10^4$ (the appendix on the recipe's envelopes), are not computed here.

# %% [markdown]
# ## Install
#
# In a fresh environment, from the folder: `pip install -r requirements.txt`.

# %%
import math
from pathlib import Path

import numpy as np

from number_records import (
    Numbers,
    geometric_mean,
    holm,
    late_slope,
    mean_ratio_interval,
    median,
    paired,
    paired_t_pvalue,
    read_json,
    read_rows,
    sign_test_pvalue,
)

# Under Jupyter there is no __file__, so fall back to the working directory. Run as a plain
# script, the file's own location resolves from any working directory.
try:
    ROOT = Path(__file__).resolve().parents[1]
except NameError:
    ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()

RESULTS = ROOT / "results"
N = Numbers()

# The analysis levels of this notebook: every paired interval is a 95% interval, and every test of
# a difference in realized error is two-sided at the 5% level.
INTERVAL_LEVEL = 0.95
TEST_LEVEL = 0.05

# Numbers printed by the certificates' source (arXiv:2608.25551) for its forest-cover benchmark,
# used here only for comparisons: the stopping counts at b = 256, and the log-gap shares after a
# budget of 1e7 lookups, which it prints as percentages. They are quoted, not measured, so they
# are not recorded.
SOURCE_COUNTS_B256 = {"empirical_bernstein": 5.1e6, "sub_gaussian": 2.6e8, "worst_case": 1.6e9}
SOURCE_SHARES = {1: 0.248, 32: 0.436, 1024: 0.538}
SOURCE_BUDGET = 1e7  # lookups behind each printed share

# %% [markdown]
# ## 1. The support-vector protocol and its certified optima
#
# The protocol's strong-convexity constant and level are stored with its runs. The maximum
# example norm $M$ and the certified duality gap of each hinge-loss pool are stored with the
# pool. The pools are the full forest-cover pool and its 50,000-example subsample, with the ten
# quantitative columns standardized (the paper's reading of the source's "dense features") and with
# every column standardized, and the three synthetic pools of increasing separability. The
# ridge-logistic forest-cover pool of the regime map stores the norm of its final gradient.

# %%
all_columns = read_json(RESULTS / "forest_cover_decomposition_all_columns_summary.json")
decomposition = read_rows(RESULTS / "forest_cover_decomposition_per_cell.jsonl")
dense = {f"{r['config']['substrate']}_b{r['config']['b']}": r for r in decomposition
         if r["config"]["covtype_standardize"] == "dense"}
triplet = {r["config"]["substrate"]: r for r in decomposition
           if r["config"]["covtype_standardize"] is None}
assert sorted(dense) == ["covertype50k_b1", "covertype_b1024", "covertype_b256"]
assert sorted(triplet) == ["A", "B", "C"]

g = "support_vector_protocol"
N.group(g, "\\norm{x}^2$ with $\\mu =", "and level $\\alpha =")
N.put(g, "strong_convexity", all_columns["mu"])
N.put(g, "level", all_columns["alpha"])

g = "forest_cover_maximum_example_norm"
N.group(g, "maximum example norm is $m =", "on the full pool and $m =")
N.put(g, "full_pool", dense["covertype_b256"]["measurements"]["M"])
N.put(g, "subsample_pool", dense["covertype50k_b1"]["measurements"]["M"])
assert dense["covertype_b1024"]["measurements"]["M"] == dense["covertype_b256"]["measurements"]["M"]

g = "forest_cover_maximum_example_norm_all_columns"
N.group(g, "$m$ rises to")
assert all_columns["pools"]["covertype"]["M"] == all_columns["pools"]["covertype50k"]["M"]
N.put(g, "both_pools", all_columns["pools"]["covertype"]["M"])

gaps = [r["measurements"]["pool"]["duality_gap"] for r in decomposition]
gaps += [all_columns["pools"][name]["duality_gap"] for name in ("covertype", "covertype50k")]
g = "hinge_pool_duality_gaps"
N.group(g, "certified duality gaps lie between")
N.put(g, "smallest", min(gaps))
N.put(g, "largest", max(gaps))

forest_regime_map = read_rows(RESULTS / "forest_cover_terminal_recovery_per_cell.jsonl")
gradient_norms = {r["measurements"]["xstar_receipts"]["gradnorm"] for r in forest_regime_map}
assert len(gradient_norms) == 1
g = "ridge_logistic_forest_cover_optimum"
N.group(g, "that norm is")
N.put(g, "final_gradient_norm", gradient_norms.pop())

# %% [markdown]
# ## 2. The forest-cover protocol decomposed
#
# Three arms with the ten quantitative columns standardized: $b = 1$ on the 50,000-example pool
# and $b = 256$ and $b = 1024$ on the full pool. At each arm's horizon the empirical-Bernstein
# distance gap splits into six components, and the envelope substitution is one of them. The paper's
# subsection on the composition of the gap prints each arm's share of four of them: the substitution, the
# boundary, the directional component and curvature. The arms' certificate levels give the orders of
# magnitude to the worst-case bound and the factor to the realized error.

# %%
EB_PARTS = ("S_init", "S_curv", "S_proj", "S_obs_env_eb", "S_obs_dir_eb", "S_bnd_eb")


def at_horizon(series: dict) -> dict:
    """An arm's last checkpoint, with its empirical-Bernstein components and their shares."""
    last = {key: float(values[-1]) for key, values in series.items() if key != "_call"
            and isinstance(values, list) and values and not isinstance(values[0], (dict, list))}
    parts = np.array([last[key] for key in EB_PARTS])
    gap = last["Ueb"] - last["Z_next"]
    assert parts.min() >= 0.0 and abs(parts.sum() - gap) <= 1e-9 * gap, "the ledger does not close"
    last["shares"] = dict(zip(EB_PARTS, parts / parts.sum(), strict=True))
    return last


def as_series(row: dict) -> dict:
    trajectory = row["trajectory"]
    return {key: [point[key] for point in trajectory] for key in trajectory[0]}


forest_arms = {name: at_horizon(as_series(row)) for name, row in dense.items()}
substitution = {name: arm["shares"]["S_obs_env_eb"] for name, arm in forest_arms.items()}

g = "forest_cover_substitution_share"
N.group(g, "this substitution accounts for", "envelope substitution accounts for", "gap at the horizon, and between")
N.put(g, "smallest", min(substitution.values()))
N.put(g, "largest", max(substitution.values()))

g = "forest_cover_certificate_over_realized_error"
N.group(g, "still ends a factor")
over_truth = {name: arm["Ueb"] / arm["Z_next"] for name, arm in forest_arms.items()}
N.put(g, "smallest", min(over_truth.values()))
N.put(g, "largest", max(over_truth.values()))
# The same factors run by run: the two runs on the full pool, then the run at $b = 1$ on the subsample.
g = "forest_cover_certificate_over_realized_error_by_run"
N.group(g, "distance to the optimizer, still ends", "single-example gradients on a subsample")
for name in ("covertype_b1024", "covertype_b256", "covertype50k_b1"):
    N.put(g, f"b{name.split('_b')[1]}", over_truth[name])

g = "forest_cover_orders_below_worst_case"
N.group(g, "empirical-bernstein certificate ends", "and $b = 1024$, and")
for name in ("covertype50k_b1", "covertype_b256", "covertype_b1024"):
    arm = forest_arms[name]
    N.put(g, f"b{name.split('_b')[1]}", math.log10(arm["Uwc"] / arm["Ueb"]))

ARMS_IN_PRINT_ORDER = ("covertype50k_b1", "covertype_b256", "covertype_b1024")  # b = 1, 256, 1024
for part, name, anchor in (("S_obs_env_eb", "substitution", "share of the certificate-to-truth gap is"),
                           ("S_bnd_eb", "boundary", "boundary's share is"),
                           ("S_obs_dir_eb", "directional", "directional component's share is")):
    g = f"forest_cover_{name}_share_by_arm"
    N.group(g, anchor)
    for arm in ARMS_IN_PRINT_ORDER:
        N.put(g, f"b{arm.split('_b')[1]}", forest_arms[arm]["shares"][part])

g = "forest_cover_curvature_share_by_arm"
N.group(g, "curvature's share is", "sizes and below")
N.put(g, "b256", forest_arms["covertype_b256"]["shares"]["S_curv"])
N.put(g, "b1024", forest_arms["covertype_b1024"]["shares"]["S_curv"])
# Printed as "below 1%" at b = 1.
N.put_upper_bound(g, "b1", forest_arms["covertype50k_b1"]["shares"]["S_curv"], 2)

g = "forest_cover_budgets"
N.group(g, "run uses", "run ends at", "$10^{5}$ gradient evaluations,", "own budget:")
N.put(g, "lookups_b1024", dense["covertype_b1024"]["measurements"]["lookups"])
N.put(g, "lookups_b256", dense["covertype_b256"]["measurements"]["lookups"])
N.put(g, "b1_budget_over_source_budget", dense["covertype50k_b1"]["measurements"]["lookups"] / SOURCE_BUDGET)

# %% [markdown]
# ## 3. The composition of the gap across the twelve arms
#
# The twelve decomposition arms: the six synthetic runs at $b \in \{1, 32, 256\}$, the three
# forest-cover arms above, and the three pools of the separability triplet.

# %%
ledger = [r for r in read_json(RESULTS / "certificate_ledger_trajectories.json")["runs"]
          if r["_call"]["T"] != 3000]
assert len(ledger) == 6
twelve = [at_horizon(r) for r in ledger]
twelve += list(forest_arms.values())
twelve += [at_horizon(as_series(triplet[name])) for name in ("A", "B", "C")]
assert len(twelve) == 12

g = "twelve_arms_substitution_share"
N.group(g, "it accounts for between")
N.put(g, "smallest", min(arm["shares"]["S_obs_env_eb"] for arm in twelve))
N.put(g, "largest", max(arm["shares"]["S_obs_env_eb"] for arm in twelve))

g = "twelve_arms_directional_share"
N.group(g, "directional component stays below")
N.put(g, "largest", max(arm["shares"]["S_obs_dir_eb"] for arm in twelve))
n_directional_above_boundary = sum(arm["S_obs_dir_eb"] > arm["S_bnd_eb"] for arm in twelve)
assert n_directional_above_boundary == 3
assert all(arm["S_bnd_eb"] > max(arm[k] for k in ("S_init", "S_curv", "S_proj")) for arm in twelve)
assert all(10 * max(arm[k] for k in ("S_init", "S_curv", "S_proj")) < arm["S_obs_env_eb"] for arm in twelve)
# The sub-Gaussian certificate at the same horizons: its boundary component is second only to its
# substitution component.
assert all(arm["S_obs_h"] > arm["S_bnd_h"] > max(arm[k] for k in ("S_init", "S_curv", "S_proj")) for arm in twelve)

# The separability triplet: the averaged-side empirical-Bernstein certificate at the horizon,
# least separable pool over most separable pool.
separability = {name: at_horizon(as_series(triplet[name])) for name in ("A", "B", "C")}
g = "separability_triplet"
N.group(g, "most separable pool is certified")
N.put(g, "averaged_side_least_over_most", separability["A"]["Ueb_sub"] / separability["C"]["Ueb_sub"])
assert separability["A"]["Ueb_sub"] > separability["B"]["Ueb_sub"] > separability["C"]["Ueb_sub"]
assert separability["A"]["f_gap_avg"] > separability["B"]["f_gap_avg"] > separability["C"]["f_gap_avg"]

# The three forest-cover arms again, with every column standardized.
all_columns_runs = {f"{r['_call']['substrate']}_b{r['_call']['b']}": r for r in
                    read_json(RESULTS / "forest_cover_decomposition_all_columns_trajectories.json")["runs"]}
all_columns_arms = {name: at_horizon(all_columns_runs[name])
                    for name in ("covertype50k_b1", "covertype_b256", "covertype_b1024")}
assert all(arm["S_obs_dir_eb"] < arm["S_bnd_eb"] for arm in all_columns_arms.values())
g = "forest_cover_all_columns_decomposition"
N.group(g, "certificate then ends", "substitution then accounts for")
for name, arm in all_columns_arms.items():
    N.put(g, f"orders_below_worst_case_b{name.split('_b')[1]}", math.log10(arm["Uwc"] / arm["Ueb"]))
N.put(g, "substitution_share_smallest", min(a["shares"]["S_obs_env_eb"] for a in all_columns_arms.values()))
N.put(g, "substitution_share_largest", max(a["shares"]["S_obs_env_eb"] for a in all_columns_arms.values()))

# %% [markdown]
# ## 3a. The exact certificates
#
# The exact certificates of the source's two boundaries at the horizon of the nine decomposition runs on the
# synthetic problems and forest cover, and the exact certificate of the candidate-indexed test on the three
# forest-cover runs. Each exact certificate is a bracket, from its lower end (a point of the exact set) to its upper
# end (a supremum over the last step's test alone). A source's certificate over its exact certificate spans that
# bracket, and so does the removable part, the source's certificate minus the exact one as a share of the source's.
# The quadratic run at $b = 1$, whose farthest candidate the projection ball holds, is reported apart. The
# averaged-side substitution share is read from the ledger rows of section 3.

# %%
exact_runs = read_rows(RESULTS / "exact_certificate_per_cell.jsonl")
exact_rows = {r["config"]["arm"]: r["trajectory"][-1] for r in exact_runs}
betting_rows = {r["config"]["arm"]: r["trajectory"][-1] for r in read_rows(RESULTS / "exact_betting_per_cell.jsonl")}
assert len(exact_rows) == 9 and len(betting_rows) == 3
FOREST_EXACT = ("cov50k_b1", "cov_b256", "cov_b1024")
UNHELD = [arm for arm in exact_rows if arm != "quad_b1"]
SYNTHETIC_UNHELD = [arm for arm in UNHELD if not arm.startswith("cov")]
MINIBATCH = {arm: int(arm.rsplit("_b", 1)[1]) for arm in exact_rows}

# Theorem exact (i) and (ii) on every run: the optimizer stays in every exact set, and no lower end exceeds its
# source's certificate at any checkpoint.
for run in exact_runs:
    assert max(run["measurements"]["xstar_running_max_F"].values()) < 0.0
    for point in run["trajectory"]:
        for source, lower in (("Uh", "exact_sg_lower"), ("Ueb", "exact_eb_lower")):
            if point.get(lower) is not None:
                assert point[lower] <= point[source]


def bracket(point: dict, side: str) -> tuple[float, float, float]:
    """The source's certificate and the lower and upper ends of its exact certificate."""
    source = point["Uh"] if side == "sg" else point["Ueb"]
    lower, upper = point[f"exact_{side}_lower"], point[f"exact_{side}_upper"]
    assert 0.0 < lower <= upper and lower <= source
    return source, lower, upper


def ratio_span(arms: list[str], side: str) -> tuple[float, float]:
    ends = [bracket(exact_rows[arm], side) for arm in arms]
    return min(src / up for src, _, up in ends), max(src / lo for src, lo, _ in ends)


def removable_span(arms: list[str], side: str) -> tuple[float, float]:
    ends = [bracket(exact_rows[arm], side) for arm in arms]
    return min((src - up) / src for src, _, up in ends), max((src - lo) / src for src, lo, _ in ends)


# Ranges of measured values print rounded to nearest, as elsewhere in the paper; "at most" and "at least" bounds
# print rounded outward.
g = "exact_sub_gaussian_ratio"
N.group(g, "of nine runs, and only", "the exact certificate ends", "exact sub-gaussian certificate ends")
smallest, largest = ratio_span(UNHELD, "sg")
N.put(g, "smallest", smallest)
N.put(g, "largest", largest)

# Over all nine runs, for the empirical-Bernstein boundary.
g = "exact_empirical_bernstein_ratio_all"
N.group(g, "empirical-bernstein boundary the exact certificate ends", "empirical-bernstein boundary, the exact certificate ends")
smallest, largest = ratio_span(list(exact_rows), "eb")
N.put(g, "smallest", smallest)
N.put(g, "largest", largest)

g = "exact_sub_gaussian_ratio_forest_cover"
N.group(g, "sub-gaussian boundary ends")
smallest, largest = ratio_span(list(FOREST_EXACT), "sg")
N.put(g, "smallest", smallest)
N.put(g, "largest", largest)

g = "exact_sub_gaussian_bracket_width"
N.group(g, "less than")
N.put_upper_bound(g, "largest_over_upper_end", max((p["exact_sg_upper"] - p["exact_sg_lower"]) / p["exact_sg_upper"]
                                                   for p in exact_rows.values()), 2)

g = "exact_sub_gaussian_ratio_ball_held"
N.group(g, "sub-gaussian boundary it ends", "sub-gaussian boundary, it ends", "exact certificate ends")
src, lo, up = bracket(exact_rows["quad_b1"], "sg")
N.put(g, "quadratic_b1", src / up)

# The ratio at $b = 32$ prints in the table of the exact certificates, not in a sentence.
for name, keep, anchors in (("b256_and_above", lambda b: b >= 256, ("certificate it ends", "the exact certificate ends")),
                            ("b1", lambda b: b == 1, ("and above, and", "256$ and"))):
    g = f"exact_empirical_bernstein_ratio_{name}"
    N.group(g, *anchors)
    smallest, largest = ratio_span([arm for arm in exact_rows if keep(MINIBATCH[arm])], "eb")
    N.put(g, "smallest", smallest)
    N.put(g, "largest", largest)

# The exact certificates over the realized error on the three forest-cover runs. The sub-Gaussian range prints only as
# a lower bound at two significant figures.
exact_over_truth = {side: [(exact_rows[arm][f"exact_{side}_lower"] / exact_rows[arm]["Z_next"],
                            exact_rows[arm][f"exact_{side}_upper"] / exact_rows[arm]["Z_next"]) for arm in FOREST_EXACT]
                    for side in ("sg", "eb")}
g = "exact_empirical_bernstein_over_truth_forest_cover"
N.group(g, "and on forest cover still", "exact empirical-bernstein certificate ends")
N.put(g, "smallest", min(low for low, _ in exact_over_truth["eb"]))
N.put(g, "largest", max(high for _, high in exact_over_truth["eb"]))
g = "exact_sub_gaussian_over_truth_forest_cover"
N.group(g, "exact sub-gaussian certificate at least")
N.put_lower_bound(g, "smallest", min(low for low, _ in exact_over_truth["sg"]), -2)
# Both boundaries on all nine runs: how far above the realized error the lowest exact certificate ends.
g = "exact_over_truth_all_runs"
N.group(g, "strongly convex runs, at least")
N.put_lower_bound(g, "smallest", min(p[f"exact_{side}_lower"] / p["Z_next"] for p in exact_rows.values() for side in ("sg", "eb")), 0)

g = "removable_sub_gaussian"
N.group(g, "removable part is")
smallest, largest = removable_span(UNHELD, "sg")
N.put(g, "smallest", smallest)
N.put(g, "largest", largest)

g = "removable_sub_gaussian_synthetic"
N.group(g, "same boundary can remove")
smallest, largest = removable_span(SYNTHETIC_UNHELD, "sg")
N.put(g, "smallest", smallest)
N.put(g, "largest", largest)

g = "removable_sub_gaussian_ball_held"
N.group(g, "every step's test. There")
src, lo, up = bracket(exact_rows["quad_b1"], "sg")
N.put(g, "quadratic_b1", (src - up) / src)

# The removable part at $b = 32$ prints in the table of the exact certificates, not in a sentence.
for name, keep, anchor in (("b256_and_above", lambda b: b >= 256, "removable part is"),
                           ("b1", lambda b: b == 1, "and above and")):
    g = f"removable_empirical_bernstein_{name}"
    N.group(g, anchor)
    smallest, largest = removable_span([arm for arm in exact_rows if keep(MINIBATCH[arm])], "eb")
    N.put(g, "smallest", smallest)
    N.put(g, "largest", largest)

g = "removable_empirical_bernstein_forest_cover_larger_b"
N.group(g, "can remove at most")
N.put_upper_bound(g, "largest", removable_span(["cov_b256", "cov_b1024"], "eb")[1], 2)

# The candidate-indexed test's exact certificate: the shell bound the paper computes ("paper") against the lower end
# of its exact bracket, and against the lower end of the exact empirical-Bernstein bracket.
for arm in FOREST_EXACT:
    assert betting_rows[arm]["exact_lower"] <= betting_rows[arm]["exact_upper"] <= betting_rows[arm]["paper"] * (1 + 1e-12)
g = "candidate_indexed_shell_over_exact"
N.group(g, "within", "stands at most")
shell_over_exact = max(betting_rows[arm]["paper"] / betting_rows[arm]["exact_lower"] for arm in FOREST_EXACT)
N.put_upper_bound(g, "largest", shell_over_exact, 2)
N.put_upper_bound(g, "largest_excess", shell_over_exact - 1.0, 2)

# The exact empirical-Bernstein certificate over the shell bound, spanning the bracket of the exact certificate.
g = "candidate_indexed_below_exact_empirical_bernstein"
N.group(g, "the new certificate ends", "of the supremum. it ends")
N.put(g, "smallest", min(exact_rows[arm]["exact_eb_lower"] / betting_rows[arm]["paper"] for arm in FOREST_EXACT))
N.put(g, "largest", max(exact_rows[arm]["exact_eb_upper"] / betting_rows[arm]["paper"] for arm in FOREST_EXACT))

# The averaged side: the substitution's share of the sub-Gaussian averaged-side gap at the horizon.
AVG_PARTS = ("initS", "round", "terminal", "breg", "projS", "jensen", "bnd_obs_s", "bnd_noise_s")
averaged_shares = []
for run in ledger:
    parts = np.array([run["sub_shares"][key][-1] for key in AVG_PARTS], dtype=float)
    assert abs(parts.sum() - (run["Uh_sub"][-1] - run["f_gap_avg"][-1])) <= 1e-9 * parts.sum()
    averaged_shares.append(parts[6] / parts.sum())
g = "averaged_side_substitution_share"
N.group(g, "accounts for at least")
N.put_lower_bound(g, "smallest", min(averaged_shares), 2)

# %% [markdown]
# ## 4. The source's forest-cover numbers, measured again
#
# The replication runs store, at $b = 256$, the number of lookups at which each of the two
# certificates and the worst-case bound first certifies a suboptimality of $10^{-3}$. A run that ends
# before that stores no count. The two certificates' counts are interpolated between checkpoints. The
# worst-case count is $b$ times the first step at which the bound is at most $10^{-3}$; it is not
# interpolated. At $b \in \{1, 32, 1024\}$ the runs store the log-gap share at the end of a budget of
# $10^7$ lookups. Three seeds were fixed before the runs; a follow-up added 99 seeds at $b = 32$.

# %%
replication = read_rows(RESULTS / "forest_cover_source_replication_per_cell.jsonl")
FIRST_SEEDS = (8200, 8201, 8202)


def replication_runs(task: str, standardize: str, b: int | None = None) -> list[dict]:
    return [r for r in replication if r["config"]["task"] == task
            and r["config"]["standardize"] == standardize
            and (b is None or r["config"]["b"] == b)]


crossings = replication_runs("crossing", "dense", 256)
eb_counts = [r["measurements"]["cross_eb"]["lookups_interp"] for r in crossings
             if r["measurements"]["cross_eb"] is not None]
sub_gaussian_counts = [r["measurements"]["cross_h"]["lookups_interp"] for r in crossings
                       if r["measurements"]["cross_h"] is not None]
(worst_case,) = replication_runs("worst_case", "dense", 256)
assert len(eb_counts) == 3 and len(sub_gaussian_counts) == 1

measured_counts = {
    "empirical_bernstein": median(eb_counts),
    "sub_gaussian": sub_gaussian_counts[0],
    "worst_case": worst_case["measurements"]["lookups_first"],
}
g = "stopping_counts_b256"
N.group(g, "counts measured here are")
for name, count in measured_counts.items():
    N.put(g, name, count)

# The worst-case count agrees with the source's to the printed digits.
assert f"{measured_counts['worst_case']:.1e}" == f"{SOURCE_COUNTS_B256['worst_case']:.1e}"

g = "stopping_counts_above_source"
N.group(g, "counts lie $4$ to")
for name in ("empirical_bernstein", "sub_gaussian"):
    N.put(g, name, measured_counts[name] / SOURCE_COUNTS_B256[name] - 1)

g = "stopping_count_seed_spread"
N.group(g, "counts agree to within")
N.put_upper_bound(g, "empirical_bernstein", max(eb_counts) / min(eb_counts) - 1, 3)  # printed as 0.2%


def first_seed_shares(b: int) -> list[float]:
    runs = [r for r in replication_runs("share", "dense", b) if r["config"]["seed"] in FIRST_SEEDS]
    assert len(runs) == 3
    return [r["measurements"]["rho_end"] for r in runs]


share_medians = {b: median(first_seed_shares(b)) for b in (1, 32, 1024)}
g = "log_gap_shares"
N.group(g, "$b = 1024$ it lies within", "$b = 1024$, it lies within", "its margin of $0.025$, at")
N.put(g, "largest_departure_b1_b1024", max(abs(share_medians[b] - SOURCE_SHARES[b]) for b in (1, 1024)))
N.put(g, "median_b32", share_medians[32])

follow_up = replication_runs("share", "dense", 32)
assert len(follow_up) == 102
follow_up_shares = np.array([r["measurements"]["rho_end"] for r in follow_up])
assert int(np.sum(follow_up_shares >= SOURCE_SHARES[32])) == 8
g = "log_gap_share_follow_up_b32"
N.group(g, "puts that share between")
N.put(g, "lowest", follow_up_shares.min())
N.put(g, "highest", follow_up_shares.max())

certificate_end = np.array([r["measurements"]["final"]["Ueb_sub"] for r in follow_up])
realized_end = np.array([r["measurements"]["final"]["f_gap_avg"] for r in follow_up])
g = "log_gap_share_follow_up_spread"
N.group(g, "certificate varies by", "suboptimality by a factor")
N.put(g, "averaged_certificate_spread", certificate_end.max() / certificate_end.min() - 1)
N.put(g, "realized_suboptimality_factor", realized_end.max() / realized_end.min())

# %% [markdown]
# With every forest-cover column standardized, the worst-case bound at the source's count, the
# three log-gap shares, and the run at $b = 256$ that ends before its empirical-Bernstein
# certificate reaches $10^{-3}$.

# %%
(worst_case_all,) = replication_runs("worst_case", "all", 256)
g = "worst_case_all_columns"
N.group(g, "does not reproduce: at", "still certifies a suboptimality of")
N.put(g, "lookups_at_source_count",
      worst_case_all["measurements"]["t_source"] * worst_case_all["config"]["b"])
N.put(g, "bound_at_source_count", worst_case_all["measurements"]["bound_at_source_time"])

all_columns_shares = {r["config"]["b"]: r["measurements"]["rho_end"] for r in replication_runs("share", "all")}
g = "log_gap_shares_all_columns"
N.group(g, "then gives log-gap shares of", "gives a log-gap share more than", "gradient evaluations, each more than")
for b in (1, 32, 1024):
    N.put(g, f"b{b}", all_columns_shares[b])
# Printed as "more than 0.11".
N.put_lower_bound(g, "smallest_excess_over_source",
                  min(all_columns_shares[b] - SOURCE_SHARES[b] for b in (1, 32, 1024)), 2)

(short_all,) = replication_runs("crossing", "all", 256)
short_dense = [r for r in crossings if r["config"]["T"] == short_all["config"]["T"]]
assert short_all["measurements"]["cross_eb"] is None
g = "short_run_all_columns_b256"
N.group(g, "averaged-side empirical-bernstein certificate at", "\\times10^{-3}$ after",
        "stopping count then lies more than", "$41$, against")
N.put(g, "averaged_empirical_bernstein", short_all["measurements"]["final"]["Ueb_sub"])
N.put(g, "lookups", short_all["measurements"]["lookups"])
N.put(g, "lookups_over_source_count",
      short_all["measurements"]["lookups"] / SOURCE_COUNTS_B256["empirical_bernstein"] - 1)
N.put(g, "averaged_sub_gaussian", short_all["measurements"]["final"]["Uh_sub"])
N.put(g, "averaged_sub_gaussian_source_preprocessing",
      median(r["measurements"]["at_ref"]["Uh_sub"] for r in crossings))
assert all(r["measurements"]["at_ref"]["t"] == short_all["config"]["T"] for r in crossings)
assert len(short_dense) == 2

# %% [markdown]
# ## 5. The conservatism relation along a run
#
# The runs at $b = 32$ on the two synthetic problems store the measured substitution component
# of the sub-Gaussian certificate and $(\sqrt{\bar\rho}-1)$ times the boundary at the latent clock.
# Their ratio is read from $t = 40$ on and before it.
#
# The closure of the conservatism relation needs the boundary factor $B$, the observed boundary
# over $Z\sqrt{\bar\rho}$. The observed boundary is the substitution and boundary components plus
# the realized noise sum, all stored. Solving the closed relation gives $\hat\rho$, and the stored
# clocks give the drift $\omega = \rho/\bar\rho$.

# %%
SELF_INFLATION_FROM = 40.0
relation_runs = {r["_call"]["substrate"]: r for r in ledger if r["_call"]["b"] == 32}
names = {"quad(cond=50)": "quadratic", "logistic(n=2000)": "logistic_pool"}

g = "conservatism_relation_ratio"
N.group(g, "the ratio stays within", "(shaded) it reaches", "(shaded), it reaches")
for substrate, label in names.items():
    r = relation_runs[substrate]
    t = np.asarray(r["t"], float)
    ratio = np.asarray(r["S_obs_h"], float) / np.asarray(r["extras"]["obs_pred_h"], float)
    late = t >= SELF_INFLATION_FROM
    N.put_lower_bound(g, f"{label}_lowest_from_t40", ratio[late].min(), 3)
    N.put_upper_bound(g, f"{label}_highest_from_t40", ratio[late].max(), 3)
    N.put(g, f"{label}_highest_before_t40", ratio[~late].max())

g = "closure_with_measured_drift"
N.group(g, "omega)$ has median", "interdecile range $[", "drift itself spans")
for substrate, label in names.items():
    r = relation_runs[substrate]
    t = np.asarray(r["t"], float)
    Z = np.asarray(r["Z_next"], float)
    rho = np.asarray(r["Uh"], float) / Z
    gamma = (np.asarray(r["S_init"]) + np.asarray(r["S_curv"]) + np.asarray(r["S_proj"])) / Z
    xi = np.asarray(r["extras"]["Xw"], float) / Z
    rho_bar = np.asarray(r["extras"]["Wh"], float) / np.asarray(r["extras"]["Wh_lat"], float)
    boundary = np.asarray(r["S_obs_h"]) + np.asarray(r["S_bnd_h"]) + np.asarray(r["extras"]["Xw"])
    B = boundary / (Z * np.sqrt(rho_bar))
    assert np.max(np.abs(1 + gamma - xi + B * np.sqrt(rho_bar) - rho) / rho) < 1e-9
    rho_hat = (0.5 * (B + np.sqrt(B * B + 4 * (1 + gamma - xi)))) ** 2
    drift = rho / rho_bar
    late = t >= SELF_INFLATION_FROM
    reduction = rho_hat[late] / (rho[late] * drift[late])
    N.put(g, f"{label}_median", np.median(reduction))
    if label == "quadratic":
        N.put(g, "quadratic_decile_10", np.quantile(reduction, 0.1))
        N.put(g, "quadratic_decile_90", np.quantile(reduction, 0.9))
        N.put(g, "quadratic_drift_lowest", drift[late].min())
        N.put(g, "quadratic_drift_highest", drift[late].max())

# %% [markdown]
# ## 6. The prefix forecast of the final conservatism ratio
#
# Fifty synthetic runs and nine forest-cover runs with the ten quantitative columns standardized.
# The second results file holds those nine; the first also holds nine forest-cover runs with every
# column standardized, used in the alternative pool below. Each run stores, at each prefix
# fraction, the forecasts' errors $\log_{10}(\rho_{\mathrm{pred}}/\rho_T)$ and whether the
# extrapolated $q$ was clamped at zero.

# %%
forecast_first = read_rows(RESULTS / "conservatism_forecast_per_cell.jsonl")
forecast_synthetic = [r for r in forecast_first if r["config"]["substrate"] in ("quad", "logistic")]
forecast_all_columns = [r for r in forecast_first if r["config"]["substrate"] == "covtype-hinge"]
forecast_forest = read_rows(RESULTS / "forest_cover_conservatism_forecast_per_cell.jsonl")
forecast_runs = forecast_synthetic + forecast_forest
forecast_alternative = forecast_synthetic + forecast_all_columns
assert (len(forecast_synthetic), len(forecast_forest), len(forecast_all_columns)) == (50, 9, 9)

prefix_keys = sorted(forecast_runs[0]["measurements"]["prediction"]["per_frac"], key=float)
TEN, TWENTY = "0.10", "0.20"
assert TEN in prefix_keys and TWENTY in prefix_keys


def errors(runs: list[dict], key: str, field: str) -> np.ndarray:
    return np.array([abs(r["measurements"]["prediction"]["per_frac"][key][field]) for r in runs])


g = "forecast_prefix_fractions"
N.group(g, "median error at the", "half a decade at the", "extrapolated from the",
        "ahead on seven at the", "ahead on two at the", "$59$ runs at the")
N.put(g, "ten_percent", float(TEN))
N.put(g, "twenty_percent", float(TWENTY))

closure_ten = errors(forecast_runs, TEN, "err_log10")
persistence_ten = errors(forecast_runs, TEN, "err_log10_persistence")
g = "forecast_all_runs"
N.group(g, "$10\\%$ prefix is", "beats the extrapolation on", "closure ratios all lie in $[",
        "ranges from")
N.put(g, "closure_median_error_ten", np.median(closure_ten))
N.put(g, "persistence_ahead_ten", float(np.mean(persistence_ten < closure_ten)))
in_sample = [r["measurements"]["prediction"]["insample_closure"]["median"] for r in forecast_runs]
N.put_lower_bound(g, "in_sample_closure_lowest", min(in_sample), 3)
N.put_upper_bound(g, "in_sample_closure_highest", max(in_sample), 3)
N.put(g, "drift_lowest", min(r["measurements"]["drift_range"][0] for r in forecast_runs))
N.put(g, "drift_highest", max(r["measurements"]["drift_range"][1] for r in forecast_runs))
clamped_ten = sum(r["measurements"]["prediction"]["per_frac"][TEN]["q_clamped"] for r in forecast_runs)
assert clamped_ten == 30

closure_twenty = errors(forecast_forest, TWENTY, "err_log10")
persistence_twenty = errors(forecast_forest, TWENTY, "err_log10_persistence")
assert int(np.sum(closure_twenty < persistence_twenty)) == 7
g = "forecast_forest_cover_twenty"
N.group(g, "seven at the $20\\%$ prefix, with median error")
N.put(g, "closure_median_error", np.median(closure_twenty))
N.put(g, "persistence_median_error", np.median(persistence_twenty))

closure_twenty_all = errors(forecast_all_columns, TWENTY, "err_log10")
persistence_twenty_all = errors(forecast_all_columns, TWENTY, "err_log10_persistence")
assert int(np.sum(closure_twenty_all < persistence_twenty_all)) == 2
g = "forecast_forest_cover_twenty_all_columns"
N.group(g, "two at the $20\\%$ prefix, with median error")
N.put(g, "closure_median_error", np.median(closure_twenty_all))
N.put(g, "persistence_median_error", np.median(persistence_twenty_all))

g = "forecast_all_runs_all_columns"
N.group(g, "prefix is then")
N.put(g, "closure_median_error_ten", np.median(errors(forecast_alternative, TEN, "err_log10")))

# %% [markdown]
# ## 7. The greedy rule's per-step minimizer along a benchmark run
#
# Two stored scans, one per synthetic problem, summarize a benchmark run of 20,000 steps: which of
# the paper's candidate stepsizes (its proposition on the greedy rule) minimizes the predicted envelope at each step
# after the first four, the radius-over-energy balance over the branch point (median), the relative
# excess of the predicted envelope at the grid minimizer over its exact minimum and the grid
# stepsize over the exact minimizer (median and maximum), and the fitted decay exponent of the
# branch point. The stationary rule is the paper's finer evaluation (`cert-greedy-exact`). Four
# stored files come from the stationary rule's own run with the same seed and batch size. For each
# problem, one gives the number of steps examined (the 19,996 steps at which the rule minimizes; at
# each the variance clock and the range exceed one) and the steps at which the predicted envelope at
# the rule's stepsize exceeds its exact minimum by more than $10^{-7}$ (relative); the other lists
# the steps at which it exceeds its dense minimum, the minimum over 4,001 log-spaced stepsizes, by
# as much. Each record gives the step, the minimizer and its predicted envelope, the rule's stepsize
# and its predicted envelope, and the relative excess; an exact record also names the kind of its
# minimizer. The paper states the excess over the exact minimum. The dense lists check it: the dense
# minimum lies at or above the exact one, so at a step in both lists the excess over the dense
# minimum is at most the excess over the exact one. On the quadratic neither file records a step.

# %%
scan = {"logistic_pool": read_json(RESULTS / "greedy_minimizer_scan_logistic.json"),
        "quadratic": read_json(RESULTS / "greedy_minimizer_scan_quadratic.json")}

g = "greedy_branch_point"
N.group(g, "sits a median factor of", "fitted exponents of")
for label, s in scan.items():
    N.put(g, f"{label}_balance_over_branch_point_median", s["radE_over_br"]["median"])
    N.put(g, f"{label}_branch_point_decay", s["late_slope_eta_br"])

g = "greedy_grid_against_exact"
N.group(g, "grid minimizer lies within", "median step and within", "sits a median $10$ to")
# Printed as "within 0.01%".
N.put_upper_bound(g, "largest_median_envelope_excess", max(s["grid_gap"]["median"] for s in scan.values()), 4)
N.put(g, "largest_envelope_excess", max(s["grid_gap"]["max"] for s in scan.values()))
for label, s in scan.items():
    N.put(g, f"{label}_median_stepsize_shortfall", 1 - s["grid_ratio"]["median"])

misses_logistic = read_json(RESULTS / "stationary_rule_misses_logistic.json")
misses_quadratic = read_json(RESULTS / "stationary_rule_misses_quadratic.json")
exact_logistic = read_json(RESULTS / "stationary_rule_exact_misses_logistic.json")
exact_quadratic = read_json(RESULTS / "stationary_rule_exact_misses_quadratic.json")
assert (len(misses_logistic), len(misses_quadratic)) == (8, 0)
assert (exact_logistic["n_misses"], exact_quadratic["n_misses"]) == (8, 0)
assert (exact_logistic["n_examined"], exact_quadratic["n_examined"]) == (19_996, 19_996)
# The same eight steps miss both minima, and at each the excess over the dense minimum is at most
# the excess over the exact one.
assert [row[0] for row in exact_logistic["misses"]] == [row[0] for row in misses_logistic]
assert all(d[5] <= e[5] for d, e in zip(misses_logistic, exact_logistic["misses"], strict=True))
g = "finer_evaluation_omission_cost"
N.group(g, "logistic pool, by at most")
excesses = [row[4] / row[2] - 1 for row in exact_logistic["misses"]]
assert all(abs(e - row[5]) <= 1e-12 for e, row in zip(excesses, exact_logistic["misses"], strict=True))
N.put_upper_bound(g, "largest_relative_excess", max(excesses), 4)  # printed as "at most 0.14%"

# %% [markdown]
# ## 8. The recipe's envelopes on its ridge problem
#
# Twenty runs to $10^6$ and four of them to $10^7$. At each checkpoint a run stores every envelope
# with its components; the substitution share is the substitution component over the gap, which
# the components sum to. The factor $\zeta$ is the envelope's boundary inflation over
# $\sqrt{\bar\rho}$. The recipe's printed values come from one run and are stored with the summary.

# %%
ridge_1e6 = read_rows(RESULTS / "recipe_ridge_t1e6_per_cell.jsonl")
ridge_1e7 = read_rows(RESULTS / "recipe_ridge_t1e7_per_cell.jsonl")
printed_by_recipe = read_json(RESULTS / "recipe_ridge_summary.json")["printed"]
ENVELOPES = ("w", "dm", "St", "dmG", "StG")  # betting, mixture and stitching; G marks sub-gamma sums
RIDGE_CHECKPOINTS = (10**3, 10**4, 10**5, 10**6)


def checkpoint(run: dict, t: int) -> dict:
    return next(p for p in run["trajectory"] if p["t"] == t)


def seed_median(runs: list[dict], t: int, read) -> float:
    return median(read(checkpoint(run, t)) for run in runs)


def departure(kind: str, t: int, runs: list[dict]) -> float:
    printed = printed_by_recipe[{"dmG": "dm", "StG": "St"}.get(kind, kind)][str(t)]
    return seed_median(runs, t, lambda p: p["env"][kind]["R"]) / printed - 1


g = "recipe_ridge_betting_against_print"
N.group(g, "betting envelope lie within")
# Printed as "within 8%".
N.put_upper_bound(g, "largest_departure_to_1e6", max(abs(departure("w", t, ridge_1e6)) for t in RIDGE_CHECKPOINTS), 2)

g = "recipe_ridge_betting_against_print_1e7"
N.group(g, "four longer runs lies within")
N.put_upper_bound(g, "departure_at_1e7", abs(departure("w", 10**7, ridge_1e7)), 2)  # printed as "within 1%"

# The lead of the ridge table: the betting envelope and the two envelopes under sub-gamma sums against the printed
# values at every checkpoint of the table, 10^3 to 10^7.
g = "recipe_ridge_table_against_print"
N.group(g, "envelope reproduces the printed values within")
N.put_upper_bound(g, "largest_departure", max(
    abs(departure(k, t, ridge_1e6 if t <= 10**6 else ridge_1e7))
    for k in ("w", "dmG", "StG") for t in (*RIDGE_CHECKPOINTS, 10**7)), 2)

g = "recipe_ridge_other_envelopes_against_print"
N.group(g, "reproduce the printed values within", "fall up to")
N.put(g, "largest_departure_sub_gamma",
      max(abs(departure(k, t, ridge_1e6)) for k in ("dmG", "StG") for t in RIDGE_CHECKPOINTS))
N.put(g, "largest_shortfall_text_sums",
      -min(departure(k, t, ridge_1e6) for k in ("dm", "St") for t in RIDGE_CHECKPOINTS))

shares_from_1e4 = {k: [] for k in ENVELOPES}
zeta_from_1e4 = {k: [] for k in ENVELOPES}
for run in ridge_1e6:
    for p in run["trajectory"]:
        if p["t"] < 10**4:
            continue
        for k in ENVELOPES:
            envelope = p["env"][k]
            parts = envelope["components"]
            shares_from_1e4[k].append(parts["substitution"] / sum(parts.values()))
            zeta_from_1e4[k].append(envelope["U_over_Ulat"] / envelope["sqrt_rhobar"])
assert all(len(v) == 20 * 14 for v in shares_from_1e4.values())

g = "recipe_ridge_substitution_share"
N.group(g, "substitution component accounts for between", "checkpoints lie between")
N.put(g, "smallest", min(min(v) for v in shares_from_1e4.values()))
N.put(g, "largest", max(max(v) for v in shares_from_1e4.values()))
construction_medians = [median(v) for v in shares_from_1e4.values()]
N.put(g, "smallest_construction_median", min(construction_medians))
N.put(g, "largest_construction_median", max(construction_medians))

g = "recipe_ridge_zeta"
N.group(g, "$\\zeta$ of corollary")
N.put_lower_bound(g, "smallest", min(min(v) for v in zeta_from_1e4.values()), 2)
N.put(g, "largest", max(max(v) for v in zeta_from_1e4.values()))

# %% [markdown]
# ## 9. The recipe's envelopes on TD(0)
#
# Ten seeds under the gradient bound $G = 1$ (betting, sub-gamma stitching and its running-maximum
# form) and the same ten trajectories under the recipe's mixture constant (betting). The runs store
# the bound, the TD(0) constant and the smallest eigenvalue of the symmetric part of the mean
# update matrix.

# %%
td_unit = read_rows(RESULTS / "recipe_td_frozenlake_g1_per_cell.jsonl")
td_mixture_constant = read_rows(RESULTS / "recipe_td_frozenlake_g21p9_per_cell.jsonl")
assert len(td_unit) == len(td_mixture_constant) == 10
assert {r["measurements"]["max_update_norm"] for r in td_unit} == {1.0}

mixture_constant = {r["config"]["G"] for r in td_mixture_constant}
assert len(mixture_constant) == 1
g = "td_mixture_constant"
N.group(g, "also under $g =", "at least $1$. with $g =", "mixture constant is", "under $g =")
N.put(g, "gradient_bound", mixture_constant.pop())

g = "td_betting_against_stitching_1e4"
N.group(g, "betting envelope lies", "the recipe also states", "also stated by the recipe", "below in seed medians and $43$ to")
betting = np.array([checkpoint(r, 10**4)["bet"] for r in td_unit])
stitching = np.array([checkpoint(r, 10**4)["st"] for r in td_unit])
running_max = np.array([checkpoint(r, 10**4)["st_rm"] for r in td_unit])
N.put(g, "below_sub_gamma_stitching", 1 - np.median(betting) / np.median(stitching))
N.put(g, "below_running_maximum_stitching", 1 - np.median(betting) / np.median(running_max))
N.put(g, "below_running_maximum_lowest_seed", float(np.min(1 - betting / running_max)))
N.put(g, "below_running_maximum_highest_seed", float(np.max(1 - betting / running_max)))

td_constants = {(r["config"]["kappa"], r["measurements"]["lam_min_sym"]) for r in td_unit + td_mixture_constant}
assert len(td_constants) == 1
kappa, smallest_eigenvalue = td_constants.pop()
g = "td_constants"
N.group(g, "on td(0) $\\mu =", "on td(0), $\\mu =", "this value lies below")
N.put(g, "strong_convexity", kappa)
N.put(g, "smallest_eigenvalue", smallest_eigenvalue)
assert kappa < smallest_eigenvalue

# %% [markdown]
# ## 10. The candidate-indexed certificate against the envelopes
#
# On the ridge problem and on TD(0), the factor at a checkpoint is the seed median of the per-seed
# ratio of the betting envelope to the certificate of the last iterate. On forest cover the
# certificate is read at each run's last iteration, indexed by gradient evaluations from the runs
# with one increment per example gradient and by steps from the runs with the recipe's envelopes.

# %%
g = "candidate_ridge"
N.group(g, "seed-median factors are", "four longer runs is", "$z_{t+1}$, is")
for t in RIDGE_CHECKPOINTS:
    N.put(g, f"betting_over_certificate_t1e{round(math.log10(t))}",
          seed_median(ridge_1e6, t, lambda p: p["env"]["w"]["R"] / p["candidate"]["cert_last"]))
N.put(g, "betting_over_certificate_t1e7",
      seed_median(ridge_1e7, 10**7, lambda p: p["env"]["w"]["R"] / p["candidate"]["cert_last"]))
N.put(g, "certificate_over_realized_t1e6",
      seed_median(ridge_1e6, 10**6, lambda p: p["candidate"]["cert_last"] / p["Z"]))

g = "candidate_td_unit_bound"
N.group(g, "$g = 1$ the seed-median factors are", "$g = 1$, the seed-median factors are", "seed median there is")
for t in RIDGE_CHECKPOINTS:
    N.put(g, f"betting_over_certificate_t1e{round(math.log10(t))}",
          seed_median(td_unit, t, lambda p: p["bet"] / p["candidate"]["cert_last"]))
N.put(g, "certificate_t1e3", seed_median(td_unit, 10**3, lambda p: p["candidate"]["cert_last"]))
assert sum(checkpoint(r, 10**3)["candidate"]["cert_last"] > 11 for r in td_unit) == 3
mixture_factors = [seed_median(td_mixture_constant, t, lambda p: p["bet"] / p["candidate"]["cert_last"])
                   for t in RIDGE_CHECKPOINTS]
assert (round(min(mixture_factors)), round(max(mixture_factors))) == (47, 384)

recipe_forest = {r["config"]["b"]: r for r in read_rows(RESULTS / "recipe_forest_cover_per_cell.jsonl")
                 if r["config"]["part"] == "A"}
per_example = {r["config"]["b"]: r for r in read_rows(RESULTS / "forest_cover_per_example_per_cell.jsonl")}
FOREST_SIZES = (1, 256, 1024)
forest_last = {}
for b in FOREST_SIZES:
    envelopes, evaluations = recipe_forest[b]["trajectory"][-1], per_example[b]["trajectory"][-1]
    assert envelopes["t"] == evaluations["t"] == recipe_forest[b]["config"]["T"]
    forest_last[b] = (envelopes, evaluations)

g = "candidate_forest_cover"
N.group(g, "candidate-indexed certificate ends", "on forest cover it ends", "on forest cover, it ends", "by gradient evaluations, it ends",
        "with one test per minibatch, it ends", "certificate at $b = 256$ and")
eb_over_certificate = [e["Ueb"] / c["cert_example"] for e, c in forest_last.values()]
betting_over_certificate = [e["R_w"] / c["cert_example"] for e, c in forest_last.values()]
N.put(g, "eb_over_certificate_smallest", min(eb_over_certificate))
N.put(g, "eb_over_certificate_largest", max(eb_over_certificate))
N.put(g, "betting_over_certificate_smallest", min(betting_over_certificate))
N.put(g, "betting_over_certificate_largest", max(betting_over_certificate))
N.put(g, "certificate_over_realized_smallest", min(c["cert_example"] / c["Z"] for _, c in forest_last.values()))
N.put(g, "certificate_over_realized_largest", max(c["cert_example"] / c["Z"] for _, c in forest_last.values()))
N.put(g, "steps_below_eb_b256", 1 - forest_last[256][0]["cert_last"] / forest_last[256][0]["Ueb"])
N.put(g, "steps_over_eb_b1024", forest_last[1024][0]["cert_last"] / forest_last[1024][0]["Ueb"])
# The recipe's envelopes read each minibatch mean as one gradient, and so does the certificate indexed by steps.
g = "candidate_by_steps_forest_cover"
N.group(g, "reads the same means and ends")
betting_over_steps = [e["R_w"] / e["cert_last"] for e, _ in forest_last.values()]
N.put(g, "betting_over_certificate_smallest", min(betting_over_steps))
N.put(g, "betting_over_certificate_largest", max(betting_over_steps))

# The same certificate against the lowest published certificate on each run: the source's two and every envelope of the
# recipe, in each of its stored forms.
PUBLISHED = ("Uh", "Ueb", "R_w", "R_dm", "R_dmG", "R_St", "R_StG")
below_published = {b: min(e[k] for k in PUBLISHED) / c["cert_example"] for b, (e, c) in forest_last.items()}
print("lowest published certificate over the candidate-indexed one:", below_published)
g = "candidate_below_every_published_forest_cover"
N.group(g, "and at least", "and ends at least")
N.put_lower_bound(g, "smallest", min(below_published.values()), 1)

g = "recipe_forest_cover_sub_gamma_excess"
N.group(g, "sub-gamma sums they are $1$ to", "sub-gamma sums, they are $1$ to")
excess = [e[f"R_{k}G"] / e[f"R_{k}"] - 1 for e, _ in forest_last.values() for k in ("dm", "St")]
N.put(g, "smallest", min(excess))
N.put(g, "largest", max(excess))

forest_settings = {(r["measurements"]["alpha"], r["config"]["T"]) for r in recipe_forest.values() if r["config"]["b"] == 256}
((forest_level, forest_horizon_b256),) = forest_settings
assert {r["measurements"]["alpha"] for r in recipe_forest.values()} == {forest_level}
g = "forest_cover_level_and_horizon"
N.group(g, "and middle and $\\alpha =", "$1024$, at level $\\alpha =", "forest-cover run has level $\\alpha =",
        "$t = 10^{5}$,", "$b = 256$ and $t =")
N.put(g, "level", forest_level)
N.put(g, "horizon_b256", forest_horizon_b256)

# %% [markdown]
# ## 11. The candidate-indexed certificate on five optimizers
#
# The ratio of the certificate of the last iterate to the realized squared distance, as a median
# over seeds: twenty seeds on the ridge problem at $t = 10^6$, five on forest cover at the horizon,
# indexed by gradient evaluations.

# %%
OPTIMIZERS = ("sgd", "adagrad", "adam", "heavyball", "nesterov")
ridge_optimizers = read_rows(RESULTS / "adaptive_optimizers_per_cell.jsonl")
forest_optimizers = read_rows(RESULTS / "forest_cover_optimizers_per_example_per_cell.jsonl")
ridge_ratio = [median(r["measurements"]["per_optimizer"][o]["final"]["cert_last"]
                      / r["measurements"]["per_optimizer"][o]["final"]["Z_last"] for r in ridge_optimizers)
               for o in OPTIMIZERS]
forest_ratio = [median(r["measurements"]["per_optimizer"][o]["final"]["cert_example"]
                       / r["measurements"]["per_optimizer"][o]["final"]["Z_last"] for r in forest_optimizers)
                for o in OPTIMIZERS]
g = "candidate_five_optimizers"
N.group(g, "realized squared distance lies between", "realized squared distance ends between", "seeds of that ratio ends between")
N.put(g, "ridge_smallest", min(ridge_ratio))
N.put(g, "ridge_largest", max(ridge_ratio))
N.put(g, "forest_cover_smallest", min(forest_ratio))
N.put(g, "forest_cover_largest", max(forest_ratio))

# The table's last column, the median factor by which indexing by steps enlarges the forest-cover certificate: how far a
# seed's factor lies from its median, printed as "within 5%".
departures = []
for o in OPTIMIZERS:
    factors = [r["measurements"]["per_optimizer"][o]["final"]["cert_step"]
               / r["measurements"]["per_optimizer"][o]["final"]["cert_example"] for r in forest_optimizers]
    departures += [abs(f / median(factors) - 1) for f in factors]
g = "five_optimizers_steps_over_evaluations_spread"
N.group(g, "last column lies within")
N.put_upper_bound(g, "largest_departure_from_median", max(departures), 2)

# %% [markdown]
# ## 12. Six schedules under the empirical-Bernstein certificate
#
# One seed per problem draws the trajectories; twenty seeds per problem give the seed
# distributions. The constant stepsizes and the cap are read from the stored stepsizes. The scaled
# stepsize $\mu t\eta_t$ is read at the checkpoints of the last decade.

# %%
MU = read_json(RESULTS / "certificate_schedules_summary.json")["mu"]
schedule_runs = read_json(RESULTS / "certificate_schedules_trajectories.json")["runs"]


def schedule_run(substrate: str, name: str) -> dict:
    hits = [r for r in schedule_runs if r["_call"]["substrate"] == substrate
            and r["_call"]["schedule"].split(".")[0] == name]
    assert len(hits) == 1
    return hits[0]


constant_scales = sorted({round(r["eta"][-1] * MU, 12) for r in schedule_runs
                          if r["_call"]["schedule"].startswith("sched_constant")})
assert len(constant_scales) == 2
caps = {round(r["eta"][0] * MU, 12) for r in schedule_runs
        if r["_call"]["schedule"].split(".")[0] in ("sched_cert_greedy", "sched_intrinsic")}
assert len(caps) == 1
g = "schedule_settings"
N.group(g, "the constant stepsizes", "\\eta_{\\mathrm{cap}} =")
N.put(g, "constant_small", constant_scales[0])
N.put(g, "constant_large", constant_scales[1])
N.put(g, "cap", caps.pop())

sweep_settings = read_json(RESULTS / "schedule_sweep_seeds_summary.json")
g = "synthetic_problem_settings"
N.group(g, "Both synthetic problems take $\\mu =")
N.put(g, "strong_convexity", sweep_settings["mu"])
N.put(g, "level", sweep_settings["alpha"])

decomposition_runs = read_json(RESULTS / "certificate_ledger_summary.json")["runs"]
g = "decomposition_horizons"
N.group(g, "1,32,256\\}$, over $")
for b in (1, 32, 256):
    horizons = {decomposition_runs[f"{sub}_b{b}"]["T"] for sub in ("quad(cond=50)", "logistic(n=2000)")}
    assert len(horizons) == 1
    N.put(g, f"steps_at_minibatch_{b}", horizons.pop())

sweep = read_json(RESULTS / "schedule_sweep_seeds_summary.json")["per_seed"]
QUAD, LOGISTIC = "quad(cond=50)", "logistic(n=2000)"
FIRST_SWEEP_SEED = 7000


def sweep_values(substrate: str, schedule: str, field: str) -> dict[int, float]:
    return {FIRST_SWEEP_SEED + i: v for i, v in enumerate(sweep[f"{substrate}|{schedule}"][field])}


g = "schedule_quadratic_median_envelopes"
N.group(g, "median final certified envelope runs from", "for the greedy rule to", "square-root stepsize at")
N.put(g, "greedy", median(sweep_values(QUAD, "cert-greedy EB", "U").values()))
N.put(g, "constant_large", median(sweep_values(QUAD, "const 0.1/mu", "U").values()))
N.put(g, "square_root_stepsize", median(sweep_values(QUAD, "intrinsic clock", "U").values()))

slopes = {sub: list(sweep_values(sub, "cert-greedy EB", "slope").values()) for sub in (QUAD, LOGISTIC)}
g = "greedy_sweep_exponents"
N.group(g, "with fitted exponents between", "that concentrate at")
N.put(g, "lowest", min(min(v) for v in slopes.values()))
N.put(g, "highest", max(max(v) for v in slopes.values()))
N.put(g, "quadratic_median", median(slopes[QUAD]))
N.put(g, "logistic_pool_median", median(slopes[LOGISTIC]))

g = "greedy_scaled_stepsize_last_decade"
N.group(g, "stepsize $\\mu t\\eta_t$ lies between", "on the quadratic, with median", "pool it lies between", "pool, it lies between")
for substrate, label in names.items():
    r = schedule_run(substrate, "sched_cert_greedy")
    t, eta = np.asarray(r["t"], float), np.asarray(r["eta"], float)
    last_decade = t >= t[-1] / 10
    scaled = MU * t[last_decade] * eta[last_decade]
    N.put(g, f"{label}_median", np.median(scaled))
    N.put_lower_bound(g, f"{label}_lowest", scaled.min(), 2)
    N.put_upper_bound(g, f"{label}_highest", scaled.max(), 2)

# The right column of the six-schedule figure: the substitution component's share of each run's final
# empirical-Bernstein gap, printed as "more than 83%".
final_substitution_shares = []
for r in schedule_runs:
    parts = np.array([float(r[key][-1]) for key in EB_PARTS])
    assert parts.min() >= 0.0
    final_substitution_shares.append(parts[EB_PARTS.index("S_obs_env_eb")] / parts.sum())
assert len(final_substitution_shares) == 12
g = "schedule_final_substitution_share"
N.group(g, "substitution accounts for more than")
N.put_lower_bound(g, "smallest", min(final_substitution_shares), 2)


def per_seed(substrate: str, a: str, b: str, field: str = "U") -> np.ndarray:
    return paired(sweep_values(substrate, a, field), sweep_values(substrate, b, field))


greedy_over_matched = per_seed(QUAD, "cert-greedy EB", "2/(mu(t+1))")
g = "greedy_certified_margins_sweep"
N.group(g, "seeds, $4$ to", "and a factor", "logistic pool it certifies")
N.put(g, "quadratic_largest_margin_below_matched", float(np.max(1 - greedy_over_matched)))
N.put(g, "quadratic_smallest_margin_below_matched", float(np.min(1 - greedy_over_matched)))
N.put(g, "quadratic_classical_over_greedy", median(per_seed(QUAD, "1/(mu t)", "cert-greedy EB")))
N.put(g, "logistic_pool_greedy_above_classical", median(per_seed(LOGISTIC, "cert-greedy EB", "1/(mu t)")) - 1)
assert np.all(per_seed(LOGISTIC, "cert-greedy EB", "1/(mu t)") > 1)
for substrate in (QUAD, LOGISTIC):
    matched_z = sweep_values(substrate, "2/(mu(t+1))", "Z")
    for other in ("1/(mu t)", "cert-greedy EB"):
        other_z = sweep_values(substrate, other, "Z")
        assert sum(matched_z[s] > other_z[s] for s in matched_z) >= 17

# %% [markdown]
# ## 13. The greedy rule against $1/(\mu t)$ on fresh seeds
#
# Two hundred seeds per synthetic problem and one hundred on forest cover, each run once under
# the greedy rule and once under $1/(\mu t)$. The paired $t$ test on the logarithm of the per-seed
# ratio of final realized errors is adjusted by Holm's method across the three problems; the
# sign test is exact. The same one hundred forest-cover seeds are run again with every column
# standardized.

# %%
fresh = read_rows(RESULTS / "greedy_power_per_cell.jsonl")
fresh_forest = read_rows(RESULTS / "forest_cover_greedy_power_per_cell.jsonl")


def fresh_ratio(rows: list[dict], substrate: str, field: str = "final_Z") -> np.ndarray:
    arm = {s: {r["config"]["seed"]: r["measurements"][field] for r in rows
               if r["config"]["substrate"] == substrate and r["config"]["schedule"] == s}
           for s in ("cert-greedy-eb", "classic-1-over-mu-t")}
    return paired(arm["cert-greedy-eb"], arm["classic-1-over-mu-t"])


fresh_ratios = {"quadratic": fresh_ratio(fresh, "quad"), "logistic_pool": fresh_ratio(fresh, "logistic"),
                "forest_cover": fresh_ratio(fresh_forest, "covtype")}
assert [len(v) for v in fresh_ratios.values()] == [200, 200, 100]
t_tests = dict(zip(fresh_ratios, holm([paired_t_pvalue(v) for v in fresh_ratios.values()]), strict=True))
sign_tests = {k: sign_test_pvalue(v) for k, v in fresh_ratios.items()}
resolved = {k: (t_tests[k] < TEST_LEVEL, sign_tests[k] < TEST_LEVEL) for k in fresh_ratios}
assert resolved == {"quadratic": (True, False), "logistic_pool": (True, True), "forest_cover": (True, True)}
assert int(np.sum(fresh_ratios["logistic_pool"] < 1)) == 123
assert int(np.sum(fresh_ratios["forest_cover"] < 1)) == 78

g = "test_level"
N.group(g, "read at the")
N.put(g, "two_sided_level", TEST_LEVEL)

intervals = {k: mean_ratio_interval(v, INTERVAL_LEVEL) for k, v in fresh_ratios.items()}
g = "fresh_seeds_quadratic"
N.group(g, "over $1/(\\mu t)$, is", "on the quadratic, with")
N.put(g, "geometric_mean_ratio", intervals["quadratic"][0])
N.put(g, "interval_level", INTERVAL_LEVEL)
N.put(g, "interval_lower", intervals["quadratic"][1])
N.put(g, "interval_upper", intervals["quadratic"][2])

g = "fresh_seeds_logistic_pool"
N.group(g, "]$. it is", "on the logistic pool, with")
N.put(g, "geometric_mean_ratio", intervals["logistic_pool"][0])
N.put(g, "interval_level", INTERVAL_LEVEL)
N.put(g, "interval_lower", intervals["logistic_pool"][1])
N.put(g, "interval_upper", intervals["logistic_pool"][2])

g = "fresh_seeds_synthetic_closeness"
N.group(g, "end within")
N.put(g, "largest_departure_from_one", max(abs(intervals[k][0] - 1) for k in ("quadratic", "logistic_pool")))

g = "fresh_seeds_forest_cover"
N.group(g, "mean ratio of")
N.put(g, "geometric_mean_ratio", intervals["forest_cover"][0])
N.put(g, "interval_level", INTERVAL_LEVEL)
N.put(g, "interval_lower", intervals["forest_cover"][1])
N.put(g, "interval_upper", intervals["forest_cover"][2])

g = "fresh_seeds_every_problem"
N.group(g, "of $1/(\\mu t)$ lies within")
N.put(g, "largest_departure_from_one", max(abs(v[0] - 1) for v in intervals.values()))

all_columns_ratio = fresh_ratio(fresh, "covtype")
assert len(all_columns_ratio) == 100
assert paired_t_pvalue(all_columns_ratio) >= TEST_LEVEL and sign_test_pvalue(all_columns_ratio) >= TEST_LEVEL
gm, lower, upper = mean_ratio_interval(all_columns_ratio, INTERVAL_LEVEL)
g = "fresh_seeds_forest_cover_all_columns"
N.group(g, "$100$ seeds is")
N.put(g, "geometric_mean_ratio", gm)
N.put(g, "interval_level", INTERVAL_LEVEL)
N.put(g, "interval_lower", lower)
N.put(g, "interval_upper", upper)

# %% [markdown]
# ## 14. The schedule benchmark on forest-cover data
#
# Six schedules at $b = 256$ and $T = 20{,}000$ across twenty seeds. The certified ratios are
# per-seed ratios of final empirical-Bernstein envelopes; their seed interval is the range of the
# central 95% of the per-seed natural-log ratios.

# %%
benchmark = read_rows(RESULTS / "forest_cover_schedule_benchmark_per_cell.jsonl")
assert len(benchmark) == 120 and all(r["measurements"]["coverage_dist"] == 1.0 for r in benchmark)


def bench(rows: list[dict], schedule: str, field: str) -> dict[int, float]:
    return {r["config"]["seed"]: r["measurements"][field] for r in rows if r["config"]["schedule"] == schedule}


GREEDY, CLASSICAL, MATCHED = "cert-greedy-eb", "classic-1-over-mu-t", "lsb-2-over-mu-t-plus-1"
greedy_slopes = list(bench(benchmark, GREEDY, "late_slope_eta").values())
g = "forest_cover_benchmark_exponents"
N.group(g, "rule's fitted decay exponents lie between")
N.put(g, "lowest", min(greedy_slopes))
N.put(g, "highest", max(greedy_slopes))

over_matched = paired(bench(benchmark, GREEDY, "final_Ueb"), bench(benchmark, MATCHED, "final_Ueb"))
over_classical = paired(bench(benchmark, GREEDY, "final_Ueb"), bench(benchmark, CLASSICAL, "final_Ueb"))
assert np.all(over_matched < 1) and np.all(over_classical > 1)
tail = (1 - INTERVAL_LEVEL) / 2
g = "forest_cover_benchmark_certified"
N.group(g, "certifies a factor", "log-ratio seed interval $[", "range of the central",
        "natural-log ratios. it certifies")
N.put(g, "matched_over_greedy", median(1 / over_matched))
N.put(g, "log_ratio_against_matched_lower", np.quantile(np.log(over_matched), tail))
N.put(g, "log_ratio_against_matched_upper", np.quantile(np.log(over_matched), 1 - tail))
N.put(g, "central_level", INTERVAL_LEVEL)
N.put(g, "greedy_above_classical", median(over_classical) - 1)
N.put(g, "log_ratio_against_classical_lower", np.quantile(np.log(over_classical), tail))
N.put(g, "log_ratio_against_classical_upper", np.quantile(np.log(over_classical), 1 - tail))

realized = {s: bench(benchmark, s, "final_Z") for s in (GREEDY, CLASSICAL, MATCHED)}
assert np.all(paired(realized[MATCHED], realized[CLASSICAL]) > 1)
assert np.all(paired(realized[MATCHED], realized[GREEDY]) > 1)
assert int(np.sum(paired(realized[GREEDY], realized[CLASSICAL]) < 1)) == 16
g = "forest_cover_benchmark_realized"
N.group(g, "median per-seed ratios of")
N.put(g, "matched_over_classical", median(paired(realized[MATCHED], realized[CLASSICAL])))
N.put(g, "matched_over_greedy", median(paired(realized[MATCHED], realized[GREEDY])))

# Across the three problems, the largest median per-seed factor between two members of the
# classical family, in certificate and in realized error.
family = {
    "quadratic": {f: {s: sweep_values(QUAD, s, f) for s in ("cert-greedy EB", "1/(mu t)", "2/(mu(t+1))")}
                  for f in ("U", "Z")},
    "logistic_pool": {f: {s: sweep_values(LOGISTIC, s, f) for s in ("cert-greedy EB", "1/(mu t)", "2/(mu(t+1))")}
                      for f in ("U", "Z")},
    "forest_cover": {f: {s: bench(benchmark, s, field) for s in (GREEDY, CLASSICAL, MATCHED)}
                     for f, field in (("U", "final_Ueb"), ("Z", "final_Z"))},
}


def largest_member_factor(field: str) -> float:
    factors = []
    for arms in family.values():
        members = list(arms[field].values())
        for i in range(len(members)):
            for j in range(len(members)):
                if i != j:
                    factors.append(median(paired(members[i], members[j])))
    return max(factors)


g = "classical_family_separation"
N.group(g, "median per-seed factors of at most", "in certificate and")
N.put(g, "certificate", largest_member_factor("U"))
N.put(g, "realized_error", largest_member_factor("Z"))

# %% [markdown]
# ## 15. Grid and finer evaluations of the greedy rule
#
# The finer evaluation (`cert-greedy-exact`) and the grid extended twenty points below its floor
# (`cert-greedy-grid60`) run on the seeds of the grid rule: the schedule sweep on the synthetic
# problems and the schedule benchmark on forest cover. Comparisons are geometric means of
# per-seed ratios. The same twenty forest-cover seeds are also run with every column
# standardized.

# %%
variants = read_rows(RESULTS / "greedy_rule_variants_per_cell.jsonl")
forest_variants = read_rows(RESULTS / "forest_cover_greedy_rule_variants_per_cell.jsonl")
all_columns_benchmark = read_rows(RESULTS / "schedule_benchmark_all_columns_per_cell.jsonl")
FINER, EXTENDED = "cert-greedy-exact", "cert-greedy-grid60"
# The forest-cover rows of the first variants file and of the first fresh-seed file standardize every
# column. They enter the comparison with every column standardized at the end of this section. The
# grid floor below is read from every greedy row of both fresh-seed files, including the first file's
# forest-cover rows.
synthetic_variants = [r for r in variants if r["config"]["substrate"] in ("quad", "logistic")]
synthetic_fresh = [r for r in fresh if r["config"]["substrate"] in ("quad", "logistic")]


def variant(rows: list[dict], substrate: str, schedule: str, field: str) -> dict[int, float]:
    return {r["config"]["seed"]: r["measurements"][field] for r in rows
            if r["config"]["substrate"] == substrate and r["config"]["schedule"] == schedule}


def evaluations(field: str) -> dict[str, dict[str, dict[int, float]]]:
    sweep_field = {"final_Ueb": "U", "final_Z": "Z"}[field]
    out = {}
    for label, substrate, key in (("quadratic", QUAD, "quad"), ("logistic_pool", LOGISTIC, "logistic")):
        out[label] = {"finer": variant(variants, key, FINER, field), "extended": variant(variants, key, EXTENDED, field),
                      "grid": sweep_values(substrate, "cert-greedy EB", sweep_field),
                      "classical": sweep_values(substrate, "1/(mu t)", sweep_field),
                      "matched": sweep_values(substrate, "2/(mu(t+1))", sweep_field)}
    out["forest_cover"] = {"finer": variant(forest_variants, "covtype", FINER, field),
                           "extended": variant(forest_variants, "covtype", EXTENDED, field),
                           "grid": bench(benchmark, GREEDY, field), "classical": bench(benchmark, CLASSICAL, field),
                           "matched": bench(benchmark, MATCHED, field)}
    out["forest_cover_all_columns"] = {
        "finer": variant(variants, "covtype", FINER, field), "extended": variant(variants, "covtype", EXTENDED, field),
        "grid": bench(all_columns_benchmark, GREEDY, field), "classical": bench(all_columns_benchmark, CLASSICAL, field),
        "matched": bench(all_columns_benchmark, MATCHED, field)}
    return out


certified, realized_error = evaluations("final_Ueb"), evaluations("final_Z")


def gm_ratio(arms: dict, a: str, b: str) -> float:
    return geometric_mean(paired(arms[a], arms[b]))


# The finer-evaluation table: how far each per-seed ratio of final certified envelopes lies from its entry, the
# geometric mean, and whether it lies on the entry's side of one. Printed as "within 2.1%".
finer_departures = []
for k in ("quadratic", "logistic_pool", "forest_cover"):
    for other in ("grid", "classical"):
        ratios = paired(certified[k]["finer"], certified[k][other])
        entry = geometric_mean(ratios)
        assert np.all((ratios > 1) == (entry > 1)), "a seed lies on the other side of one from its entry"
        finer_departures += list(np.abs(ratios / entry - 1))
g = "finer_evaluation_per_seed_spread"
N.group(g, "side of one as its entry and within")
N.put_upper_bound(g, "largest_departure", max(finer_departures), 3)


forest_finer_vs_classical = paired(realized_error["forest_cover"]["finer"], realized_error["forest_cover"]["classical"])
forest_finer_vs_grid = paired(realized_error["forest_cover"]["finer"], realized_error["forest_cover"]["grid"])
assert int(np.sum(forest_finer_vs_classical < 1)) == int(np.sum(forest_finer_vs_grid < 1)) == 18
g = "finer_evaluation_forest_cover_realized"
N.group(g, "on forest cover it ends", "on forest cover, it ends", "below $1/(\\mu t)$ and")
N.put(g, "below_classical", 1 - geometric_mean(forest_finer_vs_classical))
N.put(g, "below_grid", 1 - geometric_mean(forest_finer_vs_grid))

drop_against_matched = [1 - gm_ratio(realized_error[k], "finer", "matched")
                        for k in ("quadratic", "logistic_pool", "forest_cover")]
g = "finer_evaluation_against_matched_realized"
N.group(g, "it ends between")
N.put(g, "smallest_drop", min(drop_against_matched))
N.put(g, "largest_drop", max(drop_against_matched))

floor_values = [MU * r["trajectory"][-1]["t"] * r["trajectory"][-1]["eta"] for r in fresh + fresh_forest
                if r["config"]["schedule"] == GREEDY]
assert max(floor_values) - min(floor_values) < 1e-12
g = "grid_floor"
N.group(g, "its smallest stepsize", "reach the grid's floor at median checkpoints")
N.put(g, "scaled_floor_at_horizon", floor_values[0])
# For each problem, the median checkpoint at which the greedy runs of the fresh seeds first stand
# at the floor. On forest cover only the runs with the ten quantitative columns standardized enter.
for label, rows, substrate in (("quadratic", synthetic_fresh, "quad"), ("logistic_pool", synthetic_fresh, "logistic"),
                               ("forest_cover", fresh_forest, "covtype")):
    first_at_floor = []
    for r in rows:
        if r["config"]["substrate"] != substrate or r["config"]["schedule"] != GREEDY:
            continue
        t = np.array([p["t"] for p in r["trajectory"]], float)
        eta = np.array([p["eta"] for p in r["trajectory"]], float)
        floor_eta = floor_values[0] / (MU * t[-1])
        first_at_floor.append(t[int(np.argmax(eta <= floor_eta * (1 + 1e-9)))])
    N.put(g, f"{label}_median_first_checkpoint_at_floor", np.median(first_at_floor))

extended_change = np.concatenate([paired(certified[k]["extended"], certified[k]["grid"]) - 1
                                  for k in ("quadratic", "logistic_pool", "forest_cover")])
forest_extended_certified = paired(certified["forest_cover"]["extended"], certified["forest_cover"]["grid"])
assert np.all(forest_extended_certified > 1)
g = "floor_extended_grid"
N.group(g, "changes the final certificate by at most", "raises the certificate on every seed, by",
        "realized error there by")
N.put(g, "largest_certificate_change", float(np.max(np.abs(extended_change))))
N.put(g, "forest_cover_certificate_raise", geometric_mean(forest_extended_certified) - 1)
N.put(g, "forest_cover_realized_drop", 1 - gm_ratio(realized_error["forest_cover"], "extended", "grid"))

# Fitted decay exponents under every evaluation: the finer evaluation and the floor-extended grid
# (sixty runs each) and the grid rule on the fresh seeds (five hundred runs).
finer_slopes = [r["measurements"]["late_slope_eta"] for r in synthetic_variants + forest_variants
                if r["config"]["schedule"] == FINER]
extended_rows = [r for r in synthetic_variants + forest_variants if r["config"]["schedule"] == EXTENDED]
fresh_slopes = [r["measurements"]["late_slope_eta"] for r in synthetic_fresh + fresh_forest
                if r["config"]["schedule"] == GREEDY]
assert (len(finer_slopes), len(extended_rows), len(fresh_slopes)) == (60, 60, 500)
extended_sorted = sorted(extended_rows, key=lambda r: r["measurements"]["late_slope_eta"])
two_highest, other_extended = extended_sorted[-2:], extended_sorted[:-2]
assert all(r["config"]["substrate"] == "covtype" for r in two_highest)
other_slopes = finer_slopes + [r["measurements"]["late_slope_eta"] for r in other_extended] + fresh_slopes

g = "greedy_exponents_every_evaluation"
N.group(g, "its fitted decay exponents lie between", "evaluation the fitted decay exponents lie between", "evaluation, the fitted decay exponents lie between",
        "decay exponents of the greedy rule lie between")
N.put(g, "lowest_but_two", min(other_slopes))
N.put(g, "highest_but_two", max(other_slopes))

g = "floor_extended_grid_exponents"
N.group(g, "on the floor-extended grid,", "other $58$ runs lie between", "each fit reads")
N.put(g, "second_highest", two_highest[0]["measurements"]["late_slope_eta"])
N.put(g, "highest", two_highest[1]["measurements"]["late_slope_eta"])
N.put(g, "others_lowest", min(r["measurements"]["late_slope_eta"] for r in other_extended))
N.put(g, "others_highest", max(r["measurements"]["late_slope_eta"] for r in other_extended))
for rank, r in enumerate(two_highest):
    t = np.array([p["t"] for p in r["trajectory"]], float)
    eta = np.array([p["eta"] for p in r["trajectory"]], float)
    late = t >= 2000
    below_classical = 1 / (MU * t * eta)
    outlier = int(np.argmax(np.where(late, below_classical, -np.inf)))
    assert abs(late_slope(t, eta) - r["measurements"]["late_slope_eta"]) < 1e-12
    keep = np.ones(t.size, bool)
    keep[outlier] = False
    N.put(g, f"refit_without_outlier_{rank}", late_slope(t[keep], eta[keep]))
    N.put(g, f"outlier_factor_below_classical_{rank}", below_classical[outlier])

all_col = {f: v["forest_cover_all_columns"] for f, v in (("U", certified), ("Z", realized_error))}
assert np.all(paired(all_col["U"]["extended"], all_col["U"]["grid"]) < 1)
g = "finer_evaluation_forest_cover_all_columns"
N.group(g, "in realized error and", "final certificate is then", "grid rule's on every seed, by",
        "exponent then lies between")
N.put(g, "realized_finer_over_classical", gm_ratio(all_col["Z"], "finer", "classical"))
N.put(g, "realized_below_grid", 1 - gm_ratio(all_col["Z"], "finer", "grid"))
N.put(g, "certificate_below_grid", 1 - gm_ratio(all_col["U"], "finer", "grid"))
N.put(g, "extended_certificate_below_grid", 1 - gm_ratio(all_col["U"], "extended", "grid"))
# Every fitted exponent of the greedy rule on forest cover with every column standardized: the finer
# evaluation, the floor-extended grid, and the grid rule on the benchmark seeds and on the fresh seeds.
all_columns_slopes = [r["measurements"]["late_slope_eta"] for r in variants + fresh + all_columns_benchmark
                      if r["config"].get("substrate", "covtype") == "covtype"
                      and r["config"]["schedule"] in (FINER, EXTENDED, GREEDY)]
assert len(all_columns_slopes) == 20 + 20 + 100 + 20
N.put(g, "exponent_lowest", min(all_columns_slopes))
N.put(g, "exponent_highest", max(all_columns_slopes))

# %% [markdown]
# ## 16. The terminal-recovery regime map
#
# Three seeds in each row of the grid: the quadratic and the logistic pool, and ridge logistic on
# the forest-cover pool with the ten quantitative columns standardized; two minibatch sizes; two
# starting envelopes. Each run stores, at every recorded checkpoint, the fraction of the
# averaged-side gap that the recovery returns for each certificate and its oracle variant, and the
# observable lower bound against the true distance.

# %%
regime_map = [r for r in read_rows(RESULTS / "terminal_recovery_per_cell.jsonl")
              if r["config"]["substrate"] in ("quad", "logistic")] + forest_regime_map
assert len(regime_map) == 36


def largest(field: str, substrates: tuple[str, ...], horizon: bool = False) -> float:
    return max((r["trajectory"][-1][field] if horizon else max(p[field] for p in r["trajectory"]))
               for r in regime_map if r["config"]["substrate"] in substrates)


ALL_SUBSTRATES = ("quad", "logistic", "covtype-logistic")
observable = max(largest("rec_frac_eb", ALL_SUBSTRATES), largest("rec_frac_h", ALL_SUBSTRATES))
assert observable == largest("rec_frac_eb", ("logistic",))
g = "terminal_recovery_maximum"
N.group(g, "checkpoints is")
N.put(g, "largest_observable", observable)
g = "terminal_recovery"
N.group(g, "worth at most", "recovery returns at most")
N.put_upper_bound(g, "largest_observable", observable, 3)  # printed as "at most 4.5%"
g = "terminal_recovery_ceiling"
N.group(g, "never reaches")
N.put_upper_bound(g, "largest_observable", observable, 2)  # printed as "never reaches 5%"
g = "terminal_recovery_sub_gaussian"
N.group(g, "never recovers more than")
N.put(g, "largest", largest("rec_frac_h", ALL_SUBSTRATES))
g = "terminal_recovery_oracle"
N.group(g, "worth up to", "to as much as", "recorded checkpoints and", "observable certificates and at most",
        "reaches no more than")
oracle = max(largest("rec_frac_eb_oracle", ALL_SUBSTRATES), largest("rec_frac_h_oracle", ALL_SUBSTRATES))
assert oracle == largest("rec_frac_eb_oracle", ("logistic",))
N.put(g, "largest", oracle)
N.put(g, "largest_at_horizon_logistic_pool",
      max(largest(f, ("logistic",), horizon=True) for f in ("rec_frac_eb_oracle", "rec_frac_h_oracle")))
N.put_upper_bound(g, "largest_other_problems",  # printed as "no more than 2.3%"
                  max(largest(f, ("quad", "covtype-logistic")) for f in ("rec_frac_eb_oracle", "rec_frac_h_oracle")), 3)
assert all(all(v == 1.0 for v in r["measurements"]["coverage"].values())
           and all(v == 1.0 for v in r["measurements"]["coverage_corrected"].values()) for r in regime_map)

g = "terminal_recovery_lower_bound"
N.group(g, "true distance are", "logistic pool against")
for substrate, label in (("logistic", "logistic_pool"), ("quad", "quadratic"), ("covtype-logistic", "forest_cover")):
    N.put(g, label, median(p["LB"] / p["Z_next"] for r in regime_map if r["config"]["substrate"] == substrate
                           for p in r["trajectory"]))

# %% [markdown]
# ## Write the record

# %%
N.write(RESULTS / "numbers.json")
