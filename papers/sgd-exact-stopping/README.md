# How much evidence does it take to stop SGD? Exact accounting for anytime-valid stopping rules

Reproduction code for the paper *How much evidence does it take to stop SGD? Exact accounting for anytime-valid stopping rules* by Akshay Balsubramani.

**Paper:** [paper/sgd-exact-stopping.pdf](paper/sgd-exact-stopping.pdf), the white paper, rebuilt from the manuscript at each release. The paper is not on arXiv yet.

Stochastic gradient descent can stop once a certificate, an error bound computed from the run alone, is small enough. Published certificates make such trajectory-adaptive stopping rules valid at every step at once, but they end well above the true error and so stop runs late. We count the evidence taken by a stop. For strongly convex objectives with bounded gradients, a rule that is valid at level $\alpha$ and uses strong convexity at one query at a time needs on average at least $\log(1/\alpha)$ nats to rule out a given wrong optimum on every run, $4.6$ at $\alpha = 0.01$. On forest cover at minibatch size $256$, for wrong optima $0.15$ to $0.5$ away in the two noisiest directions, the best published certificate takes $153$ to $184$ nats, and a new one, which tests every possible optimum on each sampled gradient, takes $21$ to $27$. For these objectives, and for momentum methods and Muon on smooth ones, an exact identity splits the gap between certificate and truth, even for biased gradients. Where the truth is known, SGD's gap comes mostly from the certificate's earlier bounds, and Muon's from a worst case over the momentum's bias and a root mean square in place of an average. We also compute the smallest bound allowed by the inequalities behind a certificate. At the tolerances of published stopping tests, the new test applied to the suboptimality stops SGD eight times earlier than the best published rule, and this smallest bound stops Muon five times earlier.

The notebooks in `notebooks/` draw every computed figure in the paper, write its results tables, and record most of the numbers it reports. The rest are settings of its protocols, whole-number counts, values quoted from other work, and three measured values:

- the factors 47 to 384 by which the betting envelope stands above the certificate on FrozenLake under $G = 21.9$ (the appendix on the recipe's envelopes), which `reported_numbers.py` computes and checks without recording;
- the greedy rule's final certificate on the logistic pool, a third below the matched schedule's (the appendix on schedules); the per-seed certificates are in `results/schedule_sweep_seeds_summary.json`;
- the initialization component, below $10^{-6}$ of each gap from $t = 10^4$ on the ridge problem (the appendix on the recipe's envelopes); the components are in `results/recipe_ridge_t1e6_per_cell.jsonl`.

The notebooks read only the stored results in `results/`, so each runs on a CPU in seconds.

## Quick start

```bash
pip install -r requirements.txt
python smoke_test.py
cd notebooks
python figures_ledger.py
python figures_schedules.py
python figures_momentum.py
python figures_stopping.py
python figures_evidence.py
python tables.py
python reported_numbers.py
```

`smoke_test.py` runs the certificate engine on the ridge-logistic pool at $T = 3{,}000$, $b = 1$. It checks that the ledger closes at floating-point precision, that the run recovers the stored final certificates, and that the substitution component is the largest named component of the sub-Gaussian distance gap at the horizon. It then replays the first 1,000 steps of the momentum runs on the synthetic problem at $b = 64$ for two seeds, and checks that the identities of the momentum ledgers close, that both certificates hold and that the stored values are recovered.

Run the notebooks from `notebooks/`. No notebook reads what another writes, so any one can be run alone. Each is a jupytext percent-format script, stored beside its executed copy (`.ipynb`).

The notebooks were recorded on Linux with Python 3.12 and the versions pinned in `requirements.txt`, which installs on Python 3.10 to 3.14. `notebooks/OUTPUTS.json` lists, for each recorded run, the SHA-256 of every input it read and every file it wrote, and the package versions it ran with. A rerun on another system can differ from those files. The repository's tests rerun the notebooks on Linux, macOS and Windows and compare the rewritten numbers and tables with the committed ones.

## What each notebook writes

| Notebook | Writes |
|---|---|
| `figures_ledger.py` | `figures/certificate-covertype.pdf`, `certificate-slack-nats.pdf`, `certificate-self-inflation.pdf`, `certificate-recipe-envelopes.pdf`, `certificate-schedules.pdf`, `certificate-exact.pdf` |
| `figures_schedules.py` | `figures/certificate-covertype-schedule-benchmark.pdf`, `certificate-terminal-recovery.pdf`, `certificate-separability.pdf`, `certificate-schedule-seeds.pdf` |
| `figures_momentum.py` | `figures/certificate-momentum.pdf`, `tables/momentum_certificates.tex` and `results/numbers_momentum.json`, the reported numbers on momentum methods |
| `figures_stopping.py` | `figures/certificate-stopping.pdf`, `certificate-stopping-all.pdf`, `tables/stopping_sgd.tex`, `tables/stopping_momentum.tex` and `results/numbers_stopping.json`, the reported numbers on stopping times |
| `figures_evidence.py` | `figures/certificate-evidence.pdf`, `tables/evidence_fixed_points.tex`, `tables/evidence_edges.tex`, `tables/evidence_account.tex`, `tables/evidence_bound.tex` and `results/numbers_evidence.json`, the reported numbers on the evidence that a stop takes |
| `tables.py` | the other nine LaTeX `tabular` fragments in `tables/` |
| `reported_numbers.py` | `results/numbers.json`, which maps descriptive keys to values at full precision |

The helper modules `plot_style.py`, `table_helpers.py` and `number_records.py` sit beside the notebooks.

## What each script in `reproduce/` produced

The scripts in `reproduce/` are the code behind most of the stored rows. Three stored files were not made by any script in this folder: `results/certificate_ledger_trajectories.json`, `results/certificate_schedules_trajectories.json` and `results/forest_cover_decomposition_all_columns_trajectories.json`. They hold `run_ledger`'s per-checkpoint arrays, with a `_call` record of each run's settings. The three `results/*_summary_replay.json` files are the summaries of the runs that gave these arrays. Those runs repeated the ones behind the matching `*_summary.json` files. Apart from wall times, duality gaps, the error bounds computed from these gaps, and identity residuals, the two agree to about ten digits. The scripts are here to read and to reuse. Several ran as cell-by-cell jobs on a cloud batch runner that is not in this repository, so they do not all run end to end from this folder. Their per-cell rows are in `results/`. The runner wrote the dense rows of `results/forest_cover_schedule_benchmark_per_cell.jsonl` around `covertype_schedule_benchmark.run_cell`, which it ran without the ledger's full-pool pass. Those rows record `ledger_on = false` and null `ident_max_relerr` and `final_shares_eb`. In this folder, `run_cell` runs the full ledger. Its rows have no `ledger_on` field and record values for `ident_max_relerr` and `final_shares_eb`. The forest-cover scripts need `pip install scikit-learn`. Without a flag, only `covertype_decomposition.py` and `certbench_shared.prep_covtype_pools()` download the forest-cover data. The four momentum scripts, `forest_cover_stopping.py` and the four `evidence_*.py` scripts download it when given `--allow-download`. The other scripts read scikit-learn's cache and stop if it is empty. Eight of these also need the optima that `certbench_shared.prep_covtype_pools()` writes, in the standardization mode they run: `covertype_schedule_benchmark.py`, `conservatism_predictor.py`, `terminal_recovery_regimes.py`, `greedy_classic_power.py`, `greedy_rule_variants.py`, `source_replication_control.py`, `exact_certificate.py` and `exact_betting.py`. Neither the data nor the optima are committed.

"The source" below means the certificates of Aolaritei, Lévy, Bach and Jordan (arXiv:2608.25551). "The recipe" means the envelopes of Bonnerjee and Ramdas (arXiv:2610.23570). The momentum certificate is that of Aolaritei, Dupuis, Haddouche and Rebeschini (arXiv:2612.39558).

| Script | Produces |
| --- | --- |
| `certificate_ledger.py` | The ledger engine and its runs on the two synthetic problems: identity residuals, gap shares, the conservatism relation |
| `covertype_decomposition.py` | The source's forest-cover hinge protocol with every column standardized, decomposed by the ledger |
| `certificate_schedules.py` | Six predictable schedules under the ledger, one seed |
| `schedule_sweep.py` | The same schedules across seeds |
| `sgd_certificate_strengthenings_receipts.py` | Numerical checks of the conservatism relation, the greedy rule's closed form, the general-weights leak identity and the recovery of the terminal term |
| `covertype_schedule_benchmark.py` | The six schedules on the forest-cover protocol |
| `conservatism_predictor.py` | The conservatism relation as a forecast of final conservatism |
| `terminal_recovery_regimes.py` | The averaged-side terminal recovery across regimes |
| `greedy_classic_power.py` | The greedy stepsize against $1/(\mu t)$ in realized error |
| `greedy_rule_variants.py` | Finer evaluations of the greedy rule against the benchmarked grid |
| `greedy_minimizer_scan.py` | The exact minimizer of the greedy rule's predicted envelope at every step of a benchmark run on each synthetic problem, checked against a dense evaluation. Its results are stored as `results/greedy_minimizer_scan_logistic.json` and `results/greedy_minimizer_scan_quadratic.json`, which are read by `notebooks/reported_numbers.py`. |
| `stationary_rule_misses.py` | The steps at which the stationary rule, the four-candidate rule of `greedy_rule_variants.py`, ends above the exact minimum of the predicted envelope, and the steps at which it ends above the envelope's dense minimum, as a check. Its results are stored as `results/stationary_rule_exact_misses_logistic.json`, `results/stationary_rule_exact_misses_quadratic.json`, `results/stationary_rule_misses_logistic.json` and `results/stationary_rule_misses_quadratic.json`, which are read by `notebooks/reported_numbers.py`. |
| `source_replication_control.py` | Replication of the source's forest-cover numbers |
| `ridge_envelopes.py` | The recipe's envelopes on its ridge problem, with the ledger |
| `td_frozenlake.py` | TD(0) policy evaluation on the recipe's FrozenLake problem: the recipe's betting and stitching envelopes against the candidate-indexed certificate, with a Markov-sampling arm |
| `td_frozenlake_unit_bound.py` | The recipe's betting envelope and two forms of its stitching envelope against the candidate-indexed certificate on FrozenLake, under the gradient bound $G = 1$ |
| `adaptive_optimizers.py` | The candidate-indexed certificate on five optimizers on the ridge problem |
| `candidate_coverage.py` | Coverage stress test of the candidate-indexed certificate, with a positive control |
| `covertype_candidate.py` | The candidate-indexed certificate on the forest-cover protocol |
| `covertype_per_example.py` | The same, with one increment per example gradient |
| `covertype_optimizers_per_example.py` | Five optimizers on forest cover, with one increment per example gradient |
| `exact_certificate.py` | The exact certificates of the source's sub-Gaussian and empirical-Bernstein boundaries on nine stored runs. Each candidate optimum is tested against the boundary at its own distances, and each final certificate is split at the worst optimum the observations cannot exclude. Its rows are `results/exact_certificate_per_cell.jsonl`. |
| `exact_betting.py` | The exact certificate of the candidate-indexed test on the three forest-cover runs, indexed by gradient evaluations. Its rows are `results/exact_betting_per_cell.jsonl`. |
| `momentum_certificates.py` | The momentum certificate, the ball certificate and every component of both momentum ledgers for four methods on ten seeds, one problem and minibatch size (an arm) per run. Its results are `results/momentum_<arm>.json`. |
| `momentum_exact_certificate.py` | The bracket of the exact momentum certificate on the same runs, after 1,000, 10,000 and 100,000 steps. Its results are `results/momentum_exact_<arm>.json`. |
| `momentum_boundaries.py` | The ball certificate and the bracket again on the same runs, with five concentration boundaries in place of one. Its results are `results/momentum_boundaries_<arm>.json`, from which the paper reads the ball certificate (`five`), the lower end of the bracket (`lower`) and, on forest cover at b = 512, its upper end (`upper`). |
| `momentum_stopping.py` | The step at which each momentum certificate stops a run, for every tolerance on a fine grid, on the runs of `momentum_certificates.py`. Its results are `results/momentum_stopping_<arm>.json`. |
| `forest_cover_stopping.py` | The same for projected SGD on the forest-cover protocol: the source's certificates, the recipe's betting envelope and the candidate-indexed certificates of the squared distance and of the suboptimality. Its results are `results/forest_cover_stopping_<arm>.json`. |
| `evidence_accounts.py` | On six recorded runs of projected SGD on forest cover, the evidence in nats that the run holds at the edge of each certificate and at its stops, and the account of the candidate-indexed certificate at the farthest point of its set. Its results are `results/evidence_accounts.json`. |
| `evidence_fixed_points.py` | The evidence held against points fixed in advance at the step at which each certificate rules them out, on 32 runs. Its results are `results/evidence_fixed_points.json`. |
| `evidence_stop_limit.py` | The first step at which the likelihood ratio over 2,400 points beyond a tolerance, averaged, falls below multiples of the level, on 32 runs for each tolerance: a bound on how early a rule can stop that uses strong convexity at one query at a time. Its results are `results/evidence_stop_limit_<arm>.json`. |
| `evidence_limit_check.py` | The same ratio with every bet recomputed over all rows of the data, beside the bets of `evidence_stop_limit.py`, on eight of the runs and fewer points. Its results are `results/evidence_limit_check.json`. |
| `adaptive_envelopes.py` | Helper: the recipe's envelopes |
| `candidate_certificate.py` | Helper: the candidate-indexed certificate |
| `certbench_shared.py` | Helper: shared problems and engines for the benchmark scripts |
| `exact_certificate_lib.py` | Helper: the suprema over the candidate sets that define the exact certificates |
| `persist_rows.py` | Helper: writes a rerun's per-cell rows. The stored per-cell rows came from another writer, which also recorded `run_mode`, `run_mode_declared` and `schema_version`, in some files `arm` and `substrate_provenance`, and in six forest-cover files `config.covtype_standardize`. The rows of `results/forest_cover_decomposition_per_cell.jsonl` also carry `measurements.harness_wall_s_total` and trajectory keys joined with dots, such as `extras.Wh`. |

Four scripts also draw figures of their own: `certificate_ledger.py`, `certificate_schedules.py`, `covertype_decomposition.py` and `schedule_sweep.py`. They write these drafts, with a JSON summary of each run, to `reproduce/output/`. The paper's figures in `figures/` come from the notebooks, and the scripts leave them as they are.

The four momentum scripts, `forest_cover_stopping.py` and the four `evidence_*.py` scripts run end to end from this folder. The arms of the momentum scripts are `p1_b512` and `p1_b64`, the synthetic problem of arXiv:2612.39558, and `p2_b512` and `p2_b64`, forest cover, at minibatch sizes 512 and 64. The arms of `forest_cover_stopping.py` are its minibatch sizes, `b1`, `b32`, `b256` and `b1024`, and `b256_long`, one longer run. The arms of `evidence_stop_limit.py` are its tolerances, `0p2`, `0p1` and `0p05`, the last in four parts of eight seeds, `0p05_a` to `0p05_d`. The forest-cover scripts among these read scikit-learn's cache, or download the data with `--allow-download`. In the two families of stopping files `first` holds, for each rule and each entry of `tolerances`, the first step at which the rule stops, with 0 where it does not stop within the run. In `results/momentum_<arm>.json` each array is indexed by recorded step, method and seed, and these fields carry the paper's quantities:

| Field | In the paper |
| --- | --- |
| `A` | the average gradient norm $\mathcal N_t$ |
| `B`, `C` | the squared radii $Q_t$ and $Q'_t$ |
| `U` | the published certificate, with the smaller radius |
| `bound_ball` | the ball certificate |
| `triangle`, `jensen`, `radius` | the three terms of the gap |
| `gap_terminal`, `gap_initial`, `gap_smooth` | the smoothness component, in three parts |
| `gap_square`, `gap_boundary` | the worst-case bias and the boundary component |

Some stored files record the SHA-256 of the scripts that made them: the results of the `evidence_*.py` scripts, under `meta`, and `results/recipe_td_frozenlake_g1_per_cell.jsonl`, which names a copy of `td_frozenlake.py`. Two of the copies that ran differ from the scripts here, and the functions that compute are the same in both. `evidence_accounts.py` differs in three import lines, and `td_frozenlake.py` in its imports, comments, command line and output names, and in a table of printed values that no function reads, which is left out here.

`greedy_minimizer_scan.py` and `stationary_rule_misses.py` run end to end from this folder. They write their JSON files to `reproduce/output/`, or to the folder `--out-dir` names, so by default a rerun leaves untouched the stored files of the same names in `results/`. The rerun's files differ from the stored ones in `wall_s` (recorded in the two scan files) and, on another system, in the trailing digits of some values.

The forest-cover data are the [Covertype](https://doi.org/10.24432/C50K5N) data set of the UCI Machine Learning Repository, by Jock Blackard (1998), licensed under CC BY 4.0. The paper cites the study behind them, Blackard and Dean (1999). The scripts load the data through scikit-learn, and this repository holds no copy.

The forest-cover scripts standardize the features in one of two modes. The dense mode standardizes only the ten quantitative columns. This is the paper's reading of the source's "dense features", checked against the source's printed numbers in the appendix on further measurements. Unless the paper says otherwise, its forest-cover values use this mode. The all-columns mode also standardizes the 44 binary indicators. The paper's appendix of measured values gives forest-cover values under it as well.

| Script | Standardized columns |
| --- | --- |
| `covertype_schedule_benchmark.py`, `conservatism_predictor.py`, `terminal_recovery_regimes.py`, `greedy_classic_power.py`, `greedy_rule_variants.py` | all, or dense when `COVTYPE_STANDARDIZE=dense` is set |
| `covertype_candidate.py`, `covertype_per_example.py`, `covertype_optimizers_per_example.py`, `forest_cover_stopping.py`, `exact_certificate.py`, `exact_betting.py`, the four `evidence_*.py` | dense |
| the four momentum scripts | dense, with each row then scaled to unit norm |
| `source_replication_control.py` | both, in separate runs |
| `covertype_decomposition.py` | all, with no switch |

The forest-cover rows of `results/forest_cover_decomposition_per_cell.jsonl`, drawn in Figure 1, were written by the runner. It ran `covertype_decomposition.py` with its `load_covertype` replaced by `certbench_shared.load_covertype_signed(standardize="dense")`. The script itself writes no per-cell rows.

## Layout

| Path | Contents |
|---|---|
| `paper/` | The white paper and `RELEASE.json`, the record of its build |
| `notebooks/` | The notebooks, their executed copies, their helper modules and `OUTPUTS.json` |
| `results/` | The stored results, most of which the notebooks read, and `numbers.json`, `numbers_momentum.json`, `numbers_stopping.json` and `numbers_evidence.json`, which they write |
| `figures/`, `tables/` | The figures and table fragments, as the notebooks write them |
| `reproduce/` | The scripts behind most of the stored results |
| `smoke_test.py` | The check described above |
| `requirements.txt` | The pinned packages |
