# How much evidence does it take to stop SGD? Exact accounting for anytime-valid stopping rules

This repository contains the paper *How much evidence does it take to stop SGD? Exact accounting for anytime-valid stopping rules* and
the code that draws its computed figures, writes its results tables and records most of its numbers from stored results.
The paper is not yet on arXiv. Its PDF is [`papers/sgd-exact-stopping/paper/sgd-exact-stopping.pdf`](papers/sgd-exact-stopping/paper/sgd-exact-stopping.pdf).

## The paper

Stochastic gradient descent can stop once a certificate, an error bound computed from the run alone, is small enough.
Published certificates are valid at every step at once, but they end well above the true error and so stop runs late. The
paper counts the evidence taken by a stop, in nats, and accounts for the gap between a certificate and the truth. Its
findings:

- For strongly convex objectives with bounded gradients, consider a rule that is valid at level `alpha` and uses strong
  convexity at one query at a time. To rule out a given wrong optimum on every run, it needs on average at least
  `log(1/alpha)` nats, which is 4.6 at `alpha = 0.01`.
- On forest cover at minibatch size 256, take wrong optima 0.15 to 0.5 away in the two noisiest directions. The best
  published certificate takes 153 to 184 nats to rule them out. A new one, which tests every possible optimum on each
  sampled gradient, takes 21 to 27.
- For these objectives, and for momentum methods and Muon on smooth ones, an exact identity splits the gap between
  certificate and truth, even for biased gradients. Where the truth is known, the gap of SGD comes mostly from the
  certificate's earlier bounds. The gap of Muon comes mostly from a worst case over the momentum's bias and from a root
  mean square in place of an average.
- The paper also computes the smallest bound allowed by the inequalities behind a certificate.
- At the tolerances of published stopping tests, the new test applied to the suboptimality stops SGD eight times earlier
  than the best published rule. The smallest bound stops Muon five times earlier than the published certificate.

## Reproducing the paper

The notebooks in `papers/sgd-exact-stopping/notebooks` read only stored results, need no GPU and make no network request. On
a CPU they take a minute or two in all. The pinned packages install on Python 3.10 to 3.14.

```bash
python -m venv .venv
source .venv/bin/activate
cd papers/sgd-exact-stopping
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

If the shell finds no `python`, make the environment with `python3 -m venv .venv`. On Windows, `.venv\Scripts\activate`
replaces the `source` line. No notebook needs the output of another.

The [folder's README](papers/sgd-exact-stopping/README.md) lists the outputs of each notebook and the scripts behind the
stored results. These scripts are in `reproduce/`. Those that use forest cover read it through scikit-learn, and the
folder's README says which of them download it.

## Citing

To cite the paper, use the `CITATION.cff` in [its folder](papers/sgd-exact-stopping). To cite the software, use
[`CITATION.cff`](CITATION.cff).

## Contributing

Bug reports and pull requests are welcome: see [`CONTRIBUTING.md`](CONTRIBUTING.md). To report a security problem,
follow [`SECURITY.md`](SECURITY.md).

## License

The code and the computed results are under the [MIT license](LICENSE). That license covers neither the PDF under
`papers/*/paper/`, which stays the author's copyright, nor the datasets that the scripts download.

By Akshay Balsubramani. [vac.bio](https://vac.bio)
