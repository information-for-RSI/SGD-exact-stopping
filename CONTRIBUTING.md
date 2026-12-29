# Contributing

Bug reports, questions and pull requests are welcome.

## Report a problem

Open an issue at <https://github.com/information-for-RSI/SGD-exact-stopping/issues>. Include:

- the command that was run, and its folder;
- the expected result and the actual one, with the full error message;
- the operating system, the Python version, and the versions of NumPy, SciPy and Matplotlib (`python -m pip list`
  shows them).

If a number in the paper does not reproduce, name the notebook that was run and the table, figure or number.

For a security problem, follow [SECURITY.md](SECURITY.md) instead of opening an issue.

## Set up a checkout

```bash
git clone https://github.com/information-for-RSI/SGD-exact-stopping.git
cd SGD-exact-stopping
python -m venv .venv
source .venv/bin/activate
python -m pip install -r papers/sgd-exact-stopping/requirements.txt
```

If the shell finds no `python`, make the environment with `python3 -m venv .venv`. On Windows, `.venv\Scripts\activate`
replaces the `source` line. The folder supports Python 3.10 to 3.14.

## Run the checks

The paper folder's checks, from `papers/sgd-exact-stopping`:

```bash
python smoke_test.py
rm results/numbers*.json tables/*.tex
cd notebooks
python figures_ledger.py
python figures_schedules.py
python figures_momentum.py
python figures_stopping.py
python figures_evidence.py
python tables.py
python reported_numbers.py
cd ..
python ../../.github/check_outputs.py
```

The `rm` line removes the committed numbers and tables, so that each has to be written again. When a notebook stops
with an error, its files stay missing and are reported by the last command. `git checkout -- figures results tables`
brings the committed files back. On Windows, use the Command Prompt, where `del results\numbers*.json tables\*.tex`
replaces the `rm` line.

The notebooks make no network request. The last command compares the numbers and tables rewritten by the notebooks with
the committed ones. It does not compare figures, since a figure's bytes can differ between systems.

The lint and the spelling check, from the repository root:

```bash
python -m pip install "ruff==0.17.3" "typos==1.51.1"
ruff check --select E4,E7,E9,F .
typos
```

On every push to main and every pull request, CI runs the paper folder's checks on Linux, macOS and Windows against
Python 3.10 to 3.14, and the lint and the spelling check once. While the repository is active, the folder's checks also
run once a month, and a monthly job checks the links in the Markdown files and the citation files.

## Pull requests

A pull request includes:

- a description of the problem it fixes and of the checks run on the fix;
- no change to a recorded figure, table or number. The paper folder reproduces one version of the paper, so its
  printed numbers stay as they are. To report one of them as wrong, open an issue first.

## License

A contributor who opens a pull request agrees that the contribution is licensed under the [MIT license](LICENSE) of
this repository.
