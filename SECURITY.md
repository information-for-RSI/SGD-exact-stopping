# Security policy

## Report a vulnerability

Use GitHub's private form: open the repository's **Security** tab and choose **Report a vulnerability**. Please do not
open a public issue for a security problem.

Say which file and which commit are affected, what an attacker could do, and how to reproduce the problem.

## Supported versions

Fixes go into the `main` branch. The paper folder pins the versions it was tested with.

## File and network access

The notebooks in `papers/sgd-exact-stopping` read files inside that folder and write figures, tables and result files into
the same folder. They make no network request, and neither do `smoke_test.py` and `.github/check_outputs.py`. Installing
the folder's requirements downloads packages from PyPI.

Some scripts in `reproduce/` download the forest cover dataset through scikit-learn, most of them only with a flag.
