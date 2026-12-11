# Contributing

Contributions are welcome. For changes:

1. Create a branch from `main`.
2. Keep changes focused and add or update tests where behavior changes.
3. Install the development dependencies with `python -m pip install -e ".[dev]"` in a fresh virtual environment. Run `python -m pip check` to verify dependencies.
4. Run `ruff check .`, `mypy . --ignore-missing-imports`, and `python -m pytest tests/ -v --cov=. --cov-report=xml --cov-report=term-missing --cov-fail-under=80`. CI reports these checks independently.
5. Open a pull request with a concise summary and any relevant validation details.

## First contribution

Activate the development environment before running pre-commit. Its mypy hook uses that environment and checks the same source tree as CI. The generated wheel-build directory is excluded from mypy discovery.

CI checks the editable development install and the built wheel separately on Python 3.10, 3.11, and 3.12. The wheel check installs into a fresh environment and imports the installed package outside the checkout. See the [quality baseline](docs/quality-baseline.md) for existing failures and the scope of coverage.

Documentation corrections, broken links, and installation reports are welcome. Search the [open issues](https://github.com/utkdwivedi/PINN-Ballistic-Simulation-Engine/issues) for an existing report before opening a new one. For an installation issue, include your operating system, Python version, the command you ran, and the first error message.

For a documentation pull request, link the affected section and say how you checked the change. For a code change, include the relevant test command and result. Mention any existing CI failure you also observed on the base commit.
