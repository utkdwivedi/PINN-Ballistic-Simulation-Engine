# Contributing

Contributions are welcome. For changes:

1. Create a branch from `main`.
2. Keep changes focused and add or update tests where behavior changes.
3. Install the development dependencies with `python -m pip install -e ".[dev]"` in a fresh virtual environment. Run `python -m pip check` to verify dependencies.
4. Run `ruff check .`, `mypy . --ignore-missing-imports`, and `python -m pytest tests/ -v --cov=. --cov-report=xml --cov-report=term-missing --cov-fail-under=80`. CI reports these checks independently.
5. Open a pull request with a concise summary and any relevant validation details.

## First contribution

Documentation corrections, broken links, and installation reports are welcome. Search the [open issues](https://github.com/utkdwivedi/PINN-Ballistic-Simulation-Engine/issues) for an existing report before opening a new one. For an installation issue, include your operating system, Python version, the command you ran, and the first error message.

For a documentation pull request, link the affected section and say how you checked the change. For a code change, include the relevant test command and result. Mention any existing CI failure you also observed on the base commit.
