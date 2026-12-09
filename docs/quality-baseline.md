# Repository quality baseline

Measured at commit `7b186f301995e8d4ef8eb10efa194acea929e15c`. Use this snapshot when comparing future changes to installation, test coverage, and static checks.

| Hosted check | Result |
| --- | --- |
| Development install | Python 3.10, 3.11, and 3.12 each completed the editable development install and dependency check. |
| pytest | On each Python version, 27 tests passed, seven skipped, and two warnings were reported. All three jobs failed the 80% coverage requirement at 42.72%. |
| Ruff | 376 findings. |
| mypy | 96 errors in 22 files after checking 38 source files. Module discovery completed. |
| Experimental validation | The Python 3.10 job stopped at a missing package import. The 3.11 job was cancelled. |
| GPU benchmark | Skipped on this push. The benchmark job requires a manual trigger. |

Evidence: [tests, installation and static checks](https://github.com/utkdwivedi/PINN-Ballistic-Simulation-Engine/actions/runs/48139700983), [validation](https://github.com/utkdwivedi/PINN-Ballistic-Simulation-Engine/actions/runs/48139700489), [benchmark](https://github.com/utkdwivedi/PINN-Ballistic-Simulation-Engine/actions/runs/48139700476).

## Interpreting the results

The coverage command uses `--cov=.` from the repository root. Its report includes package code, an imported script, and test modules. One data-loader test skips when its expected Parquet data is absent. Six tests share a prerequisite for the local training-data directory and skip when it is absent.

On Windows with Python 3.12.10, the development environment passed `python -m pip check`. An earlier local mypy run included generated wheel-build files and reported 144 errors across a scan of 48 files. Running `mypy . --exclude '^build/' --ignore-missing-imports` on the same checkout reproduced the hosted result of 96 errors in 22 files across 38 checked files. Future comparisons should use a clean checkout or record any extra discovery paths.
