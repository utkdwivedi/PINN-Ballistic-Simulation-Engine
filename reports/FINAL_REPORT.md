# Final Audit Report

## Scientific audit status

This is an evidence reconciliation, not a certification of predictive accuracy. The original reviewed PR head was `3353ce669f17102ee373c638709a10cc72fd6a16` (PR #2). Historical artifacts are not assumed to describe the current model or dataset.

| Finding | Evidence and interpretation | Status |
| --- | --- | --- |
| Dataset quality | [Committed audit summary](data_audit_summary.json) records 1,366,810 rows and `audit_passed: false`. The [current script](../scripts/data/audit_dataset.py) requires at least 1,400,000 rows, a shortfall of 33,190. Its configured output `results/reports/data_audit_summary.json` is not committed. The historical dataset revision and exact failing run are not authenticated. | Failed / provenance unverified |
| Experimental validation | No experimental CSVs are committed in the reviewed validation directories. A harness and a calibration target do not establish independent experimental accuracy; the harness returns normally when no data are present. | Not validated |
| Calibration scope | [Known limitations](../docs/known_limitations.md) describe single-point calibration. Transfer and independent validation remain unverified. | Open |
| Model comparison | [PINN metadata](../models/pinn_production_meta.json) and [FCNN metadata](../models/fcnn_production_meta.json) record different best validation MSE values, with PINN higher, but both label their architecture `hard_pinn`. No common run identifier or authenticated evaluation protocol was established. Figure 11 uses assigned values, not a measured ablation. | No overall accuracy ranking |
| Figure provenance | [Figure guide](FIGURES.md) identifies synthetic data, hardcoded values and fallback curves. No new evaluation was performed. | Illustrative / unverified |
| Performance reporting | [Historical benchmark record](latency_benchmark.json) uses a misleading peak field and does not substantiate the separate Figure 10 claims. See [benchmark notes](latency_benchmark.md). | Historical / unverified |

## Engineering evidence

The previous numerical scores were subjective historical ratings, not a current verification report. The rubric weights were not supplied. No updated weighted score is assigned.

| Area | Evidence and current review status |
| --- | --- |
| CI and linting | [Prior PR tests](https://github.com/utkdwivedi/PINN-Ballistic-Simulation-Engine/actions/runs/47668432257) reported 377 Ruff violations on Python 3.10 and 3.11; the Python 3.12 job was cancelled. These failures predate the remediation. |
| Validation workflow | [Prior run](https://github.com/utkdwivedi/PINN-Ballistic-Simulation-Engine/actions/runs/47668432305) failed Python setup; no harness result was obtained. A successful empty-data run would not establish validation. |
| Tests, coverage and typing | [Configured workflow](../.github/workflows/tests.yml) requires 80% coverage, and the original PR's preceding lint failure prevented pytest and mypy. The later [quality baseline](../docs/quality-baseline.md) records separate checks on `main`; it is historical, not a passing result for this PR. |
| Reproducibility | [Package metadata](../pyproject.toml) lists dependencies; the former empty `requirements-lock.txt` was removed on `main`. Exact reproducibility is not established. |
| Documentation and maintenance | [Improvement log](IMPROVEMENT_LOG.md) and [remediation tasks](PINN_REMEDIATION_TASKS.md) preserve historical claims and must not be treated as fresh verification. |
| Security and accessibility | No repository-wide secret scan, independent security audit or accessibility verification was performed in this review. |

## Remaining limitations

- CI success, current test coverage, type checking and reproducible environments remain unverified.
- Dataset provenance, independent experimental evidence and model-comparison provenance remain unresolved.
- Historical benchmark values are not a deployment-readiness claim.
- No generated data, model checkpoints, simulator code or measured results were added or changed by this evidence reconciliation.
