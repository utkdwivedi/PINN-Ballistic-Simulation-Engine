# Experimental validation status

No experimental CSV datasets are committed in the reviewed revision. Independent experimental validation is therefore **not established**.

The historical harness is located at [scripts/eval/validate_against_experiments.py](../scripts/eval/validate_against_experiments.py). It searches the root `validation/` directory, not `validation/data/`. Its normal return when no CSVs are found is a no-data result and must not be interpreted as a successful validation.

A calibration target or comparison against another implementation is not independent experimental evidence. See the [scientific audit report](../reports/FINAL_REPORT.md#scientific-audit-status).
