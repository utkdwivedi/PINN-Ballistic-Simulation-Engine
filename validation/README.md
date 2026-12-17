# Experimental validation status

No experimental CSV datasets are committed in the reviewed revision. Independent experimental validation is therefore **not established**.

Run the [comparison script](../scripts/eval/validate_against_experiments.py) from the repository root with `python -m scripts.eval.validate_against_experiments`. Only `validation/*.csv` files are discovered. Each file needs at least one record and the following header fields.

```csv
material,thickness_mm,projectile_mass_g,projectile_diameter_mm,projectile_shape,v_impact_ms,v_residual_ms,source
```

| CLI exit | Meaning |
|---|---|
| 2 | No experimental CSVs found. CI skips the experimental comparison jobs. |
| 1 | Comparison failed. Disregard partial tables and plots from this run. |
| 0 | All records were compared and plots written. This does not certify accuracy. |

CI runs synthetic harness tests even when there are no experimental files. A green harness check alone provides no experimental evidence. The historical PINN prediction path still requires repair and verification before its results can be used.

A calibration target or comparison against another implementation is not independent experimental evidence. See the [scientific audit report](../reports/FINAL_REPORT.md#scientific-audit-status).
