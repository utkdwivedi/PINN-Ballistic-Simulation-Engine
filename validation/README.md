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

## Supported comparisons

Use material keys from `materials_config.json`. The harness uses the generator's reference projectile (7.9 g, 7.62 mm) and accepts `cylindrical` as the shape label, following the [model description](../reports/PINN_DEEP_AUDIT_REPORT.md). The network has no inputs for projectile geometry or mass. The comparison assumes normal incidence and 298 K. If supplied, `obliquity_deg` and `plate_temperature_K` must match those assumptions. Thickness and impact speed must fall within the input normalization ranges.

The harness evaluates `models/hardpinn.pt` at the rear face. It converts the trajectory velocity to m/s and applies the simulator's momentum adjustment once. The reported PINN residual is therefore a derived estimate. The checkpoint does not supply an independent perforation label or a separate training manifest. The harness assumes the repository's material order and generator defaults. Normalization bounds do not establish training coverage.

CI checks the software with synthetic records and the bundled checkpoint even when there are no experimental files. A green harness check alone provides no experimental evidence.

A calibration target or comparison against another implementation is not independent experimental evidence. See the [scientific audit report](../reports/FINAL_REPORT.md#scientific-audit-status).
