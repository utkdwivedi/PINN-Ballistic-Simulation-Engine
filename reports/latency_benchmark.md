# Historical latency and throughput report

The [committed JSON record](latency_benchmark.json) is retained unchanged as historical evidence. Its run identifier, exact hardware and environment were not authenticated in this review, and no benchmark was rerun.

## Interpretation and inconsistencies

- The JSON numerical baseline reports a mean and maximum, not the P50 and P95 previously claimed in this report.
- Single-query eager and traced entries report different latency statistics. The recorded traced P50 is higher, not lower, than the eager P50.
- The JSON field `peak_speedup` corresponds to the reported 10,000-item batch comparison, not the maximum throughput in the batch table.
- The separate Figure 10 caption reports incompatible figures and is not an independent measured result. See [figure guide](FIGURES.md).
- The recorded `acceptance_criteria_met` field is a historical flag, not a current acceptance decision, and no deployment readiness follows from these records.

See [scientific audit status](FINAL_REPORT.md#scientific-audit-status) for unresolved provenance and validation limitations.
