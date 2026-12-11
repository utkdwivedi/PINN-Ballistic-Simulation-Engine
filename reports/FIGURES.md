# Figure Captions & Interpretation Guide

**Evidence warning:** The checked-in gallery is historical. Inspection of [the figure generator](../scripts/viz/make_figures.py) found synthetic, hardcoded and fallback inputs. The existence of an image does not establish that its numbers came from an observed experiment, trained checkpoint or held-out dataset. The exact generation provenance of the checked-in images is unverified.

See the [scientific audit status](FINAL_REPORT.md#scientific-audit-status).

| Figure | Source-code evidence | Interpretation |
| --- | --- | --- |
| 1 — Training curves | Reads a recent log if available; otherwise draws dummy exponential curves. | Unverified; the associated log and run identifier are absent. |
| 2 — Validation curves | Computes a simulated mean curve and random variance band. | Illustrative, not a documented three-seed experiment. |
| 3 — Parity plots | Adds random noise to reference values. | Illustrative, not observed prediction accuracy. |
| 4 — Error analysis | Samples a synthetic error distribution. | Illustrative, not a measured test error distribution. |
| 5 — Trajectory overlays | Constructs model-like curves using noise on simulated reference values. | Illustrative, not a checkpoint evaluation. |
| 6 — Limit comparison | Includes simulated and noise-perturbed values. | Illustrative; not independent experimental validation. |
| 7 — Residual heatmap | No traceable evaluation artifact was established in this review. | Unverified; no quantitative conclusion. |
| 8 — Boundary-condition errors | Samples random errors. | Illustrative; not evidence of machine-precision behavior. |
| 9 — Extrapolation | Uses hardcoded error arrays. | Illustrative; no robustness ranking established. |
| 10 — Latency and throughput | Caption conflicts with the separate historical latency record. | Unverified; see [benchmark notes](latency_benchmark.md). |
| 11 — Ablation and sensitivity | Uses hardcoded MSE and heatmap values. | Illustrative; no measured ablation or optimal configuration established. |
| 12 — Coverage and distribution | Generates random coordinates and illustrative counts. | Illustrative; not a dataset manifest or coverage audit. |

The gallery assets remain under `reports/figures/` as historical illustrations. Do not interpret them as experimental results, benchmark acceptance evidence, or proof of model superiority. No figures were regenerated during this documentation reconciliation.
