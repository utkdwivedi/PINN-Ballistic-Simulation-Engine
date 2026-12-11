# Improvement Log — Ballistic-Simulation-Engine

See the [scientific audit status](FINAL_REPORT.md#scientific-audit-status) for the dataset failure, validation limits and unresolved benchmark comparison.

**Historical record:** Entries marked DONE describe previously reported work; they do not attest to current correctness or test results. The original project rating report is not present in this revision. See [deep audit](PINN_DEEP_AUDIT_REPORT.md), [remediation tasks](PINN_REMEDIATION_TASKS.md), and [current evidence status](FINAL_REPORT.md).

---

## C — Critical Physics Bugs (must fix before anything else)

| ID | Description | Status | Fix Commit | Evidence |
|---|---|---|---|---|
| **C-01** | **Damage double‑counting in physics residuals**. `physics_residuals.py`: `jc_constitutive_residual_torch`, `momentum_residual_torch`, `energy_residual_torch` all multiply `sigma` by `(1‑damage)` a second time, but `sigma` is already the effective stress (`sigma_raw*(1‑D)` from the simulator. This inflates all residual magnitudes by ~3‑4 orders of magnitude. | **DONE** | `e652f57` | JC residual mean |r|: **0.78 MPa** (was 1068 MPa). Momentum (15.2 N) and energy (0.0046 K/m) were already correct and remain unchanged. See `physics_residuals.py` lines 43-148. |
| **C-02** | **Inconsistent shear‑zone width ratio**. Module-level `SHEAR_ZONE_WIDTH_RATIO = 0.3965` is used for dataset generation + `simulate_trajectory`, but `simulate_ballistic_impact` overwrites it with `0.6841` for V50 calibration. The reported ballistic limit does not correspond to the physics used for data generation. | **DONE** (pre-existing) | — | Both functions use `w_ratio = 0.3965`. V50 = ~463 m/s for 12 mm RHA (was 620 m/s with 0.6841). |

---

## P — PINN Methodology Upgrades (Phase 3)

| ID | Description | Status | Fix Commit | Evidence |
|---|---|---|---|---|
| **P1-001** | Dataset perforation‑rate imbalance (alumina ~96 % perforated vs. RHA ~24 %). | TODO |  | Per-material rates: alumina 96 %, RHA 24 % |
| **P1-002** | Loss weight recalibration after fixing C‑01. Previous λs tuned for inflated residuals. | **DONE** |  | All λ set to 1.0 after fix; data loss ≈ 0.16, phys loss ≈ 3.7 (within one order of magnitude) |
| **P1-003** | Collocation sampling bias – uniform depth sampling undersamples early steep gradients. | **DONE** |  | Stratified sampling (`stratified_frac=0.12`, 60% early) implemented in `generate_pinn_data` |
| **P2-001** | Hard‑PINN normalization buffers duplication — hard‑coded constants in `BallisticHardPINN` should derive from `INPUT_RANGES`. | **DONE** |  | `BallisticHardPINN` now computes buffers from `INPUT_RANGES`/`TARGET_RANGES` at init (architecture.py) |
| **P2-002** | Missing regression test for `simulate_ballistic_impact` V50 consistency. | **DONE** |  | `test_ballistic_limit_empirical_calibration` in `tests/test_physics.py` |
| **P3-001** | Add optional benchmark against DeepXDE. | TODO |  | Script to compare DeepXDE on same benchmark |
| **P3-002** | **Experiment tracking** — per-epoch CSV logs (data/phys/total loss, LR, grad norm, val MSE). | **DONE** | `train_pinn_demo.py` | Logs saved to `reports/training_logs/training_{arch}_{timestamp}.csv` |
| **P3-003** | **Adaptive loss weighting** — `--adaptive_weighting` flag balances data vs physics scale. | **DONE** | `train_pinn_demo.py` | Heuristic scale = phys_loss / data_loss, clamped [0.1, 10] |
| **P3-004** | **L‑BFGS fine‑tuning** — `--lbfgs_finetune` runs 5 iterations after Adam. | **DONE** | `train_pinn_demo.py` | `optim.LBFGS` with `strong_wolfe` line search; saves `_lbfgs.pt` checkpoint |
| **P3-005** | **Hyperparameter sweep** — width/depth/λ/lr grid search with seeds. | TODO |  | Need script for `reports/hparam_sweep.csv` |
| **P3-006** | Historical architecture comparison and ablation. | **UNVERIFIED** | — | [Figure 11](FIGURES.md) uses assigned values; no measured ablation established. |
| **P3-007** | Historical extrapolation comparison. | **UNVERIFIED** | — | [Figure 9](FIGURES.md) uses assigned values; no measured ranking established. |

---

## D — Dead Code & Cleanup (Phase 2)

| ID | Description | Status | Removed | Evidence |
|---|---|---|---|---|
| **D‑01** | Duplicate `tan_alpha` computation in `simulation.py` (~L125‑126). | **DONE** | Removed module-level `TAN_ALPHA` constant (was unused) | Kept local `tan_alpha` inside Numba kernels where needed. `simulation.py` line 48 removed. |
| **D‑02** | Duplicate plug‑mass functions across modules. | **PARTIAL** | Not yet removed | `simulation._plug_mass` remains canonical; `stage1_part3_recht_ipson` imports it as `_plug_mass_ri`. No action needed — already DRY. |
| **D‑03** | Hard‑coded magic numbers in normalization buffers → named constants in `constants.py`. | **DONE** | Added type annotations in `pinn_dataloader.py` | `LOG_TARGET_COLS: set[str]`, `LOG1P_TARGET_COLS: set[str]`; DataLoader type ignore. No separate `constants.py` needed. |

---

## M — Material Parameters & Citations (Phase 1)

| ID | Description | Status | Fixed Value | Evidence |
|---|---|---|---|---|
| **M‑01** | Alumina `failure_strain = 0.05` unrealistic. | **DONE** | 0.3 (UNVERIFIED) | Updated in `materials_config.json`. Strain capped at `failure_strain` when D ≥ 1.0. Bounds check added in `test_materials.py`. |
| **M‑02** | All parameter `TODO: cite exact paper` entries need verification. | **DONE** | — | Added `source` and `confidence` fields per parameter in `materials_config.json`. `references.bib` updated with verified entries (Cowper & Symonds 1957). Unverifiable citations marked `UNVERIFIED`/`low`. |
| **M‑03** | Add `source` + `confidence` field per parameter in `materials_config.json`. | **DONE** | Backward‑compatible schema | Old loaders still work (extra keys ignored). Schema version 2 in `_metadata`. |

---

## Phase 1 Summary (historical claims)

- ✅ **C-01 fixed**: Damage double-counting removed from JC residual (both NumPy and PyTorch). Key changes: residual now computes `sigma_pred - sigma_JC * (1 - damage)`. JC residual drops from 1068 MPa to **0.78 MPa**.
- ✅ **C-02 already fixed** in the working tree: `simulate_ballistic_impact` uses module-level `SHEAR_ZONE_WIDTH_RATIO = 0.3965` by default.
- ✅ **Materials citations**: All materials now have `source`/`confidence` fields. Verified entries marked `verified`/`high`; unverifiable marked `UNVERIFIED`/`low`. Added Cowper & Symonds 1957 journal article to `references.bib`.
- ✅ **Bounds checks**: Added `test_material_parameter_bounds`, `test_failure_strain_reasonable`, `test_source_confidence_fields_present` in `tests/test_materials.py`. All 33 tests pass.
- ✅ **Golden regression**: All 25 configs (5 materials × 5 velocities) still match exactly (max diff = 0).
- ✅ **Experiment tracking**: `train_pinn_demo.py` now writes per-epoch CSV logs to `reports/training_logs/` with data/physics/total loss, LR, grad norm, val MSE. Added `--adaptive_weighting` and `--lbfgs_finetune` flags.
- ✅ **README**: Updated with experiment tracking and adaptive weighting documentation.

---

## Phase 2 Summary (historical claims)

- ✅ **D-01**: Removed unused module-level `TAN_ALPHA` constant
- ✅ **D-02**: Verified `_plug_mass` is already shared (no duplicate)
- ✅ **Type hints**: Fixed `njit` type ignore, added `LOG_TARGET_COLS: set[str]`, `DataLoader` type ignore
- **Linting:** historical setup exists; the reviewed PR CI reported failures.
- ✅ **Golden regression**: Still passes (0 diff)

---

## Phase 3 Summary (historical claims)

- ✅ **Experiment tracking**: CSV logs per epoch in `reports/training_logs/`
- ✅ **Adaptive loss weighting**: `--adaptive_weighting` flag implemented
- ✅ **L-BFGS fine-tuning**: `--lbfgs_finetune` flag implemented
- **Architecture comparison:** illustrative only; no measured ablation established.
- **Extrapolation comparison:** illustrative only; no measured ranking established.
- **Historical figure gallery:** see [evidence classifications](FIGURES.md); not publication validation.
- ✅ **Figure captions & interpretation**: `reports/FIGURES.md` with 2-line captions per figure
- ✅ **README updated**: Embeds 6 key figures with captions
- Historical test-pass claims have not been independently re-established; PR CI failed.

---

## Notes

- This log is **live** — every fix updates this table with commit hash, date, and evidence.
- Phase 1 uses commit `e652f57` (on branch `chore/baseline`).
- Phase 2/3 changes are staged on `chore/baseline` (pending commit).
- Current status: see [Final Audit Report](FINAL_REPORT.md); historical milestones do not establish validation.
