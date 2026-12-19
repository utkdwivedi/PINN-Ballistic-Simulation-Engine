# Checkpoint inventory

Snapshot at `fa86fae`. The Git column identifies the last commit that changed each file. It does not establish the training date, exact training command, dataset revision or seed. Those details are unverified. Metadata is associated by filename prefix only. No matching sidecar is tracked for `hardpinn.pt`, `hardpinn_best.pt` or `pinn_demo.pt`.

## Loading and compatibility

- **HardPINN** means a strict state dictionary match with the default `BallisticHardPINN`. This includes the supervised `fcnn_production` pair. Its metadata, like `pinn_production` and `test_fix`, declares `hard_pinn`.
- **Shared** means both default `BallisticFCNN` and `BallisticPINN` load the tensors strictly. Neither `fcnn_meta.json` nor `pinn_meta.json` specifies an architecture. The training objective cannot be inferred from tensor layout.
- **Legacy** is a four-output state dictionary with a 5 by 4 embedding and four 64-unit hidden layers. Commit `4dd0a3c` includes a writer for `pinn_demo.pt` in `train_pinn_demo.py`, but that source defines five outputs. The exact producing model is unknown.
- **TorchScript** requires `torch.jit.load`. All other weights are state dictionaries. The traced model's tensors match `pinn_production_best.pt` exactly and predictions agreed on two CPU smoke inputs.

| File | Format or compatible model | Git | Bytes | SHA-256 |
| --- | --- | --- | ---: | --- |
| `fcnn_baseline.pt` | Shared | `e652f57` | 1374478 | `fd0c7504034d57624501be62b8dd77da04ed228b6749bc4e3b29734f7dc1a024` |
| `fcnn_best.pt` | Shared | `e652f57` | 1374274 | `191881e0d9c68bea77e8853482b37357d0efce3115b931a43af3f6c1cca2a0d8` |
| `fcnn_final.pt` | Shared | `e652f57` | 1374325 | `d4ae9ca8874fc1598bc72fd558bdc1406a73fa77142b8203216ba0e0a2820deb` |
| `fcnn_meta.json` | JSON | `e652f57` | 1109 | `d60cbc9fb1b913c66af59cda2a2a286cef2e64e06ea404eb41c3be8afc98c4af` |
| `fcnn_production_best.pt` | HardPINN | `e652f57` | 1626733 | `964953e24196c64638e8300702d23eff3c0b98bfdfb626ccc6f7753f771bd515` |
| `fcnn_production_final.pt` | HardPINN | `e652f57` | 1626777 | `a722495f23f6e89fa8141fd9c2c12244d920c34990a9a5debb7387a2bbeb8b50` |
| `fcnn_production_meta.json` | JSON | `e652f57` | 1153 | `481147985b85c56d2033b419f3d7ea3387eeaff63da0fa5870ba010f17c1976f` |
| `hardpinn.pt` | HardPINN | `c7571c5` | 1626425 | `965147866d5558af88c3450950224abbe857d9ee4439f7c11e87f1548d26de72` |
| `hardpinn_best.pt` | HardPINN | `c7571c5` | 1626425 | `e0d57dc35508c3a82bd23bd0ad778529a899f77e3662a16f05f1944f0095cb3e` |
| `pinn_best.pt` | Shared | `e652f57` | 1374274 | `01a8d157fc8ddafb2b11c7abb192b50fe26c4ecf32dbabd72c006a89558e0afb` |
| `pinn_demo.pt` | Legacy | `4dd0a3c` | 58084 | `f414cff81bd6e32a4aa42739bbc2319a9e5a3d04677bcd22a9eaed8efc929547` |
| `pinn_final.pt` | Shared | `e652f57` | 1374325 | `a374c0a7a506f202b55180e4f74592b5bc62ef0e8f3819783ea9e0ce7a64fbd6` |
| `pinn_meta.json` | JSON | `e652f57` | 1107 | `52cc491de59cec19d07fd44688e57046491eef5f96404613e0fcd19408e1686d` |
| `pinn_production_best.pt` | HardPINN | `e652f57` | 1626733 | `5d3d6772f3bdd026e8f6597283550b5ac057dbb42cbd78e984e8df6d9d40582a` |
| `pinn_production_final.pt` | HardPINN | `e652f57` | 1626777 | `bd3587e11ec47a9ecf853f21a1d39ef30cadba8958fdf8b3d3fb1d48632469b8` |
| `pinn_production_meta.json` | JSON | `e652f57` | 1154 | `a9e9c5f24f2ef37f253925e25be5e3847331811d2b4a4e6d23dfad2a8e147af1` |
| `pinn_production_traced.pt` | TorchScript | `a42ee05` | 1667212 | `6bbc7c574b29a50e365eb53eca29345c691fb6a512049cd89ace65c26a5cb30c` |
| `test_fix_best.pt` | HardPINN | `e652f57` | 1626425 | `4907b52ac414aabe916bb310d024af911b6e94c5500aefea7108f61088383d9d` |
| `test_fix_final.pt` | HardPINN | `e652f57` | 1626469 | `02ca209e298fb373a80756a1d1bb6b913cb731a0344ad1a07a76e0a1e5f19bea` |
| `test_fix_meta.json` | JSON | `e652f57` | 1153 | `ed643b2aa7ad7874e61b7836ed2f4bcb92a94d64b6a9535183495371d9f9f869` |

## Consumers and save behavior

- Streamlit, Gradio, experimental validation and GPU validation load `hardpinn.pt`. Its weights differ from both `hardpinn_best.pt` and `pinn_production_best.pt`. Keep their paths distinct.
- `infer.py` and `plot_parity.py` default to `pinn_production_best.pt` and its metadata. The parity fallback uses `fcnn_baseline.pt` and `fcnn_meta.json`.
- `test_extrapolation.py` reads both production best files. `benchmark_latency.py` reads `pinn_production_best.pt` and exports `pinn_production_traced.pt`. `check_energy_scaling.py` references `pinn_best.pt`.
- Trainers save `<prefix>_best.pt` on each validation improvement and `<prefix>_final.pt` at completion. The supervised `fcnn` prefix also saves the final state as `fcnn_baseline.pt`. Optional physics fine-tuning writes `<prefix>_lbfgs.pt` separately. Use a fresh `--save_prefix` to preserve existing files. In particular the physics trainer defaults to prefix `pinn` with architecture `hard_pinn`, unlike the tracked shared layout.

## Candidates for later review

No direct Python reader was identified for `hardpinn_best.pt`, `pinn_demo.pt`, `fcnn_best.pt`, the five final files or the `test_fix` family. Custom paths and external users may still rely on them. Keep all files.

At this snapshot, best and final tensors match exactly for `fcnn`, `pinn`, `fcnn_production` and `test_fix`. The FCNN baseline also matches the FCNN final state. The two `pinn_production` states differ. These observations apply only to the listed hashes.
