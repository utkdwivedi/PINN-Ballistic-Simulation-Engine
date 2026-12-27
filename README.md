<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/ui/hero-night.svg">
  <img src="assets/ui/hero-day.svg" width="100%" alt="PINN Ballistic Simulation Engine">
</picture>

**A High-Performance Continuum Impact Mechanics Engine & Hard-Constrained Physics-Informed Neural Network (Hard-PINN) Surrogate**

<div align="center">

[![Python 3.10+](assets/ui/python.svg)](https://www.python.org/)
[![PyTorch 2+](assets/ui/torch.svg)](https://pytorch.org/)
[![MIT](assets/ui/license.svg)](LICENSE)
[![CI tests](assets/ui/tests.svg)](https://github.com/utkdwivedi/PINN-Ballistic-Simulation-Engine/actions/workflows/tests.yml)
[![Ruff](assets/ui/ruff.svg)](https://github.com/astral-sh/ruff)
[![Mypy](assets/ui/mypy.svg)](https://mypy-lang.org/)

</div>

<img src="assets/ui/hud.svg" width="100%" alt="Repository counters for test definitions, stars, configured materials and UTC update date">

<sub>SCORE counts test definitions, including parametrized tests once each. COINS counts GitHub stars. WORLD counts configured materials. TIME shows the UTC refresh date.</sub>

## Level select

<table>
<tr>
<td width="50%" align="center"><a href="#overview"><img src="assets/ui/icon-1-1.svg" width="48" alt="Overview icon"><br>1-1 Overview</a></td>
<td width="50%" align="center"><a href="#quick-start"><img src="assets/ui/icon-1-2.svg" width="48" alt="Quick start icon"><br>1-2 Quick start</a></td>
</tr>
<tr>
<td width="50%" align="center"><a href="#usage"><img src="assets/ui/icon-1-3.svg" width="48" alt="Usage icon"><br>1-3 Usage</a></td>
<td width="50%" align="center"><a href="#architecture"><img src="assets/ui/icon-2-1.svg" width="48" alt="Architecture icon"><br>2-1 Architecture</a></td>
</tr>
<tr>
<td width="50%" align="center"><a href="#physics"><img src="assets/ui/icon-2-2.svg" width="48" alt="Physics icon"><br>2-2 Physics</a></td>
<td width="50%" align="center"><a href="#testing"><img src="assets/ui/icon-3-1.svg" width="48" alt="Testing icon"><br>3-1 Testing</a></td>
</tr>
<tr>
<td width="50%" align="center"><a href="#evidence-status"><img src="assets/ui/icon-3-2.svg" width="48" alt="Evidence status icon"><br>3-2 Evidence status</a></td>
<td width="50%" align="center"><a href="#contribute"><img src="assets/ui/icon-4-1.svg" width="48" alt="Contribute icon"><br>4-1 Contribute</a></td>
</tr>
</table>

<img src="assets/ui/divider.svg" width="100%" alt="Brick and ground divider">

<a id="overview"></a>

## ![World 1-1 · Overview](assets/ui/level-1-1.svg)

The **Ballistic Simulation Engine** is a research codebase containing a numerical model and a neural surrogate. Its implementation and historical reports are provided for review. Independent experimental accuracy, generalization and deployment readiness have not been established.

See the [scientific audit status](reports/FINAL_REPORT.md#scientific-audit-status) for the evidence and limitations.

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                                                                                        │
│   7.62 mm Projectile  ──►  [ Ballistic Simulation Engine ]  ──►  Transient Dynamics    │
│   • Velocity: 100 - 1500 m/s      ├─ Numerical ODE (Numba JIT)    • V(x) Velocity      │
│   • Target: 5 - 50 mm Armor       ├─ Hard-PINN Surrogate (Torch)  • σ(x) Flow Stress   │
│   • Obliquity: 0° - 60°           └─ Autograd Residual Loss       • T(x) Temperature   │
│   • 5 Configured Materials                                        • ε(x) Strain        │
│                                                                   • D(x) Shear Damage  │
│                                                                                        │
└────────────────────────────────────────────────────────────────────────────────────────┘
```

<img src="assets/ui/divider.svg" width="100%" alt="Brick and ground divider">

For dataset audit status, experimental validation, calibration scope and the reported FCNN comparison, see the [scientific audit status](reports/FINAL_REPORT.md#scientific-audit-status).

<img src="assets/ui/divider.svg" width="100%" alt="Brick and ground divider">

### ⚡ Performance Snapshot

The historical [latency record](reports/latency_benchmark.json) has unresolved benchmark provenance and terminology inconsistencies. See [benchmark notes](reports/latency_benchmark.md). The figures are not independently verified performance guarantees.

<img src="assets/ui/divider.svg" width="100%" alt="Brick and ground divider">

### 🔬 Key Capabilities

<table>
<tr>
<td width="50%" valign="top">

### ⚙️ Multi-Physics Continuum Mechanics
- **Johnson-Cook Plasticity**: Models strain hardening, high strain-rate sensitivity ($\dot{\epsilon} \sim 10^5\,\text{s}^{-1}$), and thermal softening.
- **Cowper-Symonds Dynamic Effect**: Strain-rate enhancement factor for structural alloy response.
- **Recht-Ipson Shear Plugging**: Mechanics of truncated-cone plug ejection and kinetic energy transfer.
- **Taylor-Quinney Thermal Softening**: Converts plastic work to adiabatic heating with Quinney coefficient $\beta = 0.9$.

</td>
<td width="50%" valign="top">

### 🧠 Hard-Constrained Neural Architecture
- **Exact Boundary Ansatz**: Mathematical guarantees for impact face conditions ($V(0)=V_0$, $T(0)=T_p$, $\epsilon(0)=0$, $D(0)=0$).
- **Bounded Solution Manifold**: Smooth $\text{softplus}$ activations and clamped states eliminate unphysical negative stress or velocity resurgence.
- **ResMLP Backbone**: Pre-activation residual blocks with LayerNorm and GELU for stable, uncoupled autograd gradient propagation.
- **Categorical Latent Embeddings**: Dense 8D latent representation smoothly interpolating across 5 disparate material classes.

</td>
</tr>
<tr>
<td width="50%" valign="top">

### 🚀 Implementation & Compilation
- **Numba `@njit` Kernels**: Fixed spatial discretization ($\Delta x = 0.01\,\text{mm}$) avoiding adaptive-step ODE stiffness.
- **TorchScript Compilation**: Serialization to traced C++ runtime graphs for embedded deployment.
- **Stratified Latin Hypercube Sampling**: Space-filling 5D parameter exploration balancing perforated vs. non-perforated regimes.
- **Vectorized Inference Pipeline**: Implemented; current throughput and deployment readiness are unverified.

</td>
<td width="50%" valign="top">

### 📊 Scientific Auditing & Verification
- **Dual Residual Framework**: Implementations exist; current verification is unestablished.
- **Non-Dimensionalized Balance**: All residual equations normalized to characteristic physical scales ($1\,\text{GPa}$, $500\,\text{kN}$).
- **Golden Regression Suite**: Historical fixtures exist; current CI did not establish a passing result.
- **Full Transparency**: Transparent tracking of literature parameter confidence ratings and known assumptions.

</td>
</tr>
</table>

<img src="assets/ui/divider.svg" width="100%" alt="Brick and ground divider">

<a id="quick-start"></a>

## ![World 1-2 · Quick start](assets/ui/level-1-2.svg)

Run the commands below from the repository root with the environment active. Install the package before running scripts by file path. The wheel contains the `ballistic` library. Scripts, models and sample commands use the checkout. Relative inputs and outputs resolve from the working directory. Quote paths containing spaces.

### Prerequisites
- Python 3.10, 3.11, or 3.12
- Linux, macOS, or Windows

<details open>
<summary><b>📦 Option 1: Standard Installation (Recommended)</b></summary>

```bash
# Clone the repository
git clone https://github.com/utkdwivedi/PINN-Ballistic-Simulation-Engine.git
cd PINN-Ballistic-Simulation-Engine

# Create and activate a clean virtual environment
python -m venv .venv

# Linux / macOS:
source .venv/bin/activate
# Windows PowerShell:
# .\.venv\Scripts\Activate.ps1

# Upgrade package manager and install core package
python -m pip install --upgrade pip
python -m pip install -e .
```
</details>

<details>
<summary><b>🛠️ Option 2: Full Development Setup (Testing, Linting, Type Checking)</b></summary>

```bash
# From the checkout, with the virtual environment active, install development dependencies.
# pip resolves the dependency ranges declared in pyproject.toml.
python -m pip install -e ".[dev]"

# Verify installation with test suite
pytest tests/ -v
```
</details>

<details>
<summary><b>🎨 Option 3: Interactive Demo Suite (Streamlit & Gradio)</b></summary>

```bash
# Install web application dependencies
python -m pip install -e ".[demos]"

# Launch the Streamlit dashboard
streamlit run app/streamlit_app.py

# Or launch the Gradio demo
python app/gradio_demo.py
```
</details>

**Tested environment** on Windows CPU with Python 3.12.10, NumPy 2.5.5, SciPy 1.18.1, pandas 3.1.2, PyArrow 26.0.1, Numba 0.68.1, PyTorch 2.15.0, Matplotlib 3.11.2, pytest 9.2.0 and pytest-cov 7.1.0. These are observed versions. Installation uses the dependency ranges in `pyproject.toml`. Run `python -m pip check` to check consistency.

<img src="assets/ui/divider.svg" width="100%" alt="Brick and ground divider">

<a id="usage"></a>

## ![World 1-3 · Usage](assets/ui/level-1-3.svg)

### 1. Rapid Numerical Simulation (Python API)
Simulate an individual penetration event using the Numba ODE physics kernel with Python:

```python
from ballistic.simulation import simulate_trajectory

result = simulate_trajectory(
    plate_thickness_mm=12.0,      # Target plate thickness [mm]
    material_name="RHA_steel",     # Target material key
    bullet_velocity_ms=850.0,      # Projectile impact velocity [m/s]
    bullet_mass_g=7.9,             # Projectile mass (7.62 mm NATO) [g]
    bullet_diameter_mm=7.62,       # Projectile diameter [mm]
    obliquity_angle_deg=15.0             # Angle of obliquity from normal [deg]
)

print(f"Residual Velocity: {result['V_ms'][-1]:.2f} m/s")
print(f"Peak Plate Temperature: {max(result['T_K']):.1f} K")
```

<img src="assets/ui/divider.svg" width="100%" alt="Brick and ground divider">

### 2. High-Performance PINN Inference CLI
The unified inference script loads the trained neural surrogate to predict transient variables at any arbitrary coordinate through the plate:

```bash
python scripts/viz/infer.py \
    --thickness_mm 12.0 \
    --velocity_ms 850.0 \
    --obliquity_deg 15.0 \
    --material RHA_steel \
    --temperature_K 298.0 \
    --x_mm 6.0
```

The command prints the checkpoint path and predicted velocity, stress, temperature, strain and damage. For a custom model, supply both `--checkpoint "my run/best.pt"` and `--meta "my run/meta.json"`. See the [checkpoint inventory](models/README.md) for compatible architectures and the different CLI and demo defaults.

#### Available CLI Arguments:
| Parameter | Type | Default | Description |
| :--- | :---: | :---: | :--- |
| `--thickness_mm` | `float` | Required | Target plate thickness ($5 - 50\,\text{mm}$) |
| `--velocity_ms` | `float` | Required | Impact velocity ($100 - 1500\,\text{m/s}$) |
| `--obliquity_deg` | `float` | Required | Target obliquity from normal ($0 - 60^\circ$) |
| `--material` | `str` | Required | Material name (Required, `aluminium_7075_T6`, etc.) |
| `--temperature_K` | `float` | `298.0` | Initial target plate temperature ($233 - 373\,\text{K}$) |
| `--x_mm` | `float` | Required | Query penetration depth coordinate |
| `--checkpoint` | `str` | `models/pinn_production_best.pt` | Path to PyTorch model weights |
| `--meta` | `str` | `models/pinn_production_meta.json` | Matching metadata |

<img src="assets/ui/divider.svg" width="100%" alt="Brick and ground divider">

### 3. Full Training Pipeline

Use a disposable checkout for a first run. Generation replaces selected splits in `pinn_data/`. The default physics training prefix `pinn` overlaps tracked weights. Pass a fresh `--save_prefix` to preserve them.

For a small smoke test, run `python -m scripts.data.generate_data --n_samples 200 --seed 42` and then `python scripts/train/train_pinn.py --epochs 1 --batch_size 512 --save_prefix smoke`. The full audit expects at least 1.4 million rows.

**Interrupted generation** — Stop writers and back up the entire `pinn_data/` directory, including `.generation/`. A `PUBLISHED` marker inside that directory means the requested splits were installed. Otherwise compare live splits with `.generation/old/` and restore missing or incomplete original splits from the backup. Preserve side files from the live directories and `.generation/new/`. Verify the recovered data before moving `.generation/` aside and retrying.

<details>
<summary><b>Click to expand full data generation & PINN training workflow</b></summary>

```bash
# 1. Generate 100,000 Latin Hypercube Sampled trajectories (stratified Parquet shards)
python scripts/data/generate_data.py

# 2. Run data audit to verify non-dimensional scales and distributions
python scripts/data/audit_dataset.py

# 3. Train the Hard-Constrained PINN with adaptive weighting and cosine annealing
python scripts/train/train_pinn.py \
    --epochs 10 \
    --batch_size 512 \
    --lr 2e-4 \
    --save_prefix my_run \
    --adaptive_weighting \
    --lbfgs_finetune

# 4. Historical illustrative figure generation (see reports/FIGURES.md)
python scripts/viz/make_figures.py
```
</details>

<img src="assets/ui/divider.svg" width="100%" alt="Brick and ground divider">

### 🌐 Interactive Web Demos

The repository includes two zero-configuration interactive applications for visual trajectory analysis, parameter tuning, and surrogate verification.

<div align="center">

| Streamlit Simulation Dashboard | Gradio Instant Inspector |
| :---: | :---: |
| Launch with: `streamlit run app/streamlit_app.py` | Launch with: `python app/gradio_demo.py` |
| Full trajectory visualization ($V(x)$ through depth) | Side-by-side Numerical vs. PINN overlay |
| Interactive material and velocity sliders | Instant single-shot ballistic limit estimation |

</div>

```bash
# Launch Streamlit interactive workspace
streamlit run app/streamlit_app.py

# Or launch Gradio interface in your browser
python app/gradio_demo.py
```

<img src="assets/ui/divider.svg" width="100%" alt="Brick and ground divider">

<a id="architecture"></a>

## ![World 2-1 · Architecture](assets/ui/level-2-1.svg)

The project is structured into three cooperating layers: a high-rate continuum physics engine, a differentiable neural surrogate pipeline, and an interactive deployment suite.

```mermaid
%%{init: {"theme":"base","themeVariables":{"primaryColor":"#FCBC3C","primaryTextColor":"#101018","primaryBorderColor":"#C84C0C","lineColor":"#5C94FC","secondaryColor":"#00A800","tertiaryColor":"#5C94FC","clusterBkg":"#5C94FC","clusterBorder":"#101018","titleColor":"#101018"}}}%%
flowchart TD
    subgraph DataGen["1. High-Rate Continuum Mechanics Engine"]
        LHS["Latin Hypercube Sampler (5D)\n[h, V0, θ, Material, T0]"] --> ODE["Numba JIT ODE Integration\nFixed dx = 0.01 mm"]
        MAT["Materials Database\n(Johnson-Cook & Cowper-Symonds)"] --> ODE
        ODE --> SHARDS["Parquet Data Shards\n(Normalized Features & Targets)"]
    end

    subgraph Modeling["2. Physics-Informed Neural Network (Hard-PINN)"]
        SHARDS --> LOADER["PyTorch BallisticPINNDataset\n(Batching & Dynamic Un-normalization)"]
        LOADER --> RESMLP["ResMLP Backbone\n(LayerNorm + GELU + ResBlocks)"]
        RESMLP --> ANSATZ["Exact Boundary Ansatz Layer\nAlgebraic Enforcement at x=0"]
        ANSATZ --> PREDS["Predicted Transient Trajectory\n[V(x), σ(x), T(x), ε(x), D(x)]"]
        PREDS --> AUTOGRAD["Autograd Differential Operators\n∂V/∂x, ∂T/∂x, ∂ε/∂x"]
        AUTOGRAD --> LOSS["Composite Loss Function\nL_data + L_JC + L_mom + L_energy + L_strain"]
        LOSS --> OPTIM["Adam Optimizer + Cosine Annealing\nOptional L-BFGS Polish"]
    end

    subgraph Deploy["3. Deployment & Verification"]
        OPTIM --> CLI["Inference CLI\n(models/pinn_production_best.pt)"]
        OPTIM --> WEB["Interactive Apps\n(models/hardpinn.pt)"]
        CLI -->|Latency benchmark export| JIT["TorchScript\n(models/pinn_production_traced.pt)"]
        JIT --> BENCH["Verification tests"]
    end
```

<img src="assets/ui/divider.svg" width="100%" alt="Brick and ground divider">

### 📚 Materials Database

The engine provides configured constitutive and thermal parameters across 5 defense-grade materials, tracked with citation confidence in [`materials_config.json`](materials_config.json):

| Material Identifier | Descriptive Name | Density $\rho$ ($\text{kg/m}^3$) | Melt Temp $T_m$ (K) | Hardness (HRC) | Literature Source | Confidence |
| :--- | :--- | :---: | :---: | :---: | :--- | :---: |
| **`RHA_steel`** | Rolled Homogeneous Armour | `7850` | `1783` | `50.0` | Johnson & Cook (1985), Børvik et al. (2003) | High (recorded, not independently verified) |
| **`aluminium_7075_T6`** | High-Strength Aerospace Alloy | `2810` | `893` | `18.0` | Johnson & Cook (1985), Børvik et al. (2003) | High (recorded, not independently verified) |
| **`copper`** | Projectile Driving Band / Jacket | `8960` | `1356` | `8.0` | Cowper & Symonds (1957) Survey | 🟡 Unverified (Low) |
| **`alumina_Al2O3`** | 99.5% Ceramic Strike Face | `3900` | `2345` | `70.0` | Lundberg et al. (2000), Holmquist (2002) | 🟡 Unverified (Low) |
| **`UHMWPE`** | Dyneema / Spectra Composite | `970` | `420` | `3.0` | Chocron et al. (2008), Russell et al. (2013) | 🟡 Unverified (Low) |

> [!NOTE]
> Citation-confidence labels are historical metadata, not independently verified material properties. The repository includes bounds checks in `tests/test_materials.py`; passing such checks does not establish calibration or physical accuracy.

<img src="assets/ui/divider.svg" width="100%" alt="Brick and ground divider">

<a id="physics"></a>

## ![World 2-2 · Physics](assets/ui/level-2-2.svg)

The surrogate model is conditioned on the fundamental differential equations governing adiabatic high-strain-rate shear localization and projectile deceleration:

### 1. Projectile Deceleration (Momentum Conservation)
$$\rho_{\text{proj}} (1 - D) \frac{dV}{dt} = - \nabla p + \nabla \cdot \boldsymbol{\tau} \implies m_{\text{bullet}} V \frac{dV}{dx} + F_{\text{shear}}(x) = 0$$

Where the shear resistance force $F_{\text{shear}}$ acts across the localized shear plugging band:
$$F_{\text{shear}} = \pi D_{\text{proj}} \cdot \frac{w_{\text{zone}}}{2} \cdot \frac{\sigma_{\text{flow}}}{\sqrt{3}}$$

### 2. Johnson-Cook Viscoplastic Constitutive Law
The dynamic flow stress $\sigma_{\text{flow}}$ accounts for isotropic strain hardening, logarithmic strain-rate sensitivity, and thermal softening:
$$\sigma_{\text{JC}} = \left[ A + B \epsilon^n \right] \left[ 1 + C \ln \left( \frac{\dot{\epsilon}}{\dot{\epsilon}_0} \right) \right] \left[ 1 - \left( \frac{T - T_{\text{room}}}{T_{\text{melt}} - T_{\text{room}}} \right)^m \right]$$

The effective stress considering accumulated shear damage $D \in [0, 1]$ is:
$$\sigma_{\text{eff}} = \sigma_{\text{JC}} \cdot (1 - D)$$

### 3. Adiabatic Temperature Rise (Taylor-Quinney Heating)
Plastic deformation under high strain rates converts mechanical energy directly into thermal energy with negligible heat conduction across the sub-millisecond impact window:
$$\frac{dT}{dx} = \frac{\beta \cdot \sigma_{\text{flow}}}{\rho_{\text{target}} C_p} \frac{d\epsilon}{dx}, \quad \text{with } \beta = 0.90$$

### 4. Hard Boundary Condition Ansatz
Rather than penalizing boundary condition errors with soft loss weights, the **`BallisticHardPINN`** enforces the physics directly within the forward computational graph:

```python
# Exact velocity deceleration: V(0) = V0, V(x) monotonically decreases
V_pred = torch.clamp(v0_target_norm - x_norm * torch.abs(raw_pred[:, 0:1]), min=0.0)

# Non-negative yield strength via smooth softplus
sigma_pred = nn.functional.softplus(raw_pred[:, 1:2])

# Exact ambient temperature: T(0) = T_plate, heats up during penetration
T_pred = torch.clamp(T_plate_target_norm + x_norm * torch.abs(raw_pred[:, 2:3]), min=0.0, max=1.0)

# Exact zero initial strain: eps(0) = 0
strain_pred = x_norm * torch.abs(raw_pred[:, 3:4])

# Exact undamaged target face: D(0) = 0, bounded in [0, 1]
damage_pred = torch.clamp(x_norm * torch.abs(raw_pred[:, 4:5]), min=0.0, max=1.0)
```

<img src="assets/ui/divider.svg" width="100%" alt="Brick and ground divider">

### 📊 Computational Performance & Benchmarks

Refer to the [historical benchmark record](reports/latency_benchmark.json) and [interpretation notes](reports/latency_benchmark.md). Batch throughput and single-query latency are different metrics; the recorded peak field does not describe the maximum batch throughput. Figure 10 and the historical record disagree; the figure is unverified. No current acceptance or deployment claim is made.

<img src="assets/ui/divider.svg" width="100%" alt="Brick and ground divider">

### 🖼️ Publication Figures & Gallery

The checked-in figures are historical illustrations. The generator includes synthetic, hardcoded and fallback inputs; the original generation provenance of individual images is unverified. See [figure evidence classifications](reports/FIGURES.md) for each figure. Do not interpret the gallery as observed prediction accuracy or experimental validation.

<img src="assets/ui/divider.svg" width="100%" alt="Brick and ground divider">

<a id="testing"></a>

## ![World 3-1 · Testing](assets/ui/level-3-1.svg)

The session fixture creates 200 seed-42 trajectories in a temporary directory. Tests do not require a pre-existing `pinn_data/` directory or experimental CSVs.

Run `python -m scripts.eval.validate_against_experiments` for experimental comparison. Without `validation/*.csv` the command exits with code 2. CI runs synthetic harness tests and skips the comparison when no CSVs are present. A completed comparison does not establish accuracy.

```bash
# Run the test suite with the CI coverage threshold
python -m pytest tests/ -v --cov=. --cov-report=xml --cov-report=term-missing --cov-fail-under=80

# Run tests with detailed test names and execution times
python -m pytest tests/ -v --durations=10

# Run static type verification
mypy . --ignore-missing-imports

# Run linter checks
ruff check .
```

### Test Suite Architecture
- **`tests/test_physics.py`**: Verifies Johnson-Cook stress, Cowper-Symonds rate scaling, energy conservation, and $V_{50}$ limit convergence.
- **`tests/test_materials.py`**: Asserts physical bound validity ($A, B, n, C, m, \rho > 0$) and citation metadata completeness.
- **`tests/test_architecture.py`**: Verifies exactness of the Hard-PINN boundary ansatz ($V(0) \equiv V_0$, $T(0) \equiv T_p$, $\epsilon(0) \equiv 0$, $D(0) \equiv 0$).
- **`tests/test_energy_audit.py`**: Audits mechanical energy conservation against plastic work dissipation and Taylor-Quinney thermal conversion.
- **`tests/test_dataloader.py`**: Validates log-transform inversions, normalization boundaries, and batch tensor shaping.
- **`tests/test_traced_model.py`**: Verifies TorchScript JIT parity against standard eager execution graphs.

<img src="assets/ui/divider.svg" width="100%" alt="Brick and ground divider">

### 📁 Repository Layout

```text
Ballistic-Simulation-Engine/
├── .github/
│   ├── workflows/             # Multi-version CI pipelines (Python 3.10, 3.11, 3.12)
│   └── ISSUE_TEMPLATE/        # Standardized bug report and feature request templates
├── app/
│   ├── streamlit_app.py       # Interactive Streamlit multi-parameter simulation laboratory
│   └── gradio_demo.py         # Lightweight Gradio side-by-side trajectory inspector
├── ballistic/                 # Core Python package
│   ├── models/
│   │   ├── architecture.py    # ResMLP backbone & Hard-PINN exact boundary ansatz
│   │   └── __init__.py
│   ├── physics/
│   │   ├── johnson_cook.py    # Johnson-Cook viscoplastic constitutive model
│   │   ├── cowper_symonds.py  # Cowper-Symonds dynamic rate sensitivity formulation
│   │   ├── recht_ipson.py     # Recht-Ipson analytical shear plugging mechanics
│   │   ├── residuals.py       # Dual NumPy/PyTorch PDE loss residual operators
│   │   └── __init__.py
│   ├── dataloader.py          # PyTorch dataset, normalizers, and log10 transforms
│   ├── simulation.py          # High-performance Numba-accelerated ODE solver
│   └── __init__.py
├── docs/                      # Technical documentation & physics references
│   ├── physics_model.md       # Governing equations and continuum mechanics derivation
│   └── known_limitations.md   # Model assumptions, calibration scope, and boundaries
├── reports/                   # Audit reports, evaluation benchmarks, and figure gallery
│   ├── figures/               # 12 historical illustrative plots (PNG/SVG)
│   ├── FIGURES.md             # Complete caption and scientific interpretation guide
│   ├── FINAL_REPORT.md        # Comprehensive multi-factor engineering audit
│   ├── IMPROVEMENT_LOG.md     # Traceable history of bug fixes and performance upgrades
│   └── latency_benchmark.json # Historical benchmark record; provenance unverified
├── scripts/
│   ├── data/                  # Latin hypercube dataset generation and verification
│   ├── eval/                  # Speedup benchmarks, V50 calibration, and validation
│   ├── train/                 # FCNN baseline and PINN training engines
│   └── viz/                   # Publication figure generators and CLI inference tool
├── tests/                     # Automated tests and temporary dataset fixture
├── materials_config.json      # Configured material properties with citation records
├── pyproject.toml             # Standard PEP 517/518 build specification
└── README.md                  # Project landing page & technical documentation
```

<img src="assets/ui/divider.svg" width="100%" alt="Brick and ground divider">

<a id="evidence-status"></a>

## ![World 3-2 · Evidence status](assets/ui/level-3-2.svg)

In the interest of scientific transparency, users should note the following modeling assumptions detailed in [`docs/known_limitations.md`](docs/known_limitations.md):

Each full HP bar marks an open limitation. The bars do not measure accuracy or estimate remaining work.

![Open](assets/ui/hp-1.svg) **1. Uniaxial Kinematic Idealization**

![Open](assets/ui/hp-2.svg) **2. Simplified Geometric Strain Rate**

![Open](assets/ui/hp-3.svg) **3. Calibration limitations**

![Open](assets/ui/hp-4.svg) **4. Applicability limits**

| Item | Current evidence and scope |
| --- | --- |
| 1. Uniaxial Kinematic Idealization | The trajectory formulation models macroscopic axial projectile deceleration with localized 1D shear band plugging. Transverse wave dispersion and complex projectile shattering are not solved via 3D Hydrocode / ALE meshing. |
| 2. Simplified Geometric Strain Rate | The localized shear strain-rate estimate utilizes the kinematic approximation $\dot{\epsilon} = V / (w_{\text{zone}} \sqrt{3})$. |
| 3. Calibration limitations | The [known limitations](docs/known_limitations.md) describe a single-point calibration. Independent experimental validation and transfer remain unverified. |
| 4. Applicability limits | No independently verified operating envelope is established. |

<img src="assets/ui/divider.svg" width="100%" alt="Brick and ground divider">

<a id="contribute"></a>

## ![World 4-1 · Contribute](assets/ui/level-4-1.svg)

Contributions to the Ballistic Simulation Engine are welcome! Please follow these steps:

1. Review the [Contributing Guidelines](CONTRIBUTING.md).
2. Fork the repository and create a feature branch (`git checkout -b feat/amazing-feature`).
3. Ensure all tests pass (`pytest`) and code matches formatting standards (`ruff check .` and `mypy .`).
4. Commit your changes following [Conventional Commits](https://www.conventionalcommits.org/) (`git commit -m 'docs: clarify audit evidence'`).
5. Open a Pull Request with a clear description of changes and test evidence.

<img src="assets/ui/divider.svg" width="100%" alt="Brick and ground divider">

### 📜 Citation & License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

If you find this simulation engine or PINN surrogate useful in your academic or defense research, please consider citing:

```bibtex
@software{dwivedi2026ballistic,
  author       = {Utkarsh Dwivedi}
  title        = {PINN Ballistic Simulation Engine: High-Rate Impact Mechanics & Hard-PINN Surrogate},
  year         = {2026},
  publisher    = {GitHub},
  url          = {https://github.com/utkdwivedi/PINN-Ballistic-Simulation-Engine}
}
```

<img src="assets/ui/divider.svg" width="100%" alt="Brick and ground divider">

<details>
<summary>Social preview</summary>

![Olli jumping across a pit toward a flag beside the project title](assets/ui/social.svg)

</details>

[![GAME OVER · CONTINUE? ⭐ Star the repo](assets/ui/footer.svg)](https://github.com/utkdwivedi/PINN-Ballistic-Simulation-Engine)

<div align="center"><sub>Engineered by Utkarsh Dwivedi · <a href="#level-select">Back to level select</a></sub></div>
