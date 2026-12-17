"""
Regression tests for training scripts and inference pipeline.
Checks supervised learning, normalization and inference bounds on temporary data.
"""

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, Subset

from ballistic.dataloader import BallisticPINNDataset


@pytest.fixture
def mini_dataset(generated_data):
    """Keep CPU initialization and shuffling independent of test order."""
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(0)
        yield BallisticPINNDataset(generated_data / "val", normalize=True)


def test_model_forward_no_nan(mini_dataset):
    from scripts.train.train_fcnn import BallisticFCNN
    model = BallisticFCNN()
    loader = DataLoader(
        Subset(mini_dataset, range(min(64, len(mini_dataset)))),
        batch_size=64
    )
    x, y = next(iter(loader))
    with torch.no_grad():
        out = model(x)
    assert not torch.isnan(out).any(), "Model output contains NaN"
    assert out.shape == (x.shape[0], 5), f"Expected [N, 5], got {out.shape}"


@torch.no_grad()
def _subset_mse(model, loader, criterion):
    """Measure the entire training subset in the same order every epoch."""
    model.eval()
    evaluation = DataLoader(loader.dataset, batch_size=loader.batch_size, shuffle=False)
    total = sum(criterion(model(x), y).item() * len(x) for x, y in evaluation)
    return total / len(loader.dataset)


def test_supervised_loss_decreases(mini_dataset):
    """Verify that 3 epochs of training reduces loss."""
    torch.manual_seed(0)
    from torch import optim

    from scripts.train.train_fcnn import BallisticFCNN

    model = BallisticFCNN()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    criterion = torch.nn.MSELoss()
    loader = DataLoader(
        Subset(mini_dataset, range(min(256, len(mini_dataset)))),
        batch_size=64, shuffle=True
    )
    losses = []
    for _ in range(3):
        model.train()
        for x, y in loader:
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
        losses.append(_subset_mse(model, loader, criterion))

    assert losses[-1] < losses[0], (
        f"Loss did not decrease: {losses[0]:.4f} -> {losses[-1]:.4f}"
    )


def test_normalization_roundtrip(mini_dataset):
    """Verify denormalize(normalize(x)) ~ x for all target columns."""
    raw_targets = mini_dataset.raw_targets[:100]
    norm_targets = mini_dataset.targets[:100]
    denorm = mini_dataset.denormalize_targets(norm_targets)
    assert np.allclose(raw_targets, denorm, rtol=0.01, atol=1.0), (
        "Normalization roundtrip failed"
    )


def test_inference_physical_bounds():
    """Verify that denormalize_output in infer.py strictly respects physical limits."""
    from scripts.viz.infer import denormalize_output
    # Test boundary outputs including slightly out-of-range raw predictions
    test_norm = np.array([-0.05, -0.1, 1.2, -0.02, 1.5], dtype=np.float32)
    res = denormalize_output(test_norm)

    assert res["V_ms"] >= 0.0, f"Expected non-negative velocity, got {res['V_ms']}"
    assert res["sigma_MPa"] >= 0.0, f"Expected non-negative flow stress, got {res['sigma_MPa']}"
    assert res["T_K"] >= 200.0, f"Expected T >= 200 K, got {res['T_K']}"
    assert res["strain"] >= 0.0, f"Expected non-negative strain, got {res['strain']}"
    assert 0.0 <= res["damage"] <= 1.0, f"Expected damage in [0, 1], got {res['damage']}"


def test_batchnorm_physics_loss_uses_own_row_derivatives():
    """Perturb one coordinate at a time, keeping the other batch members fixed."""
    from scripts.train import train_pinn as train

    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(0)
        model = train.BallisticPINN(hidden_dim=8, n_layers=1).double().train()
        batch = torch.rand(4, 6, dtype=torch.float64)
    batch[:, 3] = 0
    materials = {
        "A": train.MAT_A, "B": train.MAT_B, "n": train.MAT_N, "C": train.MAT_C_JC,
        "m": train.MAT_M, "T_melt": train.MAT_TMELT, "rho": train.MAT_RHO, "Cp": train.MAT_CP,
    }
    x = batch[:, 5:].clone().requires_grad_()
    preds = model(torch.cat([batch[:, :5], x], dim=1))
    loss, components = train.compute_physics_loss(preds, x, batch, materials, "cpu", model=model)

    with torch.no_grad():
        slopes = torch.empty_like(preds)
        for i in range(len(batch)):
            delta = torch.zeros_like(batch)
            delta[i, 5] = 1e-6
            slopes[i] = (model(batch + delta)[i] - model(batch - delta)[i]) / 2e-6

    # Independent rows with the same values and finite-difference slopes.
    local = preds.detach() + slopes * (x - x.detach())
    _, expected = train.compute_physics_loss(local, x, batch, materials, "cpu")
    assert components == pytest.approx(expected, rel=1e-6, abs=1e-10)
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_batchnorm_chunked_gradients_match_individual_rows():
    """Check the mixed parameter derivatives, including a short final chunk."""
    from scripts.train import train_pinn as train

    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(3)
        model = train.BallisticPINN(hidden_dim=8, n_layers=2).double().train()
        batch = torch.rand(35, 6, dtype=torch.float64)
    batch[:, 3] = 0
    materials = {
        "A": train.MAT_A, "B": train.MAT_B, "n": train.MAT_N, "C": train.MAT_C_JC,
        "m": train.MAT_M, "T_melt": train.MAT_TMELT, "rho": train.MAT_RHO, "Cp": train.MAT_CP,
    }
    x = batch[:, 5:].clone().requires_grad_()
    preds = model(torch.cat([batch[:, :5], x], dim=1))
    buffers = {name: value.clone() for name, value in model.named_buffers()}

    # Give each output an independent coordinate with its exact diagonal slope.
    slopes = torch.stack([
        torch.stack([torch.autograd.grad(row[j], x, create_graph=True)[0][i, 0]
                     for j in (0, 2, 3)])
        for i, row in enumerate(preds)
    ])
    coord = x.detach().requires_grad_()
    local = preds.clone()
    local[:, [0, 2, 3]] += slopes * (coord - coord.detach())
    reference, _ = train.compute_physics_loss(local, coord, batch, materials, "cpu")
    expected = torch.autograd.grad(reference, tuple(model.parameters()), retain_graph=True)
    loss, _ = train.compute_physics_loss(preds, x, batch, materials, "cpu", model=model)
    actual = torch.autograd.grad(loss, tuple(model.parameters()))
    torch.testing.assert_close(loss, reference, rtol=1e-10, atol=1e-12)
    torch.testing.assert_close(actual, expected, rtol=1e-9, atol=1e-10)
    torch.testing.assert_close(dict(model.named_buffers()), buffers, rtol=0, atol=0)


def test_physics_loss_scaling_matches_analytic_profile():
    """Check each dimensionless MSE against NumPy with known spatial slopes."""
    from ballistic.physics import residuals
    from scripts.train import train_pinn as train

    materials = {
        "A": train.MAT_A, "B": train.MAT_B, "n": train.MAT_N, "C": train.MAT_C_JC,
        "m": train.MAT_M, "T_melt": train.MAT_TMELT, "rho": train.MAT_RHO, "Cp": train.MAT_CP,
    }
    batch = torch.zeros(2, 6, dtype=torch.float64)
    batch[:, 0] = 0.5
    batch[:, 5] = torch.tensor([0.05, 0.2], dtype=batch.dtype)
    x = batch[:, 5:].clone().requires_grad_()
    preds = torch.cat([
        0.3 - 0.2 * x, 0.1 + x, 0.15 + 0.4 * x, torch.log1p(0.1 + 2 * x) / 6, 0.2 * x,
    ], dim=1)
    loss, components = train.compute_physics_loss(preds, x, batch, materials, "cpu")

    # One normalized coordinate unit is 0.1 m. The physical slopes are
    # dV/dx = -6000, dT/dx = 9200 and d(strain)/dx = 20 per metre.
    q = batch[:, 5].numpy()
    velocity, stress, temperature = 900 - 600 * q, 300 + 3000 * q, 545 + 920 * q
    strain, damage = 0.1 + 2 * q, 0.2 * q
    props = {key: float(value[0]) for key, value in materials.items()}
    rate = velocity / (0.3965 * 0.00762 * np.sqrt(3))
    strain_slope = np.full_like(q, 20)
    raw = {
        "jc": residuals.jc_constitutive_residual_np(
            stress, strain, rate, temperature, damage, props["A"], props["B"],
            props["n"], props["C"], props["m"], props["T_melt"]),
        "momentum": residuals.momentum_residual_np(
            q / 10, velocity, np.full_like(q, -6000), stress, damage, 0.00762, 0.02505, 0.0079),
        "strain": residuals.strain_residual_np(strain_slope, 0.00762),
        "energy": residuals.energy_residual_np(
            np.full_like(q, 9200), stress, damage, strain_slope, props["rho"], props["Cp"]),
    }
    scales = {"jc": 1000, "momentum": 500000, "strain": 2500, "energy": 1000000}
    expected = {key: np.mean((value / scales[key]) ** 2) for key, value in raw.items()}
    assert components == pytest.approx(expected, rel=1e-6)
    assert loss.item() == pytest.approx(sum(expected.values()), rel=1e-6)
    assert loss.item() < 100.0


def test_compute_physics_loss_well_conditioned(mini_dataset):
    """Stress-test forward and backward finiteness on the original high-loss batch."""
    from scripts.train.train_pinn import (
        MAT_A,
        MAT_B,
        MAT_C_JC,
        MAT_CP,
        MAT_M,
        MAT_N,
        MAT_RHO,
        MAT_TMELT,
        BallisticPINN,
        compute_physics_loss,
    )
    device = "cpu"
    # Scaling residuals does not bound an untrained model's spatial derivatives.
    torch.manual_seed(3)
    model = BallisticPINN()
    loader = DataLoader(Subset(mini_dataset, range(min(32, len(mini_dataset)))), batch_size=32)
    bx, _ = next(iter(loader))

    mat_tensors = {
        "A": MAT_A.to(device), "B": MAT_B.to(device), "n": MAT_N.to(device),
        "C": MAT_C_JC.to(device), "m": MAT_M.to(device), "T_melt": MAT_TMELT.to(device),
        "rho": MAT_RHO.to(device), "Cp": MAT_CP.to(device),
    }

    x_mm = bx[:, 5:6].clone().detach().requires_grad_(True)
    bx_grad = torch.cat([bx[:, :5], x_mm], dim=1)
    preds = model(bx_grad)

    loss_phys, loss_components = compute_physics_loss(preds, x_mm, bx, mat_tensors, device, model=model)
    assert torch.isfinite(loss_phys), loss_phys
    for name, value in loss_components.items():
        assert np.isfinite(value), (name, value)
    assert loss_phys.item() == pytest.approx(sum(loss_components.values()), rel=1e-6)
    loss_phys.backward()
    for name, parameter in model.named_parameters():
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all(), name


def test_hard_pinn_supervised_loss_decreases(mini_dataset):
    """Verify that BallisticHardPINN loss decreases over 3 epochs."""
    from torch import optim

    from ballistic.models.architecture import BallisticHardPINN

    model = BallisticHardPINN()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    criterion = torch.nn.MSELoss()
    loader = DataLoader(
        Subset(mini_dataset, range(min(256, len(mini_dataset)))),
        batch_size=64, shuffle=True
    )
    losses = []
    for _ in range(3):
        model.train()
        for x, y in loader:
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
        losses.append(_subset_mse(model, loader, criterion))

    assert losses[-1] < losses[0], f"HardPINN loss did not decrease: {losses[0]:.4f} -> {losses[-1]:.4f}"


def test_hard_pinn_physics_loss_well_conditioned(mini_dataset):
    """Verify BallisticHardPINN physics loss computation is stable and non-divergent."""
    from ballistic.models.architecture import BallisticHardPINN
    from scripts.train.train_pinn import (
        MAT_A,
        MAT_B,
        MAT_C_JC,
        MAT_CP,
        MAT_M,
        MAT_N,
        MAT_RHO,
        MAT_TMELT,
        compute_physics_loss,
    )
    device = "cpu"
    model = BallisticHardPINN()
    loader = DataLoader(Subset(mini_dataset, range(min(32, len(mini_dataset)))), batch_size=32)
    bx, by = next(iter(loader))

    mat_tensors = {
        "A": MAT_A.to(device), "B": MAT_B.to(device), "n": MAT_N.to(device),
        "C": MAT_C_JC.to(device), "m": MAT_M.to(device), "T_melt": MAT_TMELT.to(device),
        "rho": MAT_RHO.to(device), "Cp": MAT_CP.to(device),
    }

    x_mm = bx[:, 5:6].clone().detach().requires_grad_(True)
    bx_grad = torch.cat([bx[:, :5], x_mm], dim=1)
    preds = model(bx_grad)

    loss_phys, loss_components = compute_physics_loss(preds, x_mm, bx, mat_tensors, device)
    assert not torch.isnan(loss_phys), "Physics loss returned NaN"
    assert not torch.isinf(loss_phys), "Physics loss returned Inf"
    assert loss_phys.item() < 10.0, f"Physics loss is ill-conditioned: {loss_phys.item()}"
    # Sanity-check components
    assert all(not torch.isnan(torch.tensor(v)) for v in loss_components.values())
    assert all(not torch.isinf(torch.tensor(v)) for v in loss_components.values())


def test_hard_pinn_multi_seed_diagnostics(mini_dataset, record_testsuite_property):
    """Report initialization sensitivity on fixed rows. Run with pytest -s for details."""
    from scripts.train import train_pinn as train

    batch, _ = mini_dataset[:32]
    materials = {
        "A": train.MAT_A, "B": train.MAT_B, "n": train.MAT_N, "C": train.MAT_C_JC,
        "m": train.MAT_M, "T_melt": train.MAT_TMELT, "rho": train.MAT_RHO, "Cp": train.MAT_CP,
    }
    losses = []
    for seed in range(20):
        torch.default_generator.manual_seed(seed)
        model = train.BallisticHardPINN()
        x = batch[:, 5:].clone().requires_grad_()
        preds = model(torch.cat([batch[:, :5], x], dim=1))
        assert torch.isfinite(preds).all(), f"seed={seed}: nonfinite predictions"
        loss, components = train.compute_physics_loss(preds, x, batch, materials, "cpu", model=model)
        assert torch.isfinite(loss), f"seed={seed}: loss={loss.item()}"
        for name, value in components.items():
            assert np.isfinite(value), f"seed={seed}: {name}={value}"
        loss.backward()
        for name, param in model.named_parameters():
            assert param.grad is not None and torch.isfinite(param.grad).all(), f"seed={seed}: {name}"

        losses.append(loss.item())
        details = f"loss={loss.item()} components={components}"
        record_testsuite_property(f"hard_pinn_seed_{seed}", details)
        print(f"seed={seed} {details}")

    # The existing < 10 assertion covers a specific initialization, not every random draw.
    high = [seed for seed, value in enumerate(losses) if value >= 10.0]
    summary = (f"min={min(losses)} median={np.median(losses)} max={max(losses)} "
               f"seeds with loss >= 10: {high}")
    record_testsuite_property("hard_pinn_seed_summary", summary)
    print(summary)

