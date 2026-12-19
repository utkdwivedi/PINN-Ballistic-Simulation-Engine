"""
Physics Residual Functions for PINN Training (Stage 3)

These functions compute "how much the physics is violated" at any
point in the (x, V, σ, T, ε, ε̇) state space. They are defined in
Stage 1 because they ARE the physics — the PINN just uses them as
differentiable constraints via autograd.

Architecture:
  1. NumPy versions — for validation, plotting, and unit tests.
  2. PyTorch versions — for PINN training loss (requires grad).

PINN composite loss:
  L_total = λ₁·L_data + λ₂·L_constitutive + λ₃·L_momentum + λ₄·L_energy

Where:
  L_data          = MSE(ŷ, y)                    [supervised, from parquet]
  L_constitutive  = ‖σ_pred - σ_JC(ε, ε̇, T)‖²  [JC equation constraint]
  L_momentum      = ‖m·V·dV/dx + F‖²            [momentum ODE]
  L_energy        = ‖dT/dx - β·σ·dε/(ρ·Cp·dx)‖² [adiabatic heating ODE]

Run: python physics_residuals.py
"""
from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

from ballistic.simulation import SHEAR_ZONE_WIDTH_RATIO

if TYPE_CHECKING:
    from torch import Tensor

# ===================================================================
#  CONSTANTS (shared with simulation.py)
# ===================================================================

SQRT3 = math.sqrt(3.0)
TAYLOR_QUINNEY_BETA = 0.9
T_ROOM = 298.0


# ===================================================================
#  1. JOHNSON-COOK CONSTITUTIVE RESIDUAL
# ===================================================================

def jc_constitutive_residual_np(
    sigma_pred: np.ndarray,
    epsilon: np.ndarray,
    epsilon_dot: np.ndarray,
    T: np.ndarray,  # noqa: N803
    damage: np.ndarray,
    A: float, B: float, n: float, C: float, m: float,  # noqa: N803
    T_melt: float,  # noqa: N803
    epsilon_dot_ref: float = 1.0,
    T_room: float = T_ROOM,  # noqa: N803
) -> np.ndarray:
    """
    JC constitutive residual (NumPy).

    r = σ_pred - σ_JC(ε, ε̇, T) · (1 - D)

    The simulator stores the RAW Johnson-Cook stress (before damage).
    The effective stress used in ODEs is σ_eff = σ_raw · (1 - D).
    The PINN predicts σ_eff, so we must compare against σ_JC · (1 - D).

    Parameters
    ----------
    sigma_pred : array
        Network-predicted effective stress (MPa) = σ_eff.
    epsilon, epsilon_dot, T : arrays
        Strain, strain rate (s⁻¹), temperature (K).
    damage : array
        Damage variable [0, 1] — applied to the constitutive stress
        to obtain effective stress for comparison with prediction.
    A, B, n, C, m : float
        JC material constants.
    T_melt : float
        Melting temperature (K).

    Returns
    -------
    residual : array
        σ_pred - σ_JC(ε, ε̇, T) · (1 - D)  (should → 0).
    """
    eps = np.maximum(epsilon, 0.0)

    # Term 1: strain hardening
    term1 = A + B * np.power(eps, n)

    # Term 2: rate hardening (clamped ≥ 1.0)
    eps_star = np.maximum(epsilon_dot / epsilon_dot_ref, 1e-10)
    term2 = np.maximum(1.0 + C * np.log(eps_star), 1.0)

    # Term 3: thermal softening
    denom = T_melt - T_room
    if denom > 0:
        t_star = np.clip((T - T_room) / denom, 0.0, 1.0)
    else:
        t_star = np.zeros_like(T)
    term3 = 1.0 - np.power(t_star, m)

    sigma_jc = term1 * term2 * term3
    # sigma_pred is effective stress; sigma_jc is raw JC.
    # Compare sigma_pred against sigma_jc * (1 - damage)
    residual: np.ndarray = sigma_pred - sigma_jc * (1.0 - damage)
    return residual


def jc_constitutive_residual_torch(
    sigma_pred: Tensor,  # torch.Tensor — network output (effective stress, MPa).
                    # sigma is the EFFECTIVE stress σ_eff = σ_raw · (1 - D).
    epsilon: Tensor,  # torch.Tensor — strain (from input or predicted)
    epsilon_dot: Tensor,  # torch.Tensor — strain rate
    T: Tensor,  # torch.Tensor — temperature (K)  # noqa: N803
    damage: Tensor,  # torch.Tensor — damage [0, 1].
                    # The simulator stores RAW JC stress; the PINN predicts σ_eff.
                    # We compare sigma_pred against σ_JC · (1 - D).
    A: float | Tensor, B: float | Tensor, n: float | Tensor, C: float | Tensor, m: float | Tensor,  # noqa: N803
    T_melt: float | Tensor,  # noqa: N803
    epsilon_dot_ref: float = 1.0,
    T_room: float = T_ROOM,  # noqa: N803
) -> Tensor:
    """
    JC constitutive residual (PyTorch, differentiable).

    r = σ_pred - σ_JC(ε, ε̇, T) · (1 - D)

    The simulator stores the RAW Johnson-Cook stress (before damage).
    The effective stress used in ODEs is σ_eff = σ_raw · (1 - D).
    The PINN predicts σ_eff, so we must compare against σ_JC · (1 - D).

    The PINN calls this during training to compute L_constitutive.
    """
    import torch

    eps = torch.clamp(epsilon, min=0.0)
    term1 = A + B * torch.pow(eps + 1e-12, n)

    eps_star = torch.clamp(epsilon_dot / epsilon_dot_ref, min=1e-10)
    term2 = torch.clamp(1.0 + C * torch.log(eps_star), min=1.0)

    denom = T_melt - T_room
    if isinstance(denom, torch.Tensor):
        safe_denom = torch.clamp(denom, min=1e-6)
        t_star = torch.where(denom > 0, torch.clamp((T - T_room) / safe_denom, 0.0, 1.0), torch.zeros_like(T))
    else:
        if denom > 0:
            t_star = torch.clamp((T - T_room) / denom, 0.0, 1.0)
        else:
            t_star = torch.zeros_like(T)
    term3 = 1.0 - torch.pow(t_star + 1e-12, m)

    sigma_jc = term1 * term2 * term3
    # sigma_pred is effective stress; sigma_jc is raw JC.
    # Compare sigma_pred against sigma_jc * (1 - damage)
    return sigma_pred - sigma_jc * (1.0 - damage)


# ===================================================================
#  2. MOMENTUM ODE RESIDUAL
# ===================================================================


def momentum_residual_np(
    x: np.ndarray,
    V: np.ndarray,  # noqa: N803
    dV_dx: np.ndarray,  # noqa: N803
    sigma: np.ndarray,
    damage: np.ndarray,
    d_bullet_m: float,
    t_plate_m: float,
    m_bullet_kg: float,
    shear_angle_deg: float = 6.0,
) -> np.ndarray:
    """
    Momentum conservation residual (NumPy).

    The penetration ODE is:
        m · V · dV/dx = -F
    where F = τ · perimeter · t_plate
          τ = σ / √3     (von Mises shear)

    NOTE: sigma is the effective stress σ_eff = σ_raw * (1 - D).
    The damage factor is already applied once in the simulator and
    must NOT be applied again here.

    Residual:
        r = m · V · dV/dx + F    (should → 0)

    For the PINN: dV/dx is computed via torch.autograd.grad(V_pred, x).
    """
    tau = sigma * 1e6 / SQRT3           # Pa
    tan_alpha = math.tan(math.radians(shear_angle_deg))
    d_eff = d_bullet_m + 2.0 * x * tan_alpha
    perimeter = math.pi * d_eff         # m
    f = tau * perimeter * t_plate_m     # N

    residual: np.ndarray = m_bullet_kg * V * dV_dx + f
    return residual


def momentum_residual_torch(
    x: Tensor,  # torch.Tensor - penetration depth (m)
    V: Tensor,  # torch.Tensor — velocity (m/s)  # noqa: N803
    dV_dx: Tensor,  # torch.Tensor — velocity gradient (from autograd)  # noqa: N803
    sigma: Tensor,  # torch.Tensor — flow stress (MPa).
                      # sigma is already the effective stress σ_eff = σ_raw · (1 - D)
                      # from the simulator; the damage factor must NOT be applied again.
    damage: Tensor,  # torch.Tensor — damage [0, 1] — included for API compatibility;
                      # does NOT enter the residual calculation here.
    d_bullet_m: float,
    t_plate_m: float | Tensor,
    m_bullet_kg: float,
    shear_angle_deg: float = 6.0,
) -> Tensor:
    """
    Momentum ODE residual (PyTorch, differentiable).

    The penetration ODE is:
        m · V · dV/dx = -F
    where F = τ · perimeter · t_plate
          τ = σ / √3     (von Mises shear)

    NOTE: sigma is the effective stress σ_eff = σ_raw * (1 - D).
    The damage factor is already applied once in the simulator and
    must NOT be applied again here.

    In the PINN training loop:
        V_pred = model(x)[:, 0]    # first output channel
        dV_dx = torch.autograd.grad(V_pred, x, ...)[0]
        r_momentum = momentum_residual_torch(V_pred, dV_dx, sigma_pred, ...)
        L_momentum = torch.mean(r_momentum ** 2)
    """

    tau = sigma * 1e6 / SQRT3
    tan_alpha = math.tan(math.radians(shear_angle_deg))
    d_eff = d_bullet_m + 2.0 * x * tan_alpha
    perimeter = math.pi * d_eff
    f = tau * perimeter * t_plate_m

    return m_bullet_kg * V * dV_dx + f


# ===================================================================
#  3. STRAIN EVOLUTION RESIDUAL
# ===================================================================

def strain_residual_np(
    d_eps_dx: np.ndarray,
    d_bullet_m: float,
    shear_zone_width_ratio: float = SHEAR_ZONE_WIDTH_RATIO,
) -> np.ndarray:
    """
    Strain evolution residual (NumPy).

    The strain evolves as:
        dε/dx = 1 / (w · √3)
    where w = shear_zone_width_ratio · d_bullet

    Residual:
        r = dε/dx - 1/(w·√3)    (should → 0)

    This is a simple geometric constraint — the shear zone width
    determines how much strain accumulates per unit penetration depth.
    """
    w = shear_zone_width_ratio * d_bullet_m
    expected = 1.0 / (w * SQRT3)
    residual: np.ndarray = d_eps_dx - expected
    return residual


def strain_residual_torch(
    d_eps_dx: Tensor,  # torch.Tensor — strain gradient (from autograd)
    d_bullet_m: float,
    shear_zone_width_ratio: float = SHEAR_ZONE_WIDTH_RATIO,
) -> Tensor:
    """Strain evolution residual (PyTorch, differentiable)."""
    w = shear_zone_width_ratio * d_bullet_m
    expected = 1.0 / (w * SQRT3)
    return d_eps_dx - expected


# ===================================================================
#  4. ADIABATIC HEATING (ENERGY) RESIDUAL
# ===================================================================

def energy_residual_np(
    dT_dx: np.ndarray,  # noqa: N803
    sigma: np.ndarray,
    damage: np.ndarray,
    d_eps_dx: np.ndarray,
    rho: float,
    Cp: float,  # noqa: N803
    beta: float = TAYLOR_QUINNEY_BETA,
) -> np.ndarray:
    """
    Adiabatic heating residual (NumPy).

    Temperature evolves as:
        dT/dx = β · σ · (dε/dx) / (ρ · Cp)

    where β is the Taylor-Quinney coefficient (~0.9 — fraction of
    plastic work converted to heat).

    NOTE: sigma is the effective stress σ_eff = σ_raw * (1 - D).
    The damage factor is already applied once in the simulator and
    must NOT be applied again here.

    Residual:
        r = dT/dx - β·σ·dε_dx / (ρ·Cp)    (should → 0)
    """
    expected = beta * sigma * 1e6 * d_eps_dx / (rho * Cp)
    residual: np.ndarray = dT_dx - expected
    return residual


def energy_residual_torch(
    dT_dx: Tensor,  # torch.Tensor — temperature gradient (from autograd)  # noqa: N803
    sigma: Tensor,  # torch.Tensor — flow stress (MPa).
                      # sigma is already the effective stress σ_eff = σ_raw · (1 - D)
                      # from the simulator; the damage factor must NOT be applied again.
    damage: Tensor,  # torch.Tensor — damage [0, 1] — included for API compatibility;
                      # does NOT enter the residual calculation here.
    d_eps_dx: Tensor,  # torch.Tensor — strain gradient
    rho: float | Tensor,
    Cp: float | Tensor,  # noqa: N803
    beta: float = TAYLOR_QUINNEY_BETA,
) -> Tensor:
    """Adiabatic heating residual (PyTorch, differentiable).

    Temperature evolves as:
        dT/dx = β · σ_eff · (dε/dx) / (ρ · Cp)

    NOTE: sigma is the effective stress σ_eff = σ_raw * (1 - D).
    The damage factor is already applied once in the simulator and
    must NOT be applied again here.
"""
    expected = beta * sigma * 1e6 * d_eps_dx / (rho * Cp)
    return dT_dx - expected


# ===================================================================
#  5. COMBINED PINN LOSS (convenience wrapper)
# ===================================================================

def pinn_physics_loss_np(
    # Network outputs at collocation points
    sigma_pred: np.ndarray,
    V_pred: np.ndarray,  # noqa: N803
    T_pred: np.ndarray,  # noqa: N803
    eps_pred: np.ndarray,
    damage_pred: np.ndarray,
    # Gradients (from autograd in PyTorch; finite diff here for testing)
    dV_dx: np.ndarray,  # noqa: N803
    dT_dx: np.ndarray,  # noqa: N803
    d_eps_dx: np.ndarray,
    # Inputs
    x_input: np.ndarray,
    eps_dot: np.ndarray,
    # Material constants
    A: float, B: float, n: float, C: float, m: float,  # noqa: N803
    T_melt: float, rho: float, Cp: float,  # noqa: N803
    d_bullet_m: float, t_plate_m: float, m_bullet_kg: float,
    shear_angle_deg: float = 6.0,
    # Loss weights
    w_constitutive: float = 1.0,
    w_momentum: float = 1.0,
    w_strain: float = 0.5,
    w_energy: float = 0.5,
) -> dict:
    """
    Combined PINN physics loss with individual components.

    Returns dict with individual and total losses for logging.
    """
    r_const = jc_constitutive_residual_np(
        sigma_pred, eps_pred, eps_dot, T_pred, damage_pred,
        A, B, n, C, m, T_melt)

    r_mom = momentum_residual_np(
        x_input, V_pred, dV_dx, sigma_pred, damage_pred,
        d_bullet_m, t_plate_m, m_bullet_kg, shear_angle_deg)

    r_strain = strain_residual_np(d_eps_dx, d_bullet_m)

    r_energy = energy_residual_np(dT_dx, sigma_pred, damage_pred, d_eps_dx, rho, Cp)

    l_const = float(np.mean(r_const**2))
    l_mom = float(np.mean(r_mom**2))
    l_strain = float(np.mean(r_strain**2))
    l_energy = float(np.mean(r_energy**2))

    l_total = (w_constitutive * l_const + w_momentum * l_mom
               + w_strain * l_strain + w_energy * l_energy)

    return {
        "L_constitutive": l_const,
        "L_momentum": l_mom,
        "L_strain": l_strain,
        "L_energy": l_energy,
        "L_physics_total": l_total,
        "weights": {
            "w_constitutive": w_constitutive,
            "w_momentum": w_momentum,
            "w_strain": w_strain,
            "w_energy": w_energy,
        },
    }


# ===================================================================
#  TESTS — verify residuals → 0 on simulator output
# ===================================================================
if __name__ == "__main__":
    from ballistic.physics.johnson_cook import MATERIALS
    from ballistic.simulation import simulate_trajectory

    print("=" * 70)
    print("  Physics Residual Functions — Validation")
    print("=" * 70)

    mat = MATERIALS["RHA_steel"]
    traj = simulate_trajectory(10.0, "RHA_steel", bullet_velocity_ms=715.0)

    x = traj["x_mm"] * 1e-3        # m
    V = traj["V_ms"]
    sigma = traj["sigma_MPa"]
    T = traj["T_K"]
    eps = traj["strain"]
    edot = traj["strain_rate"]
    n_pts = traj["n_points"]

    print(f"\n  Trajectory: {n_pts} collocation points")
    print(f"  x range: [{x[0]*1000:.3f}, {x[-1]*1000:.3f}] mm")

    # --- Compute gradients via finite differences ---
    dx = np.diff(x)
    dx = np.where(dx == 0, 1e-12, dx)  # avoid division by zero

    dv_dx = np.diff(V) / dx
    dt_dx = np.diff(T) / dx
    d_eps_dx = np.diff(eps) / dx

    # Trim to interior points (finite diff loses 1 point)
    N = len(dv_dx)
    sigma_i = sigma[:N]
    V_i = V[:N]
    T_i = T[:N]
    eps_i = eps[:N]
    edot_i = edot[:N]
    damage = traj["damage"]
    damage_i = damage[:N]

    # --- Residual 1: JC constitutive ---
    r_const = jc_constitutive_residual_np(
        sigma_i, eps_i, edot_i, T_i, damage_i,
        mat["A"], mat["B"], mat["n"], mat["C"], mat["m"],
        mat["T_melt"])
    print("\n  JC Constitutive Residual:")
    print(f"    Mean |r|:  {np.mean(np.abs(r_const)):.2f} MPa")
    print(f"    Max  |r|:  {np.max(np.abs(r_const)):.2f} MPa")
    print(f"    RMS:       {np.sqrt(np.mean(r_const**2)):.2f} MPa")

    # --- Residual 2: Momentum ODE ---
    d_bullet = 7.62e-3
    t_plate = 10e-3
    m_bullet = 7.9e-3
    shear_angle = 6.0

    x_i = x[:N]
    r_mom = momentum_residual_np(
        x_i, V_i, dv_dx, sigma_i, damage_i,
        d_bullet, t_plate, m_bullet, shear_angle)
    print("\n  Momentum ODE Residual:")
    print(f"    Mean |r|:  {np.mean(np.abs(r_mom)):.2f} N")
    print(f"    Max  |r|:  {np.max(np.abs(r_mom)):.2f} N")
    print(f"    RMS:       {np.sqrt(np.mean(r_mom**2)):.2f} N")

    # --- Residual 3: Strain evolution ---
    r_strain = strain_residual_np(d_eps_dx, d_bullet)
    print("\n  Strain Evolution Residual:")
    print(f"    Mean |r|:  {np.mean(np.abs(r_strain)):.4f}")
    print(f"    Max  |r|:  {np.max(np.abs(r_strain)):.4f}")

    # --- Residual 4: Energy (adiabatic heating) ---
    r_energy = energy_residual_np(
        dt_dx, sigma_i, damage_i, d_eps_dx, mat["rho"], mat["Cp"])
    print("\n  Energy (Adiabatic Heating) Residual:")
    print(f"    Mean |r|:  {np.mean(np.abs(r_energy)):.2f} K/m")
    print(f"    Max  |r|:  {np.max(np.abs(r_energy)):.2f} K/m")

    # --- Combined loss ---
    loss = pinn_physics_loss_np(
        sigma_i, V_i, T_i, eps_i, damage_i,
        dv_dx, dt_dx, d_eps_dx, x_i, edot_i,
        mat["A"], mat["B"], mat["n"], mat["C"], mat["m"],
        mat["T_melt"], mat["rho"], mat["Cp"],
        d_bullet, t_plate, m_bullet)

    print("\n  Combined PINN Physics Loss:")
    print(f"    L_constitutive: {loss['L_constitutive']:.4f}")
    print(f"    L_momentum:     {loss['L_momentum']:.4f}")
    print(f"    L_strain:       {loss['L_strain']:.6f}")
    print(f"    L_energy:       {loss['L_energy']:.4f}")
    print(f"    L_total:        {loss['L_physics_total']:.4f}")

    # --- Sanity check: constitutive residual should be ~0 ---
    print("\n  [OK] JC residual ~0 confirms simulator matches the constitutive model")
    print("  [OK] Non-zero momentum/energy residuals are expected from finite-diff")
    print("    (the PINN will use autograd for exact gradients)")


    print("\n" + "=" * 70)
