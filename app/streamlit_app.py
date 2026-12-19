# APP – Streamlit Demo App

# app/streamlit_app.py
import sys
from pathlib import Path

import numpy as np
import streamlit as st
import torch

# Streamlit can put only the app directory on the import path.
if __name__ == "__main__" and str(Path(__file__).resolve().parents[1]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# load the PINN model (adjust path as needed)
from ballistic.models.architecture import BallisticHardPINN
from ballistic.physics.johnson_cook import MATERIALS

# simulator import
from ballistic.simulation import simulate_trajectory
from scripts.viz.infer import denormalize_output, prepare_input


# Helper to generate a trajectory using the PINN
@st.cache_data
def pinn_velocity_through_depth(
    material: str,
    thickness: float,
    velocity: float,
    num_points: int = 200,
    checkpoint: str = "models/hardpinn.pt",
) -> tuple[np.ndarray, np.ndarray]:
    depth = np.linspace(0, thickness, num_points)
    tensor = torch.cat([
        prepare_input(thickness, velocity, 0.0, material, 298.0, float(x)) for x in depth
    ])
    model = BallisticHardPINN()
    model.load_state_dict(torch.load(checkpoint, map_location="cpu"))
    model.eval()
    with torch.no_grad():
        out = model(tensor)
    v_pred = np.array([denormalize_output(row)["V_ms"] for row in out.numpy()])
    return depth, v_pred

st.title("Ballistic Penetration Demo – Simulator vs. PINN")

col1, col2 = st.columns(2)
with col1:
    material = st.selectbox("Material", list(MATERIALS.keys()))
    thickness = st.number_input("Thickness (mm)", value=10.0, min_value=1.0, max_value=50.0)
    velocity = st.number_input("Impact Velocity (m/s)", value=800.0, min_value=200.0, max_value=1500.0)
    run = st.button("Run" )
if run:
    # simulate
    traj = simulate_trajectory(
        plate_thickness_mm=thickness,
        material_name=material,
        bullet_velocity_ms=velocity,
        bullet_mass_g=7.9,
        bullet_diameter_mm=7.62,
    )
    st.subheader("Simulator Trajectory")
    st.line_chart(
        {"depth": traj["x_mm"], "velocity": traj["V_ms"]},
        x="depth", y="velocity", x_label="Depth (mm)", y_label="Velocity (m/s)",
    )

    # PINN trajectory
    depth, v_pred = pinn_velocity_through_depth(material, thickness, velocity)
    st.subheader("Hard-PINN Trajectory")
    st.line_chart(
        {"depth": depth, "velocity": v_pred},
        x="depth", y="velocity", x_label="Depth (mm)", y_label="Velocity (m/s)",
    )
