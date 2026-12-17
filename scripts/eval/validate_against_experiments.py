import csv
import math
import sys
from numbers import Real
from pathlib import Path

import numpy as np
import torch

from ballistic.dataloader import BallisticPINNDataset
from ballistic.models.architecture import BallisticHardPINN

# Validate the harness imports
from ballistic.simulation import simulate_ballistic_impact

# --- Helper functions ---

def load_csv_dataset(csv_path):
    """Loads a CSV of experimental data matching the schema defined in README."""
    text = ("material", "projectile_shape", "source")
    numeric = ("thickness_mm", "projectile_mass_g", "projectile_diameter_mm",
               "v_impact_ms", "v_residual_ms")
    with open(csv_path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f, strict=True)
        fields = reader.fieldnames or []
        if len(fields) != len(set(fields)) or not set(text + numeric).issubset(fields):
            raise ValueError(f"{csv_path}: missing or duplicate columns")
        data = []
        for row in reader:
            location = f"{csv_path}:{reader.line_num}"
            if None in row or None in row.values() or any(not row[k].strip() for k in text):
                raise ValueError(f"{location}: incomplete or malformed record")
            record = {k: row[k].strip() for k in text}
            for key in numeric:
                try:
                    value = float(row[key])
                except ValueError as exc:
                    raise ValueError(f"{location}: invalid {key}") from exc
                if not math.isfinite(value):
                    raise ValueError(f"{location}: nonfinite {key}")
                record[key] = value
            data.append(record)
    if not data:
        raise ValueError(f"{csv_path}: no experimental records")
    return data


def run_simu(data):
    results = []
    for rec in data:
        res = simulate_ballistic_impact(
            plate_thickness_mm=rec["thickness_mm"],
            material_name=rec["material"],
            plate_temperature_K=298.0,
            bullet_velocity_ms=rec["v_impact_ms"],
            bullet_mass_g=rec["projectile_mass_g"],
            bullet_diameter_mm=rec["projectile_diameter_mm"],
        )
        results.append((rec, res.residual_velocity_ms))
    return results


def run_pinn(data, checkpoint_path="models/hardpinn.pt"):
    model = BallisticHardPINN()
    model.load_state_dict(torch.load(checkpoint_path, map_location="cpu"))
    model.eval()
    outputs = []
    for rec in data:
        inp = {
            "thickness_mm": rec["thickness_mm"],
            "velocity_ms": rec["v_impact_ms"],
            "obliquity_deg": 0.0,
            "material_id": 0,
            "plate_temperature_K": 298.0,
            "x_mm": 0.0,
        }
        inp_arr = np.array([[inp[k] for k in BallisticPINNDataset.INPUT_COLS]])
        # Normalisation
        import torch
        inp_tensor = torch.from_numpy(inp_arr).float()
        if inp_tensor.shape[1] != len(inp_arr[0]):
            continue
        with torch.no_grad():
            pred = model(inp_tensor)
        # Burn prediction to get residual velocity
        v_pred = pred[0, 0]  # V_ms (first output)
        outputs.append((rec, v_pred.item()))
    return outputs


def _check_results(path, label, data, results):
    if len(results) != len(data):
        raise ValueError(f"{path}: {label} returned {len(results)} results for {len(data)} records")
    for index, (record, value) in enumerate(results):
        if (record != data[index] or not isinstance(value, Real)
                or isinstance(value, bool) or not math.isfinite(value)):
            raise ValueError(f"{path}: invalid {label} result for record {index + 1}")


def main():
    """Run this module command-line workflow."""
    data_dir = Path("validation")
    csv_files = sorted(data_dir.glob("*.csv"))
    if not csv_files:
        print("No experimental data in validation/*.csv. Comparison skipped.", file=sys.stderr)
        return 2

    compared = 0
    for csv_path in csv_files:
        print(f"\n=== Validating {csv_path.name} ===")
        data = load_csv_dataset(csv_path)
        simu_res = run_simu(data)
        _check_results(csv_path, "simulator", data, simu_res)
        pinn_res = run_pinn(data)
        _check_results(csv_path, "PINN", data, pinn_res)

        table_rows = []
        for idx, rec in enumerate(data):
            sim_val = simu_res[idx][1]
            pinn_val = pinn_res[idx][1]
            table_rows.append(
                f"| {rec['material']} | {rec['thickness_mm']} | {rec['projectile_mass_g']} | {rec['v_impact_ms']} | {rec['v_residual_ms']} | {sim_val} | {pinn_val} |")

        header = "| Material | Thickness [mm] | Projectile Mass [g] | V_impact [m/s] | V_residual [m/s] | Sim [m/s] | PINN [m/s] |"
        print(header)
        print("|---|---|---|---|---|---|---|")
        for row in table_rows:
            print(row)

        # Render to a file without requiring a desktop backend on CI.
        from matplotlib.figure import Figure

        figure = Figure(figsize=(6, 4))
        axes = figure.subplots()
        impact = [rec["v_impact_ms"] for rec in data]
        axes.scatter(impact, [rec["v_residual_ms"] for rec in data],
                     label="Experimental", color="black")
        axes.scatter(impact, [value for _, value in simu_res],
                     label="Simulator", marker="x", color="red")
        axes.scatter(impact, [value for _, value in pinn_res],
                     label="PINN", marker="^", color="blue")
        axes.set_xlabel("Impact Velocity [m/s]")
        axes.set_ylabel("Residual Velocity [m/s]")
        axes.set_title(f"Validation – {csv_path.stem}")
        axes.legend()
        plot = Path("results/plots/validation") / f"{csv_path.stem}_validation.png"
        plot.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(plot, dpi=150)
        print(f"Plot saved to {plot}")
        compared += len(data)

    print(f"Compared {compared} records across {len(csv_files)} files. Accuracy was not assessed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
