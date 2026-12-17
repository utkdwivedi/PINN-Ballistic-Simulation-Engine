import csv
import math
import sys
from numbers import Real
from pathlib import Path

import torch

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ballistic.dataloader import INPUT_RANGES, TARGET_COLS
from ballistic.models.architecture import BallisticHardPINN
from ballistic.simulation import MATERIALS, _plug_mass, simulate_ballistic_impact
from scripts.viz.infer import prepare_input

# --- Helper functions ---

def load_csv_dataset(csv_path):
    """Loads a CSV of experimental data matching the schema defined in README."""
    text = ("material", "projectile_shape", "source")
    numeric = ("thickness_mm", "projectile_mass_g", "projectile_diameter_mm",
               "v_impact_ms", "v_residual_ms")
    fixed = {"obliquity_deg": 0.0, "plate_temperature_K": 298.0}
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
            for key in (*numeric, *fixed):
                if key not in row:
                    continue
                try:
                    value = float(row[key])
                except ValueError as exc:
                    raise ValueError(f"{location}: invalid {key}") from exc
                if not math.isfinite(value):
                    raise ValueError(f"{location}: nonfinite {key}")
                if key in fixed:
                    if value != fixed[key]:
                        raise ValueError(f"{location}: unsupported {key}={value}")
                else:
                    record[key] = value
            data.append(record)
    if not data:
        raise ValueError(f"{csv_path}: no experimental records")
    return data


def run_simu(data):
    results = []
    for index, rec in enumerate(data, start=1):
        try:
            res = simulate_ballistic_impact(
                plate_thickness_mm=rec["thickness_mm"],
                material_name=rec["material"],
                plate_temperature_K=298.0,
                bullet_velocity_ms=rec["v_impact_ms"],
                bullet_mass_g=rec["projectile_mass_g"],
                bullet_diameter_mm=rec["projectile_diameter_mm"],
            )
        except ValueError as exc:
            raise ValueError(f"record {index}: {exc}") from exc
        results.append((rec, res.residual_velocity_ms))
    return results


def _check_pinn_record(rec, index):
    # Mass, diameter and shape are not model inputs. Only the reference
    # projectile used by the generator can be compared with this checkpoint.
    if rec["material"] not in MATERIALS:
        raise ValueError(f"record {index}: unknown material {rec['material']!r}")
    for field, expected in (("projectile_mass_g", 7.9), ("projectile_diameter_mm", 7.62)):
        if rec[field] != expected:
            raise ValueError(f"record {index}: unsupported {field}={rec[field]}")
    if rec["projectile_shape"].casefold() != "cylindrical":
        raise ValueError(f"record {index}: unsupported projectile_shape={rec['projectile_shape']!r}")
    lo, hi = INPUT_RANGES["thickness_mm"]
    if not lo <= rec["thickness_mm"] <= hi:
        raise ValueError(f"record {index}: thickness_mm outside normalization range")
    lo, hi = INPUT_RANGES["velocity_ms"]
    if rec["v_impact_ms"] <= 0 or not lo <= math.log10(rec["v_impact_ms"]) <= hi:
        raise ValueError(f"record {index}: v_impact_ms outside normalization range")


def run_pinn(data, checkpoint_path="models/hardpinn.pt"):
    model = BallisticHardPINN()
    model.load_state_dict(torch.load(checkpoint_path, map_location="cpu", weights_only=True))
    model.eval()
    outputs = []
    for index, rec in enumerate(data, start=1):
        _check_pinn_record(rec, index)
        # At normal incidence the rear face is one plate thickness from entry.
        inp_tensor = prepare_input(
            thickness_mm=rec["thickness_mm"], velocity_ms=rec["v_impact_ms"],
            obliquity_deg=0.0, material=rec["material"], temperature_K=298.0,
            x_mm=rec["thickness_mm"],
        )
        with torch.no_grad():
            pred = model(inp_tensor)
        # The network predicts normalized trajectory velocity. Apply the same
        # post-exit momentum adjustment as simulate_ballistic_impact exactly once.
        exit_ms = pred[0, TARGET_COLS.index("V_ms")].item() * model.get_buffer("v_max_target").item()
        mass_kg = rec["projectile_mass_g"] * 1e-3
        plug_kg = _plug_mass(rec["projectile_diameter_mm"] * 0.5e-3,
                             rec["thickness_mm"] * 1e-3, MATERIALS[rec["material"]]["rho"])
        outputs.append((rec, exit_ms * mass_kg / (mass_kg + plug_kg)))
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
