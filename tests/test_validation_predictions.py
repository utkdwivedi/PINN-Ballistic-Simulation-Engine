"""Synthetic inputs for the validation harness. No experimental accuracy claims."""
import math
from pathlib import Path

import pytest

from scripts.eval import validate_against_experiments as validation

CHECKPOINT = Path(__file__).resolve().parents[1] / "models/hardpinn.pt"


@pytest.fixture
def record():
    return {
        "material": "RHA_steel", "thickness_mm": 10.0,
        "projectile_mass_g": 7.9, "projectile_diameter_mm": 7.62,
        "projectile_shape": "cylindrical", "v_impact_ms": 500.0,
        "v_residual_ms": 100.0, "source": "synthetic",
    }


def test_checkpoint_execution(record):
    [(row, value)] = validation.run_pinn([record], CHECKPOINT)
    assert row == record
    assert math.isfinite(value)
    assert 0 < value < record["v_impact_ms"]


def test_actual_missing_checkpoint(record, tmp_path):
    with pytest.raises(FileNotFoundError):
        validation.run_pinn([record], tmp_path / "absent.pt")


@pytest.mark.parametrize("material, material_id, density", [
    ("RHA_steel", 0, 7850.0), ("copper", 2, 8960.0),
])
def test_prediction_contract(record, monkeypatch, material, material_id, density):
    import torch

    record["material"] = material

    def fixed_output(model, inputs):
        assert not model.training and not torch.is_grad_enabled()
        # Hand-normalized inputs for 10 mm, 500 m/s, normal incidence and 298 K.
        expected = torch.tensor([[
            9.9 / 49.9, (math.log10(500) - 1.699) / 1.778, 0.0,
            float(material_id), 98 / 300, 10 / 100,
        ]])
        torch.testing.assert_close(inputs, expected, rtol=1e-6, atol=1e-7)
        return torch.tensor([[0.125, 0.2, 0.3, 0.4, 0.5]])

    monkeypatch.setattr(validation.BallisticHardPINN, "forward", fixed_output)
    [(row, value)] = validation.run_pinn([record], CHECKPOINT)
    assert row == record
    # Independent frustum calculation in SI units for the known 375 m/s exit.
    radius = 0.00381
    growth = 0.01 * math.tan(math.radians(6))
    mass = density * math.pi * 0.01 * (radius**2 + radius * growth + growth**2 / 3)
    assert value == pytest.approx(375 * 0.0079 / (0.0079 + mass))


@pytest.mark.parametrize("field, value", [
    ("material", "unknown"), ("projectile_mass_g", 9.0),
    ("projectile_diameter_mm", 8.0), ("projectile_shape", "conical"),
    ("thickness_mm", 0.0), ("v_impact_ms", -1.0),
])
def test_unsupported_record_reports_position(record, field, value):
    with pytest.raises(ValueError, match=rf"record 2.*{field}"):
        validation.run_pinn([record, {**record, field: value}], CHECKPOINT)


def test_simulator_failure_reports_position(record):
    with pytest.raises(ValueError, match="record 2.*Unknown material"):
        validation.run_simu([record, {**record, "material": "unknown"}])


@pytest.mark.parametrize("field, value", [("obliquity_deg", 15), ("plate_temperature_K", 350)])
def test_explicit_conditions_cannot_be_silently_overridden(record, tmp_path, field, value):
    path = tmp_path / "conditions.csv"
    row = {**record, field: value}
    path.write_text(",".join(row) + "\n" + ",".join(map(str, row.values())) + "\n")
    with pytest.raises(ValueError, match=field):
        validation.load_csv_dataset(path)


def test_real_comparison_table_and_plot_agree(record, tmp_path, monkeypatch, capsys):
    import csv
    import shutil

    from matplotlib.axes import Axes

    monkeypatch.chdir(tmp_path)
    Path("models").mkdir()
    shutil.copyfile(CHECKPOINT, "models/hardpinn.pt")
    Path("validation").mkdir()
    rows = [record, {**record, "material": "copper", "v_impact_ms": 600.0, "v_residual_ms": 200.0}]
    with Path("validation/sample.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(record))
        writer.writeheader()
        writer.writerows(rows)

    plotted = {}
    scatter = Axes.scatter

    def capture(axes, x, y, **kwargs):
        plotted[kwargs["label"]] = (list(x), list(y))
        return scatter(axes, x, y, **kwargs)

    monkeypatch.setattr(Axes, "scatter", capture)
    assert validation.main() == 0
    table = [line.split("|") for line in capsys.readouterr().out.splitlines()
             if line.startswith(("| RHA_steel ", "| copper "))]
    assert len(table) == len(rows)
    for col, label in enumerate(("Experimental", "Simulator", "PINN"), start=5):
        assert plotted[label] == ([500.0, 600.0], [float(line[col]) for line in table])
    assert plotted["Experimental"][1] == [100.0, 200.0]
    assert Path("results/plots/validation/sample_validation.png").stat().st_size > 0
