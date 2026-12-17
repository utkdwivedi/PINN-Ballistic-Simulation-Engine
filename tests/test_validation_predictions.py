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


def test_actual_missing_checkpoint(record, tmp_path):
    with pytest.raises(FileNotFoundError):
        validation.run_pinn([record], tmp_path / "absent.pt")
