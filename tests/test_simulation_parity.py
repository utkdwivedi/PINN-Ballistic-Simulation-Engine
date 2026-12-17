"""The Python fallback must preserve the public simulator's results."""
from dataclasses import asdict

import numpy as np
import pytest

from ballistic import simulation


@pytest.mark.parametrize("mode", ["jc", "cs", "blended"])
@pytest.mark.parametrize("thickness, speed", [(5.0, 1000.0), (50.0, 100.0)])
def test_python_and_numba_agree(monkeypatch, mode, thickness, speed):
    params = {"plate_thickness_mm": thickness, "bullet_velocity_ms": speed, "rate_hardening_model": mode}
    expected = simulation.simulate_ballistic_impact(**params)
    trajectory = simulation.simulate_trajectory(**params)

    # Switch the complete call chain together so the fallback cannot call a
    # compiled helper and hide a disagreement. Restore all dispatchers after each case.
    for name in ("_integrate_core", "_integrate_trajectory", "_flow_stress",
                 "_jc_sigma_scalar", "_cs_dif_scalar"):
        kernel = getattr(simulation, name)
        monkeypatch.setattr(simulation, name, getattr(kernel, "py_func", kernel))

    actual = simulation.simulate_ballistic_impact(**params)
    assert asdict(actual) == pytest.approx(asdict(expected))
    fallback = simulation.simulate_trajectory(**params)
    assert fallback.keys() == trajectory.keys()
    assert fallback["V_ms"][0] == speed
    assert np.all(np.diff(fallback["V_ms"]) <= 0)
    assert np.all(np.diff(fallback["x_mm"]) >= 0)
    for field, values in trajectory.items():
        assert np.isfinite(fallback[field]).all(), field
        np.testing.assert_allclose(fallback[field], values, rtol=1e-8, atol=1e-9, err_msg=field)


@pytest.mark.parametrize("key, invalid", [
    ("plate_thickness_mm", 0), ("bullet_velocity_ms", -1), ("bullet_mass_g", 0),
    ("bullet_diameter_mm", 0), ("obliquity_angle_deg", 90), ("plate_temperature_K", 0),
    ("rate_hardening_model", "unknown"), ("shear_zone_ratio", 0),
])
def test_invalid_simulation_input(key, invalid):
    params = {"plate_thickness_mm": 10.0, key: invalid}
    with pytest.raises(ValueError, match=key.split("_")[0]):
        simulation.simulate_ballistic_impact(**params)
