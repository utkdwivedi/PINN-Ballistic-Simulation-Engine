"""Exercise the Streamlit helper without requiring the optional UI dependency."""
import runpy
import sys
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

from ballistic.models.architecture import BallisticHardPINN
from scripts.viz.infer import denormalize_output, prepare_input


@pytest.fixture
def predict(monkeypatch):
    st = MagicMock()
    st.cache_data.side_effect = lambda fn: fn
    st.columns.return_value = (MagicMock(), MagicMock())
    st.button.return_value = False
    monkeypatch.setitem(sys.modules, "streamlit", st)
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(0)
        yield runpy.run_path("app/streamlit_app.py")["pinn_velocity_through_depth"]


def test_depth_batch(predict, monkeypatch):
    def check_inputs(model, inputs):
        assert not model.training and not torch.is_grad_enabled()
        assert inputs.shape == (200, 6)
        for i in (0, 100, 199):
            expected = prepare_input(10, 800, 0, "copper", 298, 10 * i / 199)
            torch.testing.assert_close(inputs[i:i + 1], expected)
        return torch.zeros(200, 5)

    monkeypatch.setattr(BallisticHardPINN, "forward", check_inputs)
    depth, velocity = predict("copper", 10, 800)
    np.testing.assert_array_equal(depth, np.linspace(0, 10, 200))
    assert velocity.shape == depth.shape


def test_velocity_matches_inference(predict, tmp_path):
    checkpoint = tmp_path / "custom model.pt"
    model = BallisticHardPINN().eval()
    torch.save(model.state_dict(), checkpoint)
    depth, velocity = predict("RHA_steel", 12, 850, num_points=3, checkpoint=str(checkpoint))
    with torch.no_grad():
        expected = [
            denormalize_output(model(prepare_input(12, 850, 0, "RHA_steel", 298, x))[0].numpy())["V_ms"]
            for x in depth
        ]
    assert np.isfinite(velocity).all()
    np.testing.assert_allclose(velocity, expected, rtol=1e-5, atol=1e-3)
