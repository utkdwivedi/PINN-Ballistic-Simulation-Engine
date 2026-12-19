import sys

import numpy as np
import pytest


@pytest.fixture(scope="session")
def generated_data(tmp_path_factory):
    """Generate the seed-42 baseline once, outside the checkout."""
    from scripts.data.generate_data import main

    root = tmp_path_factory.mktemp("baseline")
    state = np.random.get_state()
    try:
        with pytest.MonkeyPatch.context() as patch:
            patch.chdir(root)
            patch.setattr(sys, "argv", ["generate_data", "--n_samples", "200", "--seed", "42"])
            main()
    finally:
        np.random.set_state(state)
    return root / "pinn_data"
