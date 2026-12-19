"""Status checks with synthetic rows only. These do not establish accuracy."""
from pathlib import Path

import pytest

from scripts.eval import validate_against_experiments as validation

HEADER = (
    "material,thickness_mm,projectile_mass_g,projectile_diameter_mm,"
    "projectile_shape,v_impact_ms,v_residual_ms,source\n"
)
ROW = "RHA_steel,10,7.9,7.62,round,500,100,synthetic\n"


@pytest.mark.parametrize("location", ["missing", "empty", "nested"])
def test_no_data_is_not_success(tmp_path, monkeypatch, capsys, location):
    monkeypatch.chdir(tmp_path)
    if location != "missing":
        Path("validation/data").mkdir(parents=True)
    if location == "nested":
        Path("validation/data/sample.csv").write_text(HEADER + ROW)
    assert validation.main() == 2
    assert "No experimental data" in capsys.readouterr().err


@pytest.fixture
def csv_file(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    path = Path("validation/sample.csv")
    path.parent.mkdir()
    path.write_text(HEADER + ROW)
    for name in ("run_simu", "run_pinn"):
        monkeypatch.setattr(validation, name, lambda data: [(row, 100.0) for row in data])
    return path


@pytest.mark.parametrize("contents", [
    "", HEADER, "wrong,columns\n1,2\n", HEADER + ROW.replace("100", "nan"),
    HEADER + ROW.replace("synthetic", ""), HEADER + ROW.rstrip() + ",extra\n",
])
def test_reject_invalid_file(csv_file, contents):
    csv_file.write_text(contents)
    with pytest.raises(ValueError, match="sample.csv"):
        validation.main()

@pytest.mark.parametrize("name", ["run_simu", "run_pinn"])
@pytest.mark.parametrize("problem", ["missing", "error", "nonfinite", "reordered"])
def test_partial_failure_stops_comparison(csv_file, monkeypatch, name, problem):
    csv_file.write_text(HEADER + ROW + ROW.replace("500", "600"))

    def incomplete(data):
        results: list[tuple[dict, float | str]] = [(row, 100.0) for row in data]
        if problem == "missing":
            return results[:1]
        if problem == "reordered":
            return results[::-1]
        results[1] = (data[1], "ERROR: unsupported" if problem == "error" else float("inf"))
        return results

    monkeypatch.setattr(validation, name, incomplete)
    with pytest.raises(ValueError, match="sample.csv"):
        validation.main()
    assert not Path("results").exists()


def test_unsupported_simulation_is_not_a_prediction(monkeypatch):
    def unsupported(**kwargs):
        raise ValueError("unsupported material")

    monkeypatch.setattr(validation, "simulate_ballistic_impact", unsupported)
    record = {"material": "unknown", "thickness_mm": 10, "projectile_mass_g": 7.9,
              "projectile_diameter_mm": 7.62, "v_impact_ms": 500}
    with pytest.raises(ValueError, match="unsupported material"):
        validation.run_simu([record])


def test_missing_checkpoint_propagates(csv_file, monkeypatch):
    def missing(data):
        raise FileNotFoundError("checkpoint")

    monkeypatch.setattr(validation, "run_pinn", missing)
    with pytest.raises(FileNotFoundError, match="checkpoint"):
        validation.main()


def test_plot_failure_propagates(csv_file, monkeypatch):
    from matplotlib.figure import Figure

    def fail(*args, **kwargs):
        raise OSError("plot write failed")

    monkeypatch.setattr(Figure, "savefig", fail)
    with pytest.raises(OSError, match="plot write failed"):
        validation.main()


def test_complete_comparison(csv_file, capsys):
    assert validation.main() == 0
    assert "Compared 1" in capsys.readouterr().out
    assert Path("results/plots/validation/sample_validation.png").stat().st_size > 0


def test_invalid_second_file_prevents_completion(csv_file, capsys):
    csv_file.with_name("second.csv").write_text(HEADER)
    with pytest.raises(ValueError, match="second.csv"):
        validation.main()
    assert "Compared " not in capsys.readouterr().out
