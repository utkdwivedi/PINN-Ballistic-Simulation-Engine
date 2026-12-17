import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts.data import generate_data as gen


@pytest.fixture
def dataset(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    root = Path("pinn_data")
    for name in ("train", "val", "test"):
        split = root / name
        split.mkdir(parents=True)
        (split / "shard_00000.parquet").write_bytes(name.encode())
        (split / "shard_00001.parquet").write_bytes(b"older")
        (split / "notes.txt").write_bytes(b"keep")
    monkeypatch.setattr(gen, "generate_pinn_data", write_sample)
    return root


def write_sample(**kwargs):
    path = Path(kwargs["output_dir"]) / "shard_00000.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame({
        "thickness_mm": kwargs["thicknesses_mm"], "velocity_ms": kwargs["velocities_ms"],
        "obliquity_deg": kwargs["obliquities_deg"], "plate_temperature_K": kwargs["plate_temperatures_K"],
        **{key: 1.0 for key in ("x_mm", "V_ms", "sigma_MPa", "T_K", "strain", "strain_rate", "damage")},
    }, dtype=np.float32)
    frame["material_id"] = np.array([list(gen.MATERIALS).index(m) for m in kwargs["material_names"]], dtype=np.int32)
    frame.to_parquet(path, index=False)
    return path


def run(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["generate_data", "--n_samples", "20", *args])
    gen.main()


def snapshot(root):
    return {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}


@pytest.mark.parametrize("args", [("--splits", "typo"), ("--n_samples", "1", "--splits", "train")])
def test_invalid_selection(dataset, monkeypatch, args):
    before = snapshot(dataset)
    with pytest.raises(SystemExit) as exc:
        run(monkeypatch, *args)
    assert exc.value.code == 2
    assert snapshot(dataset) == before


def test_second_split_failure(dataset, monkeypatch, capsys):
    before = snapshot(dataset)

    def fail(**kwargs):
        if write_sample(**kwargs).parent.name == "val":
            raise OSError("disk full")

    monkeypatch.setattr(gen, "generate_pinn_data", fail)
    with pytest.raises(Exception, match="disk full"):
        run(monkeypatch)
    assert snapshot(dataset) == before
    assert "generation complete" not in capsys.readouterr().out

def test_partial_rerun(dataset, monkeypatch):
    other = snapshot(dataset / "val") | snapshot(dataset / "test")
    run(monkeypatch, "--splits", "train")
    assert snapshot(dataset / "val") | snapshot(dataset / "test") == other
    assert (dataset / "train/notes.txt").read_bytes() == b"keep"
    assert not (dataset / "train/shard_00001.parquet").exists()
    assert len(pd.read_parquet(dataset / "train/shard_00000.parquet")) == 14
    assert not (dataset / ".generation").exists()


@pytest.mark.parametrize("error", [PermissionError, KeyboardInterrupt])
def test_publication_rollback(dataset, monkeypatch, error):
    before = snapshot(dataset)
    rename = Path.rename

    def locked(path, target):
        if target == dataset / "val" and path.parent.name == "new":
            raise error("locked")
        return rename(path, target)

    monkeypatch.setattr(Path, "rename", locked)
    with pytest.raises(error, match="locked"):
        run(monkeypatch)
    assert snapshot(dataset) == before
    assert not (dataset / ".generation").exists()


def test_pending_recovery(dataset, monkeypatch):
    (dataset / ".generation").mkdir()
    before = snapshot(dataset)
    with pytest.raises(FileExistsError, match="generation"):
        run(monkeypatch)
    assert snapshot(dataset) == before


def test_unmanaged_parquet(dataset, monkeypatch):
    (dataset / "val/measured.parquet").write_bytes(b"private")
    before = snapshot(dataset)
    with pytest.raises(ValueError, match="measured"):
        run(monkeypatch)
    assert snapshot(dataset) == before

@pytest.mark.parametrize("problem", ["absent", "corrupt", "empty", "nan", "missing", "dtype", "wrong_split", "truncated"])
def test_bad_shards_never_published(dataset, monkeypatch, problem):
    before = snapshot(dataset)

    def broken(**kwargs):
        if problem == "absent":
            return
        path = write_sample(**kwargs)
        if problem == "corrupt":
            path.write_bytes(b"broken")
            return
        df = pd.read_parquet(path)
        if problem == "empty":
            df = df.iloc[:0]
        elif problem == "nan":
            df.loc[0, "damage"] = np.nan
        elif problem == "missing":
            del df["strain"]
        elif problem == "dtype":
            df["material_id"] = df["material_id"].astype(float)
        elif problem == "wrong_split":
            df.loc[0, "thickness_mm"] = 0
        elif problem == "truncated":
            df = df.iloc[:-1]
        df.to_parquet(path, index=False)

    monkeypatch.setattr(gen, "generate_pinn_data", broken)
    with pytest.raises(RuntimeError, match="train"):
        run(monkeypatch)
    assert snapshot(dataset) == before


def test_failed_restore_preserves_backup(dataset, monkeypatch):
    rename = Path.rename

    def locked(path, target):
        if target == dataset / "val":
            raise PermissionError("locked")
        return rename(path, target)

    monkeypatch.setattr(Path, "rename", locked)
    with pytest.raises(PermissionError):
        run(monkeypatch)
    old = dataset / ".generation/old"
    assert (old / "val/shard_00000.parquet").read_bytes() == b"val"
    assert (old / "train/shard_00000.parquet").read_bytes() == b"train"
    with pytest.raises(FileExistsError):
        run(monkeypatch)

def test_cleanup_failure_marks_completed_publication(dataset, monkeypatch):
    unlink = Path.unlink

    def locked(path, *args, **kwargs):
        if path.parent.parent.name == "old":
            raise PermissionError("backup locked")
        return unlink(path, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", locked)
    with pytest.raises(PermissionError, match="backup locked"):
        run(monkeypatch)
    assert (dataset / ".generation/PUBLISHED").is_file()
    for name in ("train", "val", "test"):
        assert not pd.read_parquet(dataset / name / "shard_00000.parquet").empty
        assert (dataset / name / "notes.txt").read_bytes() == b"keep"
