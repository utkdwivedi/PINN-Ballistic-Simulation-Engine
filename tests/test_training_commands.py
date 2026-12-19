"""Round-trip the training commands using disposable data and checkpoints."""
import csv
import math
import sys
from functools import wraps
from pathlib import Path

import pandas as pd
import pytest
import torch

from ballistic.dataloader import INPUT_COLS, TARGET_COLS, BallisticPINNDataset
from scripts.train import train_fcnn, train_pinn
from scripts.viz import infer


@pytest.fixture
def training_run(tmp_path, generated_data, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    # PyTorch inspects __wrapped__ on the first optimizer import.
    monkeypatch.setattr(torch.backends.mps, "is_available", wraps(torch.backends.mps.is_available)(lambda: False))
    # The short last batch makes an unweighted mean of batch losses incorrect.
    for split, count in (("train", 16), ("val", 11)):
        directory = Path("pinn_data") / split
        directory.mkdir(parents=True)
        rows = pd.read_parquet(generated_data / split)
        rows.iloc[:count].to_parquet(directory / "sample.parquet", index=False)

    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(0)
        yield BallisticPINNDataset("pinn_data/val")


@pytest.mark.parametrize("trainer, options, prefix", [
    (train_fcnn, ["--arch", "fcnn"], "fcnn"),
    (train_fcnn, ["--arch", "fcnn", "--save_prefix", "custom"], "custom"),
    (train_pinn, [], "pinn"),
    (train_pinn, ["--save_prefix", "custom"], "custom"),
], ids=["supervised-default", "supervised-custom", "physics-default", "physics-custom"])
def test_checkpoint_writes(training_run, monkeypatch, trainer, options, prefix):
    saves = []
    save = torch.save

    def record_save(state, path):
        saves.append(Path(path).resolve())
        save(state, path)

    monkeypatch.setattr(torch, "save", record_save)
    monkeypatch.setattr(sys, "argv", ["train", "--epochs", "1", "--batch_size", "8", *options])
    trainer.main()

    directory = Path("models").resolve()
    expected = [directory / f"{prefix}_best.pt", directory / f"{prefix}_final.pt"]
    if prefix == "fcnn":
        expected.append(directory / "fcnn_baseline.pt")
    assert sorted(saves) == sorted(expected)
    assert (directory / f"{prefix}_meta.json").is_file()
    # With one epoch, best, final and any compatibility alias must agree.
    best = torch.load(expected[0], map_location="cpu", weights_only=True)
    if trainer is train_fcnn:
        model, _ = infer.load_model(str(expected[0]), str(directory / f"{prefix}_meta.json"))
        torch.testing.assert_close(model.state_dict(), best, rtol=0, atol=0)
    for path in expected[1:]:
        state = torch.load(path, map_location="cpu", weights_only=True)
        torch.testing.assert_close(state, best, rtol=0, atol=0)


def _check_checkpoint(prefix, dataset):
    model, meta = infer.load_model(f"models/{prefix}_best.pt", f"models/{prefix}_meta.json")
    assert not model.training
    assert meta["input_cols"] == INPUT_COLS
    assert meta["target_cols"] == TARGET_COLS
    inputs, targets = dataset[:]
    with torch.no_grad():
        mse = torch.nn.functional.mse_loss(model(inputs), targets).item()
    assert math.isfinite(mse)
    assert meta["best_val_mse"] == pytest.approx(mse, rel=1e-5, abs=1e-8)
    final = torch.load(f"models/{prefix}_final.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(final, strict=True)
    assert all(torch.isfinite(value).all() for value in final.values())
    return meta


def test_supervised_checkpoint_and_inference(training_run, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["train_fcnn", "--epochs", "1", "--batch_size", "8"])
    train_fcnn.main()
    _check_checkpoint("hard_pinn", training_run)
    capsys.readouterr()

    monkeypatch.setattr(sys, "argv", [
        "infer", "--checkpoint", "models/hard_pinn_best.pt", "--meta", "models/hard_pinn_meta.json",
        "--thickness_mm", "10", "--velocity_ms", "500", "--obliquity_deg", "0",
        "--material", "RHA_steel", "--x_mm", "0",
    ])
    infer.main()
    output = capsys.readouterr().out
    # The hard constraints must survive saving, reloading and CLI unit conversion.
    values = {}
    for line in output.splitlines():
        key, _, value = line.partition(":")
        if key.strip() in TARGET_COLS:
            values[key.strip()] = float(value)
    assert values.keys() == set(TARGET_COLS)
    assert values["V_ms"] == pytest.approx(500.0, abs=0.001)
    assert values["T_K"] == pytest.approx(298.0, abs=0.001)
    assert values["damage"] == values["strain"] == 0


def test_physics_training_log_matches_checkpoint(training_run, monkeypatch):
    monkeypatch.setattr(sys, "argv", [
        "train_pinn", "--epochs", "2", "--batch_size", "8", "--adaptive_weighting",
        "--save_prefix", "trial",
    ])
    train_pinn.main()
    meta = _check_checkpoint("trial", training_run)
    assert meta["adaptive_weighting"] is True
    assert meta["lbfgs_status"] == "disabled"
    assert meta["lbfgs_val_mse"] is None
    assert not Path("models/trial_lbfgs.pt").exists()
    [log] = Path("results/reports/training_logs").glob("*.csv")
    with log.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert [row["epoch"] for row in rows] == ["1", "2"]
    for row in rows:
        assert all(math.isfinite(float(value)) for value in row.values())
        assert float(row["total_loss"]) >= float(row["phys_loss"]) >= 0
    assert min(float(row["val_mse"]) for row in rows) == pytest.approx(meta["best_val_mse"], abs=1e-6)


@pytest.mark.parametrize("limit, clipped", [(train_pinn.GRAD_CLIP, True), (1e12, False)])
def test_gradient_norms_before_and_after_clipping(training_run, monkeypatch, limit, clipped):
    clip = torch.nn.utils.clip_grad_norm_
    measured = []

    def norm(params):
        return math.sqrt(sum(p.grad.double().square().sum().item() for p in params if p.grad is not None))

    def observe(parameters, max_norm):
        params = list(parameters)
        before = norm(params)
        result = clip(params, max_norm)
        measured.append((before, norm(params)))
        return result

    monkeypatch.setattr(train_pinn, "GRAD_CLIP", limit)
    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", observe)
    monkeypatch.setattr(sys, "argv", ["train_pinn", "--epochs", "1", "--batch_size", "10"])
    train_pinn.main()
    [log] = Path("results/reports/training_logs").glob("*.csv")
    with log.open(newline="") as stream:
        [row] = csv.DictReader(stream)

    assert len(measured) == 2
    assert all((before > limit) == clipped for before, _ in measured)
    for index, column in enumerate(("grad_norm_pre_clip", "grad_norm")):
        expected = (10 * measured[0][index] + 6 * measured[1][index]) / 16
        assert float(row[column]) == pytest.approx(expected, rel=1e-5, abs=1e-6)


@pytest.mark.parametrize("case", ["missing", "stale", "corrupt", "replaced"])
def test_lbfgs_requires_current_best(training_run, monkeypatch, case):
    import json

    best = Path("models/trial_best.pt")
    best.parent.mkdir()
    if case == "stale":
        best.write_bytes(b"previous run")
        # A nonfinite validation result cannot establish a new best.
        original = torch.nn.MSELoss.forward

        def invalid_validation(self, pred, target):
            if not torch.is_grad_enabled():
                return pred.new_tensor(float("nan"))
            return original(self, pred, target)

        monkeypatch.setattr(torch.nn.MSELoss, "forward", invalid_validation)

    save = torch.save

    def after_adam(state, path):
        save(state, path)
        if Path(path).name == "trial_final.pt":
            if case == "missing":
                best.unlink()
            elif case == "corrupt":
                best.write_bytes(b"corrupted")
            elif case == "replaced":
                save(train_pinn.BallisticHardPINN().state_dict(), best)

    monkeypatch.setattr(torch, "save", after_adam)
    monkeypatch.setattr(torch.optim, "LBFGS", lambda *a, **kw: pytest.fail("unexpected optimizer"))
    monkeypatch.setattr(sys, "argv", ["train_pinn", "--epochs", "1", "--batch_size", "8",
                                      "--save_prefix", "trial", "--lbfgs_finetune"])
    if case in ("corrupt", "replaced"):
        with pytest.raises(RuntimeError, match="trial_best.pt"):
            train_pinn.main()
    else:
        train_pinn.main()
        meta = json.loads(Path("models/trial_meta.json").read_text())
        assert meta["lbfgs_finetune"] is True
        assert meta["lbfgs_status"] == "skipped"
        assert meta["lbfgs_val_mse"] is None
        if case == "stale":
            assert best.read_bytes() == b"previous run"
    assert Path("models/trial_final.pt").is_file()
    assert not Path("models/trial_lbfgs.pt").exists()


def test_lbfgs_validation_matches_saved_model(training_run, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["train_pinn", "--epochs", "1", "--batch_size", "4",
                                      "--save_prefix", "trial", "--lbfgs_finetune"])
    train_pinn.main()
    meta = _check_checkpoint("trial", training_run)
    assert meta["lbfgs_finetune"] is True
    assert meta["lbfgs_status"] == "completed"
    model, _ = infer.load_model("models/trial_lbfgs.pt", "models/trial_meta.json")
    inputs, targets = training_run[:]
    with torch.no_grad():
        mse = torch.nn.functional.mse_loss(model(inputs), targets).item()
    assert math.isfinite(mse)
    assert meta["lbfgs_val_mse"] == pytest.approx(mse, rel=1e-5, abs=1e-8)
    assert meta["lbfgs_val_mse"] != meta["best_val_mse"]


def test_lbfgs_rejects_nonfinite_result(training_run, monkeypatch):
    def poison(self, closure):
        with torch.no_grad():
            self.param_groups[0]["params"][0].fill_(float("nan"))

    monkeypatch.setattr(torch.optim.LBFGS, "step", poison)
    monkeypatch.setattr(sys, "argv", ["train_pinn", "--epochs", "1", "--batch_size", "8",
                                      "--save_prefix", "trial", "--lbfgs_finetune"])
    with pytest.raises(RuntimeError, match="nonfinite"):
        train_pinn.main()
    assert not Path("models/trial_lbfgs.pt").exists()
    assert Path("models/trial_best.pt").is_file()
    assert Path("models/trial_final.pt").is_file()
