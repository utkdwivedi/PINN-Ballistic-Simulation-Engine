"""
Ballistic Simulation — Stage 2: Data Generation

Generates 100K trajectories using Latin Hypercube Sampling (LHS).
Zero noise is injected to preserve the physical ODE manifold for PINN autograd.
Outputs stratified chunked Parquet files.

Run: python -m scripts.data.generate_data

After an interrupted run, stop writers and preserve pinn_data before recovery.
If .generation/PUBLISHED exists, all splits were installed. Otherwise inspect
.generation/old for previous splits and recover any side files from new or
the live directories. Move .generation aside only after verifying recovery.
"""
import argparse
import re
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import qmc

from ballistic.simulation import MATERIALS, generate_pinn_data

# Per-material velocity ranges to achieve ~30% perforation rate
# P(V > V50) = ln(v_max/V50) / ln(v_max/v_min) = 0.3 => solve for v_max
# Actual rates are lower (~19-23%) because plate thickness variation raises effective V50
MATERIAL_VELOCITY_RANGES = {
    "RHA_steel":           (200, 1500),  # V50=463, actual ~24% perforated
    "aluminium_7075_T6":   (100, 900),   # V50=259, actual ~25% perforated
    "copper":              (200, 1100),   # V50=388, slightly wider for ~25%
    "alumina_Al2O3":       (100, 1000),  # V50=267, actual ~25% perforated
    "UHMWPE":              (100, 750),   # V50=216, actual ~25% perforated
}


def sample_space(
    n_samples: int, seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """
    Sample the 5D input space using Latin Hypercube Sampling for maximum coverage.
    Uses per-material velocity ranges to balance perforation rates.
    """
    sampler = qmc.LatinHypercube(d=5, seed=seed)
    lhs_samples = sampler.random(n=n_samples)

    # Scale each dimension to its physical bounds

    # 1. Plate Thickness: 5 - 50 mm
    thicknesses = 5.0 + lhs_samples[:, 0] * (50.0 - 5.0)

    # 2. Obliquity: 0 - 60 degrees
    obliquities = lhs_samples[:, 2] * 60.0

    # 3. Plate Temperature: 233 - 373 K (-40 to 100 C)
    temperatures = 233.0 + lhs_samples[:, 3] * (373.0 - 233.0)

    # 4. Material Type: categorical mapping (uniform across materials)
    mat_keys = list(MATERIALS.keys())
    mat_indices = np.floor(lhs_samples[:, 4] * len(mat_keys)).astype(int)
    mat_indices = np.clip(mat_indices, 0, len(mat_keys) - 1)
    materials = [mat_keys[i] for i in mat_indices]

    # 5. Velocity: per-material log-scale sampling for balanced perforation
    velocities = np.zeros(n_samples)
    for mat_id, mat_name in enumerate(mat_keys):
        v_min, v_max = MATERIAL_VELOCITY_RANGES.get(mat_name, (200, 1500))
        log_v_min = np.log10(v_min)
        log_v_max = np.log10(v_max)
        mask = (mat_indices == mat_id)
        n_mat = mask.sum()
        if n_mat > 0:
            mat_lhs = qmc.LatinHypercube(d=1, seed=seed + 100 + mat_id).random(n=n_mat)
            velocities[mask] = 10 ** (log_v_min + mat_lhs[:, 0] * (log_v_max - log_v_min))

    return thicknesses, velocities, obliquities, temperatures, materials


_SHARD = re.compile(r"shard_[0-9]{5,}\.parquet")


def _validate(staged, expected):
    """Check one shard at a time. Trajectories can have different row counts."""
    inputs = ["thickness_mm", "velocity_ms", "obliquity_deg", "plate_temperature_K", "material_id"]
    outputs = ["x_mm", "V_ms", "sigma_MPa", "T_K", "strain", "strain_rate", "damage"]
    seen = set()
    for path in staged.iterdir():
        if not _SHARD.fullmatch(path.name) or not path.is_file() or path.is_symlink():
            raise ValueError(f"Unexpected staging entry {path}")
        frame = pd.read_parquet(path)
        if frame.empty or set(frame) != set(inputs + outputs):
            raise ValueError(f"Empty or invalid schema in {path}")
        for col in frame:
            dtype = np.int32 if col == "material_id" else np.float32
            if frame[col].dtype != dtype or not np.isfinite(frame[col]).all():
                raise ValueError(f"Invalid {col} in {path}")
        seen.update(frame[inputs].drop_duplicates().itertuples(index=False, name=None))
    if seen != expected:
        raise ValueError("Missing or unexpected trajectories")


def _publish(root, pending, names):
    """Swap directories with rollback. Keep the marker and backups if rollback fails."""
    moves = []

    def move(source, dest):
        source.rename(dest)
        moves.append((source, dest))

    try:
        for name in names:
            live = root / name
            old = pending / "old" / name
            staged = pending / "new" / name
            if live.exists():
                move(live, old)
                for entry in list(old.iterdir()):
                    if not _SHARD.fullmatch(entry.name):
                        move(entry, staged / entry.name)
            move(staged, live)
        (pending / "PUBLISHED").touch(exist_ok=False)
    except BaseException:
        for source, dest in reversed(moves):
            dest.rename(source)
        raise


def main():
    parser = argparse.ArgumentParser(description="Generate PINN trajectory data.")
    parser.add_argument("--seed", type=int, default=42, help="Global random seed for reproducibility.")
    parser.add_argument("--n_samples", type=int, default=100_000, help="Number of trajectories to generate (default: 100000).")
    parser.add_argument("--splits", nargs="+", choices=("train", "val", "test"),
                        default=["train", "val", "test"], help="Splits to generate (default: train val test).")
    args = parser.parse_args()
    seed = args.seed
    n_total = args.n_samples
    target_splits = set(args.splits)
    if n_total <= 0:
        parser.error("--n_samples must be positive")

    print("=" * 60)
    print("  Stage 2: Intelligent Data Generation (LHS)")
    print("=" * 60)
    print(f"\nGenerating {n_total} trajectories across 5 dimensions with seed {seed}...")

    thicknesses, velocities, obliquities, temperatures, materials = sample_space(n_total, seed=seed)

    indices = np.arange(n_total)
    np.random.seed(seed)
    np.random.shuffle(indices)

    train_end = int(0.70 * n_total)
    val_end = int(0.85 * n_total)

    splits = {
        "train": indices[:train_end],
        "val": indices[train_end:val_end],
        "test": indices[val_end:]
    }

    active_splits = {k: v for k, v in splits.items() if k in target_splits}
    for name, indices in active_splits.items():
        if not len(indices):
            parser.error(f"Empty {name} split with --n_samples {n_total}")

    root = Path("pinn_data")
    pending = root / ".generation"
    # Exclusive creation also blocks a new run after an interrupted publication.
    try:
        pending.mkdir(parents=True)
    except FileExistsError as exc:
        raise FileExistsError(f"Active or interrupted generation. Inspect {pending} before retrying.") from exc

    old = pending / "old"
    try:
        old.mkdir()
        for name, idxs in active_splits.items():
            live = root / name
            if live.is_symlink() or (live.exists() and live.resolve() != root.resolve() / name):
                raise ValueError(f"Refusing to replace linked split {live}")
            for path in live.glob("*.parquet"):
                if not _SHARD.fullmatch(path.name) or not path.is_file() or path.is_symlink():
                    raise ValueError(f"Unmanaged Parquet file in split: {path}")

            staged = pending / "new" / name
            staged.mkdir(parents=True)
            print(f"Generating {name} ({len(idxs)} trajectories)")
            try:
                generate_pinn_data(
                    thicknesses_mm=thicknesses[idxs],
                    velocities_ms=velocities[idxs],
                    material_names=[materials[i] for i in idxs],
                    obliquities_deg=obliquities[idxs],
                    plate_temperatures_K=temperatures[idxs],
                    output_dir=str(staged),
                    n_collocation=15,
                    seed=seed
                )
                ids = {key: i for i, key in enumerate(MATERIALS)}
                expected = set(zip(
                    thicknesses[idxs].astype(np.float32),
                    velocities[idxs].astype(np.float32),
                    obliquities[idxs].astype(np.float32),
                    temperatures[idxs].astype(np.float32),
                    (ids[materials[i]] for i in idxs),
                    strict=True,
                ))
                _validate(staged, expected)
            except Exception as exc:
                raise RuntimeError(f"Failed generating {live}: {exc}") from exc

        _publish(root, pending, active_splits)
    except BaseException:
        # An unsuccessful rollback may have left the only copy of a split here.
        if old.is_dir() and not any(old.iterdir()):
            shutil.rmtree(pending)
        raise
    # Only discard generated files. Never recursively remove a former live directory.
    for split in old.iterdir():
        for path in split.iterdir():
            if _SHARD.fullmatch(path.name):
                path.unlink()
        split.rmdir()
    old.rmdir()
    (pending / "new").rmdir()
    (pending / "PUBLISHED").unlink()
    pending.rmdir()

    print("\n" + "=" * 60)
    print("  Data generation complete. No noise injected.")
    print("=" * 60)


if __name__ == "__main__":
    main()
