"""Model bundle serialization, reload verification, and environment compatibility checks."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import numpy as np

from frozenlake_drone.core import (
    BoundaryPolicy,
    ExecutionMode,
    GridMap,
    RewardConfig,
    repo_root,
)

from .agents import TabularPolicy, TrainingConfig, TrainingResult


class ModelCompatibilityError(ValueError):
    """Raised when a loaded model does not match the target map or transition semantics."""


@dataclass
class ModelBundle:
    """Self-describing saved model artifact (Q-table + full environment/training provenance)."""

    model_id: str
    policy: TabularPolicy
    metadata: dict[str, Any]
    bundle_dir: Path | None = None

    @property
    def map_name(self) -> str:
        return str(self.metadata["map"]["name"])

    @property
    def map_hash(self) -> str:
        return str(self.metadata["map"]["hash"])

    @property
    def mode(self) -> ExecutionMode:
        return ExecutionMode(self.metadata["mode"])

    @property
    def boundary_policy(self) -> BoundaryPolicy:
        return BoundaryPolicy(self.metadata["boundary_policy"])

    @property
    def algorithm(self) -> str:
        return str(self.metadata["algorithm"])

    @property
    def reward_config(self) -> RewardConfig:
        return RewardConfig.from_dict(self.metadata.get("reward_config"))

    def validate_compatibility(
        self,
        grid_map: GridMap,
        mode: ExecutionMode | None = None,
        boundary_policy: BoundaryPolicy | None = None,
        strict_mode: bool = True,
    ) -> list[str]:
        """Verify map hash, dimensions, mode, and boundary policy match."""
        warnings: list[str] = []
        if (grid_map.rows, grid_map.cols) != (
            int(self.metadata["map"]["rows"]),
            int(self.metadata["map"]["cols"]),
        ):
            raise ModelCompatibilityError(
                f"Grid shape mismatch: model expects {self.metadata['map']['rows']}x{self.metadata['map']['cols']}, "
                f"got {grid_map.rows}x{grid_map.cols}."
            )
        if grid_map.compute_hash() != self.map_hash:
            # Allow matching obstacle layout when only cell weights differ if non-strict,
            # otherwise raise hard error to prevent flying with wrong hole map!
            if grid_map.grid != self.metadata["map"]["grid"]:
                raise ModelCompatibilityError(
                    f"Map obstacle layout mismatch: model '{self.model_id}' trained on hash "
                    f"{self.map_hash} ({self.map_name}), target map is {grid_map.compute_hash()} ({grid_map.name})."
                )
            warnings.append(
                f"Map cell weights differ from training map ({self.map_name} vs {grid_map.name}); obstacle layout matches."
            )
        if mode is not None and ExecutionMode(mode) != self.mode:
            msg = f"Mode mismatch: model trained in '{self.mode.value}', running in '{ExecutionMode(mode).value}'."
            if strict_mode:
                raise ModelCompatibilityError(msg)
            warnings.append(msg)
        if boundary_policy is not None and BoundaryPolicy(boundary_policy) != self.boundary_policy:
            msg = (
                f"Boundary policy mismatch: model trained with '{self.boundary_policy.value}', "
                f"running with '{BoundaryPolicy(boundary_policy).value}'."
            )
            if strict_mode:
                raise ModelCompatibilityError(msg)
            warnings.append(msg)
        return warnings


def save_model_bundle(
    output_dir: str | Path,
    model_id: str,
    grid_map: GridMap,
    mode: ExecutionMode,
    boundary_policy: BoundaryPolicy,
    reward_config: RewardConfig,
    training_result: TrainingResult,
    eval_summary: dict[str, Any] | None = None,
) -> ModelBundle:
    """Save Q-table (.npz) and complete provenance metadata (.json) into output_dir/model_id/."""
    bundle_dir = Path(output_dir) / model_id
    bundle_dir.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(bundle_dir / "q_table.npz", q_table=training_result.q_table)
    metadata: dict[str, Any] = {
        "schema_version": "1.0",
        "model_id": model_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "algorithm": training_result.algorithm,
        "mode": ExecutionMode(mode).value,
        "is_slippery": ExecutionMode(mode).is_slippery,
        "boundary_policy": BoundaryPolicy(boundary_policy).value,
        "reward_config": reward_config.to_dict(),
        "map": {
            "name": grid_map.name,
            "display_name": grid_map.display_name,
            "rows": grid_map.rows,
            "cols": grid_map.cols,
            "grid": grid_map.grid,
            "cell_weights": grid_map.cell_weights,
            "hash": grid_map.compute_hash(),
            "shortest_safe_path_length": grid_map.shortest_safe_path_length(),
        },
        "training": {
            "config": training_result.config.to_dict(),
            "training_time_sec": round(training_result.training_time_sec, 4),
            "final_epsilon": round(training_result.final_epsilon, 5),
            "final_alpha": round(training_result.final_alpha, 5),
            "vi_iterations": training_result.vi_iterations,
            "vi_delta": training_result.vi_delta,
            "learning_curve": training_result.learning_curve,
        },
        "evaluation": eval_summary,
    }
    (bundle_dir / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return ModelBundle(
        model_id=model_id,
        policy=TabularPolicy(training_result.q_table, algorithm=training_result.algorithm),
        metadata=metadata,
        bundle_dir=bundle_dir,
    )


def load_model_bundle(path_or_id: str | Path, models_root: Path | None = None) -> ModelBundle:
    """Load a saved model bundle by directory path or model_id under models/."""
    p = Path(path_or_id)
    if p.is_file() and p.name in ("metadata.json", "q_table.npz"):
        bundle_dir = p.parent
    elif p.is_dir() and (p / "metadata.json").is_file():
        bundle_dir = p
    else:
        root = models_root or (repo_root() / "models")
        bundle_dir = root / str(path_or_id)
    if not (bundle_dir / "metadata.json").is_file() or not (bundle_dir / "q_table.npz").is_file():
        raise FileNotFoundError(f"Model bundle not found or incomplete at: {bundle_dir}")

    metadata = json.loads((bundle_dir / "metadata.json").read_text(encoding="utf-8"))
    with np.load(bundle_dir / "q_table.npz") as data:
        q_table = np.array(data["q_table"], dtype=np.float64)

    policy = TabularPolicy(q_table, algorithm=str(metadata.get("algorithm", "q_learning")))
    return ModelBundle(
        model_id=str(metadata.get("model_id", bundle_dir.name)),
        policy=policy,
        metadata=metadata,
        bundle_dir=bundle_dir,
    )


def list_model_bundles(models_root: Path | None = None) -> list[ModelBundle]:
    """List all valid saved model bundles under models/."""
    root = models_root or (repo_root() / "models")
    if not root.is_dir():
        return []
    bundles: list[ModelBundle] = []
    for child in sorted(root.iterdir()):
        if child.is_dir() and (child / "metadata.json").is_file() and (child / "q_table.npz").is_file():
            try:
                bundles.append(load_model_bundle(child))
            except Exception:
                continue
    return bundles
