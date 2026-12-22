"""Run standardized offline comparison experiments and export CSV/JSON datasets for Teammate D."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from frozenlake_drone.core import BoundaryPolicy, ExecutionMode, GridMap, repo_root
from frozenlake_drone.rl import (
    evaluate_policy,
    export_evaluation_results,
    list_model_bundles,
    load_model_bundle,
)


def main() -> None:
    root = repo_root()
    out_dir = root / "data" / "benchmarks"
    out_dir.mkdir(parents=True, exist_ok=True)

    bundles = list_model_bundles(root / "models")
    if not bundles:
        raise RuntimeError("No trained models found in models/. Run scripts/train_all.py first.")

    summary_rows: list[dict] = []

    # 1. Native evaluation of every saved model (500 independent episodes for stochastic, 50 for deterministic)
    for bundle in bundles:
        grid_map = GridMap.load(bundle.map_name)
        n_ep = 50 if bundle.mode is ExecutionMode.DETERMINISTIC else 500
        train_time = bundle.metadata.get("training", {}).get("training_time_sec")
        summary, ep_rows = evaluate_policy(
            policy=bundle.policy,
            grid_map=grid_map,
            mode=bundle.mode,
            boundary_policy=bundle.boundary_policy,
            reward_config=bundle.reward_config,
            num_episodes=n_ep,
            eval_seed=3000,
            model_id=bundle.model_id,
            training_time_sec=train_time,
        )
        export_evaluation_results(out_dir / "episodes", bundle.model_id, summary, ep_rows)
        row = summary.to_dict()
        row["experiment_group"] = "native"
        row["eval_label"] = bundle.model_id
        summary_rows.append(row)

    # 2. Cross-mode & cross-boundary diagnostic experiments (high-value material for D's analysis!)
    cross_experiments = [
        # What happens when a Deterministic Q-Learning policy is deployed directly in a Stochastic environment?
        ("cross_det4_in_stoch4", "qlearning_4x4_det", "4x4_standard", ExecutionMode.STOCHASTIC, BoundaryPolicy.STAY_IN_PLACE, 500),
        ("cross_det8_in_stoch8", "qlearning_8x8_det", "8x8_standard", ExecutionMode.STOCHASTIC, BoundaryPolicy.STAY_IN_PLACE, 500),
        # What happens when a stay_in_place trained policy is run under resample_in_bounds (boundary-rule mismatch)?
        ("cross_stay4_in_resample4", "qlearning_4x4_stoch", "4x4_standard", ExecutionMode.STOCHASTIC, BoundaryPolicy.RESAMPLE_IN_BOUNDS, 500),
        ("cross_resample4_in_stay4", "qlearning_4x4_stoch_resample", "4x4_standard", ExecutionMode.STOCHASTIC, BoundaryPolicy.STAY_IN_PLACE, 500),
    ]
    for label, model_id, map_name, mode, bp, n_ep in cross_experiments:
        bundle = load_model_bundle(model_id, root / "models")
        grid_map = GridMap.load(map_name)
        summary, ep_rows = evaluate_policy(
            policy=bundle.policy,
            grid_map=grid_map,
            mode=mode,
            boundary_policy=bp,
            reward_config=bundle.reward_config,
            num_episodes=n_ep,
            eval_seed=4000,
            model_id=model_id,
            training_time_sec=bundle.metadata.get("training", {}).get("training_time_sec"),
        )
        export_evaluation_results(out_dir / "episodes", label, summary, ep_rows)
        row = summary.to_dict()
        row["experiment_group"] = "cross_transfer"
        row["eval_label"] = label
        summary_rows.append(row)

    # Write master summary CSV & JSON
    master_json = out_dir / "benchmark_summary.json"
    master_json.write_text(json.dumps(summary_rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    master_csv = out_dir / "benchmark_summary.csv"
    csv_cols = [
        "eval_label",
        "experiment_group",
        "model_id",
        "algorithm",
        "map_name",
        "mode",
        "boundary_policy",
        "num_episodes",
        "eval_seed",
        "goal_count",
        "hole_count",
        "timeout_count",
        "success_rate",
        "hole_rate",
        "timeout_rate",
        "mean_reward",
        "std_reward",
        "mean_steps_all",
        "std_steps_all",
        "mean_steps_success_only",
        "std_steps_success_only",
        "min_steps_success_only",
        "max_steps_success_only",
        "mean_slips_all",
        "mean_boundary_blocks_all",
        "shortest_safe_path_length",
        "training_time_sec",
    ]
    with master_csv.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=csv_cols, extrasaction="ignore")
        writer.writeheader()
        for row in summary_rows:
            writer.writerow(row)

    print(f"Exported {len(summary_rows)} benchmark rows to {master_csv}")
    for r in summary_rows:
        print(
            f"  {r['eval_label']:32s} | succ={r['success_rate']*100:5.1f}% | "
            f"hole={r['hole_rate']*100:5.1f}% | to={r['timeout_rate']*100:4.1f}% | "
            f"steps_succ={str(r['mean_steps_success_only']):>6s} | steps_all={r['mean_steps_all']:6.2f}"
        )


if __name__ == "__main__":
    main()
