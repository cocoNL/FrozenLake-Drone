"""Train all core and bonus RL models reproducibly on CPU and save verified bundles.

Core models (required by course):
  1. 4x4_standard x deterministic x Q-Learning (stay_in_place)
  2. 4x4_standard x stochastic    x Q-Learning (stay_in_place)
  3. 8x8_standard x deterministic x Q-Learning (stay_in_place)
  4. 8x8_standard x stochastic    x Q-Learning (stay_in_place)

Bonus & comparison models (for Teammate D's analysis & Slide 37 bonus):
  5-8.  Value Iteration (exact MDP optimal ceiling) for all 4 standard combos
  9-12. SARSA & Double Q-Learning on 4x4/8x8 stochastic (+ deterministic)
  13-14. Course-PDF boundary rule (`resample_in_bounds`) Q-Learning & Value Iteration on 4x4 stochastic
  15-16. Weighted shortest-safe-path Q-Learning on 4x4_weighted & 8x8_weighted deterministic
"""

from __future__ import annotations

import json
from pathlib import Path

from frozenlake_drone.core import (
    BoundaryPolicy,
    ExecutionMode,
    GridMap,
    RewardConfig,
    repo_root,
)
from frozenlake_drone.rl import (
    TabularPolicy,
    TrainingConfig,
    evaluate_policy,
    recommended_training_config,
    save_model_bundle,
    train_tabular_agent,
)


def _train_and_save(
    models_dir: Path,
    model_id: str,
    map_name: str,
    mode: ExecutionMode,
    algorithm: str,
    boundary_policy: BoundaryPolicy = BoundaryPolicy.STAY_IN_PLACE,
    reward_config: RewardConfig | None = None,
    seed: int = 42,
    episodes_override: int | None = None,
    eval_episodes: int = 500,
) -> dict:
    grid_map = GridMap.load(map_name)
    rc = reward_config or RewardConfig()
    cfg = recommended_training_config(grid_map, mode, algorithm=algorithm, seed=seed, reward_config=rc)
    if episodes_override is not None and algorithm != "value_iteration":
        cfg = TrainingConfig(**{**cfg.to_dict(), "episodes": episodes_override})

    res = train_tabular_agent(
        grid_map=grid_map,
        mode=mode,
        boundary_policy=boundary_policy,
        reward_config=rc,
        config=cfg,
    )
    policy = TabularPolicy(res.q_table, algorithm=algorithm)
    n_eval = 20 if mode is ExecutionMode.DETERMINISTIC else eval_episodes
    summary, _ = evaluate_policy(
        policy=policy,
        grid_map=grid_map,
        mode=mode,
        boundary_policy=boundary_policy,
        reward_config=rc,
        num_episodes=n_eval,
        eval_seed=2026,
        model_id=model_id,
        training_time_sec=res.training_time_sec,
    )
    save_model_bundle(
        output_dir=models_dir,
        model_id=model_id,
        grid_map=grid_map,
        mode=mode,
        boundary_policy=boundary_policy,
        reward_config=rc,
        training_result=res,
        eval_summary=summary.to_dict(),
    )
    print(
        f"[{model_id:38s}] algo={algorithm:15s} mode={mode.value:13s} "
        f"bp={boundary_policy.value:18s} succ={summary.success_rate*100:5.1f}% "
        f"hole={summary.hole_rate*100:5.1f}% to={summary.timeout_rate*100:4.1f}% "
        f"steps(succ)={str(summary.mean_steps_success_only):>6s} time={res.training_time_sec:5.2f}s"
    )
    return summary.to_dict()


def main() -> None:
    models_dir = repo_root() / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    specs = [
        # --- 4 Core Required Q-Learning Models ---
        ("qlearning_4x4_det", "4x4_standard", ExecutionMode.DETERMINISTIC, "q_learning", BoundaryPolicy.STAY_IN_PLACE, RewardConfig(), 42, None),
        ("qlearning_4x4_stoch", "4x4_standard", ExecutionMode.STOCHASTIC, "q_learning", BoundaryPolicy.STAY_IN_PLACE, RewardConfig(), 42, None),
        ("qlearning_8x8_det", "8x8_standard", ExecutionMode.DETERMINISTIC, "q_learning", BoundaryPolicy.STAY_IN_PLACE, RewardConfig(), 42, None),
        ("qlearning_8x8_stoch", "8x8_standard", ExecutionMode.STOCHASTIC, "q_learning", BoundaryPolicy.STAY_IN_PLACE, RewardConfig(), 42, None),
        # --- Exact Value Iteration (DP Theoretical Ceiling) ---
        ("vi_4x4_det", "4x4_standard", ExecutionMode.DETERMINISTIC, "value_iteration", BoundaryPolicy.STAY_IN_PLACE, RewardConfig(), 42, None),
        ("vi_4x4_stoch", "4x4_standard", ExecutionMode.STOCHASTIC, "value_iteration", BoundaryPolicy.STAY_IN_PLACE, RewardConfig(), 42, None),
        ("vi_8x8_det", "8x8_standard", ExecutionMode.DETERMINISTIC, "value_iteration", BoundaryPolicy.STAY_IN_PLACE, RewardConfig(), 42, None),
        ("vi_8x8_stoch", "8x8_standard", ExecutionMode.STOCHASTIC, "value_iteration", BoundaryPolicy.STAY_IN_PLACE, RewardConfig(), 42, None),
        # --- Alternative RL Algorithms (SARSA & Double Q-Learning) ---
        ("sarsa_4x4_det", "4x4_standard", ExecutionMode.DETERMINISTIC, "sarsa", BoundaryPolicy.STAY_IN_PLACE, RewardConfig(), 42, None),
        ("sarsa_4x4_stoch", "4x4_standard", ExecutionMode.STOCHASTIC, "sarsa", BoundaryPolicy.STAY_IN_PLACE, RewardConfig(), 42, None),
        ("doubleq_4x4_stoch", "4x4_standard", ExecutionMode.STOCHASTIC, "double_q", BoundaryPolicy.STAY_IN_PLACE, RewardConfig(), 42, None),
        ("sarsa_8x8_det", "8x8_standard", ExecutionMode.DETERMINISTIC, "sarsa", BoundaryPolicy.STAY_IN_PLACE, RewardConfig(), 42, None),
        ("sarsa_8x8_stoch", "8x8_standard", ExecutionMode.STOCHASTIC, "sarsa", BoundaryPolicy.STAY_IN_PLACE, RewardConfig(), 42, None),
        ("doubleq_8x8_stoch", "8x8_standard", ExecutionMode.STOCHASTIC, "double_q", BoundaryPolicy.STAY_IN_PLACE, RewardConfig(), 42, None),
        # --- Course-PDF Boundary Policy (resample_in_bounds) Comparison ---
        ("qlearning_4x4_stoch_resample", "4x4_standard", ExecutionMode.STOCHASTIC, "q_learning", BoundaryPolicy.RESAMPLE_IN_BOUNDS, RewardConfig(), 42, None),
        ("vi_4x4_stoch_resample", "4x4_standard", ExecutionMode.STOCHASTIC, "value_iteration", BoundaryPolicy.RESAMPLE_IN_BOUNDS, RewardConfig(), 42, None),
        # --- Weighted Shortest-Safe-Path Extension (Slide 37 Bonus) ---
        (
            "qlearning_4x4_weighted_det",
            "4x4_weighted",
            ExecutionMode.DETERMINISTIC,
            "q_learning",
            BoundaryPolicy.STAY_IN_PLACE,
            RewardConfig(goal_reward=1.0, hole_penalty=-0.5, step_cost=0.02, use_cell_weights=True),
            42,
            4000,
        ),
        (
            "qlearning_8x8_weighted_det",
            "8x8_weighted",
            ExecutionMode.DETERMINISTIC,
            "q_learning",
            BoundaryPolicy.STAY_IN_PLACE,
            RewardConfig(goal_reward=1.0, hole_penalty=-0.5, step_cost=0.015, use_cell_weights=True),
            42,
            24000,
        ),
    ]

    summaries = []
    for spec in specs:
        summaries.append(_train_and_save(models_dir, *spec))

    manifest = models_dir / "manifest.json"
    manifest.write_text(json.dumps(summaries, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved {len(summaries)} verified model bundles to {models_dir}")


if __name__ == "__main__":
    main()
