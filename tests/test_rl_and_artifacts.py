"""Tests for tabular RL training, model bundle save/reload, compatibility checks, and evaluation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from frozenlake_drone.core import BoundaryPolicy, ExecutionMode, GridMap, RewardConfig
from frozenlake_drone.rl import (
    ModelCompatibilityError,
    TrainingConfig,
    evaluate_policy,
    export_evaluation_results,
    load_model_bundle,
    recommended_training_config,
    save_model_bundle,
    solve_value_iteration,
    train_tabular_agent,
)


def test_q_learning_4x4_deterministic_reproducible_and_optimal(tmp_path: Path):
    grid_map = GridMap.load("4x4_standard")
    cfg = recommended_training_config(grid_map, ExecutionMode.DETERMINISTIC, algorithm="q_learning", seed=42)
    res1 = train_tabular_agent(grid_map, ExecutionMode.DETERMINISTIC, config=cfg)
    res2 = train_tabular_agent(grid_map, ExecutionMode.DETERMINISTIC, config=cfg)
    assert np.allclose(res1.q_table, res2.q_table)

    bundle = save_model_bundle(
        tmp_path,
        "test_4x4_det",
        grid_map,
        ExecutionMode.DETERMINISTIC,
        BoundaryPolicy.STAY_IN_PLACE,
        RewardConfig(),
        res1,
    )
    reloaded = load_model_bundle(tmp_path / "test_4x4_det")
    assert np.allclose(reloaded.policy.q_table, bundle.policy.q_table)

    summary, rows = evaluate_policy(
        reloaded.policy,
        grid_map,
        ExecutionMode.DETERMINISTIC,
        num_episodes=20,
        eval_seed=100,
        model_id=reloaded.model_id,
    )
    assert summary.success_rate == 1.0
    assert summary.hole_count == 0
    assert summary.timeout_count == 0
    assert summary.mean_steps_success_only == 6.0
    assert len(rows) == 20

    csv_path, json_path = export_evaluation_results(tmp_path / "eval", "det4", summary, rows)
    assert csv_path.is_file() and json_path.is_file()


def test_q_learning_4x4_stochastic_converges_near_optimal():
    grid_map = GridMap.load("4x4_standard")
    vi = solve_value_iteration(grid_map, ExecutionMode.STOCHASTIC)
    vi_summary, _ = evaluate_policy(
        policy=__import__("frozenlake_drone.rl", fromlist=["TabularPolicy"]).TabularPolicy(vi.q_table, "value_iteration"),
        grid_map=grid_map,
        mode=ExecutionMode.STOCHASTIC,
        num_episodes=400,
        eval_seed=999,
    )
    assert vi_summary.success_rate >= 0.65

    cfg = TrainingConfig(algorithm="q_learning", episodes=20000, alpha=0.12, alpha_min=0.01, seed=42)
    q_res = train_tabular_agent(grid_map, ExecutionMode.STOCHASTIC, config=cfg)
    from frozenlake_drone.rl import TabularPolicy

    q_summary, _ = evaluate_policy(
        TabularPolicy(q_res.q_table, "q_learning"),
        grid_map,
        ExecutionMode.STOCHASTIC,
        num_episodes=400,
        eval_seed=999,
    )
    assert q_summary.success_rate >= 0.60
    assert q_summary.goal_count + q_summary.hole_count + q_summary.timeout_count == 400


def test_sarsa_and_double_q_run_cleanly():
    grid_map = GridMap.load("4x4_standard")
    for algo in ("sarsa", "double_q"):
        cfg = TrainingConfig(algorithm=algo, episodes=2500, alpha=0.2, seed=7)
        res = train_tabular_agent(grid_map, ExecutionMode.DETERMINISTIC, config=cfg)
        from frozenlake_drone.rl import TabularPolicy

        summary, _ = evaluate_policy(
            TabularPolicy(res.q_table, algo),
            grid_map,
            ExecutionMode.DETERMINISTIC,
            num_episodes=10,
            eval_seed=7,
        )
        assert summary.success_rate == 1.0


def test_model_compatibility_rejects_wrong_map_or_mode(tmp_path: Path):
    m4 = GridMap.load("4x4_standard")
    m8 = GridMap.load("8x8_standard")
    vi = solve_value_iteration(m4, ExecutionMode.DETERMINISTIC)
    bundle = save_model_bundle(
        tmp_path,
        "vi_4x4_det",
        m4,
        ExecutionMode.DETERMINISTIC,
        BoundaryPolicy.STAY_IN_PLACE,
        RewardConfig(),
        vi,
    )
    assert bundle.validate_compatibility(m4, ExecutionMode.DETERMINISTIC, BoundaryPolicy.STAY_IN_PLACE) == []
    with pytest.raises(ModelCompatibilityError):
        bundle.validate_compatibility(m8, ExecutionMode.DETERMINISTIC)
    with pytest.raises(ModelCompatibilityError):
        bundle.validate_compatibility(m4, ExecutionMode.STOCHASTIC, strict_mode=True)
    # Non-strict mode returns warning for cross-evaluation analysis
    warns = bundle.validate_compatibility(m4, ExecutionMode.STOCHASTIC, strict_mode=False)
    assert len(warns) == 1
