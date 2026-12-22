"""Independent batch evaluator and CSV/JSON exporter for experiment analysis (Teammate D)."""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np

from frozenlake_drone.core import (
    BoundaryPolicy,
    EpisodeOutcome,
    ExecutionMode,
    FrozenLakeGridEnv,
    GridMap,
    RewardConfig,
)

from .agents import TabularPolicy


@dataclass
class EvalEpisodeRow:
    """One row in the per-episode evaluation CSV exported for Teammate D."""

    episode_idx: int
    seed: int
    map_name: str
    mode: str
    boundary_policy: str
    algorithm: str
    model_id: str
    outcome: str  # goal | hole | timeout
    reached_goal: bool
    fell_in_hole: bool
    timed_out: bool
    steps: int
    slip_count: int
    boundary_block_count: int
    resampled_count: int
    total_reward: float
    final_row: int
    final_col: int
    path_str: str


@dataclass
class EvaluationSummary:
    """Aggregated evaluation statistics distinguishing goal / hole / timeout and step scopes."""

    model_id: str
    algorithm: str
    map_name: str
    map_hash: str
    mode: str
    boundary_policy: str
    reward_config: dict[str, Any]
    num_episodes: int
    eval_seed: int
    max_steps: int
    goal_count: int
    hole_count: int
    timeout_count: int
    success_rate: float
    hole_rate: float
    timeout_rate: float
    mean_reward: float
    std_reward: float
    mean_steps_all: float
    std_steps_all: float
    mean_steps_success_only: float | None
    std_steps_success_only: float | None
    min_steps_success_only: int | None
    max_steps_success_only: int | None
    mean_slips_all: float
    mean_boundary_blocks_all: float
    shortest_safe_path_length: int | None
    training_time_sec: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def evaluate_policy(
    policy: TabularPolicy,
    grid_map: GridMap,
    mode: ExecutionMode,
    boundary_policy: BoundaryPolicy = BoundaryPolicy.STAY_IN_PLACE,
    reward_config: RewardConfig | None = None,
    num_episodes: int = 500,
    eval_seed: int = 2026,
    max_steps: int | None = None,
    model_id: str = "inline",
    training_time_sec: float | None = None,
) -> tuple[EvaluationSummary, list[EvalEpisodeRow]]:
    """Run independent greedy rollouts and compute complete statistical breakdown."""
    rc = reward_config or RewardConfig()
    steps_limit = int(max_steps) if max_steps is not None else grid_map.default_max_steps()
    env = FrozenLakeGridEnv(
        grid_map=grid_map,
        mode=mode,
        boundary_policy=boundary_policy,
        reward_config=rc,
        max_steps=steps_limit,
        seed=eval_seed,
    )

    rows: list[EvalEpisodeRow] = []
    rewards: list[float] = []
    all_steps: list[int] = []
    success_steps: list[int] = []
    slips_list: list[int] = []
    blocks_list: list[int] = []

    goal_count = 0
    hole_count = 0
    timeout_count = 0

    for ep_idx in range(num_episodes):
        ep_seed = eval_seed + ep_idx
        state, info = env.reset(seed=ep_seed)
        path = [info["pos"]]
        ep_reward = 0.0
        ep_steps = 0
        ep_slips = 0
        ep_blocks = 0
        ep_resamples = 0
        outcome = EpisodeOutcome.TIMEOUT

        while True:
            action = policy.select_action(state, rng=None, epsilon=0.0)
            next_state, reward, terminated, truncated, step_info = env.step(int(action))
            ep_reward += reward
            ep_steps += 1
            if step_info["slipped"]:
                ep_slips += 1
            if step_info["boundary_blocked"]:
                ep_blocks += 1
            ep_resamples += int(step_info["resampled_count"])
            path.append(step_info["pos"])
            state = next_state

            if terminated:
                if step_info["cell_type"] == "G":
                    outcome = EpisodeOutcome.GOAL
                    goal_count += 1
                    success_steps.append(ep_steps)
                else:
                    outcome = EpisodeOutcome.HOLE
                    hole_count += 1
                break
            if truncated:
                outcome = EpisodeOutcome.TIMEOUT
                timeout_count += 1
                break

        rewards.append(ep_reward)
        all_steps.append(ep_steps)
        slips_list.append(ep_slips)
        blocks_list.append(ep_blocks)

        final_r, final_c = path[-1]
        rows.append(
            EvalEpisodeRow(
                episode_idx=ep_idx,
                seed=ep_seed,
                map_name=grid_map.name,
                mode=ExecutionMode(mode).value,
                boundary_policy=BoundaryPolicy(boundary_policy).value,
                algorithm=policy.algorithm,
                model_id=model_id,
                outcome=outcome.value,
                reached_goal=(outcome is EpisodeOutcome.GOAL),
                fell_in_hole=(outcome is EpisodeOutcome.HOLE),
                timed_out=(outcome is EpisodeOutcome.TIMEOUT),
                steps=ep_steps,
                slip_count=ep_slips,
                boundary_block_count=ep_blocks,
                resampled_count=ep_resamples,
                total_reward=round(ep_reward, 6),
                final_row=final_r,
                final_col=final_c,
                path_str="->".join(f"({r},{c})" for r, c in path),
            )
        )

    n = max(1, num_episodes)
    summary = EvaluationSummary(
        model_id=model_id,
        algorithm=policy.algorithm,
        map_name=grid_map.name,
        map_hash=grid_map.compute_hash(),
        mode=ExecutionMode(mode).value,
        boundary_policy=BoundaryPolicy(boundary_policy).value,
        reward_config=rc.to_dict(),
        num_episodes=num_episodes,
        eval_seed=eval_seed,
        max_steps=steps_limit,
        goal_count=goal_count,
        hole_count=hole_count,
        timeout_count=timeout_count,
        success_rate=round(goal_count / n, 4),
        hole_rate=round(hole_count / n, 4),
        timeout_rate=round(timeout_count / n, 4),
        mean_reward=round(float(np.mean(rewards)), 5),
        std_reward=round(float(np.std(rewards)), 5),
        mean_steps_all=round(float(np.mean(all_steps)), 3),
        std_steps_all=round(float(np.std(all_steps)), 3),
        mean_steps_success_only=round(float(np.mean(success_steps)), 3) if success_steps else None,
        std_steps_success_only=round(float(np.std(success_steps)), 3) if success_steps else None,
        min_steps_success_only=int(min(success_steps)) if success_steps else None,
        max_steps_success_only=int(max(success_steps)) if success_steps else None,
        mean_slips_all=round(float(np.mean(slips_list)), 3),
        mean_boundary_blocks_all=round(float(np.mean(blocks_list)), 3),
        shortest_safe_path_length=grid_map.shortest_safe_path_length(),
        training_time_sec=round(training_time_sec, 4) if training_time_sec is not None else None,
    )
    return summary, rows


def export_evaluation_results(
    output_dir: str | Path,
    prefix: str,
    summary: EvaluationSummary,
    rows: list[EvalEpisodeRow],
) -> tuple[Path, Path]:
    """Export per-episode CSV and summary JSON for Teammate D's analysis pipeline."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    csv_path = out / f"{prefix}_episodes.csv"
    json_path = out / f"{prefix}_summary.json"

    fieldnames = list(EvalEpisodeRow.__dataclass_fields__.keys())
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(asdict(row))

    json_path.write_text(
        json.dumps(summary.to_dict(), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return csv_path, json_path
