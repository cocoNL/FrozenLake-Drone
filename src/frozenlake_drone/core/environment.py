"""Unified FrozenLake transition kernel and Gymnasium-compatible environment.

Design invariant (single source of stochasticity):
- Both RL training/evaluation AND simulated/real drone mission execution draw random
  slips exclusively through `TransitionKernel`.
- Standard `stay_in_place` boundary policy matches `gymnasium.make("FrozenLake-v1")`
  transition probabilities 100% identically while safely sending HOLD (0 displacement)
  to the drone whenever a move hits the arena perimeter.
- Optional `resample_in_bounds` boundary policy reproduces the Week 16 course PDF
  resampling semantics consistently across training, evaluation, and flight.
"""

from __future__ import annotations

from typing import Any

import gymnasium as gym
from gymnasium import spaces
import numpy as np

from .maps import GridMap
from .types import BoundaryPolicy, ExecutionMode, MapAction, RewardConfig, TransitionOutcome


class TransitionKernel:
    """Single source of truth for FrozenLake state transitions, slip dynamics, and rewards."""

    def __init__(
        self,
        grid_map: GridMap,
        mode: ExecutionMode = ExecutionMode.DETERMINISTIC,
        boundary_policy: BoundaryPolicy = BoundaryPolicy.STAY_IN_PLACE,
        reward_config: RewardConfig | None = None,
    ) -> None:
        self.grid_map = grid_map
        self.mode = ExecutionMode(mode)
        self.boundary_policy = BoundaryPolicy(boundary_policy)
        self.reward_config = reward_config or RewardConfig()

    def _compute_step_result(
        self,
        prev_state: int,
        intended: MapAction,
        executed: MapAction,
        resampled_count: int = 0,
    ) -> TransitionOutcome:
        r, c = self.grid_map.state_to_pos(prev_state)
        dr, dc = executed.delta
        nr, nc = r + dr, c + dc
        if self.grid_map.in_bounds(nr, nc):
            boundary_blocked = False
            next_r, next_c = nr, nc
            delta = (dr, dc)
        else:
            boundary_blocked = True
            next_r, next_c = r, c
            delta = (0, 0)

        next_state = self.grid_map.pos_to_state(next_r, next_c)
        cell_type = self.grid_map.cell_at(next_r, next_c)
        terminated = cell_type in ("H", "G")
        reward = self._compute_reward(next_r, next_c, cell_type)

        return TransitionOutcome(
            prev_state=prev_state,
            prev_pos=(r, c),
            intended_action=intended,
            executed_action=executed,
            slipped=(executed != intended),
            boundary_blocked=boundary_blocked,
            resampled_count=resampled_count,
            next_state=next_state,
            next_pos=(next_r, next_c),
            delta=delta,
            cell_type=cell_type,
            reward=reward,
            terminated=terminated,
        )

    def _compute_reward(self, row: int, col: int, cell_type: str) -> float:
        rc = self.reward_config
        if cell_type == "G":
            return float(rc.goal_reward)
        if cell_type == "H":
            return float(rc.hole_penalty)
        if rc.step_cost == 0.0:
            return 0.0
        weight = self.grid_map.weight_at(row, col) if rc.use_cell_weights else 1.0
        return -float(rc.step_cost) * weight

    def transition_distribution(
        self, state: int, intended_action: MapAction | int
    ) -> list[tuple[float, TransitionOutcome]]:
        """Exact transition probability distribution P(outcome | state, intended_action)."""
        intended = MapAction(intended_action)
        r, c = self.grid_map.state_to_pos(state)
        current_cell = self.grid_map.cell_at(r, c)
        if current_cell in ("H", "G"):
            return [
                (
                    1.0,
                    TransitionOutcome(
                        prev_state=state,
                        prev_pos=(r, c),
                        intended_action=intended,
                        executed_action=intended,
                        slipped=False,
                        boundary_blocked=False,
                        resampled_count=0,
                        next_state=state,
                        next_pos=(r, c),
                        delta=(0, 0),
                        cell_type=current_cell,
                        reward=0.0,
                        terminated=True,
                    ),
                )
            ]

        candidates: tuple[MapAction, ...] = (
            intended.slip_candidates() if self.mode.is_slippery else (intended,)
        )

        if self.boundary_policy is BoundaryPolicy.RESAMPLE_IN_BOUNDS:
            in_bound_candidates = [
                cand
                for cand in candidates
                if self.grid_map.in_bounds(r + cand.delta[0], c + cand.delta[1])
            ]
            if in_bound_candidates:
                prob = 1.0 / len(in_bound_candidates)
                return [
                    (prob, self._compute_step_result(state, intended, cand, resampled_count=0))
                    for cand in in_bound_candidates
                ]

        prob = 1.0 / len(candidates)
        return [
            (prob, self._compute_step_result(state, intended, cand, resampled_count=0))
            for cand in candidates
        ]

    def sample_transition(
        self,
        state: int,
        intended_action: MapAction | int,
        rng: np.random.Generator,
    ) -> TransitionOutcome:
        """Draw a single transition outcome (single source of randomness)."""
        intended = MapAction(intended_action)
        r, c = self.grid_map.state_to_pos(state)
        current_cell = self.grid_map.cell_at(r, c)
        if current_cell in ("H", "G"):
            return self.transition_distribution(state, intended)[0][1]

        if not self.mode.is_slippery:
            return self._compute_step_result(state, intended, intended, resampled_count=0)

        candidates = intended.slip_candidates()
        if self.boundary_policy is BoundaryPolicy.STAY_IN_PLACE:
            idx = int(rng.integers(0, len(candidates)))
            executed = candidates[idx]
            return self._compute_step_result(state, intended, executed, resampled_count=0)

        # BoundaryPolicy.RESAMPLE_IN_BOUNDS: matches Week 16 PDF boundary rejection loop.
        has_valid = any(self.grid_map.in_bounds(r + ca.delta[0], c + ca.delta[1]) for ca in candidates)
        if not has_valid:
            idx = int(rng.integers(0, len(candidates)))
            return self._compute_step_result(state, intended, candidates[idx], resampled_count=0)

        resampled = 0
        while True:
            idx = int(rng.integers(0, len(candidates)))
            executed = candidates[idx]
            dr, dc = executed.delta
            if self.grid_map.in_bounds(r + dr, c + dc):
                return self._compute_step_result(
                    state, intended, executed, resampled_count=resampled
                )
            resampled += 1


class FrozenLakeGridEnv(gym.Env[int, int]):
    """Gymnasium-compatible FrozenLake environment backed by TransitionKernel."""

    metadata = {"render_modes": ["ansi"]}

    def __init__(
        self,
        grid_map: GridMap,
        mode: ExecutionMode = ExecutionMode.DETERMINISTIC,
        boundary_policy: BoundaryPolicy = BoundaryPolicy.STAY_IN_PLACE,
        reward_config: RewardConfig | None = None,
        max_steps: int | None = None,
        seed: int | None = None,
    ) -> None:
        super().__init__()
        self.grid_map = grid_map
        self.kernel = TransitionKernel(
            grid_map=grid_map,
            mode=mode,
            boundary_policy=boundary_policy,
            reward_config=reward_config,
        )
        self.max_steps = int(max_steps) if max_steps is not None else grid_map.default_max_steps()
        self.action_space = spaces.Discrete(4)
        self.observation_space = spaces.Discrete(grid_map.num_states)
        self._rng = np.random.default_rng(seed)
        self.state: int = grid_map.start_state
        self.step_count: int = 0

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[int, dict[str, Any]]:
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self.state = self.grid_map.start_state
        self.step_count = 0
        return self.state, {"pos": self.grid_map.state_to_pos(self.state)}

    def step(self, action: int) -> tuple[int, float, bool, bool, dict[str, Any]]:
        outcome = self.kernel.sample_transition(self.state, MapAction(action), self._rng)
        self.state = outcome.next_state
        self.step_count += 1
        truncated = (not outcome.terminated) and (self.step_count >= self.max_steps)
        info: dict[str, Any] = {
            "outcome": outcome,
            "intended_action": int(outcome.intended_action),
            "executed_action": int(outcome.executed_action),
            "slipped": outcome.slipped,
            "boundary_blocked": outcome.boundary_blocked,
            "resampled_count": outcome.resampled_count,
            "pos": outcome.next_pos,
            "cell_type": outcome.cell_type,
        }
        return outcome.next_state, outcome.reward, outcome.terminated, truncated, info

    def render(self) -> str:
        r_cur, c_cur = self.grid_map.state_to_pos(self.state)
        lines: list[str] = []
        for r, row in enumerate(self.grid_map.grid):
            chars = [f"[{ch}]" if (r, c) == (r_cur, c_cur) else f" {ch} " for c, ch in enumerate(row)]
            lines.append("".join(chars))
        return "\n".join(lines)


def build_gymnasium_reference_env(
    grid_map: GridMap,
    mode: ExecutionMode,
    max_steps: int | None = None,
) -> gym.Env[int, int]:
    """Create official Gymnasium FrozenLake-v1 instance for parity verification."""
    return gym.make(
        "FrozenLake-v1",
        desc=grid_map.grid,
        is_slippery=mode.is_slippery,
        max_episode_steps=max_steps or grid_map.default_max_steps(),
    )
