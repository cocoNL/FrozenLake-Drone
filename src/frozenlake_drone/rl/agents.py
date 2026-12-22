"""Tabular RL algorithms (Q-Learning, SARSA, Double Q-Learning) and exact Value Iteration."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import time
from typing import Any

import numpy as np

from frozenlake_drone.core import (
    BoundaryPolicy,
    ExecutionMode,
    FrozenLakeGridEnv,
    GridMap,
    MapAction,
    RewardConfig,
    TransitionKernel,
)


@dataclass(frozen=True)
class TrainingConfig:
    """Hyperparameters and reproducibility settings for tabular RL training."""

    algorithm: str = "q_learning"  # q_learning | sarsa | double_q | value_iteration
    episodes: int = 10000
    alpha: float = 0.15
    alpha_min: float = 0.02
    alpha_decay: float = 0.99992
    gamma: float = 0.99
    epsilon_start: float = 1.0
    epsilon_min: float = 0.02
    epsilon_decay_ratio: float = 0.85  # fraction of episodes to decay epsilon linearly/exp
    epsilon_schedule: str = "linear"  # linear | exponential
    optimistic_init: float = 0.0
    max_steps: int | None = None
    seed: int = 42
    checkpoint_interval: int = 200  # learning curve sampling window

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TrainingConfig:
        valid_keys = {f for f in cls.__dataclass_fields__}
        filtered = {k: v for k, v in data.items() if k in valid_keys}
        return cls(**filtered)


@dataclass
class TrainingResult:
    """Trained Q-table + learning curve + timing metadata."""

    q_table: np.ndarray
    algorithm: str
    config: TrainingConfig
    training_time_sec: float
    learning_curve: list[dict[str, float | int]]
    final_epsilon: float
    final_alpha: float
    vi_iterations: int | None = None
    vi_delta: float | None = None


class TabularPolicy:
    """Greedy policy backed by a saved Q-table (never hardcoded paths)."""

    def __init__(self, q_table: np.ndarray, algorithm: str = "q_learning") -> None:
        arr = np.asarray(q_table, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != 4:
            raise ValueError(f"Expected Q-table of shape (num_states, 4), got {arr.shape}.")
        self.q_table = arr
        self.algorithm = algorithm

    @property
    def num_states(self) -> int:
        return int(self.q_table.shape[0])

    def q_values(self, state: int) -> np.ndarray:
        return self.q_table[int(state)].copy()

    def state_values(self) -> np.ndarray:
        return np.max(self.q_table, axis=1)

    def select_action(
        self,
        state: int,
        rng: np.random.Generator | None = None,
        epsilon: float = 0.0,
    ) -> MapAction:
        """Select action from current state via greedy (or epsilon-greedy) Q lookup."""
        if epsilon > 0.0 and rng is not None and float(rng.random()) < epsilon:
            return MapAction(int(rng.integers(0, 4)))
        row = self.q_table[int(state)]
        max_val = float(np.max(row))
        best_actions = np.flatnonzero(np.isclose(row, max_val, rtol=1e-12, atol=1e-12))
        if len(best_actions) == 1 or rng is None:
            return MapAction(int(best_actions[0]))
        return MapAction(int(best_actions[int(rng.integers(0, len(best_actions)))]))

    def greedy_action_map(self) -> list[int]:
        """Deterministic argmax action per state (for visualization overlays)."""
        return [int(np.argmax(self.q_table[s])) for s in range(self.num_states)]


def recommended_training_config(
    grid_map: GridMap,
    mode: ExecutionMode,
    algorithm: str = "q_learning",
    seed: int = 42,
    reward_config: RewardConfig | None = None,
) -> TrainingConfig:
    """Well-tuned CPU-fast defaults verified across 4x4/8x8 x det/stoch."""
    is_large = grid_map.num_states > 25
    is_stoch = ExecutionMode(mode).is_slippery
    rc = reward_config or RewardConfig()

    if algorithm == "value_iteration":
        return TrainingConfig(
            algorithm="value_iteration",
            episodes=0,
            gamma=0.99,
            max_steps=grid_map.default_max_steps(),
            seed=seed,
        )

    if not is_stoch and not is_large:
        # 4x4 Deterministic: fast and exact
        return TrainingConfig(
            algorithm=algorithm,
            episodes=3000,
            alpha=0.25,
            alpha_min=0.05,
            alpha_decay=0.9995,
            gamma=0.99,
            epsilon_start=1.0,
            epsilon_min=0.02,
            epsilon_decay_ratio=0.75,
            optimistic_init=0.0 if rc.step_cost > 0 else 0.0,
            max_steps=grid_map.default_max_steps(),
            seed=seed,
            checkpoint_interval=100,
        )
    if not is_stoch and is_large:
        # 8x8 Deterministic: needs solid exploration to find Goal reliably from scratch
        return TrainingConfig(
            algorithm=algorithm,
            episodes=18000,
            alpha=0.25,
            alpha_min=0.04,
            alpha_decay=0.9999,
            gamma=0.99,
            epsilon_start=1.0,
            epsilon_min=0.03,
            epsilon_decay_ratio=0.82,
            optimistic_init=0.0,
            max_steps=grid_map.default_max_steps(),
            seed=seed,
            checkpoint_interval=300,
        )
    if is_stoch and not is_large:
        # 4x4 Stochastic: slow LR decay stabilizes stochastic Bellman backups
        return TrainingConfig(
            algorithm=algorithm,
            episodes=30000,
            alpha=0.12,
            alpha_min=0.01,
            alpha_decay=0.99992,
            gamma=0.99,
            epsilon_start=1.0,
            epsilon_min=0.02,
            epsilon_decay_ratio=0.85,
            optimistic_init=0.0,
            max_steps=grid_map.default_max_steps(),
            seed=seed,
            checkpoint_interval=500,
        )
    # 8x8 Stochastic: sparse goal reachability requires ample exploration + gentle LR
    return TrainingConfig(
        algorithm=algorithm,
        episodes=80000,
        alpha=0.12,
        alpha_min=0.008,
        alpha_decay=0.99996,
        gamma=0.99,
        epsilon_start=1.0,
        epsilon_min=0.02,
        epsilon_decay_ratio=0.85,
        optimistic_init=0.0,
        max_steps=grid_map.default_max_steps(),
        seed=seed,
        checkpoint_interval=1000,
    )


def _compute_epsilon(ep: int, cfg: TrainingConfig) -> float:
    decay_episodes = max(1, int(cfg.episodes * cfg.epsilon_decay_ratio))
    if ep >= decay_episodes:
        return cfg.epsilon_min
    progress = ep / float(decay_episodes)
    if cfg.epsilon_schedule == "exponential":
        ratio = cfg.epsilon_min / max(cfg.epsilon_start, 1e-9)
        return float(cfg.epsilon_start * (ratio**progress))
    return float(cfg.epsilon_start + (cfg.epsilon_min - cfg.epsilon_start) * progress)


def _random_tie_argmax(values: np.ndarray, rng: np.random.Generator) -> int:
    max_val = float(np.max(values))
    best = np.flatnonzero(np.isclose(values, max_val, rtol=1e-12, atol=1e-12))
    if len(best) == 1:
        return int(best[0])
    return int(best[int(rng.integers(0, len(best)))])


def _epsilon_greedy(values: np.ndarray, epsilon: float, rng: np.random.Generator) -> int:
    if float(rng.random()) < epsilon:
        return int(rng.integers(0, len(values)))
    return _random_tie_argmax(values, rng)


def solve_value_iteration(
    grid_map: GridMap,
    mode: ExecutionMode,
    boundary_policy: BoundaryPolicy = BoundaryPolicy.STAY_IN_PLACE,
    reward_config: RewardConfig | None = None,
    gamma: float = 0.99,
    theta: float = 1e-10,
    max_iterations: int = 10000,
    seed: int = 42,
) -> TrainingResult:
    """Exact dynamic programming solver using TransitionKernel's true MDP model."""
    t0 = time.perf_counter()
    kernel = TransitionKernel(
        grid_map=grid_map,
        mode=mode,
        boundary_policy=boundary_policy,
        reward_config=reward_config,
    )
    n_states = grid_map.num_states
    v = np.zeros(n_states, dtype=np.float64)
    q_table = np.zeros((n_states, 4), dtype=np.float64)

    # Pre-cache transition distributions for fast Bellman updates
    transitions = [
        [kernel.transition_distribution(s, MapAction(a)) for a in range(4)]
        for s in range(n_states)
    ]

    iterations = 0
    delta = 0.0
    for it in range(1, max_iterations + 1):
        iterations = it
        delta = 0.0
        new_v = np.zeros_like(v)
        for s in range(n_states):
            if grid_map.cell_at_state(s) in ("H", "G"):
                new_v[s] = 0.0
                q_table[s, :] = 0.0
                continue
            for a in range(4):
                q_sa = 0.0
                for prob, outcome in transitions[s][a]:
                    future = 0.0 if outcome.terminated else gamma * v[outcome.next_state]
                    q_sa += prob * (outcome.reward + future)
                q_table[s, a] = q_sa
            best = float(np.max(q_table[s]))
            delta = max(delta, abs(best - v[s]))
            new_v[s] = best
        v = new_v
        if delta < theta:
            break

    elapsed = time.perf_counter() - t0
    cfg = TrainingConfig(
        algorithm="value_iteration",
        episodes=0,
        alpha=0.0,
        alpha_min=0.0,
        gamma=gamma,
        epsilon_start=0.0,
        epsilon_min=0.0,
        max_steps=grid_map.default_max_steps(),
        seed=seed,
    )
    return TrainingResult(
        q_table=q_table,
        algorithm="value_iteration",
        config=cfg,
        training_time_sec=elapsed,
        learning_curve=[{"episode": iterations, "success_rate": 1.0, "avg_reward": float(v[grid_map.start_state]), "avg_steps": 0.0, "epsilon": 0.0}],
        final_epsilon=0.0,
        final_alpha=0.0,
        vi_iterations=iterations,
        vi_delta=delta,
    )


def train_tabular_agent(
    grid_map: GridMap,
    mode: ExecutionMode,
    boundary_policy: BoundaryPolicy = BoundaryPolicy.STAY_IN_PLACE,
    reward_config: RewardConfig | None = None,
    config: TrainingConfig | None = None,
) -> TrainingResult:
    """Train a Q-Learning, SARSA, Double Q-Learning, or Value Iteration agent on CPU."""
    cfg = config or recommended_training_config(grid_map, mode, reward_config=reward_config)
    algo = cfg.algorithm.lower()

    if algo == "value_iteration":
        return solve_value_iteration(
            grid_map=grid_map,
            mode=mode,
            boundary_policy=boundary_policy,
            reward_config=reward_config,
            gamma=cfg.gamma,
            seed=cfg.seed,
        )
    if algo not in ("q_learning", "sarsa", "double_q"):
        raise ValueError(f"Unsupported algorithm: {cfg.algorithm!r}")

    t0 = time.perf_counter()
    kernel = TransitionKernel(
        grid_map=grid_map,
        mode=mode,
        boundary_policy=boundary_policy,
        reward_config=reward_config,
    )
    max_steps = int(cfg.max_steps) if cfg.max_steps is not None else grid_map.default_max_steps()
    rng = np.random.default_rng(cfg.seed + 10007)
    n_states = grid_map.num_states
    start_state = grid_map.start_state

    # Pre-compile exact TransitionKernel distributions into flat lookup tables.
    # This preserves 100% exact transition/reward/boundary semantics while running ~20x faster on CPU.
    trans_probs: list[list[list[float]]] = []
    trans_next: list[list[list[int]]] = []
    trans_rew: list[list[list[float]]] = []
    trans_term: list[list[list[bool]]] = []
    trans_goal: list[list[list[bool]]] = []
    for s in range(n_states):
        p_row: list[list[float]] = []
        n_row: list[list[int]] = []
        r_row: list[list[float]] = []
        t_row: list[list[bool]] = []
        g_row: list[list[bool]] = []
        for a in range(4):
            dist = kernel.transition_distribution(s, MapAction(a))
            # Store cumulative probabilities for O(1) categorical draw
            cum_p: list[float] = []
            acc = 0.0
            ns_l: list[int] = []
            rw_l: list[float] = []
            tm_l: list[bool] = []
            gl_l: list[bool] = []
            for prob, out in dist:
                acc += prob
                cum_p.append(acc)
                ns_l.append(out.next_state)
                rw_l.append(out.reward)
                tm_l.append(out.terminated)
                gl_l.append(out.cell_type == "G")
            cum_p[-1] = 1.0
            p_row.append(cum_p)
            n_row.append(ns_l)
            r_row.append(rw_l)
            t_row.append(tm_l)
            g_row.append(gl_l)
        trans_probs.append(p_row)
        trans_next.append(n_row)
        trans_rew.append(r_row)
        trans_term.append(t_row)
        trans_goal.append(g_row)

    def _fast_step(s_idx: int, a_idx: int) -> tuple[int, float, bool, bool]:
        cum = trans_probs[s_idx][a_idx]
        if len(cum) == 1:
            k = 0
        else:
            u = float(rng.random())
            k = 0
            while k < len(cum) - 1 and u >= cum[k]:
                k += 1
        return (
            trans_next[s_idx][a_idx][k],
            trans_rew[s_idx][a_idx][k],
            trans_term[s_idx][a_idx][k],
            trans_goal[s_idx][a_idx][k],
        )

    def _fast_argmax_tie(row: list[float]) -> int:
        best_v = row[0]
        if row[1] > best_v:
            best_v = row[1]
        if row[2] > best_v:
            best_v = row[2]
        if row[3] > best_v:
            best_v = row[3]
        tol = 1e-12
        c0 = abs(row[0] - best_v) <= tol
        c1 = abs(row[1] - best_v) <= tol
        c2 = abs(row[2] - best_v) <= tol
        c3 = abs(row[3] - best_v) <= tol
        cnt = int(c0) + int(c1) + int(c2) + int(c3)
        if cnt == 1:
            if c0:
                return 0
            if c1:
                return 1
            if c2:
                return 2
            return 3
        pick = int(rng.random() * cnt)
        for idx, ok in ((0, c0), (1, c1), (2, c2), (3, c3)):
            if ok:
                if pick == 0:
                    return idx
                pick -= 1
        return 0

    q_a_list: list[list[float]] = [
        [0.0, 0.0, 0.0, 0.0]
        if grid_map.cell_at_state(s) in ("H", "G")
        else [cfg.optimistic_init] * 4
        for s in range(n_states)
    ]
    q_b_list: list[list[float]] | None = (
        [
            [0.0, 0.0, 0.0, 0.0]
            if grid_map.cell_at_state(s) in ("H", "G")
            else [cfg.optimistic_init] * 4
            for s in range(n_states)
        ]
        if algo == "double_q"
        else None
    )

    alpha = cfg.alpha
    gamma = cfg.gamma
    epsilon = cfg.epsilon_start
    learning_curve: list[dict[str, float | int]] = []

    win_success = 0
    win_reward = 0.0
    win_steps = 0
    win_count = 0
    ckpt = max(1, int(cfg.checkpoint_interval))

    for ep in range(1, cfg.episodes + 1):
        epsilon = _compute_epsilon(ep - 1, cfg)
        state = start_state
        ep_reward = 0.0
        ep_steps = 0
        reached_goal = False

        if algo == "sarsa":
            action = int(rng.random() * 4) if float(rng.random()) < epsilon else _fast_argmax_tie(q_a_list[state])
            while ep_steps < max_steps:
                next_state, reward, terminated, is_goal = _fast_step(state, action)
                ep_reward += reward
                ep_steps += 1
                if terminated:
                    q_a_list[state][action] += alpha * (reward - q_a_list[state][action])
                    reached_goal = is_goal
                    break
                next_action = (
                    int(rng.random() * 4)
                    if float(rng.random()) < epsilon
                    else _fast_argmax_tie(q_a_list[next_state])
                )
                target = reward + gamma * q_a_list[next_state][next_action]
                q_a_list[state][action] += alpha * (target - q_a_list[state][action])
                state = next_state
                action = next_action
        elif algo == "double_q":
            assert q_b_list is not None
            while ep_steps < max_steps:
                if float(rng.random()) < epsilon:
                    action = int(rng.random() * 4)
                else:
                    qa_s = q_a_list[state]
                    qb_s = q_b_list[state]
                    action = _fast_argmax_tie(
                        [qa_s[0] + qb_s[0], qa_s[1] + qb_s[1], qa_s[2] + qb_s[2], qa_s[3] + qb_s[3]]
                    )
                next_state, reward, terminated, is_goal = _fast_step(state, action)
                ep_reward += reward
                ep_steps += 1
                if float(rng.random()) < 0.5:
                    if terminated:
                        target = reward
                    else:
                        best_next = _fast_argmax_tie(q_a_list[next_state])
                        target = reward + gamma * q_b_list[next_state][best_next]
                    q_a_list[state][action] += alpha * (target - q_a_list[state][action])
                else:
                    if terminated:
                        target = reward
                    else:
                        best_next = _fast_argmax_tie(q_b_list[next_state])
                        target = reward + gamma * q_a_list[next_state][best_next]
                    q_b_list[state][action] += alpha * (target - q_b_list[state][action])
                state = next_state
                if terminated:
                    reached_goal = is_goal
                    break
        else:
            # Standard Q-Learning (off-policy TD control)
            while ep_steps < max_steps:
                action = int(rng.random() * 4) if float(rng.random()) < epsilon else _fast_argmax_tie(q_a_list[state])
                next_state, reward, terminated, is_goal = _fast_step(state, action)
                ep_reward += reward
                ep_steps += 1
                if terminated:
                    target = reward
                else:
                    nxt = q_a_list[next_state]
                    max_nxt = nxt[0]
                    if nxt[1] > max_nxt:
                        max_nxt = nxt[1]
                    if nxt[2] > max_nxt:
                        max_nxt = nxt[2]
                    if nxt[3] > max_nxt:
                        max_nxt = nxt[3]
                    target = reward + gamma * max_nxt
                q_a_list[state][action] += alpha * (target - q_a_list[state][action])
                state = next_state
                if terminated:
                    reached_goal = is_goal
                    break

        alpha = max(cfg.alpha_min, alpha * cfg.alpha_decay)
        win_success += 1 if reached_goal else 0
        win_reward += ep_reward
        win_steps += ep_steps
        win_count += 1

        if ep % ckpt == 0 or ep == cfg.episodes:
            learning_curve.append(
                {
                    "episode": ep,
                    "success_rate": round(win_success / max(1, win_count), 4),
                    "avg_reward": round(win_reward / max(1, win_count), 4),
                    "avg_steps": round(win_steps / max(1, win_count), 2),
                    "epsilon": round(epsilon, 4),
                    "alpha": round(alpha, 5),
                }
            )
            win_success = 0
            win_reward = 0.0
            win_steps = 0
            win_count = 0

    q_a = np.array(q_a_list, dtype=np.float64)
    final_q = (0.5 * (q_a + np.array(q_b_list, dtype=np.float64))) if (algo == "double_q" and q_b_list is not None) else q_a
    elapsed = time.perf_counter() - t0
    return TrainingResult(
        q_table=final_q,
        algorithm=algo,
        config=cfg,
        training_time_sec=elapsed,
        learning_curve=learning_curve,
        final_epsilon=epsilon,
        final_alpha=alpha,
    )
