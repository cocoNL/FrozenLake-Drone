"""Verify exact parity between TransitionKernel and Gymnasium FrozenLake-v1."""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import pytest

from frozenlake_drone.core import (
    BoundaryPolicy,
    ExecutionMode,
    FrozenLakeGridEnv,
    GridMap,
    MapAction,
    TransitionKernel,
    build_gymnasium_reference_env,
)


@pytest.mark.parametrize("map_name", ["4x4_standard", "8x8_standard"])
@pytest.mark.parametrize("mode", [ExecutionMode.DETERMINISTIC, ExecutionMode.STOCHASTIC])
def test_exact_parity_with_gymnasium_p_matrix(map_name: str, mode: ExecutionMode):
    """TransitionKernel(stay_in_place) must match Gymnasium FrozenLake-v1 P[s][a] identically."""
    grid_map = GridMap.load(map_name)
    kernel = TransitionKernel(
        grid_map=grid_map,
        mode=mode,
        boundary_policy=BoundaryPolicy.STAY_IN_PLACE,
    )
    gym_env = build_gymnasium_reference_env(grid_map, mode)
    try:
        gym_p = gym_env.unwrapped.P  # type: ignore[attr-defined]
        for s in range(grid_map.num_states):
            for a in range(4):
                # Aggregate probabilities by (next_state, reward, terminated)
                ours: dict[tuple[int, float, bool], float] = defaultdict(float)
                for prob, out in kernel.transition_distribution(s, MapAction(a)):
                    ours[(out.next_state, round(out.reward, 6), out.terminated)] += prob

                theirs: dict[tuple[int, float, bool], float] = defaultdict(float)
                for prob, ns, rew, done in gym_p[s][a]:
                    theirs[(int(ns), round(float(rew), 6), bool(done))] += float(prob)

                assert set(ours.keys()) == set(theirs.keys()), f"Mismatch at s={s}, a={a}"
                for k in ours:
                    assert np.isclose(ours[k], theirs[k], atol=1e-9), f"Prob mismatch at s={s}, a={a}, k={k}"
    finally:
        gym_env.close()


def test_resample_in_bounds_never_goes_out_of_bounds_at_corner():
    grid_map = GridMap.load("4x4_standard")
    kernel = TransitionKernel(
        grid_map=grid_map,
        mode=ExecutionMode.STOCHASTIC,
        boundary_policy=BoundaryPolicy.RESAMPLE_IN_BOUNDS,
    )
    # At (0,0), intended DOWN(1) has slip candidates {LEFT(0), DOWN(1), RIGHT(2)}.
    # LEFT(0) is out of bounds -> only DOWN(1) and RIGHT(2) remain, each with exact prob 0.5.
    dist = kernel.transition_distribution(0, MapAction.DOWN)
    assert len(dist) == 2
    assert all(np.isclose(p, 0.5) for p, _ in dist)
    assert {o.executed_action for _, o in dist} == {MapAction.DOWN, MapAction.RIGHT}
    assert all(not o.boundary_blocked for _, o in dist)

    # Empirical sampling check
    rng = np.random.default_rng(12345)
    counts = {MapAction.DOWN: 0, MapAction.RIGHT: 0}
    resampled_total = 0
    for _ in range(2000):
        out = kernel.sample_transition(0, MapAction.DOWN, rng)
        assert not out.boundary_blocked
        counts[out.executed_action] += 1
        resampled_total += out.resampled_count
    assert abs(counts[MapAction.DOWN] / 2000 - 0.5) < 0.04
    assert resampled_total > 0


def test_stay_in_place_boundary_yields_zero_delta():
    grid_map = GridMap.load("4x4_standard")
    env = FrozenLakeGridEnv(
        grid_map=grid_map,
        mode=ExecutionMode.DETERMINISTIC,
        boundary_policy=BoundaryPolicy.STAY_IN_PLACE,
        seed=7,
    )
    s, _ = env.reset()
    assert s == 0
    ns, rew, terminated, truncated, info = env.step(int(MapAction.UP))
    assert ns == 0
    assert info["boundary_blocked"] is True
    assert info["outcome"].delta == (0, 0)
    assert not terminated and not truncated
