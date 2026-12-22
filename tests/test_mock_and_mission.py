"""End-to-end offline tests for MissionRunner + MockDroneController state consistency & edge cases."""

from __future__ import annotations

from pathlib import Path

import pytest

from frozenlake_drone.core import (
    ActionStatus,
    ArenaConfig,
    BodyDirection,
    BoundaryPolicy,
    EpisodeOutcome,
    ExecutionMode,
    GridMap,
    PositionSource,
)
from frozenlake_drone.drone import FaultSpec, MockDroneController
from frozenlake_drone.mission import MissionRunner
from frozenlake_drone.rl import TabularPolicy, solve_value_iteration


def _vi_policy(map_name: str, mode: ExecutionMode, bp: BoundaryPolicy = BoundaryPolicy.STAY_IN_PLACE) -> tuple[GridMap, TabularPolicy]:
    gmap = GridMap.load(map_name)
    res = solve_value_iteration(gmap, mode, boundary_policy=bp)
    return gmap, TabularPolicy(res.q_table, algorithm="value_iteration")


@pytest.mark.parametrize("map_name,expected_steps", [("4x4_standard", 6), ("8x8_standard", 14)])
def test_deterministic_mission_reaches_goal_and_lands(map_name: str, expected_steps: int, tmp_path: Path):
    gmap, policy = _vi_policy(map_name, ExecutionMode.DETERMINISTIC)
    ctrl = MockDroneController(grid_map=gmap, step_delay_sec=0.0)
    runner = MissionRunner(gmap, policy, ctrl, mode=ExecutionMode.DETERMINISTIC, seed=42)

    ep = runner.run_to_completion()
    assert ep.outcome == EpisodeOutcome.GOAL.value
    assert ep.total_steps == expected_steps
    assert ep.slip_count == 0
    assert ep.trajectory[0] == [0, 0]
    assert ep.trajectory[-1] == [gmap.rows - 1, gmap.cols - 1]
    assert runner.in_air is False
    assert runner.connected is False
    assert ctrl.command_history[-2]["command"] == "land"
    assert all(st.position_source == PositionSource.DEAD_RECKONING.value for st in ep.steps)

    saved = runner.export_episode_json(tmp_path / "ep.json")
    assert saved.is_file()


def test_stochastic_mission_handles_slips_and_boundary_hold_without_out_of_bounds_move():
    gmap, policy = _vi_policy("4x4_standard", ExecutionMode.STOCHASTIC, BoundaryPolicy.STAY_IN_PLACE)
    saw_slip = False
    saw_boundary_hold = False
    outcomes = {"goal": 0, "hole": 0, "timeout": 0}

    for seed in range(30):
        ctrl = MockDroneController(grid_map=gmap, step_delay_sec=0.0)
        runner = MissionRunner(
            gmap,
            policy,
            ctrl,
            mode=ExecutionMode.STOCHASTIC,
            boundary_policy=BoundaryPolicy.STAY_IN_PLACE,
            seed=100 + seed,
        )
        ep = runner.run_to_completion()
        assert ep.outcome in outcomes
        outcomes[ep.outcome] += 1
        for st in ep.steps:
            if st.slipped:
                saw_slip = True
            if st.boundary_blocked:
                saw_boundary_hold = True
                assert st.body_direction == BodyDirection.HOLD.value
                assert st.protocol_dir is None
                assert st.action_status == ActionStatus.HELD_IN_PLACE.value
                assert st.prev_pos == st.next_pos

    assert saw_slip, "Expected at least one stochastic slip across 30 episodes"
    assert saw_boundary_hold, "Expected at least one boundary-hold step without sending move command"
    assert outcomes["goal"] > 0


def test_timeout_fault_pauses_as_uncertain_and_blocks_until_operator_confirm():
    gmap, policy = _vi_policy("4x4_standard", ExecutionMode.DETERMINISTIC)
    ctrl = MockDroneController(grid_map=gmap, step_delay_sec=0.0)
    ctrl.schedule_fault(FaultSpec(fault_type="timeout", at_move_index=2))
    runner = MissionRunner(gmap, policy, ctrl, mode=ExecutionMode.DETERMINISTIC, seed=42)

    assert runner.start().status == ActionStatus.SUCCESS
    st1 = runner.step_once()
    assert st1.action_status == ActionStatus.SUCCESS.value
    pos_after_1 = tuple(st1.next_pos)

    st2 = runner.step_once()
    assert st2.action_status == ActionStatus.TIMEOUT.value
    assert runner.outcome == EpisodeOutcome.PAUSED
    assert runner.position_source == PositionSource.UNCERTAIN
    assert runner.position_uncertain is True
    # Position must NOT blindly advance on timeout!
    assert runner.current_pos == pos_after_1
    assert runner.pending_expected_pos is not None

    # Blindly calling step_once() while paused MUST fail!
    with pytest.raises(RuntimeError):
        runner.step_once()

    # Operator inspects drone visually, confirms it actually reached pending_expected_pos, then resumes!
    exp_r, exp_c = runner.pending_expected_pos
    runner.confirm_position(exp_r, exp_c, note="现场目视确认已到达")
    assert runner.outcome == EpisodeOutcome.RUNNING
    assert runner.position_source == PositionSource.OPERATOR_CONFIRMED
    assert runner.position_uncertain is False

    # Continue cleanly to Goal!
    while runner.outcome == EpisodeOutcome.RUNNING:
        runner.step_once()
    assert runner.outcome == EpisodeOutcome.GOAL
    assert runner.in_air is False


def test_failed_before_send_keeps_known_pos_but_pauses_and_allows_safe_abort():
    gmap, policy = _vi_policy("4x4_standard", ExecutionMode.DETERMINISTIC)
    ctrl = MockDroneController(grid_map=gmap, step_delay_sec=0.0)
    ctrl.schedule_fault(FaultSpec(fault_type="failed_before_send", at_move_index=1))
    runner = MissionRunner(gmap, policy, ctrl, mode=ExecutionMode.DETERMINISTIC, seed=42)

    assert runner.start().status == ActionStatus.SUCCESS
    st1 = runner.step_once()
    assert st1.action_status == ActionStatus.FAILED.value
    assert runner.outcome == EpisodeOutcome.PAUSED
    assert runner.position_uncertain is False
    assert runner.current_pos == (0, 0)

    runner.abort_and_land("链路异常，决定安全降落")
    assert runner.outcome == EpisodeOutcome.ABORTED
    assert runner.in_air is False
    assert runner.connected is False


def test_aborted_command_immediately_lands_and_marks_aborted():
    gmap, policy = _vi_policy("4x4_standard", ExecutionMode.DETERMINISTIC)
    ctrl = MockDroneController(grid_map=gmap, step_delay_sec=0.0)
    ctrl.schedule_fault(FaultSpec(fault_type="aborted", at_move_index=1))
    runner = MissionRunner(gmap, policy, ctrl, mode=ExecutionMode.DETERMINISTIC, seed=42)

    ep = runner.run_to_completion()
    assert ep.outcome == EpisodeOutcome.ABORTED.value
    assert runner.position_source == PositionSource.UNCERTAIN
    assert runner.in_air is False
    assert runner.connected is False


def test_apriltag_verified_and_mismatch_pause_flow():
    base = GridMap.load("4x4_standard")
    tagged_map = GridMap(
        name=base.name,
        grid=base.grid,
        tag_map={100 + s: base.state_to_pos(s) for s in range(base.num_states)},
    )
    arena = ArenaConfig()
    arena.apriltag.enabled = True
    arena.apriltag.pause_on_mismatch = True

    res = solve_value_iteration(tagged_map, ExecutionMode.DETERMINISTIC)
    policy = TabularPolicy(res.q_table, "value_iteration")

    ctrl = MockDroneController(arena_config=arena, grid_map=tagged_map, step_delay_sec=0.0)
    # Step 1 matches AprilTag; Step 2 injects mismatch tag 102 -> (0, 2)
    ctrl.schedule_fault(FaultSpec(fault_type="apriltag_mismatch", at_move_index=2, custom_tag_id=102))

    runner = MissionRunner(tagged_map, policy, ctrl, arena_config=arena, mode=ExecutionMode.DETERMINISTIC, seed=42)
    assert runner.start().status == ActionStatus.SUCCESS

    st1 = runner.step_once()
    assert st1.position_source == PositionSource.APRILTAG_VERIFIED.value
    assert st1.apriltag_matched is True

    st2 = runner.step_once()
    assert st2.position_source == PositionSource.APRILTAG_MISMATCH.value
    assert st2.apriltag_matched is False
    assert st2.apriltag_id == 102
    assert runner.outcome == EpisodeOutcome.PAUSED
    assert runner.pending_apriltag_pos == (0, 2)

    # Confirm actual cell (0,2) and let policy replan from (0,2) to Goal!
    runner.confirm_position(0, 2, note="以 AprilTag 位置为准重规划")
    assert runner.current_pos == (0, 2)
    while runner.outcome == EpisodeOutcome.RUNNING:
        runner.step_once()
    assert runner.outcome == EpisodeOutcome.GOAL
