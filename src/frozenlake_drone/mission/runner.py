"""Unified closed-loop MissionRunner shared by CLI, Web UI, Mock tests, and real flight."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import threading
import uuid
from typing import Any, Callable

import numpy as np

from frozenlake_drone.core import (
    ActionStatus,
    ArenaConfig,
    BodyDirection,
    BoundaryPolicy,
    CommandResult,
    EpisodeOutcome,
    EpisodeRecord,
    ExecutionMode,
    GridMap,
    MapAction,
    PositionSource,
    RewardConfig,
    StepRecord,
    TransitionKernel,
)
from frozenlake_drone.drone import AprilTagVerifier, DroneController
from frozenlake_drone.rl import ModelBundle, TabularPolicy


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class MissionRunner:
    """Closed-loop policy -> single-point transition -> controller -> state/position tracker."""

    def __init__(
        self,
        grid_map: GridMap,
        policy: TabularPolicy,
        controller: DroneController,
        arena_config: ArenaConfig | None = None,
        mode: ExecutionMode = ExecutionMode.DETERMINISTIC,
        boundary_policy: BoundaryPolicy = BoundaryPolicy.STAY_IN_PLACE,
        reward_config: RewardConfig | None = None,
        max_steps: int | None = None,
        seed: int | None = None,
        model_id: str | None = None,
        on_event: Callable[[str, dict[str, Any]], None] | None = None,
    ) -> None:
        self.grid_map = grid_map
        self.policy = policy
        self.controller = controller
        self.arena = arena_config or ArenaConfig()
        self.mode = ExecutionMode(mode)
        self.boundary_policy = BoundaryPolicy(boundary_policy)
        self.reward_config = reward_config or RewardConfig()
        self.max_steps = int(max_steps) if max_steps is not None else grid_map.default_max_steps()
        self.seed = seed
        self.model_id = model_id
        self._on_event = on_event

        self.kernel = TransitionKernel(
            grid_map=grid_map,
            mode=self.mode,
            boundary_policy=self.boundary_policy,
            reward_config=self.reward_config,
        )
        self.apriltag_verifier = AprilTagVerifier(grid_map=grid_map, config=self.arena.apriltag)
        self._rng = np.random.default_rng(seed)
        self._lock = threading.RLock()

        # Mission state
        self.episode_id: str = ""
        self.current_state: int = grid_map.start_state
        self.current_pos: tuple[int, int] = grid_map.start_pos
        self.position_source: PositionSource = PositionSource.START
        self.position_uncertain: bool = False
        self.outcome: EpisodeOutcome = EpisodeOutcome.RUNNING
        self.paused_reason: str | None = None
        self.pending_expected_pos: tuple[int, int] | None = None
        self.pending_apriltag_pos: tuple[int, int] | None = None

        self.step_count: int = 0
        self.slip_count: int = 0
        self.boundary_block_count: int = 0
        self.cumulative_reward: float = 0.0
        self.trajectory: list[list[int]] = []
        self.steps: list[StepRecord] = []
        self.started_at: str = ""
        self.finished_at: str | None = None
        self.in_air: bool = False
        self.connected: bool = False
        self.initialized: bool = False
        self.last_command_result: CommandResult | None = None
        self.notes: str = ""

    @classmethod
    def from_model_bundle(
        cls,
        bundle: ModelBundle,
        controller: DroneController,
        grid_map: GridMap | None = None,
        arena_config: ArenaConfig | None = None,
        mode: ExecutionMode | None = None,
        boundary_policy: BoundaryPolicy | None = None,
        max_steps: int | None = None,
        seed: int | None = None,
        strict_compatibility: bool = True,
        on_event: Callable[[str, dict[str, Any]], None] | None = None,
    ) -> MissionRunner:
        target_map = grid_map or GridMap.from_dict(bundle.metadata["map"])
        target_mode = ExecutionMode(mode) if mode is not None else bundle.mode
        target_bp = BoundaryPolicy(boundary_policy) if boundary_policy is not None else bundle.boundary_policy
        bundle.validate_compatibility(
            target_map,
            mode=target_mode,
            boundary_policy=target_bp,
            strict_mode=strict_compatibility,
        )
        return cls(
            grid_map=target_map,
            policy=bundle.policy,
            controller=controller,
            arena_config=arena_config,
            mode=target_mode,
            boundary_policy=target_bp,
            reward_config=bundle.reward_config,
            max_steps=max_steps,
            seed=seed,
            model_id=bundle.model_id,
            on_event=on_event,
        )

    def _emit(self, event_type: str) -> None:
        if self._on_event is not None:
            try:
                self._on_event(event_type, self.get_snapshot())
            except Exception:
                pass

    def _sync_mock_pos_if_supported(self, pos: tuple[int, int]) -> None:
        sync_fn = getattr(self.controller, "sync_grid_position", None)
        if callable(sync_fn):
            sync_fn(pos[0], pos[1])

    def start(self) -> CommandResult:
        """Connect, run preflight check, optionally enable vision, set speed, and takeoff."""
        with self._lock:
            self.episode_id = f"ep_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
            self.started_at = _utc_now()
            self.finished_at = None
            self.current_state = self.grid_map.start_state
            self.current_pos = self.grid_map.start_pos
            self.position_source = PositionSource.START
            self.position_uncertain = False
            self.outcome = EpisodeOutcome.RUNNING
            self.paused_reason = None
            self.pending_expected_pos = None
            self.pending_apriltag_pos = None
            self.step_count = 0
            self.slip_count = 0
            self.boundary_block_count = 0
            self.cumulative_reward = 0.0
            self.trajectory = [[self.current_pos[0], self.current_pos[1]]]
            self.steps = []
            self.notes = ""
            self._rng = np.random.default_rng(self.seed)
            self._sync_mock_pos_if_supported(self.current_pos)

            res = self.controller.connect()
            self.last_command_result = res
            if res.status != ActionStatus.SUCCESS:
                self.outcome = EpisodeOutcome.ABORTED
                self.finished_at = _utc_now()
                self.notes = f"连接失败: {res.message}"
                self._emit("error")
                return res
            self.connected = True

            pre = self.controller.preflight_check()
            self.last_command_result = pre
            if pre.status != ActionStatus.SUCCESS:
                self.outcome = EpisodeOutcome.ABORTED
                self.finished_at = _utc_now()
                self.notes = f"起飞前自检未通过: {pre.message}"
                self.controller.disconnect()
                self.connected = False
                self._emit("error")
                return pre

            if self.arena.apriltag.enabled:
                vis_res = self.controller.set_vision_mode(self.arena.apriltag.vision_mode)
                self.last_command_result = vis_res
                if vis_res.status != ActionStatus.SUCCESS:
                    self.notes = f"视觉模式设置告警（已降级为轨迹推算）: {vis_res.message}"

            spd = self.controller.set_speed(self.arena.cruise_speed_cm_s)
            self.last_command_result = spd
            if spd.status != ActionStatus.SUCCESS:
                self.outcome = EpisodeOutcome.ABORTED
                self.finished_at = _utc_now()
                self.notes = f"设置速度失败: {spd.message}"
                self.controller.disconnect()
                self.connected = False
                self._emit("error")
                return spd

            # Until the result is known, an interrupted command may already have taken effect.
            self.in_air = True
            try:
                to = self.controller.takeoff(self.arena.takeoff_height_cm)
            except BaseException:
                self.abort_and_land("起飞过程中出现异常")
                raise
            self.last_command_result = to
            if to.status != ActionStatus.SUCCESS:
                self.outcome = EpisodeOutcome.ABORTED
                self.finished_at = _utc_now()
                self.notes = f"起飞失败: {to.message}"
                self._land_and_finalize()
                self._emit("error")
                return to

            self.in_air = True
            self.initialized = True
            self._emit("started")
            return to

    def step_once(self) -> StepRecord:
        """Execute ONE closed-loop RL decision + single-point transition + drone command."""
        with self._lock:
            if not self.initialized:
                raise RuntimeError("MissionRunner has not been started; call start() first.")
            if self.outcome is EpisodeOutcome.PAUSED:
                raise RuntimeError(
                    f"Mission is PAUSED ({self.paused_reason}). Call confirm_position() or abort_and_land()."
                )
            if self.outcome in (EpisodeOutcome.GOAL, EpisodeOutcome.HOLE, EpisodeOutcome.TIMEOUT, EpisodeOutcome.ABORTED):
                raise RuntimeError(f"Mission already finished with outcome={self.outcome.value}.")

            prev_state = self.current_state
            prev_pos = self.current_pos
            q_vals = self.policy.q_values(prev_state).tolist()
            intended_action = self.policy.select_action(prev_state, rng=None, epsilon=0.0)

            # SINGLE SOURCE OF RANDOMNESS: slip & boundary rule resolved strictly here!
            transition = self.kernel.sample_transition(prev_state, intended_action, self._rng)
            if transition.boundary_blocked or transition.delta == (0, 0):
                body_dir = BodyDirection.HOLD
                cmd_res = self.controller.hold(min(self.arena.step_settle_sec, 1.0))
            else:
                body_dir = self.arena.map_action_to_body(transition.executed_action)
                cmd_res = self.controller.move(body_dir, self.arena.cell_size_cm)

            self.last_command_result = cmd_res
            self.step_count += 1
            if transition.slipped:
                self.slip_count += 1
            if transition.boundary_blocked:
                self.boundary_block_count += 1

            # Resolve resulting state & safety semantics
            apriltag_id: int | None = None
            apriltag_pos: list[int] | None = None
            apriltag_matched: bool | None = None
            paused_reason: str | None = None

            if cmd_res.status in (ActionStatus.SUCCESS, ActionStatus.HELD_IN_PLACE):
                self.current_state = transition.next_state
                self.current_pos = transition.next_pos
                self.position_source = PositionSource.DEAD_RECKONING
                self.position_uncertain = False
                self.cumulative_reward += transition.reward
                self.trajectory.append([self.current_pos[0], self.current_pos[1]])
                self._sync_mock_pos_if_supported(self.current_pos)

                # Optional AprilTag position check (disabled by default until verified on-site)
                tag_check = self.apriltag_verifier.verify(self.controller, self.current_pos)
                if tag_check.enabled and tag_check.detected:
                    apriltag_id = tag_check.tag_id
                    if tag_check.mapped_pos is not None:
                        apriltag_pos = [tag_check.mapped_pos[0], tag_check.mapped_pos[1]]
                    apriltag_matched = tag_check.matched
                    if tag_check.matched is True:
                        self.position_source = PositionSource.APRILTAG_VERIFIED
                    elif tag_check.should_pause:
                        self.position_source = PositionSource.APRILTAG_MISMATCH
                        self.position_uncertain = True
                        self.outcome = EpisodeOutcome.PAUSED
                        self.paused_reason = tag_check.message
                        self.pending_expected_pos = self.current_pos
                        self.pending_apriltag_pos = tag_check.mapped_pos
                        paused_reason = tag_check.message

                # Check terminal conditions ONLY if not paused for AprilTag mismatch
                if self.outcome is EpisodeOutcome.RUNNING:
                    if transition.terminated:
                        self.outcome = (
                            EpisodeOutcome.GOAL if transition.cell_type == "G" else EpisodeOutcome.HOLE
                        )
                    elif self.step_count >= self.max_steps:
                        self.outcome = EpisodeOutcome.TIMEOUT

            elif cmd_res.status is ActionStatus.ABORTED:
                self.position_source = PositionSource.UNCERTAIN
                self.position_uncertain = True
                self.outcome = EpisodeOutcome.ABORTED
                paused_reason = f"动作被中止: {cmd_res.message}"
                self.notes = paused_reason

            else:
                # TIMEOUT or FAILED -> MUST PAUSE to prevent blind flight!
                self.outcome = EpisodeOutcome.PAUSED
                if cmd_res.status is ActionStatus.TIMEOUT or cmd_res.position_uncertain:
                    self.position_source = PositionSource.UNCERTAIN
                    self.position_uncertain = True
                    self.pending_expected_pos = transition.next_pos
                    paused_reason = (
                        f"动作状态={cmd_res.status.value} 且位置不确定（原格 {prev_pos} -> 目标格 {transition.next_pos}）："
                        f"{cmd_res.message}。已暂停，请现场核对位置后人工确认或安全降落。"
                    )
                else:
                    # Failed BEFORE sending command: position did not change, still pause for safety
                    self.position_uncertain = False
                    self.pending_expected_pos = prev_pos
                    paused_reason = (
                        f"指令未下发失败（仍位于 {prev_pos}）：{cmd_res.message}。已暂停等待处理。"
                    )
                self.paused_reason = paused_reason

            record = StepRecord(
                step_index=self.step_count,
                timestamp_iso=_utc_now(),
                prev_state=prev_state,
                prev_pos=[prev_pos[0], prev_pos[1]],
                intended_action=int(intended_action),
                intended_action_name=intended_action.label_en,
                executed_action=int(transition.executed_action),
                executed_action_name=transition.executed_action.label_en,
                body_direction=body_dir.value,
                protocol_dir=cmd_res.protocol_dir,
                slipped=transition.slipped,
                boundary_blocked=transition.boundary_blocked,
                resampled_count=transition.resampled_count,
                action_status=cmd_res.status.value,
                command_message=cmd_res.message,
                ack_received=cmd_res.ack_received,
                order_count=cmd_res.order_count,
                elapsed_sec=round(cmd_res.elapsed_sec, 4),
                next_state=self.current_state,
                next_pos=[self.current_pos[0], self.current_pos[1]],
                cell_type=self.grid_map.cell_at(self.current_pos[0], self.current_pos[1]),
                reward=transition.reward if cmd_res.status in (ActionStatus.SUCCESS, ActionStatus.HELD_IN_PLACE) else 0.0,
                cumulative_reward=round(self.cumulative_reward, 6),
                position_source=self.position_source.value,
                position_uncertain=self.position_uncertain,
                apriltag_id=apriltag_id,
                apriltag_pos=apriltag_pos,
                apriltag_matched=apriltag_matched,
                paused_reason=paused_reason,
                q_values=[round(v, 5) for v in q_vals],
            )
            self.steps.append(record)

            if self.outcome in (EpisodeOutcome.GOAL, EpisodeOutcome.HOLE, EpisodeOutcome.TIMEOUT, EpisodeOutcome.ABORTED):
                self._land_and_finalize()
                self._emit("finished" if self.outcome is not EpisodeOutcome.ABORTED else "aborted")
            elif self.outcome is EpisodeOutcome.PAUSED:
                self._emit("paused")
            else:
                self._emit("step")
            return record

    def confirm_position(self, row: int, col: int, note: str = "") -> dict[str, Any]:
        """Operator confirms true physical cell after a PAUSED/UNCERTAIN/APRILTAG_MISMATCH stop."""
        with self._lock:
            if self.outcome is not EpisodeOutcome.PAUSED:
                raise RuntimeError(f"Cannot confirm position when outcome={self.outcome.value}.")
            if not self.grid_map.in_bounds(row, col):
                raise ValueError(f"Confirmed position ({row}, {col}) is out of bounds.")

            self.current_pos = (int(row), int(col))
            self.current_state = self.grid_map.pos_to_state(row, col)
            self.position_source = PositionSource.OPERATOR_CONFIRMED
            self.position_uncertain = False
            self.paused_reason = None
            self.pending_expected_pos = None
            self.pending_apriltag_pos = None
            if not self.trajectory or self.trajectory[-1] != [row, col]:
                self.trajectory.append([row, col])
            self._sync_mock_pos_if_supported(self.current_pos)

            cell = self.grid_map.cell_at(row, col)
            if note:
                self.notes = f"{self.notes} | 人工确认({row},{col}): {note}".strip(" |")
            if cell == "G":
                self.outcome = EpisodeOutcome.GOAL
                self._land_and_finalize()
                self._emit("finished")
            elif cell == "H":
                self.outcome = EpisodeOutcome.HOLE
                self._land_and_finalize()
                self._emit("finished")
            elif self.step_count >= self.max_steps:
                self.outcome = EpisodeOutcome.TIMEOUT
                self._land_and_finalize()
                self._emit("finished")
            else:
                self.outcome = EpisodeOutcome.RUNNING
                self._emit("resumed")
            return self.get_snapshot()

    def abort_and_land(self, reason: str = "操作员手动中止并安全降落") -> CommandResult:
        """Safely land the drone and finalize episode as ABORTED."""
        with self._lock:
            self.outcome = EpisodeOutcome.ABORTED
            self.paused_reason = reason
            self.notes = f"{self.notes} | {reason}".strip(" |")
            res = self._land_and_finalize()
            self._emit("aborted")
            return res

    def _land_and_finalize(self) -> CommandResult:
        res = CommandResult(status=ActionStatus.SUCCESS, message="已在地面，无需降落")
        try:
            if self.in_air:
                res = self.controller.land()
                if res.status == ActionStatus.SUCCESS:
                    self.in_air = False
                else:
                    self.position_uncertain = True
                    self.outcome = EpisodeOutcome.ABORTED
                    self.notes = f"{self.notes} | 降落未确认，请飞手接管：{res.message}".strip(" |")
        finally:
            if self.connected:
                try:
                    self.controller.disconnect()
                finally:
                    self.connected = False
            if self.finished_at is None:
                self.finished_at = _utc_now()
        self.last_command_result = res
        return res

    def run_to_completion(self) -> EpisodeRecord:
        """Start and run closed-loop steps until terminal, paused, or aborted; always safe-lands on crash."""
        start_res = self.start()
        if start_res.status != ActionStatus.SUCCESS:
            return self.build_episode_record()
        try:
            while self.outcome is EpisodeOutcome.RUNNING:
                self.step_once()
        except BaseException:
            if self.in_air or self.connected:
                self.abort_and_land("异常保护触发安全降落")
            raise
        return self.build_episode_record()

    def build_episode_record(self) -> EpisodeRecord:
        return EpisodeRecord(
            episode_id=self.episode_id or "not_started",
            map_name=self.grid_map.name,
            map_hash=self.grid_map.compute_hash(),
            rows=self.grid_map.rows,
            cols=self.grid_map.cols,
            grid=list(self.grid_map.grid),
            mode=self.mode.value,
            boundary_policy=self.boundary_policy.value,
            algorithm=self.policy.algorithm,
            model_id=self.model_id,
            backend=self.controller.backend_name,
            seed=self.seed,
            outcome=self.outcome.value,
            total_steps=self.step_count,
            slip_count=self.slip_count,
            boundary_block_count=self.boundary_block_count,
            total_reward=round(self.cumulative_reward, 6),
            started_at=self.started_at,
            finished_at=self.finished_at,
            trajectory=[list(p) for p in self.trajectory],
            steps=list(self.steps),
            notes=self.notes,
        )

    def export_episode_json(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            json.dumps(self.build_episode_record().to_dict(), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return out

    def get_snapshot(self) -> dict[str, Any]:
        """Full JSON-serializable state snapshot for UI rendering & SSE broadcasts."""
        with self._lock:
            telem = self.controller.get_telemetry()
            vis = self.controller.get_vision()
            last_step = self.steps[-1].to_dict() if self.steps else None
            return {
                "episode_id": self.episode_id,
                "initialized": self.initialized,
                "in_air": self.in_air,
                "connected": self.connected,
                "backend": self.controller.backend_name,
                "map": self.grid_map.to_dict(),
                "map_hash": self.grid_map.compute_hash(),
                "mode": self.mode.value,
                "boundary_policy": self.boundary_policy.value,
                "algorithm": self.policy.algorithm,
                "model_id": self.model_id,
                "seed": self.seed,
                "max_steps": self.max_steps,
                "outcome": self.outcome.value,
                "step_count": self.step_count,
                "slip_count": self.slip_count,
                "boundary_block_count": self.boundary_block_count,
                "cumulative_reward": round(self.cumulative_reward, 6),
                "current_state": self.current_state,
                "current_pos": [self.current_pos[0], self.current_pos[1]],
                "position_source": self.position_source.value,
                "position_source_label": self.position_source.label_zh,
                "position_uncertain": self.position_uncertain,
                "paused_reason": self.paused_reason,
                "pending_expected_pos": list(self.pending_expected_pos) if self.pending_expected_pos else None,
                "pending_apriltag_pos": list(self.pending_apriltag_pos) if self.pending_apriltag_pos else None,
                "trajectory": [list(p) for p in self.trajectory],
                "last_step": last_step,
                "steps": [s.to_dict() for s in self.steps],
                "greedy_policy": self.policy.greedy_action_map(),
                "state_values": [round(float(v), 4) for v in self.policy.state_values()],
                "telemetry": telem.to_dict() if telem is not None else None,
                "vision": vis.to_dict() if vis is not None else None,
                "arena": self.arena.to_dict(),
                "notes": self.notes,
            }
