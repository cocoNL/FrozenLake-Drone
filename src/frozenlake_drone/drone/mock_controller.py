"""Deterministic MockDroneController with fault injection for offline simulation, UI, and tests."""

from __future__ import annotations

from dataclasses import dataclass
import threading
import time
from typing import Any

from frozenlake_drone.core import (
    BODY_TO_PROTOCOL_DIR,
    ActionStatus,
    ArenaConfig,
    BodyDirection,
    CommandResult,
    GridMap,
)

from .fh0c_protocol import VISION_FLAG_APRILTAG
from .interface import DroneController, TelemetrySnapshot, VisionSnapshot

VALID_FAULT_TYPES = frozenset(
    {
        "timeout",
        "failed_before_send",
        "failed_mid_flight",
        "aborted",
        "low_battery",
        "telemetry_stale",
        "apriltag_mismatch",
        "apriltag_missing",
    }
)


@dataclass
class FaultSpec:
    """Deterministic fault injection specification for MockDroneController."""

    fault_type: str
    at_move_index: int | None = None
    custom_tag_id: int | None = None
    message: str = ""

    def __post_init__(self) -> None:
        if self.fault_type not in VALID_FAULT_TYPES:
            raise ValueError(
                f"Unknown fault_type {self.fault_type!r}; choose from {sorted(VALID_FAULT_TYPES)}"
            )


class MockDroneController(DroneController):
    """Default software-in-the-loop drone simulator with optical-flow, battery, AprilTag, and fault injection."""

    def __init__(
        self,
        arena_config: ArenaConfig | None = None,
        grid_map: GridMap | None = None,
        *,
        step_delay_sec: float = 0.0,
        initial_battery_v: float = 4.15,
        battery_drain_per_move_v: float = 0.01,
    ) -> None:
        self.arena = arena_config or ArenaConfig()
        self.grid_map = grid_map
        self.step_delay_sec = max(0.0, float(step_delay_sec))
        self._initial_battery_v = float(initial_battery_v)
        self._battery_drain_per_move_v = max(0.0, float(battery_drain_per_move_v))

        self._lock = threading.RLock()
        self._connected: bool = False
        self._in_air: bool = False
        self._battery_v: float = self._initial_battery_v
        self._ssi: int = 92
        self._state_flags: int = 0
        self._loc_cm: list[float] = [0.0, 0.0, 2.0]
        self._imu_deg: tuple[float, float, float] = (0.0, 0.0, 0.0)
        self._order_count: int = 0
        self._vision_mode: int = 0
        self._telemetry_stale: bool = False
        self._sim_grid_pos: tuple[int, int] | None = grid_map.start_pos if grid_map is not None else None
        self._pos_to_tag: dict[tuple[int, int], int] = (
            {pos: tag_id for tag_id, pos in grid_map.tag_map.items()} if grid_map is not None else {}
        )

        self._faults: list[FaultSpec] = []
        self.move_count: int = 0
        self.command_history: list[dict[str, Any]] = []

    @property
    def backend_name(self) -> str:
        return "mock"

    def schedule_fault(self, fault: FaultSpec) -> None:
        """Schedule a deterministic fault for preflight, movement, or AprilTag sampling."""
        with self._lock:
            self._faults.append(fault)
            if fault.fault_type == "low_battery":
                self._battery_v = round(self.arena.min_battery_voltage_v - 0.25, 2)
            elif fault.fault_type == "telemetry_stale":
                self._telemetry_stale = True

    def clear_faults(self) -> None:
        """Clear all scheduled faults and restore nominal battery/telemetry freshness."""
        with self._lock:
            self._faults.clear()
            self._telemetry_stale = False
            if self._battery_v < self.arena.min_battery_voltage_v:
                self._battery_v = self._initial_battery_v

    def sync_grid_position(self, row: int, col: int) -> None:
        """Sync simulated grid coordinates from MissionRunner for downward AprilTag emulation."""
        with self._lock:
            self._sim_grid_pos = (int(row), int(col))

    def _next_order(self) -> int:
        self._order_count = (self._order_count % 126) + 1
        return self._order_count

    def _consume_fault(self, allowed_types: set[str], move_index: int | None = None) -> FaultSpec | None:
        for idx, fault in enumerate(self._faults):
            if fault.fault_type not in allowed_types:
                continue
            if fault.at_move_index is None or (move_index is not None and fault.at_move_index == move_index):
                return self._faults.pop(idx)
        return None

    def _record(self, command: str, result: CommandResult, **extra: Any) -> None:
        entry: dict[str, Any] = {
            "command": command,
            "timestamp": round(time.monotonic(), 4),
            "status": result.status.value,
            "body_direction": result.body_direction.value,
            "protocol_dir": result.protocol_dir,
            "distance_cm": result.distance_cm,
            "order_count": result.order_count,
            "ack_received": result.ack_received,
            "position_uncertain": result.position_uncertain,
            "message": result.message,
        }
        entry.update(extra)
        self.command_history.append(entry)

    def connect(self) -> CommandResult:
        with self._lock:
            self._connected = True
            res = CommandResult(
                status=ActionStatus.SUCCESS,
                message="Mock 模拟器已连接（无真实硬件串口访问）。",
                ack_received=True,
                telemetry=self._telemetry_dict(),
            )
            self._record("connect", res)
            return res

    def preflight_check(self) -> CommandResult:
        with self._lock:
            if not self._connected:
                res = CommandResult(
                    status=ActionStatus.FAILED,
                    message="Mock 起飞前自检失败：未连接。",
                )
                self._record("preflight_check", res)
                return res

            stale_fault = self._consume_fault({"telemetry_stale"})
            if stale_fault is not None or self._telemetry_stale:
                self._telemetry_stale = True
                res = CommandResult(
                    status=ActionStatus.FAILED,
                    message=stale_fault.message if (stale_fault and stale_fault.message) else "Mock 自检拦截：遥测数据已过期。",
                    telemetry=self._telemetry_dict(),
                )
                self._record("preflight_check", res)
                return res

            low_bat_fault = self._consume_fault({"low_battery"})
            if low_bat_fault is not None or self._battery_v < self.arena.min_battery_voltage_v:
                self._battery_v = min(self._battery_v, round(self.arena.min_battery_voltage_v - 0.25, 2))
                res = CommandResult(
                    status=ActionStatus.FAILED,
                    message=(
                        low_bat_fault.message
                        if (low_bat_fault and low_bat_fault.message)
                        else f"Mock 自检拦截：模拟电池电压过低 ({self._battery_v:.2f}V < {self.arena.min_battery_voltage_v:.2f}V)。"
                    ),
                    telemetry=self._telemetry_dict(),
                )
                self._record("preflight_check", res)
                return res

            if not (0.0 <= self._loc_cm[2] <= self.arena.ground_altitude_max_cm):
                res = CommandResult(
                    status=ActionStatus.FAILED,
                    message=f"Mock 自检拦截：地面高度读数异常 ({self._loc_cm[2]:.1f} cm)。",
                    telemetry=self._telemetry_dict(),
                )
                self._record("preflight_check", res)
                return res

            res = CommandResult(
                status=ActionStatus.SUCCESS,
                message=f"Mock 起飞前自检通过：电压={self._battery_v:.2f}V，地面高度={self._loc_cm[2]:.1f}cm。",
                ack_received=True,
                telemetry=self._telemetry_dict(),
            )
            self._record("preflight_check", res)
            return res

    def takeoff(self, height_cm: int | None = None) -> CommandResult:
        t0 = time.monotonic()
        target_h = int(self.arena.takeoff_height_cm if height_cm is None else height_cm)
        if self.step_delay_sec > 0.0:
            time.sleep(min(self.step_delay_sec, 0.5))
        with self._lock:
            if not self._connected:
                res = CommandResult(status=ActionStatus.FAILED, message="Mock 起飞失败：未连接。")
                self._record("takeoff", res, height_cm=target_h)
                return res
            seq = self._next_order()
            self._in_air = True
            self._loc_cm[2] = float(target_h)
            res = CommandResult(
                status=ActionStatus.SUCCESS,
                message=f"Mock 已起飞至 {target_h} cm（编号 {seq}）。",
                order_count=seq,
                ack_received=True,
                elapsed_sec=time.monotonic() - t0,
                telemetry=self._telemetry_dict(),
            )
            self._record("takeoff", res, height_cm=target_h)
            return res

    def set_speed(self, speed_cm_s: int | None = None) -> CommandResult:
        spd = int(self.arena.cruise_speed_cm_s if speed_cm_s is None else speed_cm_s)
        with self._lock:
            if not self._connected:
                res = CommandResult(status=ActionStatus.FAILED, message="Mock 设置速度失败：未连接。")
                self._record("set_speed", res, speed_cm_s=spd)
                return res
            seq = self._next_order()
            res = CommandResult(
                status=ActionStatus.SUCCESS,
                message=f"Mock 已设置飞行速度为 {spd} cm/s（编号 {seq}）。",
                order_count=seq,
                ack_received=True,
                telemetry=self._telemetry_dict(),
            )
            self._record("set_speed", res, speed_cm_s=spd)
            return res

    def set_vision_mode(self, mode: int = 3) -> CommandResult:
        with self._lock:
            if not self._connected:
                res = CommandResult(status=ActionStatus.FAILED, message="Mock 设置视觉模式失败：未连接。")
                self._record("set_vision_mode", res, mode=mode)
                return res
            if mode not in (2, 3, 4):
                res = CommandResult(status=ActionStatus.FAILED, message=f"非法视觉模式: {mode}")
                self._record("set_vision_mode", res, mode=mode)
                return res
            seq = self._next_order()
            self._vision_mode = int(mode)
            res = CommandResult(
                status=ActionStatus.SUCCESS,
                message=f"Mock 已切换视觉检测模式 mode={mode}（编号 {seq}）。",
                order_count=seq,
                ack_received=True,
                telemetry=self._telemetry_dict(),
                vision=self._vision_dict(),
            )
            self._record("set_vision_mode", res, mode=mode)
            return res

    def move(self, direction: BodyDirection, distance_cm: int | None = None) -> CommandResult:
        body_dir = BodyDirection(direction)
        if body_dir is BodyDirection.HOLD:
            return self.hold()

        t0 = time.monotonic()
        proto_dir = BODY_TO_PROTOCOL_DIR[body_dir]
        assert proto_dir is not None
        dist = int(self.arena.cell_size_cm if distance_cm is None else distance_cm)

        if self.step_delay_sec > 0.0:
            time.sleep(self.step_delay_sec)

        with self._lock:
            if not self._connected:
                res = CommandResult(
                    status=ActionStatus.FAILED,
                    message="Mock 移动失败（未下发）：未连接。",
                    body_direction=body_dir,
                    protocol_dir=int(proto_dir),
                    distance_cm=dist,
                    position_uncertain=False,
                )
                self._record("move", res)
                return res

            self.move_count += 1
            move_idx = self.move_count
            fault = self._consume_fault(
                {"timeout", "failed_before_send", "failed_mid_flight", "aborted"},
                move_index=move_idx,
            )

            if fault is not None:
                if fault.fault_type == "failed_before_send":
                    res = CommandResult(
                        status=ActionStatus.FAILED,
                        message=fault.message or f"Mock 注入故障：第 {move_idx} 步指令下发前失败（位置未变）。",
                        body_direction=body_dir,
                        protocol_dir=int(proto_dir),
                        distance_cm=dist,
                        order_count=None,
                        ack_received=False,
                        elapsed_sec=time.monotonic() - t0,
                        position_uncertain=False,
                        telemetry=self._telemetry_dict(),
                    )
                elif fault.fault_type == "timeout":
                    seq = self._next_order()
                    res = CommandResult(
                        status=ActionStatus.TIMEOUT,
                        message=fault.message or f"Mock 注入故障：第 {move_idx} 步等待回传超时，位置不确定。",
                        body_direction=body_dir,
                        protocol_dir=int(proto_dir),
                        distance_cm=dist,
                        order_count=seq,
                        ack_received=False,
                        elapsed_sec=time.monotonic() - t0,
                        position_uncertain=True,
                        telemetry=self._telemetry_dict(),
                    )
                elif fault.fault_type == "failed_mid_flight":
                    seq = self._next_order()
                    res = CommandResult(
                        status=ActionStatus.FAILED,
                        message=fault.message or f"Mock 注入故障：第 {move_idx} 步飞行途中链路异常，位置不确定。",
                        body_direction=body_dir,
                        protocol_dir=int(proto_dir),
                        distance_cm=dist,
                        order_count=seq,
                        ack_received=True,
                        elapsed_sec=time.monotonic() - t0,
                        position_uncertain=True,
                        telemetry=self._telemetry_dict(),
                    )
                else:  # "aborted"
                    seq = self._next_order()
                    res = CommandResult(
                        status=ActionStatus.ABORTED,
                        message=fault.message or f"Mock 注入故障：第 {move_idx} 步被紧急中止。",
                        body_direction=body_dir,
                        protocol_dir=int(proto_dir),
                        distance_cm=dist,
                        order_count=seq,
                        ack_received=False,
                        elapsed_sec=time.monotonic() - t0,
                        position_uncertain=True,
                        telemetry=self._telemetry_dict(),
                    )
                self._record("move", res, move_index=move_idx, injected_fault=fault.fault_type)
                return res

            seq = self._next_order()
            if body_dir is BodyDirection.FORWARD:
                self._loc_cm[1] += float(dist)
            elif body_dir is BodyDirection.BACK:
                self._loc_cm[1] -= float(dist)
            elif body_dir is BodyDirection.RIGHT:
                self._loc_cm[0] += float(dist)
            elif body_dir is BodyDirection.LEFT:
                self._loc_cm[0] -= float(dist)
            self._battery_v = max(3.30, round(self._battery_v - self._battery_drain_per_move_v, 3))

            res = CommandResult(
                status=ActionStatus.SUCCESS,
                message=(
                    f"Mock 执行 {body_dir.label_zh}({dist} cm) 完成（编号 {seq}）；"
                    "位置按已执行动作推算。"
                ),
                body_direction=body_dir,
                protocol_dir=int(proto_dir),
                distance_cm=dist,
                order_count=seq,
                ack_received=True,
                elapsed_sec=time.monotonic() - t0,
                position_uncertain=False,
                telemetry=self._telemetry_dict(),
                vision=self._vision_dict(),
            )
            self._record("move", res, move_index=move_idx)
            return res

    def hold(self, duration_sec: float | None = None) -> CommandResult:
        t0 = time.monotonic()
        if self.step_delay_sec > 0.0:
            time.sleep(min(self.step_delay_sec, 0.25 if duration_sec is None else float(duration_sec)))
        with self._lock:
            res = CommandResult(
                status=ActionStatus.HELD_IN_PLACE,
                message="Mock 原地悬停保持，未下发移动指令。",
                body_direction=BodyDirection.HOLD,
                protocol_dir=None,
                distance_cm=0,
                ack_received=True,
                elapsed_sec=time.monotonic() - t0,
                position_uncertain=False,
                telemetry=self._telemetry_dict(),
                vision=self._vision_dict(),
            )
            self._record("hold", res)
            return res

    def land(self) -> CommandResult:
        t0 = time.monotonic()
        with self._lock:
            seq = self._next_order() if self._connected else None
            self._in_air = False
            self._loc_cm[2] = 0.0
            res = CommandResult(
                status=ActionStatus.SUCCESS,
                message="Mock 已安全降落。",
                order_count=seq,
                ack_received=True,
                elapsed_sec=time.monotonic() - t0,
                telemetry=self._telemetry_dict(),
            )
            self._record("land", res)
            return res

    def emergency_stop(self) -> CommandResult:
        t0 = time.monotonic()
        with self._lock:
            self._in_air = False
            self._loc_cm[2] = 0.0
            res = CommandResult(
                status=ActionStatus.ABORTED,
                message="Mock 已触发紧急中止并强制落地。",
                ack_received=True,
                elapsed_sec=time.monotonic() - t0,
                position_uncertain=True,
                telemetry=self._telemetry_dict(),
            )
            self._record("emergency_stop", res)
            return res

    def disconnect(self) -> None:
        with self._lock:
            self._connected = False
            self._in_air = False
            self.command_history.append(
                {
                    "command": "disconnect",
                    "timestamp": round(time.monotonic(), 4),
                    "status": ActionStatus.SUCCESS.value,
                    "message": "Mock 已断开连接。",
                }
            )

    def get_telemetry(self) -> TelemetrySnapshot | None:
        with self._lock:
            return TelemetrySnapshot(
                timestamp=time.monotonic(),
                connected=self._connected,
                in_air=self._in_air,
                battery_v=self._battery_v,
                ssi=self._ssi,
                state_flags=self._state_flags,
                altitude_cm=self._loc_cm[2],
                loc_cm=(self._loc_cm[0], self._loc_cm[1], self._loc_cm[2]),
                imu_deg=self._imu_deg,
                order_count=self._order_count,
                stale=self._telemetry_stale,
                raw_extra={
                    "backend": "mock",
                    "move_count": self.move_count,
                    "sim_grid_pos": list(self._sim_grid_pos) if self._sim_grid_pos is not None else None,
                },
            )

    def get_vision(self) -> VisionSnapshot | None:
        with self._lock:
            tag_id = self._current_nominal_tag_id()
            detected = tag_id is not None
            return VisionSnapshot(
                timestamp=time.monotonic(),
                flag=VISION_FLAG_APRILTAG if detected else 0,
                apriltag_detected=detected,
                tag_id=tag_id,
                stale=self._telemetry_stale,
            )

    def _current_nominal_tag_id(self) -> int | None:
        if self._sim_grid_pos is None:
            return None
        return self._pos_to_tag.get(self._sim_grid_pos)

    def sample_apriltag(
        self,
        window_sec: float | None = None,
        min_consistent: int | None = None,
    ) -> tuple[int | None, int]:
        needed = max(
            1,
            int(self.arena.apriltag.min_consistent_samples if min_consistent is None else min_consistent),
        )
        with self._lock:
            fault = self._consume_fault(
                {"apriltag_mismatch", "apriltag_missing"},
                move_index=self.move_count,
            )
            if fault is not None:
                if fault.fault_type == "apriltag_missing":
                    return None, 0
                # apriltag_mismatch
                if fault.custom_tag_id is not None:
                    return int(fault.custom_tag_id), needed
                nominal = self._current_nominal_tag_id()
                if self.grid_map is not None and self.grid_map.tag_map:
                    for candidate_tag in sorted(self.grid_map.tag_map.keys()):
                        if candidate_tag != nominal:
                            return candidate_tag, needed
                return (999 if nominal != 999 else 998), needed

            if self._telemetry_stale:
                return None, 0

            tag_id = self._current_nominal_tag_id()
            if tag_id is None:
                return None, 0
            return tag_id, needed

    def _telemetry_dict(self) -> dict[str, Any] | None:
        snap = self.get_telemetry()
        return snap.to_dict() if snap is not None else None

    def _vision_dict(self) -> dict[str, Any] | None:
        snap = self.get_vision()
        return snap.to_dict() if snap is not None else None
