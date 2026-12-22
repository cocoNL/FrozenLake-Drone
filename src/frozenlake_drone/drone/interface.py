"""Abstract drone controller interface, telemetry/vision snapshots, and optional AprilTag verifier."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from frozenlake_drone.core import AprilTagConfig, BodyDirection, CommandResult, GridMap


@dataclass
class TelemetrySnapshot:
    """Normalized flight telemetry snapshot exposed to MissionRunner and UI."""

    timestamp: float
    connected: bool
    in_air: bool
    battery_v: float
    ssi: int
    state_flags: int
    altitude_cm: float
    loc_cm: tuple[float, float, float]
    imu_deg: tuple[float, float, float]
    order_count: int
    stale: bool = False
    raw_extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "timestamp": round(float(self.timestamp), 4),
            "connected": bool(self.connected),
            "in_air": bool(self.in_air),
            "battery_v": round(float(self.battery_v), 3),
            "ssi": int(self.ssi),
            "state_flags": int(self.state_flags),
            "altitude_cm": round(float(self.altitude_cm), 2),
            "loc_cm": [round(float(v), 2) for v in self.loc_cm],
            "imu_deg": [round(float(v), 2) for v in self.imu_deg],
            "order_count": int(self.order_count),
            "stale": bool(self.stale),
            "raw_extra": dict(self.raw_extra),
        }


@dataclass
class VisionSnapshot:
    """Normalized downward vision summary snapshot."""

    timestamp: float
    flag: int
    apriltag_detected: bool
    tag_id: int | None
    stale: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "timestamp": round(float(self.timestamp), 4),
            "flag": int(self.flag),
            "apriltag_detected": bool(self.apriltag_detected),
            "tag_id": int(self.tag_id) if self.tag_id is not None else None,
            "stale": bool(self.stale),
        }


@dataclass
class AprilTagCheckResult:
    """Structured result of an optional AprilTag cross-check against dead-reckoning."""

    enabled: bool
    detected: bool
    tag_id: int | None
    mapped_pos: tuple[int, int] | None
    matched: bool | None
    sample_count: int
    should_pause: bool
    message: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": bool(self.enabled),
            "detected": bool(self.detected),
            "tag_id": int(self.tag_id) if self.tag_id is not None else None,
            "mapped_pos": list(self.mapped_pos) if self.mapped_pos is not None else None,
            "matched": self.matched,
            "sample_count": int(self.sample_count),
            "should_pause": bool(self.should_pause),
            "message": self.message,
        }


class DroneController(ABC):
    """Unified hardware-agnostic controller contract shared by Mock, FH0C serial, and B's custom driver."""

    @property
    @abstractmethod
    def backend_name(self) -> str:
        """Short identifier for this controller backend (e.g. 'mock', 'fh0c_serial')."""

    @abstractmethod
    def connect(self) -> CommandResult:
        """Establish connection to the drone or simulator."""

    @abstractmethod
    def preflight_check(self) -> CommandResult:
        """Verify fresh telemetry, battery level, and ground altitude before takeoff."""

    @abstractmethod
    def takeoff(self, height_cm: int | None = None) -> CommandResult:
        """Take off to target hover height in cm."""

    @abstractmethod
    def set_speed(self, speed_cm_s: int | None = None) -> CommandResult:
        """Configure horizontal flight speed in cm/s."""

    @abstractmethod
    def set_vision_mode(self, mode: int = 3) -> CommandResult:
        """Switch downward vision module mode (2=line, 3=AprilTag, 4=blob)."""

    @abstractmethod
    def move(self, direction: BodyDirection, distance_cm: int | None = None) -> CommandResult:
        """Move one grid step in drone body frame (or hold if BodyDirection.HOLD)."""

    @abstractmethod
    def hold(self, duration_sec: float | None = None) -> CommandResult:
        """Hold current position without issuing a displacement command."""

    @abstractmethod
    def land(self) -> CommandResult:
        """Land safely on the floor."""

    @abstractmethod
    def emergency_stop(self) -> CommandResult:
        """Immediately abort current flight action and command a safe landing."""

    @abstractmethod
    def disconnect(self) -> None:
        """Stop background I/O threads and release resources cleanly (idempotent)."""

    @abstractmethod
    def get_telemetry(self) -> TelemetrySnapshot | None:
        """Return latest telemetry snapshot, or None if unavailable."""

    @abstractmethod
    def get_vision(self) -> VisionSnapshot | None:
        """Return latest vision snapshot, or None if unavailable."""

    @abstractmethod
    def sample_apriltag(
        self,
        window_sec: float | None = None,
        min_consistent: int | None = None,
    ) -> tuple[int | None, int]:
        """Sample vision frames within window_sec; return (stable_tag_id_or_None, consistent_count)."""


class AprilTagVerifier:
    """Optional AprilTag cross-check helper; gracefully skips when disabled or tag_map is empty."""

    def __init__(self, grid_map: GridMap, config: AprilTagConfig | None = None) -> None:
        self.grid_map = grid_map
        self.config = config or AprilTagConfig()

    @property
    def is_active(self) -> bool:
        return bool(self.config.enabled and self.grid_map.tag_map)

    def verify(
        self,
        controller: DroneController,
        expected_pos: tuple[int, int],
    ) -> AprilTagCheckResult:
        """Cross-check dead-reckoned grid position against downward AprilTag readings if enabled."""
        if not self.config.enabled:
            return AprilTagCheckResult(
                enabled=False,
                detected=False,
                tag_id=None,
                mapped_pos=None,
                matched=None,
                sample_count=0,
                should_pause=False,
                message="AprilTag 核对未启用，使用轨迹推算位置。",
            )

        if not self.grid_map.tag_map:
            return AprilTagCheckResult(
                enabled=False,
                detected=False,
                tag_id=None,
                mapped_pos=None,
                matched=None,
                sample_count=0,
                should_pause=False,
                message="地图未配置 tag_map 映射，已跳过 AprilTag 核对。",
            )

        min_samples = max(1, int(self.config.min_consistent_samples))
        tag_id, sample_count = controller.sample_apriltag(
            window_sec=self.config.sample_window_sec,
            min_consistent=min_samples,
        )

        if tag_id is None or sample_count < min_samples:
            return AprilTagCheckResult(
                enabled=True,
                detected=False,
                tag_id=tag_id,
                mapped_pos=None,
                matched=None,
                sample_count=sample_count,
                should_pause=False,
                message=(
                    f"未稳定识别到 AprilTag（有效一致采样 {sample_count}/{min_samples}），"
                    "保持轨迹推算位置。"
                ),
            )

        mapped_pos = self.grid_map.lookup_tag(tag_id)
        if mapped_pos is None:
            return AprilTagCheckResult(
                enabled=True,
                detected=True,
                tag_id=tag_id,
                mapped_pos=None,
                matched=False,
                sample_count=sample_count,
                should_pause=bool(self.config.pause_on_mismatch),
                message=(
                    f"检测到未在 tag_map 中登记的 AprilTag(id={tag_id})，"
                    f"推算位置为 {expected_pos}（采样 {sample_count} 次）。"
                ),
            )

        if mapped_pos == tuple(expected_pos):
            return AprilTagCheckResult(
                enabled=True,
                detected=True,
                tag_id=tag_id,
                mapped_pos=mapped_pos,
                matched=True,
                sample_count=sample_count,
                should_pause=False,
                message=(
                    f"AprilTag 核对一致：tag_id={tag_id} -> {mapped_pos}"
                    f"（稳定采样 {sample_count} 次）。"
                ),
            )

        return AprilTagCheckResult(
            enabled=True,
            detected=True,
            tag_id=tag_id,
            mapped_pos=mapped_pos,
            matched=False,
            sample_count=sample_count,
            should_pause=bool(self.config.pause_on_mismatch),
            message=(
                f"AprilTag 位置不一致：识别到 tag_id={tag_id} -> {mapped_pos}，"
                f"与推算位置 {expected_pos} 不符（采样 {sample_count} 次）。"
            ),
        )
