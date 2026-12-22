"""Core types, enums, and serializable records for FrozenLake-Drone."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum, IntEnum
from typing import Any


class MapAction(IntEnum):
    """Gym / Gymnasium standard FrozenLake discrete action IDs."""

    LEFT = 0
    DOWN = 1
    RIGHT = 2
    UP = 3

    @property
    def delta(self) -> tuple[int, int]:
        """Return (delta_row, delta_col) in top-down grid coordinates."""
        return _MAP_ACTION_DELTAS[self]

    @property
    def arrow(self) -> str:
        return _MAP_ACTION_ARROWS[self]

    @property
    def label_zh(self) -> str:
        return _MAP_ACTION_ZH[self]

    @property
    def label_en(self) -> str:
        return self.name.lower()

    def slip_candidates(self) -> tuple[MapAction, MapAction, MapAction]:
        """Gymnasium FrozenLake-v1 perpendicular + intended slip set."""
        return (
            MapAction((int(self) - 1) % 4),
            self,
            MapAction((int(self) + 1) % 4),
        )


_MAP_ACTION_DELTAS: dict[MapAction, tuple[int, int]] = {
    MapAction.LEFT: (0, -1),
    MapAction.DOWN: (1, 0),
    MapAction.RIGHT: (0, 1),
    MapAction.UP: (-1, 0),
}

_MAP_ACTION_ARROWS: dict[MapAction, str] = {
    MapAction.LEFT: "←",
    MapAction.DOWN: "↓",
    MapAction.RIGHT: "→",
    MapAction.UP: "↑",
}

_MAP_ACTION_ZH: dict[MapAction, str] = {
    MapAction.LEFT: "左 (LEFT)",
    MapAction.DOWN: "下 (DOWN)",
    MapAction.RIGHT: "右 (RIGHT)",
    MapAction.UP: "上 (UP)",
}


class BodyDirection(str, Enum):
    """Physical drone body-frame motion directions (nose = white arms = FORWARD)."""

    FORWARD = "forward"
    BACK = "back"
    LEFT = "left"
    RIGHT = "right"
    HOLD = "hold"

    @property
    def label_zh(self) -> str:
        return {
            BodyDirection.FORWARD: "机身前飞",
            BodyDirection.BACK: "机身后飞",
            BodyDirection.LEFT: "机身左移",
            BodyDirection.RIGHT: "机身右移",
            BodyDirection.HOLD: "原地悬停",
        }[self]


class ProtocolMoveDir(IntEnum):
    """FH0C V6 serial protocol CMD=0x05 direction byte values (Week 15 manual)."""

    FORWARD = 1
    BACK = 2
    LEFT = 3
    RIGHT = 4
    UP = 5
    DOWN = 6


BODY_TO_PROTOCOL_DIR: dict[BodyDirection, ProtocolMoveDir | None] = {
    BodyDirection.FORWARD: ProtocolMoveDir.FORWARD,
    BodyDirection.BACK: ProtocolMoveDir.BACK,
    BodyDirection.LEFT: ProtocolMoveDir.LEFT,
    BodyDirection.RIGHT: ProtocolMoveDir.RIGHT,
    BodyDirection.HOLD: None,
}


class ExecutionMode(str, Enum):
    DETERMINISTIC = "deterministic"
    STOCHASTIC = "stochastic"

    @property
    def is_slippery(self) -> bool:
        return self is ExecutionMode.STOCHASTIC


class BoundaryPolicy(str, Enum):
    """How out-of-bounds transitions are handled consistently across train/eval/flight."""

    STAY_IN_PLACE = "stay_in_place"
    RESAMPLE_IN_BOUNDS = "resample_in_bounds"


class PositionSource(str, Enum):
    START = "start"
    DEAD_RECKONING = "dead_reckoning"
    APRILTAG_VERIFIED = "apriltag_verified"
    APRILTAG_MISMATCH = "apriltag_mismatch"
    OPERATOR_CONFIRMED = "operator_confirmed"
    UNCERTAIN = "uncertain"

    @property
    def label_zh(self) -> str:
        return {
            PositionSource.START: "起点初始化",
            PositionSource.DEAD_RECKONING: "估计位置（轨迹推算）",
            PositionSource.APRILTAG_VERIFIED: "AprilTag 核对一致",
            PositionSource.APRILTAG_MISMATCH: "AprilTag 核对不一致（已暂停）",
            PositionSource.OPERATOR_CONFIRMED: "人工现场确认",
            PositionSource.UNCERTAIN: "位置不确定（已暂停）",
        }[self]


class ActionStatus(str, Enum):
    SUCCESS = "success"
    HELD_IN_PLACE = "held_in_place"
    TIMEOUT = "timeout"
    FAILED = "failed"
    ABORTED = "aborted"


class EpisodeOutcome(str, Enum):
    RUNNING = "running"
    PAUSED = "paused"
    GOAL = "goal"
    HOLE = "hole"
    TIMEOUT = "timeout"
    ABORTED = "aborted"


@dataclass(frozen=True)
class RewardConfig:
    """Reward shaping configuration stored with every model artifact."""

    goal_reward: float = 1.0
    hole_penalty: float = 0.0
    step_cost: float = 0.0
    use_cell_weights: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> RewardConfig:
        if not data:
            return cls()
        return cls(
            goal_reward=float(data.get("goal_reward", 1.0)),
            hole_penalty=float(data.get("hole_penalty", 0.0)),
            step_cost=float(data.get("step_cost", 0.0)),
            use_cell_weights=bool(data.get("use_cell_weights", False)),
        )


@dataclass(frozen=True)
class TransitionOutcome:
    """Single-source-of-truth outcome of one environment transition."""

    prev_state: int
    prev_pos: tuple[int, int]
    intended_action: MapAction
    executed_action: MapAction
    slipped: bool
    boundary_blocked: bool
    resampled_count: int
    next_state: int
    next_pos: tuple[int, int]
    delta: tuple[int, int]
    cell_type: str
    reward: float
    terminated: bool


@dataclass
class CommandResult:
    """Standardized return contract from any DroneController (Mock or Real B-module)."""

    status: ActionStatus
    message: str
    body_direction: BodyDirection = BodyDirection.HOLD
    protocol_dir: int | None = None
    distance_cm: int = 0
    order_count: int | None = None
    ack_received: bool = False
    elapsed_sec: float = 0.0
    position_uncertain: bool = False
    telemetry: dict[str, Any] | None = None
    vision: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["status"] = self.status.value
        d["body_direction"] = self.body_direction.value
        return d


@dataclass
class StepRecord:
    """Full audit record of one closed-loop decision + execution step."""

    step_index: int
    timestamp_iso: str
    prev_state: int
    prev_pos: list[int]
    intended_action: int
    intended_action_name: str
    executed_action: int
    executed_action_name: str
    body_direction: str
    protocol_dir: int | None
    slipped: bool
    boundary_blocked: bool
    resampled_count: int
    action_status: str
    command_message: str
    ack_received: bool
    order_count: int | None
    elapsed_sec: float
    next_state: int
    next_pos: list[int]
    cell_type: str
    reward: float
    cumulative_reward: float
    position_source: str
    position_uncertain: bool
    apriltag_id: int | None = None
    apriltag_pos: list[int] | None = None
    apriltag_matched: bool | None = None
    paused_reason: str | None = None
    q_values: list[float] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class EpisodeRecord:
    """Complete serializable record of a mission/evaluation episode."""

    episode_id: str
    map_name: str
    map_hash: str
    rows: int
    cols: int
    grid: list[str]
    mode: str
    boundary_policy: str
    algorithm: str
    model_id: str | None
    backend: str
    seed: int | None
    outcome: str
    total_steps: int
    slip_count: int
    boundary_block_count: int
    total_reward: float
    started_at: str
    finished_at: str | None = None
    trajectory: list[list[int]] = field(default_factory=list)
    steps: list[StepRecord] = field(default_factory=list)
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "episode_id": self.episode_id,
            "map_name": self.map_name,
            "map_hash": self.map_hash,
            "rows": self.rows,
            "cols": self.cols,
            "grid": self.grid,
            "mode": self.mode,
            "boundary_policy": self.boundary_policy,
            "algorithm": self.algorithm,
            "model_id": self.model_id,
            "backend": self.backend,
            "seed": self.seed,
            "outcome": self.outcome,
            "total_steps": self.total_steps,
            "slip_count": self.slip_count,
            "boundary_block_count": self.boundary_block_count,
            "total_reward": self.total_reward,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "trajectory": self.trajectory,
            "steps": [s.to_dict() for s in self.steps],
            "notes": self.notes,
        }
