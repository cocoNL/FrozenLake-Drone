"""Grid map definitions, validation, coordinate transforms, and arena configuration."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
from typing import Any

from .types import BODY_TO_PROTOCOL_DIR, BodyDirection, MapAction, ProtocolMoveDir

VALID_CELL_CHARS = frozenset({"S", "F", "H", "G"})

# Explicit mapping presets from Gym MapAction (0=L, 1=D, 2=R, 3=U) to drone body frame.
# Note: "course_pdf_pilot_view" matches Week 16 PDF & demo videos (DOWN->FORWARD, RIGHT->RIGHT),
# which assumes the floor mat has row=0 near the pilot and row increasing away from the pilot.
HEADING_PRESETS: dict[str, dict[MapAction, BodyDirection]] = {
    "course_pdf_pilot_view": {
        MapAction.DOWN: BodyDirection.FORWARD,
        MapAction.UP: BodyDirection.BACK,
        MapAction.RIGHT: BodyDirection.RIGHT,
        MapAction.LEFT: BodyDirection.LEFT,
    },
    "facing_up": {
        MapAction.UP: BodyDirection.FORWARD,
        MapAction.DOWN: BodyDirection.BACK,
        MapAction.RIGHT: BodyDirection.RIGHT,
        MapAction.LEFT: BodyDirection.LEFT,
    },
    "facing_down": {
        MapAction.DOWN: BodyDirection.FORWARD,
        MapAction.UP: BodyDirection.BACK,
        MapAction.LEFT: BodyDirection.RIGHT,
        MapAction.RIGHT: BodyDirection.LEFT,
    },
    "facing_right": {
        MapAction.RIGHT: BodyDirection.FORWARD,
        MapAction.LEFT: BodyDirection.BACK,
        MapAction.DOWN: BodyDirection.RIGHT,
        MapAction.UP: BodyDirection.LEFT,
    },
    "facing_left": {
        MapAction.LEFT: BodyDirection.FORWARD,
        MapAction.RIGHT: BodyDirection.BACK,
        MapAction.UP: BodyDirection.RIGHT,
        MapAction.DOWN: BodyDirection.LEFT,
    },
}


def repo_root() -> Path:
    """Locate repository root from installed/source package layout."""
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "pyproject.toml").is_file() and (parent / "configs").is_dir():
            return parent
    return Path.cwd()


@dataclass
class GridMap:
    """FrozenLake map definition with optional cell weights and AprilTag mapping."""

    name: str
    grid: list[str]
    display_name: str = ""
    description: str = ""
    cell_weights: list[list[float]] | None = None
    tag_map: dict[int, tuple[int, int]] = field(default_factory=dict)
    notes: str = ""

    def __post_init__(self) -> None:
        self.grid = [row.strip().upper() for row in self.grid if row.strip()]
        if not self.grid:
            raise ValueError("GridMap cannot be empty.")
        cols = len(self.grid[0])
        if cols < 2 or len(self.grid) < 2:
            raise ValueError("GridMap must be at least 2x2.")
        starts: list[tuple[int, int]] = []
        goals: list[tuple[int, int]] = []
        for r, row in enumerate(self.grid):
            if len(row) != cols:
                raise ValueError(f"Non-rectangular grid at row {r}: expected {cols}, got {len(row)}.")
            for c, ch in enumerate(row):
                if ch not in VALID_CELL_CHARS:
                    raise ValueError(f"Invalid cell character {ch!r} at ({r}, {c}).")
                if ch == "S":
                    starts.append((r, c))
                elif ch == "G":
                    goals.append((r, c))
        if len(starts) != 1:
            raise ValueError(f"GridMap must contain exactly 1 Start 'S', found {len(starts)}.")
        if len(goals) < 1:
            raise ValueError("GridMap must contain at least 1 Goal 'G'.")
        if self.cell_weights is not None:
            if len(self.cell_weights) != len(self.grid) or any(
                len(w_row) != cols for w_row in self.cell_weights
            ):
                raise ValueError("cell_weights dimensions must match grid dimensions.")
            self.cell_weights = [[float(v) for v in w_row] for w_row in self.cell_weights]

        normalized_tags: dict[int, tuple[int, int]] = {}
        for k, pos in self.tag_map.items():
            tag_id = int(k)
            r, c = int(pos[0]), int(pos[1])
            if not self.in_bounds(r, c):
                raise ValueError(f"tag_map entry {tag_id} -> ({r}, {c}) is out of bounds.")
            normalized_tags[tag_id] = (r, c)
        self.tag_map = normalized_tags
        if not self.display_name:
            self.display_name = self.name

    @property
    def rows(self) -> int:
        return len(self.grid)

    @property
    def cols(self) -> int:
        return len(self.grid[0])

    @property
    def num_states(self) -> int:
        return self.rows * self.cols

    @property
    def start_pos(self) -> tuple[int, int]:
        for r, row in enumerate(self.grid):
            for c, ch in enumerate(row):
                if ch == "S":
                    return (r, c)
        raise RuntimeError("Missing start cell.")

    @property
    def start_state(self) -> int:
        r, c = self.start_pos
        return self.pos_to_state(r, c)

    @property
    def goal_positions(self) -> list[tuple[int, int]]:
        return [(r, c) for r, row in enumerate(self.grid) for c, ch in enumerate(row) if ch == "G"]

    @property
    def hole_positions(self) -> list[tuple[int, int]]:
        return [(r, c) for r, row in enumerate(self.grid) for c, ch in enumerate(row) if ch == "H"]

    def in_bounds(self, row: int, col: int) -> bool:
        return 0 <= row < self.rows and 0 <= col < self.cols

    def pos_to_state(self, row: int, col: int) -> int:
        if not self.in_bounds(row, col):
            raise ValueError(f"Position ({row}, {col}) out of bounds for {self.rows}x{self.cols}.")
        return row * self.cols + col

    def state_to_pos(self, state: int) -> tuple[int, int]:
        if not (0 <= state < self.num_states):
            raise ValueError(f"State {state} out of range [0, {self.num_states - 1}].")
        return divmod(state, self.cols)

    def cell_at(self, row: int, col: int) -> str:
        return self.grid[row][col]

    def cell_at_state(self, state: int) -> str:
        r, c = self.state_to_pos(state)
        return self.grid[r][c]

    def weight_at(self, row: int, col: int) -> float:
        if self.cell_weights is None:
            return 1.0
        return float(self.cell_weights[row][col])

    def lookup_tag(self, tag_id: int) -> tuple[int, int] | None:
        return self.tag_map.get(int(tag_id))

    def compute_hash(self) -> str:
        payload = {
            "grid": self.grid,
            "cell_weights": self.cell_weights,
        }
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(canonical).hexdigest()[:16]

    def shortest_safe_path_length(self) -> int | None:
        """Compute shortest safe path length from S to any G avoiding H via BFS."""
        start = self.start_pos
        visited = {start}
        queue: deque[tuple[tuple[int, int], int]] = deque([(start, 0)])
        while queue:
            (r, c), dist = queue.popleft()
            if self.grid[r][c] == "G":
                return dist
            for action in MapAction:
                dr, dc = action.delta
                nr, nc = r + dr, c + dc
                if self.in_bounds(nr, nc) and (nr, nc) not in visited and self.grid[nr][nc] != "H":
                    visited.add((nr, nc))
                    queue.append(((nr, nc), dist + 1))
        return None

    def default_max_steps(self) -> int:
        """Match Gymnasium defaults: 100 for 4x4, 200 for 8x8 (scaled for custom sizes)."""
        if self.rows <= 4 and self.cols <= 4:
            return 100
        return max(200, self.num_states * 4)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "display_name": self.display_name,
            "description": self.description,
            "grid": list(self.grid),
            "cell_weights": self.cell_weights,
            "tag_map": {str(k): [v[0], v[1]] for k, v in sorted(self.tag_map.items())},
            "notes": self.notes,
        }

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GridMap:
        raw_tags = data.get("tag_map") or {}
        parsed_tags = {int(k): (int(v[0]), int(v[1])) for k, v in raw_tags.items()}
        return cls(
            name=str(data["name"]),
            display_name=str(data.get("display_name", data["name"])),
            description=str(data.get("description", "")),
            grid=list(data["grid"]),
            cell_weights=data.get("cell_weights"),
            tag_map=parsed_tags,
            notes=str(data.get("notes", "")),
        )

    @classmethod
    def load(cls, path_or_name: str | Path) -> GridMap:
        p = Path(path_or_name)
        if p.is_file():
            return cls.from_dict(json.loads(p.read_text(encoding="utf-8")))
        maps_dir = repo_root() / "configs" / "maps"
        candidates = [
            maps_dir / f"{path_or_name}.json",
            maps_dir / f"map_{path_or_name}.json",
        ]
        for cand in candidates:
            if cand.is_file():
                return cls.from_dict(json.loads(cand.read_text(encoding="utf-8")))
        raise FileNotFoundError(f"Map not found: {path_or_name!r} (checked {p} and {maps_dir})")


def list_available_maps(maps_dir: Path | None = None) -> list[GridMap]:
    directory = maps_dir or (repo_root() / "configs" / "maps")
    result: list[GridMap] = []
    if not directory.is_dir():
        return result
    for f in sorted(directory.glob("*.json")):
        try:
            result.append(GridMap.load(f))
        except Exception:
            continue
    return result


@dataclass
class SerialConfig:
    port: str = "COM5"
    baudrate: int = 500000
    resend_interval_sec: float = 0.1
    telemetry_stale_sec: float = 0.8


@dataclass
class AprilTagConfig:
    enabled: bool = False
    vision_mode: int = 3
    sample_window_sec: float = 0.8
    min_consistent_samples: int = 3
    pause_on_mismatch: bool = True


@dataclass
class ArenaConfig:
    """Field calibration & safety parameters jointly maintained by C (arena) and B (flight)."""

    arena_name: str = "lab_default_uncalibrated"
    calibrated: bool = False
    cell_size_cm: int = 54
    takeoff_height_cm: int = 70
    cruise_speed_cm_s: int = 30
    step_settle_sec: float = 2.5
    command_ack_timeout_sec: float = 3.0
    motion_timeout_sec: float = 6.0
    min_battery_voltage_v: float = 3.65
    ground_altitude_max_cm: int = 12
    heading_preset: str = "course_pdf_pilot_view"
    serial: SerialConfig = field(default_factory=SerialConfig)
    apriltag: AprilTagConfig = field(default_factory=AprilTagConfig)
    notes: str = ""

    def __post_init__(self) -> None:
        if self.heading_preset not in HEADING_PRESETS:
            raise ValueError(
                f"Unknown heading_preset {self.heading_preset!r}; choose from {sorted(HEADING_PRESETS)}"
            )
        if not (10 <= self.cell_size_cm <= 300):
            raise ValueError(f"cell_size_cm out of safe range [10, 300]: {self.cell_size_cm}")
        if not (30 <= self.takeoff_height_cm <= 200):
            raise ValueError(f"takeoff_height_cm out of safe range [30, 200]: {self.takeoff_height_cm}")
        if not (5 <= self.cruise_speed_cm_s <= 100):
            raise ValueError(f"cruise_speed_cm_s out of safe range [5, 100]: {self.cruise_speed_cm_s}")

    def map_action_to_body(self, action: MapAction | None) -> BodyDirection:
        """Convert a map action (or None for hold) to drone body-frame direction."""
        if action is None:
            return BodyDirection.HOLD
        return HEADING_PRESETS[self.heading_preset][MapAction(action)]

    def delta_to_map_action(self, delta: tuple[int, int]) -> MapAction | None:
        """Convert grid displacement (dr, dc) to MapAction, or None for zero displacement."""
        if delta == (0, 0):
            return None
        for action in MapAction:
            if action.delta == delta:
                return action
        raise ValueError(f"Unsupported non-unit grid delta: {delta}")

    def map_action_to_protocol_dir(self, action: MapAction | None) -> ProtocolMoveDir | None:
        body = self.map_action_to_body(action)
        return BODY_TO_PROTOCOL_DIR[body]

    def to_dict(self) -> dict[str, Any]:
        return {
            "arena_name": self.arena_name,
            "calibrated": self.calibrated,
            "notes": self.notes,
            "cell_size_cm": self.cell_size_cm,
            "takeoff_height_cm": self.takeoff_height_cm,
            "cruise_speed_cm_s": self.cruise_speed_cm_s,
            "step_settle_sec": self.step_settle_sec,
            "command_ack_timeout_sec": self.command_ack_timeout_sec,
            "motion_timeout_sec": self.motion_timeout_sec,
            "min_battery_voltage_v": self.min_battery_voltage_v,
            "ground_altitude_max_cm": self.ground_altitude_max_cm,
            "heading_preset": self.heading_preset,
            "heading_preset_options": list(HEADING_PRESETS.keys()),
            "serial": {
                "port": self.serial.port,
                "baudrate": self.serial.baudrate,
                "resend_interval_sec": self.serial.resend_interval_sec,
                "telemetry_stale_sec": self.serial.telemetry_stale_sec,
            },
            "apriltag": {
                "enabled": self.apriltag.enabled,
                "vision_mode": self.apriltag.vision_mode,
                "sample_window_sec": self.apriltag.sample_window_sec,
                "min_consistent_samples": self.apriltag.min_consistent_samples,
                "pause_on_mismatch": self.apriltag.pause_on_mismatch,
            },
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ArenaConfig:
        s = data.get("serial") or {}
        a = data.get("apriltag") or {}
        return cls(
            arena_name=str(data.get("arena_name", "lab_default")),
            calibrated=bool(data.get("calibrated", False)),
            cell_size_cm=int(data.get("cell_size_cm", 54)),
            takeoff_height_cm=int(data.get("takeoff_height_cm", 70)),
            cruise_speed_cm_s=int(data.get("cruise_speed_cm_s", 30)),
            step_settle_sec=float(data.get("step_settle_sec", 2.5)),
            command_ack_timeout_sec=float(data.get("command_ack_timeout_sec", 3.0)),
            motion_timeout_sec=float(data.get("motion_timeout_sec", 6.0)),
            min_battery_voltage_v=float(data.get("min_battery_voltage_v", 3.65)),
            ground_altitude_max_cm=int(data.get("ground_altitude_max_cm", 12)),
            heading_preset=str(data.get("heading_preset", "course_pdf_pilot_view")),
            serial=SerialConfig(
                port=str(s.get("port", "COM5")),
                baudrate=int(s.get("baudrate", 500000)),
                resend_interval_sec=float(s.get("resend_interval_sec", 0.1)),
                telemetry_stale_sec=float(s.get("telemetry_stale_sec", 0.8)),
            ),
            apriltag=AprilTagConfig(
                enabled=bool(a.get("enabled", False)),
                vision_mode=int(a.get("vision_mode", 3)),
                sample_window_sec=float(a.get("sample_window_sec", 0.8)),
                min_consistent_samples=int(a.get("min_consistent_samples", 3)),
                pause_on_mismatch=bool(a.get("pause_on_mismatch", True)),
            ),
            notes=str(data.get("notes", "")),
        )

    @classmethod
    def load(cls, path: str | Path | None = None) -> ArenaConfig:
        p = Path(path) if path is not None else (repo_root() / "configs" / "arena_default.json")
        if not p.is_file():
            return cls()
        return cls.from_dict(json.loads(p.read_text(encoding="utf-8")))
