"""Core domain models, map loaders, and FrozenLake transition kernel."""

from .environment import FrozenLakeGridEnv, TransitionKernel, build_gymnasium_reference_env
from .maps import HEADING_PRESETS, AprilTagConfig, ArenaConfig, GridMap, SerialConfig, list_available_maps, repo_root
from .types import (
    BODY_TO_PROTOCOL_DIR,
    ActionStatus,
    BodyDirection,
    BoundaryPolicy,
    CommandResult,
    EpisodeOutcome,
    EpisodeRecord,
    ExecutionMode,
    MapAction,
    PositionSource,
    ProtocolMoveDir,
    RewardConfig,
    StepRecord,
    TransitionOutcome,
)

__all__ = [
    "ActionStatus",
    "AprilTagConfig",
    "ArenaConfig",
    "BODY_TO_PROTOCOL_DIR",
    "BodyDirection",
    "BoundaryPolicy",
    "CommandResult",
    "EpisodeOutcome",
    "EpisodeRecord",
    "ExecutionMode",
    "FrozenLakeGridEnv",
    "GridMap",
    "HEADING_PRESETS",
    "MapAction",
    "PositionSource",
    "ProtocolMoveDir",
    "RewardConfig",
    "SerialConfig",
    "StepRecord",
    "TransitionKernel",
    "TransitionOutcome",
    "build_gymnasium_reference_env",
    "list_available_maps",
    "repo_root",
]
