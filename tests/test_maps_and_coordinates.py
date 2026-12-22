"""Tests for GridMap validation, hashing, and MapAction/BodyDirection/ProtocolMoveDir separation."""

from __future__ import annotations

import pytest

from frozenlake_drone.core import (
    BODY_TO_PROTOCOL_DIR,
    ArenaConfig,
    BodyDirection,
    GridMap,
    HEADING_PRESETS,
    MapAction,
    ProtocolMoveDir,
)


def test_standard_maps_load_and_shortest_paths():
    m4 = GridMap.load("4x4_standard")
    assert (m4.rows, m4.cols) == (4, 4)
    assert m4.start_pos == (0, 0)
    assert m4.goal_positions == [(3, 3)]
    assert len(m4.hole_positions) == 4
    assert m4.shortest_safe_path_length() == 6

    m8 = GridMap.load("8x8_standard")
    assert (m8.rows, m8.cols) == (8, 8)
    assert m8.start_pos == (0, 0)
    assert m8.goal_positions == [(7, 7)]
    assert len(m8.hole_positions) == 10
    assert m8.shortest_safe_path_length() == 14


def test_weighted_maps_match_obstacles_but_differ_in_hash():
    m4 = GridMap.load("4x4_standard")
    m4w = GridMap.load("4x4_weighted")
    assert m4.grid == m4w.grid
    assert m4.compute_hash() != m4w.compute_hash()
    assert m4w.weight_at(1, 2) > m4.weight_at(1, 2)


def test_action_body_protocol_separation():
    """Verify Gym MapAction IDs (0..3) are NEVER conflated with FH0C protocol bytes (1..4)."""
    arena = ArenaConfig(heading_preset="course_pdf_pilot_view")
    # Week 16 PDF + demo video mapping: DOWN(1)->FORWARD(1), UP(3)->BACK(2), LEFT(0)->LEFT(3), RIGHT(2)->RIGHT(4)
    assert arena.map_action_to_body(MapAction.LEFT) == BodyDirection.LEFT
    assert arena.map_action_to_body(MapAction.DOWN) == BodyDirection.FORWARD
    assert arena.map_action_to_body(MapAction.RIGHT) == BodyDirection.RIGHT
    assert arena.map_action_to_body(MapAction.UP) == BodyDirection.BACK

    assert arena.map_action_to_protocol_dir(MapAction.LEFT) == ProtocolMoveDir.LEFT  # 3 != 0
    assert arena.map_action_to_protocol_dir(MapAction.DOWN) == ProtocolMoveDir.FORWARD  # 1
    assert arena.map_action_to_protocol_dir(MapAction.RIGHT) == ProtocolMoveDir.RIGHT  # 4 != 2
    assert arena.map_action_to_protocol_dir(MapAction.UP) == ProtocolMoveDir.BACK  # 2 != 3
    assert arena.map_action_to_protocol_dir(None) is None
    assert BODY_TO_PROTOCOL_DIR[BodyDirection.HOLD] is None


def test_rigid_heading_presets_are_bijections():
    for preset_name, mapping in HEADING_PRESETS.items():
        assert set(mapping.keys()) == set(MapAction), f"{preset_name} missing MapAction"
        assert set(mapping.values()) == {
            BodyDirection.FORWARD,
            BodyDirection.BACK,
            BodyDirection.LEFT,
            BodyDirection.RIGHT,
        }, f"{preset_name} is not a bijection"


def test_grid_map_validation_errors():
    with pytest.raises(ValueError):
        GridMap(name="bad_no_start", grid=["FFF", "FHG"])
    with pytest.raises(ValueError):
        GridMap(name="bad_no_goal", grid=["SFF", "FHF"])
    with pytest.raises(ValueError):
        GridMap(name="bad_rect", grid=["SFF", "FG"])
    with pytest.raises(ValueError):
        GridMap(name="bad_tag", grid=["SF", "FG"], tag_map={7: (5, 5)})
