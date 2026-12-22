"""Comprehensive offline tests for FH0C V6 protocol, FH0CSerialDroneController, and MockDroneController.

SAFETY: All tests run 100% offline with FakeSerialTransport or MockDroneController;
no real COM serial port is ever opened or probed.
"""

from __future__ import annotations

import pytest

from frozenlake_drone.core import (
    ActionStatus,
    AprilTagConfig,
    ArenaConfig,
    BodyDirection,
    GridMap,
    ProtocolMoveDir,
    SerialConfig,
)
from frozenlake_drone.drone import (
    CMD_MOVE,
    RX_BASE_LEN,
    RX_HEAD,
    TX_FRAME_SIZE,
    VISION_FLAG_APRILTAG,
    AprilTagVerifier,
    FH0CCommandBuilder,
    FH0CSerialDroneController,
    FH0CStreamParser,
    FakeSerialTransport,
    FaultSpec,
    MockDroneController,
    checksum8,
    encode_base_frame,
    encode_generic_rx_frame,
    encode_vision_frame,
    join_single_control,
)


def _reference_ps1_command_frame(command: int, sequence: int, args: list[int]) -> bytes:
    """Exact Python mirror of Week 13 fh0c_flight_probe.ps1 New-CommandFrame."""
    frame = bytearray(32)
    frame[0] = 0xBB
    frame[1] = 29
    frame[2] = 0xF3
    payload = bytes([0, command, sequence] + args)
    frame[3 : 3 + len(payload)] = payload
    frame[16 : 16 + len(payload)] = payload
    frame[29] = 100
    frame[30] = 0
    frame[31] = sum(frame[:-1]) & 0xFF
    return bytes(frame)


def _fast_arena(*, apriltag_enabled: bool = False) -> ArenaConfig:
    return ArenaConfig(
        cell_size_cm=54,
        takeoff_height_cm=70,
        cruise_speed_cm_s=30,
        step_settle_sec=0.03,
        command_ack_timeout_sec=0.25,
        min_battery_voltage_v=3.65,
        ground_altitude_max_cm=12,
        serial=SerialConfig(
            port="COM_OFFLINE_TEST",
            baudrate=500000,
            resend_interval_sec=0.015,
            telemetry_stale_sec=0.5,
        ),
        apriltag=AprilTagConfig(
            enabled=apriltag_enabled,
            vision_mode=3,
            sample_window_sec=0.25,
            min_consistent_samples=3,
            pause_on_mismatch=True,
        ),
    )


class TestFH0CProtocolEncoding:
    """Verify exact byte-level parity with Week 13 fh0c_flight_probe.ps1 and Week 15/16 manuals."""

    def test_week13_probe_exact_hex_vectors(self) -> None:
        builder = FH0CCommandBuilder()

        # Vector 1 from fh0c_flight_probe.ps1 line 54:
        # New-CommandFrame 0 5 @(70, 0, 50, 0)
        takeoff_frame, seq = builder.build_takeoff(70, tag_dis=50, is_goto=0, order_count=5)
        assert seq == 5
        assert len(takeoff_frame) == TX_FRAME_SIZE
        assert takeoff_frame.hex().upper() == (
            "BB1DF30000054600320000000000000000000546003200000000000000640029"
        )

        # Vector 2 from fh0c_flight_probe.ps1 line 55:
        # New-CommandFrame 5 7 @(1, 25, 0)
        move_frame, seq = builder.build_move(ProtocolMoveDir.FORWARD, 25, order_count=7)
        assert seq == 7
        assert move_frame.hex().upper() == (
            "BB1DF3000507011900000000000000000005070119000000000000000064007B"
        )

        # Vector 3 from fh0c_flight_probe.ps1 line 173:
        # New-CommandFrame 1 3 @(1)
        mode_frame, seq = builder.build_airplane_mode(1, order_count=3)
        assert seq == 3
        assert mode_frame == _reference_ps1_command_frame(1, 3, [1])

        # Vector 4 from fh0c_flight_probe.ps1 line 193:
        # New-CommandFrame 254 9 @(0)
        land_frame, seq = builder.build_land(order_count=9)
        assert seq == 9
        assert land_frame == _reference_ps1_command_frame(0xFE, 9, [0])

        # Vector 5 from Week 16 PDF (vision_mode(3)):
        # CMD=0x0E, mode=3, lab=[0]*6, param=0
        vis_frame, seq = builder.build_vision_mode(3, order_count=1)
        assert seq == 1
        assert vis_frame == _reference_ps1_command_frame(0x0E, 1, [3])

    def test_all_remaining_commands_and_validation(self) -> None:
        builder = FH0CCommandBuilder()

        spd_frame, _ = builder.build_speed(30, order_count=2)
        assert spd_frame == _reference_ps1_command_frame(0x02, 2, [30, 0])

        arrive_frame, _ = builder.build_arrive(100, -50, 70, order_count=3)
        assert arrive_frame[3:12] == bytes([0x00, 0x09, 0x03]) + (100).to_bytes(2, "little", signed=True) + (
            -50
        ).to_bytes(2, "little", signed=True) + (70).to_bytes(2, "little", signed=True)
        assert arrive_frame[3:16] == arrive_frame[16:29]
        assert checksum8(arrive_frame[:-1]) == arrive_frame[-1]

        rot_frame, _ = builder.build_rotate(-90, order_count=4)
        assert rot_frame[3:8] == bytes([0x00, 0x0A, 0x04]) + (-90).to_bytes(2, "little", signed=True)

        high_frame, _ = builder.build_high(85, order_count=5)
        assert high_frame == _reference_ps1_command_frame(0x0B, 5, [85, 0])

        led_frame, _ = builder.build_led(1, 255, 128, 10, order_count=6)
        assert led_frame == _reference_ps1_command_frame(0x0D, 6, [1, 255, 128, 10])

        hover_frame, _ = builder.build_hover(order_count=7)
        assert hover_frame == _reference_ps1_command_frame(0xFE, 7, [4])

        # Vision mode 4 with signed LAB thresholds
        blob_frame, _ = builder.build_vision_mode(4, lab=(10, 80, -20, 30, -15, 25), param=0, order_count=8)
        assert blob_frame[3:15] == bytes([0x00, 0x0E, 0x08, 4, 10, 80, 236, 30, 241, 25, 0, 0])
        assert checksum8(blob_frame[:-1]) == blob_frame[-1]

        # Strict payload and parameter validation
        with pytest.raises(ValueError):
            join_single_control(b"\x00" * 12)
        with pytest.raises(ValueError):
            join_single_control(b"\x00" * 14)
        with pytest.raises(ValueError):
            builder.build_move(0, 50)
        with pytest.raises(ValueError):
            builder.build_move(11, 50)
        with pytest.raises(ValueError):
            builder.build_airplane_mode(5)
        with pytest.raises(ValueError):
            builder.build_speed(201)
        with pytest.raises(ValueError):
            builder.build_vision_mode(1)

    def test_order_count_wraparound_skips_zero_and_syncs_from_telemetry(self) -> None:
        builder = FH0CCommandBuilder()
        seen = [builder.next_order_count() for _ in range(260)]
        assert 0 not in seen
        assert seen[:126] == list(range(1, 127))
        assert seen[126:252] == list(range(1, 127))

        # Restart collision avoidance via sync_from_telemetry
        builder.sync_from_telemetry(42)
        _, next_seq = builder.build_hover()
        assert next_seq == 43

        builder.sync_from_telemetry(126)
        _, wrapped_seq = builder.build_hover()
        assert wrapped_seq == 1  # skips 0!

        builder.sync_from_telemetry(0)
        _, after_zero_seq = builder.build_hover()
        assert after_zero_seq == 1


class TestFH0CStreamParser:
    """Verify streaming frame reassembly, signed coordinates, coexisting-frame skipping, and freshness."""

    def test_partial_signed_base_and_vision_frames(self) -> None:
        now = [100.0]
        parser = FH0CStreamParser(clock=lambda: now[0])

        # Exact pose values from fh0c_flight_probe.ps1 lines 64-74: Right=-2, Forward=22, Height=50
        base_raw = encode_base_frame(
            vol_v=4.1,
            ssi=88,
            state=0x0102,
            imu_deg=(-1.5, 2.3, 180.0),
            loc_cm=(-2, 22, 50),
            loc_err=(1, -1, 0),
            order_count=17,
        )
        assert len(base_raw) == 30
        assert base_raw[0] == RX_HEAD and base_raw[1] == RX_BASE_LEN and base_raw[2] == 1

        # Push in two split chunks
        assert parser.push(base_raw[:10]) == []
        assert parser.get_base() is None
        parsed = parser.push(base_raw[10:])
        assert len(parsed) == 1
        base = parser.get_base()
        assert base is not None
        assert base.loc_cm == (-2, 22, 50)
        assert base.vol_v == pytest.approx(4.1)
        assert base.imu_deg == (-1.5, 2.3, 180.0)
        assert base.order_count == 17
        assert parser.is_base_fresh(0.8)

        # Vision frame with AprilTag bit4=1
        vis_raw = encode_vision_frame(flag=VISION_FLAG_APRILTAG, tag_id=14, blob_count=0)
        assert len(vis_raw) == 17
        parsed_vis = parser.push(vis_raw[:5]) + parser.push(vis_raw[5:])
        assert len(parsed_vis) == 1
        vis = parser.get_vision()
        assert vis is not None
        assert vis.apriltag_detected is True
        assert vis.tag_id == 14
        assert parser.is_vision_fresh(0.8)

        # Advance clock past stale threshold
        now[0] += 1.0
        assert not parser.is_base_fresh(0.8)
        assert not parser.is_vision_fresh(0.8)

    def test_garbage_coexisting_frames_and_bad_checksum_filtering(self) -> None:
        parser = FH0CStreamParser()

        # Real-hardware coexisting frames: 1b03 (len=27, fun=0x03), 1a30 (len=26, fun=0x30), 13f1 (len=19, fun=0xF1)
        f_1b03 = encode_generic_rx_frame(0x03, bytes(26))
        f_1a30 = encode_generic_rx_frame(0x30, bytes(25))
        f_13f1 = encode_generic_rx_frame(0xF1, bytes(18))

        # Corrupt checksum base frame
        bad_base = bytearray(encode_base_frame(loc_cm=(99, 99, 99), order_count=99))
        bad_base[-1] ^= 0x01

        good_base = encode_base_frame(vol_v=3.9, loc_cm=(10, 20, 70), order_count=23)

        stream = b"\x00\xFF\x12\xAA\x00" + f_1b03 + bytes(bad_base) + f_1a30 + f_13f1 + good_base
        parsed = parser.push(stream)
        assert len(parsed) == 1
        base = parser.get_base()
        assert base is not None
        assert base.loc_cm == (10, 20, 70)
        assert base.order_count == 23

        stats = parser.get_stats()
        assert stats["base_frames"] == 1
        assert stats["ignored_frames"] == 3
        assert stats["checksum_errors"] >= 1


class TestFH0CSerialControllerOffline:
    """Offline safety-gate and end-to-end driver tests using FakeSerialTransport."""

    def test_safety_gate_blocks_real_serial_by_default(self) -> None:
        ctrl = FH0CSerialDroneController(arena_config=_fast_arena(), port="COM99")
        with pytest.raises(RuntimeError, match="allow_real_serial"):
            ctrl.connect()
        # Safe to call disconnect even after rejected connect
        ctrl.disconnect()

    def test_preflight_blocks_low_battery(self) -> None:
        transport = FakeSerialTransport(battery_v=3.45, altitude_cm=2)
        ctrl = FH0CSerialDroneController(arena_config=_fast_arena(), transport=transport)
        try:
            assert ctrl.connect().status is ActionStatus.SUCCESS
            res = ctrl.preflight_check()
            assert res.status is ActionStatus.FAILED
            assert "电压" in res.message
        finally:
            ctrl.disconnect()

    def test_preflight_blocks_abnormal_ground_altitude(self) -> None:
        transport = FakeSerialTransport(battery_v=4.1, altitude_cm=35)
        ctrl = FH0CSerialDroneController(arena_config=_fast_arena(), transport=transport)
        try:
            assert ctrl.connect().status is ActionStatus.SUCCESS
            res = ctrl.preflight_check()
            assert res.status is ActionStatus.FAILED
            assert "高度" in res.message
        finally:
            ctrl.disconnect()

    def test_preflight_blocks_stale_or_missing_telemetry(self) -> None:
        transport = FakeSerialTransport(auto_telemetry=False, auto_respond=False)
        arena = _fast_arena()
        arena.serial.telemetry_stale_sec = 0.12
        ctrl = FH0CSerialDroneController(arena_config=arena, transport=transport)
        try:
            assert ctrl.connect().status is ActionStatus.SUCCESS
            res = ctrl.preflight_check()
            assert res.status is ActionStatus.FAILED
            assert "遥测" in res.message
        finally:
            ctrl.disconnect()

    def test_happy_path_takeoff_move_ack_apriltag_and_land(self) -> None:
        arena = _fast_arena(apriltag_enabled=True)
        transport = FakeSerialTransport(
            battery_v=4.15,
            altitude_cm=1,
            initial_order_count=20,
            ack_after_writes=2,  # Exercises resend loop before ACK arrives!
            telemetry_interval_sec=0.015,
        )
        ctrl = FH0CSerialDroneController(arena_config=arena, transport=transport)
        grid_map = GridMap(name="t4", grid=["SFFF", "FHFH", "FFFH", "HFFG"], tag_map={7: (1, 1)})
        verifier = AprilTagVerifier(grid_map=grid_map, config=arena.apriltag)

        try:
            assert ctrl.connect().status is ActionStatus.SUCCESS
            pre = ctrl.preflight_check()
            assert pre.status is ActionStatus.SUCCESS
            assert pre.order_count == 20  # synced with flight controller

            vis_res = ctrl.set_vision_mode(3)
            assert vis_res.status is ActionStatus.SUCCESS
            assert vis_res.order_count == 21  # guaranteed != 20!

            spd_res = ctrl.set_speed(30)
            assert spd_res.status is ActionStatus.SUCCESS
            assert spd_res.order_count == 22

            to_res = ctrl.takeoff(70)
            assert to_res.status is ActionStatus.SUCCESS
            assert to_res.ack_received is True

            mv1 = ctrl.move(BodyDirection.FORWARD, 54)
            assert mv1.status is ActionStatus.SUCCESS
            assert mv1.protocol_dir == int(ProtocolMoveDir.FORWARD)
            assert mv1.ack_received is True
            assert mv1.position_uncertain is False

            mv2 = ctrl.move(BodyDirection.RIGHT, 54)
            assert mv2.status is ActionStatus.SUCCESS
            assert mv2.protocol_dir == int(ProtocolMoveDir.RIGHT)

            # HOLD must NOT issue a CMD_MOVE frame
            tx_before_hold = len(transport.sent_frames)
            hold_res = ctrl.move(BodyDirection.HOLD)
            assert hold_res.status is ActionStatus.HELD_IN_PLACE
            assert hold_res.protocol_dir is None
            new_frames = transport.sent_frames[tx_before_hold:]
            # None of the frames sent during hold should be a newly allocated HOLD move command
            assert all(f[4] != CMD_MOVE or f[5] == mv2.order_count for f in new_frames)

            # AprilTag sampling & verification
            transport.set_simulated_apriltag(tag_id=7, detected=True)
            tag_id, count = ctrl.sample_apriltag(window_sec=0.25, min_consistent=3)
            assert tag_id == 7 and count >= 3
            check = verifier.verify(ctrl, expected_pos=(1, 1))
            assert check.enabled is True and check.detected is True and check.matched is True
            assert check.should_pause is False

            telem = ctrl.get_telemetry()
            assert telem is not None
            assert telem.loc_cm == (54.0, 54.0, 70.0)

            land_res = ctrl.land()
            assert land_res.status is ActionStatus.SUCCESS
            assert land_res.ack_received is True
        finally:
            ctrl.disconnect()
            ctrl.disconnect()  # Idempotent

    def test_move_ack_timeout_sets_position_uncertain_true(self) -> None:
        arena = _fast_arena()
        arena.command_ack_timeout_sec = 0.15
        transport = FakeSerialTransport(
            battery_v=4.1,
            altitude_cm=2,
            drop_ack_cmds={CMD_MOVE},  # takeoff succeeds, move ACK is dropped!
            telemetry_interval_sec=0.015,
        )
        ctrl = FH0CSerialDroneController(arena_config=arena, transport=transport)
        try:
            assert ctrl.connect().status is ActionStatus.SUCCESS
            assert ctrl.preflight_check().status is ActionStatus.SUCCESS
            assert ctrl.takeoff(70).status is ActionStatus.SUCCESS

            mv = ctrl.move(BodyDirection.FORWARD, 54)
            assert mv.status is ActionStatus.TIMEOUT
            assert mv.ack_received is False
            assert mv.position_uncertain is True

            # Emergency stop should still safely land even after timeout
            emg = ctrl.emergency_stop()
            assert emg.status is ActionStatus.ABORTED
            assert emg.ack_received is True
        finally:
            ctrl.disconnect()


class TestMockControllerAndAprilTagVerifier:
    """Verify MockDroneController fault injection, command history, and AprilTagVerifier."""

    def test_mock_fault_injection_and_apriltag_modes(self) -> None:
        grid_map = GridMap(
            name="m4",
            grid=["SFFF", "FHFH", "FFFH", "HFFG"],
            tag_map={0: (0, 0), 1: (0, 1), 4: (1, 0)},
        )
        arena = _fast_arena(apriltag_enabled=False)
        mock = MockDroneController(arena_config=arena, grid_map=grid_map)

        # Disabled AprilTagVerifier skips cleanly
        verifier_off = AprilTagVerifier(grid_map=grid_map, config=arena.apriltag)
        skip_res = verifier_off.verify(mock, expected_pos=(0, 0))
        assert skip_res.enabled is False and skip_res.should_pause is False

        # Preflight low_battery fault -> clear -> pass
        assert mock.connect().status is ActionStatus.SUCCESS
        mock.schedule_fault(FaultSpec("low_battery"))
        assert mock.preflight_check().status is ActionStatus.FAILED
        mock.clear_faults()
        assert mock.preflight_check().status is ActionStatus.SUCCESS
        assert mock.takeoff().status is ActionStatus.SUCCESS

        # Move 1: failed_before_send -> position_uncertain=False
        mock.schedule_fault(FaultSpec("failed_before_send", at_move_index=1))
        r1 = mock.move(BodyDirection.FORWARD, 54)
        assert r1.status is ActionStatus.FAILED and r1.position_uncertain is False

        # Move 2: timeout -> position_uncertain=True
        mock.schedule_fault(FaultSpec("timeout", at_move_index=2))
        r2 = mock.move(BodyDirection.RIGHT, 54)
        assert r2.status is ActionStatus.TIMEOUT and r2.position_uncertain is True

        # Move 3: nominal success + AprilTag mismatch fault
        mock.schedule_fault(FaultSpec("apriltag_mismatch", at_move_index=3, custom_tag_id=1))
        r3 = mock.move(BodyDirection.FORWARD, 54)
        assert r3.status is ActionStatus.SUCCESS
        mock.sync_grid_position(1, 0)

        verifier_on = AprilTagVerifier(
            grid_map=grid_map,
            config=AprilTagConfig(enabled=True, min_consistent_samples=3, pause_on_mismatch=True),
        )
        mismatch = verifier_on.verify(mock, expected_pos=(1, 0))
        assert mismatch.enabled is True and mismatch.detected is True
        assert mismatch.tag_id == 1 and mismatch.mapped_pos == (0, 1)
        assert mismatch.matched is False and mismatch.should_pause is True

        # Next check without fault should match (1, 0) -> tag_id=4
        matched = verifier_on.verify(mock, expected_pos=(1, 0))
        assert matched.matched is True and matched.tag_id == 4 and matched.should_pause is False

        # HOLD records hold without emitting a move
        hold_res = mock.move(BodyDirection.HOLD)
        assert hold_res.status is ActionStatus.HELD_IN_PLACE
        assert mock.command_history[-1]["command"] == "hold"

        assert mock.land().status is ActionStatus.SUCCESS
        mock.disconnect()
