"""Student B (Drone Control) standalone integration example — 100% offline, zero COM access.

Demonstrates:
(a) Subclassing `DroneController` to integrate a custom low-level flight driver and validating
    it against the unified contract.
(b) Running `FH0CSerialDroneController` end-to-end with in-memory `FakeSerialTransport`:
    connect -> preflight_check -> set_vision_mode(3) -> set_speed -> takeoff ->
    move(FORWARD) -> move(RIGHT) -> sample_apriltag -> AprilTagVerifier -> land -> disconnect.

Usage:
    python examples/b_controller_example.py
"""

from __future__ import annotations

import time

from frozenlake_drone.core import (
    BODY_TO_PROTOCOL_DIR,
    ActionStatus,
    AprilTagConfig,
    ArenaConfig,
    BodyDirection,
    CommandResult,
    GridMap,
    SerialConfig,
)
from frozenlake_drone.drone import (
    AprilTagVerifier,
    DroneController,
    FH0CSerialDroneController,
    FakeSerialTransport,
    TelemetrySnapshot,
    VisionSnapshot,
)


class CustomBDroneController(DroneController):
    """Minimal template showing how Student B plugs a custom hardware wrapper into DroneController."""

    def __init__(self, cell_size_cm: int = 54) -> None:
        self._cell_size_cm = int(cell_size_cm)
        self._connected = False
        self._in_air = False
        self._order = 0
        self._loc = [0.0, 0.0, 0.0]
        self.trace: list[str] = []

    @property
    def backend_name(self) -> str:
        return "custom_b_example"

    def connect(self) -> CommandResult:
        self._connected = True
        self.trace.append("connect")
        return CommandResult(status=ActionStatus.SUCCESS, message="CustomB connected.")

    def preflight_check(self) -> CommandResult:
        self.trace.append("preflight_check")
        return CommandResult(status=ActionStatus.SUCCESS, message="CustomB preflight OK (4.10V, z=1cm).")

    def takeoff(self, height_cm: int | None = None) -> CommandResult:
        h = 70 if height_cm is None else int(height_cm)
        self._order += 1
        self._in_air = True
        self._loc[2] = float(h)
        self.trace.append(f"takeoff({h})")
        return CommandResult(
            status=ActionStatus.SUCCESS,
            message=f"CustomB took off to {h}cm.",
            order_count=self._order,
            ack_received=True,
        )

    def set_speed(self, speed_cm_s: int | None = None) -> CommandResult:
        spd = 30 if speed_cm_s is None else int(speed_cm_s)
        self._order += 1
        self.trace.append(f"set_speed({spd})")
        return CommandResult(
            status=ActionStatus.SUCCESS,
            message=f"CustomB speed={spd}cm/s.",
            order_count=self._order,
            ack_received=True,
        )

    def set_vision_mode(self, mode: int = 3) -> CommandResult:
        self._order += 1
        self.trace.append(f"set_vision_mode({mode})")
        return CommandResult(
            status=ActionStatus.SUCCESS,
            message=f"CustomB vision_mode={mode}.",
            order_count=self._order,
            ack_received=True,
        )

    def move(self, direction: BodyDirection, distance_cm: int | None = None) -> CommandResult:
        if direction is BodyDirection.HOLD:
            return self.hold()
        dist = self._cell_size_cm if distance_cm is None else int(distance_cm)
        proto_dir = BODY_TO_PROTOCOL_DIR[direction]
        assert proto_dir is not None
        self._order += 1
        if direction is BodyDirection.FORWARD:
            self._loc[1] += dist
        elif direction is BodyDirection.BACK:
            self._loc[1] -= dist
        elif direction is BodyDirection.RIGHT:
            self._loc[0] += dist
        elif direction is BodyDirection.LEFT:
            self._loc[0] -= dist
        self.trace.append(f"move({direction.value}, proto={int(proto_dir)}, {dist}cm)")
        return CommandResult(
            status=ActionStatus.SUCCESS,
            message=f"CustomB moved {direction.value} {dist}cm.",
            body_direction=direction,
            protocol_dir=int(proto_dir),
            distance_cm=dist,
            order_count=self._order,
            ack_received=True,
        )

    def hold(self, duration_sec: float | None = None) -> CommandResult:
        self.trace.append("hold")
        return CommandResult(
            status=ActionStatus.HELD_IN_PLACE,
            message="CustomB held in place.",
            body_direction=BodyDirection.HOLD,
            ack_received=True,
        )

    def land(self) -> CommandResult:
        self._order += 1
        self._in_air = False
        self._loc[2] = 0.0
        self.trace.append("land")
        return CommandResult(
            status=ActionStatus.SUCCESS,
            message="CustomB landed.",
            order_count=self._order,
            ack_received=True,
        )

    def emergency_stop(self) -> CommandResult:
        self._in_air = False
        self.trace.append("emergency_stop")
        return CommandResult(
            status=ActionStatus.ABORTED,
            message="CustomB emergency stopped.",
            position_uncertain=True,
        )

    def disconnect(self) -> None:
        self._connected = False
        self.trace.append("disconnect")

    def get_telemetry(self) -> TelemetrySnapshot | None:
        return TelemetrySnapshot(
            timestamp=time.monotonic(),
            connected=self._connected,
            in_air=self._in_air,
            battery_v=4.10,
            ssi=90,
            state_flags=0,
            altitude_cm=self._loc[2],
            loc_cm=(self._loc[0], self._loc[1], self._loc[2]),
            imu_deg=(0.0, 0.0, 0.0),
            order_count=self._order,
            stale=False,
        )

    def get_vision(self) -> VisionSnapshot | None:
        return VisionSnapshot(
            timestamp=time.monotonic(),
            flag=0,
            apriltag_detected=False,
            tag_id=None,
            stale=False,
        )

    def sample_apriltag(
        self,
        window_sec: float | None = None,
        min_consistent: int | None = None,
    ) -> tuple[int | None, int]:
        return None, 0


def run_part_a_custom_controller() -> None:
    print("=== Part (a): Custom DroneController Subclass Contract Verification ===")
    ctrl = CustomBDroneController(cell_size_cm=54)
    assert isinstance(ctrl, DroneController)
    assert ctrl.connect().status is ActionStatus.SUCCESS
    assert ctrl.preflight_check().status is ActionStatus.SUCCESS
    assert ctrl.set_speed(30).status is ActionStatus.SUCCESS
    assert ctrl.takeoff(70).status is ActionStatus.SUCCESS
    assert ctrl.move(BodyDirection.FORWARD, 54).status is ActionStatus.SUCCESS
    assert ctrl.move(BodyDirection.HOLD).status is ActionStatus.HELD_IN_PLACE
    assert ctrl.land().status is ActionStatus.SUCCESS
    ctrl.disconnect()
    print(f"Backend: {ctrl.backend_name}")
    print(f"Trace  : {' -> '.join(ctrl.trace)}")
    print()


def run_part_b_offline_fh0c_serial() -> None:
    print("=== Part (b): Offline FH0CSerialDroneController + FakeSerialTransport ===")
    arena = ArenaConfig(
        cell_size_cm=54,
        takeoff_height_cm=70,
        cruise_speed_cm_s=30,
        step_settle_sec=0.05,
        command_ack_timeout_sec=1.0,
        serial=SerialConfig(port="COM_VIRTUAL_FAKE", resend_interval_sec=0.02, telemetry_stale_sec=0.8),
        apriltag=AprilTagConfig(enabled=True, vision_mode=3, sample_window_sec=0.3, min_consistent_samples=3),
    )

    grid_map = GridMap(
        name="example_4x4",
        grid=["SFFF", "FHFH", "FFFH", "HFFG"],
        tag_map={0: (0, 0), 4: (1, 0), 5: (1, 1)},
    )

    # Simulate a flight controller that already had order_count=12 from a previous run
    fake_transport = FakeSerialTransport(
        battery_v=4.12,
        altitude_cm=2,
        initial_order_count=12,
        telemetry_interval_sec=0.015,
    )

    # Note: transport is injected, so NO real COM port is ever opened!
    controller = FH0CSerialDroneController(arena_config=arena, transport=fake_transport)
    verifier = AprilTagVerifier(grid_map=grid_map, config=arena.apriltag)

    try:
        res_conn = controller.connect()
        print(f"[1] connect        : {res_conn.status.value} | {res_conn.message}")
        assert res_conn.status is ActionStatus.SUCCESS

        res_pre = controller.preflight_check()
        print(f"[2] preflight      : {res_pre.status.value} | {res_pre.message}")
        assert res_pre.status is ActionStatus.SUCCESS

        res_vis = controller.set_vision_mode(3)
        print(f"[3] vision_mode(3) : {res_vis.status.value} | order={res_vis.order_count} | {res_vis.message}")
        assert res_vis.status is ActionStatus.SUCCESS

        res_spd = controller.set_speed(30)
        print(f"[4] set_speed(30)  : {res_spd.status.value} | order={res_spd.order_count} | {res_spd.message}")
        assert res_spd.status is ActionStatus.SUCCESS

        res_to = controller.takeoff(70)
        print(f"[5] takeoff(70)    : {res_to.status.value} | order={res_to.order_count} | {res_to.message}")
        assert res_to.status is ActionStatus.SUCCESS

        res_fwd = controller.move(BodyDirection.FORWARD, 54)
        print(f"[6] move(FORWARD)  : {res_fwd.status.value} | order={res_fwd.order_count} | {res_fwd.message}")
        assert res_fwd.status is ActionStatus.SUCCESS

        res_right = controller.move(BodyDirection.RIGHT, 54)
        print(f"[7] move(RIGHT)    : {res_right.status.value} | order={res_right.order_count} | {res_right.message}")
        assert res_right.status is ActionStatus.SUCCESS

        # Simulate drone hovering over cell (1, 1) with AprilTag id=5 visible to downward camera
        fake_transport.set_simulated_apriltag(tag_id=5, detected=True)
        tag_id, count = controller.sample_apriltag(window_sec=0.3, min_consistent=3)
        check = verifier.verify(controller, expected_pos=(1, 1))
        print(f"[8] apriltag       : tag_id={tag_id}, count={count} | matched={check.matched} | {check.message}")
        assert tag_id == 5 and check.matched is True

        telem = controller.get_telemetry()
        assert telem is not None
        print(f"    telemetry      : loc_cm={telem.loc_cm}, battery={telem.battery_v}V, order={telem.order_count}")
        assert telem.loc_cm == (54.0, 54.0, 70.0)

        res_land = controller.land()
        print(f"[9] land           : {res_land.status.value} | order={res_land.order_count} | {res_land.message}")
        assert res_land.status is ActionStatus.SUCCESS
        print(f"Total TX frames sent to FakeSerialTransport: {len(fake_transport.sent_frames)}")
    finally:
        controller.disconnect()
        print("[10] disconnect    : clean shutdown complete.")


def main() -> None:
    run_part_a_custom_controller()
    run_part_b_offline_fh0c_serial()
    print("\nALL OFFLINE B-CONTROLLER EXAMPLES PASSED.")


if __name__ == "__main__":
    main()
