"""Safe, bug-fixed FH0C V6 serial drone controller with injectable in-memory FakeSerialTransport.

SAFETY POLICY:
- Real COM serial ports are NEVER opened unless `allow_real_serial=True` is explicitly passed.
- Offline testing and development must inject `FakeSerialTransport`.
- No automatic takeoff entrypoint exists in this module.
"""

from __future__ import annotations

from collections import Counter
from struct import unpack_from
import threading
import time
from typing import Callable, Protocol, runtime_checkable

from frozenlake_drone.core import (
    BODY_TO_PROTOCOL_DIR,
    ActionStatus,
    ArenaConfig,
    BodyDirection,
    CommandResult,
    ProtocolMoveDir,
)

from .fh0c_protocol import (
    CMD_AIRPLANE_MODE,
    CMD_HIGH,
    CMD_MOVE,
    CMD_SPECIAL,
    CMD_SPEED,
    CMD_TAKEOFF,
    CMD_VISION_MODE,
    SPECIAL_MODE_LAND,
    TX_FRAME_SIZE,
    TX_FUN_SINGLE,
    TX_HEAD,
    TX_LEN,
    VISION_FLAG_APRILTAG,
    FH0CCommandBuilder,
    FH0CStreamParser,
    checksum8,
    encode_base_frame,
    encode_vision_frame,
)
from .interface import DroneController, TelemetrySnapshot, VisionSnapshot


@runtime_checkable
class SerialTransport(Protocol):
    """Minimal transport interface satisfied by both pyserial.Serial and FakeSerialTransport."""

    def read(self, size: int) -> bytes: ...

    def write(self, data: bytes) -> int: ...

    def close(self) -> None: ...

    @property
    def is_open(self) -> bool: ...


class FakeSerialTransport:
    """In-memory bidirectional FH0C V6 flight-controller simulator for offline tests.

    Never touches any real COM port. Simulates base/vision telemetry frames, order_count ACKs,
    ACK delays/drops, low battery, abnormal altitude, stale telemetry, and link disconnection.
    """

    def __init__(
        self,
        *,
        battery_v: float = 4.15,
        altitude_cm: int = 2,
        initial_order_count: int = 0,
        loc_xy_cm: tuple[int, int] = (0, 0),
        ssi: int = 85,
        auto_respond: bool = True,
        auto_telemetry: bool = True,
        telemetry_interval_sec: float = 0.02,
        ack_delay_sec: float = 0.0,
        ack_after_writes: int = 1,
        drop_acks: bool = False,
        drop_ack_cmds: set[int] | None = None,
        vision_tag_id: int | None = None,
        vision_detected: bool = False,
    ) -> None:
        self._lock = threading.Lock()
        self._is_open = True
        self._disconnected = False
        self._rx_buffer = bytearray()

        self.sent_frames: list[bytes] = []
        self.battery_v: float = float(battery_v)
        self.altitude_cm: int = int(altitude_cm)
        self.loc_x_cm: int = int(loc_xy_cm[0])
        self.loc_y_cm: int = int(loc_xy_cm[1])
        self.ssi: int = int(ssi)
        self.state_flags: int = 0
        self.order_count: int = int(initial_order_count)
        self.vision_mode: int = 0
        self.vision_tag_id: int | None = vision_tag_id
        self.vision_detected: bool = bool(vision_detected)

        self.auto_respond: bool = bool(auto_respond)
        self.auto_telemetry: bool = bool(auto_telemetry)
        self.telemetry_interval_sec: float = float(telemetry_interval_sec)
        self.ack_delay_sec: float = float(ack_delay_sec)
        self.ack_after_writes: int = max(1, int(ack_after_writes))
        self.drop_acks: bool = bool(drop_acks)
        self.drop_ack_cmds: set[int] = set(drop_ack_cmds or ())
        self.stop_telemetry: bool = False

        self._last_auto_emit: float = 0.0
        self._write_counts_by_order: dict[int, int] = {}
        self._pending_acks: list[tuple[float, int, int, bytes]] = []

    @property
    def is_open(self) -> bool:
        with self._lock:
            return self._is_open and not self._disconnected

    def feed_rx(self, data: bytes) -> None:
        """Manually inject raw bytes into the RX stream (e.g. coexisting frames or garbage)."""
        with self._lock:
            self._rx_buffer.extend(data)

    def push_base_frame(self, **kwargs) -> bytes:
        """Encode and enqueue a Fh0cBase frame into the RX buffer."""
        with self._lock:
            frame = encode_base_frame(
                vol_v=kwargs.get("vol_v", self.battery_v),
                ssi=kwargs.get("ssi", self.ssi),
                state=kwargs.get("state", self.state_flags),
                loc_cm=kwargs.get("loc_cm", (self.loc_x_cm, self.loc_y_cm, self.altitude_cm)),
                order_count=kwargs.get("order_count", self.order_count),
            )
            self._rx_buffer.extend(frame)
            return frame

    def push_vision_frame(
        self,
        *,
        tag_id: int | None = None,
        detected: bool | None = None,
        flag: int | None = None,
    ) -> bytes:
        """Encode and enqueue a Fh0cVision frame into the RX buffer."""
        with self._lock:
            det = self.vision_detected if detected is None else bool(detected)
            tid = self.vision_tag_id if tag_id is None else tag_id
            effective_flag = (VISION_FLAG_APRILTAG if det and tid is not None else 0) if flag is None else int(flag)
            frame = encode_vision_frame(
                flag=effective_flag,
                tag_id=int(tid) if tid is not None else 0,
            )
            self._rx_buffer.extend(frame)
            return frame

    def set_simulated_apriltag(self, tag_id: int | None, detected: bool | None = None) -> None:
        """Update simulated downward AprilTag state."""
        with self._lock:
            self.vision_tag_id = tag_id
            self.vision_detected = (tag_id is not None) if detected is None else bool(detected)

    def simulate_disconnect(self) -> None:
        """Simulate abrupt USB/serial link loss."""
        with self._lock:
            self._disconnected = True
            self._is_open = False

    def _apply_command_effect_locked(self, cmd: int, seq: int, order_payload: bytes) -> None:
        if cmd == CMD_TAKEOFF:
            height_cm = unpack_from("<h", order_payload, 3)[0]
            self.altitude_cm = int(height_cm)
        elif cmd == CMD_HIGH:
            height_cm = unpack_from("<h", order_payload, 3)[0]
            self.altitude_cm = int(height_cm)
        elif cmd == CMD_MOVE:
            direction, dist = unpack_from("<Bh", order_payload, 3)
            if direction == int(ProtocolMoveDir.FORWARD):
                self.loc_y_cm += dist
            elif direction == int(ProtocolMoveDir.BACK):
                self.loc_y_cm -= dist
            elif direction == int(ProtocolMoveDir.RIGHT):
                self.loc_x_cm += dist
            elif direction == int(ProtocolMoveDir.LEFT):
                self.loc_x_cm -= dist
            elif direction == int(ProtocolMoveDir.UP):
                self.altitude_cm += dist
            elif direction == int(ProtocolMoveDir.DOWN):
                self.altitude_cm = max(0, self.altitude_cm - dist)
        elif cmd == CMD_VISION_MODE:
            self.vision_mode = int(order_payload[3])
        elif cmd == CMD_SPECIAL and order_payload[3] == SPECIAL_MODE_LAND:
            self.altitude_cm = 0
        self.order_count = seq

    def _process_pending_acks_locked(self, now: float) -> None:
        still_pending: list[tuple[float, int, int, bytes]] = []
        for ready_at, cmd, seq, payload in self._pending_acks:
            if now >= ready_at:
                self._apply_command_effect_locked(cmd, seq, payload)
                if not self.stop_telemetry:
                    self._rx_buffer.extend(
                        encode_base_frame(
                            vol_v=self.battery_v,
                            ssi=self.ssi,
                            state=self.state_flags,
                            loc_cm=(self.loc_x_cm, self.loc_y_cm, self.altitude_cm),
                            order_count=self.order_count,
                        )
                    )
            else:
                still_pending.append((ready_at, cmd, seq, payload))
        self._pending_acks = still_pending

    def write(self, data: bytes) -> int:
        raw = bytes(data)
        now = time.monotonic()
        with self._lock:
            if not self._is_open or self._disconnected:
                raise OSError("FakeSerialTransport is closed or disconnected.")
            self.sent_frames.append(raw)

            if (
                self.auto_respond
                and len(raw) == TX_FRAME_SIZE
                and raw[0] == TX_HEAD
                and raw[1] == TX_LEN
                and raw[2] == TX_FUN_SINGLE
                and checksum8(raw[:-1]) == raw[-1]
            ):
                order_payload = raw[3:16]
                cmd = order_payload[1]
                seq = order_payload[2]
                if not self.drop_acks and cmd not in self.drop_ack_cmds:
                    seen = self._write_counts_by_order.get(seq, 0) + 1
                    self._write_counts_by_order[seq] = seen
                    if seen == self.ack_after_writes:
                        if self.ack_delay_sec <= 0.0:
                            self._apply_command_effect_locked(cmd, seq, order_payload)
                            if not self.stop_telemetry:
                                self._rx_buffer.extend(
                                    encode_base_frame(
                                        vol_v=self.battery_v,
                                        ssi=self.ssi,
                                        state=self.state_flags,
                                        loc_cm=(self.loc_x_cm, self.loc_y_cm, self.altitude_cm),
                                        order_count=self.order_count,
                                    )
                                )
                        else:
                            self._pending_acks.append((now + self.ack_delay_sec, cmd, seq, order_payload))
        return len(raw)

    def read(self, size: int) -> bytes:
        now = time.monotonic()
        with self._lock:
            if not self._is_open or self._disconnected:
                raise OSError("FakeSerialTransport is closed or disconnected.")

            self._process_pending_acks_locked(now)

            if (
                self.auto_telemetry
                and not self.stop_telemetry
                and (now - self._last_auto_emit) >= self.telemetry_interval_sec
            ):
                self._last_auto_emit = now
                self._rx_buffer.extend(
                    encode_base_frame(
                        vol_v=self.battery_v,
                        ssi=self.ssi,
                        state=self.state_flags,
                        loc_cm=(self.loc_x_cm, self.loc_y_cm, self.altitude_cm),
                        order_count=self.order_count,
                    )
                )
                if self.vision_mode == 3 or self.vision_detected:
                    flag = VISION_FLAG_APRILTAG if (self.vision_detected and self.vision_tag_id is not None) else 0
                    self._rx_buffer.extend(
                        encode_vision_frame(
                            flag=flag,
                            tag_id=int(self.vision_tag_id) if self.vision_tag_id is not None else 0,
                        )
                    )

            if not self._rx_buffer:
                return b""
            n = min(max(1, int(size)), len(self._rx_buffer))
            out = bytes(self._rx_buffer[:n])
            del self._rx_buffer[:n]
            return out

    def close(self) -> None:
        with self._lock:
            self._is_open = False


class FH0CSerialDroneController(DroneController):
    """Production-safe FH0C V6 serial controller fixing all Week 15 SerialThread defects.

    Safety gate:
    - Real `serial.Serial` creation is BLOCKED unless `allow_real_serial=True` is passed explicitly.
    - All offline tests inject a `FakeSerialTransport` instance via `transport=...`.
    """

    def __init__(
        self,
        arena_config: ArenaConfig | None = None,
        *,
        port: str | None = None,
        baudrate: int | None = None,
        transport: SerialTransport | None = None,
        allow_real_serial: bool = False,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self.arena = arena_config or ArenaConfig()
        self.port = port or self.arena.serial.port
        self.baudrate = int(baudrate or self.arena.serial.baudrate)
        self._injected_transport = transport
        self._allow_real_serial = bool(allow_real_serial)
        self._clock = clock or time.monotonic

        # Strictly instance-level concurrency primitives (fixing Week 15 shared class attributes)
        self._transport: SerialTransport | None = None
        self._parser = FH0CStreamParser(clock=self._clock)
        self._builder = FH0CCommandBuilder()
        self._stop_event = threading.Event()
        self._abort_event = threading.Event()
        self._tx_wakeup = threading.Event()
        self._state_lock = threading.RLock()
        self._tx_lock = threading.Lock()
        self._latest_cmd: bytes | None = None
        self._read_thread: threading.Thread | None = None
        self._write_thread: threading.Thread | None = None
        self._connected: bool = False
        self._in_air: bool = False
        self._link_error: str | None = None

    @property
    def backend_name(self) -> str:
        return "fh0c_serial"

    @property
    def parser(self) -> FH0CStreamParser:
        return self._parser

    @property
    def builder(self) -> FH0CCommandBuilder:
        return self._builder

    def _open_transport(self) -> SerialTransport:
        if self._injected_transport is not None:
            return self._injected_transport

        if not self._allow_real_serial:
            raise RuntimeError(
                "安全门禁拦截：默认禁止打开真实 COM 串口！请为离线测试注入 FakeSerialTransport，"
                "或仅在现场实飞准备就绪后显式传入 allow_real_serial=True。"
                " (Safety gate: real serial port opening is blocked by default; "
                "inject FakeSerialTransport or pass allow_real_serial=True explicitly.)"
            )

        import serial  # Deferred import so offline paths never touch pyserial hardware layer

        return serial.Serial(
            port=self.port,
            baudrate=self.baudrate,
            bytesize=serial.EIGHTBITS,
            parity=serial.PARITY_NONE,
            stopbits=serial.STOPBITS_ONE,
            timeout=0.02,
            write_timeout=0.2,
            rtscts=False,
            dsrdtr=False,
        )

    def _read_loop(self) -> None:
        while not self._stop_event.is_set():
            transport = self._transport
            if transport is None or not transport.is_open:
                with self._state_lock:
                    if not self._stop_event.is_set():
                        self._link_error = "串口连接已断开"
                        self._connected = False
                break
            try:
                chunk = transport.read(4096)
                if chunk:
                    self._parser.push(chunk)
                else:
                    time.sleep(0.005)
            except Exception as exc:
                with self._state_lock:
                    if not self._stop_event.is_set():
                        self._link_error = f"串口读取异常: {exc}"
                        self._connected = False
                break

    def _write_loop(self) -> None:
        interval = max(0.01, float(self.arena.serial.resend_interval_sec))
        while not self._stop_event.is_set():
            self._tx_wakeup.wait(timeout=interval)
            self._tx_wakeup.clear()
            if self._stop_event.is_set():
                break

            with self._tx_lock:
                frame = self._latest_cmd
            if not frame:
                continue

            transport = self._transport
            if transport is None or not transport.is_open:
                with self._state_lock:
                    if not self._stop_event.is_set():
                        self._link_error = "串口写入失败：连接已断开"
                        self._connected = False
                break
            try:
                # Serialize cancellation against an already-woken writer.
                with self._tx_lock:
                    if self._latest_cmd is not frame:
                        continue
                    if transport.write(frame) != len(frame):
                        raise OSError("串口帧写入不完整")
            except Exception as exc:
                with self._state_lock:
                    if not self._stop_event.is_set():
                        self._link_error = f"串口写入异常: {exc}"
                        self._connected = False
                break

    def _set_active_command(self, frame: bytes | None) -> None:
        with self._tx_lock:
            self._latest_cmd = frame
        if frame is not None:
            self._tx_wakeup.set()

    def connect(self) -> CommandResult:
        t0 = self._clock()
        with self._state_lock:
            if self._connected:
                return CommandResult(
                    status=ActionStatus.SUCCESS,
                    message=f"串口 {self.port} 已连接。",
                    elapsed_sec=self._clock() - t0,
                    telemetry=self._telemetry_dict(),
                )

            # Safety gate is intentionally allowed to raise RuntimeError when real serial is blocked.
            transport = self._open_transport()
            self._transport = transport
            self._stop_event.clear()
            self._abort_event.clear()
            self._tx_wakeup.clear()
            self._link_error = None
            self._latest_cmd = None
            self._connected = True

            self._read_thread = threading.Thread(
                target=self._read_loop,
                name=f"fh0c-read-{self.port}",
                daemon=True,
            )
            self._write_thread = threading.Thread(
                target=self._write_loop,
                name=f"fh0c-write-{self.port}",
                daemon=True,
            )
            self._read_thread.start()
            self._write_thread.start()

        return CommandResult(
            status=ActionStatus.SUCCESS,
            message=f"已建立 FH0C 串口会话（port={self.port}, baud={self.baudrate}）。",
            elapsed_sec=self._clock() - t0,
            telemetry=self._telemetry_dict(),
        )

    def preflight_check(self) -> CommandResult:
        t0 = self._clock()
        if not self._connected:
            return CommandResult(
                status=ActionStatus.FAILED,
                message="起飞前自检失败：串口未连接。",
                elapsed_sec=self._clock() - t0,
            )

        stale_sec = float(self.arena.serial.telemetry_stale_sec)
        wait_deadline = self._clock() + min(1.0, max(0.15, stale_sec))
        while self._clock() < wait_deadline:
            if self._link_error is not None:
                return CommandResult(
                    status=ActionStatus.FAILED,
                    message=f"起飞前自检失败：{self._link_error}",
                    elapsed_sec=self._clock() - t0,
                )
            if self._parser.is_base_fresh(stale_sec):
                break
            time.sleep(0.01)

        base = self._parser.get_base()
        if base is None or not self._parser.is_base_fresh(stale_sec):
            return CommandResult(
                status=ActionStatus.FAILED,
                message=(
                    f"起飞前自检失败：未收到新鲜 Fh0cBase 遥测（超时阈值 {stale_sec:.2f}s），"
                    "请检查遥控器连接与无人机上电状态。"
                ),
                elapsed_sec=self._clock() - t0,
                telemetry=self._telemetry_dict(),
            )

        if base.vol_v < self.arena.min_battery_voltage_v:
            return CommandResult(
                status=ActionStatus.FAILED,
                message=(
                    f"起飞前自检拦截：电池电压过低 ({base.vol_v:.2f}V < "
                    f"{self.arena.min_battery_voltage_v:.2f}V)，禁止起飞。"
                ),
                elapsed_sec=self._clock() - t0,
                telemetry=self._telemetry_dict(),
            )

        ground_z = base.loc_cm[2]
        if not (0 <= ground_z <= self.arena.ground_altitude_max_cm):
            return CommandResult(
                status=ActionStatus.FAILED,
                message=(
                    f"起飞前自检拦截：地面高度读数异常 ({ground_z} cm，"
                    f"允许范围 0..{self.arena.ground_altitude_max_cm} cm)，禁止起飞。"
                ),
                elapsed_sec=self._clock() - t0,
                telemetry=self._telemetry_dict(),
            )

        synced = self._builder.sync_from_telemetry(base.order_count)
        return CommandResult(
            status=ActionStatus.SUCCESS,
            message=(
                f"起飞前自检通过：电压={base.vol_v:.2f}V，地面高度={ground_z}cm，"
                f"已同步飞控指令序号={synced}。"
            ),
            order_count=synced,
            elapsed_sec=self._clock() - t0,
            telemetry=self._telemetry_dict(),
        )

    def _send_and_wait_ack(
        self,
        frame: bytes,
        order_count: int,
        timeout_sec: float,
    ) -> tuple[ActionStatus, bool, str]:
        """Transmit frame (with resend loop) and poll Fh0cBase.order_count for ACK."""
        if not self._connected or self._link_error is not None:
            return ActionStatus.FAILED, False, self._link_error or "串口未连接"

        sent_after = self._clock()
        self._set_active_command(frame)
        try:
            return self._await_ack(order_count, timeout_sec, sent_after)
        finally:
            with self._tx_lock:
                if self._latest_cmd is frame:
                    self._latest_cmd = None

    def _await_ack(self, order_count, timeout_sec, sent_after):
        deadline = self._clock() + max(0.05, float(timeout_sec))

        while self._clock() < deadline:
            if self._abort_event.is_set():
                return ActionStatus.ABORTED, False, "指令等待回传期间被紧急中止"
            if self._link_error is not None or not self._connected:
                return ActionStatus.FAILED, False, self._link_error or "等待回传期间串口断开"
            base = self._parser.get_base()
            if (
                base is not None
                and base.received_at >= sent_after
                and base.order_count == order_count
                and self._parser.is_base_fresh(self.arena.serial.telemetry_stale_sec)
            ):
                return ActionStatus.SUCCESS, True, f"已收到指令编号 {order_count} 回传"
            time.sleep(0.01)

        return (
            ActionStatus.TIMEOUT,
            False,
            f"等待飞控回传指令编号 {order_count} 超时（>{timeout_sec:.2f}s）",
        )

    def _sleep_interruptible(self, duration_sec: float) -> tuple[ActionStatus, str]:
        deadline = self._clock() + max(0.0, float(duration_sec))
        while self._clock() < deadline:
            if self._abort_event.is_set():
                return ActionStatus.ABORTED, "等待稳定期间被紧急中止"
            if self._link_error is not None or not self._connected:
                return ActionStatus.FAILED, self._link_error or "等待稳定期间串口断开"
            remaining = deadline - self._clock()
            time.sleep(min(0.02, max(0.001, remaining)))
        return ActionStatus.SUCCESS, "ok"

    def set_airplane_mode(self, mode: int = 1) -> CommandResult:
        t0 = self._clock()
        if not self._connected:
            return CommandResult(
                status=ActionStatus.FAILED,
                message="设置飞行模式失败：串口未连接。",
                elapsed_sec=self._clock() - t0,
            )
        frame, seq = self._builder.build_airplane_mode(mode)
        status, ack, msg = self._send_and_wait_ack(frame, seq, self.arena.command_ack_timeout_sec)
        return CommandResult(
            status=status,
            message=f"设置飞行模式({mode}): {msg}",
            order_count=seq,
            ack_received=ack,
            elapsed_sec=self._clock() - t0,
            telemetry=self._telemetry_dict(),
        )

    def set_speed(self, speed_cm_s: int | None = None) -> CommandResult:
        t0 = self._clock()
        spd = int(self.arena.cruise_speed_cm_s if speed_cm_s is None else speed_cm_s)
        if not self._connected:
            return CommandResult(
                status=ActionStatus.FAILED,
                message="设置速度失败：串口未连接。",
                elapsed_sec=self._clock() - t0,
            )
        frame, seq = self._builder.build_speed(spd)
        status, ack, msg = self._send_and_wait_ack(frame, seq, self.arena.command_ack_timeout_sec)
        return CommandResult(
            status=status,
            message=f"设置飞行速度({spd} cm/s): {msg}",
            order_count=seq,
            ack_received=ack,
            elapsed_sec=self._clock() - t0,
            telemetry=self._telemetry_dict(),
        )

    def set_vision_mode(self, mode: int = 3) -> CommandResult:
        t0 = self._clock()
        if not self._connected:
            return CommandResult(
                status=ActionStatus.FAILED,
                message="设置视觉模式失败：串口未连接。",
                elapsed_sec=self._clock() - t0,
            )
        frame, seq = self._builder.build_vision_mode(mode)
        status, ack, msg = self._send_and_wait_ack(frame, seq, self.arena.command_ack_timeout_sec)
        return CommandResult(
            status=status,
            message=f"设置视觉检测模式(mode={mode}): {msg}",
            order_count=seq,
            ack_received=ack,
            elapsed_sec=self._clock() - t0,
            telemetry=self._telemetry_dict(),
            vision=self._vision_dict(),
        )

    def takeoff(self, height_cm: int | None = None) -> CommandResult:
        t0 = self._clock()
        target_h = int(self.arena.takeoff_height_cm if height_cm is None else height_cm)
        if not self._connected:
            return CommandResult(
                status=ActionStatus.FAILED,
                message="起飞失败：串口未连接。",
                elapsed_sec=self._clock() - t0,
            )

        frame, seq = self._builder.build_takeoff(target_h)
        status, ack, msg = self._send_and_wait_ack(frame, seq, self.arena.command_ack_timeout_sec)
        if status != ActionStatus.SUCCESS:
            return CommandResult(
                status=status,
                message=f"起飞({target_h} cm)未确认: {msg}",
                order_count=seq,
                ack_received=ack,
                elapsed_sec=self._clock() - t0,
                position_uncertain=(status is ActionStatus.TIMEOUT),
                telemetry=self._telemetry_dict(),
            )

        settle_status, settle_msg = self._sleep_interruptible(min(self.arena.step_settle_sec, 1.0))
        if settle_status != ActionStatus.SUCCESS:
            return CommandResult(
                status=settle_status,
                message=f"起飞稳定等待中断: {settle_msg}",
                order_count=seq,
                ack_received=True,
                elapsed_sec=self._clock() - t0,
                position_uncertain=True,
                telemetry=self._telemetry_dict(),
            )

        self._in_air = True
        return CommandResult(
            status=ActionStatus.SUCCESS,
            message=f"起飞指令({target_h} cm)已收到编号 {seq} 回传并完成稳定等待。",
            order_count=seq,
            ack_received=True,
            elapsed_sec=self._clock() - t0,
            telemetry=self._telemetry_dict(),
        )

    def move(self, direction: BodyDirection, distance_cm: int | None = None) -> CommandResult:
        body_dir = BodyDirection(direction)
        if body_dir is BodyDirection.HOLD:
            return self.hold()

        t0 = self._clock()
        proto_dir = BODY_TO_PROTOCOL_DIR[body_dir]
        assert proto_dir is not None
        dist = int(self.arena.cell_size_cm if distance_cm is None else distance_cm)

        if self._abort_event.is_set():
            return CommandResult(
                status=ActionStatus.ABORTED,
                message="移动指令未下发：已处于紧急中止状态。",
                body_direction=body_dir,
                protocol_dir=int(proto_dir),
                distance_cm=dist,
                elapsed_sec=self._clock() - t0,
                position_uncertain=False,
                telemetry=self._telemetry_dict(),
            )

        if not self._connected or self._link_error is not None:
            return CommandResult(
                status=ActionStatus.FAILED,
                message=f"移动指令未下发：{self._link_error or '串口未连接'}。",
                body_direction=body_dir,
                protocol_dir=int(proto_dir),
                distance_cm=dist,
                elapsed_sec=self._clock() - t0,
                position_uncertain=False,
                telemetry=self._telemetry_dict(),
            )

        frame, seq = self._builder.build_move(proto_dir, dist)
        status, ack, msg = self._send_and_wait_ack(frame, seq, self.arena.command_ack_timeout_sec)

        if status is ActionStatus.TIMEOUT:
            return CommandResult(
                status=ActionStatus.TIMEOUT,
                message=(
                    f"{body_dir.label_zh}({dist} cm) {msg}；"
                    "无人机可能已收到并移动，位置不确定，必须暂停并人工核对。"
                ),
                body_direction=body_dir,
                protocol_dir=int(proto_dir),
                distance_cm=dist,
                order_count=seq,
                ack_received=False,
                elapsed_sec=self._clock() - t0,
                position_uncertain=True,
                telemetry=self._telemetry_dict(),
                vision=self._vision_dict(),
            )

        if status != ActionStatus.SUCCESS:
            return CommandResult(
                status=status,
                message=f"{body_dir.label_zh}({dist} cm) 异常中断: {msg}",
                body_direction=body_dir,
                protocol_dir=int(proto_dir),
                distance_cm=dist,
                order_count=seq,
                ack_received=ack,
                elapsed_sec=self._clock() - t0,
                position_uncertain=True,
                telemetry=self._telemetry_dict(),
                vision=self._vision_dict(),
            )

        settle_sec = max(0.0, float(self.arena.step_settle_sec))
        settle_status, settle_msg = self._sleep_interruptible(settle_sec)
        if settle_status != ActionStatus.SUCCESS:
            return CommandResult(
                status=settle_status,
                message=f"{body_dir.label_zh}({dist} cm) 已回传但稳定等待中断: {settle_msg}",
                body_direction=body_dir,
                protocol_dir=int(proto_dir),
                distance_cm=dist,
                order_count=seq,
                ack_received=True,
                elapsed_sec=self._clock() - t0,
                position_uncertain=True,
                telemetry=self._telemetry_dict(),
                vision=self._vision_dict(),
            )

        return CommandResult(
            status=ActionStatus.SUCCESS,
            message=(
                f"{body_dir.label_zh}({dist} cm) 已收到指令编号({seq})回传并等待稳定({settle_sec:.2f}s)；"
                "位置仍按已执行动作推算，除非经 AprilTag/人工核对。"
            ),
            body_direction=body_dir,
            protocol_dir=int(proto_dir),
            distance_cm=dist,
            order_count=seq,
            ack_received=True,
            elapsed_sec=self._clock() - t0,
            position_uncertain=False,
            telemetry=self._telemetry_dict(),
            vision=self._vision_dict(),
        )

    def hold(self, duration_sec: float | None = None) -> CommandResult:
        t0 = self._clock()
        wait_s = min(self.arena.step_settle_sec, 1.0) if duration_sec is None else max(0.0, float(duration_sec))
        if wait_s > 0.0 and self._connected:
            settle_status, settle_msg = self._sleep_interruptible(wait_s)
            if settle_status != ActionStatus.SUCCESS:
                return CommandResult(
                    status=settle_status,
                    message=f"原地悬停中断: {settle_msg}",
                    body_direction=BodyDirection.HOLD,
                    protocol_dir=None,
                    distance_cm=0,
                    elapsed_sec=self._clock() - t0,
                    position_uncertain=False,
                    telemetry=self._telemetry_dict(),
                )
        return CommandResult(
            status=ActionStatus.HELD_IN_PLACE,
            message=f"原地悬停保持({wait_s:.2f}s)，未下发位移指令。",
            body_direction=BodyDirection.HOLD,
            protocol_dir=None,
            distance_cm=0,
            ack_received=True,
            elapsed_sec=self._clock() - t0,
            position_uncertain=False,
            telemetry=self._telemetry_dict(),
            vision=self._vision_dict(),
        )

    def land(self) -> CommandResult:
        t0 = self._clock()
        if not self._connected or self._transport is None or not self._transport.is_open:
            self._set_active_command(None)
            return CommandResult(
                status=ActionStatus.FAILED,
                position_uncertain=True,
                message="串口已断开，无法确认降落，请飞手接管。",
                elapsed_sec=self._clock() - t0,
            )

        frame, seq = self._builder.build_land()
        # Allow landing even when _abort_event was triggered by emergency_stop.
        sent_after = self._clock()
        self._set_active_command(frame)
        deadline = self._clock() + max(0.1, float(self.arena.command_ack_timeout_sec))
        ack = False
        while self._clock() < deadline:
            if self._link_error is not None or not self._connected:
                break
            base = self._parser.get_base()
            if base is not None and base.received_at >= sent_after and base.order_count == seq:
                ack = True
                break
            time.sleep(0.01)

        self._set_active_command(None)
        # Command acknowledgement only establishes receipt. Require fresh altitude samples.
        grounded = 0
        timestamp = sent_after
        deadline = self._clock() + self.arena.motion_timeout_sec
        while ack and self._connected and self._clock() < deadline:
            sample = self.get_telemetry()
            if sample and not sample.stale and sample.timestamp > timestamp:
                timestamp = sample.timestamp
                grounded = grounded + 1 if 0 <= sample.altitude_cm <= self.arena.ground_altitude_max_cm else 0
                if grounded >= 3:
                    break
            time.sleep(0.01)
        confirmed = ack and grounded >= 3
        if confirmed:
            self._in_air = False
        return CommandResult(
            status=ActionStatus.SUCCESS if confirmed else ActionStatus.TIMEOUT,
            position_uncertain=not confirmed,
            message=(
                f"降落编号 {seq} 已回传，连续三帧达到地面高度范围，请目视确认。"
                if confirmed
                else f"降落未确认 (编号 {seq}, ACK={ack})，请飞手立即接管。"
            ),
            order_count=seq,
            ack_received=ack,
            elapsed_sec=self._clock() - t0,
            telemetry=self._telemetry_dict(),
        )

    def emergency_stop(self) -> CommandResult:
        t0 = self._clock()
        self._abort_event.set()
        land_res = self.land()
        return CommandResult(
            status=ActionStatus.ABORTED,
            message=f"已触发紧急中止并执行安全降落：{land_res.message}",
            order_count=land_res.order_count,
            ack_received=land_res.ack_received,
            elapsed_sec=self._clock() - t0,
            position_uncertain=True,
            telemetry=self._telemetry_dict(),
        )

    def disconnect(self) -> None:
        with self._state_lock:
            self._stop_event.set()
            self._tx_wakeup.set()
            self._set_active_command(None)
            read_t = self._read_thread
            write_t = self._write_thread
            transport = self._transport
            self._read_thread = None
            self._write_thread = None
            self._transport = None
            self._connected = False
            self._in_air = False

        for worker in (write_t, read_t):
            if worker is not None and worker.is_alive() and worker is not threading.current_thread():
                worker.join(timeout=1.0)

        if transport is not None:
            try:
                transport.close()
            except Exception:
                pass

    def get_telemetry(self) -> TelemetrySnapshot | None:
        base = self._parser.get_base()
        if base is None:
            return None
        stale = not self._parser.is_base_fresh(self.arena.serial.telemetry_stale_sec)
        return TelemetrySnapshot(
            timestamp=base.received_at,
            connected=self._connected,
            in_air=self._in_air,
            battery_v=base.vol_v,
            ssi=base.ssi,
            state_flags=base.state,
            altitude_cm=float(base.loc_cm[2]),
            loc_cm=(float(base.loc_cm[0]), float(base.loc_cm[1]), float(base.loc_cm[2])),
            imu_deg=base.imu_deg,
            order_count=base.order_count,
            stale=stale,
            raw_extra={
                "drone_id": base.drone_id,
                "sys_flag": base.sys_flag,
                "loc_err": list(base.loc_err),
                "parser_stats": self._parser.get_stats(),
            },
        )

    def get_vision(self) -> VisionSnapshot | None:
        vis = self._parser.get_vision()
        if vis is None:
            return None
        stale = not self._parser.is_vision_fresh(self.arena.serial.telemetry_stale_sec)
        return VisionSnapshot(
            timestamp=vis.received_at,
            flag=vis.flag,
            apriltag_detected=vis.apriltag_detected,
            tag_id=vis.tag_id if vis.apriltag_detected else None,
            stale=stale,
        )

    def sample_apriltag(
        self,
        window_sec: float | None = None,
        min_consistent: int | None = None,
    ) -> tuple[int | None, int]:
        win = float(self.arena.apriltag.sample_window_sec if window_sec is None else window_sec)
        needed = max(
            1,
            int(self.arena.apriltag.min_consistent_samples if min_consistent is None else min_consistent),
        )
        stale_sec = float(self.arena.serial.telemetry_stale_sec)
        deadline = self._clock() + max(0.02, win)

        counts: Counter[int] = Counter()
        last_seen_ts: float = self._clock()

        while True:
            vis = self._parser.get_vision()
            if (
                vis is not None
                and vis.received_at > last_seen_ts
                and self._parser.is_vision_fresh(stale_sec)
            ):
                last_seen_ts = vis.received_at
                if not vis.apriltag_detected or vis.tag_id not in counts:
                    counts.clear()
                if vis.apriltag_detected:
                    counts[vis.tag_id] += 1
                    if counts[vis.tag_id] >= needed:
                        return vis.tag_id, counts[vis.tag_id]
            if self._clock() >= deadline or self._abort_event.is_set() or not self._connected:
                break
            time.sleep(0.01)

        if not counts:
            return None, 0
        best_tag, best_count = counts.most_common(1)[0]
        if best_count >= needed:
            return best_tag, best_count
        return None, best_count

    def _telemetry_dict(self) -> dict | None:
        snap = self.get_telemetry()
        return snap.to_dict() if snap is not None else None

    def _vision_dict(self) -> dict | None:
        snap = self.get_vision()
        return snap.to_dict() if snap is not None else None
