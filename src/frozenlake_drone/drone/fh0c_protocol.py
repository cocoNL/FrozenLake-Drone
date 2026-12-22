"""Clean, bug-fixed FH0C V6 serial protocol encoder and streaming frame parser.

Protocol reference:
- Week 15 Lab Manual (FH0C V6 PC->Drone 32-byte Single Control & Drone->PC 30B Base / 17B Vision)
- Week 16 Guide (CMD=0x0E vision_mode and Fh0cVision bit4 AprilTag flag)
- Week 13 verified hardware probe vectors (fh0c_flight_probe.ps1)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from struct import Struct, pack_into
import threading
import time
from typing import Callable

from frozenlake_drone.core import ProtocolMoveDir

# TX constants (PC -> Drone, Single Control)
TX_HEAD: int = 0xBB
TX_LEN: int = 0x1D  # 29 bytes of DATA (FUN + Order1 + Order2 + Volume + Reserved)
TX_FUN_SINGLE: int = 0xF3
TX_VOLUME: int = 0x64  # 100
TX_RESERVED: int = 0x00
TX_ORDER_SIZE: int = 13
TX_FRAME_SIZE: int = 32

# TX command IDs
CMD_TAKEOFF: int = 0x00
CMD_AIRPLANE_MODE: int = 0x01
CMD_SPEED: int = 0x02
CMD_MOVE: int = 0x05
CMD_ARRIVE: int = 0x09
CMD_ROTATE: int = 0x0A
CMD_HIGH: int = 0x0B
CMD_FLIP: int = 0x0C
CMD_LED: int = 0x0D
CMD_VISION_MODE: int = 0x0E
CMD_SPECIAL: int = 0xFE

SPECIAL_MODE_LAND: int = 0
SPECIAL_MODE_HOVER: int = 4

# RX constants (Drone -> PC)
RX_HEAD: int = 0xAA
RX_BASE_LEN: int = 0x1B  # 27 -> total frame size 30
RX_BASE_FUN: int = 0x01
RX_BASE_FRAME_SIZE: int = 30
RX_VISION_LEN: int = 0x0E  # 14 -> total frame size 17
RX_VISION_FUN: int = 0x0E
RX_VISION_FRAME_SIZE: int = 17
RX_MAX_LEN: int = 32  # Safely covers 0x1B/0x1A/0x13/0x0E/0x1D coexisting V6 frames

HEADER_FH0C_BASE: bytes = bytes((RX_HEAD, RX_BASE_LEN, RX_BASE_FUN))
HEADER_FH0C_VISION: bytes = bytes((RX_HEAD, RX_VISION_LEN, RX_VISION_FUN))

# Vision flag bit masks
VISION_FLAG_LINE_FRONT: int = 0x01
VISION_FLAG_LINE_BACK: int = 0x02
VISION_FLAG_LINE_LEFT: int = 0x04
VISION_FLAG_LINE_RIGHT: int = 0x08
VISION_FLAG_APRILTAG: int = 0x10
VISION_FLAG_BLOB: int = 0x20

_BASE_STRUCT = Struct("<3BHB4B6h3bB")
_VISION_STRUCT = Struct("<2BHBL2H")


def checksum8(data: bytes | bytearray) -> int:
    """Compute FH0C V6 8-bit additive checksum."""
    return sum(data) & 0xFF


def join_single_control(params: bytes | bytearray) -> bytes:
    """Assemble a 32-byte FH0C V6 single-control frame from a 13-byte Order payload."""
    if len(params) != TX_ORDER_SIZE:
        raise ValueError(
            f"Single-control Order payload must be exactly {TX_ORDER_SIZE} bytes, got {len(params)}."
        )
    frame = bytearray(TX_FRAME_SIZE)
    frame[0] = TX_HEAD
    frame[1] = TX_LEN
    frame[2] = TX_FUN_SINGLE
    frame[3 : 3 + TX_ORDER_SIZE] = params
    frame[16 : 16 + TX_ORDER_SIZE] = params
    frame[29] = TX_VOLUME
    frame[30] = TX_RESERVED
    frame[31] = checksum8(frame[:-1])
    return bytes(frame)


class FH0CCommandBuilder:
    """Thread-safe FH0C V6 command frame builder with collision-safe sequence numbers (1..126)."""

    def __init__(self, drone_id: int = 0x00, initial_order: int = 0) -> None:
        if not (0 <= drone_id <= 0xFF):
            raise ValueError(f"drone_id must be in 0..255, got {drone_id}")
        if not (0 <= initial_order <= 126):
            raise ValueError(f"initial_order must be in 0..126, got {initial_order}")
        self._drone_id = int(drone_id)
        self._order_count = int(initial_order)
        self._lock = threading.Lock()

    @staticmethod
    def join_single_control(params: bytes | bytearray) -> bytes:
        return join_single_control(params)

    @property
    def drone_id(self) -> int:
        return self._drone_id

    @property
    def last_order_count(self) -> int:
        with self._lock:
            return self._order_count

    def next_order_count(self) -> int:
        """Advance sequence counter strictly within 1..126 (never emitting 0)."""
        with self._lock:
            self._order_count = (self._order_count % 126) + 1
            return self._order_count

    def sync_from_telemetry(self, last_remote_order: int) -> int:
        """Align local sequence counter to remote telemetry order_count to avoid restart collision.

        After calling sync_from_telemetry(remote), the next command's order_count is guaranteed
        to be in 1..126 and different from remote (so the flight controller won't ignore it).
        """
        val = int(last_remote_order)
        with self._lock:
            if 1 <= val <= 126:
                self._order_count = val
            elif val == 0:
                self._order_count = 0
            else:
                self._order_count = val % 126
            return self._order_count

    def _allocate_order(self, order_count: int | None) -> int:
        if order_count is None:
            return self.next_order_count()
        val = int(order_count)
        if not (1 <= val <= 126):
            raise ValueError(f"order_count must be in 1..126 (skipping 0), got {val}")
        with self._lock:
            self._order_count = val
        return val

    def _new_order_buffer(self, cmd: int, order_count: int | None) -> tuple[bytearray, int]:
        seq = self._allocate_order(order_count)
        params = bytearray(TX_ORDER_SIZE)
        pack_into("<3B", params, 0, self._drone_id, cmd, seq)
        return params, seq

    def build_takeoff(
        self,
        height_cm: int,
        tag_dis: int = 50,
        is_goto: int = 0,
        *,
        order_count: int | None = None,
    ) -> tuple[bytes, int]:
        """CMD=0x00: takeoff(s16 high, u8 tagDis=50, u8 isGoTo=0)."""
        h = int(height_cm)
        td = int(tag_dis)
        ig = int(is_goto)
        if not (0 <= h <= 300):
            raise ValueError(f"takeoff height_cm must be in 0..300, got {h}")
        if not (0 <= td <= 255):
            raise ValueError(f"tag_dis must be in 0..255, got {td}")
        if not (0 <= ig <= 255):
            raise ValueError(f"is_goto must be in 0..255, got {ig}")
        params, seq = self._new_order_buffer(CMD_TAKEOFF, order_count)
        pack_into("<hBB", params, 3, h, td, ig)
        return join_single_control(params), seq

    def build_airplane_mode(
        self,
        mode: int,
        *,
        order_count: int | None = None,
    ) -> tuple[bytes, int]:
        """CMD=0x01: switch flight mode (1=normal, 2=line, 3=follow, 4=formation)."""
        m = int(mode)
        if not (1 <= m <= 4):
            raise ValueError(f"airplane_mode must be in 1..4, got {m}")
        params, seq = self._new_order_buffer(CMD_AIRPLANE_MODE, order_count)
        pack_into("<B", params, 3, m)
        return join_single_control(params), seq

    def build_speed(
        self,
        speed_cm_s: int,
        *,
        order_count: int | None = None,
    ) -> tuple[bytes, int]:
        """CMD=0x02: set horizontal speed (0..200 cm/s)."""
        spd = int(speed_cm_s)
        if not (0 <= spd <= 200):
            raise ValueError(f"speed_cm_s must be in 0..200, got {spd}")
        params, seq = self._new_order_buffer(CMD_SPEED, order_count)
        pack_into("<h", params, 3, spd)
        return join_single_control(params), seq

    def build_move(
        self,
        direction: ProtocolMoveDir | int,
        distance_cm: int,
        *,
        order_count: int | None = None,
    ) -> tuple[bytes, int]:
        """CMD=0x05: relative move (direction 1..10, distance s16 cm)."""
        d = int(direction)
        dist = int(distance_cm)
        if not (1 <= d <= 10):
            raise ValueError(f"move direction must be in 1..10, got {d}")
        if not (0 <= dist <= 1000):
            raise ValueError(f"move distance_cm must be in 0..1000, got {dist}")
        params, seq = self._new_order_buffer(CMD_MOVE, order_count)
        pack_into("<Bh", params, 3, d, dist)
        return join_single_control(params), seq

    def build_arrive(
        self,
        x: int,
        y: int,
        z: int,
        *,
        order_count: int | None = None,
    ) -> tuple[bytes, int]:
        """CMD=0x09: arrive at (x, y, z) in cm (s16 each)."""
        xi, yi, zi = int(x), int(y), int(z)
        for name, val in (("x", xi), ("y", yi), ("z", zi)):
            if not (-32768 <= val <= 32767):
                raise ValueError(f"arrive {name} out of s16 range: {val}")
        params, seq = self._new_order_buffer(CMD_ARRIVE, order_count)
        pack_into("<3h", params, 3, xi, yi, zi)
        return join_single_control(params), seq

    def build_rotate(
        self,
        degree: int,
        *,
        order_count: int | None = None,
    ) -> tuple[bytes, int]:
        """CMD=0x0A: yaw rotate in degrees (s16; positive=CW, negative=CCW)."""
        deg = int(degree)
        if not (-3600 <= deg <= 3600):
            raise ValueError(f"rotate degree out of range [-3600, 3600]: {deg}")
        params, seq = self._new_order_buffer(CMD_ROTATE, order_count)
        pack_into("<h", params, 3, deg)
        return join_single_control(params), seq

    def build_high(
        self,
        height_cm: int,
        *,
        order_count: int | None = None,
    ) -> tuple[bytes, int]:
        """CMD=0x0B: set target altitude in cm (s16)."""
        h = int(height_cm)
        if not (0 <= h <= 300):
            raise ValueError(f"high height_cm must be in 0..300, got {h}")
        params, seq = self._new_order_buffer(CMD_HIGH, order_count)
        pack_into("<h", params, 3, h)
        return join_single_control(params), seq

    def build_led(
        self,
        mode: int,
        r: int,
        g: int,
        b: int,
        *,
        order_count: int | None = None,
    ) -> tuple[bytes, int]:
        """CMD=0x0D: LED control (mode 0..2, r/g/b 0..255)."""
        m, ri, gi, bi = int(mode), int(r), int(g), int(b)
        if not (0 <= m <= 2):
            raise ValueError(f"led mode must be in 0..2, got {m}")
        for name, val in (("r", ri), ("g", gi), ("b", bi)):
            if not (0 <= val <= 255):
                raise ValueError(f"led {name} must be in 0..255, got {val}")
        params, seq = self._new_order_buffer(CMD_LED, order_count)
        pack_into("<4B", params, 3, m, ri, gi, bi)
        return join_single_control(params), seq

    def build_vision_mode(
        self,
        mode: int,
        lab: tuple[int, int, int, int, int, int] = (0, 0, 0, 0, 0, 0),
        param: int = 0,
        *,
        order_count: int | None = None,
    ) -> tuple[bytes, int]:
        """CMD=0x0E: vision detection mode (2=line, 3=AprilTag, 4=color blob)."""
        m = int(mode)
        if m not in (2, 3, 4):
            raise ValueError(f"vision mode must be 2, 3, or 4, got {m}")
        if len(lab) != 6:
            raise ValueError(f"lab must contain 6 signed bytes, got {len(lab)}")
        lab_vals = tuple(int(v) for v in lab)
        for v in lab_vals:
            if not (-128 <= v <= 127):
                raise ValueError(f"lab value out of s8 range [-128, 127]: {v}")
        p = int(param)
        if not (-32768 <= p <= 32767):
            raise ValueError(f"vision param out of s16 range: {p}")

        # Manual specifies all-zero LAB for mode 2 and 3.
        effective_lab = (0, 0, 0, 0, 0, 0) if m in (2, 3) else lab_vals
        params, seq = self._new_order_buffer(CMD_VISION_MODE, order_count)
        pack_into("<B6bh", params, 3, m, *effective_lab, p)
        return join_single_control(params), seq

    def build_land(self, *, order_count: int | None = None) -> tuple[bytes, int]:
        """CMD=0xFE, mode=0: land."""
        params, seq = self._new_order_buffer(CMD_SPECIAL, order_count)
        pack_into("<B", params, 3, SPECIAL_MODE_LAND)
        return join_single_control(params), seq

    def build_hover(self, *, order_count: int | None = None) -> tuple[bytes, int]:
        """CMD=0xFE, mode=4: hover in place."""
        params, seq = self._new_order_buffer(CMD_SPECIAL, order_count)
        pack_into("<B", params, 3, SPECIAL_MODE_HOVER)
        return join_single_control(params), seq


@dataclass(frozen=True)
class Fh0cBaseFrame:
    """Decoded 30-byte FH0C basic telemetry frame (0xAA 0x1B 0x01 ...)."""

    drone_id: int
    vol_v: float
    ssi: int
    state: int
    sys_flag: int
    obs_dist: tuple[int, int, int, int]
    imu_deg: tuple[float, float, float]
    loc_cm: tuple[int, int, int]
    loc_err: tuple[int, int, int]
    order_count: int
    received_at: float

    @property
    def vol(self) -> float:
        return self.vol_v

    @property
    def loc(self) -> tuple[int, int, int]:
        return self.loc_cm

    @property
    def imu(self) -> tuple[float, float, float]:
        return self.imu_deg

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class Fh0cVisionFrame:
    """Decoded 17-byte FH0C vision summary frame (0xAA 0x0E 0x0E ...)."""

    drone_id: int
    flag: int
    tag_id: int
    blob_count: int
    blob_area: int
    blob_width: int
    blob_height: int
    received_at: float

    @property
    def apriltag_detected(self) -> bool:
        return bool(self.flag & VISION_FLAG_APRILTAG)

    @property
    def blob_detected(self) -> bool:
        return bool(self.flag & VISION_FLAG_BLOB)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["apriltag_detected"] = self.apriltag_detected
        return d


def encode_base_frame(
    *,
    drone_id: int = 0,
    vol_v: float = 4.1,
    ssi: int = 80,
    state: int = 0,
    sys_flag: int = 0,
    obs_dist: tuple[int, int, int, int] = (0, 0, 0, 0),
    imu_deg: tuple[float, float, float] = (0.0, 0.0, 0.0),
    loc_cm: tuple[int, int, int] = (0, 0, 0),
    loc_err: tuple[int, int, int] = (0, 0, 0),
    order_count: int = 0,
) -> bytes:
    """Encode a valid 30-byte Fh0cBase uplink frame for offline testing and simulation."""
    vol_raw = max(0, min(255, int(round(vol_v * 10.0))))
    imu_raw = tuple(int(round(a * 10.0)) for a in imu_deg)
    payload = _BASE_STRUCT.pack(
        int(drone_id),
        vol_raw,
        int(ssi),
        int(state),
        int(sys_flag),
        int(obs_dist[0]),
        int(obs_dist[1]),
        int(obs_dist[2]),
        int(obs_dist[3]),
        imu_raw[0],
        imu_raw[1],
        imu_raw[2],
        int(loc_cm[0]),
        int(loc_cm[1]),
        int(loc_cm[2]),
        int(loc_err[0]),
        int(loc_err[1]),
        int(loc_err[2]),
        int(order_count) & 0xFF,
    )
    body = HEADER_FH0C_BASE + payload
    return body + bytes((checksum8(body),))


def encode_vision_frame(
    *,
    drone_id: int = 0,
    flag: int = 0,
    tag_id: int = 0,
    blob_count: int = 0,
    blob_area: int = 0,
    blob_width: int = 0,
    blob_height: int = 0,
) -> bytes:
    """Encode a valid 17-byte Fh0cVision uplink frame for offline testing and simulation."""
    payload = _VISION_STRUCT.pack(
        int(drone_id),
        int(flag) & 0xFF,
        int(tag_id) & 0xFFFF,
        int(blob_count) & 0xFF,
        int(blob_area) & 0xFFFFFFFF,
        int(blob_width) & 0xFFFF,
        int(blob_height) & 0xFFFF,
    )
    body = HEADER_FH0C_VISION + payload
    return body + bytes((checksum8(body),))


def encode_generic_rx_frame(fun: int, payload: bytes) -> bytes:
    """Encode an arbitrary checksum-valid 0xAA uplink frame (e.g. 1b03 / 1a30 / 13f1)."""
    length_field = 1 + len(payload)
    if not (1 <= length_field <= 255):
        raise ValueError(f"Invalid generic RX length field: {length_field}")
    body = bytes((RX_HEAD, length_field, int(fun) & 0xFF)) + bytes(payload)
    return body + bytes((checksum8(body),))


class FH0CStreamParser:
    """Thread-safe streaming parser for FH0C V6 uplink frames."""

    def __init__(self, clock: Callable[[], float] | None = None) -> None:
        self._clock = clock or time.monotonic
        self._lock = threading.Lock()
        self._buffer = bytearray()
        self._latest_base: Fh0cBaseFrame | None = None
        self._latest_vision: Fh0cVisionFrame | None = None
        self.base_frames: int = 0
        self.vision_frames: int = 0
        self.ignored_frames: int = 0
        self.checksum_errors: int = 0

    def push(self, data: bytes | bytearray) -> list[Fh0cBaseFrame | Fh0cVisionFrame]:
        """Append raw bytes from serial stream and parse all complete valid frames."""
        parsed: list[Fh0cBaseFrame | Fh0cVisionFrame] = []
        if not data:
            return parsed

        with self._lock:
            buf = self._buffer
            buf.extend(data)
            while len(buf) >= 3:
                if buf[0] != RX_HEAD or not (1 <= buf[1] <= RX_MAX_LEN):
                    del buf[0]
                    continue

                frame_size = buf[1] + 3
                if len(buf) < frame_size:
                    break

                frame = bytes(buf[:frame_size])
                if checksum8(frame[:-1]) != frame[-1]:
                    self.checksum_errors += 1
                    del buf[0]
                    continue

                del buf[:frame_size]
                now = self._clock()
                header = frame[:3]

                if header == HEADER_FH0C_BASE and frame_size == RX_BASE_FRAME_SIZE:
                    base_obj = self._decode_base(frame, now)
                    self._latest_base = base_obj
                    self.base_frames += 1
                    parsed.append(base_obj)
                elif header == HEADER_FH0C_VISION and frame_size == RX_VISION_FRAME_SIZE:
                    vis_obj = self._decode_vision(frame, now)
                    self._latest_vision = vis_obj
                    self.vision_frames += 1
                    parsed.append(vis_obj)
                else:
                    # Valid coexisting V6 frames such as 0xAA 1B 03 / 1A 30 / 13 F1
                    self.ignored_frames += 1

        return parsed

    @staticmethod
    def _decode_base(frame: bytes, received_at: float) -> Fh0cBaseFrame:
        values = _BASE_STRUCT.unpack(frame[3:-1])
        return Fh0cBaseFrame(
            drone_id=values[0],
            vol_v=round(values[1] / 10.0, 2),
            ssi=values[2],
            state=values[3],
            sys_flag=values[4],
            obs_dist=(values[5], values[6], values[7], values[8]),
            imu_deg=(
                round(values[9] / 10.0, 2),
                round(values[10] / 10.0, 2),
                round(values[11] / 10.0, 2),
            ),
            loc_cm=(values[12], values[13], values[14]),
            loc_err=(values[15], values[16], values[17]),
            order_count=values[18],
            received_at=received_at,
        )

    @staticmethod
    def _decode_vision(frame: bytes, received_at: float) -> Fh0cVisionFrame:
        values = _VISION_STRUCT.unpack(frame[3:-1])
        return Fh0cVisionFrame(
            drone_id=values[0],
            flag=values[1],
            tag_id=values[2],
            blob_count=values[3],
            blob_area=values[4],
            blob_width=values[5],
            blob_height=values[6],
            received_at=received_at,
        )

    def get_base(self) -> Fh0cBaseFrame | None:
        with self._lock:
            return self._latest_base

    def get_vision(self) -> Fh0cVisionFrame | None:
        with self._lock:
            return self._latest_vision

    def is_base_fresh(self, stale_sec: float) -> bool:
        with self._lock:
            if self._latest_base is None:
                return False
            return (self._clock() - self._latest_base.received_at) <= float(stale_sec)

    def is_vision_fresh(self, stale_sec: float) -> bool:
        with self._lock:
            if self._latest_vision is None:
                return False
            return (self._clock() - self._latest_vision.received_at) <= float(stale_sec)

    def get_stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "base_frames": self.base_frames,
                "vision_frames": self.vision_frames,
                "ignored_frames": self.ignored_frames,
                "checksum_errors": self.checksum_errors,
            }

    def reset(self) -> None:
        with self._lock:
            self._buffer.clear()
            self._latest_base = None
            self._latest_vision = None
            self.base_frames = 0
            self.vision_frames = 0
            self.ignored_frames = 0
            self.checksum_errors = 0
