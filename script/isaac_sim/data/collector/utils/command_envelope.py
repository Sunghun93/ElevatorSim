"""Pure codec and ordering contract for collector atomic ROS2 commands.

The wire type is ``std_msgs/msg/Float64MultiArray`` so Isaac Sim can publish
the complete request without importing Cyclo message support.  Integer fields
are deliberately bounded to values represented exactly by IEEE-754 float64.
This module has no Isaac, ROS, or rclpy dependency and is shared by the
collector and the AI-worker relay.
"""

from dataclasses import dataclass
import math
import struct
from typing import Dict, Iterable, Optional, Tuple
import zlib


PROTOCOL_VERSION = 1
PROTOCOL_MODE = "atomic_v1"

RIGHT_ENVELOPE_SIZE = 12
HEAD_ENVELOPE_SIZE = 7
STATUS_ENVELOPE_SIZE = 7

MAX_SESSION_ID = (1 << 32) - 1
MAX_REQUEST_ID = 1 << 53
MAX_DURATION_SEC = 60.0
QUATERNION_NORM_TOLERANCE = 1e-5

RIGHT_PHASE_APPROACH = 1
RIGHT_PHASE_PRESS = 2
RIGHT_PHASE_RETREAT = 3
RIGHT_PHASE_CODES = {
    "approach": RIGHT_PHASE_APPROACH,
    "press": RIGHT_PHASE_PRESS,
    "retreat": RIGHT_PHASE_RETREAT,
}
RIGHT_PHASE_NAMES = {value: key for key, value in RIGHT_PHASE_CODES.items()}

HEAD_KIND_HOME = 1
HEAD_KIND_BUTTON = 2
HEAD_KIND_RESULT = 3
HEAD_KIND_CODES = {
    "home": HEAD_KIND_HOME,
    "button": HEAD_KIND_BUTTON,
    "result": HEAD_KIND_RESULT,
}
HEAD_KIND_NAMES = {value: key for key, value in HEAD_KIND_CODES.items()}

STATUS_DISPATCHED = 1
STATUS_DUPLICATE_REACK = 2
STATUS_REJECTED_OLD = 10
STATUS_REJECTED_SESSION = 11
STATUS_REJECTED_ID_COLLISION = 12
STATUS_REJECTED_PAYLOAD = 13
STATUS_REJECTED_MULTIPLE_PUBLISHERS = 14
STATUS_CODES = {
    STATUS_DISPATCHED,
    STATUS_DUPLICATE_REACK,
    STATUS_REJECTED_OLD,
    STATUS_REJECTED_SESSION,
    STATUS_REJECTED_ID_COLLISION,
    STATUS_REJECTED_PAYLOAD,
    STATUS_REJECTED_MULTIPLE_PUBLISHERS,
}
STATUS_NAMES = {
    STATUS_DISPATCHED: "dispatched",
    STATUS_DUPLICATE_REACK: "duplicate_reack",
    STATUS_REJECTED_OLD: "rejected_old",
    STATUS_REJECTED_SESSION: "rejected_session",
    STATUS_REJECTED_ID_COLLISION: "rejected_id_collision",
    STATUS_REJECTED_PAYLOAD: "rejected_payload",
    STATUS_REJECTED_MULTIPLE_PUBLISHERS: "rejected_multiple_publishers",
}
ACCEPTED_STATUS_CODES = {STATUS_DISPATCHED, STATUS_DUPLICATE_REACK}

DISPOSITION_NEW = "new"
DISPOSITION_DUPLICATE = "duplicate"
DISPOSITION_OLD = "old"
DISPOSITION_SESSION_MISMATCH = "session_mismatch"
DISPOSITION_ID_COLLISION = "id_collision"


@dataclass(frozen=True)
class RightCommand:
    version: int
    session_id: int
    request_id: int
    phase_code: int
    position_base_xyz: Tuple[float, float, float]
    quaternion_base_wxyz: Tuple[float, float, float, float]
    duration_sec: float
    values: Tuple[float, ...]
    crc32: int

    @property
    def phase(self) -> str:
        return RIGHT_PHASE_NAMES[self.phase_code]


@dataclass(frozen=True)
class HeadCommand:
    version: int
    session_id: int
    request_id: int
    kind_code: int
    joint_positions: Tuple[float, float]
    duration_sec: float
    values: Tuple[float, ...]
    crc32: int

    @property
    def kind(self) -> str:
        return HEAD_KIND_NAMES[self.kind_code]


@dataclass(frozen=True)
class DispatchStatus:
    version: int
    session_id: int
    request_id: int
    command_code: int
    status_code: int
    payload_crc32: int
    relay_instance_id: int
    values: Tuple[float, ...]

    @property
    def status(self) -> str:
        return STATUS_NAMES[self.status_code]

    @property
    def accepted(self) -> bool:
        return self.status_code in ACCEPTED_STATUS_CODES


@dataclass(frozen=True)
class _AcceptedRecord:
    request_id: int
    canonical_bytes: bytes
    crc32: int


class AtomicRequestLedger:
    """Process-local session latch and exact duplicate classifier.

    ``classify`` is side-effect free.  The relay calls ``commit`` only after
    the downstream ROS publish call succeeds, so malformed or failed commands
    never consume a request id.
    """

    def __init__(self):
        self.session_id: Optional[int] = None
        self._streams: Dict[str, _AcceptedRecord] = {}

    def classify(
        self,
        stream: str,
        session_id: int,
        request_id: int,
        envelope_values: Iterable[float],
    ) -> str:
        stream_name = _stream_name(stream)
        _bounded_integer("session_id", session_id, 1, MAX_SESSION_ID)
        _bounded_integer("request_id", request_id, 1, MAX_REQUEST_ID)
        encoded = canonical_bytes(envelope_values)
        if self.session_id is not None and session_id != self.session_id:
            return DISPOSITION_SESSION_MISMATCH
        record = self._streams.get(stream_name)
        if record is None or request_id > record.request_id:
            return DISPOSITION_NEW
        if request_id < record.request_id:
            return DISPOSITION_OLD
        if encoded == record.canonical_bytes:
            return DISPOSITION_DUPLICATE
        return DISPOSITION_ID_COLLISION

    def commit(
        self,
        stream: str,
        session_id: int,
        request_id: int,
        envelope_values: Iterable[float],
    ) -> None:
        disposition = self.classify(
            stream, session_id, request_id, envelope_values
        )
        if disposition != DISPOSITION_NEW:
            raise ValueError(
                "새 request만 commit할 수 있습니다: "
                f"stream={stream} disposition={disposition}"
            )
        values = _float_tuple(envelope_values)
        if self.session_id is None:
            self.session_id = int(session_id)
        self._streams[_stream_name(stream)] = _AcceptedRecord(
            request_id=int(request_id),
            canonical_bytes=canonical_bytes(values),
            crc32=payload_crc32(values),
        )

    def accepted_record(self, stream: str) -> Optional[_AcceptedRecord]:
        return self._streams.get(_stream_name(stream))


def right_idle_envelope() -> Tuple[float, ...]:
    return (0.0,) * RIGHT_ENVELOPE_SIZE


def head_idle_envelope() -> Tuple[float, ...]:
    return (0.0,) * HEAD_ENVELOPE_SIZE


def is_idle_envelope(values: Iterable[float], expected_size: int) -> bool:
    result = _float_tuple(values)
    return len(result) == expected_size and all(value == 0.0 for value in result)


def right_phase_code(phase: str) -> int:
    try:
        return RIGHT_PHASE_CODES[str(phase)]
    except KeyError as error:
        raise ValueError(f"알 수 없는 right phase: {phase!r}") from error


def head_kind_code(kind: str) -> int:
    normalized = str(kind).split(":", 1)[0]
    try:
        return HEAD_KIND_CODES[normalized]
    except KeyError as error:
        raise ValueError(f"알 수 없는 head kind: {kind!r}") from error


def encode_right_command(
    *,
    session_id: int,
    request_id: int,
    phase: str,
    position_base_xyz: Iterable[float],
    quaternion_base_wxyz: Iterable[float],
    duration_sec: float,
) -> Tuple[float, ...]:
    position = _finite_vector("position_base_xyz", position_base_xyz, 3)
    quaternion = _unit_quaternion(quaternion_base_wxyz)
    values = (
        float(PROTOCOL_VERSION),
        float(_bounded_integer(
            "session_id", session_id, 1, MAX_SESSION_ID
        )),
        float(_bounded_integer(
            "request_id", request_id, 1, MAX_REQUEST_ID
        )),
        float(right_phase_code(phase)),
        *position,
        *quaternion,
        _duration(duration_sec),
    )
    decode_right_command(values)
    return values


def decode_right_command(values: Iterable[float]) -> RightCommand:
    data = _message_values("right command", values, RIGHT_ENVELOPE_SIZE)
    if is_idle_envelope(data, RIGHT_ENVELOPE_SIZE):
        raise ValueError("right IDLE envelope는 command가 아닙니다")
    version = _version(data[0])
    session_id = _bounded_integer(
        "session_id", data[1], 1, MAX_SESSION_ID
    )
    request_id = _bounded_integer(
        "request_id", data[2], 1, MAX_REQUEST_ID
    )
    phase_code = _bounded_integer(
        "phase_code", data[3], min(RIGHT_PHASE_NAMES), max(RIGHT_PHASE_NAMES)
    )
    if phase_code not in RIGHT_PHASE_NAMES:
        raise ValueError(f"지원하지 않는 right phase code: {phase_code}")
    position = _finite_vector("position_base_xyz", data[4:7], 3)
    quaternion = _unit_quaternion(data[7:11])
    duration_sec = _duration(data[11])
    return RightCommand(
        version=version,
        session_id=session_id,
        request_id=request_id,
        phase_code=phase_code,
        position_base_xyz=position,
        quaternion_base_wxyz=quaternion,
        duration_sec=duration_sec,
        values=data,
        crc32=payload_crc32(data),
    )


def encode_head_command(
    *,
    session_id: int,
    request_id: int,
    kind: str,
    joint_positions: Iterable[float],
    duration_sec: float,
) -> Tuple[float, ...]:
    positions = _finite_vector("head joint_positions", joint_positions, 2)
    values = (
        float(PROTOCOL_VERSION),
        float(_bounded_integer(
            "session_id", session_id, 1, MAX_SESSION_ID
        )),
        float(_bounded_integer(
            "request_id", request_id, 1, MAX_REQUEST_ID
        )),
        float(head_kind_code(kind)),
        *positions,
        _duration(duration_sec),
    )
    decode_head_command(values)
    return values


def decode_head_command(values: Iterable[float]) -> HeadCommand:
    data = _message_values("head command", values, HEAD_ENVELOPE_SIZE)
    if is_idle_envelope(data, HEAD_ENVELOPE_SIZE):
        raise ValueError("head IDLE envelope는 command가 아닙니다")
    version = _version(data[0])
    session_id = _bounded_integer(
        "session_id", data[1], 1, MAX_SESSION_ID
    )
    request_id = _bounded_integer(
        "request_id", data[2], 1, MAX_REQUEST_ID
    )
    kind_code = _bounded_integer(
        "kind_code", data[3], min(HEAD_KIND_NAMES), max(HEAD_KIND_NAMES)
    )
    if kind_code not in HEAD_KIND_NAMES:
        raise ValueError(f"지원하지 않는 head kind code: {kind_code}")
    positions = _finite_vector("head joint_positions", data[4:6], 2)
    duration_sec = _duration(data[6])
    return HeadCommand(
        version=version,
        session_id=session_id,
        request_id=request_id,
        kind_code=kind_code,
        joint_positions=positions,
        duration_sec=duration_sec,
        values=data,
        crc32=payload_crc32(data),
    )


def encode_dispatch_status(
    *,
    session_id: int,
    request_id: int,
    command_code: int,
    status_code: int,
    payload_crc: int,
    relay_instance_id: int,
) -> Tuple[float, ...]:
    if status_code not in STATUS_CODES:
        raise ValueError(f"지원하지 않는 status code: {status_code}")
    values = (
        float(PROTOCOL_VERSION),
        float(_bounded_integer(
            "session_id", session_id, 1, MAX_SESSION_ID
        )),
        float(_bounded_integer(
            "request_id", request_id, 1, MAX_REQUEST_ID
        )),
        float(_bounded_integer("command_code", command_code, 1, 255)),
        float(status_code),
        float(_bounded_integer("payload_crc32", payload_crc, 0, (1 << 32) - 1)),
        float(_bounded_integer(
            "relay_instance_id", relay_instance_id, 1, MAX_SESSION_ID
        )),
    )
    decode_dispatch_status(values)
    return values


def decode_dispatch_status(values: Iterable[float]) -> DispatchStatus:
    data = _message_values("dispatch status", values, STATUS_ENVELOPE_SIZE)
    if is_idle_envelope(data, STATUS_ENVELOPE_SIZE):
        raise ValueError("IDLE status envelope에는 ACK가 없습니다")
    version = _version(data[0])
    session_id = _bounded_integer(
        "session_id", data[1], 1, MAX_SESSION_ID
    )
    request_id = _bounded_integer(
        "request_id", data[2], 1, MAX_REQUEST_ID
    )
    command_code = _bounded_integer("command_code", data[3], 1, 255)
    status_code = _bounded_integer("status_code", data[4], 1, 255)
    if status_code not in STATUS_CODES:
        raise ValueError(f"지원하지 않는 status code: {status_code}")
    payload_crc = _bounded_integer(
        "payload_crc32", data[5], 0, (1 << 32) - 1
    )
    relay_instance_id = _bounded_integer(
        "relay_instance_id", data[6], 1, MAX_SESSION_ID
    )
    return DispatchStatus(
        version=version,
        session_id=session_id,
        request_id=request_id,
        command_code=command_code,
        status_code=status_code,
        payload_crc32=payload_crc,
        relay_instance_id=relay_instance_id,
        values=data,
    )


def status_matches(
    status: DispatchStatus,
    *,
    session_id: int,
    request_id: int,
    command_code: int,
    payload_crc: int,
) -> bool:
    return (
        status.version == PROTOCOL_VERSION
        and status.session_id == int(session_id)
        and status.request_id == int(request_id)
        and status.command_code == int(command_code)
        and status.payload_crc32 == int(payload_crc)
    )


def canonical_bytes(values: Iterable[float]) -> bytes:
    data = _float_tuple(values)
    if not data:
        raise ValueError("빈 envelope는 canonicalize할 수 없습니다")
    if not all(math.isfinite(value) for value in data):
        raise ValueError(f"envelope는 모두 유한해야 합니다: {data}")
    return struct.pack(f"!{len(data)}d", *data)


def payload_crc32(values: Iterable[float]) -> int:
    return zlib.crc32(canonical_bytes(values)) & 0xFFFFFFFF


def _float_tuple(values: Iterable[float]) -> Tuple[float, ...]:
    try:
        return tuple(float(value) for value in values)
    except (TypeError, ValueError) as error:
        raise ValueError(f"envelope는 숫자 배열이어야 합니다: {values}") from error


def _message_values(
    label: str, values: Iterable[float], expected_size: int
) -> Tuple[float, ...]:
    data = _float_tuple(values)
    if len(data) != expected_size:
        raise ValueError(
            f"{label} 길이는 {expected_size}여야 합니다: {len(data)}"
        )
    if not all(math.isfinite(value) for value in data):
        raise ValueError(f"{label}는 모두 유한해야 합니다: {data}")
    return data


def _version(value: float) -> int:
    version = _bounded_integer("protocol_version", value, 1, 255)
    if version != PROTOCOL_VERSION:
        raise ValueError(
            f"지원하지 않는 protocol version: {version}/{PROTOCOL_VERSION}"
        )
    return version


def _bounded_integer(name: str, value, low: int, high: int) -> int:
    numeric = float(value)
    if not math.isfinite(numeric) or not numeric.is_integer():
        raise ValueError(f"{name}은 유한한 정수여야 합니다: {value}")
    integer = int(numeric)
    if integer < low or integer > high:
        raise ValueError(f"{name} 범위는 [{low},{high}]입니다: {integer}")
    return integer


def _finite_vector(
    name: str, values: Iterable[float], expected_size: int
) -> Tuple[float, ...]:
    result = _float_tuple(values)
    if len(result) != expected_size or not all(
        math.isfinite(value) for value in result
    ):
        raise ValueError(
            f"{name}은 유한한 {expected_size}-vector여야 합니다: {result}"
        )
    return result


def _unit_quaternion(values: Iterable[float]) -> Tuple[float, float, float, float]:
    quaternion = _finite_vector("quaternion_wxyz", values, 4)
    norm = math.sqrt(sum(value * value for value in quaternion))
    if not math.isclose(
        norm,
        1.0,
        rel_tol=QUATERNION_NORM_TOLERANCE,
        abs_tol=QUATERNION_NORM_TOLERANCE,
    ):
        raise ValueError(
            f"quaternion_wxyz는 단위 quaternion이어야 합니다: "
            f"{quaternion} norm={norm}"
        )
    return quaternion


def _duration(value) -> float:
    duration = float(value)
    if (
        not math.isfinite(duration)
        or duration <= 0.0
        or duration > MAX_DURATION_SEC
    ):
        raise ValueError(
            f"duration_sec는 (0,{MAX_DURATION_SEC}] 범위여야 합니다: {value}"
        )
    return duration


def _stream_name(stream: str) -> str:
    result = str(stream).strip()
    if not result:
        raise ValueError("stream 이름은 비어 있을 수 없습니다")
    return result
