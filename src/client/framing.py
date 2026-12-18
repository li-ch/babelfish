"""Stage-a wire framing, Python side (DGX plan Step 6 stage b).

Byte-for-byte mirror of the frozen stage-a Rust framing in
``src/transport/dsow-transport/src/lib.rs`` so the emulated client can speak
to the real gateway (and to the ws/webrtc baselines' harnesses) without any
translation layer:

- Object header (14 B): ``class u8 | track u8 | tick_seq u64 BE | payload_len u32 BE``
  followed by exactly ``payload_len`` payload bytes on one unidirectional
  stream per object.
- Control datagrams (QUIC datagram payload): 1 type byte + big-endian body,
  types 0..5 = PING, PONG, BARGE_IN, PLAYBACK_ACK, STALL_INJECT, STALL_DONE.

Pure Python 3.12 standard library only.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass

# ---- stream classes / tracks (frozen stage-a definitions) ----
CLASS_P0 = 0
CLASS_P1 = 1
CLASS_P2 = 2

TRACK_AUDIO_LATENTS = 0  # P0
TRACK_TEXT_TOOL = 1      # P1
TRACK_VIDEO = 2          # P2

_CLASS_OF_TRACK = {
    TRACK_AUDIO_LATENTS: CLASS_P0,
    TRACK_TEXT_TOOL: CLASS_P1,
    TRACK_VIDEO: CLASS_P2,
}

HEADER_LEN = 14
MAX_OBJECT_BYTES = 1 << 20  # gateway MAX_OBJECT_BYTES (1 MiB sanity cap)

# ---- control datagram type bytes ----
DGRAM_PING = 0
DGRAM_PONG = 1
DGRAM_BARGE_IN = 2
DGRAM_PLAYBACK_ACK = 3
DGRAM_STALL_INJECT = 4
DGRAM_STALL_DONE = 5


class FrameError(ValueError):
    """Raised on any malformed frame (mirror of Rust FrameError)."""


@dataclass(frozen=True)
class ObjectHeader:
    """One-object stream header; mirrors Rust ``ObjectHeader``."""

    class_id: int
    track: int
    tick_seq: int
    payload_len: int

    def encode(self) -> bytes:
        return bytes(
            (
                self.class_id,
                self.track,
            )
        ) + struct.pack(">QI", self.tick_seq, self.payload_len)


@dataclass(frozen=True)
class Ping:
    t_send_ns: int


@dataclass(frozen=True)
class Pong:
    t_send_ns: int
    t_recv_ns: int


@dataclass(frozen=True)
class BargeIn:
    seq: int
    t_ns: int


@dataclass(frozen=True)
class PlaybackAck:
    tick_seq: int
    t_played_ns: int


@dataclass(frozen=True)
class StallInject:
    duration_ms: int


@dataclass(frozen=True)
class StallDone:
    duration_ms: int


ControlMessage = Ping | Pong | BargeIn | PlaybackAck | StallInject | StallDone


def encode_object(header: ObjectHeader, payload: bytes) -> bytes:
    """Header + payload on one frame (one QUIC unidirectional stream)."""
    if not 0 <= header.class_id <= 2:
        raise FrameError(f"unknown class {header.class_id}")
    if header.track not in _CLASS_OF_TRACK:
        raise FrameError(f"unknown track {header.track}")
    if _CLASS_OF_TRACK[header.track] != header.class_id:
        raise FrameError("class/track mismatch")
    if len(payload) != header.payload_len:
        raise FrameError("payload_len does not match payload size")
    if header.payload_len > MAX_OBJECT_BYTES:
        raise FrameError("payload too long")
    return header.encode() + payload


def decode_object(buf: bytes | bytearray | memoryview) -> tuple[ObjectHeader, bytes]:
    raw = bytes(buf)
    if len(raw) < HEADER_LEN:
        raise FrameError("truncated header")
    class_id, track = raw[0], raw[1]
    tick_seq, payload_len = struct.unpack(">QI", raw[2:HEADER_LEN])
    if class_id not in (CLASS_P0, CLASS_P1, CLASS_P2):
        raise FrameError(f"unknown class {class_id}")
    if track not in _CLASS_OF_TRACK:
        raise FrameError(f"unknown track {track}")
    if _CLASS_OF_TRACK[track] != class_id:
        raise FrameError("class/track mismatch")
    if payload_len > MAX_OBJECT_BYTES:
        raise FrameError("payload too long")
    payload = raw[HEADER_LEN:]
    if len(payload) != payload_len:
        raise FrameError("truncated payload")
    return ObjectHeader(class_id, track, tick_seq, payload_len), payload


def encode_control(msg: ControlMessage) -> bytes:
    """Mirror of Rust ``ControlDatagram::encode`` (type byte + BE body)."""
    if isinstance(msg, Ping):
        return bytes((DGRAM_PING,)) + struct.pack(">Q", msg.t_send_ns)
    if isinstance(msg, Pong):
        return bytes((DGRAM_PONG,)) + struct.pack(">QQ", msg.t_send_ns, msg.t_recv_ns)
    if isinstance(msg, BargeIn):
        return bytes((DGRAM_BARGE_IN,)) + struct.pack(">QQ", msg.seq, msg.t_ns)
    if isinstance(msg, PlaybackAck):
        return bytes((DGRAM_PLAYBACK_ACK,)) + struct.pack(
            ">QQ", msg.tick_seq, msg.t_played_ns
        )
    if isinstance(msg, StallInject):
        return bytes((DGRAM_STALL_INJECT,)) + struct.pack(">H", msg.duration_ms)
    if isinstance(msg, StallDone):
        return bytes((DGRAM_STALL_DONE,)) + struct.pack(">H", msg.duration_ms)
    raise FrameError(f"unsupported control message {msg!r}")


def decode_control(buf: bytes | bytearray | memoryview) -> ControlMessage:
    raw = bytes(buf)
    if not raw:
        raise FrameError("truncated (empty)")
    kind, body = raw[0], raw[1:]
    need = {DGRAM_PING: 8, DGRAM_PONG: 16, DGRAM_BARGE_IN: 16,
            DGRAM_PLAYBACK_ACK: 16, DGRAM_STALL_INJECT: 2, DGRAM_STALL_DONE: 2}
    if kind not in need:
        raise FrameError(f"unknown datagram type {kind}")
    if len(body) != need[kind]:
        raise FrameError("truncated datagram body")
    if kind == DGRAM_PING:
        (t,) = struct.unpack(">Q", body)
        return Ping(t)
    if kind == DGRAM_PONG:
        a, b = struct.unpack(">QQ", body)
        return Pong(a, b)
    if kind == DGRAM_BARGE_IN:
        a, b = struct.unpack(">QQ", body)
        return BargeIn(a, b)
    if kind == DGRAM_PLAYBACK_ACK:
        a, b = struct.unpack(">QQ", body)
        return PlaybackAck(a, b)
    if kind == DGRAM_STALL_INJECT:
        (d,) = struct.unpack(">H", body)
        return StallInject(d)
    (d,) = struct.unpack(">H", body)
    return StallDone(d)
