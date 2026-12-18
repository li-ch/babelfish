"""Pluggable transports for the emulated client (stage b).

The program freezes the transport set as: ``moq`` (stage a gateway framing),
``ws`` and ``webrtc`` (stage c baselines). Stage b ships the transport
interface, the deterministic ``fake`` test transport, and the ``moq``
framing-over-byte-pipe adapter (byte-exact with the stage-a Rust wire
format); the real network pipes for ws/webrtc land in stage c and the real
QUIC pipe for moq in stage d — until then requesting those names raises
:class:`TransportUnavailable` with the exact reason, it never silently
substitutes another transport.

Pure Python 3.12 standard library only.
"""

from __future__ import annotations

import random
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass

try:  # package import or flat import (pytest rootdir, A4 convention)
    from . import framing
    from .framing import ControlMessage, ObjectHeader
except ImportError:  # pragma: no cover - flat layout
    import framing
    from framing import ControlMessage, ObjectHeader

# (class_id, track, tick_seq, payload, arrival_ms)
ObjectCallback = Callable[[int, int, int, bytes, float], None]
ControlCallback = Callable[[ControlMessage], None]


class TransportUnavailable(RuntimeError):
    """A named transport is not usable yet (stage not landed / dep missing)."""


@dataclass(frozen=True)
class ObjectMessage:
    """Outbound object on one stream class."""

    class_id: int
    track: int
    tick_seq: int
    payload: bytes


class Transport(ABC):
    """Minimal transport contract the emulated client is written against.

    ``send_*`` hands the message to the network; inbound traffic arrives
    through the ``on_object`` / ``on_control`` callbacks. Deliveries may be
    asynchronous (scheduled on the client's clock), which is what lets the
    same client core run against the deterministic fake transport and, in
    stages c/d, against real sockets.
    """

    name = "abstract"
    _on_object: ObjectCallback | None = None
    _on_control: ControlCallback | None = None

    def start(self) -> None:
        return None

    def stop(self) -> None:
        return None

    @abstractmethod
    def send_object(self, msg: ObjectMessage) -> None: ...

    @abstractmethod
    def send_control(self, msg: ControlMessage) -> None: ...

    def on_object(self, cb: ObjectCallback) -> None:
        self._on_object = cb

    def on_control(self, cb: ControlCallback) -> None:
        self._on_control = cb


class _Delivery:
    """One scheduled delivery that a later ``stall()`` can postpone."""

    def __init__(self, clock, delay_ms: float, fn: Callable[[], None]) -> None:
        self._clock = clock
        self._fn = fn
        self._fired = False
        self._fire_at = clock.now_ms() + max(0.0, delay_ms)
        self._schedule()

    def _schedule(self) -> None:
        at = self._fire_at
        delay = at - self._clock.now_ms()
        self._clock.schedule(delay, lambda: self._fire_if(at))

    def _fire_if(self, armed_for: float) -> None:
        # A postponed delivery's earlier arming becomes a no-op.
        if self._fired or armed_for < self._fire_at - 1e-9:
            return
        self._fired = True
        self._fn()

    def postpone_to(self, horizon_ms: float) -> None:
        if self._fired or horizon_ms <= self._fire_at + 1e-9:
            return
        self._fire_at = horizon_ms
        self._schedule()


class FakeTransport(Transport):
    """Loopback test double: echoes objects (and Pings as Pongs) back to the
    client after a configurable delay/jitter with per-class loss and a
    stall control. Deterministic for a given seed.

    The client is both publisher and subscriber here, mirroring the stage-a
    gateway session shape (publisher = client, relay back on the subscriber
    side). Other control datagrams (PlaybackAck, BargeIn, ...) are recorded
    in ``sent_control`` for assertions instead of being echoed.
    """

    name = "fake"

    def __init__(
        self,
        clock,
        downlink_delay_ms: float = 0.0,
        uplink_delay_ms: float = 0.0,
        jitter_ms: float = 0.0,
        loss: dict[int, float] | None = None,
        control_delay_ms: float = 0.0,
        seed: int = 0,
    ) -> None:
        self._clock = clock
        self.downlink_delay_ms = downlink_delay_ms
        self.uplink_delay_ms = uplink_delay_ms
        self.jitter_ms = jitter_ms
        self.control_delay_ms = control_delay_ms
        self.loss = loss or {}
        self._rng = random.Random(seed)
        self.sent_objects: list[ObjectMessage] = []
        self.sent_control: list[ControlMessage] = []
        self.delivered_objects: list[tuple[int, int, int, bytes, float]] = []
        self._stall_until_ms: float = -1.0
        self._dropped = 0
        self.dropped_by_class: dict[int, int] = {0: 0, 1: 0, 2: 0}
        self._deliveries: list[_Delivery] = []

    # -- Transport API -----------------------------------------------------
    def send_object(self, msg: ObjectMessage) -> None:
        self.sent_objects.append(msg)
        if self._rng.random() < self.loss.get(msg.class_id, 0.0):
            self._dropped += 1
            self.dropped_by_class[msg.class_id] = (
                self.dropped_by_class.get(msg.class_id, 0) + 1
            )
            return
        delay = self.uplink_delay_ms + self.downlink_delay_ms
        if self.jitter_ms > 0:
            delay += max(0.0, self._rng.gauss(0.0, self.jitter_ms))
        self._arm(delay, lambda m=msg: self._deliver(m))

    def send_control(self, msg: ControlMessage) -> None:
        self.sent_control.append(msg)
        if isinstance(msg, framing.Ping):
            pong = framing.Pong(t_send_ns=msg.t_send_ns,
                                t_recv_ns=self._clock.now_ns())

            def deliver_pong() -> None:
                if self._on_control is not None:
                    self._on_control(pong)

            self._arm(self.control_delay_ms, deliver_pong)

    # -- test controls -----------------------------------------------------
    def stall(self, duration_ms: float) -> None:
        """Hold every in-flight delivery and arm future ones until the
        stall horizon passes (WAN stall emulation, client-side)."""
        now = self._clock.now_ms()
        horizon = max(now + duration_ms, self._stall_until_ms)
        self._stall_until_ms = horizon
        for d in self._deliveries:
            d.postpone_to(horizon)

    @property
    def dropped(self) -> int:
        return self._dropped

    # -- internals ---------------------------------------------------------
    def _deliver(self, msg: ObjectMessage) -> None:
        if self._on_object is None:
            return
        arrival_ms = self._clock.now_ms()
        rec = (msg.class_id, msg.track, msg.tick_seq, msg.payload, arrival_ms)
        self.delivered_objects.append(rec)
        self._on_object(*rec)

    def _arm(self, delay_ms: float, fn: Callable[[], None]) -> None:
        now = self._clock.now_ms()
        hold = max(0.0, self._stall_until_ms - now)
        d = _Delivery(self._clock, delay_ms + hold, fn)
        self._deliveries.append(d)


class PipePair:
    """Two connected in-memory byte pipes (a stand-in for one QUIC
    connection's two directions) with optional transit delay, driven by the
    client's clock.

    Convention: ``pair.a_to_b`` is the end side A writes on and side B reads;
    ``pair.b_to_a`` the reverse. So side A's transport is constructed as
    ``MoqFrameTransport(send_pipe=pair.a_to_b, recv_pipe=pair.b_to_a)`` and
    side B's as the mirror image."""

    def __init__(self, clock, delay_ms: float = 0.0) -> None:
        self.a_to_b = _PipeEnd(clock, delay_ms)
        self.b_to_a = _PipeEnd(clock, delay_ms)


class _PipeEnd:
    def __init__(self, clock, delay_ms: float) -> None:
        self._clock = clock
        self._delay_ms = delay_ms
        self._on_frame: Callable[[bytes], None] | None = None

    def set_reader(self, cb: Callable[[bytes], None]) -> None:
        self._on_frame = cb

    def write(self, frame: bytes) -> None:
        reader = self._on_frame

        def deliver() -> None:
            if reader is not None:
                reader(frame)

        self._clock.schedule(self._delay_ms, deliver)


class MoqFrameTransport(Transport):
    """The ``moq`` pluggable transport at the stage-a wire level: every
    object/control message is framed exactly as the Rust gateway frames it
    (``framing.py`` mirror of ``lib.rs``) and pushed through a byte pipe.
    Control frames carry a 0xFF first byte (a value no object frame can
    start with: object class ids are 0..2) so a single pipe can carry both.
    The real QUIC pipe (aioquic, stage d) or a ws pipe (stage c) plugs in
    under the same four-method interface."""

    name = "moq"
    CTRL_MARKER = 0xFF

    def __init__(self, send_pipe, recv_pipe) -> None:
        self._send_pipe = send_pipe
        recv_pipe.set_reader(self._on_frame_bytes)
        self.received_objects: list[tuple[int, int, int, bytes, float]] = []
        self.received_control: list[ControlMessage] = []

    def _on_frame_bytes(self, frame: bytes) -> None:
        if frame[:1] == bytes((self.CTRL_MARKER,)):
            msg = framing.decode_control(frame[1:])
            self.received_control.append(msg)
            if self._on_control is not None:
                self._on_control(msg)
            return
        header, payload = framing.decode_object(frame)
        rec = (header.class_id, header.track, header.tick_seq, payload, 0.0)
        self.received_objects.append(rec)
        if self._on_object is not None:
            self._on_object(*rec)

    def send_object(self, msg: ObjectMessage) -> None:
        header = ObjectHeader(msg.class_id, msg.track, msg.tick_seq,
                              len(msg.payload))
        self._send_pipe.write(framing.encode_object(header, msg.payload))

    def send_control(self, msg: ControlMessage) -> None:
        self._send_pipe.write(bytes((self.CTRL_MARKER,))
                              + framing.encode_control(msg))


# ---- registry (frozen names) --------------------------------------------

# Stage-c/d baselines register real factories here at import time (see
# experiments/baselines/ws_transport.py). Until a factory is registered the
# frozen names keep raising TransportUnavailable naming their stage — the
# contract the stage-b suite pins (it never registers a factory).
_FACTORIES: dict[str, Callable[..., Transport]] = {}


def register_transport(name: str, factory: Callable[..., Transport]) -> None:
    """Register a real transport factory for one frozen stage-c/d name."""
    if name in ("fake", "moq"):
        raise ValueError(f"{name} is frozen in transports.py; cannot override")
    _FACTORIES[name] = factory


def build_transport(name: str, **kwargs) -> Transport:
    factory = _FACTORIES.get(name)
    if factory is not None:
        return factory(**kwargs)
    if name == "fake":
        return FakeTransport(**kwargs)
    if name == "moq":
        if "send_pipe" not in kwargs or "recv_pipe" not in kwargs:
            raise TransportUnavailable(
                "moq needs byte pipes; the real QUIC (aioquic) pipe lands "
                "with Exp N1 in stage d — the stage-a framing transport "
                "(MoqFrameTransport) is available now"
            )
        return MoqFrameTransport(**kwargs)
    if name == "ws":
        raise TransportUnavailable("ws baseline lands in stage c (B6 baselines)")
    if name == "webrtc":
        raise TransportUnavailable(
            "webrtc baseline lands in stage c (LiveKit; may end LK-UNAVAILABLE)"
        )
    raise TransportUnavailable(f"unknown transport {name!r}; "
                               "known: fake, moq, ws, webrtc")
