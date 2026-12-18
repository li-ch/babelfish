"""B6 stage c — the ``ws`` pluggable transport (real TCP WebSockets).

Bridges the stage-b ``Transport`` interface (``src/client/transports.py``)
onto two real WebSocket connections through ``ws_relay.py``: a publisher
connection everything is sent on, and a subscriber connection whose incoming
binary frames are dispatched to the client callbacks from a reader thread
(arrival timestamps come from the client's clock, so arrivals are ordered by
actual receive time on the subscriber socket).

Wire format is byte-identical to ``MoqFrameTransport`` / the stage-a Rust
framing: one binary frame per object (14 B header + payload) or control
datagram (0xFF marker byte + body). Importing this module registers the
``ws`` factory into ``build_transport``; until then that name raises
``TransportUnavailable`` (the stage-b contract, still pinned by its tests).

Import-time dependency note: the ``websockets`` package (pinned 12.0 in the
stage-c drivers) is imported lazily in ``start()``, so a system without the
package can still import the module and see the registration hook.
"""

from __future__ import annotations

import threading

try:  # package import (src is a package) or flat import (baselines runner)
    from . import framing
    from .framing import ObjectHeader
    from .transports import ObjectMessage, Transport, register_transport
except ImportError:  # pragma: no cover - flat layout
    import framing
    from framing import ObjectHeader
    from transports import ObjectMessage, Transport, register_transport


class WsTransport(Transport):
    """``ws`` baseline transport: pub/sub over the TCP WebSocket relay."""

    name = "ws"
    CTRL_MARKER = 0xFF  # same convention as MoqFrameTransport

    def __init__(self, clock, pub_url: str = "ws://127.0.0.1:7881/pub",
                 sub_url: str = "ws://127.0.0.1:7881/sub",
                 recv_timeout_s: float = 0.05) -> None:
        self._clock = clock
        self._pub_url = pub_url
        self._sub_url = sub_url
        self._recv_timeout_s = recv_timeout_s
        self._pub = None
        self._sub = None
        self._reader: threading.Thread | None = None
        self._stop = threading.Event()
        self.errors: list[Exception] = []
        self.received_objects: list[tuple[int, int, int, bytes, float]] = []
        self.received_control: list = []

    # -- Transport API -----------------------------------------------------
    def start(self) -> None:
        from websockets.sync.client import connect  # lazy: see module note

        self._pub = connect(self._pub_url, max_size=None)
        self._sub = connect(self._sub_url, max_size=None)
        self._reader = threading.Thread(target=self._read_loop, daemon=True,
                                        name="ws-sub-reader")
        self._reader.start()

    def send_object(self, msg: ObjectMessage) -> None:
        header = ObjectHeader(msg.class_id, msg.track, msg.tick_seq,
                              len(msg.payload))
        self._pub.send(framing.encode_object(header, msg.payload))

    def send_control(self, msg) -> None:
        self._pub.send(bytes((self.CTRL_MARKER,)) + framing.encode_control(msg))

    def stop(self) -> None:
        self._stop.set()
        for conn in (self._pub, self._sub):
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass
        if self._reader is not None:
            self._reader.join(timeout=2.0)

    # -- reader thread -------------------------------------------------------
    def _read_loop(self) -> None:
        while not self._stop.is_set():
            try:
                frame = self._sub.recv(timeout=self._recv_timeout_s)
            except (TimeoutError,):
                continue
            except Exception as exc:  # ConnectionClosed etc.
                if not self._stop.is_set():
                    self.errors.append(exc)
                break
            if frame is None:
                break
            try:
                self._dispatch(bytes(frame))
            except Exception as exc:  # framing bug: surface it, don't hang
                self.errors.append(exc)
                break

    def _dispatch(self, frame: bytes) -> None:
        if frame[:1] == bytes((self.CTRL_MARKER,)):
            msg = framing.decode_control(frame[1:])
            self.received_control.append(msg)
            if self._on_control is not None:
                self._on_control(msg)
            return
        header, payload = framing.decode_object(frame)
        arrival_ms = self._clock.now_ms()
        rec = (header.class_id, header.track, header.tick_seq, payload,
               arrival_ms)
        self.received_objects.append(rec)
        if self._on_object is not None:
            self._on_object(*rec)


register_transport(
    "ws",
    lambda **kw: WsTransport(
        clock=kw["clock"],
        pub_url=kw.get("pub_url", WsTransport.__init__.__defaults__[1]),
        sub_url=kw.get("sub_url", WsTransport.__init__.__defaults__[2]),
    ),
)
