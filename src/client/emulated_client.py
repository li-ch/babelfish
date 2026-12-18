"""Emulated isochronous client for BabelFish transports.

Frozen duties (plans/away_2026-12-16/P_B6_transport.md, stage b):
- isochronous sender/receiver for the tick patterns of stage a:
  P0 audio latents 160 B / 80 ms (or 320 B / 160 ms), optional P1 text/tool
  payloads, P2 video bursts every 6th tick;
- a jitter buffer with lookahead B (default 2 ticks) where
  **underrun = a tick absent at its playout deadline**
  (deadline = send tick time + B, mirroring the stage-a test's
  ``deadline = (tick_seq + LOOKAHEAD_TICKS) * TICK_MS``);
- one ``PlaybackAck`` control datagram per played tick (monotonic by
  construction);
- a barge-in control message raised on a schedule.

Transports are pluggable (see transports.py): ``moq`` (stage-a framing),
``ws`` / ``webrtc`` (stage c). In MoQ mode the lookahead B is produced by the
frozen A4 controller ``src/controller/adaptive_buffer.py``
(``B* = clip(z*sqrt(sigma_net^2 + sigma_gpu^2) - lam*p_barge*C_waste, B_min,
B_max)``) fed with the client's measured arrival-delay jitter (sigma_net),
sigma_gpu = 0 (client side has no GPU), and p_barge = 1.0 at each barge-in
decaying per subsequent tick.

Implementation choices the program file leaves open (disclosed in the stage-b
report): P1 off by default (the frozen Exp N1 profile has no P1 traffic);
``12 KB`` P2 burst read as 12,000 B for cross-stage consistency with the
landed stage-a shedding test; playout deadlines frozen at send time; sender
stays isochronous through barge-ins while post-cutoff ticks are cancelled at
their deadline (not counted as underruns, no ack); cancellation latency =
first post-barge-in cancelled deadline minus the barge-in raise time.

The same event-driven core runs on a deterministic ``VirtualClock`` (tests)
or the ``RealtimeClock`` (stage c/d loopbacks). Pure Python 3.12 standard
library only.
"""

from __future__ import annotations

import os
import statistics
import sys
import threading
from collections import deque
from dataclasses import dataclass, field
import time

try:  # package import (src is a package) or flat import (pytest rootdir)
    from . import framing
    from .transports import FakeTransport, ObjectMessage, Transport, build_transport
except ImportError:  # pragma: no cover - flat layout
    import framing
    from transports import FakeTransport, ObjectMessage, Transport, build_transport

# The frozen A4 controller lives in src/controller/adaptive_buffer.py; wire it
# in regardless of how this module is imported.
try:
    from adaptive_buffer import AdaptiveBuffer, AdaptiveBufferConfig
except ImportError:
    _controller_dir = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), os.pardir, "controller"
    )
    if _controller_dir not in sys.path:
        sys.path.insert(0, _controller_dir)
    from adaptive_buffer import AdaptiveBuffer, AdaptiveBufferConfig


# ---- clocks ---------------------------------------------------------------


class VirtualClock:
    """Deterministic discrete-event clock (unit tests, replay). Events at
    equal times fire in scheduling order (FIFO), so send ticks scheduled
    ahead of barge-in events make the barge-in cutoff exact."""

    def __init__(self) -> None:
        import heapq

        self._heapq = heapq
        self._now_ms = 0.0
        self._queue: list[tuple[float, int, object]] = []
        self._seq = 0

    def now_ms(self) -> float:
        return self._now_ms

    def now_ns(self) -> int:
        return int(round(self._now_ms * 1e6))

    def schedule(self, delay_ms: float, fn) -> None:
        at = max(self._now_ms, self._now_ms + delay_ms)
        self._seq += 1
        self._heapq.heappush(self._queue, (at, self._seq, fn))

    def run_until(self, end_ms: float) -> None:
        heapq = self._heapq
        while self._queue and self._queue[0][0] <= end_ms + 1e-9:
            at, _, fn = heapq.heappop(self._queue)
            self._now_ms = max(self._now_ms, at)
            fn()
        self._now_ms = max(self._now_ms, end_ms)


class RealtimeClock:
    """Wall-clock scheduler for live loopbacks (stage c/d)."""

    def __init__(self) -> None:
        self._t0_mono = time.monotonic()
        self._t0_ns = time.monotonic_ns()
        self._timers: list[threading.Timer] = []
        self._lock = threading.Lock()

    def now_ms(self) -> float:
        return (time.monotonic() - self._t0_mono) * 1000.0

    def now_ns(self) -> int:
        return time.monotonic_ns() - self._t0_ns

    def schedule(self, delay_ms: float, fn) -> None:
        timer = threading.Timer(max(0.0, delay_ms) / 1000.0, fn)
        with self._lock:
            self._timers.append(timer)
        timer.daemon = True
        timer.start()

    def stop(self) -> None:
        with self._lock:
            for t in self._timers:
                t.cancel()
            self._timers.clear()


# ---- frozen tick profile ---------------------------------------------------


@dataclass(frozen=True)
class TickProfile:
    """Isochronous tick pattern (stage-a definitions). ``12 KB`` P2 is read
    as 12,000 B, matching the landed stage-a shedding test."""

    tick_ms: int = 80
    audio_bytes: int = 160
    video_bytes: int = 12_000
    video_every: int = 6
    p1_bytes: int = 0  # frozen N1 profile carries no P1 traffic
    p1_every: int = 6

    @classmethod
    def narrow(cls) -> "TickProfile":
        """160 B / 80 ms audio."""
        return cls()

    @classmethod
    def wide(cls) -> "TickProfile":
        """320 B / 160 ms audio."""
        return cls(tick_ms=160, audio_bytes=320)

    def is_video_tick(self, tick_seq: int) -> bool:
        return self.video_every > 0 and self.video_bytes > 0 and tick_seq % self.video_every == 0

    def is_p1_tick(self, tick_seq: int) -> bool:
        return self.p1_bytes > 0 and self.p1_every > 0 and tick_seq % self.p1_every == 0


# ---- client ----------------------------------------------------------------


@dataclass
class ClientConfig:
    profile: TickProfile = field(default_factory=TickProfile.narrow)
    # "auto": adaptive iff transport.name == "moq" (the frozen wiring);
    # "adaptive"/"fixed" override explicitly.
    lookahead_mode: str = "auto"
    lookahead_ticks: float = 2.0  # frozen default B = 2 ticks (fixed mode)
    adaptive_config: AdaptiveBufferConfig | None = None  # default: scaled ticks
    barge_in_period_ms: float = 5000.0  # 0 disables the schedule
    ping_period_ms: float = 1000.0  # 0 disables RTT telemetry
    p_barge_decay_per_tick: float = 0.5
    sigma_window: int = 64  # arrival-delay samples for sigma_net

    def resolve_adaptive_config(self, profile: TickProfile) -> AdaptiveBufferConfig:
        # B_min = 1 tick, B_max = 2 ticks of this profile (identical to the
        # frozen A4 defaults for the 80 ms profile).
        if self.adaptive_config is not None:
            return self.adaptive_config
        return AdaptiveBufferConfig(
            z=2.0,
            lam=1.0,
            c_waste_ms=1000.0,
            b_min_ms=float(profile.tick_ms),
            b_max_ms=float(2 * profile.tick_ms),
        )


@dataclass
class LookaheadDecision:
    """One controller update (adaptive mode) for audit/replay."""

    at_ms: float
    sigma_net_ms: float
    p_barge: float
    lookahead_ms: float


def p999(values: list[float]) -> float:
    """Nearest-rank 99.9th percentile (max for small samples)."""
    if not values:
        return float("nan")
    ordered = sorted(values)
    import math

    rank = max(1, math.ceil(0.999 * len(ordered)))
    return ordered[min(len(ordered) - 1, rank - 1)]


class EmulatedClient:
    """Isochronous sender/receiver with a deadline-based jitter buffer.

    Sender: publishes a P0 audio object every ``tick_ms`` (payload size per
    the profile), a P2 video burst on every 6th tick, optional P1 payloads.
    Receiver: at each tick's playout deadline (send time + lookahead B),
    plays the buffered tick (sending ``PlaybackAck``) or counts an underrun.
    """

    def __init__(self, transport: Transport, clock, config: ClientConfig | None = None) -> None:
        self.transport = transport
        self.clock = clock
        self.config = config or ClientConfig()
        mode = self.config.lookahead_mode
        if mode == "auto":
            mode = "adaptive" if transport.name == "moq" else "fixed"
        self.lookahead_mode = mode
        self.adaptive_config = self.config.resolve_adaptive_config(self.config.profile)
        self.controller = AdaptiveBuffer(
            session_id="emulated-client", config=self.adaptive_config
        )
        self.p_barge = 0.0
        self._sigma_window: deque[float] = deque(maxlen=self.config.sigma_window)

        self.transport.on_object(self._on_object)
        self.transport.on_control(self._on_control)

        # per-run state
        self._buffer: dict[int, float] = {}  # tick_seq -> arrival_ms
        self._status: dict[int, str] = {}
        self._lookahead_history: list[float] = []
        self._decision_log: list[LookaheadDecision] = []
        self._barge_cutoff: int | None = None
        self._open_barge: tuple[int, float] | None = None
        self._barge_ins = 0
        self._played = 0
        self._underruns = 0
        self._cancelled = 0
        self._late_arrivals = 0
        self._acks = 0
        self._p2_delivered = 0
        self._p1_delivered = 0
        self._p2_sent = 0
        self._p1_sent = 0
        self._arrival_delays: list[float] = []
        self._cancel_latencies: list[float] = []
        self._rtts_ms: list[float] = []
        self._n_ticks = 0
        self._t0_ms: float = 0.0
        self._lock = threading.RLock()
        self._realtime_done: threading.Event | None = None

    # ---- run loop ----------------------------------------------------------
    def run(self, duration_ms: float, tail_ms: float = 0.0) -> None:
        """Run the conversation for ``duration_ms`` of client time, then let
        ``tail_ms`` of in-flight deliveries land before returning."""
        prof = self.config.profile
        self._n_ticks = int(duration_ms // prof.tick_ms)
        self._t0_ms = self.clock.now_ms()
        horizon = self._t0_ms + duration_ms + tail_ms
        for k in range(self._n_ticks):
            self.clock.schedule(k * prof.tick_ms, lambda k=k: self._send_tick(k))
        if self.config.barge_in_period_ms > 0:
            i = 1
            while i * self.config.barge_in_period_ms < duration_ms:
                self.clock.schedule(
                    i * self.config.barge_in_period_ms, lambda i=i: self._raise_barge_in(i)
                )
                i += 1
        if self.config.ping_period_ms > 0:
            i = 1
            while i * self.config.ping_period_ms < duration_ms:
                self.clock.schedule(
                    i * self.config.ping_period_ms, lambda: self._send_ping()
                )
                i += 1

        if isinstance(self.clock, VirtualClock):
            self.clock.run_until(horizon)
        else:
            self._realtime_done = threading.Event()
            self.clock.schedule(horizon, self._realtime_done.set)
            self._realtime_done.wait(timeout=(horizon / 1000.0) + 5.0)
            if isinstance(self.clock, RealtimeClock):
                self.clock.stop()

    # ---- sender ------------------------------------------------------------
    def _payload(self, class_id: int, tick_seq: int, size: int) -> bytes:
        return bytes(((tick_seq * 7 + class_id) & 0xFF,) ) * size

    def _send_tick(self, k: int) -> None:
        with self._lock:
            prof = self.config.profile
            # lookahead for this tick (frozen at send time)
            if self.lookahead_mode == "adaptive":
                b_ms = self.controller.update(self.sigma_net_ms(), self.p_barge)
                self._decision_log.append(
                    LookaheadDecision(self.clock.now_ms(), self.sigma_net_ms(),
                                      self.p_barge, b_ms)
                )
            else:
                b_ms = self.config.lookahead_ticks * prof.tick_ms
            self._lookahead_history.append(b_ms)

            self.transport.send_object(
                ObjectMessage(class_id=framing.CLASS_P0,
                              track=framing.TRACK_AUDIO_LATENTS, tick_seq=k,
                              payload=self._payload(framing.CLASS_P0, k, prof.audio_bytes))
            )
            if prof.is_video_tick(k):
                self._p2_sent += 1
                self.transport.send_object(
                    ObjectMessage(class_id=framing.CLASS_P2,
                                  track=framing.TRACK_VIDEO, tick_seq=k,
                                  payload=self._payload(framing.CLASS_P2, k, prof.video_bytes))
                )
            if prof.is_p1_tick(k):
                self._p1_sent += 1
                self.transport.send_object(
                    ObjectMessage(class_id=framing.CLASS_P1,
                                  track=framing.TRACK_TEXT_TOOL, tick_seq=k,
                                  payload=self._payload(framing.CLASS_P1, k, prof.p1_bytes))
                )
            # playout deadline: send time + B (stage-a deadline formula)
            deadline = self._t0_ms + k * prof.tick_ms + b_ms
            self.clock.schedule(
                deadline - self.clock.now_ms(), lambda k=k, d=deadline: self._playout(k, d)
            )
            # barge-in probability decays each subsequent tick
            self.p_barge = max(0.0, self.p_barge * self.config.p_barge_decay_per_tick)

    def _send_ping(self) -> None:
        with self._lock:
            self.transport.send_control(framing.Ping(t_send_ns=self.clock.now_ns()))

    # ---- barge-in ----------------------------------------------------------
    def _raise_barge_in(self, seq: int) -> None:
        with self._lock:
            self._barge_ins += 1
            # cutoff: the highest tick_seq already handed to the transport
            # (its send event fired); ticks already sent may still play,
            # everything after them is cancelled (see module docstring).
            self._barge_cutoff = self._cutoff_from_state()
            self._open_barge = (seq, self.clock.now_ms())
            self.p_barge = 1.0
            self.transport.send_control(
                framing.BargeIn(seq=seq, t_ns=self.clock.now_ns())
            )

    def _cutoff_from_state(self) -> int:
        """Highest tick_seq already sent (tick events are scheduled ahead of
        barge-in events at equal times, so ``(now - t0) // tick_ms`` is
        exact)."""
        return int((self.clock.now_ms() - self._t0_ms)
                   // self.config.profile.tick_ms)

    # ---- receiver ----------------------------------------------------------
    def _on_object(self, class_id: int, track: int, tick_seq: int,
                   payload: bytes, arrival_ms: float) -> None:
        with self._lock:
            if class_id == framing.CLASS_P0:
                # Telemetry first: the jitter estimate samples EVERY P0
                # arrival (late ones too), otherwise the estimate starves
                # exactly when the network is worst.
                nominal = self._t0_ms + tick_seq * self.config.profile.tick_ms
                delay = max(0.0, arrival_ms - nominal)
                self._arrival_delays.append(delay)
                self._sigma_window.append(delay)
                status = self._status.get(tick_seq)
                if status in ("played", "underrun", "cancelled"):
                    self._late_arrivals += 1
                    return
                self._buffer[tick_seq] = arrival_ms
                self._status[tick_seq] = "buffered"
            elif class_id == framing.CLASS_P2:
                self._p2_delivered += 1
            elif class_id == framing.CLASS_P1:
                self._p1_delivered += 1

    def _playout(self, tick_seq: int, deadline_ms: float) -> None:
        with self._lock:
            cutoff = self._barge_cutoff
            if cutoff is not None and tick_seq > cutoff:
                self._status[tick_seq] = "cancelled"
                self._cancelled += 1
                if self._open_barge is not None:
                    seq, raised_ms = self._open_barge
                    self._cancel_latencies.append(deadline_ms - raised_ms)
                    self._open_barge = None
                return
            if tick_seq in self._buffer:
                self._status[tick_seq] = "played"
                self._played += 1
                self.transport.send_control(
                    framing.PlaybackAck(tick_seq=tick_seq,
                                        t_played_ns=self.clock.now_ns())
                )
                self._acks += 1
            else:
                self._status[tick_seq] = "underrun"
                self._underruns += 1

    def _on_control(self, msg) -> None:
        with self._lock:
            if isinstance(msg, framing.Pong):
                rtt_ms = (self.clock.now_ns() - msg.t_send_ns) / 1e6
                self._rtts_ms.append(rtt_ms)
            # PlaybackAck / BargeIn / Stall datagrams inbound are recorded by
            # the transport layer if needed; the client originates them.

    # ---- telemetry ---------------------------------------------------------
    def sigma_net_ms(self) -> float:
        if len(self._sigma_window) < 2:
            return 0.0
        return statistics.pstdev(self._sigma_window)

    # ---- metrics -----------------------------------------------------------
    @property
    def played(self) -> int:
        return self._played

    @property
    def underruns(self) -> int:
        return self._underruns

    @property
    def cancelled(self) -> int:
        return self._cancelled

    @property
    def late_arrivals(self) -> int:
        return self._late_arrivals

    @property
    def acks(self) -> int:
        return self._acks

    @property
    def barge_ins(self) -> int:
        return self._barge_ins

    @property
    def p2_sent(self) -> int:
        return self._p2_sent

    @property
    def p2_delivered(self) -> int:
        return self._p2_delivered

    @property
    def arrival_delays_ms(self) -> list[float]:
        return list(self._arrival_delays)

    @property
    def cancel_latencies_ms(self) -> list[float]:
        return list(self._cancel_latencies)

    @property
    def rtts_ms(self) -> list[float]:
        return list(self._rtts_ms)

    @property
    def lookahead_history_ms(self) -> list[float]:
        return list(self._lookahead_history)

    @property
    def decision_log(self) -> list[LookaheadDecision]:
        return list(self._decision_log)

    def summary(self, duration_ms: float | None = None) -> dict:
        due = self._played + self._underruns + self._cancelled
        out = {
            "ticks": self._n_ticks,
            "due": due,
            "played": self._played,
            "underruns": self._underruns,
            "cancelled": self._cancelled,
            "late_arrivals": self._late_arrivals,
            "underrun_pct": (self._underruns / due) if due else float("nan"),
            "acks": self._acks,
            "barge_ins": self._barge_ins,
            "p1_sent": self._p1_sent,
            "p1_delivered": self._p1_delivered,
            "p2_sent": self._p2_sent,
            "p2_delivered": self._p2_delivered,
            "p999_arrival_delay_ms": p999(self._arrival_delays),
            "cancel_latencies_ms": list(self._cancel_latencies),
            "rtts_ms": list(self._rtts_ms),
            "sigma_net_ms": self.sigma_net_ms(),
        }
        if duration_ms is not None and duration_ms > 0:
            out["p2_frames_per_s"] = self._p2_delivered / (duration_ms / 1000.0)
        return out


__all__ = [
    "ClientConfig",
    "EmulatedClient",
    "FakeTransport",
    "LookaheadDecision",
    "RealtimeClock",
    "TickProfile",
    "Transport",
    "TransportUnavailable",
    "VirtualClock",
    "build_transport",
    "p999",
]
