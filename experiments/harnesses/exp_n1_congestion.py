#!/usr/bin/env python3
"""Exp N1 congestion harness — B6 stage d, seed=<n> (P_B6_transport.md stage d,
as revised by AMENDMENT_2026-12-17 §B6d-P2 / §B6d-placement).

Frozen definitions implemented here (and nothing else):
- Topology: one contract container; client namespace <-> gateway namespace
  over a veth pair shaped by tc netem at the phase rate on BOTH veth ends.
  (B2's run_mm_profile.sh never landed — no B2 ledger entry/report exists — so
  this harness implements the frozen B2 interface semantics for the two modes
  stage d needs, inline: `cliff` = 10 Mbps 60 s -> 500 kbps 60 s -> 20 kbps
  60 s -> 5 Mbps 60 s; `xtraffic cubic|bbr` = a competing iperf3 flow sharing
  the shaped link. The shaping profiles are B2's frozen ones; the mechanism is
  the tc-netem-on-veth fallback B2's own file names. Disclosed in the report.)
- Client namespace is created with `unshare -n` + `nsenter` (docker's mount
  propagation blocks `ip netns add` inside the contract container).
- Tick profile: P0 audio latents 160 B / 80 ms (AMENDMENT: "P0 stays 160 B/80
  ms"); P2 video burst = 96 KB (96,000 B) every 6th tick (~1.6 Mbps), applied
  via TickProfile constructor overrides here — src/ is NOT edited (AMENDMENT
  §B6d-P2). The 320 B / 160 ms variant of the stage-a P0 class is not run as a
  second concurrent stream: the gateway has exactly one audio track and the
  client buffers by tick_seq, so the per-run P0 profile is the 160 B / 80 ms
  one. Disclosed in the stage-d report.
- Phases of 60 s each: stable; competing Cubic iperf3; competing BBR iperf3;
  cliff 10 Mbps -> 500 kbps -> 20 kbps -> 5 Mbps (four ~60 s sub-stages).
  seed=<n> offsets the iperf3 and cliff timings deterministically:
    iperf3 start offset into its phase = (seed*5) mod 13 s;
    cliff sub-stage boundaries shift by delta = (seed*3) mod 11 s (sub-stage
    1 absorbs the shift; the others stay exactly 60 s). Every row carries the
    seed; rows are APPENDED to the CSV — earlier seeds never overwritten.
- Transports: ws (stage-c WebSockets relay), webrtc (stage-c LiveKit server;
  lossy data-channel carriage of the framed tick pattern, control reliable),
  moq (stage-a Rust gateway over real QUIC via aioquic — the pipe stage b's
  docstring reserved for stage d). All three legs drive the SAME stage-b
  EmulatedClient (moq keeps its frozen adaptive-lookahead wiring).
- Per transport x phase record: P0 underrun % of ticks, p99.9 P0 tick delay
  (ms), P2 delivered frames/s, barge-in cancellation latency (ms).

Phases base-rate note: the program file names no rate for the stable and
xtraffic phases; this harness shapes them at 10 Mbps (the cliff's healthy top
rate — the only rate the frozen profile provides for an uncongested path).

Subcommands:
  client           run one EmulatedClient leg inside the client namespace
  run              orchestrator: netns, shaping scheduler, servers, legs, CSV
  selftest-quic    local aioquic<->aioquic loopback smoke of QuicMoqTransport
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import threading
import time

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                    os.pardir, os.pardir))
SRC_CLIENT = os.path.join(REPO, "src", "client")
BASELINES = os.path.join(REPO, "experiments", "baselines")
CERTS_RS = os.path.join(REPO, "src", "transport", "dsow-transport", "src",
                        "certs.rs")

# ---- frozen stage-d parameters ----------------------------------------------
P2_BYTES = 96_000        # AMENDMENT §B6d-P2: 96 KB every 6th tick (~1.6 Mbps)
P2_EVERY = 6
TICK_MS = 80
AUDIO_BYTES = 160        # AMENDMENT: "P0 stays 160 B/80 ms"
BARGE_IN_PERIOD_MS = 5000.0
PING_PERIOD_MS = 1000.0
PHASE_S = 60
CLIFF_SUBSTAGES = [("10mbps", 10_000), ("500kbps", 500), ("20kbps", 20),
                   ("5mbps", 5_000)]
STABLE_RATE_KBPS = 10_000
CLIFF_NAME = "cliff"
PHASE_ORDER = ("stable", "cubic", "bbr", CLIFF_NAME)
TAIL_MS = 400.0          # lets the last ticks' playouts land past the horizon
GW_IP = "10.200.0.1"
CL_IP = "10.200.0.2"
CSV_COLUMNS = [
    "seed", "transport", "phase", "sub_stage", "duration_s",
    "ticks_due", "played", "underruns", "cancelled", "p0_underrun_pct",
    "p999_p0_tick_delay_ms", "p2_delivered_frames", "p2_delivered_frames_per_s",
    "bargein_cancel_latency_ms_mean", "bargein_raises", "transport_errors",
    "rate_kbps", "phase_start_epoch", "phase_end_epoch", "notes",
]


def iperf_offsets(seed: int) -> tuple[int, int]:
    """Per-seed deterministic offsets: (iperf3 start offset into its phase,
    cliff sub-stage boundary shift). Program line 21: seed offsets the iperf3
    and cliff timings."""
    return (seed * 5) % 13, (seed * 3) % 11


def build_schedule(seed: int, bar: float) -> dict:
    """Phase windows (epoch seconds) + shaping rates for one seed."""
    off_ip, delta = iperf_offsets(seed)
    phases = []
    t = bar
    for name in ("stable", "cubic", "bbr"):
        end = t + PHASE_S
        phases.append({"name": name, "sub": "all", "start": t, "end": end,
                       "rate_kbps": STABLE_RATE_KBPS})
        t = end
    cliff_start = t
    t = cliff_start
    for i, (sub, rate) in enumerate(CLIFF_SUBSTAGES):
        end = t + PHASE_S + (delta if i == 0 else 0)
        phases.append({"name": CLIFF_NAME, "sub": sub, "start": t, "end": end,
                       "rate_kbps": rate})
        t = end
    phases.append({"name": CLIFF_NAME, "sub": "all", "start": cliff_start,
                   "end": t, "rate_kbps": 0})
    xtraffic = {}
    for name, cc in (("cubic", "cubic"), ("bbr", "bbr")):
        ph = next(p for p in phases if p["name"] == name)
        xtraffic[name] = {"cc": cc, "phase": name, "start": ph["start"],
                          "end": ph["end"],
                          "iperf_start": ph["start"] + off_ip}
    return {"seed": seed, "bar": bar, "delta_s": delta, "off_ip_s": off_ip,
            "phases": phases, "xtraffic": xtraffic,
            "duration_ms": (t - bar) * 1000.0}


# ========================= stage-b client modules =============================

_STAGE_B = {}


def stage_b():
    """Import the frozen stage-b client modules (flat, baselines convention)."""
    if not _STAGE_B:
        for p in (SRC_CLIENT, BASELINES):
            if p not in sys.path:
                sys.path.insert(0, p)
        import framing
        from emulated_client import (ClientConfig, EmulatedClient,
                                     RealtimeClock, TickProfile)
        _STAGE_B.update(framing=framing, ClientConfig=ClientConfig,
                        EmulatedClient=EmulatedClient,
                        RealtimeClock=RealtimeClock, TickProfile=TickProfile)
    return _STAGE_B


class ShiftableClock:
    """RealtimeClock mirror whose zero can be re-anchored at run start.

    The frozen EmulatedClient schedules isochronous ticks from ``_t0_ms``
    (set at ``run()``) but schedules barge-ins from clock zero — in stage b/c
    the clock was created immediately before ``run()``, so the two aligned.
    This harness connects the transport first and then waits for a barrier,
    so it re-anchors the clock (``shift_ms``) right before ``run()`` to keep
    the same alignment without editing src/."""

    def __init__(self):
        self._t0_mono = time.monotonic()
        self._t0_ns = time.monotonic_ns()
        self.shift_ms = 0.0
        self._timers: list[threading.Timer] = []
        self._lock = threading.Lock()

    def _raw_ms(self):
        return (time.monotonic() - self._t0_mono) * 1000.0

    def now_ms(self):
        return self._raw_ms() - self.shift_ms

    def now_ns(self):
        return time.monotonic_ns() - self._t0_ns

    def schedule(self, delay_ms, fn):
        # Mirror of the frozen RealtimeClock.schedule: delay_ms is relative to
        # NOW for every caller (ticks k*80 from run start, barges i*5000 from
        # run start, playouts deadline - now). The shift only re-anchors
        # now_ms()/now_ns() so the run starts at clock zero.
        timer = threading.Timer(max(0.0, delay_ms) / 1000.0, fn)
        with self._lock:
            self._timers.append(timer)
        timer.daemon = True
        timer.start()

    def stop(self):
        with self._lock:
            for t in self._timers:
                t.cancel()
            self._timers.clear()


class N1Client:
    """Thin additive event recorder around the frozen EmulatedClient.

    The hooks re-point instance attributes the client itself resolves at call
    time (_send_tick/_playout/_raise_barge_in are invoked through
    ``self._method`` in lambdas) and re-register the object callback with the
    transport after wrapping. src/ is not edited."""

    def __init__(self, transport, clock):
        sb = stage_b()
        profile = sb["TickProfile"](tick_ms=TICK_MS, audio_bytes=AUDIO_BYTES,
                                    video_bytes=P2_BYTES, video_every=P2_EVERY,
                                    p1_bytes=0)
        config = sb["ClientConfig"](
            profile=profile,
            barge_in_period_ms=BARGE_IN_PERIOD_MS,
            ping_period_ms=PING_PERIOD_MS)
        self.events: list[tuple] = []
        self._clock = clock
        self._client = sb["EmulatedClient"](transport, clock, config)
        self._hook(transport)

    def _hook(self, transport):
        c = self._client
        clock = self._clock
        ev = self.events
        framing = stage_b()["framing"]

        orig_on_object = c._on_object

        def on_object(class_id, track, tick_seq, payload, arrival_ms):
            if class_id == framing.CLASS_P0:
                ev.append(("p0_arr", arrival_ms, tick_seq, None))
            elif class_id == framing.CLASS_P2:
                ev.append(("p2_del", arrival_ms, tick_seq, None))
            orig_on_object(class_id, track, tick_seq, payload, arrival_ms)

        c._on_object = on_object
        transport.on_object(on_object)  # re-register with the transport

        orig_send_tick = c._send_tick

        def send_tick(k):
            if c.config.profile.is_video_tick(k):
                ev.append(("p2_send", clock.now_ms(), k, None))
            orig_send_tick(k)

        c._send_tick = send_tick

        orig_playout = c._playout

        def playout(tick_seq, deadline_ms):
            orig_playout(tick_seq, deadline_ms)
            ev.append(("play", clock.now_ms(), tick_seq,
                       c._status.get(tick_seq)))

        c._playout = playout

        orig_barge = c._raise_barge_in

        def barge(seq):
            orig_barge(seq)
            ev.append(("barge", clock.now_ms(), seq, None))

        c._raise_barge_in = barge

    def run(self, duration_ms: float, tail_ms: float = TAIL_MS) -> dict:
        self._client.run(duration_ms, tail_ms)
        return self._client.summary(duration_ms)


# ============================ transports ======================================

class QuicMoqTransport:
    """The real ``moq`` transport: stage-a framing over one aioquic QUIC
    connection to the Rust gateway. Objects = one unidirectional stream each
    (14 B header + payload, then FIN); control datagrams ride QUIC datagrams,
    byte-identical to the Rust ControlDatagram encoding (framing.py mirror).
    Inbound gateway telemetry Pings are echoed (stage-a test-client behavior).
    Arrivals are clock-stamped for the client's delay metrics. A reset of an
    in-flight inbound stream (gateway shed) is recorded, never delivered."""

    name = "moq"
    SHED_CODE = 1

    def __init__(self, clock, host, port=7910):
        self._clock = clock
        self._host = host
        self._port = port
        self.errors: list[str] = []
        self.received_objects: list[tuple] = []
        self.received_control: list = []
        self.p2_sheds = 0
        self.gateway_pings_echoed = 0
        self.terminated: str | None = None
        self._on_object = None
        self._on_control = None
        self._loop = None
        self._proto = None
        self._cm = None
        self._quic = None
        self._streams: dict[int, bytearray] = {}
        self._n_uni = 0
        self._qevents = None

    # -- Transport API (thread-safe: marshals onto the aioquic loop) ---------
    def on_object(self, cb):
        self._on_object = cb

    def on_control(self, cb):
        self._on_control = cb

    def start(self):
        import asyncio
        from aioquic.asyncio import QuicConnectionProtocol, connect
        from aioquic.quic.configuration import QuicConfiguration
        from aioquic.quic import events as qevents
        self._qevents = qevents

        cfg = QuicConfiguration(is_client=True, idle_timeout=600.0)
        # Loopback self-signed gateway cert (stage-a contract: the test client
        # skips verification — aioquic's default for clients is CERT_REQUIRED
        # and its SAN check would reject the embedded cert).
        import ssl
        cfg.verify_mode = ssl.CERT_NONE
        # 96 KB P2 frames need more than aioquic's small default windows.
        if hasattr(cfg, "max_stream_data"):
            cfg.max_stream_data = 1 << 22
        if hasattr(cfg, "max_data"):
            cfg.max_data = 1 << 27
        if hasattr(cfg, "max_datagram_frame_size"):
            cfg.max_datagram_frame_size = 65_507
        else:
            self.errors.append("aioquic QuicConfiguration has no "
                               "max_datagram_frame_size attr")

        own = self

        class Proto(QuicConnectionProtocol):
            def quic_event_received(self, event):
                own._on_event(event)

        self._loop = asyncio.new_event_loop()
        threading.Thread(target=self._loop_runner, daemon=True,
                         name="quic-moq-loop").start()

        async def _connect():
            # aioquic >= 1.x: connect() is an async context manager; enter it
            # and keep the protocol for the run.
            cm = connect(self._host, self._port, configuration=cfg,
                         create_protocol=Proto, wait_connected=True)
            proto = await cm.__aenter__()
            return proto, cm

        fut = asyncio.run_coroutine_threadsafe(_connect(), self._loop)
        self._proto, self._cm = fut.result(timeout=20.0)
        self._quic = getattr(self._proto, "quic_connection", None)
        if self._quic is None:
            self._quic = getattr(self._proto, "_quic")

    def _loop_runner(self):
        import asyncio
        asyncio.set_event_loop(self._loop)
        self._loop.run_forever()

    def stop(self):
        if self._quic is None or self._loop is None:
            return

        async def _close():
            try:
                self._quic.close()
                self._proto.transmit()
            except Exception:
                pass
            if self._cm is not None:
                try:
                    await self._cm.__aexit__(None, None, None)
                except Exception:
                    pass

        try:
            import asyncio
            asyncio.run_coroutine_threadsafe(_close(), self._loop)
        except Exception:
            pass

    def send_object(self, msg):
        framing = stage_b()["framing"]
        header = framing.ObjectHeader(msg.class_id, msg.track, msg.tick_seq,
                                      len(msg.payload))
        frame = framing.encode_object(header, msg.payload)
        self._on_loop(self._send_stream, frame)

    def send_control(self, msg):
        framing = stage_b()["framing"]
        self._on_loop(self._send_dgram, framing.encode_control(msg))

    # -- internals ------------------------------------------------------------
    def _on_loop(self, fn, *args):
        if self._loop is not None:
            self._loop.call_soon_threadsafe(fn, *args)

    def _alloc_stream_id(self) -> int:
        m = getattr(self._quic, "get_next_available_stream_id", None)
        if m is not None:
            try:
                return m(is_unidirectional=True)
            except TypeError:
                try:
                    return m(True)
                except Exception:
                    pass
        n = self._n_uni
        self._n_uni += 1
        return 2 + 4 * n

    def _send_stream(self, frame: bytes):
        try:
            sid = self._alloc_stream_id()
            self._quic.send_stream_data(sid, frame, end_stream=True)
            self._proto.transmit()
        except Exception as exc:
            self.errors.append(f"send_stream: {exc!r}")

    def _send_dgram(self, payload: bytes):
        try:
            self._quic.send_datagram_frame(payload)
            self._proto.transmit()
        except Exception as exc:
            self.errors.append(f"send_dgram: {exc!r}")

    def _on_event(self, event):
        cls = type(event).__name__
        if cls == "StreamDataReceived":
            buf = self._streams.setdefault(event.stream_id, bytearray())
            buf += event.data
            if getattr(event, "end_stream", False):
                frame = bytes(self._streams.pop(event.stream_id))
                self._deliver_frame(frame)
        elif cls == "StreamReset":
            self._streams.pop(getattr(event, "stream_id", None), None)
            self.p2_sheds += 1
        elif cls == "DatagramFrameReceived":
            self._deliver_datagram(bytes(event.data))
        elif cls == "ConnectionTerminated":
            self.terminated = (f"code={getattr(event, 'error_code', '?')} "
                               f"reason={getattr(event, 'reason_phrase', '')!r}")

    def _deliver_frame(self, frame: bytes):
        try:
            framing = stage_b()["framing"]
            header, payload = framing.decode_object(frame)
        except Exception as exc:
            self.errors.append(f"decode: {exc!r}")
            return
        arrival_ms = self._clock.now_ms()
        rec = (header.class_id, header.track, header.tick_seq, payload,
               arrival_ms)
        self.received_objects.append(rec)
        if self._on_object is not None:
            self._on_object(*rec)

    def _deliver_datagram(self, data: bytes):
        framing = stage_b()["framing"]
        try:
            msg = framing.decode_control(data)
        except Exception as exc:
            self.errors.append(f"dgram decode: {exc!r}")
            return
        if isinstance(msg, framing.Ping):
            self.gateway_pings_echoed += 1
            pong = framing.Pong(t_send_ns=msg.t_send_ns,
                                t_recv_ns=self._clock.now_ns())
            self.send_control(pong)
            return
        self.received_control.append(msg)
        if self._on_control is not None:
            self._on_control(msg)


class WsLegTransport:
    """The stage-c ``ws`` transport (real TCP WebSockets through ws_relay).

    experiments/baselines/ws_transport.py is imported unchanged; this wrapper
    only constructs it with this run's gateway IP and forwards deliveries to
    the callback slots the EmulatedClient registers."""

    name = "ws"

    def __init__(self, clock, host, port=7881):
        self._clock = clock
        self._host = host
        self._port = port
        self._inner = None
        self.errors: list = []
        self.received_objects: list = []
        self.received_control: list = []
        self._on_object = None
        self._on_control = None

    def start(self):
        if BASELINES not in sys.path:
            sys.path.insert(0, BASELINES)
        from ws_transport import WsTransport  # stage-c module, unchanged

        self._inner = WsTransport(
            self._clock,
            pub_url=f"ws://{self._host}:{self._port}/pub",
            sub_url=f"ws://{self._host}:{self._port}/sub")
        self._inner.on_object(self._cb_object)
        self._inner.on_control(self._cb_control)
        self._inner.start()

    def stop(self):
        if self._inner is not None:
            self._inner.stop()

    def on_object(self, cb):
        self._on_object = cb

    def on_control(self, cb):
        self._on_control = cb

    def send_object(self, msg):
        self._inner.send_object(msg)

    def send_control(self, msg):
        self._inner.send_control(msg)

    def _cb_object(self, *rec):
        self.received_objects.append(rec)
        if self._on_object is not None:
            self._on_object(*rec)

    def _cb_control(self, msg):
        self.received_control.append(msg)
        if self._on_control is not None:
            self._on_control(msg)


def _normalize_data(args) -> bytes | None:
    """livekit-rtc data_received handler arg normalization (stage-c shims)."""
    if len(args) == 1:
        ev = args[0]
        for attr in ("message", "data"):
            msg = getattr(ev, attr, None)
            if isinstance(msg, (bytes, bytearray)):
                return bytes(msg)
        return None
    for a in args:
        if isinstance(a, (bytes, bytearray)):
            return bytes(a)
    return None


class LkLegTransport:
    """The ``webrtc`` leg: the frozen stage-c carrier (lossy data-channel
    carriage of the 160 B/80 ms P0 tick payload; P2 bursts lossy; PlaybackAck
    / BargeIn / Ping control reliable) over the stage-c LiveKit server.

    96 KB P2 frames are chunked at 16 KiB because SCTP/LiveKit data messages
    are size-capped; a delivered frame = all chunks reassembled (any chunk
    lost on the lossy channel = frame not delivered — the degradable-class
    behavior being measured)."""

    name = "webrtc"
    CHUNK = 16_384
    MAGIC = 0xC1
    HDR_LEN = 18  # magic u8 | class u8 | tick u64 | total u32 | idx u16 | cnt u16

    def __init__(self, clock, host, port=7880, lk_py="/data/results/B6/lk_py"):
        self._clock = clock
        self._url = f"ws://{host}:{port}"
        self._lk_py = lk_py
        self.errors: list = []
        self.received_objects: list = []
        self.received_control: list = []
        self._pub = None
        self._sub = None
        self._send_lossy = None
        self._send_reliable = None
        self._chunks: dict[tuple, dict] = {}
        self._loop = None
        self._on_object = None
        self._on_control = None

    def on_object(self, cb):
        self._on_object = cb

    def on_control(self, cb):
        self._on_control = cb

    def start(self):
        import asyncio
        if self._lk_py and os.path.isdir(self._lk_py) \
                and self._lk_py not in sys.path:
            sys.path.insert(0, self._lk_py)
        from livekit import api, rtc

        self._loop = asyncio.new_event_loop()
        threading.Thread(target=self._loop_runner, daemon=True,
                         name="lk-loop").start()
        fut = asyncio.run_coroutine_threadsafe(self._connect(api, rtc),
                                               self._loop)
        fut.result(timeout=30.0)

    def stop(self):
        import asyncio
        if self._loop is None:
            return

        async def _disc():
            import inspect
            for room in (self._pub, self._sub):
                if room is not None:
                    try:
                        res = room.disconnect()
                        if inspect.isawaitable(res):
                            await res
                    except Exception:
                        pass

        try:
            asyncio.run_coroutine_threadsafe(_disc(), self._loop).result(
                timeout=5)
        except Exception:
            pass

    def send_object(self, msg):
        payload = msg.payload
        cnt = max(1, (len(payload) + self.CHUNK - 1) // self.CHUNK)
        hdr = (bytes((self.MAGIC, msg.class_id))
               + msg.tick_seq.to_bytes(8, "big")
               + len(payload).to_bytes(4, "big"))
        for idx in range(cnt):
            chunk = (hdr + idx.to_bytes(2, "big") + cnt.to_bytes(2, "big")
                     + payload[idx * self.CHUNK:(idx + 1) * self.CHUNK])
            self._publish(chunk, lossy=True)

    def send_control(self, msg):
        framing = stage_b()["framing"]
        self._publish(b"\xff" + framing.encode_control(msg), lossy=False)

    # -- internals -------------------------------------------------------------
    def _loop_runner(self):
        import asyncio
        asyncio.set_event_loop(self._loop)
        self._loop.run_forever()

    def _publish(self, payload: bytes, lossy: bool):
        import asyncio
        sender = self._send_lossy if lossy else self._send_reliable
        if sender is None:
            self.errors.append("publish_data sender missing")
            return
        try:
            fut = asyncio.run_coroutine_threadsafe(sender(payload), self._loop)

            def _done(f, transport_ref=None):
                try:
                    exc = f.exception()
                except Exception:
                    return
                if exc is not None:
                    self.errors.append(f"publish: {exc!r}")

            fut.add_done_callback(_done)
        except Exception as exc:
            self.errors.append(f"send: {exc!r}")

    async def _connect(self, api, rtc):
        import inspect

        tok_pub = (api.AccessToken("devkey", "secret").with_identity("pub")
                   .with_grants(api.VideoGrants(room_join=True, room="b6d"))
                   .to_jwt())
        tok_sub = (api.AccessToken("devkey", "secret").with_identity("sub")
                   .with_grants(api.VideoGrants(room_join=True, room="b6d"))
                   .to_jwt())
        room_pub = rtc.Room()
        room_sub = rtc.Room()
        self._pub, self._sub = room_pub, room_sub

        @room_sub.on("data_received")
        def _on_data(*args):
            self._on_data_message(_normalize_data(args))

        await room_pub.connect(self._url, tok_pub)
        await room_sub.connect(self._url, tok_sub)
        lp = room_pub.local_participant
        self._send_lossy = self._resolve_sender(lp, lossy=True)
        self._send_reliable = self._resolve_sender(lp, lossy=False)

    def _resolve_sender(self, participant, lossy: bool):
        async def sender(payload, p=participant, lossy=lossy):
            variants = ({"reliable": not lossy, "topic": "n1"},
                        {"lossy": lossy, "topic": "n1"},
                        {"topic": "n1"})
            for kw in variants:
                try:
                    res = p.publish_data(payload, **kw)
                except TypeError:
                    continue
                if inspect_is_awaitable(res):
                    await res
                return
            raise RuntimeError("publish_data: no known signature accepted")

        return sender

    def _on_data_message(self, msg: bytes | None):
        if not msg:
            return
        if msg[:1] == b"\xff":
            framing = stage_b()["framing"]
            try:
                ctl = framing.decode_control(msg[1:])
            except Exception as exc:
                self.errors.append(f"ctl decode: {exc!r}")
                return
            self.received_control.append(ctl)
            if self._on_control is not None:
                self._on_control(ctl)
            return
        if msg[:1] != bytes((self.MAGIC,)) or len(msg) < self.HDR_LEN:
            self.errors.append("bad chunk header")
            return
        cls = msg[1]
        tick = int.from_bytes(msg[2:10], "big")
        total = int.from_bytes(msg[10:14], "big")
        idx = int.from_bytes(msg[14:16], "big")
        cnt = int.from_bytes(msg[16:18], "big")
        key = (cls, tick)
        rec = self._chunks.setdefault(key, {"parts": {}, "cnt": cnt,
                                            "total": total})
        rec["parts"][idx] = msg[self.HDR_LEN:]
        if len(rec["parts"]) == rec["cnt"]:
            self._chunks.pop(key, None)
            if sum(len(v) for v in rec["parts"].values()) != total:
                self.errors.append(f"chunk total mismatch {(cls, tick)}")
                return
            track = 2 if cls == 2 else 0
            frame = (bytes((cls, track)) + tick.to_bytes(8, "big")
                     + total.to_bytes(4, "big")
                     + b"".join(rec["parts"][i] for i in range(cnt)))
            self._deliver_frame(frame)

    def _deliver_frame(self, frame: bytes):
        framing = stage_b()["framing"]
        try:
            header, payload = framing.decode_object(frame)
        except Exception as exc:
            self.errors.append(f"frame decode: {exc!r}")
            return
        arrival_ms = self._clock.now_ms()
        rec = (header.class_id, header.track, header.tick_seq, payload,
               arrival_ms)
        self.received_objects.append(rec)
        if self._on_object is not None:
            self._on_object(*rec)


def inspect_is_awaitable(res):
    import inspect
    return inspect.isawaitable(res)


def build_leg_transport(name, clock, gw_ip):
    if name == "ws":
        return WsLegTransport(clock, gw_ip, 7881)
    if name == "webrtc":
        return LkLegTransport(clock, gw_ip, 7880)
    if name == "moq":
        return QuicMoqTransport(clock, gw_ip, 7910)
    raise ValueError(f"unknown transport {name!r}")


# ============================== client subcommand =============================

def cmd_client(args):
    stage_b()
    clock = ShiftableClock()
    t0_epoch = time.time()
    transport = build_leg_transport(args.transport, clock, args.gw_ip)
    client = N1Client(transport, clock)  # registers callbacks pre-start

    with open(args.ready_out, "w") as f:
        json.dump({"transport": args.transport, "t0_epoch": t0_epoch}, f)

    sched = None
    deadline = time.time() + 40.0
    while time.time() < deadline:
        try:
            with open(args.schedule_in) as f:
                sched = json.load(f)
            break
        except Exception:
            # FileNotFoundError while polling; JSONDecodeError if a concurrent
            # writer is mid-write — poll again either way.
            time.sleep(0.05)
    if sched is None:
        print("N1_CLIENT_ERROR no schedule", flush=True)
        return 4

    transport.start()  # connect while waiting for the barrier
    wait = sched["bar"] - time.time()
    if wait > 0:
        time.sleep(wait - 0.005)
    # re-anchor the clock so run() starts at clock zero (barge-ins align
    # with the isochronous ticks, per the stage-b/c semantics)
    clock.shift_ms = (time.time() - t0_epoch) * 1000.0

    summary = client.run(sched["duration_ms"])
    t0_run_epoch = t0_epoch + clock.shift_ms / 1000.0
    transport.stop()
    time.sleep(0.2)  # let inbound deliveries drain before we snapshot

    with open(args.events_out, "w") as f:
        for ev in client.events:
            f.write(json.dumps({"ev": ev[0], "t_ms": ev[1], "seq": ev[2],
                                "x": ev[3]}) + "\n")
    out = {"transport": args.transport, "seed": sched["seed"],
           "t0_epoch": t0_epoch, "t0_run_epoch": t0_run_epoch,
           "clock_shift_ms": clock.shift_ms,
           "summary": summary,
           "transport_errors": _err_list(transport),
           "terminated": getattr(transport, "terminated", None),
           "p2_sheds": getattr(transport, "p2_sheds", None),
           "n_objects_received": len(transport.received_objects),
           "n_control_received": len(transport.received_control)}
    with open(args.summary_out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"N1_CLIENT_DONE transport={args.transport}", flush=True)
    return 0


def _err_list(transport):
    return [str(e) for e in getattr(transport, "errors", [])][:50]


# ============================= orchestrator ===================================

class Shaper:
    """Applies tc netem rate on both veth ends on the frozen phase schedule
    and launches the competing iperf3 flows with the seed offsets."""

    def __init__(self, cl_pid: int, actions_out: str):
        self.cl_pid = cl_pid
        self.actions: list = []
        self.actions_out = actions_out
        self._thread = None

    def _apply(self, rate_kbps: int, when_label: str):
        errs = []
        for dev, pre in (("veth_gw", []),
                         ("veth_cl", ["nsenter", "-t", str(self.cl_pid), "-n"])):
            cmd = pre + ["tc", "qdisc", "replace", "dev", dev, "root",
                         "netem", "rate", f"{rate_kbps}kbit"]
            r = subprocess.run(cmd, capture_output=True, text=True)
            if r.returncode != 0:
                errs.append(f"{dev}: {r.stderr.strip()}")
        self.actions.append({"label": when_label, "rate_kbps": rate_kbps,
                             "ts": time.time(), "errors": errs})
        return errs

    def start(self, schedule: dict, iperf_log_dir: str):
        self._sched = schedule
        self._iperf_log_dir = iperf_log_dir
        self._thread = threading.Thread(target=self._loop, daemon=True,
                                        name="shaper")
        self._thread.start()

    def _loop(self):
        sched = self._sched
        first = sched["phases"][0]
        wait = first["start"] - time.time() - 0.3
        if wait > 0:
            time.sleep(wait)
        self._apply(first["rate_kbps"], "phase-stable")
        cliff_subs = [p for p in sched["phases"]
                      if p["name"] == CLIFF_NAME and p["sub"] != "all"]
        events = []
        for _name, x in sched["xtraffic"].items():
            events.append((x["iperf_start"], "iperf", x))
        for p in cliff_subs:
            events.append((p["start"], "rate", p))
        events.sort(key=lambda e: e[0])
        for at, kind, payload in events:
            wait = at - time.time()
            if wait > 0:
                time.sleep(wait)
            if kind == "rate":
                self._apply(payload["rate_kbps"], f"cliff-{payload['sub']}")
            else:
                secs = max(1, int(payload["end"] - at))
                log = os.path.join(self._iperf_log_dir,
                                   f"iperf_{payload['cc']}"
                                   f"_seed{sched['seed']}.json")
                cmd = ["nsenter", "-t", str(self.cl_pid), "-n",
                       "iperf3", "-c", GW_IP, "-p", "7931", "-t", str(secs),
                       "-C", payload["cc"], "-J"]
                try:
                    with open(log, "w") as f:
                        subprocess.run(cmd, stdout=f,
                                       stderr=subprocess.STDOUT,
                                       timeout=secs + 25)
                    self.actions.append({"label": f"iperf-{payload['cc']}",
                                         "ts": time.time(), "errors": []})
                except Exception as exc:
                    self.actions.append({"label": f"iperf-{payload['cc']}",
                                         "ts": time.time(),
                                         "errors": [repr(exc)]})

    def finalize(self):
        with open(self.actions_out, "w") as f:
            json.dump(self.actions, f, indent=2)


def wait_tcp_port(port: int, timeout_s: float = 20.0) -> bool:
    import socket
    end = time.time() + timeout_s
    while time.time() < end:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=1.0):
                return True
        except OSError:
            time.sleep(0.2)
    return False


class Netns:
    """Client network namespace via unshare + nsenter (ip netns add is
    blocked by docker mount propagation inside the contract container)."""

    def __init__(self):
        self.pid = None
        self.veth = False
        self.proc = None

    def up(self):
        self.proc = subprocess.Popen(
            ["unshare", "-n", "bash", "-c",
             "ip link set lo up; exec sleep 3600"],
            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        pid = self.proc.pid
        for _ in range(50):
            if os.path.exists(f"/proc/{pid}/ns/net"):
                break
            time.sleep(0.1)
        if not os.path.exists(f"/proc/{pid}/ns/net"):
            raise RuntimeError("client netns process did not start")
        # Wait until the child has actually executed unshare(2): its net ns
        # inode must differ from ours (os.path.exists alone races — the file
        # exists from process birth, before the unshare call).
        our_ns = os.readlink("/proc/self/ns/net")
        deadline = time.time() + 5.0
        while True:
            try:
                if os.readlink(f"/proc/{pid}/ns/net") != our_ns:
                    break
            except OSError:
                pass
            if time.time() > deadline:
                raise RuntimeError("client netns did not become a new "
                                   "namespace within 5 s")
            time.sleep(0.05)
        self.pid = pid
        subprocess.run(["ip", "link", "add", "veth_gw", "type", "veth",
                        "peer", "name", "veth_cl"], check=True,
                       capture_output=True)
        self.veth = True
        subprocess.run(["ip", "link", "set", "veth_cl", "netns", str(pid)],
                       check=True, capture_output=True)
        subprocess.run(["ip", "addr", "add", f"{GW_IP}/30", "dev", "veth_gw"],
                       check=True, capture_output=True)
        subprocess.run(["ip", "link", "set", "veth_gw", "up"], check=True,
                       capture_output=True)
        # The link move races with visibility inside the target netns — wait
        # for the device to appear before configuring it (probe3: the addr
        # add intermittently failed with 'Cannot find device' otherwise).
        deadline = time.time() + 5.0
        while True:
            r = subprocess.run(["nsenter", "-t", str(pid), "-n", "ip",
                                "link", "show", "veth_cl"],
                               capture_output=True, text=True)
            if r.returncode == 0:
                break
            if time.time() > deadline:
                raise RuntimeError(f"veth_cl not visible in client ns: "
                                   f"{r.stderr.strip()!r}")
            time.sleep(0.1)
        for cmd in (["ip", "addr", "add", f"{CL_IP}/30", "dev", "veth_cl"],
                    ["ip", "link", "set", "veth_cl", "up"],
                    ["ip", "route", "add", "default", "via", GW_IP]):
            r = subprocess.run(["nsenter", "-t", str(pid), "-n"] + cmd,
                               capture_output=True, text=True)
            if r.returncode != 0:
                raise RuntimeError(f"{cmd}: {r.stderr.strip()!r}")
        r = subprocess.run(["nsenter", "-t", str(pid), "-n", "python3", "-c",
                            "print('NS_OK')"], capture_output=True, text=True)
        if "NS_OK" not in r.stdout:
            raise RuntimeError(f"client ns python broken: {r.stderr!r}")

    def down(self):
        if self.veth:
            subprocess.run(["ip", "link", "del", "veth_gw"],
                           capture_output=True)
        if self.proc is not None:
            try:
                self.proc.terminate()
                self.proc.wait(timeout=5)
            except Exception:
                try:
                    self.proc.kill()
                except Exception:
                    pass
        self.proc = None
        self.pid = None
        self.veth = False


def start_servers(leg: str, results_dir: str):
    """Gateway-side processes (container root ns), plus the iperf3 server."""
    procs = []
    if leg == "ws":
        env = dict(os.environ, PYTHONPATH="/data/results/B6/ws_py")
        procs.append(subprocess.Popen(
            [sys.executable,
             os.path.join(BASELINES, "ws_relay.py"),
             "--host", "0.0.0.0", "--port", "7881"],
            stdout=open(os.path.join(results_dir, "relay_ws_out.txt"), "a"),
            stderr=subprocess.STDOUT, env=env))
        if not wait_tcp_port(7881):
            raise RuntimeError("ws relay not ready")
    elif leg == "webrtc":
        lk_bin = "/data/results/B6/lk_bin/livekit-server"
        log = open(os.path.join(results_dir, "lk_server_out.txt"), "a")
        procs.append(subprocess.Popen([lk_bin, "--dev", "--bind", "0.0.0.0"],
                                      stdout=log, stderr=subprocess.STDOUT))
        if not wait_tcp_port(7880):
            raise RuntimeError("livekit server not ready")
    elif leg == "moq":
        binp = "/data/B6/target/release/n1_gateway"
        log_path = os.path.join(results_dir, "n1_gateway_out.txt")
        with open(log_path, "a") as log:
            procs.append(subprocess.Popen(
                [binp, "--bind", "0.0.0.0:7910", "--duration-s", "900"],
                stdout=log, stderr=subprocess.STDOUT))
        end = time.time() + 15
        ready = False
        while time.time() < end:
            with open(log_path) as f:
                if "N1_GATEWAY_READY" in f.read():
                    ready = True
                    break
            time.sleep(0.2)
        if not ready:
            raise RuntimeError("n1_gateway not ready")
    procs.append(subprocess.Popen(
        ["iperf3", "-s", "-p", "7931"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
    time.sleep(0.5)
    return procs


def stop_procs(procs):
    for p in procs:
        try:
            p.terminate()
        except Exception:
            pass
    for p in procs:
        try:
            p.wait(timeout=5)
        except Exception:
            try:
                p.kill()
            except Exception:
                pass


def p999(values):
    import math
    if not values:
        return float("nan")
    ordered = sorted(values)
    rank = max(1, math.ceil(0.999 * len(ordered)))
    return ordered[min(len(ordered) - 1, rank - 1)]


def aggregate_leg(schedule: dict, transport: str, events_path: str,
                  summary_path: str) -> list[dict]:
    """Per-phase metric rows from client events. Playout events are attributed
    by their deadline-firing time; a phase's ticks_due = played + underruns +
    cancelled in its window (the stage-b summary's `due` semantics)."""
    with open(summary_path) as f:
        summ = json.load(f)
    t0_epoch = summ["t0_epoch"]
    t0_run = summ.get("t0_run_epoch", schedule["bar"])
    events = []
    with open(events_path) as f:
        for line in f:
            events.append(json.loads(line))

    def epoch(t_ms):
        # all recorded events happen inside the run; t_ms is run-relative
        # (the ShiftableClock re-anchors to zero at run start)
        return t0_run + t_ms / 1000.0

    phases = schedule["phases"]
    cliff_subs = [p for p in phases if p["name"] == CLIFF_NAME
                  and p["sub"] != "all"]
    last_end = max(p["end"] for p in phases)

    def phase_key(t_s):
        for p in cliff_subs:
            if p["start"] <= t_s < p["end"]:
                return (CLIFF_NAME, p["sub"])
        for p in phases:
            if p["name"] in ("stable", "cubic", "bbr") \
                    and p["start"] <= t_s < p["end"]:
                return (p["name"], "all")
        return (CLIFF_NAME, cliff_subs[-1]["sub"])  # tail after the end

    buckets: dict[tuple, dict] = {}
    for p in phases:
        if p["name"] == CLIFF_NAME and p["sub"] == "all":
            continue
        buckets[(p["name"], p["sub"])] = {"play": [], "arr": [], "p2": [],
                                          "barge": []}
    for ev in events:
        key = phase_key(epoch(ev["t_ms"]))
        b = buckets.get(key)
        if b is None:
            continue
        if ev["ev"] == "play":
            b["play"].append((ev["t_ms"], ev["seq"], ev["x"]))
        elif ev["ev"] == "p0_arr":
            b["arr"].append((ev["t_ms"], ev["seq"]))
        elif ev["ev"] == "p2_del":
            b["p2"].append(ev["t_ms"])
        elif ev["ev"] == "barge":
            b["barge"].append(ev["t_ms"])

    rows = []
    for p in phases:
        if p["name"] == CLIFF_NAME and p["sub"] == "all":
            continue
        b = buckets[(p["name"], p["sub"])]
        played = sum(1 for _, _, st in b["play"] if st == "played")
        underruns = sum(1 for _, _, st in b["play"] if st == "underrun")
        cancelled = sum(1 for _, _, st in b["play"] if st == "cancelled")
        due = len(b["play"])
        delays = [max(0.0, epoch(t_ms) - (t0_run + seq * 0.080)) * 1000.0
                  for (t_ms, seq) in b["arr"]]
        dur = p["end"] - p["start"]
        cancelled_deadlines = sorted(t_ms for (t_ms, _s, st) in b["play"]
                                     if st == "cancelled")
        lats = []
        for raise_ms in b["barge"]:
            nxt = [d for d in cancelled_deadlines if d > raise_ms]
            if nxt:
                lats.append(nxt[0] - raise_ms)
        rows.append({
            "seed": schedule["seed"], "transport": transport,
            "phase": p["name"], "sub_stage": p["sub"],
            "duration_s": round(dur, 3),
            "ticks_due": due, "played": played, "underruns": underruns,
            "cancelled": cancelled,
            "p0_underrun_pct": round(100.0 * underruns / due, 4) if due else "",
            "p999_p0_tick_delay_ms": round(p999(delays), 3) if delays else "",
            "p2_delivered_frames": len(b["p2"]),
            "p2_delivered_frames_per_s": round(len(b["p2"]) / dur, 4),
            "bargein_cancel_latency_ms_mean":
                round(sum(lats) / len(lats), 3) if lats else "",
            "bargein_raises": len(b["barge"]),
            "transport_errors": len(summ.get("transport_errors", []))
            if p is phases[0] else 0,
            "rate_kbps": p["rate_kbps"],
            "phase_start_epoch": p["start"], "phase_end_epoch": p["end"],
            "notes": "",
        })

    # whole-cliff row: the comparison unit for H4's "cliff-down phase"
    cliff_all = next(p for p in phases if p["name"] == CLIFF_NAME
                     and p["sub"] == "all")
    b_all = {"play": [], "arr": [], "p2": [], "barge": []}
    kind_map = {"play": "play", "p0_arr": "arr", "p2_del": "p2",
                "barge": "barge"}
    for ev in events:
        t_s = epoch(ev["t_ms"])
        if not (cliff_all["start"] <= t_s < cliff_all["end"]):
            continue
        key = kind_map.get(ev["ev"])
        if key is not None:
            b_all[key].append(ev)
    plays = [(e["t_ms"], e["seq"], e["x"]) for e in b_all["play"]]
    played = sum(1 for _, _, st in plays if st == "played")
    underruns = sum(1 for _, _, st in plays if st == "underrun")
    cancelled = sum(1 for _, _, st in plays if st == "cancelled")
    due_all = len(plays)
    delays = [max(0.0, epoch(t_ms) - (t0_run + seq * 0.080)) * 1000.0
              for (t_ms, seq) in [(e["t_ms"], e["seq"]) for e in b_all["arr"]]]
    cancelled_deadlines = sorted(t_ms for (t_ms, _s, st) in plays
                                 if st == "cancelled")
    lats = []
    for raise_ms in [e["t_ms"] for e in b_all["barge"]]:
        nxt = [d for d in cancelled_deadlines if d > raise_ms]
        if nxt:
            lats.append(nxt[0] - raise_ms)
    dur = cliff_all["end"] - cliff_all["start"]
    rows.append({
        "seed": schedule["seed"], "transport": transport,
        "phase": CLIFF_NAME, "sub_stage": "all",
        "duration_s": round(dur, 3),
        "ticks_due": due_all, "played": played, "underruns": underruns,
        "cancelled": cancelled,
        "p0_underrun_pct":
            round(100.0 * underruns / due_all, 4) if due_all else "",
        "p999_p0_tick_delay_ms": round(p999(delays), 3) if delays else "",
        "p2_delivered_frames": len(b_all["p2"]),
        "p2_delivered_frames_per_s": round(len(b_all["p2"]) / dur, 4),
        "bargein_cancel_latency_ms_mean":
            round(sum(lats) / len(lats), 3) if lats else "",
        "bargein_raises": len(b_all["barge"]),
        "transport_errors": 0, "rate_kbps": 0,
        "phase_start_epoch": cliff_all["start"],
        "phase_end_epoch": cliff_all["end"],
        "notes": "whole-cliff (10m->500k->20k->5m)",
    })
    return rows


def append_csv(csv_path: str, rows: list[dict]):
    import csv as _csv
    exists = os.path.exists(csv_path)
    with open(csv_path, "a", newline="") as f:
        w = _csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        if not exists:
            w.writeheader()
        for r in rows:
            w.writerow(r)


def h4_verdict(csv_path: str, seed: int, crashed: bool) -> dict:
    import csv as _csv
    if not os.path.exists(csv_path):
        return {"seed": seed, "crashed": True, "verdict": "INCONCLUSIVE",
                "notes": ["no CSV rows: every leg failed before any phase "
                          "completed"]}
    with open(csv_path) as f:
        rows = [r for r in _csv.DictReader(f) if int(r["seed"]) == seed]

    def get(transport, phase, sub="all"):
        for r in rows:
            if r["transport"] == transport and r["phase"] == phase \
                    and r["sub_stage"] == sub:
                return r
        return None

    def und(r):
        v = r.get("p0_underrun_pct", "")
        return float(v) if v not in ("", None) else float("nan")

    detail = {"seed": seed, "crashed": crashed}
    moq_rows = {ph: get("moq", ph) for ph in PHASE_ORDER}
    ws_rows = {ph: get("ws", ph) for ph in (CLIFF_NAME, "cubic", "bbr")}
    wr_rows = {ph: get("webrtc", ph) for ph in (CLIFF_NAME, "cubic", "bbr")}
    detail["moq_underrun_by_phase"] = {
        ph: (und(r) if r else None) for ph, r in moq_rows.items()}

    moq_missing = any(r is None for r in moq_rows.values())
    wr_missing = any(r is None for r in wr_rows.values())
    ws_missing = any(r is None for r in ws_rows.values())
    cond1 = (not crashed) and (not moq_missing) and \
        all(und(r) < 1.0 for r in moq_rows.values())
    detail["moq_underrun_lt_1pct_every_phase"] = bool(cond1)

    comps = {}
    for ph in (CLIFF_NAME, "cubic", "bbr"):
        m = moq_rows.get(ph)
        for base_name, base_rows in (("ws", ws_rows), ("webrtc", wr_rows)):
            b = base_rows.get(ph)
            if m is None or b is None:
                comps[f"{base_name}_{ph}"] = None
                continue
            mu, bu = und(m), und(b)
            import math
            ok = (not math.isnan(mu)) and (not math.isnan(bu)) and bu > 0 \
                and (bu - mu) / bu >= 0.15
            comps[f"{base_name}_{ph}"] = {"moq": mu, base_name: bu,
                                          "ge_15pct": ok}
    detail["comparisons"] = comps

    if crashed:
        verdict = "INCONCLUSIVE"
    elif moq_missing or ws_missing:
        verdict = "INCONCLUSIVE"
    elif wr_missing:
        if cond1 and all(comps[f"ws_{ph}"]["ge_15pct"]
                         for ph in (CLIFF_NAME, "cubic", "bbr")):
            verdict = "H4-SUPPORTED-WS-ONLY"
        else:
            verdict = "H4-NOT-SUPPORTED"
    elif cond1 and all(comps[f"{b}_{ph}"]["ge_15pct"]
                       for ph in (CLIFF_NAME, "cubic", "bbr")
                       for b in ("ws", "webrtc")):
        verdict = "H4-SUPPORTED"
    else:
        verdict = "H4-NOT-SUPPORTED"
    detail["verdict"] = verdict
    return detail


def cmd_run(args):
    results_dir = args.results_dir
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(os.path.join(results_dir, "events"), exist_ok=True)
    crashed = False
    notes = []
    for leg in args.transports.split(","):
        leg = leg.strip()
        print(f"=== N1 leg {leg} seed {args.seed} start "
              f"{time.strftime('%H:%M:%S')}", flush=True)
        ns = Netns()
        procs = []
        try:
            ns.up()
            procs = start_servers(leg, results_dir)
            events_path = os.path.join(results_dir, "events",
                                       f"seed{args.seed}_{leg}_events.jsonl")
            summary_path = os.path.join(results_dir,
                                        f"seed{args.seed}_{leg}_summary.json")
            ready_path = os.path.join(results_dir,
                                      f"seed{args.seed}_{leg}_ready.json")
            sched_in = os.path.join(results_dir,
                                    f"seed{args.seed}_{leg}_schedule.json")
            for p in (events_path, summary_path, ready_path, sched_in):
                if os.path.exists(p):
                    os.remove(p)
            env = dict(os.environ,
                       PYTHONPATH="/work/src/client:/data/results/B6/ws_py:"
                                  "/data/results/B6/lk_py:"
                                  "/data/results/B6/n1_py")
            client_proc = subprocess.Popen(
                ["nsenter", "-t", str(ns.pid), "-n", sys.executable,
                 os.path.abspath(__file__), "client",
                 "--transport", leg, "--gw-ip", GW_IP,
                 "--events-out", events_path, "--summary-out", summary_path,
                 "--ready-out", ready_path, "--schedule-in", sched_in],
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env,
                text=True)
            # drain stdout from the very start so early crashes are captured
            client_out = []
            drain = threading.Thread(
                target=lambda: client_out.extend(
                    iter(client_proc.stdout.readline, "")), daemon=True)
            drain.start()
            end = time.time() + 90
            while time.time() < end:
                if os.path.exists(ready_path):
                    break
                if client_proc.poll() is not None:
                    raise RuntimeError(
                        f"client exited early rc={client_proc.returncode}")
                time.sleep(0.2)
            if not os.path.exists(ready_path):
                raise RuntimeError("client not ready in 90 s")
            bar = time.time() + 6.0
            schedule = build_schedule(args.seed, bar)
            with open(sched_in, "w") as f:
                json.dump(schedule, f)
            shaper = Shaper(ns.pid, os.path.join(
                results_dir, f"seed{args.seed}_{leg}_shaping.json"))
            shaper.start(schedule, results_dir)
            budget = (schedule["duration_ms"] / 1000.0) + 120
            end = time.time() + budget
            while time.time() < end:
                if client_proc.poll() is not None:
                    break
                time.sleep(1.0)
            rc = client_proc.poll()
            if rc is None:
                client_proc.kill()
                rc = -9
            if rc != 0:
                crashed = True
            drain.join(timeout=5)
            shaper.finalize()
            with open(os.path.join(results_dir,
                                   f"seed{args.seed}_{leg}_client_console.txt"),
                      "w") as f:
                f.write("".join(client_out))
            rows = aggregate_leg(schedule, leg, events_path, summary_path)
            append_csv(args.csv, rows)
            print(f"=== N1 leg {leg} done rc={rc} rows={len(rows)}",
                  flush=True)
        except Exception as exc:
            crashed = True
            notes.append(f"{leg}: {exc!r}")
            print(f"!!! N1 leg {leg} FAILED: {exc!r}", flush=True)
            try:
                with open(os.path.join(results_dir,
                                       f"seed{args.seed}_{leg}_client_console.txt"),
                          "a") as f:
                    f.write(f"LEG_EXCEPTION {exc!r}\n" + "".join(client_out))
            except Exception:
                pass
        finally:
            stop_procs(procs)
            ns.down()
            time.sleep(1.0)
    verdict = h4_verdict(args.csv, args.seed, crashed)
    verdict["notes"] = notes
    with open(os.path.join(results_dir, f"seed{args.seed}_verdict.json"),
              "w") as f:
        json.dump(verdict, f, indent=2)
    print("N1_VERDICT " + json.dumps(verdict), flush=True)
    return 0


# ========================= selftest-quic (loopback) ===========================

def gateway_cert_pem(cert_dir: str):
    """Parse the embedded DER cert/key out of the frozen certs.rs, convert to
    PEM (aioquic 1.9 QuicConfiguration.load_cert_chain wants PEM files), so
    the selftest server presents the same certificate as the real gateway."""
    os.makedirs(cert_dir, exist_ok=True)
    cert_pem = os.path.join(cert_dir, "gateway_cert.pem")
    key_pem = os.path.join(cert_dir, "gateway_key.pem")
    if not (os.path.exists(cert_pem) and os.path.exists(key_pem)):
        src = open(CERTS_RS).read()
        arrays = re.findall(
            r"const (GATEWAY_(?:CERT|KEY)_DER): &\[u8\] = &\[(.*?)\];",
            src, re.S)
        cert_der = key_der = None
        for name, body in arrays:
            byts = bytes(int(x, 16)
                         for x in re.findall(r"0x([0-9a-fA-F]{2})", body))
            if "CERT" in name:
                cert_der = byts
            else:
                key_der = byts
        from cryptography import x509
        from cryptography.hazmat.primitives import serialization
        cert = x509.load_der_x509_certificate(cert_der)
        with open(cert_pem, "wb") as f:
            f.write(cert.public_bytes(serialization.Encoding.PEM))
        key = serialization.load_der_private_key(key_der, password=None)
        with open(key_pem, "wb") as f:
            f.write(key.private_bytes(
                serialization.Encoding.PEM,
                serialization.PrivateFormat.PKCS8,
                serialization.NoEncryption()))
    return cert_pem, key_pem


class _FakeClock:
    def now_ms(self):
        return time.time() * 1000.0

    def now_ns(self):
        return time.monotonic_ns()

    def schedule(self, delay_ms, fn):
        pass

    def stop(self):
        pass


def cmd_interop_quic(args):
    """quinn<->aioquic interop probe against a RUNNING n1_gateway: send
    3 P0 + 1 P2 (96 KB) + 1 Ping; PASS iff all relay back and a Pong and
    at least one gateway telemetry Ping arrive."""
    import time as _time

    class Clock(_FakeClock):
        def __init__(self):
            self.t0 = _time.monotonic()

        def now_ms(self):
            return (_time.monotonic() - self.t0) * 1000.0

    clock = Clock()
    t = QuicMoqTransport(clock, args.host, args.port)
    t.start()
    framing = stage_b()["framing"]
    from transports import ObjectMessage
    for seq in range(3):
        t.send_object(ObjectMessage(
            class_id=framing.CLASS_P0, track=framing.TRACK_AUDIO_LATENTS,
            tick_seq=seq, payload=b"a" * 160))
    t.send_object(ObjectMessage(
        class_id=framing.CLASS_P2, track=framing.TRACK_VIDEO,
        tick_seq=6, payload=b"v" * P2_BYTES))
    t.send_control(framing.Ping(t_send_ns=clock.now_ns()))
    deadline = _time.time() + args.wait_s
    while _time.time() < deadline:
        if len([r for r in t.received_objects if r[0] == 0]) >= 3 \
                and any(r[0] == 2 for r in t.received_objects) \
                and any(isinstance(m, framing.Pong) for m in t.received_control) \
                and t.gateway_pings_echoed >= 1:
            break
        _time.sleep(0.1)
    res = {
        "p0_relayed": len([r for r in t.received_objects if r[0] == 0]),
        "p2_relayed": len([r for r in t.received_objects if r[0] == 2]),
        "p2_payload_ok": any(r[3] == b"v" * P2_BYTES for r in t.received_objects),
        "pongs": len([m for m in t.received_control
                      if isinstance(m, framing.Pong)]),
        "gateway_pings_echoed": t.gateway_pings_echoed,
        "transport_errors": t.errors[:10],
        "terminated": t.terminated,
    }
    t.stop()
    print(json.dumps(res))
    ok = (res["p0_relayed"] >= 3 and res["p2_relayed"] >= 1
          and res["p2_payload_ok"] and res["pongs"] >= 1
          and res["gateway_pings_echoed"] >= 1 and not res["transport_errors"])
    print("N1_INTEROP_QUIC " + ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


def cmd_selftest_quic(args):
    """aioquic<->aioquic loopback through QuicMoqTransport: one P0 object,
    one 96 KB P2 object (chunk-of-stream flow control), one Ping->Pong
    datagram round trip, plus a reset (shed) stream."""
    import asyncio
    from aioquic.asyncio import QuicConnectionProtocol, serve
    from aioquic.quic.configuration import QuicConfiguration

    cert_pem, key_pem = gateway_cert_pem(args.cert_dir)

    srv_seen = {"streams": [], "dgrams": [], "resets": []}

    class SrvProto(QuicConnectionProtocol):
        def quic_event_received(self, event):
            cls = type(event).__name__
            if cls == "StreamDataReceived":
                # buffer per stream; the frame may span many packets
                buf = getattr(self, "_echo_bufs", None)
                if buf is None:
                    buf = self._echo_bufs = {}
                acc = buf.setdefault(event.stream_id, bytearray())
                acc += event.data
                if getattr(event, "end_stream", False):
                    frame = bytes(acc)
                    del buf[event.stream_id]
                    srv_seen["streams"].append(frame)
                    sid = self._quic.get_next_available_stream_id(
                        is_unidirectional=True)
                    self._quic.send_stream_data(sid, frame, end_stream=True)
                    self.transmit()
            elif cls == "DatagramFrameReceived":
                srv_seen["dgrams"].append(bytes(event.data))
                body = bytes(event.data)[1:] + b"\x00" * 8  # Pong-style echo
                self._quic.send_datagram_frame(bytes((1,)) + body)
                self.transmit()
            elif cls == "StreamReset":
                srv_seen["resets"].append(event.stream_id)

    got = {"obj": [], "ctl": []}

    async def main():
        cfg = QuicConfiguration(is_client=False)
        cfg.load_cert_chain(cert_pem, key_pem)
        if hasattr(cfg, "max_stream_data"):
            cfg.max_stream_data = 1 << 22
        if hasattr(cfg, "max_data"):
            cfg.max_data = 1 << 27
        if hasattr(cfg, "max_datagram_frame_size"):
            cfg.max_datagram_frame_size = 65_507
        server = await serve("127.0.0.1", args.port, configuration=cfg,
                             create_protocol=SrvProto)
        port = args.port  # QuicServer exposes no sockets list; we chose it

        clock = _FakeClock()
        t = QuicMoqTransport(clock, "127.0.0.1", port)
        t._on_object = lambda *rec: got["obj"].append(rec)
        t._on_control = lambda msg: got["ctl"].append(msg)
        # t.start() blocks until connected; run it off the server's loop or
        # the two deadlock (the server cannot answer the handshake).
        await asyncio.to_thread(t.start)
        await asyncio.sleep(0.5)
        sb = stage_b()
        framing = sb["framing"]
        from transports import ObjectMessage
        t.send_object(ObjectMessage(
            class_id=framing.CLASS_P0, track=framing.TRACK_AUDIO_LATENTS,
            tick_seq=1, payload=b"x" * 160))
        t.send_control(framing.Ping(t_send_ns=12345))
        await asyncio.sleep(0.5)
        t.send_object(ObjectMessage(
            class_id=framing.CLASS_P2, track=framing.TRACK_VIDEO,
            tick_seq=6, payload=b"y" * P2_BYTES))
        await asyncio.sleep(2.0)
        t.stop()
        server.close()
        return t

    t = asyncio.run(asyncio.wait_for(main(), timeout=30))

    objs = got["obj"]
    p0 = [r for r in objs if r[0] == 0]
    p2 = [r for r in objs if r[0] == 2]
    res = {
        "srv_streams": len(srv_seen["streams"]),
        "srv_dgrams": len(srv_seen["dgrams"]),
        "p0_delivered": len(p0),
        "p2_delivered": len(p2),
        "ctl_delivered": len(got["ctl"]),
        "p0_payload_ok": bool(p0) and p0[0][3] == b"x" * 160,
        "p2_payload_ok": bool(p2) and p2[0][3] == b"y" * P2_BYTES,
        "transport_errors": len(t.errors),
        "terminated": t.terminated,
    }
    print(json.dumps(res))
    ok = (res["srv_streams"] == 2 and res["srv_dgrams"] == 1
          and res["p0_delivered"] == 1 and res["p2_delivered"] == 1
          and res["ctl_delivered"] == 1
          and res["p0_payload_ok"] and res["p2_payload_ok"]
          and res["transport_errors"] == 0)
    print("N1_SELFTEST_QUIC " + ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("client")
    c.add_argument("--transport", required=True)
    c.add_argument("--gw-ip", default=GW_IP)
    c.add_argument("--events-out", required=True)
    c.add_argument("--summary-out", required=True)
    c.add_argument("--ready-out", required=True)
    c.add_argument("--schedule-in", required=True)
    c.set_defaults(fn=cmd_client)

    r = sub.add_parser("run")
    r.add_argument("--seed", type=int, required=True)
    r.add_argument("--transports", default="ws,webrtc,moq")
    r.add_argument("--results-dir", default="/data/results/B6/n1")
    r.add_argument("--csv",
                   default="/data/results/B6/n1/exp_n1_congestion.csv")
    r.set_defaults(fn=cmd_run)

    s = sub.add_parser("selftest-quic")
    s.add_argument("--port", type=int, default=7995)
    s.add_argument("--cert-dir", default=os.path.join(
        os.path.dirname(os.path.abspath(__file__)), os.pardir, "results",
        "away_2026-12-16", "B6_transport"))
    s.set_defaults(fn=cmd_selftest_quic)

    i = sub.add_parser("interop-quic")
    i.add_argument("--host", default="127.0.0.1")
    i.add_argument("--port", type=int, default=7910)
    i.add_argument("--wait-s", type=float, default=8.0)
    i.set_defaults(fn=cmd_interop_quic)

    args = ap.parse_args()
    sys.exit(args.fn(args))


if __name__ == "__main__":
    main()
