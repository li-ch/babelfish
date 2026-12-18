"""Stage-b pytest suite (C-TESTS): emulated client + transports + wiring.

Frozen assertions from plans/away_2026-12-16/P_B6_transport.md stage b:
isochronous tick patterns; jitter buffer with lookahead B (default 2 ticks)
where underrun = a tick absent at its playout deadline; PlaybackAck per
played tick; scheduled barge-in control messages; pluggable transports with
the stage-a moq framing; the frozen A4 adaptive-buffer controller wired as
the lookahead controller in MoQ mode. Everything runs against the fake
transport on a deterministic virtual clock (plus one real-time smoke test).

Run: /Users/li/dsow-project/data/away_2026-12-16/py312/bin/python -m pytest \
    src/client/test_emulated_client.py -v
"""

from __future__ import annotations

import time as _time

import pytest

from emulated_client import (
    ClientConfig,
    EmulatedClient,
    RealtimeClock,
    TickProfile,
    VirtualClock,
    p999,
)
from framing import (
    CLASS_P0,
    CLASS_P1,
    CLASS_P2,
    BargeIn,
    ObjectHeader,
    PlaybackAck,
    Ping,
    Pong,
    StallDone,
    StallInject,
    decode_control,
    decode_object,
    encode_control,
    encode_object,
)
from transports import (
    FakeTransport,
    MoqFrameTransport,
    ObjectMessage,
    PipePair,
    TransportUnavailable,
    build_transport,
)
from adaptive_buffer import AdaptiveBuffer, AdaptiveBufferConfig, target_buffer_ms


def make_client(duration_fixed=True, transport=None, clock=None,
                config=None, profile=None):
    clock = clock or VirtualClock()
    transport = transport or FakeTransport(clock)
    config = config or ClientConfig()
    if profile is not None:
        config = ClientConfig(
            profile=profile,
            lookahead_mode=config.lookahead_mode,
            lookahead_ticks=config.lookahead_ticks,
            barge_in_period_ms=config.barge_in_period_ms,
            ping_period_ms=config.ping_period_ms,
        )
    client = EmulatedClient(transport, clock, config)
    return client, transport, clock


# ---- framing: byte-exact compatibility with the stage-a Rust encoder ------

def test_object_header_and_frame_byte_vector_matches_rust():
    # lib.rs: class u8 | track u8 | tick_seq u64 BE | payload_len u32 BE
    header = ObjectHeader(class_id=CLASS_P0, track=0, tick_seq=1, payload_len=160)
    payload = b"\xa5" * 160
    expected = bytes((0, 0)) + (1).to_bytes(8, "big") + (160).to_bytes(4, "big")
    assert header.encode() == expected
    assert encode_object(header, payload) == expected + payload
    got_header, got_payload = decode_object(expected + payload)
    assert got_header == header and got_payload == payload


def test_control_datagram_byte_vectors_match_rust():
    assert encode_control(Ping(t_send_ns=1)) == bytes((0,)) + (1).to_bytes(8, "big")
    assert encode_control(BargeIn(seq=4, t_ns=5)) == (
        bytes((2,)) + (4).to_bytes(8, "big") + (5).to_bytes(8, "big")
    )
    assert encode_control(PlaybackAck(tick_seq=6, t_played_ns=7)) == (
        bytes((3,)) + (6).to_bytes(8, "big") + (7).to_bytes(8, "big")
    )
    assert encode_control(StallInject(duration_ms=200)) == bytes((4, 0, 200))
    assert encode_control(StallDone(duration_ms=200)) == bytes((5, 0, 200))


def test_control_roundtrip_and_garbage_rejected():
    msgs = [
        Ping(t_send_ns=1),
        decode_control(encode_control(BargeIn(seq=2**63, t_ns=2**64 - 1))),
        PlaybackAck(tick_seq=6, t_played_ns=7),
        StallInject(duration_ms=200),
        StallDone(duration_ms=65535),
    ]
    for m in msgs:
        assert decode_control(encode_control(m)) == m
    for bad in (b"", b"\x03\x00", bytes((99,)) + b"\x00" * 8):
        with pytest.raises(ValueError):
            decode_control(bad)


def test_object_validation_matches_rust():
    raw = bytes((7, 0)) + (0).to_bytes(8, "big") + (0).to_bytes(4, "big")
    with pytest.raises(ValueError):  # unknown class
        decode_object(raw)
    raw = bytes((CLASS_P2, 0)) + (0).to_bytes(8, "big") + (0).to_bytes(4, "big")
    with pytest.raises(ValueError):  # class/track mismatch
        decode_object(raw)
    raw = bytes((CLASS_P0, 0)) + (0).to_bytes(8, "big") + ((1 << 20) + 1).to_bytes(4, "big")
    with pytest.raises(ValueError):  # payload too long (1 MiB cap)
        decode_object(raw)
    with pytest.raises(ValueError):  # length mismatch on encode
        encode_object(ObjectHeader(CLASS_P0, 0, 0, 4), b"\x00" * 3)
    with pytest.raises(ValueError):  # truncated
        decode_object(b"\x00\x00\x00")
    for cls, track in ((CLASS_P0, 0), (CLASS_P1, 1), (CLASS_P2, 2)):
        h = ObjectHeader(cls, track, 9, 3)
        assert decode_object(encode_object(h, b"abc")) == (h, b"abc")


# ---- registry (frozen transport names) -------------------------------------

def test_registry_names_and_placeholders():
    clock = VirtualClock()
    assert isinstance(build_transport("fake", clock=clock), FakeTransport)
    pair = PipePair(clock)
    assert isinstance(build_transport("moq", send_pipe=pair.a_to_b,
                                      recv_pipe=pair.b_to_a), MoqFrameTransport)
    with pytest.raises(TransportUnavailable, match="stage d"):
        build_transport("moq")
    with pytest.raises(TransportUnavailable, match="stage c"):
        build_transport("ws")
    with pytest.raises(TransportUnavailable, match="stage c"):
        build_transport("webrtc")
    with pytest.raises(TransportUnavailable, match="unknown"):
        build_transport("quic")


# ---- isochronous loopback, jitter buffer, PlaybackAck ----------------------

def test_clean_loopback_all_ticks_played_with_monotonic_acks():
    client, fake, _ = make_client()
    client.run(2000, tail_ms=600)
    s = client.summary()
    assert s["ticks"] == 25  # 2000 ms / 80 ms
    assert s["played"] == 25 and s["underruns"] == 0 and s["cancelled"] == 0
    assert s["underrun_pct"] == 0.0
    assert s["acks"] == 25
    acks = [m.tick_seq for m in fake.sent_control
            if isinstance(m, PlaybackAck)]
    assert acks == list(range(25))  # one per played tick, strictly monotonic
    assert s["p2_sent"] == 5 and s["p2_delivered"] == 5  # ticks 0,6,12,18,24
    assert s["p999_arrival_delay_ms"] == 0.0


def test_payload_sizes_match_frozen_profile():
    client, fake, _ = make_client()
    client.run(2000, tail_ms=100)
    p0 = [m for m in fake.sent_objects if m.class_id == CLASS_P0]
    p2 = [m for m in fake.sent_objects if m.class_id == CLASS_P2]
    assert len(p0) == 25 and all(len(m.payload) == 160 for m in p0)
    assert [m.tick_seq for m in p2] == [0, 6, 12, 18, 24]
    assert all(len(m.payload) == 12_000 for m in p2)  # 12 KB as in stage a
    assert all(m.track == 2 for m in p2)


def test_underrun_is_tick_absent_at_playout_deadline():
    # 400 ms delay > B = 2 ticks = 160 ms: absent at every deadline.
    clock = VirtualClock()
    fake = FakeTransport(clock, downlink_delay_ms=400.0)
    client, _, _ = make_client(transport=fake, clock=clock)
    client.run(2000, tail_ms=800)
    s = client.summary()
    assert s["played"] == 0 and s["underruns"] == 25
    assert s["underrun_pct"] == 1.0
    assert s["acks"] == 0  # no ack for unplayed ticks
    assert s["late_arrivals"] == 25  # every tick arrived after its deadline
    acks = [m for m in fake.sent_control if isinstance(m, PlaybackAck)]
    assert acks == []


def test_delay_under_lookahead_yields_no_underrun():
    clock = VirtualClock()
    fake = FakeTransport(clock, downlink_delay_ms=100.0)  # 100 ms < B = 160 ms
    client, _, _ = make_client(transport=fake, clock=clock)
    client.run(2000, tail_ms=400)
    s = client.summary()
    assert s["played"] == 25 and s["underruns"] == 0
    assert client.arrival_delays_ms == [100.0] * 25
    assert s["p999_arrival_delay_ms"] == 100.0


def test_network_stall_causes_underruns_then_recovery():
    clock = VirtualClock()
    fake = FakeTransport(clock)
    client, _, _ = make_client(transport=fake, clock=clock)
    clock.schedule(200.0, lambda: fake.stall(400.0))
    client.run(1600, tail_ms=800)
    s = client.summary()
    assert s["ticks"] == 20
    # ticks 3,4,5 were absent at their deadlines (400/480/560 ms) during the
    # stall; everything before and after plays FIFO.
    assert s["underruns"] == 3 and s["played"] == 17 and s["cancelled"] == 0
    assert s["late_arrivals"] == 3
    assert s["acks"] == 17
    assert s["p2_delivered"] == 4  # ticks 0,6,12,18 all delivered


def test_loss_accounting_per_class():
    clock = VirtualClock()
    fake = FakeTransport(clock, loss={CLASS_P0: 0.4, CLASS_P2: 0.2}, seed=7)
    client, _, _ = make_client(transport=fake, clock=clock)
    client.run(800, tail_ms=400)
    s = client.summary()
    # every sent tick still gets a deadline: dropped ones surface as underruns
    assert s["played"] == 10 - fake.dropped_by_class[CLASS_P0]
    assert s["underruns"] == fake.dropped_by_class[CLASS_P0]
    assert s["p2_delivered"] == s["p2_sent"] - fake.dropped_by_class[CLASS_P2]
    assert sum(fake.dropped_by_class.values()) == fake.dropped


# ---- barge-in schedule, cancellation latency -------------------------------

def test_barge_in_schedule_cancels_and_measures_latency():
    clock = VirtualClock()
    fake = FakeTransport(clock)
    config = ClientConfig(barge_in_period_ms=1000.0)  # fires at t=1000 only
    client, _, _ = make_client(transport=fake, clock=clock, config=config)
    client.run(2000, tail_ms=400)
    s = client.summary()
    assert s["barge_ins"] == 1
    barge = [m for m in fake.sent_control if isinstance(m, BargeIn)]
    assert len(barge) == 1 and barge[0].seq == 1
    assert barge[0].t_ns == 1_000_000_000
    # cutoff = last sent tick (12); ticks 13..24 cancelled at their deadlines
    assert s["cancelled"] == 12 and s["played"] == 13 and s["underruns"] == 0
    assert s["cancel_latencies_ms"] == [13 * 80 + 160 - 1000] == [200.0]
    acks = [m.tick_seq for m in fake.sent_control
            if isinstance(m, PlaybackAck)]
    assert acks == list(range(13))  # no ack for cancelled ticks
    assert client.p_barge == pytest.approx(0.5 ** 12)  # decay per later tick


# ---- adaptive-buffer controller wiring (MoQ mode) --------------------------

def _adaptive_config():
    return ClientConfig(lookahead_mode="adaptive")


def test_adaptive_lookahead_follows_frozen_formula():
    clock = VirtualClock()
    # jitter 200 ms (clamped at zero delay) so the measured sigma clears B_max
    fake = FakeTransport(clock, downlink_delay_ms=60.0, jitter_ms=200.0, seed=5)
    client, _, _ = make_client(transport=fake, clock=clock,
                               config=_adaptive_config())
    assert isinstance(client.controller, AdaptiveBuffer)
    assert client.adaptive_config.b_min_ms == 80.0
    assert client.adaptive_config.b_max_ms == 160.0
    client.run(2000, tail_ms=600)
    # every decision equals the frozen A4 formula on the same inputs
    for d in client.decision_log:
        expected = target_buffer_ms(d.sigma_net_ms, 0.0, d.p_barge,
                                    client.adaptive_config)
        assert d.lookahead_ms == pytest.approx(expected, abs=1e-9)
    hist = client.lookahead_history_ms
    assert hist[0] == 80.0  # no jitter data yet -> B_min (1 tick)
    assert max(hist) == 160.0 and hist[-1] == 160.0  # jitter raises B to B_max


def test_adaptive_barge_in_collapses_lookahead_to_b_min():
    clock = VirtualClock()
    fake = FakeTransport(clock, downlink_delay_ms=60.0, jitter_ms=200.0, seed=5)
    config = ClientConfig(lookahead_mode="adaptive", barge_in_period_ms=1000.0)
    client, _, _ = make_client(transport=fake, clock=clock, config=config)
    client.run(2000, tail_ms=600)
    hist = client.lookahead_history_ms
    decisions = client.decision_log
    assert hist[12] == 160.0  # pre-barge-in: full jitter-driven lookahead
    assert decisions[13].p_barge == pytest.approx(1.0)
    assert hist[13] == 80.0  # B* collapses to B_min the tick after barge-in
    assert decisions[14].p_barge == pytest.approx(0.5)
    assert hist[14] == 80.0  # still clamped at B_min


def test_auto_mode_selects_adaptive_only_for_moq():
    clock = VirtualClock()
    fake = FakeTransport(clock)
    client = EmulatedClient(fake, clock, ClientConfig())
    assert client.lookahead_mode == "fixed"
    assert client.lookahead_history_ms == []
    pair = PipePair(clock)
    moq = MoqFrameTransport(send_pipe=pair.a_to_b, recv_pipe=pair.b_to_a)
    client2 = EmulatedClient(moq, clock, ClientConfig())
    assert client2.lookahead_mode == "adaptive"  # the frozen MoQ wiring


# ---- profiles ---------------------------------------------------------------

def test_wide_profile_320b_160ms():
    client, fake, _ = make_client(profile=TickProfile.wide())
    client.run(1600, tail_ms=400)
    s = client.summary()
    assert s["ticks"] == 10
    assert s["played"] == 10 and s["underruns"] == 0
    p0 = [m for m in fake.sent_objects if m.class_id == CLASS_P0]
    assert all(len(m.payload) == 320 for m in p0)
    assert s["p2_sent"] == 2  # ticks 0 and 6 (160 ms ticks)
    # fixed default lookahead = 2 ticks = 320 ms on this profile
    assert set(client.lookahead_history_ms) == {320.0}


# ---- moq framing transport end-to-end --------------------------------------

class GatewayEchoPeer(MoqFrameTransport):
    """Minimal stand-in for the stage-a gateway session: every published
    object is relayed back (subscriber side), every Ping is answered with a
    Pong; PlaybackAck/BargeIn land in ``received_control``."""

    def __init__(self, send_pipe, recv_pipe) -> None:
        super().__init__(send_pipe, recv_pipe)
        self.on_object(self._relay)
        self.on_control(self._control)

    def _relay(self, class_id: int, track: int, tick_seq: int,
               payload: bytes, arrival_ms: float) -> None:
        self.send_object(ObjectMessage(class_id=class_id, track=track,
                                       tick_seq=tick_seq, payload=payload))

    def _control(self, msg) -> None:
        if isinstance(msg, Ping):
            self.send_control(Pong(t_send_ns=msg.t_send_ns, t_recv_ns=0))


def test_moq_framing_over_pipe_pair_end_to_end():
    clock = VirtualClock()
    pair = PipePair(clock)
    client_side = MoqFrameTransport(send_pipe=pair.a_to_b, recv_pipe=pair.b_to_a)
    peer = GatewayEchoPeer(send_pipe=pair.b_to_a, recv_pipe=pair.a_to_b)
    config = ClientConfig(barge_in_period_ms=1000.0)
    client = EmulatedClient(client_side, clock, config)  # auto -> adaptive
    client.run(1200, tail_ms=400)
    s = client.summary()
    assert client.lookahead_mode == "adaptive"
    p0 = [(c, k, p) for (c, t, k, p, a) in peer.received_objects
          if c == CLASS_P0]
    assert len(p0) == 15 and all(len(p) == 160 for (_, _, p) in p0)
    p2 = [k for (c, t, k, p, a) in peer.received_objects
          if c == CLASS_P2]
    assert p2 == [0, 6, 12]
    acks = [m for m in peer.received_control if isinstance(m, PlaybackAck)]
    barges = [m for m in peer.received_control if isinstance(m, BargeIn)]
    assert len(acks) == s["acks"] == 13
    assert [m.tick_seq for m in acks] == list(range(13))
    assert len(barges) == 1 and barges[0].seq == 1
    assert s["cancel_latencies_ms"] == [13 * 80 + 80 - 1000] == [120.0]


# ---- RTT/jitter telemetry ---------------------------------------------------

def test_rtt_telemetry_from_pong_echo():
    clock = VirtualClock()
    fake = FakeTransport(clock, control_delay_ms=25.0)
    config = ClientConfig(ping_period_ms=500.0)
    client, _, _ = make_client(transport=fake, clock=clock, config=config)
    client.run(1000, tail_ms=100)
    assert client.rtts_ms == [pytest.approx(25.0)]  # ping at 500, pong at 525
    pings = [m for m in fake.sent_control if isinstance(m, Ping)]
    assert len(pings) == 1 and pings[0].t_send_ns == 500_000_000


# ---- misc helpers -----------------------------------------------------------

def test_p999_nearest_rank():
    assert p999([]) != p999([])  # nan
    assert p999([1.0, 2.0, 3.0]) == 3.0
    assert p999(list(range(1000))) == 998.0  # nearest rank: ceil(0.999*n)-th
    assert p999(list(range(100))) == 99.0


def test_realtime_clock_smoke():
    clock = RealtimeClock()
    fake = FakeTransport(clock)
    profile = TickProfile(tick_ms=10, audio_bytes=32, video_bytes=0, video_every=0)
    client = EmulatedClient(fake, clock, ClientConfig(profile=profile))
    start = _time.monotonic()
    client.run(120)  # 12 ticks at 10 ms
    elapsed = _time.monotonic() - start
    sent = [m for m in fake.sent_objects if m.class_id == CLASS_P0]
    assert 11 <= len(sent) <= 12
    assert all(len(m.payload) == 32 for m in sent)
    assert elapsed < 3.0
