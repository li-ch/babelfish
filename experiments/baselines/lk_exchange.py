"""B6 stage c — LK-UP readout: headless LiveKit publisher/subscriber exchange.

Frozen bar (plans/away_2026-12-16/P_B6_transport.md, stage c): stand up
"LiveKit server arm64 binary plus a headless Python ``livekit-rtc``
publisher/subscriber inside the container"; ``LK-UP`` is PASS if it runs,
``LK-UNAVAILABLE`` (with the exact error) if the linux-aarch64 wheels or the
binary are unavailable or it does not run.

Exchange (default 10 s, one server, loopback):
- publisher joins room ``b6c`` and publishes a 48 kHz mono ``AudioSource``
  track — the stock libwebrtc media path (Opus encode + GCC congestion
  control, LiveKit defaults) — pushing 480-sample (10 ms) s16 frames paced
  at 10 ms;
- over the same session the publisher also sends the frozen Exp N1 P0 tick
  payload (160 B) every 80 ms as a lossy data-channel message (topic
  ``p0``), the carriage stage d's WebRTC leg will use;
- the subscriber counts received audio frames/bytes and data messages.

Mechanical completion check (no performance bar is invented): the publisher
loop finishes, the subscriber received at least one audio frame and at
least one data message, and no exception escaped. LK-UP PASS = completion.

API-compat shims (livekit-rtc has churned these across versions; each is
resolved once at runtime and the resolution is printed for the report):
``AudioStream(track)`` vs ``AudioStream(room, track)``; ``publish_data``
``reliable``/``lossy``/plain kwargs; ``data_received`` event-object
(``DataPacket.data`` / ``.message``) vs positional handlers; sync/async
variants of ``capture_frame`` / ``publish_track`` / ``publish_data`` /
``disconnect``. Verified against the installed rtc 1.3.0 / api 2.0.1 source
before the box run. Token: dev-mode keypair ``devkey``/``secret`` against a
``livekit-server --dev``.
"""

from __future__ import annotations

import argparse
import asyncio
import inspect
import json
import os
import sys
import time
import traceback

LK_PY = os.environ.get("LK_PY_PATH", "/data/results/B6/lk_py")


async def _maybe_await(res):
    """livekit-rtc calls drifted between sync and async across versions."""
    if inspect.isawaitable(res):
        return await res
    return res


async def _send_data(participant, payload: bytes, kwargs: dict) -> None:
    await _maybe_await(participant.publish_data(payload, **kwargs))


async def _resolve_data_sender(participant, payload: bytes):
    """Find a publish_data signature this livekit-rtc accepts (lossy)."""
    variants = (("reliable kwarg", {"reliable": False, "topic": "p0"}),
                ("lossy kwarg", {"lossy": True, "topic": "p0"}),
                ("default kind", {"topic": "p0"}))
    for name, kwargs in variants:
        try:
            await _send_data(participant, payload, kwargs)
        except TypeError:
            continue

        async def sender(p=participant, pl=payload, kw=kwargs):
            await _send_data(p, pl, kw)

        print(f"LK_PUBLISH_DATA_VARIANT={name}", flush=True)
        return sender
    raise RuntimeError(
        "publish_data: no known signature accepted "
        "(tried reliable/lossy/topic kwargs)")


def _normalize_data_message(args) -> bytes | None:
    """data_received handlers got positional args in some versions and a
    DataPacket/DataReceivedEvent object in others (bytes in ``.message`` or
    ``.data``)."""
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


async def run_exchange(url: str, room_name: str, duration_s: float) -> dict:
    from livekit import api, rtc  # needs LK_PY on sys.path (set by driver)

    tok_pub = (api.AccessToken("devkey", "secret").with_identity("pub")
               .with_grants(api.VideoGrants(room_join=True, room=room_name))
               .to_jwt())
    tok_sub = (api.AccessToken("devkey", "secret").with_identity("sub")
               .with_grants(api.VideoGrants(room_join=True, room=room_name))
               .to_jwt())

    room_sub = rtc.Room()
    room_pub = rtc.Room()

    got_track: asyncio.Event = asyncio.Event()
    holder: dict = {}
    stats = {"audio_frames": 0, "audio_bytes": 0, "data_msgs": 0,
             "data_bytes": 0, "track_received": 0}

    @room_sub.on("track_subscribed")
    def _on_track_subscribed(*args):
        track = args[0]
        try:
            # rtc >= 1.x: AudioStream(track, ...) (track first)
            stream = rtc.AudioStream(track, sample_rate=48000, num_channels=1)
            variant = "AudioStream(track)"
        except TypeError:
            # older 0.x-style overload: AudioStream(room, track, ...)
            stream = rtc.AudioStream(room_sub, track, sample_rate=48000,
                                     num_channels=1)
            variant = "AudioStream(room, track)"
        print(f"LK_AUDIOSTREAM_VARIANT={variant}", flush=True)
        holder["stream"] = stream
        got_track.set()

    @room_sub.on("track_received")
    def _on_track_received(*args):
        stats["track_received"] += 1

    @room_sub.on("data_received")
    def _on_data_received(*args):
        msg = _normalize_data_message(args)
        stats["data_msgs"] += 1
        stats["data_bytes"] += len(msg) if msg is not None else 0

    await room_sub.connect(url, tok_sub)
    await room_pub.connect(url, tok_pub)

    source = rtc.AudioSource(48000, 1)
    track = rtc.LocalAudioTrack.create_audio_track("p0-audio", source)
    await _maybe_await(room_pub.local_participant.publish_track(track))

    async def subscriber_loop() -> None:
        await asyncio.wait_for(got_track.wait(), timeout=10.0)
        stream = holder["stream"]
        async for ev in stream:
            frame = getattr(ev, "frame", None)
            data = getattr(frame, "data", None)
            if data is None:
                continue
            stats["audio_frames"] += 1
            stats["audio_bytes"] += len(bytes(data))

    async def publisher_loop() -> None:
        sender = await _resolve_data_sender(room_pub.local_participant,
                                            bytes(160))
        pcm10ms = bytes(960)          # 480 samples x 2 B, silence is fine
        n_frames = int(duration_s * 100.0)
        sent = 0
        t0 = time.monotonic()
        for i in range(n_frames):
            frame = rtc.AudioFrame(pcm10ms, 48000, 1, 480)
            await _maybe_await(source.capture_frame(frame))
            if i % 8 == 0:            # 8 x 10 ms = 80 ms per P0 tick
                await sender()
                sent += 1
            # pace to real time against the loop start
            target = t0 + (i + 1) * 0.01
            delay = target - time.monotonic()
            if delay > 0:
                await asyncio.sleep(delay)
        stats["ticks_sent"] = sent

    sub_task = asyncio.create_task(subscriber_loop())
    await asyncio.sleep(1.0)          # let the track reach the subscriber
    await publisher_loop()
    try:
        await asyncio.wait_for(asyncio.shield(sub_task), timeout=2.0)
    except asyncio.TimeoutError:
        sub_task.cancel()
    stats["audio_frames_after"] = stats["audio_frames"]

    await _maybe_await(room_pub.disconnect())
    await _maybe_await(room_sub.disconnect())
    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--url", default="ws://127.0.0.1:7880")
    ap.add_argument("--room", default="b6c")
    ap.add_argument("--duration-s", type=float, default=10.0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    if os.path.isdir(LK_PY) and LK_PY not in sys.path:
        sys.path.insert(0, LK_PY)

    t0 = time.monotonic()
    try:
        stats = asyncio.run(asyncio.wait_for(
            run_exchange(args.url, args.room, args.duration_s),
            timeout=args.duration_s + 30.0))
    except Exception:
        print("LK_EXCHANGE_ERROR_TRACEBACK_BEGIN", flush=True)
        traceback.print_exc()
        print("LK_EXCHANGE_ERROR_TRACEBACK_END", flush=True)
        print("LK_EXCHANGE_COMPLETE=0", flush=True)
        sys.exit(5)

    complete = bool(stats.get("audio_frames", 0) > 0
                    and stats.get("data_msgs", 0) > 0)
    out = {"readout": "LK-UP", "transport": "webrtc", "url": args.url,
           "room": args.room, "duration_s": args.duration_s,
           "wall_s": round(time.monotonic() - t0, 3),
           "complete": complete, **stats}
    js = json.dumps(out, indent=2, sort_keys=True, default=str)
    print("LK_EXCHANGE_SUMMARY_BEGIN")
    print(js)
    print("LK_EXCHANGE_SUMMARY_END")
    print(f"LK_EXCHANGE_COMPLETE={1 if complete else 0}")
    if args.out:
        with open(args.out, "w") as f:
            f.write(js + "\n")
    sys.exit(0 if complete else 6)


if __name__ == "__main__":
    main()
