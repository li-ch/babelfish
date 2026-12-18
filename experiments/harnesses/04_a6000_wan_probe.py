#!/usr/bin/env python3
"""
Exp W0: Bidirectional Isochronous WAN Probe for DSoW (80 ms / 160 ms ticks).

Zero external dependencies (Python 3 standard library only).
Runs a UDP echo server on the online 1x A6000 and an isochronous tick client
on real 5G/Wi-Fi devices to record exact RTT, jitter, and burst-loss masks.

Packet wire format (big-endian, 24-byte header + padding):
  seq:       uint64 (8B)
  send_ns:   uint64 (8B, client monotonic ns)
  srv_ns:    uint64 (8B, server monotonic ns, 0 on uplink)

2026-12-16 (A3 RTT-timing fix): the client previously drained echoes only at
the top of each tick wait and then slept up to (tick - 1) ms, so every echo
was timestamped at the next tick and measured RTT collapsed to ~tick - 1 ms.
The client now polls the socket with select() at <= 0.5 ms granularity and
timestamps each echo the moment recvfrom returns, while sends still fire
within +/-1 ms of schedule. Adds a client CSV column `send_late_us` (how late
each send fired vs its schedule) and summary fields `rtt_min_ms` and
`send_late_p99_ms`. The server now opens its CSV line-buffered (buffering=1)
and installs a SIGTERM handler that exits cleanly so the file is flushed when
stopped with `kill -TERM`. CLI is unchanged.
"""

import argparse
import csv
import json
import select
import signal
import socket
import struct
import time
from pathlib import Path

HDR_FMT = "!QQQ"
HDR_SIZE = struct.calcsize(HDR_FMT)


def run_server(host: str, port: int, log_path: str) -> None:
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind((host, port))
    print(f"[server] Listening on UDP {host}:{port}, logging to {log_path}")

    # Exit cleanly on SIGTERM (nohup + `kill -TERM <pid>` workflow) so the CSV
    # is flushed and closed instead of being lost with the process.
    def _on_sigterm(signum, frame):
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, _on_sigterm)

    Path(log_path).parent.mkdir(parents=True, exist_ok=True)
    # buffering=1: line-buffered, every echoed tick is flushed to disk as it happens.
    with open(log_path, "w", newline="", buffering=1) as f:
        writer = csv.writer(f)
        writer.writerow(["seq", "client_send_ns", "server_recv_ns", "bytes", "peer"])
        try:
            while True:
                data, addr = sock.recvfrom(65535)
                recv_ns = time.monotonic_ns()
                if len(data) < HDR_SIZE:
                    continue
                seq, client_send_ns, _ = struct.unpack(HDR_FMT, data[:HDR_SIZE])
                reply = struct.pack(HDR_FMT, seq, client_send_ns, recv_ns) + data[HDR_SIZE:]
                sock.sendto(reply, addr)
                writer.writerow([seq, client_send_ns, recv_ns, len(data), f"{addr[0]}:{addr[1]}"])
        except (KeyboardInterrupt, SystemExit):
            print("\n[server] Stopped.")
        finally:
            f.flush()


def run_client(
    host: str,
    port: int,
    tick_ms: float,
    audio_bytes: int,
    video_every: int,
    video_bytes: int,
    duration_s: float,
    log_path: str,
) -> None:
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setblocking(False)
    target = (host, port)

    tick_ns = int(tick_ms * 1_000_000)
    total_ticks = int((duration_s * 1000.0) / tick_ms)
    sent_times: dict[int, tuple[int, int, float]] = {}  # seq -> (send_ns, payload_bytes, send_late_us)
    recv_records: dict[int, tuple[int, int]] = {}  # seq -> (recv_ns, srv_ns)

    def drain_echoes() -> None:
        # Receive every currently-queued echo, timestamping each the moment
        # recvfrom returns. The select() poll below keeps this at <= 0.5 ms
        # granularity so RTT is measured on arrival, not at the next tick.
        while True:
            try:
                data, _ = sock.recvfrom(65535)
            except BlockingIOError:
                return
            r_ns = time.monotonic_ns()
            if len(data) >= HDR_SIZE:
                r_seq, _, srv_ns = struct.unpack(HDR_FMT, data[:HDR_SIZE])
                if r_seq not in recv_records:
                    recv_records[r_seq] = (r_ns, srv_ns)

    print(
        f"[client] Target {host}:{port} | tick={tick_ms}ms | ticks={total_ticks} | "
        f"audio={audio_bytes}B | video_every={video_every} ({video_bytes}B)"
    )

    start_ns = time.monotonic_ns()
    for seq in range(total_ticks):
        sched_ns = start_ns + seq * tick_ns
        # Wait for the scheduled send instant while polling for arrived echoes
        # with <= 0.5 ms granularity so each echo is timestamped as it arrives.
        while True:
            now_ns = time.monotonic_ns()
            rem_ns = sched_ns - now_ns
            if rem_ns <= 0:
                break
            timeout_s = min(rem_ns / 1e9, 0.0005)
            readable, _, _ = select.select([sock], [], [], timeout_s)
            if readable:
                drain_echoes()

        payload_len = max(HDR_SIZE, audio_bytes)
        if video_every > 0 and (seq % video_every == 0):
            payload_len = max(payload_len, audio_bytes + video_bytes)

        send_ns = time.monotonic_ns()
        send_late_us = (send_ns - sched_ns) / 1000.0
        pkt = struct.pack(HDR_FMT, seq, send_ns, 0) + (b"\x00" * (payload_len - HDR_SIZE))
        # Fragment cleanly if payload exceeds safe MTU (1200B) to mimic video frame bursts
        if len(pkt) <= 1200:
            sock.sendto(pkt, target)
        else:
            # Send primary tick packet (1200B) + trailing video burst packets
            sock.sendto(pkt[:1200], target)
            rem = len(pkt) - 1200
            while rem > 0:
                chunk = min(1200, rem)
                sock.sendto(b"\xff" * chunk, target)
                rem -= chunk
        sent_times[seq] = (send_ns, payload_len, send_late_us)

    # Grace period to collect trailing echoes (same <= 0.5 ms poll granularity)
    drain_end = time.monotonic_ns() + 1_000_000_000
    while True:
        rem_s = (drain_end - time.monotonic_ns()) / 1e9
        if rem_s <= 0:
            break
        readable, _, _ = select.select([sock], [], [], min(rem_s, 0.0005))
        if readable:
            drain_echoes()

    Path(log_path).parent.mkdir(parents=True, exist_ok=True)
    rtts_ms = []
    lost = 0
    burst_runs = []
    cur_run = 0

    with open(log_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["seq", "send_ns", "recv_ns", "rtt_ms", "payload_bytes", "lost", "send_late_us"])
        for seq in range(total_ticks):
            s_ns, p_bytes, late_us = sent_times[seq]
            if seq in recv_records:
                r_ns, _ = recv_records[seq]
                rtt = (r_ns - s_ns) / 1e6
                rtts_ms.append(rtt)
                writer.writerow([seq, s_ns, r_ns, f"{rtt:.3f}", p_bytes, 0, f"{late_us:.1f}"])
                if cur_run > 0:
                    burst_runs.append(cur_run)
                    cur_run = 0
            else:
                lost += 1
                cur_run += 1
                writer.writerow([seq, s_ns, "", "", p_bytes, 1, f"{late_us:.1f}"])
        if cur_run > 0:
            burst_runs.append(cur_run)

    rtts_sorted = sorted(rtts_ms)
    send_late_sorted = sorted(late_us / 1000.0 for (_, _, late_us) in sent_times.values())

    def pct(vals: list, p: float) -> float:
        if not vals:
            return -1.0
        idx = min(len(vals) - 1, int(len(vals) * p))
        return round(vals[idx], 3)

    summary = {
        "tick_ms": tick_ms,
        "total_ticks": total_ticks,
        "received": len(rtts_ms),
        "lost": lost,
        "loss_rate_pct": round(100.0 * lost / max(1, total_ticks), 3),
        "max_loss_burst_ticks": max(burst_runs) if burst_runs else 0,
        "rtt_min_ms": pct(rtts_sorted, 0.0),
        "rtt_p50_ms": pct(rtts_sorted, 0.50),
        "rtt_p95_ms": pct(rtts_sorted, 0.95),
        "rtt_p99_ms": pct(rtts_sorted, 0.99),
        "rtt_p999_ms": pct(rtts_sorted, 0.999),
        "send_late_p99_ms": pct(send_late_sorted, 0.99),
    }
    summary_path = str(Path(log_path).with_suffix(".summary.json"))
    with open(summary_path, "w") as sf:
        json.dump(summary, sf, indent=2)
    print(f"[client] Done. Summary written to {summary_path}:")
    print(json.dumps(summary, indent=2))


def main() -> None:
    p = argparse.ArgumentParser(description="DSoW Exp W0 Isochronous WAN Probe")
    sub = p.add_subparsers(dest="mode", required=True)

    ps = sub.add_parser("server")
    ps.add_argument("--host", default="0.0.0.0")
    ps.add_argument("--port", type=int, default=9090)
    ps.add_argument("--log", default="experiments/traces/w0_server.csv")

    pc = sub.add_parser("client")
    pc.add_argument("--host", required=True)
    pc.add_argument("--port", type=int, default=9090)
    pc.add_argument("--tick-ms", type=float, default=80.0)
    pc.add_argument("--audio-bytes", type=int, default=160)
    pc.add_argument("--video-every", type=int, default=0)
    pc.add_argument("--video-bytes", type=int, default=12000)
    pc.add_argument("--duration-s", type=float, default=600.0)
    pc.add_argument("--log", default="experiments/traces/w0_client.csv")

    args = p.parse_args()
    if args.mode == "server":
        run_server(args.host, args.port, args.log)
    else:
        run_client(
            args.host,
            args.port,
            args.tick_ms,
            args.audio_bytes,
            args.video_every,
            args.video_bytes,
            args.duration_s,
            args.log,
        )


if __name__ == "__main__":
    main()
