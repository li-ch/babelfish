"""B6 stage c — WebSocket (TCP) baseline relay server.

Frozen bar (plans/away_2026-12-16/P_B6_transport.md, stage c): "WebSocket
(TCP): a Python ``websockets`` server relaying the same tick pattern".

Semantics: this server is a pure relay — it never generates, drops, or
reorders application bytes. Connections on path ``/pub`` are publishers:
every binary WebSocket message they send is relayed, byte-identical and in
arrival order, to every currently connected ``/sub`` subscriber. Objects and
control datagrams both travel as opaque binary frames carrying the stage-a
wire framing (14 B object header / 0xFF-marked control datagrams, see
``src/client/framing.py``); the relay is framing-agnostic on purpose, so the
``ws`` transport speaks exactly the same wire format as the ``moq`` one.

Unlike the stage-a Rust gateway, the relay does not answer Pings with Pongs
and performs no shedding — TCP + a plain relay is the baseline being
measured. (RTT telemetry therefore stays empty in ``ws`` runs; P0 tick delay
is measured client-side from arrival timestamps, which is what Exp N1 uses.)

Run:  python ws_relay.py --host 0.0.0.0 --port 7881
Requires the ``websockets`` package (pinned 12.0 in the stage-c drivers).
"""

from __future__ import annotations

import argparse
import asyncio
import sys

try:
    # websockets >= 13 canonical location (not used with the pinned 12.0,
    # kept so the server still starts if someone installs a newer wheel).
    from websockets.asyncio.server import serve  # type: ignore
except ImportError:  # websockets <= 12
    from websockets import serve  # type: ignore


async def handler(ws) -> None:
    path = getattr(ws, "path", None)
    if path is None:  # websockets >= 13 exposes the request instead
        req = getattr(ws, "request", None)
        path = getattr(req, "path", "")
    path = path or ""
    if path.startswith("/sub"):
        _SUBSCRIBERS.add(ws)
        try:
            await ws.wait_closed()
        finally:
            _SUBSCRIBERS.discard(ws)
        return
    if path.startswith("/pub"):
        async for message in ws:
            if not isinstance(message, (bytes, bytearray, memoryview)):
                continue
            data = bytes(message)
            for sub in list(_SUBSCRIBERS):
                try:
                    await sub.send(data)
                except Exception:
                    _SUBSCRIBERS.discard(sub)
        return
    # unknown path: reject so a misconfigured client fails loudly
    await ws.close(code=1008, reason="use /pub or /sub")


_SUBSCRIBERS: set = set()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=7881)
    args = ap.parse_args()

    async def run() -> None:
        async with serve(handler, args.host, args.port, max_size=None):
            print(f"WS_RELAY_READY host={args.host} port={args.port}", flush=True)
            await asyncio.Future()  # run until cancelled

    try:
        asyncio.run(run())
    except KeyboardInterrupt:
        sys.exit(0)


if __name__ == "__main__":
    main()
