"""B6 stage c — WS-UP readout: 30 s loopback exchange through the ws relay.

Frozen bar (plans/away_2026-12-16/P_B6_transport.md, stage c):
``WS-UP`` PASS iff a 30 s loopback exchange completes.

Mechanical completion check used here (no performance bar is invented):
the stage-b emulated client runs the frozen narrow tick profile (P0 audio
latents 160 B / 80 ms, P2 video bursts 12,000 B every 6th tick, scheduled
barge-ins every 5 s) for 30 s on the RealtimeClock, and every due tick
reaches exactly one terminal status (played / underrun / cancelled) with the
transport error-free. Metrics are recorded for the record; the verdict uses
only the completion condition above.

Run (inside the stage-c container): see ``stage_c_ws_run.sh``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pub-url", default="ws://127.0.0.1:7881/pub")
    ap.add_argument("--sub-url", default="ws://127.0.0.1:7881/sub")
    ap.add_argument("--duration-ms", type=float, default=30000.0)
    ap.add_argument("--tail-ms", type=float, default=1000.0)
    ap.add_argument("--barge-in-period-ms", type=float, default=5000.0)
    ap.add_argument("--out", default=None, help="write the summary JSON here")
    args = ap.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    repo = os.path.dirname(os.path.dirname(here))
    for p in (os.path.join(repo, "src", "client"), here):
        if p not in sys.path:
            sys.path.insert(0, p)

    import ws_transport  # noqa: F401  (registers the "ws" factory)
    from emulated_client import (ClientConfig, EmulatedClient, RealtimeClock,
                                 TickProfile)
    from transports import build_transport

    clock = RealtimeClock()
    transport = build_transport("ws", clock=clock, pub_url=args.pub_url,
                                sub_url=args.sub_url)
    config = ClientConfig(
        profile=TickProfile.narrow(),  # frozen: 160 B / 80 ms + 12 KB / 6th
        lookahead_mode="auto",         # ws -> fixed B = 2 ticks
        barge_in_period_ms=args.barge_in_period_ms,
        ping_period_ms=1000.0,         # relay answers no Pongs; disclosed
    )
    client = EmulatedClient(transport, clock, config)

    t0 = time.monotonic()
    transport.start()
    client.run(args.duration_ms, tail_ms=args.tail_ms)
    transport.stop()
    wall_s = time.monotonic() - t0

    summary = client.summary(duration_ms=args.duration_ms)
    due = summary["due"]
    accounted = summary["played"] + summary["underruns"] + summary["cancelled"]
    complete = bool(accounted == due and not transport.errors)

    out = {
        "readout": "WS-UP",
        "transport": "ws",
        "profile": "narrow",
        "duration_ms": args.duration_ms,
        "tail_ms": args.tail_ms,
        "wall_s": round(wall_s, 3),
        "due": due,
        "accounted": accounted,
        "complete": complete,
        "transport_errors": [repr(e) for e in transport.errors],
        **summary,
    }
    js = json.dumps(out, indent=2, sort_keys=True, default=str)
    print("WS_LOOPBACK_SUMMARY_BEGIN")
    print(js)
    print("WS_LOOPBACK_SUMMARY_END")
    print(f"WS_LOOPBACK_COMPLETE={1 if complete else 0}")
    if args.out:
        with open(args.out, "w") as f:
            f.write(js + "\n")
    sys.exit(0 if complete else 3)


if __name__ == "__main__":
    main()
