#!/usr/bin/env python3
"""
Exp W0 independent verification (program A3, away 2026-12-16).

Recomputes received / lost / loss % / RTT percentiles (plus rtt_min_ms and
send_late_p99_ms) directly from each client CSV written by
experiments/harnesses/04_a6000_wan_probe.py, and compares them with the
companion `<stem>.summary.json` the client wrote. All values must agree to
rounding: the client rounds to 3 decimals and uses the percentile convention
sorted_vals[min(n-1, int(n*p))], which this script reproduces exactly. A
human-readable report is appended/written to a verify.txt file; exit code is
nonzero if any trace mismatches.

Usage:
  python3 experiments/harnesses/w0_verify.py <client.csv> [more.csv ...] \
      [--out experiments/results/away_2026-12-16/A3_w0/verify.txt] [--append]
"""

import argparse
import csv
import json
import time
from pathlib import Path

# "Agree to rounding": the client CSV stores rtt_ms rounded to 3 decimals and
# send_late_us to 0.1 us, so recomputed-vs-summary differences must sit within
# one ulp of the 3-decimal rounding (1e-3 ms) plus float slack.
TOL = 0.0011


def pct(sorted_vals: list, p: float) -> float:
    if not sorted_vals:
        return -1.0
    idx = min(len(sorted_vals) - 1, int(len(sorted_vals) * p))
    return sorted_vals[idx]


def verify_one(client_csv: Path):
    summary_path = client_csv.with_suffix(".summary.json")
    with open(summary_path) as sf:
        summary = json.load(sf)

    received = 0
    lost = 0
    rtts = []
    lates_ms = []
    with open(client_csv, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if int(row["lost"]) == 1:
                lost += 1
            else:
                received += 1
                rtts.append(float(row["rtt_ms"]))
            raw_late = (row.get("send_late_us") or "").strip()
            if raw_late:
                lates_ms.append(float(raw_late) / 1000.0)

    total = received + lost
    rtts_sorted = sorted(rtts)
    recomputed = {
        "total_ticks": total,
        "received": received,
        "lost": lost,
        "loss_rate_pct": round(100.0 * lost / max(1, total), 3),
        "rtt_min_ms": round(pct(rtts_sorted, 0.0), 3),
        "rtt_p50_ms": round(pct(rtts_sorted, 0.50), 3),
        "rtt_p95_ms": round(pct(rtts_sorted, 0.95), 3),
        "rtt_p99_ms": round(pct(rtts_sorted, 0.99), 3),
        "rtt_p999_ms": round(pct(rtts_sorted, 0.999), 3),
    }
    if lates_ms:
        recomputed["send_late_p99_ms"] = round(pct(sorted(lates_ms), 0.99), 3)

    lines = [f"--- {client_csv.name} ---"]
    ok = True
    for key, mine in recomputed.items():
        theirs = summary.get(key)
        if theirs is None:
            status = "MISSING-IN-SUMMARY"
            ok = False
        elif key in ("total_ticks", "received", "lost"):
            status = "OK" if mine == theirs else "MISMATCH"
            if mine != theirs:
                ok = False
        else:
            diff = abs(float(mine) - float(theirs))
            status = "OK" if diff <= TOL else "MISMATCH"
            if diff > TOL:
                ok = False
        lines.append(f"  {key}: csv_recomputed={mine} summary={theirs} {status}")

    # The summary must not carry extra RTT/loss readouts that the CSV cannot
    # reproduce (tick_ms / max_loss_burst_ticks are client-only context, not
    # recomputable from the CSV, so they are exempt).
    exempt = {"tick_ms", "max_loss_burst_ticks"}
    extra = [
        k
        for k in summary
        if k not in recomputed and k not in exempt
    ]
    if extra:
        lines.append(f"  summary-only keys not recomputed: {extra}")
        ok = False
    lines.append(f"  VERDICT: {'PASS' if ok else 'FAIL'}")
    return ok, lines


def main() -> None:
    ap = argparse.ArgumentParser(description="W0 client-CSV vs summary independent verification")
    ap.add_argument("csvs", nargs="+", help="client CSV paths (each with a sibling .summary.json)")
    ap.add_argument("--out", default="experiments/results/away_2026-12-16/A3_w0/verify.txt")
    ap.add_argument("--append", action="store_true")
    args = ap.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    all_ok = True
    with open(out_path, "a" if args.append else "w") as out:
        out.write(f"\n=== w0_verify.py run {time.strftime('%Y-%m-%d %H:%M:%S')} ===\n")
        for c in args.csvs:
            try:
                ok, lines = verify_one(Path(c))
            except Exception as e:  # an unreadable trace is a FAIL, not a crash
                ok, lines = False, [f"--- {c} ---", f"  ERROR: {e}", "  VERDICT: FAIL"]
            all_ok = all_ok and ok
            for ln in lines:
                out.write(ln + "\n")
        out.write(f"w0_verify OVERALL: {'PASS' if all_ok else 'FAIL'}\n")
    print(f"w0_verify OVERALL: {'PASS' if all_ok else 'FAIL'} (written to {out_path})")
    raise SystemExit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
