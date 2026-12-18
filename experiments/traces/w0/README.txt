Exp W0 campus-Wi-Fi probe traces — captured 2026-12-16, program A3 (away program)

TOPOLOGY
  Client: the owner's Mac (campus Wi-Fi, 58.206.213.233), running
          experiments/harnesses/04_a6000_wan_probe.py client.
  Server: DGX box 1 (campus Wi-Fi, 58.206.202.106), running the same script's
          UDP echo server (`server --host 0.0.0.0 --port <p> --log ...`,
          stopped with kill -TERM; CSVs are line-buffered and flushed).

  THESE ARE CAMPUS-WI-FI PATHS (Mac campus Wi-Fi -> DGX box 1 campus Wi-Fi).
  They are NOT residential Wi-Fi and NOT 5G.

  Categories captured here: (a) clean Wi-Fi, (b) Wi-Fi with competing upload
  (bufferbloat). Categories (c) stationary 5G and (d) walking 5G with
  Wi-Fi-to-5G handoff are still owed by the owner (handoff doc step 4.3).

PROFILES (frozen, infra/ENGINEER_HANDOFF_PHASE0.md lines 64-75)
  *80ms        : --tick-ms 80  --audio-bytes 160 --video-every 0              (Moshi / Qwen3-Omni-D2 audio tick)
  *160ms_video : --tick-ms 160 --audio-bytes 320 --video-every 6 --video-bytes 12000 (Higgs Realtime Duplex pattern)

FILES (per label: client CSV + client .summary.json + server CSV)
  w0_campuswifi_mac_clean_80ms              7500 ticks, 600 s, started 20:36:15 local. No competing traffic.
  w0_campuswifi_mac_clean_160ms_video       3750 ticks, 600 s, started 20:36:15 local. No competing traffic.
  w0_campuswifi_mac_compup_80ms             7500 ticks, 600 s, started 20:47:12 local. One bulk upload
                                            (dd /dev/zero over ssh, started 15 s before the client, ended
                                            after it) was active Mac->box for the whole capture.
  w0_campuswifi_mac_compup_160ms_video      3750 ticks, 600 s, started 20:47:12 local. Same upload scenario.

HEADLINE NUMBERS (from the client .summary.json files; independently re-derived
from the CSVs by experiments/harnesses/w0_verify.py — all four PASS)
  clean_80ms            p50 7.048 ms   p95 16.412 ms   p99 20.613 ms   loss 0%
  clean_160ms_video     p50 8.388 ms   p95 16.805 ms   p99 20.809 ms   loss 0%
  compup_80ms           p50 386.052 ms p95 459.432 ms  p99 503.533 ms  loss 0%   (bufferbloat)
  compup_160ms_video    p50 384.775 ms p95 458.399 ms  p99 504.178 ms  loss 0%   (bufferbloat)

CSV COLUMNS
  client CSV: seq, send_ns, recv_ns, rtt_ms, payload_bytes, lost, send_late_us
  server CSV: seq, client_send_ns, server_recv_ns, bytes, peer
  (client CSVs copied to and server CSVs pulled from
   experiments/results/away_2026-12-16/A3_w0/ on the Mac side; full verification
   transcript: experiments/results/away_2026-12-16/A3_w0/verify.txt)

PROBE NOTE
  The client timestamps each echo the moment it arrives (select() poll, <= 0.5 ms
  granularity). The pre-fix probe measured RTT ~= tick - 1 ms on this path
  (80 ms ticks -> p50 79.976 ms); these traces are the first honest RTT
  measurements from this vantage point.
