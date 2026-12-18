#!/usr/bin/env python3
"""mm_verify.py — DSoW B2 profile verification (frozen readouts MM-CLIFF/MM-LOSS/MM-XTRAFFIC).

Modes:
  verify  — orchestrates run_mm_profile.sh for every frozen profile in parallel,
            computes per-phase goodput / loss % / mean loss-run length from the
            iperf3 TCP run (60 s, 1 s intervals) and the 100 pps UDP probe stream,
            writes raw JSON per profile + the frozen summary CSV, prints verdicts.
  send    — UDP probe sender (100 pps default; seq-numbered payload).
  sink    — UDP probe sink (records received seqs + arrival ms, incremental flush).

No third-party imports: stdlib only (runs inside dsow-base:2026-12-16).

Frozen definitions (P_B2_mm_profile.md, DGX plan line 36):
  cliff    : 10 Mbps 60 s -> 500 kbps 60 s -> 20 kbps 60 s -> 5 Mbps 60 s
  loss     : Gilbert-Elliott, P in {2,5,10,15} %, L in {2,5,8} packets
  xtraffic : competing iperf3 (cubic|bbr) sharing the shaped link
  tolerances: bandwidth |m-t|/t <= 5%;
              loss     |m-t|    <= max(0.5 pp, 5% relative);
              burst    |m-L|    <= 1 packet
  readouts : MM-CLIFF PASS iff 4/4 phases within tol (else PARTIAL n/4)
             MM-LOSS  PASS iff >= 11/12 (P,L) combos within tol on BOTH loss and
                      burst (else PARTIAL n/12)
             MM-XTRAFFIC PASS iff the competing flow runs its full duration
                      beside the primary (else FAIL)

Probe-stream durations (not frozen by the program; chosen so the frozen
tolerances are statistically resolvable at the frozen 100 pps — see report):
  cliff 240 s (= profile length), loss 1800 s (N=180000 packets), xtraffic 60 s.
TCP and probe run through the shaped path in SEPARATE harness invocations: the
mm-link cliff meter is per-packet (a concurrent probe would steal trace tokens
from the TCP goodput), and netem GE loss-runs would interleave with TCP packets
and split observed probe loss-runs.
"""

import argparse
import csv
import array
import json
import os
import signal
import socket
import struct
import subprocess
import sys
import time

HARNESS = "/work/experiments/harnesses/run_mm_profile.sh"
MMV = "/work/experiments/harnesses/mm_verify.py"
RT_DEFAULT = "/data/results/B2_mm_profile/rt"
RAW_DEFAULT = "/data/results/B2_mm_profile/raw"
CSV_DEFAULT = "/data/results/B2_mm_profile/mm_profile_verification.csv"

CLIFF_TARGETS = [10e6, 5e5, 2e4, 5e6]
LOSS_P = [2, 5, 10, 15]
LOSS_L = [2, 5, 8]
CLIFF_TCP_DUR = 240      # the 4-phase profile is 4 x 60 s; iperf runs all of it
CLIFF_PROBE_DUR = 240
LOSS_TCP_DUR = 60        # frozen "iperf3 TCP (60 s, 1 s intervals)"
XTraffic_DUR = 60


# ---------------------------------------------------------------- probe send
def mode_send(a):
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    n = int(round(a.dur * a.pps))
    payload_tail = b"P" * (a.size - 8)
    sent = 0
    t0 = time.monotonic()
    for seq in range(1, n + 1):
        target = t0 + seq / a.pps
        d = target - time.monotonic()
        if d > 0:
            time.sleep(d)
        try:
            sock.sendto(struct.pack("!q", seq) + payload_tail, (a.dst, a.port))
            sent += 1
        except OSError:
            break
    t1 = time.monotonic()
    meta = {"sent": sent, "pps": a.pps, "size": a.size, "dur": a.dur,
            "dst": a.dst, "port": a.port, "t_start": t0, "t_end": t1}
    with open(a.meta, "w") as f:
        json.dump(meta, f)
    print(json.dumps(meta))
    return 0


# ---------------------------------------------------------------- probe sink
def mode_sink(a):
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:  # capped by net.core.rmem_max (~212 KB default); enough for 100 pps
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 32 * 1024 * 1024)
    except OSError:
        pass
    sock.bind(("0.0.0.0", a.port))
    seqs = array.array("q")
    tms = array.array("q")
    state = {"received": 0, "done": False}

    def flush(final=False):
        with open(a.arr, "wb") as f:
            seqs.tofile(f)
        with open(a.tarr, "wb") as f:
            tms.tofile(f)
        meta = {"received": state["received"], "first_seq": seqs[0] if len(seqs) else None,
                "last_seq": seqs[-1] if len(seqs) else None,
                "idle_exit": state["done"], "final": final}
        tmp = a.meta + ".tmp"
        with open(tmp, "w") as f:
            json.dump(meta, f)
        os.replace(tmp, a.meta)

    def on_term(signum, frame):
        state["done"] = True
    signal.signal(signal.SIGTERM, on_term)
    signal.signal(signal.SIGINT, on_term)

    sock.settimeout(0.5)
    first_t = None
    last_t = None
    last_flush = 0.0
    deadline = time.monotonic() + a.max_dur
    while True:
        now = time.monotonic()
        if now > deadline or state["done"]:
            break
        try:
            data, _ = sock.recvfrom(65535)
        except socket.timeout:
            if first_t is not None and time.monotonic() - last_t > a.idle:
                state["done"] = True
                break
            continue
        if len(data) >= 8:
            (seq,) = struct.unpack("!q", data[:8])
            seqs.append(seq)
            now = time.monotonic()
            if first_t is None:
                first_t = now
            tms.append(int((now - first_t) * 1000))
            last_t = now
            state["received"] = len(seqs)
            if now - last_flush > 5.0:   # flush rarely; recv pauses are what
                flush()                  # overflow the socket buffer
                last_flush = now
    flush(final=True)
    print(json.dumps({"received": state["received"]}))
    return 0


# ---------------------------------------------------------------- analysis
def load_sink(rt, key, idx):
    """returns (seqs list, tms list) or None; waits for the sink's final flush"""
    arr, tarr = os.path.join(rt, f"sink_{key}_{idx}.arr"), os.path.join(rt, f"sink_{key}_{idx}.tarr")
    metap = os.path.join(rt, f"sink_{key}_{idx}_meta.json")
    if not os.path.exists(metap):   # no sink ever existed for this run
        return None
    # the sink outlives the harness kill (idle exit + drain window); wait for
    # its final flush so we never analyze a stale partial file
    for _ in range(150):
        try:
            with open(metap) as f:
                if json.load(f).get("final"):
                    break
        except (OSError, ValueError):
            pass
        time.sleep(1.0)
    if not (os.path.exists(arr) and os.path.exists(tarr)):
        return None
    a = array.array("q")
    with open(arr, "rb") as f:
        a.frombytes(f.read())
    b = array.array("q")
    with open(tarr, "rb") as f:
        b.frombytes(f.read())
    return list(a), list(b)


def loss_runs(recv_set, sent):
    """mean length of maximal runs of consecutive missing seqs in 1..sent"""
    missing = 0
    runs = []
    run = 0
    for s in range(1, sent + 1):
        if s in recv_set:
            if run:
                runs.append(run)
                run = 0
        else:
            run += 1
            missing += 1
    if run:
        runs.append(run)
    return {"missing": missing, "n_runs": len(runs),
            "mean_run": (missing / len(runs)) if runs else 0.0,
            "runs": runs}


def parse_iperf_intervals(path):
    with open(path) as f:
        d = json.load(f)
    out = []
    for iv in d.get("intervals", []):
        s = iv.get("sum", {})
        if "bytes" in s and "seconds" in s:
            out.append((s["start"], s["end"], s["bytes"]))
    return out


def cliff_phase_bps(intervals, k):
    """goodput over the middle 30 s of phase k (window [60k+14, 60k+46], robust
    to ~2 s start skew between shape t0 and iperf t0)"""
    lo, hi = 60 * k + 14, 60 * k + 46
    secs = sum(e - s for (s, e, b) in intervals if s >= lo and e <= hi)
    byts = sum(b for (s, e, b) in intervals if s >= lo and e <= hi)
    return (8.0 * byts / secs) if secs > 0 else None


# ---------------------------------------------------------------- orchestration
class Run:
    def __init__(self, key, idx, args, env, client_cmd, kind):
        self.key, self.idx, self.args, self.env, self.client_cmd, self.kind = \
            key, idx, args, env, client_cmd, kind
        self.proc = None
        self.rc = None

    def launch(self):
        e = dict(os.environ)
        e.update(self.env)
        self.proc = subprocess.Popen(
            ["bash", HARNESS] + self.args + ["--", self.client_cmd],
            env=e, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            start_new_session=True)

    def poll(self):
        if self.proc is None:
            return True
        if self.rc is None:
            self.rc = self.proc.poll()
        return self.rc is not None

    def kill(self):
        if self.proc and self.rc is None:
            try:
                os.killpg(os.getpgid(self.proc.pid), signal.SIGKILL)
            except Exception:
                pass
            self.rc = -9


def build_runs(rt, loss_probe_dur):
    runs = []

    def tcp_client(key, idx, dur):
        # -C bbr: bbr paces at the measured bottleneck rate; with the default
        # cubic, netem rate shapers under-deliver by 5-15% at low rates (RTO
        # collapse) — measured on this box 2026-12-18. CC is not part of the
        # frozen "iperf3 TCP" definition.
        return (f'iperf3 -c "$MM_DEST" -p {5200 + 2 * idx} -t {dur} -i 1 --json -C bbr '
                f'> {rt}/tcp_{key}_{idx}.json 2> {rt}/tcp_{key}_{idx}.err')

    def probe_client(key, idx, dur):
        return (f'python3 {MMV} send --dst "$MM_DEST" --port {5600 + idx} '
                f'--dur {dur} --pps 100 --size 1200 --meta {rt}/send_{key}_{idx}.json')

    def sink_server(key, idx, dur):
        # idle-exit 15 s after the last packet; bounded lifetime dur+60 s.
        # The harness's MM_SERVER_DRAIN (>= idle+margin) lets it flush before
        # the harness teardown.
        return (f'python3 {MMV} sink --port {5600 + idx} '
                f'--meta {rt}/sink_{key}_{idx}_meta.json --arr {rt}/sink_{key}_{idx}.arr '
                f'--tarr {rt}/sink_{key}_{idx}.tarr --idle 15 --max-dur {dur + 60}')

    base_env = {"MM_RT": rt}

    # --- cliff (tc netem phase watcher; mm-link rejected by smoke evidence:
    #     this build meters sparse-trace token budget but not pacing) ---
    # Frozen "iperf3 TCP (60 s, 1 s intervals)" -> one fresh 55-s bbr flow per
    # phase (4 flows through the continuously shaped 240-s path, each measured
    # over its own middle-30 s window; a single 240-s flow cannot re-converge
    # across the boundary replaces: bbr keeps pacing at the stale bandwidth).
    idx = len(runs)
    cliff_cmd = (
        "for K in 0 1 2 3; do "
        "if [ \"$K\" -gt 0 ]; then sleep 3.5; fi; "
        f'iperf3 -c "$MM_DEST" -p {5200 + 2 * idx} -t 55 -i 1 --json -C bbr '
        f'> {rt}/tcp_cliff_tcp_{idx}_p$K.json 2> {rt}/tcp_cliff_tcp_{idx}_p$K.err; '
        "done"
    )
    runs.append(Run("cliff_tcp", idx, ["cliff"],
                    {**base_env, "MM_SERVER_CMD":
                     f'bash -c "for P in 0 1 2 3; do iperf3 -s -1 -p {5200 + 2 * idx} >/data/results/B2_mm_profile/rt/isrv_{idx}_$P.out 2>&1; done"',
                     "MM_INST": str(idx), "MM_SHAPE": "netem"},
                    cliff_cmd, "cliff_tcp"))
    idx = len(runs)
    runs.append(Run("cliff_probe", idx, ["cliff"],
                    {**base_env, "MM_SERVER_CMD": sink_server("cliff_probe", idx, CLIFF_PROBE_DUR),
                     "MM_INST": str(idx), "MM_SHAPE": "netem",
                     "MM_SERVER_DRAIN": "45"},
                    probe_client("cliff_probe", idx, CLIFF_PROBE_DUR), "cliff_probe"))

    # --- loss (P, L) x {tcp, probe} ---
    for P in LOSS_P:
        for L in LOSS_L:
            key = f"loss_p{P}_l{L}"
            idx = len(runs)
            runs.append(Run(key + "_tcp", idx, ["loss", str(P), str(L), "--seed", "1"],
                            {**base_env, "MM_SERVER_CMD": f"iperf3 -s -1 -p {5200 + 2 * idx}",
                             "MM_INST": str(idx)},
                            tcp_client(key + "_tcp", idx, LOSS_TCP_DUR), "loss_tcp"))
            idx = len(runs)
            runs.append(Run(key + "_probe", idx, ["loss", str(P), str(L), "--seed", "1"],
                            {**base_env, "MM_SERVER_CMD": sink_server(key + "_probe", idx, loss_probe_dur),
                             "MM_INST": str(idx), "MM_SERVER_DRAIN": "21"},
                            probe_client(key + "_probe", idx, loss_probe_dur), "loss_probe"))

    # --- xtraffic (cubic, bbr) x {tcp beside competitor, probe beside competitor} ---
    for cc in ("cubic", "bbr"):
        key = f"xtraffic_{cc}"
        idx = len(runs)
        runs.append(Run(key + "_tcp", idx, ["xtraffic", cc],
                        {**base_env, "MM_SERVER_CMD":
                         f"iperf3 -s -1 -p {5200 + 2 * idx} & iperf3 -s -1 -p {5201 + 2 * idx}; wait",
                         "MM_INST": str(idx), "MM_DURATION": str(XTraffic_DUR),
                         "MM_COMP_PORT": str(5201 + 2 * idx)},
                        tcp_client(key + "_tcp", idx, XTraffic_DUR), "xtraffic_tcp"))
        idx = len(runs)
        runs.append(Run(key + "_probe", idx, ["xtraffic", cc],
                        {**base_env, "MM_SERVER_CMD": sink_server(key + "_probe", idx, XTraffic_DUR),
                         "MM_INST": str(idx), "MM_DURATION": str(XTraffic_DUR),
                         "MM_COMP_PORT": str(5201 + 2 * idx), "MM_SERVER_DRAIN": "21"},
                        probe_client(key + "_probe", idx, XTraffic_DUR), "xtraffic_probe"))
    return runs


def collect(run, rt):
    """gather everything known about one run from its scratch files"""
    key, idx = run.key, run.idx
    d = {"key": key, "rc": run.rc}
    meta = os.path.join(rt, f"harness_{idx}.meta")
    if os.path.exists(meta):
        hm = {}
        with open(meta) as f:
            for line in f:
                if "=" in line:
                    k, v = line.strip().split("=", 1)
                    hm[k] = v
        d["harness"] = hm
    tcpj = os.path.join(rt, f"tcp_{key}_{idx}.json")
    if os.path.exists(tcpj):
        try:
            d["tcp_intervals"] = parse_iperf_intervals(tcpj)
        except Exception as e:
            d["tcp_parse_error"] = str(e)
    if key == "cliff_tcp":
        phases = []
        any_phase = False
        for k in range(4):
            pj = os.path.join(rt, f"tcp_{key}_{idx}_p{k}.json")
            if os.path.exists(pj):
                try:
                    phases.append(parse_iperf_intervals(pj))
                    any_phase = True
                except Exception:
                    phases.append([])
            else:
                phases.append([])
        if any_phase:
            d["tcp_phase_intervals"] = phases
            d["tcp_phase_mode"] = "per_phase"
        elif os.path.exists(tcpj):  # legacy: single 240-s flow timeline
            try:
                d["tcp_phase_intervals"] = [parse_iperf_intervals(tcpj)] * 4
                d["tcp_phase_mode"] = "single"
            except Exception:
                pass
    sendm = os.path.join(rt, f"send_{key}_{idx}.json")
    if os.path.exists(sendm):
        with open(sendm) as f:
            d["send"] = json.load(f)
    sink = load_sink(rt, key, idx)
    if sink is not None:
        d["recv_seqs"], d["recv_ms"] = sink
    comp = os.path.join(rt, f"xtraffic_{cc_name(key)}_{idx}.json") if key.startswith("xtraffic_") else None
    if comp and os.path.exists(comp):
        try:
            with open(comp) as f:
                d["competitor"] = json.load(f)
        except Exception as e:
            d["competitor_parse_error"] = str(e)
        for ext in ("start", "end", "exit"):
            p = os.path.join(rt, f"xcomp_{cc_name(key)}_{idx}.{ext}")
            if os.path.exists(p):
                with open(p) as f:
                    d[f"comp_{ext}"] = f.read().strip()
    return d


def cc_name(key):
    # harness competitor files are named xtraffic_<cc>_<idx>.* for BOTH the
    # xtraffic_<cc>_tcp and xtraffic_<cc>_probe runs -> return just the CC
    return key.split("_")[1] if key.startswith("xtraffic_") else key


# ---------------------------------------------------------------- verify
def mode_verify(a):
    rt, rawdir = a.rt, a.rawdir
    os.makedirs(rt, exist_ok=True)
    os.makedirs(rawdir, exist_ok=True)
    subprocess.run(["chmod", "777", rt], check=False)

    runs = build_runs(rt, a.loss_probe_dur)
    if a.keys:
        want = set(k.strip() for k in a.keys.split(",") if k.strip())
        runs = [r for r in runs if r.key in want]
    if a.collect_only:
        print("collect-only: skipping launch, collecting existing artifacts", flush=True)
    else:
        print(f"launching {len(runs)} harness instances ...", flush=True)
        for r in runs:
            r.launch()
            time.sleep(0.4)  # stagger netns setup
        t_launch_end = time.monotonic()
        deadline = t_launch_end + a.deadline
        pending = list(runs)
        while pending and time.monotonic() < deadline:
            time.sleep(10)
            for r in list(pending):
                if r.poll():
                    pending.remove(r)
                    print(f"  done {r.key} rc={r.rc}", flush=True)
        for r in pending:
            r.kill()
            print(f"  TIMEOUT-KILL {r.key}", flush=True)

    data = {r.key: collect(r, rt) for r in runs}

    rows = []          # CSV rows (profile, target, measured, rel_err, within_tol)
    raw_profiles = {}  # raw/<profile>.json
    verdicts = {}

    # ---------- cliff ----------
    ct = data.get("cliff_tcp", {})
    cp = data.get("cliff_probe", {})
    shape = ct.get("harness", {}).get("shape_used", "?")
    phase_rows = []
    cliff_detail = {"shape_used": shape, "phases": []}
    cliff_ivs = ct.get("tcp_phase_intervals")
    if cliff_ivs is None and "tcp_intervals" in ct and ct["tcp_intervals"]:
        cliff_ivs = [ct["tcp_intervals"]] * 4  # legacy single-flow layout
    if cliff_ivs and any(cliff_ivs):
        for k in range(4):
            ivs = cliff_ivs[k] if k < len(cliff_ivs) else []
            # window offset k applies whenever ivs spans the full cliff (the
            # legacy single timeline, or full-timeline copies in each slot);
            # true per-phase 55-s runs use window 0 within their own timeline
            fullspan = len(ivs) > 100
            bps = cliff_phase_bps(ivs, k if (fullspan or ct.get("tcp_phase_mode") == "single") else 0) if ivs else None
            tgt = CLIFF_TARGETS[k]
            if bps is None:
                phase_rows.append((f"cliff_phase{k+1}_bps", tgt, None, None, False))
                cliff_detail["phases"].append({"phase": k + 1, "target_bps": tgt, "measured_bps": None})
            else:
                rel = abs(bps - tgt) / tgt
                ok = rel <= 0.05
                phase_rows.append((f"cliff_phase{k+1}_bps", tgt, bps, rel, ok))
                cliff_detail["phases"].append({"phase": k + 1, "target_bps": tgt, "measured_bps": bps,
                                               "rel_err": rel, "within_tol": ok})
    else:
        for k in range(4):
            phase_rows.append((f"cliff_phase{k+1}_bps", CLIFF_TARGETS[k], None, None, False))
        cliff_detail["error"] = ct.get("tcp_parse_error", "no iperf json")
    # probe side (recorded; per-phase delivery from nominal send schedule)
    probe_detail = None
    if "send" in cp and "recv_seqs" in cp:
        sent = cp["send"]["sent"]
        recv_set = set(cp["recv_seqs"])
        runs_info = loss_runs(recv_set, sent)
        per_phase = []
        for k in range(4):
            lo, hi = 6000 * k + 1, 6000 * (k + 1)
            n_sent = hi - lo + 1
            n_recv = sum(1 for s in cp["recv_seqs"] if lo <= s <= hi)
            per_phase.append({"phase": k + 1, "sent": n_sent, "received": n_recv,
                              "loss_pct": 100.0 * (1 - n_recv / n_sent)})
        probe_detail = {"sent": sent, "received": len(cp["recv_seqs"]),
                        "loss_pct": 100.0 * (1 - len(cp["recv_seqs"]) / sent),
                        "loss_runs": {"n_runs": runs_info["n_runs"], "mean_run": runs_info["mean_run"]},
                        "per_phase_loss_pct": per_phase}
    raw_profiles["cliff"] = {"tcp_run": {k: v for k, v in ct.items() if k != "recv_seqs" and k != "recv_ms"},
                             "probe_run": probe_detail, "detail": cliff_detail}
    rows.extend(phase_rows)
    n_ok = sum(1 for r in phase_rows if r[4])
    verdicts["MM-CLIFF"] = ("PASS" if n_ok == 4 else f"PARTIAL ({n_ok}/4)")

    # ---------- loss ----------
    combo_ok = 0
    loss_summary = []
    for P in LOSS_P:
        for L in LOSS_L:
            key = f"loss_p{P}_l{L}"
            t = data.get(key + "_tcp", {})
            p = data.get(key + "_probe", {})
            entry = {"P": P, "L": L}
            loss_ok = burst_ok = False
            if "send" in p and "recv_seqs" in p:
                sent = p["send"]["sent"]
                recv_set = set(p["recv_seqs"])
                info = loss_runs(recv_set, sent)
                lpct = 100.0 * (1 - len(p["recv_seqs"]) / sent)
                mburst = info["mean_run"]
                tol = max(0.5, 0.05 * P)
                loss_ok = abs(lpct - P) <= tol
                burst_ok = abs(mburst - L) <= 1.0
                rows.append((f"{key}_losspct", P, lpct, abs(lpct - P) / P, loss_ok))
                rows.append((f"{key}_burst", L, mburst, abs(mburst - L) / L, burst_ok))
                entry.update({"loss_pct": lpct, "loss_tol_pp": tol, "loss_ok": loss_ok,
                              "mean_burst": mburst, "burst_ok": burst_ok,
                              "n_loss_runs": info["n_runs"], "sent": sent,
                              "received": len(p["recv_seqs"])})
                raw_profiles[key] = {"tcp_run": {k: v for k, v in t.items() if k not in ("recv_seqs", "recv_ms")},
                                     "probe_run": {"sent": sent, "received": len(p["recv_seqs"]),
                                                   "loss_pct": lpct, "mean_burst": mburst,
                                                   "n_loss_runs": info["n_runs"], "runs": info["runs"]}}
            else:
                rows.append((f"{key}_losspct", P, None, None, False))
                rows.append((f"{key}_burst", L, None, None, False))
                entry["error"] = p.get("harness", {}).get("shape_used", "probe data missing")
                raw_profiles[key] = {"tcp_run": {k: v for k, v in t.items() if k not in ("recv_seqs", "recv_ms")},
                                     "probe_run": None, "error": entry["error"]}
            if loss_ok and burst_ok:
                combo_ok += 1
            loss_summary.append(entry)
    verdicts["MM-LOSS"] = ("PASS" if combo_ok >= 11 else f"PARTIAL ({combo_ok}/12)")

    # ---------- xtraffic ----------
    x_ok = 0
    x_summary = []
    for cc in ("cubic", "bbr"):
        key = f"xtraffic_{cc}"
        t = data.get(key + "_tcp", {})
        comp = t.get("competitor")
        span = None
        ok = False
        if comp and comp.get("intervals"):
            try:
                ivs = comp["intervals"]
                first, last = ivs[0], ivs[-1]
                fs = first.get("sum", first)
                ls = last.get("sum", last)
                span = float(ls.get("end", ls.get("start", 0))) - float(fs.get("start", 0))
            except Exception:
                span = None
            wall = None
            try:
                wall = float(t.get("comp_end", "nan")) - float(t.get("comp_start", "nan"))
            except Exception:
                pass
            cexit = t.get("comp_exit")
            ok = span is not None and span >= 57.0 and (wall is None or wall <= 70.0) and cexit == "0"
            if span is not None:
                rows.append((f"{key}_competitor_s", 60, span, abs(span - 60) / 60, ok))
            else:
                rows.append((f"{key}_competitor_s", 60, None, None, False))
        else:
            rows.append((f"{key}_competitor_s", 60, None, None, False))
        entry = {"cc": cc, "competitor_span_s": span, "ok": ok,
                 "client_exit": t.get("harness", {}).get("client_exit"),
                 "competitor_exit": t.get("comp_exit")}
        x_summary.append(entry)
        if ok:
            x_ok += 1
        raw_profiles[key] = {"tcp_run": {k: v for k, v in t.items() if k not in ("recv_seqs", "recv_ms")},
                             "probe_run": (lambda p: {"sent": p["send"]["sent"],
                                                      "received": len(p.get("recv_seqs", []))}
                                           if "send" in p else None)(data.get(key + "_probe", {}))}
    verdicts["MM-XTRAFFIC"] = ("PASS" if x_ok == 2 else ("FAIL" if x_ok == 0 else f"PARTIAL ({x_ok}/2)"))

    # ---------- write outputs ----------
    csv_path = a.csv
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["profile", "target", "measured", "rel_err", "within_tol"])
        for (prof, tgt, meas, rel, ok) in rows:
            w.writerow([prof, tgt,
                        "" if meas is None else (f"{meas:.6f}" if isinstance(meas, float) else meas),
                        "" if rel is None else f"{rel:.6f}",
                        "true" if ok else "false"])
    for prof, payload in raw_profiles.items():
        slim = json.dumps(payload, default=str)
        with open(os.path.join(rawdir, prof + ".json"), "w") as f:
            f.write(slim)
    with open(os.path.join(rawdir, "_summary.json"), "w") as f:
        json.dump({"verdicts": verdicts, "rows": rows, "loss": loss_summary,
                   "xtraffic": x_summary, "cliff": cliff_detail}, f, default=str, indent=1)

    print("\n==== CSV rows ====")
    for (prof, tgt, meas, rel, ok) in rows:
        print(f"{prof:28s} target={tgt} measured={meas if meas is not None else 'NA'} "
              f"rel_err={rel if rel is not None else 'NA'} within_tol={ok}")
    print("\n==== Verdicts ====")
    for k, v in verdicts.items():
        print(f"{k}: {v}")
    return 0


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="mode", required=True)

    v = sub.add_parser("verify")
    v.add_argument("--rt", default=RT_DEFAULT)
    v.add_argument("--rawdir", default=RAW_DEFAULT)
    v.add_argument("--csv", default=CSV_DEFAULT)
    v.add_argument("--loss-probe-dur", type=float, default=1800.0)
    v.add_argument("--deadline", type=float, default=2100.0)
    v.add_argument("--collect-only", action="store_true",
                   help="skip launch; collect+analyze existing artifacts")
    v.add_argument("--keys", default="",
                   help="comma-separated run keys to include (default: all)")
    v.set_defaults(fn=mode_verify)

    s = sub.add_parser("send")
    s.add_argument("--dst", required=True)
    s.add_argument("--port", type=int, required=True)
    s.add_argument("--dur", type=float, required=True)
    s.add_argument("--pps", type=float, default=100.0)
    s.add_argument("--size", type=int, default=1200)
    s.add_argument("--meta", required=True)
    s.set_defaults(fn=mode_send)

    k = sub.add_parser("sink")
    k.add_argument("--port", type=int, required=True)
    k.add_argument("--meta", required=True)
    k.add_argument("--arr", required=True)
    k.add_argument("--tarr", required=True)
    k.add_argument("--idle", type=float, default=15.0)
    k.add_argument("--max-dur", type=float, default=2400.0)
    k.set_defaults(fn=mode_sink)

    a = ap.parse_args()
    sys.exit(a.fn(a))


if __name__ == "__main__":
    main()
