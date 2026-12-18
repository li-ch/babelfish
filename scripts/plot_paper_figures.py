#!/usr/bin/env python3
"""Generate publication-quality PDF figures for wan-duplex-arxiv-2026 from
committed DGX Spark CSV data."""

import csv
import os
import statistics
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
DATA = os.path.join(ROOT, "experiments", "results")
FIGS = os.path.join(ROOT, "figs")
os.makedirs(FIGS, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 8.5,
    "axes.titlesize": 9.0,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 300,
})


def plot_fig1_arq_stall():
    with open(os.path.join(DATA, "exp_n2_h3_aggregate.csv")) as f:
        rows = [r for r in csv.DictReader(f) if r["mode"] == "arq_stall"]

    losses = [0.0, 2.0, 5.0, 10.0, 15.0]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.5, 2.25), constrained_layout=True)

    for rtt, ls, mk, col in [(80.0, "-", "o", "#1f5a99"), (150.0, "--", "s", "#d95f02")]:
        ys = []
        for l in losses:
            if l == 0.0:
                m = [float(r["deadline_miss_pct_mean"]) for r in rows
                     if float(r["loss_pct"]) == 0.0 and float(r["burst_len"]) == 0.0 and float(r["rtt_ms"]) == rtt]
            else:
                m = [float(r["deadline_miss_pct_mean"]) for r in rows
                     if float(r["loss_pct"]) == l and float(r["burst_len"]) == 2.0 and float(r["rtt_ms"]) == rtt]
            ys.append(m[0])
        ax1.plot(losses, ys, linestyle=ls, marker=mk, markersize=4.2, linewidth=1.5,
                 color=col, label=f"RTT {int(rtt)} ms (burst=2)")
    ax1.set_xlabel("Packet loss rate (%)")
    ax1.set_ylabel("Deadline miss rate (%)")
    ax1.set_title("(a) Playout deadline misses")
    ax1.set_xticks(losses)
    ax1.set_ylim(-5, 106)
    ax1.grid(axis="y", linestyle=":", alpha=0.5)
    ax1.legend(frameon=False, loc="lower right")

    styles = [
        (2.0, 80.0, "--", "o", "#6baed6", "burst=2, RTT 80 ms"),
        (2.0, 150.0, "-", "o", "#1f5a99", "burst=2, RTT 150 ms"),
        (5.0, 150.0, "-", "s", "#d95f02", "burst=5, RTT 150 ms"),
        (8.0, 150.0, "-", "^", "#1b9e77", "burst=8, RTT 150 ms"),
    ]
    for burst, rtt, ls, mk, col, lbl in styles:
        ys = []
        for l in losses:
            b = 0.0 if l == 0.0 else burst
            m = [float(r["stall_ms_per_min_mean"]) / 1000.0 for r in rows
                 if float(r["loss_pct"]) == l and float(r["burst_len"]) == b and float(r["rtt_ms"]) == rtt]
            ys.append(m[0])
        ax2.plot(losses, ys, linestyle=ls, marker=mk, markersize=4.0, linewidth=1.4,
                 color=col, label=lbl)
    ax2.set_xlabel("Packet loss rate (%)")
    ax2.set_ylabel("Playout stall (s / min)")
    ax2.set_title("(b) Cumulative playout stall")
    ax2.set_xticks(losses)
    ax2.set_ylim(-0.6, 19.5)
    ax2.grid(axis="y", linestyle=":", alpha=0.5)
    ax2.legend(frameon=False, loc="upper left", fontsize=7.0)

    out = os.path.join(FIGS, "fig1_arq_stall.pdf")
    fig.savefig(out)
    plt.close(fig)
    print("Wrote", out)


def plot_fig2_n1_transport():
    with open(os.path.join(DATA, "exp_n1_congestion.csv")) as f:
        rows = list(csv.DictReader(f))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.5, 2.35), constrained_layout=True)

    phases = ["stable", "cubic", "bbr", "cliff"]
    phase_labels = ["Stable\n10 Mbps", "Cubic\n10 Mbps", "BBR\n10 Mbps", "Cliff\nstep-down"]
    transports = [
        ("ws", "WebSockets", "#1b9e77"),
        ("webrtc", "WebRTC (LiveKit)", "#d95f02"),
        ("moq", "BabelFish", "#1f5a99"),
    ]

    x = np.arange(len(phases))
    w = 0.25
    for idx, (t, lbl, col) in enumerate(transports):
        means, lo, hi = [], [], []
        for ph in phases:
            vals = [float(r["p999_p0_tick_delay_ms"]) for r in rows
                    if r["transport"] == t and r["phase"] == ph and r["sub_stage"] == "all"
                    and r["p999_p0_tick_delay_ms"]]
            m = statistics.mean(vals)
            means.append(m)
            lo.append(m - min(vals))
            hi.append(max(vals) - m)
        ax1.bar(x + (idx - 1) * w, means, width=w, color=col, alpha=0.9, label=lbl,
                yerr=[lo, hi], capsize=2.0, error_kw={"elinewidth": 0.85, "ecolor": "#333333"})
    ax1.axhline(160.0, color="#c0392b", linestyle="--", linewidth=1.1, label="160 ms budget")
    ax1.set_yscale("log")
    ax1.set_ylim(20, 1.5e6)
    ax1.set_xticks(x)
    ax1.set_xticklabels(phase_labels)
    ax1.set_ylabel("p99.9 P0 tick delay (ms, log)")
    ax1.set_title("(a) P0 tail delay across phases (5 seeds)")
    ax1.grid(axis="y", linestyle=":", alpha=0.5)
    ax1.legend(frameon=False, loc="upper left", ncol=2, fontsize=6.7, columnspacing=0.9)

    subs = ["10mbps", "500kbps", "20kbps", "5mbps"]
    sub_labels = ["10 Mbps", "500 kbps", "20 kbps", "5 Mbps\n(recovery)"]
    x2 = np.arange(len(subs))
    for t, lbl, col, mk in [
        ("ws", "WebSockets", "#1b9e77", "^"),
        ("webrtc", "WebRTC (LiveKit)", "#d95f02", "s"),
        ("moq", "BabelFish", "#1f5a99", "o"),
    ]:
        ys = []
        for s in subs:
            vals = [float(r["p2_delivered_frames_per_s"]) for r in rows
                    if r["transport"] == t and r["phase"] == "cliff" and r["sub_stage"] == s]
            ys.append(statistics.mean(vals))
        ax2.plot(x2, ys, marker=mk, markersize=4.6, linewidth=1.5, color=col, label=lbl)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(sub_labels)
    ax2.set_ylabel("Delivered P2 video (fps)")
    ax2.set_title("(b) P2 delivery through cliff & recovery")
    ax2.set_ylim(-0.15, 2.45)
    ax2.grid(axis="y", linestyle=":", alpha=0.5)
    ax2.legend(frameon=False, loc="center right", fontsize=7.0)

    out = os.path.join(FIGS, "fig2_n1_transport_cliff.pdf")
    fig.savefig(out)
    plt.close(fig)
    print("Wrote", out)


def plot_fig3_des_h2_h1():
    with open(os.path.join(DATA, "des_h2_falsification.csv")) as f:
        h2 = list(csv.DictReader(f))
    with open(os.path.join(DATA, "des_h1_falsification.csv")) as f:
        h1 = list(csv.DictReader(f))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.5, 2.3), constrained_layout=True)

    arms = ["static_B1", "static_B2", "static_B3", "static_B4", "static_B5", "static_B6"]
    b_ms = [80, 160, 240, 320, 400, 480]
    for rate, col, mk in [("20", "#1b9e77", "^"), ("30", "#1f5a99", "o"), ("40", "#d95f02", "s")]:
        ys = [float(next(r["wasted_flops_pct"] for r in h2 if r["rate_pct"] == rate and r["arm"] == a))
              for a in arms]
        ax1.plot(b_ms, ys, marker=mk, markersize=4.0, linewidth=1.4, color=col, label=f"Static ({rate}% barge)")
        adap = next(r for r in h2 if r["rate_pct"] == rate and r["arm"] == "adaptive")
        ax1.scatter([float(adap["b_ms_mean"])], [float(adap["wasted_flops_pct"])],
                    marker="*", s=85, color=col, edgecolor="black", linewidth=0.5, zorder=5)
    ax1.scatter([], [], marker="*", s=65, color="#666666", edgecolor="black", linewidth=0.5,
                label="Adaptive B* (pinned 80 ms)")
    ax1.set_xlabel("Lookahead buffer B (ms)")
    ax1.set_ylabel("Wasted compute (%)")
    ax1.set_title("(a) Reactive buffer pinned at B_min")
    ax1.set_xticks(b_ms)
    ax1.set_ylim(42, 120)
    ax1.grid(axis="y", linestyle=":", alpha=0.5)
    ax1.legend(frameon=False, loc="lower right", fontsize=6.6, handletextpad=0.5)

    mixes = [("fiber_only", "Fiber"), ("mix_20_60_120", "Mixed"), ("cellular_heavy", "Cellular")]
    x = np.arange(len(mixes))
    w = 0.2
    series = [
        ("128", "fifo", "FIFO (128 sess.)", "#bdbdbd"),
        ("128", "rtt_slack_edf_psib", "Tick-aware (128)", "#1f5a99"),
        ("256", "fifo", "FIFO (256 sess.)", "#737373"),
        ("256", "rtt_slack_edf_psib", "Tick-aware (256)", "#d95f02"),
    ]
    for i, (sess, arm, lbl, col) in enumerate(series):
        ys = [float(next(r["goodput"] for r in h1 if r["sessions"] == sess and r["mix"] == m and r["arm"] == arm))
              for m, _ in mixes]
        ax2.bar(x + (i - 1.5) * w, ys, width=w, color=col, label=lbl)
    ax2.set_xticks(x)
    ax2.set_xticklabels([lbl for _, lbl in mixes])
    ax2.set_ylabel("SLO-meeting goodput")
    ax2.set_title("(b) DES server-side scheduling headroom")
    ax2.set_ylim(0, 1.32)
    ax2.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax2.grid(axis="y", linestyle=":", alpha=0.5)
    ax2.legend(frameon=False, loc="upper right", fontsize=6.7, ncol=2, columnspacing=0.8)

    out = os.path.join(FIGS, "fig3_des_h2_h1.pdf")
    fig.savefig(out)
    plt.close(fig)
    print("Wrote", out)


if __name__ == "__main__":
    plot_fig1_arq_stall()
    plot_fig2_n1_transport()
    plot_fig3_des_h2_h1()
