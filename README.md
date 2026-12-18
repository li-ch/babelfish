# BabelFish

**BabelFish** is an open-source, serving-engine-agnostic decoupled QUIC transport relay, client-side adaptive playout buffer, and WAN evaluation harness for full-duplex multimodal serving.

This repository accompanies the arXiv paper:

> **BabelFish: Decoupled Transport and Buffering for Full-Duplex Multimodal Serving Over Real WANs**
> Li Chen, Harnets.ai, 2026.

## Overview

Full-duplex speech-vision models (e.g., Moshi, Qwen3-Omni, Higgs Audio) and real-time voice-vision agents (e.g., OpenAI Skydive and its open-source reverse-engineered Freefall clients) combine hard 80 ms to 160 ms isochronous audio playout deadlines with asymmetric multimodal bursts (160 B audio latents alongside 96 KB video frames) and mid-utterance user barge-ins.

BabelFish implements a clean, modular decoupled architecture built from standard QUIC primitives and client-side playout control without modifying GPU serving engines:

1. **Unreliable audio delivery without ARQ**: eliminates the 92.82% playout deadline-miss cascades caused by reliable byte-stream retransmission under non-zero packet loss.
2. **Stream-per-object QUIC relay (`src/transport/dsow-transport`)**: Rust/Quinn relay mapping audio (`P0`), text/tool (`P1`), and video (`P2`) objects onto independent unidirectional QUIC streams with datagram control messages (`Ping`, `Pong`, `PlaybackAck`, `BargeIn`) and an application-level 200 ms stall gate.
3. **Client-side reactive playout buffer (`src/controller/adaptive_buffer.py`)**: computes `B*(t) = clip(z * sqrt(sigma_net^2 + sigma_gpu^2) - lam * p_barge * C_waste, B_min, B_max)` paired with immediate local playout flush on user barge-in.

Our evaluation shows both where BabelFish succeeds (ARQ removal, clean 10 Mbps links, isolated 200 ms stalls) and where decoupled designs break down (post-cliff congestion lockup under real Mahimahi bandwidth cliffs, and structurally inert client-side reactive buffering under realistic WAN jitter).

## Repository Layout

```
babelfish/
├── src/
│   ├── transport/dsow-transport/   # Rust (quinn) decoupled QUIC relay & tests
│   ├── client/                     # Isochronous emulated client & transport adapters
│   └── controller/                 # Client-side reactive adaptive playout buffer (B*)
├── experiments/
│   ├── baselines/                  # WebSockets and LiveKit WebRTC baseline runners
│   ├── harnesses/                  # WAN probe, Mahimahi verification, Exp N1 & N2 harnesses
│   ├── traces/w0/                  # Live campus Wi-Fi RTT probe traces (80 ms & 160 ms)
│   └── results/                    # Committed CSV measurement results used in the paper
├── sim/
│   └── calibration/                # Real-model barge-in logit extraction script
└── scripts/
    └── plot_paper_figures.py       # Reproduces Figures 1, 2, and 3 from experiments/results/
```

## Quick Start

### 1. Run Python Unit Tests

```bash
python3 -m pytest src/controller/test_adaptive_buffer.py src/client/test_emulated_client.py
```

### 2. Build and Test the Rust QUIC Relay

```bash
cd src/transport/dsow-transport
cargo test
```

### 3. Reproduce Paper Figures

```bash
python3 scripts/plot_paper_figures.py
```

Generated PDFs are written to `figs/` (`fig1_arq_stall.pdf`, `fig2_n1_transport_cliff.pdf`, `fig3_des_h2_h1.pdf`).

## License

MIT License. See [LICENSE](LICENSE).
