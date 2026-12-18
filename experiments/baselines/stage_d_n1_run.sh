#!/usr/bin/env bash
# B6 stage d inner driver — runs INSIDE the contract container via dgx_run.sh.
# Usage (from the box): bash ~/dsow/infra/docker/dgx_run.sh --no-gpu \
#   --name dsow-b6-stage-d -- bash /data/results/B6/n1/inner_seed1.sh 1
# Steps: build the n1_gateway binary (incremental cargo on /data), install
# aioquic into /data/results/B6/n1_py, selftest-quic (aioquic<->aioquic),
# interop-quic (quinn<->aioquic against the real gateway on loopback), then
# the full Exp N1 run for the given seed.
set -uo pipefail
SEED="${1:-1}"
R=/data/results/B6/n1
mkdir -p "$R"

echo "=== B6 stage-d inner start $(date -Is) seed=$SEED ==="

# 1) gateway binary (additive bin target of the frozen stage-a crate)
export CARGO_TARGET_DIR=/data/B6/target CARGO_HOME=/data/B6/cargo-home
cd /work/src/transport/dsow-transport || exit 3
cargo build --release --bin n1_gateway -j12 >"$R/gateway_build.out" 2>&1
BUILD_EXIT=$?
echo "GATEWAY_BUILD_EXIT=$BUILD_EXIT"
tail -3 "$R/gateway_build.out"
[ "$BUILD_EXIT" -ne 0 ] && { echo "INNER_FAILED gateway build"; exit 3; }
BIN=/data/B6/target/release/n1_gateway
ls -la "$BIN" || { echo "INNER_FAILED no binary"; exit 3; }

# 2) aioquic into /data/results/B6/n1_py (image untouched)
if ! PYTHONPATH=/data/results/B6/n1_py python3 -c "import aioquic" 2>/dev/null; then
  pip3 install -q --target /data/results/B6/n1_py aioquic >"$R/aioquic_install.out" 2>&1
  echo "AIOQUIC_INSTALL_EXIT=$?"
  tail -2 "$R/aioquic_install.out"
fi
PYTHONPATH=/data/results/B6/n1_py python3 - <<'PYEOF'
import aioquic, sys
print("AIOQUIC_VERSION", getattr(aioquic, "__version__", "unknown"),
      "python", sys.version.split()[0])
PYEOF
echo "AIOQUIC_IMPORT_EXIT=$?"

# 3) selftest-quic (aioquic server + QuicMoqTransport client, loopback)
PYTHONPATH=/data/results/B6/n1_py:/work/src/client \
  python3 /work/experiments/harnesses/exp_n1_congestion.py selftest-quic \
  --port 7995 --cert-dir /data/results/B6/n1/certs
SELFTEST_EXIT=$?
echo "SELFTEST_QUIC_EXIT=$SELFTEST_EXIT"
[ "$SELFTEST_EXIT" -ne 0 ] && { echo "INNER_FAILED selftest"; exit 4; }

# 4) interop-quic against the real Rust gateway (loopback)
"$BIN" --bind 127.0.0.1:7910 --duration-s 60 >"$R/gateway_interop_out.txt" 2>&1 &
GW_PID=$!
sleep 1
PYTHONPATH=/data/results/B6/n1_py:/work/src/client \
  python3 /work/experiments/harnesses/exp_n1_congestion.py interop-quic \
  --host 127.0.0.1 --port 7910 --wait-s 10
INTEROP_EXIT=$?
echo "INTEROP_QUIC_EXIT=$INTEROP_EXIT"
kill "$GW_PID" 2>/dev/null; wait "$GW_PID" 2>/dev/null
grep -E "N1_GATEWAY_(READY|FINAL)" "$R/gateway_interop_out.txt"
[ "$INTEROP_EXIT" -ne 0 ] && { echo "INNER_FAILED interop"; exit 5; }

# 5) full Exp N1 run for this seed
PYTHONPATH=/data/results/B6/n1_py:/work/src/client \
  python3 /work/experiments/harnesses/exp_n1_congestion.py run \
  --seed "$SEED" --transports ws,webrtc,moq \
  --results-dir /data/results/B6/n1 \
  --csv /data/results/B6/n1/exp_n1_congestion.csv
RUN_EXIT=$?
echo "N1_RUN_EXIT=$RUN_EXIT"
echo "=== B6 stage-d inner end $(date -Is) ==="
exit "$RUN_EXIT"
