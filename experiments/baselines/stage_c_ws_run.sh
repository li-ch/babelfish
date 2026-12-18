#!/usr/bin/env bash
# B6 stage c — WS-UP driver (runs INSIDE the contract container, --no-gpu).
#   bash ~/dsow/infra/docker/dgx_run.sh --no-gpu --name dsow-b6-stage-c-ws \
#     -- bash /work/experiments/baselines/stage_c_ws_run.sh
# Deps: the `websockets` package (pinned 12.0) installed into
# /data/results/B6/ws_py (--target, image site-packages untouched).
set -uo pipefail
RES=/data/results/B6
WS_PY=$RES/ws_py
PY=python3
mkdir -p "$RES"
export PYTHONPATH="$WS_PY"

echo "== stage c ws: websockets package =="
date -Is
if ! $PY -c 'import websockets' 2>/dev/null; then
  $PY -m pip install -q --target "$WS_PY" \
      -i https://pypi.tuna.tsinghua.edu.cn/simple 'websockets==12.0' \
      || { echo WS_PIP_FAIL; exit 4; }
fi
$PY -c 'import websockets; print("websockets", websockets.__version__)'

PORT=7881
$PY /work/experiments/baselines/ws_relay.py --host 0.0.0.0 --port $PORT \
    > "$RES/c_ws_relay.out" 2>&1 &
RELAY_PID=$!

UP=0
for _ in $(seq 1 60); do
  if $PY - "$PORT" <<'PYEOF'
import socket, sys
s = socket.socket(); s.settimeout(1.0)
try:
    s.connect(("127.0.0.1", int(sys.argv[1])))
except OSError:
    sys.exit(1)
finally:
    s.close()
PYEOF
  then UP=1; break; fi
  sleep 0.5
done
if [ "$UP" != 1 ]; then
  echo WS_RELAY_NOT_READY
  cat "$RES/c_ws_relay.out"
  kill "$RELAY_PID" 2>/dev/null
  exit 5
fi

echo "== stage c ws: 30 s loopback exchange =="
date -Is
$PY /work/experiments/baselines/run_ws_loopback.py \
    --pub-url ws://127.0.0.1:$PORT/pub --sub-url ws://127.0.0.1:$PORT/sub \
    --duration-ms 30000 --tail-ms 1000 \
    --out "$RES/c_ws_summary.json" 2>&1 | tee "$RES/c_ws_loopback.out"
RC=${PIPESTATUS[0]}

kill "$RELAY_PID" 2>/dev/null
date -Is
echo WS_EXIT=$RC
exit "$RC"
