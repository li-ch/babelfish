#!/usr/bin/env bash
# B6 stage c — LK-UP driver (runs INSIDE the contract container, --no-gpu).
#   bash ~/dsow/infra/docker/dgx_run.sh --no-gpu --name dsow-b6-stage-c-lk \
#     -- bash /work/experiments/baselines/stage_c_lk_run.sh
# Research R3 (cap 90 min): probe (1) livekit python wheels for
# linux-aarch64 via TUNA, (2) the LiveKit server arm64 binary via GitHub.
# Any failure below prints its exact error and exits nonzero ->
# LK-UNAVAILABLE (never substitute another WebRTC stack).
set -uo pipefail
RES=/data/results/B6
LK_PY=$RES/lk_py
BIN_DIR=$RES/lk_bin
PY=python3
mkdir -p "$RES" "$LK_PY" "$BIN_DIR"
TUNA=https://pypi.tuna.tsinghua.edu.cn/simple

echo "== stage c lk: research R3 start =="
date -Is

echo "== stage c lk: [1/3] livekit python wheels (linux-aarch64) =="
if ! PYTHONPATH="$LK_PY" $PY -c 'import livekit.rtc, livekit.api' 2>/dev/null; then
  # the `livekit` metapackage ships rtc only; livekit-api (pure python)
  # provides the AccessToken/VideoGrants used for dev-mode tokens
  $PY -m pip install -q --target "$LK_PY" -i "$TUNA" 'livekit' 'livekit-api' 2>&1 \
      | tail -5
  if ! PYTHONPATH="$LK_PY" $PY -c 'import livekit.rtc, livekit.api' 2>/dev/null; then
    echo LK_PIP_FAIL
    PYTHONPATH="$LK_PY" $PY -c 'import livekit.rtc' 2>&1 | tail -3
    date -Is
    exit 4
  fi
fi
PYTHONPATH="$LK_PY" $PY -c 'import livekit.rtc, livekit.api; \
    print("livekit-rtc", getattr(livekit.rtc, "__version__", "?"))'

echo "== stage c lk: [2/3] LiveKit server arm64 binary (GitHub) =="
curl -sL --max-time 60 https://api.github.com/repos/livekit/livekit/releases/latest \
    -o "$BIN_DIR/release.json"
MAP=$(python3 - "$BIN_DIR/release.json" <<'PYEOF'
import json, sys
try:
    j = json.load(open(sys.argv[1]))
except Exception as exc:
    print(f"PARSE_ERROR {exc}")
    sys.exit(0)
print("TAG", j.get("tag_name", "?"))
for a in j.get("assets", []):
    n = a.get("name", "")
    if ("checksum" in n or "sha256" in n):
        continue
    if "linux" in n and ("arm64" in n or "aarch64" in n) and n.endswith(".tar.gz"):
        print("URL", a["browser_download_url"])
        break
PYEOF
)
TAG=$(printf '%s\n' "$MAP" | awk '$1=="TAG"{print $2}')
URL=$(printf '%s\n' "$MAP" | awk '$1=="URL"{print $2}')
echo "LK_RELEASE_TAG=$TAG"
if [ -z "$URL" ]; then
  echo LK_BINARY_UNAVAILABLE "no linux arm64 .tar.gz asset in latest release"
  date -Is
  exit 5
fi
echo "LK_BINARY_URL=$URL"
curl -sL --max-time 600 -o "$BIN_DIR/lk_server.tgz" "$URL" \
    || { echo LK_BINARY_DOWNLOAD_FAIL; date -Is; exit 6; }
tar -xzf "$BIN_DIR/lk_server.tgz" -C "$BIN_DIR" \
    || { echo LK_BINARY_EXTRACT_FAIL; date -Is; exit 6; }
SERVER=$(find "$BIN_DIR" -maxdepth 2 -type f -name 'livekit-server' | head -1)
[ -n "$SERVER" ] || SERVER=$(find "$BIN_DIR" -maxdepth 2 -type f -executable | grep -v '\.tgz' | head -1)
if [ -z "$SERVER" ]; then
  echo LK_BINARY_MISSING_AFTER_EXTRACT
  date -Is
  exit 6
fi
chmod +x "$SERVER"
"$SERVER" --version || true

echo "== stage c lk: [3/3] headless pub/sub exchange =="
date -Is
PORT=7880
# v1.14.x: address flag is --bind (no --listen/--port); HTTP port defaults
# to 7880 and --dev defaults the dev-mode keypair devkey:secret
"$SERVER" --dev --bind 0.0.0.0 \
    > "$RES/c_lk_server.out" 2>&1 &
SRV_PID=$!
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
  echo LK_SERVER_NOT_READY
  cat "$RES/c_lk_server.out"
  kill "$SRV_PID" 2>/dev/null
  date -Is
  exit 7
fi

export LK_PY_PATH="$LK_PY"
PYTHONPATH="$LK_PY" $PY /work/experiments/baselines/lk_exchange.py \
    --url ws://127.0.0.1:$PORT --room b6c --duration-s 10 \
    --out "$RES/c_lk_summary.json" 2>&1 | tee "$RES/c_lk_exchange.out"
RC=${PIPESTATUS[0]}

kill "$SRV_PID" 2>/dev/null
date -Is
echo "== stage c lk: research R3 end =="
echo LK_EXIT=$RC
exit "$RC"
