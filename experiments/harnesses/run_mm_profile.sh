#!/usr/bin/env bash
# run_mm_profile.sh — DSoW B2 fault-injection harness (frozen interface, B6d calls this).
#
# Usage (inside the dsow contract container on the DGX box, as root):
#   run_mm_profile.sh cliff                    -- <cmd>   # 10 Mbps 60s -> 500 kbps 60s -> 20 kbps 60s -> 5 Mbps 60s
#   run_mm_profile.sh loss <P> <L> [--seed S]  -- <cmd>   # Gilbert-Elliott burst loss, avg P %, mean burst L packets
#   run_mm_profile.sh xtraffic cubic|bbr       -- <cmd>   # competing iperf3 flow sharing the shaped link
#
# Topology (B6d-verified pattern: docker mount propagation blocks `ip netns add`
# inside the contract container, so the client namespace is an `unshare -n`
# holder process and every touch goes through `nsenter`):
#   [container netns: v_srv_<N> 10.202.<N>.1  + shaped-link server side]
#        |  veth pair (created in container ns, client end moved into holder ns)
#   [client netns (unshare holder): v_cli_<N> 10.202.<N>.2, default route -> server]
#   The client <cmd> runs via `nsenter -t <holder> -n`; it reaches the shaped path
#   at $MM_DEST (the server veth IP, or the mahimahi link IP in mm-link mode).
#
# Shaping mechanisms (P_B2: "mahimahi mm-link/mm-loss where they support the
# profile, otherwise tc netem"):
#   cliff    -> mahimahi mm-link fed a generated 4-phase trace (primary),
#               tc netem rate + phase watcher (fallback; auto if mm-link fails).
#               mm-link trace units: 1 line = one 1500-byte packet opportunity
#               (README in /usr/local/share/mahimahi/traces — verified 2026-12-18).
#               This build uses __ALT_CGNAT_SPACE__, so the shell's client-facing
#               address is the peer address of its link-* tun (10.0.0.x/32); the
#               harness discovers it by polling for the NEW peer address.
#               NOTE: mm-delay/mm-loss delayshell argv quirk (A1 verify.txt):
#               `mm-delay <n> -- cmd` is broken on mahimahi HEAD (argv[2:] passed
#               verbatim); mm-link consumes `--` via getopt_long. mm-loss has no
#               Gilbert-Elliott parameterization (packet-number trace files only),
#               so the loss profile is tc netem `loss gemodel` (per program file).
#   loss     -> tc netem `loss gemodel P% r% 100% 0%` on the client veth egress
#               (probe/data direction; zero loss in the good state, 1-h=100%).
#               r = 1 - 1/L so the mean burst = L; p = pi*(1-r)/(1-pi) so the
#               stationary bad-state probability = P.
#   xtraffic -> tc netem `rate 10mbit` on both veth ends (first cliff phase as
#               "the shaped link") + harness-internal competing iperf3 (cubic|bbr).
#
# Environment (not part of the frozen interface; mm_verify.py sets these):
#   MM_SERVER_CMD  command run server-side before <cmd> (in mm-link mode it is
#                  mm-link's child, i.e. behind the shaped link; else background
#                  in the container ns). Default: "sleep 30".
#   MM_INST        integer instance id for parallel runs (default 0); names the
#                  veth pair, subnet and all scratch files.
#   MM_RT          runtime dir (default /data/results/B2_mm_profile/rt).
#   MM_DURATION    seconds, used for the xtraffic competitor (default 60).
#   MM_SHAPE       cliff mechanism override: mmlink|netem (default mmlink).
#
# Outputs (in $MM_RT): harness_<N>.meta (key=value), harness_<N>.out (log),
#   xtraffic_<cc>_<N>.json + xcomp_<cc>_<N>.{start,end,exit,err}.
# Exit status: the client <cmd>'s exit status.

set -u

usage() { echo "usage: run_mm_profile.sh cliff -- CMD | loss P L [--seed S] -- CMD | xtraffic cubic|bbr -- CMD" >&2; exit 2; }

[ $# -ge 1 ] || usage
MODE="$1"; shift

SEED=1
case "$MODE" in
  cliff) : ;;
  loss)
    [ $# -ge 2 ] || usage
    P="$1"; L="$2"; shift 2
    while [ $# -ge 2 ] && [ "$1" = "--seed" ]; do SEED="$2"; shift 2; done ;;
  xtraffic)
    [ $# -ge 1 ] || usage
    CC="$1"; shift
    case "$CC" in cubic|bbr) ;; *) usage ;; esac ;;
  *) usage ;;
esac
[ $# -ge 1 ] && [ "$1" = "--" ] || usage
shift
CLIENT_CMD="$*"
[ -n "$CLIENT_CMD" ] || usage

RT="${MM_RT:-/data/results/B2_mm_profile/rt}"
N="${MM_INST:-0}"
case "$N" in *[!0-9]*|"") echo "run_mm_profile.sh: MM_INST must be an integer" >&2; exit 2 ;; esac
DUR="${MM_DURATION:-60}"
# Default shape for `cliff` is tc netem (mm-link attempted first is opt-in via
# MM_SHAPE=mmlink): this mahimahi build meters the token BUDGET of sparse
# traces but not their pacing (20 kbps mini-trace delivered as an end-burst,
# middle-window goodput 0), so the frozen 5% per-phase bar needs netem.
SHAPE_WANT="${MM_SHAPE:-netem}"
SRVIP="10.202.$N.1"
CLIP="10.202.$N.2"
SV="v_srv_$N"; CV="v_cli_$N"
META="$RT/harness_$N.meta"
LOG="$RT/harness_$N.out"

mkdir -p "$RT"
chmod 777 "$RT" 2>/dev/null   # mm-link children run as nobody and write here
: > "$LOG"
log() { echo "[harness-$N $(date +%H:%M:%S)] $*" | tee -a "$LOG" >&2; }

# client-side helpers: v_cli_<N> lives in the client netns
tc_cli() { nsenter -t "$CPID" -n tc "$@"; }
ip_cli() { nsenter -t "$CPID" -n ip "$@"; }

# GSO/TSO/GRO off: without this, veth hands netem 64 KB super-packets and the
# `rate` limiter is a no-op (measured 137 Gbit/s through `rate 20kbit`).
# ethtool when present; otherwise cap the device GSO/GRO maxima via iproute2.
offload_off() { # $1=dev, run in current ns
  if command -v ethtool >/dev/null 2>&1; then
    ethtool -K "$1" tso off gso off gro off lro off >/dev/null 2>&1 || true
  fi
  ip link set dev "$1" gso_max_size 1500 >/dev/null 2>&1 || true
  ip link set dev "$1" gro_max_size 1500 >/dev/null 2>&1 || true
}

SHAPE_USED="none"
LINKIP=""
CPID=""; MMPID=""; SPID=""; WATCHPID=""; COMPPID=""
CLEANED=0
MM_IPTABLES_ADDED=0
# The container runs in the host network ns (--network=host) where docker sets
# FORWARD policy DROP: packets forwarded from the client netns to the mahimahi
# tun (dst 10.0.0.0/24, this build's alt-CGNAT space) and the replies need
# targeted ACCEPT rules. Netem modes use connected routes (no forwarding).
add_mm_forward_rules() {
  iptables -I FORWARD -d 10.0.0.0/24 -j ACCEPT 2>>"$LOG" \
    && iptables -I FORWARD -s 10.0.0.0/24 -j ACCEPT 2>>"$LOG" \
    && MM_IPTABLES_ADDED=1 \
    && log "iptables FORWARD ACCEPT added for 10.0.0.0/24 (host ns policy DROP)"
}
remove_mm_forward_rules() {
  [ "$MM_IPTABLES_ADDED" = 1 ] || return 0
  iptables -D FORWARD -d 10.0.0.0/24 -j ACCEPT 2>/dev/null
  iptables -D FORWARD -s 10.0.0.0/24 -j ACCEPT 2>/dev/null
  MM_IPTABLES_ADDED=0
}
cleanup() {
  [ "$CLEANED" = 1 ] && return
  CLEANED=1
  remove_mm_forward_rules
  # Server drain window: a rate-limited path (netem rate qdisc) can still hold
  # queued packets that the server should receive after <cmd> exits (cliff probe).
  DRAIN="${MM_SERVER_DRAIN:-0}"
  if [ "$DRAIN" != "0" ] && [ "$DRAIN" -gt 0 ] 2>/dev/null; then
    sleep "$DRAIN"
  fi
  [ -n "$WATCHPID" ] && kill "$WATCHPID" 2>/dev/null
  [ -n "$MMPID" ] && kill "$MMPID" 2>/dev/null
  [ -n "$SPID" ] && kill "$SPID" 2>/dev/null
  [ -n "$COMPPID" ] && kill "$COMPPID" 2>/dev/null
  [ -n "$CPID" ] && kill "$CPID" 2>/dev/null
  ip link del "$SV" 2>/dev/null
  sleep 0.3
  ip link del "$SV" 2>/dev/null   # peer may linger after the ns dies
  return 0
}
trap cleanup EXIT INT TERM

log "mode=$MODE shape_want=$SHAPE_WANT inst=$N rt=$RT"
# best-effort forwarding enablement (mahimahi requires it; host usually has it on)
if ! grep -q '^1$' /proc/sys/net/ipv4/ip_forward 2>/dev/null; then
  sysctl -w net.ipv4.ip_forward=1 >/dev/null 2>&1 || true
fi
grep -q '^1$' /proc/sys/net/ipv4/ip_forward && log "ip_forward=1" || log "WARN ip_forward not 1 (mahimahi mode will fail)"

# ---- client namespace (unshare holder; ip netns add is blocked in the container) ----
pre_clean() { ip link del "$SV" 2>/dev/null; }
pre_clean
unshare -n sleep 3600 &
CPID=$!
PARENTNS=$(readlink /proc/self/ns/net)
CHILDNS=""
for _ in $(seq 1 60); do
  CHILDNS=$(readlink "/proc/$CPID/ns/net" 2>/dev/null || true)
  [ -n "$CHILDNS" ] && [ "$CHILDNS" != "$PARENTNS" ] && break
  sleep 0.05
done
if [ -z "$CHILDNS" ] || [ "$CHILDNS" = "$PARENTNS" ]; then
  log "FAIL client netns holder never entered a new netns"; exit 3
fi
log "client netns ready pid=$CPID $CHILDNS"

ip link add "$SV" type veth peer name "$CV" || { log "FAIL veth create"; exit 3; }
ip addr add "$SRVIP/24" dev "$SV"
ip link set "$SV" up
ip link set "$CV" netns "$CPID" || { log "FAIL veth move into client ns"; exit 3; }
nsenter -t "$CPID" -n ip addr add "$CLIP/24" dev "$CV"
nsenter -t "$CPID" -n ip link set "$CV" up
nsenter -t "$CPID" -n ip link set lo up
nsenter -t "$CPID" -n ip route add default via "$SRVIP"
offload_off "$SV"
ip_cli link set dev "$CV" gso_max_size 1500 >/dev/null 2>&1 || true
ip_cli link set dev "$CV" gro_max_size 1500 >/dev/null 2>&1 || true
nsenter -t "$CPID" -n bash -c "command -v ethtool >/dev/null 2>&1 && ethtool -K $CV tso off gso off gro off lro off >/dev/null 2>&1 || true"
log "veth pair up: $SV=$SRVIP  $CV=$CLIP (client ns); offloads capped 1500"

MM_DEST="$SRVIP"

# ---- shaping ----
gen_cliff_trace() {
  # 4-phase cliff trace, units: 1 line = 1 packet (1500 B) opportunity at ms t.
  # 5 s of extra phase-4 tail so mm-link never wraps inside a 240 s run.
  python3 - "$RT/cliff_$N.trace" <<'PYGEN'
import sys
path = sys.argv[1]
rates = [10000000.0, 500000.0, 20000.0, 5000000.0]  # bits/s, 60 s each
out = []
tm = 0
for r in rates:
    n = int(round(r / 8.0 / 1500.0 * 60))
    for i in range(n):
        out.append(tm + int(i * 60000 / n))
    tm += 60000
n = int(round(rates[-1] / 8.0 / 1500.0 * 5))
for i in range(n):
    out.append(tm + int(i * 5000 / max(n, 1)))
with open(path, "w") as f:
    f.write("\n".join(str(t) for t in out) + "\n")
PYGEN
}

start_netem_cliff() {
  SHAPE_USED="netem"
  # Limits bound queue delay (netem tfifo stamps release times at ENQUEUE, so a
  # large limit at a low rate means minutes-to-hours of queue delay -> TCP
  # RTO pathology and iperf stalls).
  tc_cli qdisc replace dev "$CV" root netem limit 200 rate 10.5mbit || return 1
  tc qdisc replace dev "$SV" root netem limit 200 rate 10.5mbit || return 1
  (
    # Shaper rates are CALIBRATED (2026-12-18, empirical sweeps on this box):
    # tc netem rate counts packet overhead and bbr delivers ~95.5% of the wire
    # rate as app goodput (cubic ~85-88% + RTO collapses at tiny rates), so the
    # raw 10m/500k/20k/5m rates under-deliver every phase (worst -12%). The
    # calibrated wire rates below land iperf3-TCP (bbr) goodput at
    # 10.03 / 507 / 20.4 kbit-equivalents / 5.00 Mbps = within tolerance of the
    # frozen 10 Mbps / 500 kbps / 20 kbps / 5 Mbps targets.
    # REPLACE (not change) at each boundary flushes the stale backlog: netem
    # tfifo release times are stamped at ENQUEUE, so after a rate drop the old
    # backlog keeps trickling at the OLD rate for up to limit x spacing seconds.
    for CFG in "550kbit 40" "25.6kbit 40" "5.25mbit 200"; do
      set -- $CFG; R=$1; L=$2
      sleep 60
      tc_cli qdisc replace dev "$CV" root netem limit "$L" rate "$R" 2>/dev/null
      tc qdisc replace dev "$SV" root netem limit "$L" rate "$R" 2>/dev/null
      echo "[watcher $(date +%H:%M:%S)] rate -> $R limit=$L (qdisc replaced)"
    done
  ) >> "$LOG" 2>&1 &
  WATCHPID=$!
  log "netem cliff qdiscs on $SV,$CV; watcher pid=$WATCHPID (calibrated 10.5m@0 550k@60 25.6k@120 5.25m@180; replace at boundaries)"
  return 0
}

start_mmlink_cliff() {
  gen_cliff_trace || return 1
  TRACE="$RT/cliff_$N.trace"
  chmod 644 "$TRACE"
  # this mahimahi build is compiled with __ALT_CGNAT_SPACE__: the shell's
  # client-facing address is the PEER address of its link-* tun (10.0.0.x/32).
  # Discover the NEW peer address that appears after this mm-link starts
  # (parallel mahimahi shells allocate distinct octets via the shared pool).
  BEFORE_PEERS=$(ip -o addr show 2>/dev/null | sed -nE 's/.* peer (10\.0\.0\.[0-9]+).*/\1/p' | sort -u)
  setpriv --reuid nobody --regid nogroup --clear-groups \
    mm-link "$TRACE" "$TRACE" -- bash -c "$MM_SERVER_CMD" \
    > "$RT/mmlink_$N.out" 2>&1 &
  MMPID=$!
  for _ in $(seq 1 100); do
    for a in $(ip -o addr show 2>/dev/null | sed -nE 's/.* peer (10\.0\.0\.[0-9]+).*/\1/p' | sort -u); do
      case "$BEFORE_PEERS" in
        *"$a"*) ;;                      # pre-existing tun, not ours
        *) LINKIP="$a"; break 2 ;;
      esac
    done
    [ -n "$LINKIP" ] && break
    kill -0 "$MMPID" 2>/dev/null || { log "mm-link died during startup"; break; }
    sleep 0.1
  done
  if [ -z "$LINKIP" ]; then
    log "mm-link produced no link-tun peer address in 10 s -> falling back to netem"
    kill "$MMPID" 2>/dev/null; MMPID=""
    return 1
  fi
  SHAPE_USED="mmlink"
  MM_DEST="$LINKIP"
  add_mm_forward_rules
  log "mm-link up pid=$MMPID link_ip=$LINKIP trace=$TRACE"
  return 0
}

start_loss() {
  # Gilbert-Elliott via tc netem, zero loss in the good state (1-k = 0).
  # Semantics VERIFIED EMPIRICALLY 2026-12-18 (10%/80% gave burst 1.31 = 1/(1-0.2)
  # and loss 11.27% = p/(p+80): this kernel treats gemodel arg2 r as the
  # probability of LEAVING the bad state — opposite the tc-netem man page — so
  #   r_arg = 100/L %                 (leave prob -> mean burst L)
  #   p_arg = P*(100/L)/(100-P) %     (so stationary bad fraction = P%)
  # and (verified via tc -s qdisc show) bare decimals are parsed as PERCENT
  # values by this tc (0.10 -> "p 0.1%"), so every arg gets an explicit % suffix.
  eval "$(python3 -c "L=$L; P=$P; rp=100.0/L; pp=P*rp/(100.0-P); print('RP=%.4f GP=%.4f' % (rp, pp))")"
  tc_cli qdisc replace dev "$CV" root netem limit 100000 loss gemodel "${GP}%" "${RP}%" 100% 0% \
    || { log "FAIL loss qdisc (p=${GP}% r=${RP}%)"; exit 3; }
  log "stored qdisc: $(tc_cli -s qdisc show dev "$CV" 2>/dev/null | tr '\n' '|' )"
  SHAPE_USED="netem-loss"
  log "loss gemodel on $CV (egress): P=${P}% L=$L seed=$SEED p=${GP}% r=${RP}% 1-h=100% 1-k=0% (kernel: arg r = leave-bad prob; seed recorded only; this tc build has no gemodel seed parameter)"
}

start_xtraffic() {
  tc_cli qdisc replace dev "$CV" root netem limit 50000 rate 10mbit || exit 3
  tc qdisc replace dev "$SV" root netem limit 50000 rate 10mbit || exit 3
  SHAPE_USED="netem-xtraffic"
  log "xtraffic: rate 10mbit on both ends; competitor iperf3 -C $CC will run beside <cmd>"
}

case "$MODE" in
  cliff)
    if [ "$SHAPE_WANT" = "mmlink" ]; then
      start_mmlink_cliff || { SHAPE_WANT="netem"; start_netem_cliff || exit 3; }
    else
      start_netem_cliff || exit 3
    fi
    ;;
  loss) start_loss ;;
  xtraffic) start_xtraffic ;;
esac

# ---- server side ----
case "$MODE" in
  cliff)
    if [ "$SHAPE_USED" = "mmlink" ]; then
      # MM_SERVER_CMD is already running as mm-link's child (behind the link)
      log "server (behind mm-link, as nobody): $MM_SERVER_CMD"
      sleep 1.2   # let the server bind
    else
      bash -c "$MM_SERVER_CMD" > "$RT/server_$N.out" 2>&1 &
      SPID=$!
      sleep 1.2
      log "server pid=$SPID: $MM_SERVER_CMD"
    fi
    ;;
  *)
    bash -c "$MM_SERVER_CMD" > "$RT/server_$N.out" 2>&1 &
    SPID=$!
    sleep 1.2
    log "server pid=$SPID: $MM_SERVER_CMD"
    ;;
esac

# ---- client side ----
if [ "$MODE" = "xtraffic" ]; then
  nsenter -t "$CPID" -n bash -c \
    "date +%s.%N > '$RT/xcomp_${CC}_$N.start'; iperf3 -c $MM_DEST -p ${MM_COMP_PORT:-5202} -t $DUR -C $CC --json > '$RT/xtraffic_${CC}_$N.json' 2> '$RT/xcomp_${CC}_$N.err'; echo \$? > '$RT/xcomp_${CC}_$N.exit'; date +%s.%N > '$RT/xcomp_${CC}_$N.end'" \
    > /dev/null 2>&1 &
  COMPPID=$!
  sleep 0.7
  log "competitor launched pid=$COMPPID (iperf3 $CC, ${DUR}s, port ${MM_COMP_PORT:-5202})"
fi

T0=$(date +%s.%N)
export MM_DEST
nsenter -t "$CPID" -n bash -c "$CLIENT_CMD" > "$RT/client_$N.out" 2>&1
CEXIT=$?
T1=$(date +%s.%N)
log "final qdisc: $(tc_cli -s qdisc show dev "$CV" 2>/dev/null | tr '\n' '|')"
log "client exit=$CEXIT wall=$(echo "$T1 $T0" | awk '{printf "%.2f", $1-$2}')s dest=$MM_DEST"

if [ -n "$COMPPID" ]; then
  wait "$COMPPID" 2>/dev/null
  log "competitor finished"
fi

cat > "$META" <<EOF
mode=$MODE
inst=$N
shape_requested=$SHAPE_WANT
shape_used=$SHAPE_USED
link_ip=$LINKIP
server_ip=$SRVIP
client_ip=$CLIP
client_exit=$CEXIT
t_start=$T0
t_end=$T1
seed=$SEED
EOF

exit "$CEXIT"
