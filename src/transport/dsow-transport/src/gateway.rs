//! Gateway: terminates QUIC sessions and applies the frozen stream-class
//! policy. Published objects (one unidirectional stream per object) are
//! relayed back on the session's subscriber side:
//! - P0 / P1: FIFO, never shed — objects queue while egress is stalled and
//!   flush in order when it reopens.
//! - P2: newest-only. The freshest frame owns the single in-flight outbound
//!   stream; a superseded frame, or a frame whose staleness window
//!   (`GatewayConfig::p2_stale_after`, measured from gateway arrival) has
//!   lapsed at egress, is abandoned through `RESET_STREAM` with
//!   [`SHED_RESET_CODE`].
//!
//! Control datagrams (see [`ControlDatagram`]) carry RTT/jitter telemetry
//! (PING/PONG with an RFC 3550-style estimator), monotonic `PlaybackAck`
//! (violations counted), `BargeIn`, and the `StallInject`/`StallDone` pair
//! used by the frozen shedding test to hold egress for a fixed duration.

use std::error::Error;
use std::fmt;
use std::net::SocketAddr;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use bytes::Bytes;
use quinn::{Connection, Endpoint, RecvStream, SendStream, VarInt};
use tokio::sync::mpsc::{UnboundedReceiver, UnboundedSender, unbounded_channel};
use tokio::sync::watch;
use tokio::time::Instant;

use crate::certs;
use crate::{
    CLASS_P0, CLASS_P1, CLASS_P2, ControlDatagram, HEADER_LEN, ObjectHeader, SHED_RESET_CODE,
    unix_now_ns,
};

/// Inbound object payload sanity cap.
pub const MAX_OBJECT_BYTES: u32 = 1 << 20; // 1 MiB

// ---------------------------------------------------------------- metrics

/// Gateway-wide counters (atomics; one session in the frozen test).
#[derive(Default)]
pub struct GatewayMetrics {
    pub connections: AtomicU64,
    pub p0_in: AtomicU64,
    pub p1_in: AtomicU64,
    pub p2_in: AtomicU64,
    pub p0_out: AtomicU64,
    pub p1_out: AtomicU64,
    pub p2_out: AtomicU64,
    /// P2 frames abandoned via RESET_STREAM (superseded or stale).
    pub p2_sheds: AtomicU64,
    /// Monotonic PlaybackAcks accepted.
    pub acks: AtomicU64,
    /// PlaybackAcks that regressed (non-monotonic) per track.
    pub ack_violations: AtomicU64,
    pub barge_ins: AtomicU64,
    /// Client PINGs received (answered with PONG).
    pub pings_in: AtomicU64,
    /// Client PONGs received (answers to the gateway's own PINGs).
    pub pongs_in: AtomicU64,
    /// Stall windows served.
    pub stalls: AtomicU64,
    /// Stall windows that ran to completion (STALL_DONE sent).
    pub stall_dones: AtomicU64,
    /// Undecodable datagrams received.
    pub bad_datagrams: AtomicU64,
    rtt: std::sync::Mutex<RttState>,
}

#[derive(Default)]
struct RttState {
    rtt_us: f64,
    jitter_us: f64,
    prev_delta: Option<f64>,
}

/// Point-in-time copy of [`GatewayMetrics`].
#[derive(Debug, Clone, Copy)]
pub struct GatewayMetricsSnapshot {
    pub connections: u64,
    pub p0_in: u64,
    pub p1_in: u64,
    pub p2_in: u64,
    pub p0_out: u64,
    pub p1_out: u64,
    pub p2_out: u64,
    pub p2_sheds: u64,
    pub acks: u64,
    pub ack_violations: u64,
    pub barge_ins: u64,
    pub pings_in: u64,
    pub pongs_in: u64,
    pub stalls: u64,
    pub stall_dones: u64,
    pub bad_datagrams: u64,
    /// Gateway-side RTT estimate (us), EWMA over PONGs.
    pub rtt_us: f64,
    /// Gateway-side jitter estimate (us), RFC 3550-style.
    pub jitter_us: f64,
}

impl GatewayMetrics {
    pub fn snapshot(&self) -> GatewayMetricsSnapshot {
        let n = |a: &AtomicU64| a.load(Ordering::Relaxed);
        let rtt = self.rtt.lock().expect("rtt state lock");
        GatewayMetricsSnapshot {
            connections: n(&self.connections),
            p0_in: n(&self.p0_in),
            p1_in: n(&self.p1_in),
            p2_in: n(&self.p2_in),
            p0_out: n(&self.p0_out),
            p1_out: n(&self.p1_out),
            p2_out: n(&self.p2_out),
            p2_sheds: n(&self.p2_sheds),
            acks: n(&self.acks),
            ack_violations: n(&self.ack_violations),
            barge_ins: n(&self.barge_ins),
            pings_in: n(&self.pings_in),
            pongs_in: n(&self.pongs_in),
            stalls: n(&self.stalls),
            stall_dones: n(&self.stall_dones),
            bad_datagrams: n(&self.bad_datagrams),
            rtt_us: rtt.rtt_us,
            jitter_us: rtt.jitter_us,
        }
    }

    fn note_pong(&self, t_send_ns: u64) {
        let rtt_us = (unix_now_ns().saturating_sub(t_send_ns)) as f64 / 1_000.0;
        let mut s = self.rtt.lock().expect("rtt state lock");
        if s.rtt_us == 0.0 {
            s.rtt_us = rtt_us;
            s.prev_delta = None;
        } else {
            s.rtt_us += (rtt_us - s.rtt_us) / 8.0;
            let delta = (rtt_us - s.rtt_us).abs();
            match s.prev_delta {
                Some(prev) => s.jitter_us += (delta - prev) / 16.0,
                None => s.jitter_us = delta / 2.0,
            }
            s.prev_delta = Some(delta);
        }
    }
}

impl fmt::Display for GatewayMetricsSnapshot {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "conns={} p0_in={} p0_out={} p1_in={} p1_out={} p2_in={} p2_out={} p2_sheds={} \
             acks={} ack_violations={} barge_ins={} pings_in={} pongs_in={} stalls={} \
             stall_dones={} bad_datagrams={} rtt_us={:.1} jitter_us={:.1}",
            self.connections, self.p0_in, self.p0_out, self.p1_in, self.p1_out, self.p2_in,
            self.p2_out, self.p2_sheds, self.acks, self.ack_violations, self.barge_ins,
            self.pings_in, self.pongs_in, self.stalls, self.stall_dones, self.bad_datagrams,
            self.rtt_us, self.jitter_us
        )
    }
}

// ---------------------------------------------------------------- gate

/// Egress stall gate: while closed, every relay parks before writing and
/// flushes FIFO on reopen (P0/P1) or sheds stale frames (P2).
pub struct Gate {
    open: watch::Sender<bool>,
    _keep: watch::Receiver<bool>,
}

impl Gate {
    pub fn new() -> Self {
        let (tx, rx) = watch::channel(true);
        Self { open: tx, _keep: rx }
    }

    /// Resolve when the gate is open (returns immediately if already open).
    pub async fn wait_open(&self) {
        let mut rx = self.open.subscribe();
        while !*rx.borrow_and_update() {
            if rx.changed().await.is_err() {
                return;
            }
        }
    }

    /// Close the gate, hold for `dur`, reopen.
    pub async fn close_for(&self, dur: Duration) {
        let _ = self.open.send(false);
        tokio::time::sleep(dur).await;
        let _ = self.open.send(true);
    }

    pub fn is_open(&self) -> bool {
        *self.open.borrow()
    }
}

impl Default for Gate {
    fn default() -> Self {
        Self::new()
    }
}

// ---------------------------------------------------------------- config

/// Gateway configuration.
#[derive(Debug, Clone)]
pub struct GatewayConfig {
    pub bind_addr: SocketAddr,
    /// Isochronous tick period (frozen test profile: 80 ms for 160 B / 80 ms).
    pub tick_period: Duration,
    /// P2 staleness window measured from gateway arrival: a P2 frame still
    /// gated at egress when `arrived + p2_stale_after` has lapsed is shed.
    pub p2_stale_after: Duration,
    /// Period of gateway->client RTT/jitter telemetry pings.
    pub telemetry_interval: Duration,
}

impl Default for GatewayConfig {
    fn default() -> Self {
        Self {
            bind_addr: SocketAddr::from(([127, 0, 0, 1], 0)),
            tick_period: Duration::from_millis(80),
            p2_stale_after: Duration::from_millis(80),
            telemetry_interval: Duration::from_millis(100),
        }
    }
}

// ---------------------------------------------------------------- gateway

/// Bound gateway; `run` it to serve sessions until the endpoint is closed.
pub struct Gateway {
    endpoint: Endpoint,
    config: GatewayConfig,
    metrics: Arc<GatewayMetrics>,
    local_addr: SocketAddr,
}

/// Errors from [`Gateway::bind`].
#[derive(Debug)]
pub enum BindError {
    Tls(Box<dyn Error + Send + Sync>),
    Io(std::io::Error),
}

impl fmt::Display for BindError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            BindError::Tls(e) => write!(f, "gateway TLS config: {e}"),
            BindError::Io(e) => write!(f, "gateway bind: {e}"),
        }
    }
}

impl Error for BindError {}

impl From<std::io::Error> for BindError {
    fn from(e: std::io::Error) -> Self {
        BindError::Io(e)
    }
}

impl Gateway {
    /// Bind the QUIC endpoint on an ephemeral port by default.
    pub fn bind(config: GatewayConfig) -> Result<Self, BindError> {
        let server_config = certs::server_config().map_err(BindError::Tls)?;
        let endpoint = Endpoint::server(server_config, config.bind_addr)?;
        let local_addr = endpoint.local_addr()?;
        Ok(Self {
            endpoint,
            config,
            metrics: Arc::new(GatewayMetrics::default()),
            local_addr,
        })
    }

    /// The bound address (ephemeral port resolved).
    pub fn local_addr(&self) -> SocketAddr {
        self.local_addr
    }

    /// Shared counters handle.
    pub fn metrics(&self) -> Arc<GatewayMetrics> {
        self.metrics.clone()
    }

    /// Accept loop; consumes the gateway and serves until the endpoint drops.
    pub async fn run(self) {
        while let Some(incoming) = self.endpoint.accept().await {
            match incoming.await {
                Ok(conn) => {
                    self.metrics.connections.fetch_add(1, Ordering::Relaxed);
                    tokio::spawn(handle_session(conn, self.config.clone(), self.metrics.clone()));
                }
                Err(_) => continue,
            }
        }
    }
}

// ---------------------------------------------------------------- session

#[derive(Debug, Clone, Copy)]
struct Inbound {
    header: ObjectHeader,
    arrived: Instant,
}

async fn handle_session(conn: Connection, config: GatewayConfig, metrics: Arc<GatewayMetrics>) {
    let gate = Arc::new(Gate::new());
    let (p0_tx, p0_rx) = unbounded_channel::<(Inbound, Bytes)>();
    let (p1_tx, p1_rx) = unbounded_channel::<(Inbound, Bytes)>();
    let (p2_tx, p2_rx) = unbounded_channel::<(Inbound, Bytes)>();

    tokio::spawn(fifo_relay(p0_rx, conn.clone(), gate.clone(), metrics.clone(), CLASS_P0));
    tokio::spawn(fifo_relay(p1_rx, conn.clone(), gate.clone(), metrics.clone(), CLASS_P1));
    tokio::spawn(p2_relay(p2_rx, conn.clone(), gate.clone(), config.clone(), metrics.clone()));
    tokio::spawn(telemetry_pinger(conn.clone(), config.telemetry_interval));

    let last_ack = Arc::new(std::sync::Mutex::new(u64::MAX));
    tokio::join!(
        inbound_streams(conn.clone(), p0_tx, p1_tx, p2_tx, metrics.clone()),
        datagrams(conn, gate, metrics.clone(), last_ack),
    );
}

async fn inbound_streams(
    conn: Connection,
    p0: UnboundedSender<(Inbound, Bytes)>,
    p1: UnboundedSender<(Inbound, Bytes)>,
    p2: UnboundedSender<(Inbound, Bytes)>,
    metrics: Arc<GatewayMetrics>,
) {
    loop {
        match conn.accept_uni().await {
            Ok(rs) => {
                tokio::spawn(read_inbound(rs, p0.clone(), p1.clone(), p2.clone(), metrics.clone()));
            }
            Err(_) => break,
        }
    }
}

async fn read_inbound(
    mut rs: RecvStream,
    p0: UnboundedSender<(Inbound, Bytes)>,
    p1: UnboundedSender<(Inbound, Bytes)>,
    p2: UnboundedSender<(Inbound, Bytes)>,
    metrics: Arc<GatewayMetrics>,
) {
    let mut hdr_buf = [0u8; HEADER_LEN];
    if rs.read_exact(&mut hdr_buf).await.is_err() {
        return;
    }
    let header = match ObjectHeader::decode(&hdr_buf) {
        Ok(h) => h,
        Err(_) => {
            metrics.bad_datagrams.fetch_add(1, Ordering::Relaxed);
            return;
        }
    };
    let mut payload = vec![0u8; header.payload_len as usize];
    if rs.read_exact(&mut payload).await.is_err() {
        return;
    }
    let inbound = Inbound { header, arrived: Instant::now() };
    let payload = Bytes::from(payload);
    let sent = match header.class {
        CLASS_P0 => {
            metrics.p0_in.fetch_add(1, Ordering::Relaxed);
            p0.send((inbound, payload))
        }
        CLASS_P1 => {
            metrics.p1_in.fetch_add(1, Ordering::Relaxed);
            p1.send((inbound, payload))
        }
        CLASS_P2 => {
            metrics.p2_in.fetch_add(1, Ordering::Relaxed);
            p2.send((inbound, payload))
        }
        _ => return,
    };
    let _ = sent; // channel closed only when the relays are gone (session dead)
}

async fn datagrams(
    conn: Connection,
    gate: Arc<Gate>,
    metrics: Arc<GatewayMetrics>,
    last_ack: Arc<std::sync::Mutex<u64>>,
) {
    loop {
        match conn.read_datagram().await {
            Ok(bytes) => handle_datagram(&conn, &gate, &metrics, &last_ack, bytes).await,
            Err(_) => break,
        }
    }
}

async fn handle_datagram(
    conn: &Connection,
    gate: &Arc<Gate>,
    metrics: &Arc<GatewayMetrics>,
    last_ack: &Arc<std::sync::Mutex<u64>>,
    bytes: Bytes,
) {
    let dg = match ControlDatagram::decode(&bytes) {
        Ok(d) => d,
        Err(_) => {
            metrics.bad_datagrams.fetch_add(1, Ordering::Relaxed);
            return;
        }
    };
    match dg {
        ControlDatagram::Ping { t_send_ns } => {
            metrics.pings_in.fetch_add(1, Ordering::Relaxed);
            let _ = conn.send_datagram(
                ControlDatagram::Pong { t_send_ns, t_recv_ns: unix_now_ns() }.encode(),
            );
        }
        ControlDatagram::Pong { t_send_ns, .. } => {
            metrics.pongs_in.fetch_add(1, Ordering::Relaxed);
            metrics.note_pong(t_send_ns);
        }
        ControlDatagram::BargeIn { seq: _, t_ns: _ } => {
            metrics.barge_ins.fetch_add(1, Ordering::Relaxed);
        }
        ControlDatagram::PlaybackAck { tick_seq, t_played_ns: _ } => {
            let mut last = last_ack.lock().expect("ack watermark lock");
            if *last != u64::MAX && tick_seq <= *last {
                metrics.ack_violations.fetch_add(1, Ordering::Relaxed);
            } else {
                *last = tick_seq;
                metrics.acks.fetch_add(1, Ordering::Relaxed);
            }
        }
        ControlDatagram::StallInject { duration_ms } => {
            metrics.stalls.fetch_add(1, Ordering::Relaxed);
            let gate = gate.clone();
            let conn = conn.clone();
            let metrics = metrics.clone();
            tokio::spawn(async move {
                gate.close_for(Duration::from_millis(u64::from(duration_ms))).await;
                metrics.stall_dones.fetch_add(1, Ordering::Relaxed);
                let _ = conn.send_datagram(ControlDatagram::StallDone { duration_ms }.encode());
            });
        }
        ControlDatagram::StallDone { .. } => {
            // Gateway-internal type; unexpected from a client.
            metrics.bad_datagrams.fetch_add(1, Ordering::Relaxed);
        }
    }
}

async fn telemetry_pinger(conn: Connection, interval: Duration) {
    loop {
        tokio::time::sleep(interval).await;
        let ping = ControlDatagram::Ping { t_send_ns: unix_now_ns() }.encode();
        if conn.send_datagram(ping).is_err() {
            break;
        }
    }
}

// ---------------------------------------------------------------- relays

async fn open_and_write_header(
    conn: &Connection,
    header: &ObjectHeader,
) -> Result<SendStream, quinn::ConnectionError> {
    let mut s = conn.open_uni().await?;
    let mut hdr_buf = [0u8; HEADER_LEN];
    header.encode(&mut hdr_buf);
    // A header write only fails on a dead stream/connection; treat like a
    // failed open so the relay keeps draining.
    if s.write_all(&hdr_buf).await.is_err() {
        return Err(quinn::ConnectionError::LocallyClosed);
    }
    Ok(s)
}

/// P0/P1 relay: strict FIFO, never shed. Objects park on the gate while
/// egress is stalled and flush in order on reopen.
async fn fifo_relay(
    mut rx: UnboundedReceiver<(Inbound, Bytes)>,
    conn: Connection,
    gate: Arc<Gate>,
    metrics: Arc<GatewayMetrics>,
    class: u8,
) {
    while let Some((inbound, payload)) = rx.recv().await {
        gate.wait_open().await;
        match open_and_write_header(&conn, &inbound.header).await {
            Ok(mut s) => {
                if s.write_all(&payload).await.is_ok() {
                    let _ = s.finish();
                    if class == CLASS_P0 {
                        metrics.p0_out.fetch_add(1, Ordering::Relaxed);
                    } else {
                        metrics.p1_out.fetch_add(1, Ordering::Relaxed);
                    }
                }
            }
            Err(_) => break,
        }
    }
}

/// P2 relay: newest-only with stale-frame shedding through RESET_STREAM.
///
/// The freshest frame owns the single in-flight outbound stream (its header
/// goes on the wire immediately, so a shed is a real RESET_STREAM of an
/// in-flight stream). Two shed paths:
/// 1. a newer frame arrives while the gate holds egress -> the current frame
///    is reset as superseded;
/// 2. on egress reopen, if the frame's staleness window
///    (`arrived + p2_stale_after`) has lapsed -> reset as stale.
async fn p2_relay(
    mut rx: UnboundedReceiver<(Inbound, Bytes)>,
    conn: Connection,
    gate: Arc<Gate>,
    config: GatewayConfig,
    metrics: Arc<GatewayMetrics>,
) {
    enum Ev {
        GateOpen,
        Next(Option<(Inbound, Bytes)>),
    }

    enum Phase {
        Idle,
        Fresh {
            payload: Bytes,
            stream: SendStream,
            stale_at: Instant,
        },
    }

    let shed_code = VarInt::from_u64(SHED_RESET_CODE).expect("shed code fits VarInt");

    let mut phase = Phase::Idle;
    loop {
        phase = match phase {
            Phase::Idle => match rx.recv().await {
                Some((inbound, payload)) => {
                    match open_and_write_header(&conn, &inbound.header).await {
                        Ok(stream) => Phase::Fresh {
                            stale_at: inbound.arrived + config.p2_stale_after,
                            payload,
                            stream,
                        },
                        Err(_) => break,
                    }
                }
                None => break,
            },
            Phase::Fresh { payload, mut stream, stale_at } => {
                let ev = tokio::select! {
                    biased;
                    _ = gate.wait_open() => Ev::GateOpen,
                    next = rx.recv() => Ev::Next(next),
                };
                match ev {
                    Ev::Next(Some((next_inbound, next_payload))) => {
                        // Superseded while egress held: shed through RESET_STREAM.
                        let _ = stream.reset(shed_code);
                        metrics.p2_sheds.fetch_add(1, Ordering::Relaxed);
                        match open_and_write_header(&conn, &next_inbound.header).await {
                            Ok(new_stream) => Phase::Fresh {
                                stale_at: next_inbound.arrived + config.p2_stale_after,
                                payload: next_payload,
                                stream: new_stream,
                            },
                            Err(_) => break,
                        }
                    }
                    Ev::Next(None) => {
                        let _ = stream.reset(shed_code);
                        break;
                    }
                    Ev::GateOpen => {
                        if Instant::now() >= stale_at {
                            // Stale at egress: shed through RESET_STREAM.
                            let _ = stream.reset(shed_code);
                            metrics.p2_sheds.fetch_add(1, Ordering::Relaxed);
                        } else if stream.write_all(&payload).await.is_ok() {
                            let _ = stream.finish();
                            metrics.p2_out.fetch_add(1, Ordering::Relaxed);
                        }
                        Phase::Idle
                    }
                }
            }
        };
    }
}
