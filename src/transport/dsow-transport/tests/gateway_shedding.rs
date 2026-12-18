//! Frozen stage-a proof for P_B6_transport.md (DGX plan Step 6).
//!
//! Test 1 (readout `T-SHED`): a `#[tokio::test]` in which the gateway and a
//! test client exchange P0 and P2 streams for 10 s — P0 audio latents
//! (160 B / 80 ms) and P2 video (12 KB bursts every 6th tick) — a 200 ms
//! stall is induced via the gateway's `StallInject` control datagram, and P2
//! sheds its stale frames through `RESET_STREAM` while P0 flushes FIFO with
//! no loss. The isochronous receiver plays P0 ticks at
//! `t0 + (tick_seq + B) * tick_period` (lookahead B = 2 ticks) and sends a
//! monotonic `PlaybackAck` per played tick.
//!
//! Test 2: P1 (text/tool) objects relay FIFO through the same gateway.
//!
//! Timeline of test 1 (t0 = after connect):
//!   t0+0.00s  first P0 tick (i=0) + first P2 burst (i%6==0)
//!   t0+2.00s  barge-in control datagram
//!   t0+4.31s  StallInject{200 ms} -> gateway egress held [4.31s, 4.51s)
//!   t0+4.32s  P2 frame i=54 arrives inside the stall; its staleness window
//!             (arrived + 80 ms = ~4.40s) lapses before egress reopens at
//!             ~4.51s -> exactly one shed through RESET_STREAM
//!   t0+9.92s  last P0 tick (i=124), played at t0+10.08s
//!   t0+10.8s  exchange window ends; counters joined and asserted

use std::net::SocketAddr;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Duration;

use dsow_transport::{
    CLASS_P0, CLASS_P1, CLASS_P2, ControlDatagram, Gateway, GatewayConfig, HEADER_LEN, ObjectHeader,
    SHED_RESET_CODE, TRACK_AUDIO_LATENTS, TRACK_TEXT_TOOL, TRACK_VIDEO, unix_now_ns,
};
use quinn::crypto::rustls::QuicClientConfig;
use quinn::rustls as rustls;
use quinn::rustls::pki_types::{CertificateDer, ServerName, UnixTime};
use quinn::{ClientConfig, Connection, Endpoint, RecvStream, VarInt};
use tokio::sync::mpsc::unbounded_channel;
use tokio::time::Instant;

// ---- frozen test profile (P_B6_transport.md stage a) ----
const TICK_MS: u64 = 80; // P0 audio latents: 160 B / 80 ms
const N_TICKS: u64 = 125; // 10 s of isochronous ticks
const P0_BYTES: usize = 160;
const P2_EVERY: u64 = 6; // 12 KB video bursts every 6th tick
const P2_BYTES: usize = 12_000;
const LOOKAHEAD_TICKS: u64 = 2; // receiver jitter buffer B
const STALL_AT_MS: u64 = 4_310; // just after the i=54 P2 slot at 4_320 ms
const STALL_MS: u64 = 200;
const RUN_S: u64 = 10; // exchange duration
const END_GRACE_MS: u64 = 800; // window end (10.8 s) for straggler reads

/// Client-side counters, shared across spawned receiver tasks.
#[derive(Default)]
struct ClientCounters {
    played_p0: AtomicU64,
    p0_reset_seen: AtomicU64,
    p0_other_err: AtomicU64,
    p2_delivered: AtomicU64,
    p2_shed: AtomicU64,
    p2_other_err: AtomicU64,
    pongs: AtomicU64,
    max_rtt_us: AtomicU64,
    stall_done_seen: AtomicBool,
}

fn client_endpoint() -> Endpoint {
    let mut endpoint =
        Endpoint::client(SocketAddr::from(([127, 0, 0, 1], 0))).expect("client endpoint bind");
    let tls = rustls::ClientConfig::builder()
        .dangerous()
        .with_custom_certificate_verifier(SkipServerVerification::new())
        .with_no_client_auth();
    endpoint.set_default_client_config(ClientConfig::new(Arc::new(
        QuicClientConfig::try_from(tls).expect("QUIC TLS config"),
    )));
    endpoint
}

/// Dummy certificate verifier that treats any certificate as valid.
/// Loopback test only (self-signed embedded gateway cert).
#[derive(Debug)]
struct SkipServerVerification(Arc<rustls::crypto::CryptoProvider>);

impl SkipServerVerification {
    fn new() -> Arc<Self> {
        Arc::new(Self(Arc::new(rustls::crypto::ring::default_provider())))
    }
}

impl rustls::client::danger::ServerCertVerifier for SkipServerVerification {
    fn verify_server_cert(
        &self,
        _end_entity: &CertificateDer<'_>,
        _intermediates: &[CertificateDer<'_>],
        _server_name: &ServerName<'_>,
        _ocsp: &[u8],
        _now: UnixTime,
    ) -> Result<rustls::client::danger::ServerCertVerified, rustls::Error> {
        Ok(rustls::client::danger::ServerCertVerified::assertion())
    }

    fn verify_tls12_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &rustls::DigitallySignedStruct,
    ) -> Result<rustls::client::danger::HandshakeSignatureValid, rustls::Error> {
        rustls::crypto::verify_tls12_signature(
            message,
            cert,
            dss,
            &self.0.signature_verification_algorithms,
        )
    }

    fn verify_tls13_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &rustls::DigitallySignedStruct,
    ) -> Result<rustls::client::danger::HandshakeSignatureValid, rustls::Error> {
        rustls::crypto::verify_tls13_signature(
            message,
            cert,
            dss,
            &self.0.signature_verification_algorithms,
        )
    }

    fn supported_verify_schemes(&self) -> Vec<rustls::SignatureScheme> {
        self.0.signature_verification_algorithms.supported_schemes()
    }
}

async fn send_object(conn: &Connection, header: ObjectHeader, payload: &[u8]) {
    let mut s = conn.open_uni().await.expect("publisher open_uni");
    let mut hdr_buf = [0u8; HEADER_LEN];
    header.encode(&mut hdr_buf);
    s.write_all(&hdr_buf).await.expect("publisher write header");
    s.write_all(payload).await.expect("publisher write payload");
    let _ = s.finish();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn gateway_and_client_exchange_p0_and_p2_for_10s_200ms_stall_sheds_stale_p2() {
    // Guard against a hang: the whole frozen exchange must finish well inside
    // the outer bound (the exchange itself is ~10.8 s of real time).
    tokio::time::timeout(Duration::from_secs(30), async {
        let gw = Gateway::bind(GatewayConfig::default()).expect("gateway bind");
        let addr = gw.local_addr();
        let metrics = gw.metrics();
        tokio::spawn(gw.run());

        let ep = client_endpoint();
        let conn = ep
            .connect(addr, "dsow-transport-test")
            .expect("connect call")
            .await
            .expect("connect handshake");

        let t0 = Instant::now();
        let t_end = t0 + Duration::from_millis(RUN_S * 1_000 + END_GRACE_MS);
        let counters = Arc::new(ClientCounters::default());

        // ---- publisher: P0 160 B/80 ms + P2 12 KB every 6th tick ----
        let pub_conn = conn.clone();
        let publisher = tokio::spawn(async move {
            for i in 0..N_TICKS {
                tokio::time::sleep_until(t0 + Duration::from_millis(i * TICK_MS)).await;
                let payload = vec![(i % 251) as u8; P0_BYTES];
                send_object(
                    &pub_conn,
                    ObjectHeader {
                        class: CLASS_P0,
                        track: TRACK_AUDIO_LATENTS,
                        tick_seq: i,
                        payload_len: payload.len() as u32,
                    },
                    &payload,
                )
                .await;
                if i % P2_EVERY == 0 {
                    let frame = vec![(i as u8) ^ 0xA5; P2_BYTES];
                    send_object(
                        &pub_conn,
                        ObjectHeader {
                            class: CLASS_P2,
                            track: TRACK_VIDEO,
                            tick_seq: i,
                            payload_len: frame.len() as u32,
                        },
                        &frame,
                    )
                    .await;
                }
            }
        });

        // ---- stall scheduler: StallInject at t0+4.31 s (200 ms) ----
        let stall_conn = conn.clone();
        tokio::spawn(async move {
            tokio::time::sleep_until(t0 + Duration::from_millis(STALL_AT_MS)).await;
            stall_conn
                .send_datagram(ControlDatagram::StallInject { duration_ms: STALL_MS as u16 }.encode())
                .expect("send stall inject");
        });

        // ---- barge-in control datagram at t0+2 s ----
        let barge_conn = conn.clone();
        tokio::spawn(async move {
            tokio::time::sleep_until(t0 + Duration::from_secs(2)).await;
            barge_conn
                .send_datagram(ControlDatagram::BargeIn { seq: 1, t_ns: unix_now_ns() }.encode())
                .expect("send barge-in");
        });

        // ---- client telemetry pings every 100 ms ----
        let ping_conn = conn.clone();
        tokio::spawn(async move {
            let mut i = 0u64;
            loop {
                let at = t0 + Duration::from_millis(i * 100);
                if Instant::now() >= t_end {
                    break;
                }
                tokio::time::sleep_until(at).await;
                if ping_conn
                    .send_datagram(ControlDatagram::Ping { t_send_ns: unix_now_ns() }.encode())
                    .is_err()
                {
                    break;
                }
                i += 1;
            }
        });

        // ---- subscriber accept loop: route P0 to the playout queue, ----
        // ---- P2 to per-stream shed/deliver counters                 ----
        let (p0q_tx, mut p0q_rx) = unbounded_channel::<(ObjectHeader, RecvStream)>();
        let p2_handles: Arc<std::sync::Mutex<Vec<tokio::task::JoinHandle<()>>>> =
            Arc::new(std::sync::Mutex::new(Vec::new()));
        let sub_conn = conn.clone();
        let counters_sub = counters.clone();
        let handles_sub = p2_handles.clone();
        let h_accept = tokio::spawn(async move {
            loop {
                let accepted = tokio::time::timeout_at(t_end, sub_conn.accept_uni()).await;
                let mut rs = match accepted {
                    Ok(Ok(rs)) => rs,
                    _ => break,
                };
                let mut hdr_buf = [0u8; HEADER_LEN];
                if tokio::time::timeout_at(t_end, rs.read_exact(&mut hdr_buf))
                    .await
                    .map(|r| r.is_err())
                    .unwrap_or(true)
                {
                    break;
                }
                let header = match ObjectHeader::decode(&hdr_buf) {
                    Ok(h) => h,
                    Err(_) => break,
                };
                match header.class {
                    CLASS_P0 => {
                        let _ = p0q_tx.send((header, rs));
                    }
                    CLASS_P2 => {
                        let c = counters_sub.clone();
                        handles_sub.lock().expect("handles lock").push(tokio::spawn(
                            async move {
                                let mut payload = vec![0u8; header.payload_len as usize];
                                match rs.read_exact(&mut payload).await {
                                    Ok(()) => {
                                        c.p2_delivered.fetch_add(1, Ordering::Relaxed);
                                    }
                                    Err(quinn::ReadExactError::ReadError(
                                        quinn::ReadError::Reset(code),
                                    )) if code == VarInt::from_u64(SHED_RESET_CODE).unwrap() => {
                                        c.p2_shed.fetch_add(1, Ordering::Relaxed);
                                    }
                                    Err(_) => {
                                        c.p2_other_err.fetch_add(1, Ordering::Relaxed);
                                    }
                                }
                            },
                        ));
                    }
                    _ => {}
                }
            }
        });

        // ---- P0 playout: single FIFO task (isochronous jitter buffer) ----
        // Plays each tick at t0 + (tick_seq + B) * tick_period and sends a
        // monotonic PlaybackAck per played tick.
        let playout_conn = conn.clone();
        let counters_play = counters.clone();
        let h_playout = tokio::spawn(async move {
            while let Some((header, mut rs)) = p0q_rx.recv().await {
                let mut payload = vec![0u8; header.payload_len as usize];
                match rs.read_exact(&mut payload).await {
                    Err(quinn::ReadExactError::ReadError(quinn::ReadError::Reset(_))) => {
                        counters_play.p0_reset_seen.fetch_add(1, Ordering::Relaxed);
                    }
                    Err(_) => {
                        counters_play.p0_other_err.fetch_add(1, Ordering::Relaxed);
                    }
                    Ok(()) => {
                        let deadline = t0
                            + Duration::from_millis((header.tick_seq + LOOKAHEAD_TICKS) * TICK_MS);
                        tokio::time::sleep_until(deadline).await;
                        counters_play.played_p0.fetch_add(1, Ordering::Relaxed);
                        let _ = playout_conn.send_datagram(
                            ControlDatagram::PlaybackAck {
                                tick_seq: header.tick_seq,
                                t_played_ns: unix_now_ns(),
                            }
                            .encode(),
                        );
                    }
                }
            }
        });

        // ---- client datagram loop: echo gateway pings, collect pongs, ----
        // ---- watch for StallDone                                      ----
        let dg_conn = conn.clone();
        let counters_dg = counters.clone();
        let h_datagrams = tokio::spawn(async move {
            loop {
                match tokio::time::timeout_at(t_end, dg_conn.read_datagram()).await {
                    Ok(Ok(bytes)) => match ControlDatagram::decode(&bytes) {
                        Ok(ControlDatagram::Ping { t_send_ns }) => {
                            let _ = dg_conn.send_datagram(
                                ControlDatagram::Pong {
                                    t_send_ns,
                                    t_recv_ns: unix_now_ns(),
                                }
                                .encode(),
                            );
                        }
                        Ok(ControlDatagram::Pong { t_send_ns, .. }) => {
                            counters_dg.pongs.fetch_add(1, Ordering::Relaxed);
                            let rtt_us =
                                (unix_now_ns().saturating_sub(t_send_ns)) as f64 / 1_000.0;
                            counters_dg.max_rtt_us.fetch_max(rtt_us as u64, Ordering::Relaxed);
                        }
                        Ok(ControlDatagram::StallDone { .. }) => {
                            counters_dg.stall_done_seen.store(true, Ordering::Relaxed);
                        }
                        _ => {}
                    },
                    _ => break,
                }
            }
        });

        // ---- run the frozen 10 s exchange ----
        tokio::time::sleep_until(t_end).await;
        let _ = h_accept.await;
        let _ = h_playout.await; // drains the P0 queue after the accept loop ends
        let _ = h_datagrams.await;
        let p2s = std::mem::take(&mut *p2_handles.lock().expect("handles lock"));
        for h in p2s {
            let _ = h.await;
        }
        publisher.await.expect("publisher task");

        let c = ClientCountersSnapshot::of(&counters);
        let m = metrics.snapshot();
        println!("gateway metrics: {m}");
        println!("client counters: {c:?}");

        // ---- frozen assertions ----
        let p2_published: u64 = (0..N_TICKS).filter(|i| i % P2_EVERY == 0).count() as u64;
        assert_eq!(c.played_p0, N_TICKS, "every P0 tick played (no loss, no reset)");
        assert_eq!(c.p0_reset_seen, 0, "P0 must never be reset/shed");
        assert_eq!(c.p0_other_err, 0, "no unexpected P0 receive errors");
        assert_eq!(c.p2_delivered + c.p2_shed, p2_published, "every P2 frame accounted");
        assert_eq!(c.p2_shed, 1, "exactly one stale P2 frame shed by the 200 ms stall");
        assert_eq!(c.p2_delivered, p2_published - 1);
        assert_eq!(c.p2_other_err, 0, "no unexpected P2 receive errors");
        assert!(c.stall_done_seen, "gateway completed the 200 ms stall window");

        assert_eq!(m.connections, 1);
        assert_eq!(m.p0_in, N_TICKS);
        assert_eq!(m.p0_out, N_TICKS, "P0 FIFO relay delivered all ticks");
        assert_eq!(m.p2_in, p2_published);
        assert_eq!(m.p2_out, p2_published - 1);
        assert_eq!(m.p2_sheds, 1, "gateway shed exactly one stale P2 frame");
        assert_eq!(m.acks, N_TICKS, "monotonic PlaybackAcks accepted");
        assert_eq!(m.ack_violations, 0, "PlaybackAcks strictly monotonic");
        assert_eq!(m.barge_ins, 1, "barge-in control datagram received");
        assert_eq!(m.stalls, 1);
        assert_eq!(m.stall_dones, 1);
        assert!(m.pings_in >= 100, "client telemetry pings received");
        assert!(m.pongs_in >= 50, "client echoes of gateway telemetry pings");
        assert!(m.rtt_us > 0.0, "gateway RTT estimate populated from pongs");
        assert!(m.jitter_us >= 0.0);
        assert_eq!(m.bad_datagrams, 0, "all datagrams decoded");
        assert!(c.pongs >= 50, "client received pongs for its own pings");
        assert!(c.max_rtt_us > 0, "client RTT measurement populated");
    })
    .await
    .expect("frozen exchange must not hang (30 s bound)");
}

#[derive(Debug)]
struct ClientCountersSnapshot {
    played_p0: u64,
    p0_reset_seen: u64,
    p0_other_err: u64,
    p2_delivered: u64,
    p2_shed: u64,
    p2_other_err: u64,
    pongs: u64,
    max_rtt_us: u64,
    stall_done_seen: bool,
}

impl ClientCountersSnapshot {
    fn of(c: &ClientCounters) -> Self {
        let g = |a: &AtomicU64| a.load(Ordering::Relaxed);
        Self {
            played_p0: g(&c.played_p0),
            p0_reset_seen: g(&c.p0_reset_seen),
            p0_other_err: g(&c.p0_other_err),
            p2_delivered: g(&c.p2_delivered),
            p2_shed: g(&c.p2_shed),
            p2_other_err: g(&c.p2_other_err),
            pongs: g(&c.pongs),
            max_rtt_us: g(&c.max_rtt_us),
            stall_done_seen: c.stall_done_seen.load(Ordering::Relaxed),
        }
    }
}

/// P1 (text/tool) objects relay FIFO through the same gateway, no shedding.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn p1_text_tool_object_relays_fifo() {
    tokio::time::timeout(Duration::from_secs(10), async {
        let gw = Gateway::bind(GatewayConfig::default()).expect("gateway bind");
        let addr = gw.local_addr();
        let metrics = gw.metrics();
        tokio::spawn(gw.run());

        let ep = client_endpoint();
        let conn = ep
            .connect(addr, "dsow-transport-test")
            .expect("connect call")
            .await
            .expect("connect handshake");

        let sub_conn = conn.clone();
        let sub = tokio::spawn(async move {
            let mut rs = sub_conn.accept_uni().await.expect("subscriber accept_uni");
            let mut hdr_buf = [0u8; HEADER_LEN];
            rs.read_exact(&mut hdr_buf).await.expect("P1 header");
            let header = ObjectHeader::decode(&hdr_buf).expect("P1 header decode");
            let mut payload = vec![0u8; header.payload_len as usize];
            rs.read_exact(&mut payload).await.expect("P1 payload");
            (header, payload)
        });

        tokio::time::sleep(Duration::from_millis(50)).await;
        let body = b"tool-call payload batch #1".to_vec();
        send_object(
            &conn,
            ObjectHeader {
                class: CLASS_P1,
                track: TRACK_TEXT_TOOL,
                tick_seq: 7,
                payload_len: body.len() as u32,
            },
            &body,
        )
        .await;

        let (header, payload) = tokio::time::timeout(Duration::from_secs(5), sub)
            .await
            .expect("P1 relay within 5 s")
            .expect("subscriber task");
        assert_eq!(header.class, CLASS_P1);
        assert_eq!(header.track, TRACK_TEXT_TOOL);
        assert_eq!(header.tick_seq, 7);
        assert_eq!(payload, body, "P1 payload relays byte-exact, FIFO, unshed");

        let m = metrics.snapshot();
        assert_eq!(m.p1_in, 1);
        assert_eq!(m.p1_out, 1);
        assert_eq!(m.p2_sheds, 0);
        assert_eq!(m.acks, 0);
    })
    .await
    .expect("P1 roundtrip must not hang (10 s bound)");
}
