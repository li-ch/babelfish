//! `dsow-transport` - BabelFish decoupled QUIC gateway transport.
//!
//! Minimal **MoQ-semantics publish/subscribe framing over quinn QUIC streams**.
//! Why not a MoQ crate: the maintained Rust MoQ stack is not usable on the
//! frozen image toolchain (rustc 1.85.1) — `moq-rs` workspace main declares
//! `rust-version = "1.96"`, published `moq-native`/`moq-mux` declare 1.91, and
//! the one published variant declaring 1.85 (`moq-lite` 0.17.0 -> `moq-net`
//! 0.1.x) empirically fails to compile on rustc 1.85.1 with 16 E0658
//! "let-chains" errors (probe evidence: `~/dsow_data/results/B6/a_cargo.out`
//! and `~/dsow_data/B6/probe_ext2.out` on the box). So, per the program file's
//! fallback clause, this crate implements the protocol directly on quinn.
//!
//! Protocol (one QUIC connection = one session):
//! - **Publish**: every published object travels on its own unidirectional
//!   stream, headed by an [`ObjectHeader`] (class, track, tick_seq, len) —
//!   one object per stream, as in MoQ's object-per-stream groups.
//! - **Subscribe**: the gateway relays every published object back on the
//!   session's subscriber side with the same framing.
//! - **Stream classes**: `P0` critical (audio latents, monotonic
//!   `PlaybackAck`, RTT/jitter telemetry, barge-in control datagrams),
//!   `P1` high bounded-delay (text/tool payloads), `P2` degradable (video).
//! - **Shedding**: P0/P1 relays are FIFO and are never shed (they queue while
//!   a stall is held, then flush in order). The P2 relay keeps only the
//!   freshest frame in flight: a superseded frame, or a frame whose staleness
//!   window has lapsed at egress, is abandoned through `RESET_STREAM` with
//!   [`SHED_RESET_CODE`].
//! - **Control datagrams**: [`ControlDatagram`] carries PING/PONG (RTT and
//!   jitter telemetry, RFC 3550-style estimator), `PlaybackAck` (monotonic
//!   per track, enforced by the gateway), `BargeIn`, and the `StallInject` /
//!   `StallDone` pair the frozen shedding test uses to induce a stall.

pub mod certs;
pub mod gateway;

pub use gateway::{Gateway, GatewayConfig, GatewayMetrics, GatewayMetricsSnapshot};

use bytes::Bytes;

/// RESET_STREAM / STOP_SENDING application error code reserved for
/// stale-frame shedding of P2 (degradable) objects.
pub const SHED_RESET_CODE: u64 = 1;

// ---- stream classes (frozen stage-a definitions) ----
/// Critical: audio latents (160 B / 80 ms or 320 B / 160 ms), PlaybackAck,
/// RTT/jitter telemetry, barge-in control datagrams. Never shed.
pub const CLASS_P0: u8 = 0;
/// High, bounded delay: text and tool payloads. FIFO, never shed.
pub const CLASS_P1: u8 = 1;
/// Degradable: video (12 KB bursts every 6th tick), stale-frame shedding
/// through RESET_STREAM.
pub const CLASS_P2: u8 = 2;

// ---- tracks (one track per class in the minimal gateway) ----
pub const TRACK_AUDIO_LATENTS: u8 = 0; // P0
pub const TRACK_TEXT_TOOL: u8 = 1; // P1
pub const TRACK_VIDEO: u8 = 2; // P2

/// Class that owns a given track, or `None` for unknown tracks.
pub fn class_of_track(track: u8) -> Option<u8> {
    match track {
        TRACK_AUDIO_LATENTS => Some(CLASS_P0),
        TRACK_TEXT_TOOL => Some(CLASS_P1),
        TRACK_VIDEO => Some(CLASS_P2),
        _ => None,
    }
}

/// Fixed object header: one unidirectional stream per object.
pub const HEADER_LEN: usize = 14; // class u8 | track u8 | tick_seq u64 | payload_len u32

/// Header errors.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FrameError {
    Truncated,
    PayloadTooLong,
    UnknownClass,
    UnknownTrack,
    ClassTrackMismatch,
}

/// Per-object header carried at the head of each unidirectional stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ObjectHeader {
    pub class: u8,
    pub track: u8,
    /// Monotonic isochronous tick index; the playout deadline of the object is
    /// `session_t0 + tick_seq * tick_period (+ jitter-buffer lookahead)`.
    pub tick_seq: u64,
    pub payload_len: u32,
}

impl ObjectHeader {
    /// Big-endian encode into `out` (must be `HEADER_LEN` bytes).
    pub fn encode(&self, out: &mut [u8; HEADER_LEN]) {
        out[0] = self.class;
        out[1] = self.track;
        out[2..10].copy_from_slice(&self.tick_seq.to_be_bytes());
        out[10..14].copy_from_slice(&self.payload_len.to_be_bytes());
    }

    /// Decode and validate (class known, track known, class/track consistent,
    /// payload within the 1 MiB sanity cap).
    pub fn decode(buf: &[u8; HEADER_LEN]) -> Result<Self, FrameError> {
        let class = buf[0];
        let track = buf[1];
        let tick_seq = u64::from_be_bytes(buf[2..10].try_into().expect("8 bytes"));
        let payload_len = u32::from_be_bytes(buf[10..14].try_into().expect("4 bytes"));
        if class != CLASS_P0 && class != CLASS_P1 && class != CLASS_P2 {
            return Err(FrameError::UnknownClass);
        }
        if class_of_track(track).is_none() {
            return Err(FrameError::UnknownTrack);
        }
        if class_of_track(track) != Some(class) {
            return Err(FrameError::ClassTrackMismatch);
        }
        if payload_len > gateway::MAX_OBJECT_BYTES {
            return Err(FrameError::PayloadTooLong);
        }
        Ok(Self { class, track, tick_seq, payload_len })
    }
}

// ---- control datagrams (P0 class control path) ----
pub const DGRAM_PING: u8 = 0; // [0][t_send_ns u64]
pub const DGRAM_PONG: u8 = 1; // [1][t_send_ns u64][t_recv_ns u64]
pub const DGRAM_BARGE_IN: u8 = 2; // [2][seq u64][t_ns u64]
pub const DGRAM_PLAYBACK_ACK: u8 = 3; // [3][tick_seq u64][t_played_ns u64]
pub const DGRAM_STALL_INJECT: u8 = 4; // [4][duration_ms u16]
pub const DGRAM_STALL_DONE: u8 = 5; // [5][duration_ms u16]

/// Control datagram set exchanged over QUIC datagrams (P0 control path).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ControlDatagram {
    /// Sent by either side for RTT/jitter telemetry; the peer echoes `Pong`.
    Ping { t_send_ns: u64 },
    /// Echo of a `Ping`; `t_recv_ns` is filled in by the echoer.
    Pong { t_send_ns: u64, t_recv_ns: u64 },
    /// Client-side barge-in control message.
    BargeIn { seq: u64, t_ns: u64 },
    /// Subscriber -> gateway, one per played tick, monotonic per track.
    PlaybackAck { tick_seq: u64, t_played_ns: u64 },
    /// Test hook: hold gateway egress for `duration_ms` (WAN stall emulation).
    StallInject { duration_ms: u16 },
    /// Gateway -> client: egress resumed after a `StallInject`.
    StallDone { duration_ms: u16 },
}

impl ControlDatagram {
    /// Encode into a datagram payload.
    pub fn encode(&self) -> Bytes {
        let (kind, body): (u8, Vec<u8>) = match *self {
            ControlDatagram::Ping { t_send_ns } => (DGRAM_PING, t_send_ns.to_be_bytes().to_vec()),
            ControlDatagram::Pong { t_send_ns, t_recv_ns } => {
                let mut b = Vec::with_capacity(16);
                b.extend_from_slice(&t_send_ns.to_be_bytes());
                b.extend_from_slice(&t_recv_ns.to_be_bytes());
                (DGRAM_PONG, b)
            }
            ControlDatagram::BargeIn { seq, t_ns } => {
                let mut b = Vec::with_capacity(16);
                b.extend_from_slice(&seq.to_be_bytes());
                b.extend_from_slice(&t_ns.to_be_bytes());
                (DGRAM_BARGE_IN, b)
            }
            ControlDatagram::PlaybackAck { tick_seq, t_played_ns } => {
                let mut b = Vec::with_capacity(16);
                b.extend_from_slice(&tick_seq.to_be_bytes());
                b.extend_from_slice(&t_played_ns.to_be_bytes());
                (DGRAM_PLAYBACK_ACK, b)
            }
            ControlDatagram::StallInject { duration_ms } => {
                (DGRAM_STALL_INJECT, duration_ms.to_be_bytes().to_vec())
            }
            ControlDatagram::StallDone { duration_ms } => {
                (DGRAM_STALL_DONE, duration_ms.to_be_bytes().to_vec())
            }
        };
        let mut out = Vec::with_capacity(1 + body.len());
        out.push(kind);
        out.extend_from_slice(&body);
        Bytes::from(out)
    }

    /// Decode a datagram payload.
    pub fn decode(buf: &[u8]) -> Result<Self, FrameError> {
        if buf.is_empty() {
            return Err(FrameError::Truncated);
        }
        let be8 = |s: &[u8]| u64::from_be_bytes(s.try_into().expect("8 bytes"));
        match buf[0] {
            DGRAM_PING if buf.len() == 9 => Ok(ControlDatagram::Ping { t_send_ns: be8(&buf[1..9]) }),
            DGRAM_PONG if buf.len() == 17 => Ok(ControlDatagram::Pong {
                t_send_ns: be8(&buf[1..9]),
                t_recv_ns: be8(&buf[9..17]),
            }),
            DGRAM_BARGE_IN if buf.len() == 17 => Ok(ControlDatagram::BargeIn {
                seq: be8(&buf[1..9]),
                t_ns: be8(&buf[9..17]),
            }),
            DGRAM_PLAYBACK_ACK if buf.len() == 17 => Ok(ControlDatagram::PlaybackAck {
                tick_seq: be8(&buf[1..9]),
                t_played_ns: be8(&buf[9..17]),
            }),
            DGRAM_STALL_INJECT if buf.len() == 3 => Ok(ControlDatagram::StallInject {
                duration_ms: u16::from_be_bytes(buf[1..3].try_into().expect("2 bytes")),
            }),
            DGRAM_STALL_DONE if buf.len() == 3 => Ok(ControlDatagram::StallDone {
                duration_ms: u16::from_be_bytes(buf[1..3].try_into().expect("2 bytes")),
            }),
            _ => Err(FrameError::Truncated),
        }
    }
}

/// Unix time in nanoseconds, for the `*_ns` datagram fields.
pub fn unix_now_ns() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .expect("system clock after epoch")
        .as_nanos() as u64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn object_header_roundtrip() {
        for (class, track) in [
            (CLASS_P0, TRACK_AUDIO_LATENTS),
            (CLASS_P1, TRACK_TEXT_TOOL),
            (CLASS_P2, TRACK_VIDEO),
        ] {
            let h = ObjectHeader { class, track, tick_seq: 0x0123_4567_89ab_cdef, payload_len: 12_000 };
            let mut buf = [0u8; HEADER_LEN];
            h.encode(&mut buf);
            assert_eq!(ObjectHeader::decode(&buf), Ok(h));
        }
    }

    #[test]
    fn object_header_rejects_inconsistent_class_track() {
        let h = ObjectHeader { class: CLASS_P2, track: TRACK_AUDIO_LATENTS, tick_seq: 1, payload_len: 160 };
        let mut buf = [0u8; HEADER_LEN];
        h.encode(&mut buf);
        assert_eq!(ObjectHeader::decode(&buf), Err(FrameError::ClassTrackMismatch));
        let mut h2 = h;
        h2.class = 7;
        h2.encode(&mut buf);
        assert_eq!(ObjectHeader::decode(&buf), Err(FrameError::UnknownClass));
        let mut h3 = h;
        h3.class = CLASS_P0;
        h3.track = 42;
        h3.encode(&mut buf);
        assert_eq!(ObjectHeader::decode(&buf), Err(FrameError::UnknownTrack));
        let h4 = ObjectHeader {
            class: CLASS_P0,
            track: TRACK_AUDIO_LATENTS,
            tick_seq: 1,
            payload_len: gateway::MAX_OBJECT_BYTES + 1,
        };
        h4.encode(&mut buf);
        assert_eq!(ObjectHeader::decode(&buf), Err(FrameError::PayloadTooLong));
    }

    #[test]
    fn control_datagram_roundtrip_all_variants() {
        let dgs = [
            ControlDatagram::Ping { t_send_ns: 1 },
            ControlDatagram::Pong { t_send_ns: 2, t_recv_ns: 3 },
            ControlDatagram::BargeIn { seq: 4, t_ns: 5 },
            ControlDatagram::PlaybackAck { tick_seq: 6, t_played_ns: 7 },
            ControlDatagram::StallInject { duration_ms: 200 },
            ControlDatagram::StallDone { duration_ms: 200 },
        ];
        for d in dgs {
            let buf = d.encode();
            assert_eq!(ControlDatagram::decode(&buf), Ok(d));
        }
    }

    #[test]
    fn control_datagram_rejects_garbage() {
        assert_eq!(ControlDatagram::decode(&[]), Err(FrameError::Truncated));
        assert_eq!(ControlDatagram::decode(&[DGRAM_PING, 0, 0]), Err(FrameError::Truncated));
        assert_eq!(ControlDatagram::decode(&[99, 0, 0, 0, 0, 0, 0, 0, 0]), Err(FrameError::Truncated));
    }
}
