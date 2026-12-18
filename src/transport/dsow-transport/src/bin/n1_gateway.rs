//! N1 gateway runner (stage d, Exp N1): runs the stage-a `Gateway` as a
//! standalone process so the harness can place it in the gateway namespace
//! while the client runs in the client namespace of the same container.
//!
//! Purely additive over the frozen stage-a library: no relay/shedding/framing
//! behavior is changed — this binary only binds, serves for a bounded
//! duration, and prints periodic + final `GatewayMetricsSnapshot` lines for
//! the harness to freeze as evidence.
//!
//! Usage: n1_gateway --bind 0.0.0.0:7910 [--duration-s 600]
//!                       [--tick-ms 80] [--p2-stale-ms 80]
//!
//! Console protocol (parsed by exp_n1_congestion.py):
//!   N1_GATEWAY_READY addr=<local_addr>
//!   N1_GATEWAY_METRICS t=<n> <snapshot Display>
//!   N1_GATEWAY_FINAL <snapshot Display>

use std::net::SocketAddr;
use std::time::Duration;

use dsow_transport::{Gateway, GatewayConfig};

#[tokio::main(flavor = "multi_thread", worker_threads = 4)]
async fn main() {
    let mut bind = String::from("0.0.0.0:7910");
    let mut duration_s: u64 = 600;
    let mut tick_ms: u64 = 80;
    let mut stale_ms: u64 = 80;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--bind" => {
                bind = args.next().unwrap_or_else(|| die("--bind needs a value"));
            }
            "--duration-s" => {
                duration_s = args
                    .next()
                    .unwrap_or_else(|| die("--duration-s needs a value"))
                    .parse()
                    .expect("--duration-s must be an integer");
            }
            "--tick-ms" => {
                tick_ms = args
                    .next()
                    .unwrap_or_else(|| die("--tick-ms needs a value"))
                    .parse()
                    .expect("--tick-ms must be an integer");
            }
            "--p2-stale-ms" => {
                stale_ms = args
                    .next()
                    .unwrap_or_else(|| die("--p2-stale-ms needs a value"))
                    .parse()
                    .expect("--p2-stale-ms must be an integer");
            }
            other => {
                die(&format!("unknown argument {other}"));
            }
        }
    }
    let addr: SocketAddr = bind.parse().expect("--bind must be IP:PORT");
    let cfg = GatewayConfig {
        bind_addr: addr,
        tick_period: Duration::from_millis(tick_ms),
        p2_stale_after: Duration::from_millis(stale_ms),
        telemetry_interval: Duration::from_millis(100),
    };
    let gw = Gateway::bind(cfg).expect("gateway bind");
    let metrics = gw.metrics();
    println!("N1_GATEWAY_READY addr={}", gw.local_addr());
    let server = tokio::spawn(gw.run());

    let deadline = tokio::time::Instant::now() + Duration::from_secs(duration_s);
    let mut n = 0u64;
    loop {
        let sleep = tokio::time::sleep_until(deadline);
        tokio::pin!(sleep);
        if tokio::time::timeout(Duration::from_secs(5), &mut sleep)
            .await
            .is_ok()
        {
            break;
        }
        println!("N1_GATEWAY_METRICS t={n} {}", metrics.snapshot());
        n += 1;
    }
    println!("N1_GATEWAY_FINAL {}", metrics.snapshot());
    server.abort();
}

fn die(msg: &str) -> ! {
    eprintln!("n1_gateway: {msg}");
    std::process::exit(2);
}
