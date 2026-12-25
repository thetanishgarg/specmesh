use std::collections::HashSet;
use std::net::SocketAddr;

use anyhow::{bail, Result};
use clap::Parser;
use specmesh_gateway::{
    log_startup, serve_health, serve_quic, serve_ws, server_config, Config, Gateway,
};
use tokio::net::TcpListener;

/// SpecMesh edge gateway: QUIC + WebSocket in, sticky SMP/1 relay to verification servers.
#[derive(Parser, Debug)]
#[command(version, about)]
struct Args {
    /// Backend SMP/1 WebSocket URLs (comma separated), e.g. ws://10.0.0.5:8642/smp
    #[arg(
        long,
        env = "SPECMESH_BACKENDS",
        value_delimiter = ',',
        required = true
    )]
    backends: Vec<String>,
    #[arg(long, env = "SPECMESH_QUIC", default_value = "0.0.0.0:4433")]
    quic: SocketAddr,
    #[arg(long, env = "SPECMESH_WS", default_value = "0.0.0.0:8640")]
    ws: SocketAddr,
    #[arg(long, env = "SPECMESH_HEALTH", default_value = "0.0.0.0:8641")]
    health: SocketAddr,
    /// TLS certificate chain (PEM). Without it a self-signed certificate is generated.
    #[arg(long, env = "SPECMESH_TLS_CERT")]
    cert: Option<String>,
    /// TLS private key (PEM: PKCS#8, PKCS#1 or SEC1).
    #[arg(long, env = "SPECMESH_TLS_KEY")]
    key: Option<String>,
    /// File with one SHA-256 (hex) of an accepted API key per line. Without it, keys are
    /// passed through and checked by the backend.
    #[arg(long, env = "SPECMESH_KEYS_FILE")]
    keys_file: Option<String>,
    /// Sessions served at once; further connections are closed.
    #[arg(long, env = "SPECMESH_MAX_SESSIONS", default_value_t = 10_000)]
    max_sessions: usize,
}

/// Resolves on Ctrl-C or SIGTERM. As PID 1 in a container the process would otherwise ignore
/// SIGTERM and be killed after the grace period.
async fn stop_signal() {
    #[cfg(unix)]
    {
        use tokio::signal::unix::{signal, SignalKind};
        if let Ok(mut term) = signal(SignalKind::terminate()) {
            tokio::select! {
                _ = term.recv() => {},
                _ = tokio::signal::ctrl_c() => {},
            }
            return;
        }
    }
    let _ = tokio::signal::ctrl_c().await;
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into()),
        )
        .init();
    let args = Args::parse();
    for b in &args.backends {
        if !b.starts_with("ws://") {
            bail!("backend {b:?} must be a ws:// URL (the gateway does not speak TLS to backends)");
        }
    }
    let mut key_hashes = HashSet::new();
    if let Some(path) = &args.keys_file {
        for line in std::fs::read_to_string(path)?.lines() {
            let l = line.trim();
            if !l.is_empty() && !l.starts_with('#') {
                if l.len() != 64 || !l.bytes().all(|c| c.is_ascii_hexdigit()) {
                    bail!("{path}: expected one SHA-256 in hex per line");
                }
                key_hashes.insert(l.to_lowercase());
            }
        }
        if key_hashes.is_empty() {
            // an empty set means "no check"; an empty file almost certainly does not
            bail!("{path} lists no keys");
        }
    }
    let gw = Gateway::new(Config {
        backends: args.backends.clone(),
        key_hashes,
        max_sessions: args.max_sessions,
    });
    let tls = match (&args.cert, &args.key) {
        (Some(c), Some(k)) => Some((c.as_str(), k.as_str())),
        (None, None) => None,
        _ => bail!("--cert and --key must be given together"),
    };
    let (qcfg, _) = server_config(tls)?;
    let endpoint = quinn::Endpoint::server(qcfg, args.quic)?;
    let ws = TcpListener::bind(args.ws).await?;
    let health = TcpListener::bind(args.health).await?;
    log_startup(&args.quic, &args.ws, &args.backends);
    tokio::select! {
        r = serve_quic(gw.clone(), endpoint) => r?,
        r = serve_ws(gw.clone(), ws) => r?,
        r = serve_health(gw.clone(), health) => r?,
        _ = stop_signal() => {},
    }
    Ok(())
}
