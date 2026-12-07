use std::collections::HashSet;
use std::net::SocketAddr;

use anyhow::Result;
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
    /// TLS private key (PKCS#8 PEM).
    #[arg(long, env = "SPECMESH_TLS_KEY")]
    key: Option<String>,
    /// File with one SHA-256 (hex) of an accepted API key per line. Without it, keys are
    /// passed through and checked by the backend.
    #[arg(long, env = "SPECMESH_KEYS_FILE")]
    keys_file: Option<String>,
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into()),
        )
        .init();
    let args = Args::parse();
    let mut key_hashes = HashSet::new();
    if let Some(path) = &args.keys_file {
        for line in std::fs::read_to_string(path)?.lines() {
            let l = line.trim();
            if !l.is_empty() && !l.starts_with('#') {
                key_hashes.insert(l.to_lowercase());
            }
        }
    }
    let gw = Gateway::new(Config {
        backends: args.backends.clone(),
        key_hashes,
    });
    let tls = match (&args.cert, &args.key) {
        (Some(c), Some(k)) => Some((c.as_str(), k.as_str())),
        _ => None,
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
        _ = tokio::signal::ctrl_c() => {},
    }
    Ok(())
}
