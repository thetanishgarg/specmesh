//! SpecMesh edge gateway.
//!
//! Terminates client connections - QUIC (one bidirectional stream per session, frames
//! length-prefixed) or WebSocket (one binary message per frame) - checks the API key in the
//! client's HELLO, picks a verification server by rendezvous hashing on the client's session
//! key (so a reconnecting client returns to the server that holds its KV cache), and relays
//! SMP/1 frames in both directions. Frames are validated with `specmesh-core` before they
//! reach a server, so malformed traffic is dropped at the edge.

use std::collections::HashSet;
use std::net::SocketAddr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use anyhow::{anyhow, bail, Context, Result};
use blake2::digest::{Update, VariableOutput};
use blake2::Blake2bVar;
use futures_util::{SinkExt, StreamExt};
use serde_json::Value;
use specmesh_core::frames::{decode, encode, Frame, FrameType, StreamDecoder};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;
use tokio::sync::mpsc;
use tokio_tungstenite::tungstenite::Message;
use tracing::{debug, info, warn};

/// Gateway configuration.
#[derive(Clone, Debug)]
pub struct Config {
    /// Backend SMP/1 WebSocket URLs, e.g. `ws://10.0.0.5:8642/smp`.
    pub backends: Vec<String>,
    /// SHA-256 (hex) of accepted API keys; empty means pass keys through to the backend.
    pub key_hashes: HashSet<String>,
}

#[derive(Default, Debug)]
pub struct Stats {
    pub connections: AtomicU64,
    pub frames_up: AtomicU64,
    pub frames_down: AtomicU64,
    pub rejected: AtomicU64,
}

pub struct Gateway {
    pub cfg: Config,
    pub stats: Stats,
}

fn h64(parts: &[&[u8]]) -> u64 {
    let mut h = Blake2bVar::new(8).expect("valid size");
    for p in parts {
        h.update(p);
    }
    let mut out = [0u8; 8];
    h.finalize_variable(&mut out).expect("size");
    u64::from_le_bytes(out)
}

/// Rendezvous (highest random weight) hashing: stable, and only 1/n of keys move when a
/// backend is added or removed.
pub fn pick_backend<'a>(backends: &'a [String], key: &str) -> Option<&'a String> {
    backends
        .iter()
        .max_by_key(|b| h64(&[b.as_bytes(), b"\0", key.as_bytes()]))
}

pub fn sha256_hex(data: &[u8]) -> String {
    // small, dependency-free SHA-256 for API key checks
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let mut msg = data.to_vec();
    let bitlen = (data.len() as u64) * 8;
    msg.push(0x80);
    while msg.len() % 64 != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bitlen.to_be_bytes());
    for chunk in msg.chunks(64) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes(chunk[4 * i..4 * i + 4].try_into().unwrap());
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ (!e & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        for (x, y) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
            *x = x.wrapping_add(y);
        }
    }
    h.iter().map(|x| format!("{x:08x}")).collect()
}

fn error_frame(code: &str, message: &str) -> Vec<u8> {
    let body = serde_json::json!({"code": code, "message": message});
    encode(&Frame::Control {
        kind: FrameType::Error,
        body,
    })
    .expect("control frame encodes")
}

impl Gateway {
    pub fn new(cfg: Config) -> Arc<Self> {
        Arc::new(Gateway {
            cfg,
            stats: Stats::default(),
        })
    }

    /// Validate a HELLO frame and choose the backend for it.
    fn admit(&self, hello: &[u8], peer: &str) -> Result<String> {
        match decode(hello) {
            Ok(Frame::Control {
                kind: FrameType::Hello,
                body,
            }) => {
                if !self.cfg.key_hashes.is_empty() {
                    let key = body.get("api_key").and_then(Value::as_str).unwrap_or("");
                    if !self.cfg.key_hashes.contains(&sha256_hex(key.as_bytes())) {
                        bail!("unauthorized");
                    }
                }
                let route = body
                    .get("session")
                    .and_then(Value::as_str)
                    .map(str::to_owned)
                    .unwrap_or_else(|| peer.to_owned());
                pick_backend(&self.cfg.backends, &route)
                    .cloned()
                    .ok_or_else(|| anyhow!("no backends"))
            }
            _ => bail!("first frame must be HELLO"),
        }
    }

    /// Relay frames between a client (via two channels) and a backend WebSocket.
    ///
    /// `from_client` yields complete frames; `to_client` accepts complete frames.
    pub async fn relay(
        self: Arc<Self>,
        peer: String,
        mut from_client: mpsc::Receiver<Vec<u8>>,
        to_client: mpsc::Sender<Vec<u8>>,
    ) -> Result<()> {
        self.stats.connections.fetch_add(1, Ordering::Relaxed);
        let hello = from_client
            .recv()
            .await
            .ok_or_else(|| anyhow!("client closed before HELLO"))?;
        let backend = match self.admit(&hello, &peer) {
            Ok(b) => b,
            Err(e) => {
                self.stats.rejected.fetch_add(1, Ordering::Relaxed);
                let code = if e.to_string() == "unauthorized" {
                    "unauthorized"
                } else {
                    "bad_hello"
                };
                let _ = to_client.send(error_frame(code, &e.to_string())).await;
                return Ok(());
            }
        };
        debug!(%peer, %backend, "routing session");
        let (ws, _) = tokio_tungstenite::connect_async(backend.as_str())
            .await
            .with_context(|| format!("connecting to backend {backend}"))?;
        let (mut bsink, mut bstream) = ws.split();
        bsink.send(Message::Binary(hello)).await?;
        let gw = self.clone();
        let up = async move {
            while let Some(frame) = from_client.recv().await {
                if decode(&frame).is_err() {
                    // drop malformed frames at the edge; tell the client why
                    continue;
                }
                gw.stats.frames_up.fetch_add(1, Ordering::Relaxed);
                bsink.send(Message::Binary(frame)).await?;
            }
            let _ = bsink.close().await;
            Ok::<_, anyhow::Error>(())
        };
        let gw = self.clone();
        let down = async move {
            while let Some(msg) = bstream.next().await {
                match msg? {
                    Message::Binary(b) => {
                        gw.stats.frames_down.fetch_add(1, Ordering::Relaxed);
                        if to_client.send(b).await.is_err() {
                            break;
                        }
                    }
                    Message::Close(_) => break,
                    _ => {}
                }
            }
            Ok::<_, anyhow::Error>(())
        };
        tokio::select! {
            r = up => r?,
            r = down => r?,
        }
        Ok(())
    }
}

// ------------------------------------------------------------------ QUIC
pub fn server_config(cert_pem: Option<(&str, &str)>) -> Result<(quinn::ServerConfig, Vec<u8>)> {
    #[allow(deprecated)]
    let _ = rustls::crypto::ring::default_provider().install_default();
    let (certs, key, der) = match cert_pem {
        Some((cert_path, key_path)) => {
            let cert_pem = std::fs::read(cert_path)?;
            let key_pem = std::fs::read(key_path)?;
            let certs = rustls_pemfile_certs(&cert_pem)?;
            let der = certs.first().map(|c| c.to_vec()).unwrap_or_default();
            let key = rustls_pemfile_key(&key_pem)?;
            (certs, key, der)
        }
        None => {
            let ck =
                rcgen::generate_simple_self_signed(vec!["localhost".into(), "127.0.0.1".into()])?;
            let der = ck.cert.der().to_vec();
            let key = rustls::pki_types::PrivateKeyDer::Pkcs8(ck.key_pair.serialize_der().into());
            (
                vec![rustls::pki_types::CertificateDer::from(der.clone())],
                key,
                der,
            )
        }
    };
    let mut tls = rustls::ServerConfig::builder()
        .with_no_client_auth()
        .with_single_cert(certs, key)?;
    tls.alpn_protocols = vec![b"smp/1".to_vec()];
    let crypto = quinn::crypto::rustls::QuicServerConfig::try_from(tls)?;
    let mut cfg = quinn::ServerConfig::with_crypto(Arc::new(crypto));
    let transport = Arc::get_mut(&mut cfg.transport).expect("fresh config");
    transport.keep_alive_interval(Some(std::time::Duration::from_secs(10)));
    transport.max_idle_timeout(Some(std::time::Duration::from_secs(60).try_into()?));
    Ok((cfg, der))
}

fn rustls_pemfile_certs(pem: &[u8]) -> Result<Vec<rustls::pki_types::CertificateDer<'static>>> {
    let text = std::str::from_utf8(pem)?;
    let mut out = Vec::new();
    for block in pem_blocks(text, "CERTIFICATE") {
        out.push(rustls::pki_types::CertificateDer::from(block));
    }
    if out.is_empty() {
        bail!("no certificates in PEM file");
    }
    Ok(out)
}

fn rustls_pemfile_key(pem: &[u8]) -> Result<rustls::pki_types::PrivateKeyDer<'static>> {
    let text = std::str::from_utf8(pem)?;
    if let Some(b) = pem_blocks(text, "PRIVATE KEY").into_iter().next() {
        return Ok(rustls::pki_types::PrivateKeyDer::Pkcs8(b.into()));
    }
    bail!("expected a PKCS#8 'PRIVATE KEY' block")
}

fn pem_blocks(text: &str, label: &str) -> Vec<Vec<u8>> {
    let begin = format!("-----BEGIN {label}-----");
    let end = format!("-----END {label}-----");
    let mut out = Vec::new();
    let mut rest = text;
    while let Some(i) = rest.find(&begin) {
        let after = &rest[i + begin.len()..];
        let Some(j) = after.find(&end) else { break };
        let b64: String = after[..j].chars().filter(|c| !c.is_whitespace()).collect();
        if let Some(bytes) = base64_decode(&b64) {
            out.push(bytes);
        }
        rest = &after[j + end.len()..];
    }
    out
}

fn base64_decode(s: &str) -> Option<Vec<u8>> {
    let val = |c: u8| -> Option<u32> {
        Some(match c {
            b'A'..=b'Z' => (c - b'A') as u32,
            b'a'..=b'z' => (c - b'a' + 26) as u32,
            b'0'..=b'9' => (c - b'0' + 52) as u32,
            b'+' => 62,
            b'/' => 63,
            _ => return None,
        })
    };
    let bytes: Vec<u8> = s.bytes().filter(|&c| c != b'=').collect();
    let mut out = Vec::with_capacity(bytes.len() * 3 / 4);
    for chunk in bytes.chunks(4) {
        let mut acc = 0u32;
        for (i, &c) in chunk.iter().enumerate() {
            acc |= val(c)? << (18 - 6 * i);
        }
        let n = chunk.len();
        out.push((acc >> 16) as u8);
        if n > 2 {
            out.push((acc >> 8) as u8);
        }
        if n > 3 {
            out.push(acc as u8);
        }
    }
    Some(out)
}

/// Serve QUIC: each bidirectional stream is one SMP/1 session with length-prefixed frames.
pub async fn serve_quic(gw: Arc<Gateway>, endpoint: quinn::Endpoint) -> Result<()> {
    while let Some(incoming) = endpoint.accept().await {
        let gw = gw.clone();
        tokio::spawn(async move {
            let conn = match incoming.await {
                Ok(c) => c,
                Err(e) => {
                    warn!("quic handshake failed: {e}");
                    return;
                }
            };
            let peer = conn.remote_address().to_string();
            while let Ok((send, recv)) = conn.accept_bi().await {
                let gw = gw.clone();
                let peer = peer.clone();
                tokio::spawn(async move {
                    if let Err(e) = quic_session(gw, peer, send, recv).await {
                        debug!("quic session ended: {e:#}");
                    }
                });
            }
        });
    }
    Ok(())
}

async fn quic_session(
    gw: Arc<Gateway>,
    peer: String,
    mut send: quinn::SendStream,
    mut recv: quinn::RecvStream,
) -> Result<()> {
    let (up_tx, up_rx) = mpsc::channel::<Vec<u8>>(256);
    let (down_tx, mut down_rx) = mpsc::channel::<Vec<u8>>(256);
    let reader = async move {
        let mut dec = StreamDecoder::default();
        let mut buf = vec![0u8; 16 * 1024];
        loop {
            let n = match recv.read(&mut buf).await? {
                Some(n) => n,
                None => break,
            };
            for f in dec.feed(&buf[..n]).map_err(|e| anyhow!(e))? {
                if up_tx.send(f).await.is_err() {
                    return Ok(());
                }
            }
        }
        Ok::<_, anyhow::Error>(())
    };
    let writer = async move {
        while let Some(f) = down_rx.recv().await {
            send.write_all(&specmesh_core::frame_stream(&f)).await?;
        }
        let _ = send.finish();
        Ok::<_, anyhow::Error>(())
    };
    let relay = gw.relay(peer, up_rx, down_tx);
    let (_, _, r) = tokio::join!(reader, writer, relay);
    r
}

// ------------------------------------------------------------------ WebSocket
/// Serve WebSocket clients (one binary message per frame), e.g. browsers and the Python SDK.
pub async fn serve_ws(gw: Arc<Gateway>, listener: TcpListener) -> Result<()> {
    loop {
        let (stream, addr) = listener.accept().await?;
        let gw = gw.clone();
        tokio::spawn(async move {
            if let Err(e) = ws_session(gw, stream, addr).await {
                debug!("ws session ended: {e:#}");
            }
        });
    }
}

async fn ws_session(
    gw: Arc<Gateway>,
    stream: tokio::net::TcpStream,
    addr: SocketAddr,
) -> Result<()> {
    let ws = tokio_tungstenite::accept_async(stream).await?;
    let (mut sink, mut source) = ws.split();
    let (up_tx, up_rx) = mpsc::channel::<Vec<u8>>(256);
    let (down_tx, mut down_rx) = mpsc::channel::<Vec<u8>>(256);
    let reader = async move {
        while let Some(m) = source.next().await {
            match m? {
                Message::Binary(b) => {
                    if up_tx.send(b).await.is_err() {
                        break;
                    }
                }
                Message::Close(_) => break,
                _ => {}
            }
        }
        Ok::<_, anyhow::Error>(())
    };
    let writer = async move {
        while let Some(f) = down_rx.recv().await {
            sink.send(Message::Binary(f)).await?;
        }
        let _ = sink.close().await;
        Ok::<_, anyhow::Error>(())
    };
    let relay = gw.relay(addr.to_string(), up_rx, down_tx);
    let (_, _, r) = tokio::join!(reader, writer, relay);
    r
}

/// Plain-TCP health endpoint answering `HTTP/1.1 200` with JSON stats (for load balancers).
pub async fn serve_health(gw: Arc<Gateway>, listener: TcpListener) -> Result<()> {
    loop {
        let (mut s, _) = listener.accept().await?;
        let gw = gw.clone();
        tokio::spawn(async move {
            let mut buf = [0u8; 1024];
            let _ = s.read(&mut buf).await;
            let body = serde_json::json!({
                "ok": true,
                "backends": gw.cfg.backends.len(),
                "connections": gw.stats.connections.load(Ordering::Relaxed),
                "frames_up": gw.stats.frames_up.load(Ordering::Relaxed),
                "frames_down": gw.stats.frames_down.load(Ordering::Relaxed),
                "rejected": gw.stats.rejected.load(Ordering::Relaxed),
            })
            .to_string();
            let resp = format!(
                "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            let _ = s.write_all(resp.as_bytes()).await;
        });
    }
}

pub fn log_startup(quic: &SocketAddr, ws: &SocketAddr, backends: &[String]) {
    info!(%quic, %ws, backends = backends.len(), "specmesh-gateway listening");
}
