//! SpecMesh edge gateway.
//!
//! Terminates client connections - QUIC (one bidirectional stream per session, frames
//! length-prefixed) or WebSocket (one binary message per frame) - checks the API key in the
//! client's HELLO, picks a verification server by rendezvous hashing on the client's session
//! key (so a reconnecting client returns to the server that holds its KV cache), and relays
//! SMP/1 frames in both directions. Frames are validated with `specmesh-core` before they
//! reach a server, so malformed traffic is dropped at the edge.

use std::cmp::Reverse;
use std::collections::{HashMap, HashSet};
use std::net::SocketAddr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{anyhow, bail, Context, Result};
use blake2::digest::{Update, VariableOutput};
use blake2::Blake2bVar;
use futures_util::{SinkExt, StreamExt};
use rustls::pki_types::pem::PemObject;
use rustls::pki_types::{CertificateDer, PrivateKeyDer};
use serde_json::Value;
use sha2::{Digest, Sha256};
use specmesh_core::frames::{decode, encode, Frame, FrameType, StreamDecoder};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::{mpsc, OwnedSemaphorePermit, Semaphore};
use tokio::time::timeout;
use tokio_tungstenite::tungstenite::protocol::WebSocketConfig;
use tokio_tungstenite::tungstenite::Message;
use tokio_tungstenite::{MaybeTlsStream, WebSocketStream};
use tracing::{debug, info, warn};

/// A client must say HELLO within this time of connecting.
const HELLO_TIMEOUT: Duration = Duration::from_secs(10);
/// Give up on a backend that has not accepted the WebSocket by then and try the next one.
const CONNECT_TIMEOUT: Duration = Duration::from_secs(3);
/// Do not route new sessions to a backend for this long after it failed to accept one.
const COOLDOWN: Duration = Duration::from_secs(10);
/// WebSocket clients are pinged this often, and dropped after `WS_IDLE` without any answer.
const WS_PING: Duration = Duration::from_secs(25);
const WS_IDLE: Duration = Duration::from_secs(80);
const MAX_WS_MESSAGE: usize = 4 << 20;

type BackendWs = WebSocketStream<MaybeTlsStream<TcpStream>>;

/// Gateway configuration.
#[derive(Clone, Debug)]
pub struct Config {
    /// Backend SMP/1 WebSocket URLs, e.g. `ws://10.0.0.5:8642/smp`.
    pub backends: Vec<String>,
    /// SHA-256 (hex) of accepted API keys; empty means pass keys through to the backend.
    pub key_hashes: HashSet<String>,
    /// Sessions served at once; further connections are closed.
    pub max_sessions: usize,
}

#[derive(Default, Debug)]
pub struct Stats {
    pub connections: AtomicU64,
    pub frames_up: AtomicU64,
    pub frames_down: AtomicU64,
    pub rejected: AtomicU64,
    pub malformed: AtomicU64,
    pub failovers: AtomicU64,
}

pub struct Gateway {
    pub cfg: Config,
    pub stats: Stats,
    down: Mutex<HashMap<String, Instant>>,
    slots: Arc<Semaphore>,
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

/// Backends in order of preference for `key`: rendezvous (highest random weight) hashing, so
/// the order is stable and only 1/n of keys move when a backend is added or removed.
pub fn rank_backends<'a>(backends: &'a [String], key: &str) -> Vec<&'a String> {
    let mut v: Vec<&String> = backends.iter().collect();
    v.sort_by_cached_key(|b| Reverse(h64(&[b.as_bytes(), b"\0", key.as_bytes()])));
    v
}

pub fn pick_backend<'a>(backends: &'a [String], key: &str) -> Option<&'a String> {
    rank_backends(backends, key).into_iter().next()
}

pub fn sha256_hex(data: &[u8]) -> String {
    Sha256::digest(data)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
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
            slots: Arc::new(Semaphore::new(cfg.max_sessions)),
            cfg,
            stats: Stats::default(),
            down: Mutex::default(),
        })
    }

    fn slot(&self) -> Option<OwnedSemaphorePermit> {
        let p = self.slots.clone().try_acquire_owned().ok();
        if p.is_none() {
            self.stats.rejected.fetch_add(1, Ordering::Relaxed);
        }
        p
    }

    /// Connect to the best backend for `route` that answers. Backends that failed recently
    /// are tried last, so an outage does not add a timeout to every new session.
    async fn connect_backend(&self, route: &str) -> Result<(String, BackendWs)> {
        let mut order = rank_backends(&self.cfg.backends, route);
        {
            let mut down = self.down.lock().expect("not poisoned");
            down.retain(|_, t| t.elapsed() < COOLDOWN);
            order.sort_by_key(|b| down.contains_key(*b)); // stable: keeps the ranking
        }
        for b in order {
            match timeout(
                CONNECT_TIMEOUT,
                tokio_tungstenite::connect_async(b.as_str()),
            )
            .await
            {
                Ok(Ok((ws, _))) => return Ok((b.clone(), ws)),
                Ok(Err(e)) => warn!(backend = %b, "backend refused a session: {e}"),
                Err(_) => warn!(backend = %b, "backend did not answer"),
            }
            self.stats.failovers.fetch_add(1, Ordering::Relaxed);
            self.down
                .lock()
                .expect("not poisoned")
                .insert(b.clone(), Instant::now());
        }
        bail!("no verification server is available")
    }

    /// Validate a HELLO frame and return the client's routing key.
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
                Ok(body
                    .get("session")
                    .and_then(Value::as_str)
                    .unwrap_or(peer)
                    .to_owned())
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
        let hello = timeout(HELLO_TIMEOUT, from_client.recv())
            .await
            .map_err(|_| anyhow!("no HELLO in time"))?
            .ok_or_else(|| anyhow!("client closed before HELLO"))?;
        let route = match self.admit(&hello, &peer) {
            Ok(r) => r,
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
        let (backend, ws) = match self.connect_backend(&route).await {
            Ok(x) => x,
            Err(e) => {
                let _ = to_client
                    .send(error_frame("unavailable", &e.to_string()))
                    .await;
                return Err(e);
            }
        };
        debug!(%peer, %backend, "routing session");
        let (mut bsink, mut bstream) = ws.split();
        bsink.send(Message::Binary(hello)).await?;
        let gw = self.clone();
        let complain = to_client.clone();
        let up = async move {
            while let Some(frame) = from_client.recv().await {
                if let Err(e) = decode(&frame) {
                    // drop malformed frames at the edge, and say so: the client would
                    // otherwise wait for an answer that never comes
                    gw.stats.malformed.fetch_add(1, Ordering::Relaxed);
                    let f = error_frame("protocol", &e.to_string());
                    if complain.send(f).await.is_err() {
                        break;
                    }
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
            let certs = CertificateDer::pem_file_iter(cert_path)
                .and_then(|it| it.collect::<Result<Vec<_>, _>>())
                .with_context(|| format!("reading {cert_path}"))?;
            let der = certs
                .first()
                .map(|c| c.to_vec())
                .with_context(|| format!("no certificate in {cert_path}"))?;
            // PKCS#8, PKCS#1 ("RSA PRIVATE KEY") or SEC1 ("EC PRIVATE KEY")
            let key = PrivateKeyDer::from_pem_file(key_path)
                .with_context(|| format!("reading {key_path}"))?;
            (certs, key, der)
        }
        None => {
            let ck =
                rcgen::generate_simple_self_signed(vec!["localhost".into(), "127.0.0.1".into()])?;
            let der = ck.cert.der().to_vec();
            let key = PrivateKeyDer::Pkcs8(ck.key_pair.serialize_der().into());
            (vec![CertificateDer::from(der.clone())], key, der)
        }
    };
    let mut tls = rustls::ServerConfig::builder()
        .with_no_client_auth()
        .with_single_cert(certs, key)?;
    tls.alpn_protocols = vec![b"smp/1".to_vec()];
    let crypto = quinn::crypto::rustls::QuicServerConfig::try_from(tls)?;
    let mut cfg = quinn::ServerConfig::with_crypto(Arc::new(crypto));
    let transport = Arc::get_mut(&mut cfg.transport).expect("fresh config");
    transport.keep_alive_interval(Some(Duration::from_secs(10)));
    transport.max_idle_timeout(Some(Duration::from_secs(60).try_into()?));
    Ok((cfg, der))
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
                let Some(slot) = gw.slot() else { break };
                let gw = gw.clone();
                let peer = peer.clone();
                tokio::spawn(async move {
                    let _slot = slot;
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
        let (stream, addr) = match listener.accept().await {
            Ok(x) => x,
            Err(e) => {
                // out of file descriptors, or a client that hung up: not a reason to stop
                warn!("accept failed: {e}");
                tokio::time::sleep(Duration::from_millis(100)).await;
                continue;
            }
        };
        let Some(slot) = gw.slot() else { continue };
        let gw = gw.clone();
        tokio::spawn(async move {
            let _slot = slot;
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
    let _ = stream.set_nodelay(true); // frames are small and each one is waited for
    let limits = WebSocketConfig {
        max_message_size: Some(MAX_WS_MESSAGE),
        max_frame_size: Some(MAX_WS_MESSAGE),
        ..Default::default()
    };
    let ws = timeout(
        HELLO_TIMEOUT,
        tokio_tungstenite::accept_async_with_config(stream, Some(limits)),
    )
    .await??;
    let (mut sink, mut source) = ws.split();
    let (up_tx, up_rx) = mpsc::channel::<Vec<u8>>(256);
    let (down_tx, mut down_rx) = mpsc::channel::<Vec<u8>>(256);
    let reader = async move {
        // a client that vanished without closing answers no pings; do not hold its backend slot
        while let Ok(Some(m)) = timeout(WS_IDLE, source.next()).await {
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
        let mut ping = tokio::time::interval(WS_PING);
        ping.reset();
        loop {
            tokio::select! {
                f = down_rx.recv() => match f {
                    Some(f) => sink.send(Message::Binary(f)).await?,
                    None => break,
                },
                _ = ping.tick() => sink.send(Message::Ping(Vec::new())).await?,
            }
        }
        let _ = sink.close().await;
        Ok::<_, anyhow::Error>(())
    };
    let relay = gw.relay(addr.to_string(), up_rx, down_tx);
    let (_, _, r) = tokio::join!(reader, writer, relay);
    r
}

/// Minimal HTTP endpoint for load balancers and Prometheus: `/metrics` in text exposition
/// format, JSON stats on any other path.
pub async fn serve_health(gw: Arc<Gateway>, listener: TcpListener) -> Result<()> {
    loop {
        let Ok((mut s, _)) = listener.accept().await else {
            tokio::time::sleep(Duration::from_millis(100)).await;
            continue;
        };
        let gw = gw.clone();
        tokio::spawn(async move {
            let mut buf = [0u8; 1024];
            let n = match timeout(HELLO_TIMEOUT, s.read(&mut buf)).await {
                Ok(Ok(n)) => n,
                _ => return,
            };
            let (ctype, body) = if buf[..n].starts_with(b"GET /metrics") {
                ("text/plain; version=0.0.4", gw.prometheus())
            } else {
                ("application/json", gw.stats_json().to_string())
            };
            let resp = format!(
                "HTTP/1.1 200 OK\r\ncontent-type: {ctype}\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                body.len(),
            );
            let _ = s.write_all(resp.as_bytes()).await;
        });
    }
}

impl Gateway {
    fn counters(&self) -> [(&'static str, u64); 6] {
        let g = |a: &AtomicU64| a.load(Ordering::Relaxed);
        let s = &self.stats;
        [
            ("connections", g(&s.connections)),
            ("frames_up", g(&s.frames_up)),
            ("frames_down", g(&s.frames_down)),
            ("rejected", g(&s.rejected)),
            ("malformed", g(&s.malformed)),
            ("failovers", g(&s.failovers)),
        ]
    }

    fn active(&self) -> usize {
        self.cfg.max_sessions - self.slots.available_permits()
    }

    fn stats_json(&self) -> Value {
        let mut v = serde_json::json!({
            "ok": true,
            "backends": self.cfg.backends.len(),
            "active_sessions": self.active(),
        });
        for (k, n) in self.counters() {
            v[k] = n.into();
        }
        v
    }

    fn prometheus(&self) -> String {
        let mut out = format!(
            "# TYPE specmesh_gateway_active_sessions gauge\nspecmesh_gateway_active_sessions {}\n",
            self.active()
        );
        for (k, n) in self.counters() {
            out += &format!(
                "# TYPE specmesh_gateway_{k}_total counter\nspecmesh_gateway_{k}_total {n}\n"
            );
        }
        out
    }
}

pub fn log_startup(quic: &SocketAddr, ws: &SocketAddr, backends: &[String]) {
    info!(%quic, %ws, backends = backends.len(), "specmesh-gateway listening");
}
