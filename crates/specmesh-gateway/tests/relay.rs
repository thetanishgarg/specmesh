//! Gateway end to end: QUIC and WebSocket clients relayed to a mock SMP/1 backend.

use std::collections::HashSet;
use std::sync::Arc;
use std::time::Duration;

use futures_util::{SinkExt, StreamExt};
use serde_json::json;
use specmesh_core::frame_stream;
use specmesh_core::frames::{decode, encode, Frame, FrameType, StreamDecoder};
use specmesh_gateway::{
    pick_backend, serve_quic, serve_ws, server_config, sha256_hex, Config, Gateway,
};
use tokio::net::TcpListener;
use tokio_tungstenite::tungstenite::Message;

/// A backend that answers HELLO with WELCOME (naming itself) and echoes heartbeats.
async fn mock_backend(name: &'static str) -> String {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        loop {
            let (s, _) = listener.accept().await.unwrap();
            tokio::spawn(async move {
                let mut ws = tokio_tungstenite::accept_async(s).await.unwrap();
                while let Some(Ok(Message::Binary(b))) = ws.next().await {
                    let reply = match decode(&b).unwrap() {
                        Frame::Control {
                            kind: FrameType::Hello,
                            ..
                        } => Frame::Control {
                            kind: FrameType::Welcome,
                            body: json!({"model": name}),
                        },
                        Frame::Heartbeat { t_ns, .. } => Frame::Heartbeat { t_ns, echo: true },
                        _ => continue,
                    };
                    ws.send(Message::Binary(encode(&reply).unwrap()))
                        .await
                        .unwrap();
                }
            });
        }
    });
    format!("ws://{addr}/smp")
}

fn hello(key: &str, session: &str) -> Vec<u8> {
    encode(&Frame::Control {
        kind: FrameType::Hello,
        body: json!({"protocol": 1, "api_key": key, "session": session}),
    })
    .unwrap()
}

async fn start(
    backends: Vec<String>,
    keys: HashSet<String>,
) -> (std::net::SocketAddr, std::net::SocketAddr, Vec<u8>) {
    let gw = Gateway::new(Config {
        backends,
        key_hashes: keys,
        max_sessions: 100,
    });
    let (qcfg, cert_der) = server_config(None).unwrap();
    let endpoint = quinn::Endpoint::server(qcfg, "127.0.0.1:0".parse().unwrap()).unwrap();
    let qaddr = endpoint.local_addr().unwrap();
    let ws = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let waddr = ws.local_addr().unwrap();
    tokio::spawn(serve_quic(gw.clone(), endpoint));
    tokio::spawn(serve_ws(gw, ws));
    (qaddr, waddr, cert_der)
}

fn quic_client(cert_der: Vec<u8>) -> quinn::Endpoint {
    let mut roots = rustls::RootCertStore::empty();
    roots
        .add(rustls::pki_types::CertificateDer::from(cert_der))
        .unwrap();
    let mut tls = rustls::ClientConfig::builder()
        .with_root_certificates(roots)
        .with_no_client_auth();
    tls.alpn_protocols = vec![b"smp/1".to_vec()];
    let crypto = quinn::crypto::rustls::QuicClientConfig::try_from(tls).unwrap();
    let mut ep = quinn::Endpoint::client("127.0.0.1:0".parse().unwrap()).unwrap();
    ep.set_default_client_config(quinn::ClientConfig::new(Arc::new(crypto)));
    ep
}

async fn quic_exchange(
    ep: &quinn::Endpoint,
    addr: std::net::SocketAddr,
    frames: Vec<Vec<u8>>,
    expect: usize,
) -> Vec<Frame> {
    let conn = ep.connect(addr, "localhost").unwrap().await.unwrap();
    let (mut send, mut recv) = conn.open_bi().await.unwrap();
    for f in frames {
        send.write_all(&frame_stream(&f)).await.unwrap();
    }
    let mut dec = StreamDecoder::default();
    let mut out = Vec::new();
    let mut buf = vec![0u8; 4096];
    while out.len() < expect {
        let n = tokio::time::timeout(Duration::from_secs(5), recv.read(&mut buf))
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        for f in dec.feed(&buf[..n]).unwrap() {
            out.push(decode(&f).unwrap());
        }
    }
    out
}

#[tokio::test]
async fn quic_and_ws_relay_to_backend() {
    let b = mock_backend("alpha").await;
    let (qaddr, waddr, cert) = start(vec![b], HashSet::new()).await;
    // QUIC
    let ep = quic_client(cert);
    let hb = encode(&Frame::Heartbeat {
        t_ns: 42,
        echo: false,
    })
    .unwrap();
    let got = quic_exchange(&ep, qaddr, vec![hello("", "s1"), hb.clone()], 2).await;
    assert!(
        matches!(&got[0], Frame::Control { kind: FrameType::Welcome, body } if body["model"] == "alpha")
    );
    assert_eq!(
        got[1],
        Frame::Heartbeat {
            t_ns: 42,
            echo: true
        }
    );
    // WebSocket
    let (mut ws, _) = tokio_tungstenite::connect_async(format!("ws://{waddr}/smp"))
        .await
        .unwrap();
    ws.send(Message::Binary(hello("", "s2"))).await.unwrap();
    // malformed frames are answered at the edge, not forwarded
    ws.send(Message::Binary(vec![0x99, 1, 2, 3])).await.unwrap();
    ws.send(Message::Binary(hb)).await.unwrap();
    let mut got = Vec::new();
    while got.len() < 3 {
        if let Some(Ok(Message::Binary(b))) = ws.next().await {
            got.push(decode(&b).unwrap());
        }
    }
    assert!(matches!(
        &got[0],
        Frame::Control {
            kind: FrameType::Welcome,
            ..
        }
    ));
    let rest = &got[1..]; // the error and the backend's answer may arrive in either order
    assert!(rest.contains(&Frame::Heartbeat {
        t_ns: 42,
        echo: true
    }));
    assert!(rest.iter().any(|f| matches!(
        f,
        Frame::Control { kind: FrameType::Error, body } if body["code"] == "protocol"
    )));
}

/// A URL nothing listens on.
async fn dead_backend() -> String {
    let l = TcpListener::bind("127.0.0.1:0").await.unwrap();
    format!("ws://{}/smp", l.local_addr().unwrap())
}

#[tokio::test]
async fn sessions_fail_over_when_a_backend_is_down() {
    let live = mock_backend("live").await;
    let (qaddr, _, cert) = start(vec![dead_backend().await, live], HashSet::new()).await;
    let ep = quic_client(cert);
    for i in 0..8 {
        // about half of these prefer the dead backend
        let got = quic_exchange(&ep, qaddr, vec![hello("", &format!("s{i}"))], 1).await;
        assert!(matches!(&got[0], Frame::Control { body, .. } if body["model"] == "live"));
    }
}

#[tokio::test]
async fn no_backend_is_reported_to_the_client() {
    let (qaddr, _, cert) = start(vec![dead_backend().await], HashSet::new()).await;
    let ep = quic_client(cert);
    let got = quic_exchange(&ep, qaddr, vec![hello("", "x")], 1).await;
    assert!(
        matches!(&got[0], Frame::Control { kind: FrameType::Error, body } if body["code"] == "unavailable")
    );
}

#[test]
fn tls_key_formats() {
    // cert-manager and openssl write SEC1 / PKCS#1 keys by default, not only PKCS#8
    let ck = rcgen::generate_simple_self_signed(vec!["localhost".to_string()]).unwrap();
    let dir = std::env::temp_dir().join(format!("specmesh-tls-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (cert, key) = (dir.join("tls.crt"), dir.join("tls.key"));
    std::fs::write(&cert, ck.cert.pem()).unwrap();
    let load = || server_config(Some((cert.to_str().unwrap(), key.to_str().unwrap())));
    std::fs::write(&key, ck.key_pair.serialize_pem()).unwrap();
    load().unwrap();
    let sec1 = std::process::Command::new("openssl")
        .args(["ec", "-in"])
        .arg(&key)
        .output();
    if let Ok(out) = sec1 {
        if out.stdout.starts_with(b"-----BEGIN EC PRIVATE KEY") {
            std::fs::write(&key, out.stdout).unwrap();
            load().unwrap();
        }
    }
    std::fs::write(&key, "nonsense").unwrap();
    assert!(load().is_err());
    std::fs::remove_dir_all(&dir).unwrap();
}

#[tokio::test]
async fn api_keys_checked_at_the_edge() {
    let b = mock_backend("beta").await;
    let mut keys = HashSet::new();
    keys.insert(sha256_hex(b"sm-good"));
    let (qaddr, _, cert) = start(vec![b], keys).await;
    let ep = quic_client(cert);
    let got = quic_exchange(&ep, qaddr, vec![hello("sm-bad", "x")], 1).await;
    assert!(
        matches!(&got[0], Frame::Control { kind: FrameType::Error, body } if body["code"] == "unauthorized")
    );
    let got = quic_exchange(&ep, qaddr, vec![hello("sm-good", "x")], 1).await;
    assert!(matches!(
        &got[0],
        Frame::Control {
            kind: FrameType::Welcome,
            ..
        }
    ));
}

#[tokio::test]
async fn sticky_rendezvous_routing() {
    let a = mock_backend("a").await;
    let b = mock_backend("b").await;
    let c = mock_backend("c").await;
    let backends = vec![a, b, c];
    // the same session key always maps to the same backend; keys spread over all backends
    let mut seen = HashSet::new();
    for i in 0..60 {
        let k = format!("session-{i}");
        let first = pick_backend(&backends, &k).unwrap().clone();
        assert_eq!(&first, pick_backend(&backends, &k).unwrap());
        seen.insert(first);
    }
    assert_eq!(seen.len(), 3);
    // removing a backend only moves the keys that were on it
    let fewer = vec![backends[0].clone(), backends[1].clone()];
    for i in 0..60 {
        let k = format!("session-{i}");
        let before = pick_backend(&backends, &k).unwrap();
        if before != &backends[2] {
            assert_eq!(before, pick_backend(&fewer, &k).unwrap());
        }
    }
    let (qaddr, _, cert) = start(backends.clone(), HashSet::new()).await;
    let ep = quic_client(cert);
    let expect = pick_backend(&backends, "sticky-key").unwrap().clone();
    for _ in 0..3 {
        let got = quic_exchange(&ep, qaddr, vec![hello("", "sticky-key")], 1).await;
        let Frame::Control { body, .. } = &got[0] else {
            panic!()
        };
        let name = body["model"].as_str().unwrap();
        let idx = ["a", "b", "c"].iter().position(|n| *n == name).unwrap();
        assert_eq!(backends[idx], expect);
    }
}

#[test]
fn sha256_known_answers() {
    assert_eq!(
        sha256_hex(b""),
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    );
    assert_eq!(
        sha256_hex(b"abc"),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
    let long = vec![b'a'; 1000];
    assert_eq!(
        sha256_hex(&long),
        "41edece42d63e8d9bf515a9ba6932e1c20cbc9f5a5d134645adb5db1b9737ea3"
    );
}
