//! SMP/1 frames. Header `[type: u8][version: u8 = 1]`; control frames carry UTF-8 JSON,
//! hot-path frames a fixed little-endian layout. See `proto/SMP1.md`.

use crate::tree::{DraftTree, SparseDist};
use serde_json::Value;
use thiserror::Error;

pub const VERSION: u8 = 1;
pub const MAX_FRAME: usize = 1 << 20;

#[derive(Debug, Error, PartialEq, Eq)]
pub enum ProtocolError {
    #[error("frame truncated")]
    Truncated,
    #[error("{0} trailing bytes")]
    Trailing(usize),
    #[error("unknown frame type 0x{0:02x}")]
    UnknownType(u8),
    #[error("unsupported protocol version {0}")]
    Version(u8),
    #[error("bad control body: {0}")]
    BadControl(String),
    #[error("invalid frame: {0}")]
    Invalid(String),
    #[error("frame too large")]
    TooLarge,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum FrameType {
    Hello = 0x01,
    Welcome = 0x02,
    OpenGen = 0x03,
    Prefilled = 0x04,
    CloseGen = 0x05,
    Error = 0x06,
    DraftTree = 0x10,
    Verdict = 0x11,
    Policy = 0x12,
    Heartbeat = 0x13,
}

impl FrameType {
    pub fn from_u8(b: u8) -> Result<Self, ProtocolError> {
        Ok(match b {
            0x01 => Self::Hello,
            0x02 => Self::Welcome,
            0x03 => Self::OpenGen,
            0x04 => Self::Prefilled,
            0x05 => Self::CloseGen,
            0x06 => Self::Error,
            0x10 => Self::DraftTree,
            0x11 => Self::Verdict,
            0x12 => Self::Policy,
            0x13 => Self::Heartbeat,
            other => return Err(ProtocolError::UnknownType(other)),
        })
    }

    pub fn is_control(self) -> bool {
        (self as u8) < 0x10
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum FinishReason {
    None = 0,
    Stop = 1,
    Length = 2,
    Cancelled = 3,
    Error = 4,
}

#[derive(Clone, Debug, PartialEq)]
pub struct DraftTreeMsg {
    pub request_id: u32,
    pub epoch: u32,
    pub base_len: u32,
    pub tree: DraftTree,
    pub sampled: bool,
    pub conditional: bool,
    pub assume_hash: Vec<u8>,
    pub draft_us: u32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct VerdictMsg {
    pub request_id: u32,
    pub epoch: u32,
    pub new_len: u32,
    pub accepted: Vec<u16>,
    pub tokens: Vec<u32>,
    pub finished: bool,
    pub stale: bool,
    pub bonus: bool,
    pub finish_reason: FinishReason,
    pub verify_us: u32,
    pub soft_labels: Option<SparseDist>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PolicyMsg {
    pub max_nodes: u16,
    pub max_depth: u8,
    pub max_inflight: u8,
    pub load_level: u8,
    pub allow_conditional: bool,
    pub verify_us_base: u32,
    pub verify_us_per_node: u32,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Frame {
    Control { kind: FrameType, body: Value },
    DraftTree(DraftTreeMsg),
    Verdict(VerdictMsg),
    Policy(PolicyMsg),
    Heartbeat { t_ns: u64, echo: bool },
}

const TREE_CONDITIONAL: u8 = 0x01;
const TREE_SAMPLED: u8 = 0x02;
const V_FINISHED: u8 = 0x01;
const V_STALE: u8 = 0x02;
const V_SOFT: u8 = 0x04;
const V_BONUS: u8 = 0x08;

// ------------------------------------------------------------------ reader
struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], ProtocolError> {
        if self.pos + n > self.buf.len() {
            return Err(ProtocolError::Truncated);
        }
        let s = &self.buf[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }
    fn u8(&mut self) -> Result<u8, ProtocolError> {
        Ok(self.take(1)?[0])
    }
    fn u16(&mut self) -> Result<u16, ProtocolError> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }
    fn i16(&mut self) -> Result<i16, ProtocolError> {
        Ok(i16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }
    fn u32(&mut self) -> Result<u32, ProtocolError> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> Result<u64, ProtocolError> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn done(&self) -> Result<(), ProtocolError> {
        if self.pos != self.buf.len() {
            return Err(ProtocolError::Trailing(self.buf.len() - self.pos));
        }
        Ok(())
    }
    fn q(&mut self, k: u8) -> Result<Option<SparseDist>, ProtocolError> {
        if k == 0 {
            return Ok(None);
        }
        let mut toks = Vec::with_capacity(k as usize);
        let mut ws = Vec::with_capacity(k as usize);
        for _ in 0..k {
            toks.push(self.u32()?);
            ws.push(self.u16()?);
        }
        SparseDist::new(toks, ws)
            .map(Some)
            .map_err(|e| ProtocolError::Invalid(format!("bad sparse distribution: {e}")))
    }
}

fn put_q(out: &mut Vec<u8>, q: Option<&SparseDist>) -> Result<(), ProtocolError> {
    match q {
        None => out.push(0),
        Some(q) => {
            if q.tokens.len() > 255 {
                return Err(ProtocolError::Invalid(
                    "sparse distribution has more than 255 entries".into(),
                ));
            }
            out.push(q.tokens.len() as u8);
            for (t, w) in q.tokens.iter().zip(&q.weights) {
                out.extend_from_slice(&t.to_le_bytes());
                out.extend_from_slice(&w.to_le_bytes());
            }
        }
    }
    Ok(())
}

// ------------------------------------------------------------------ encode
/// Escape non-ASCII characters as `\uXXXX` (UTF-16, surrogate pairs), like Python's json.
fn ascii_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        if ch.is_ascii() {
            out.push(ch);
        } else {
            let mut units = [0u16; 2];
            for u in ch.encode_utf16(&mut units) {
                out.push_str(&format!("\\u{:04x}", u));
            }
        }
    }
    out
}

/// Serialize JSON exactly like Python's `json.dumps(sort_keys=True, separators=(",", ":"))`.
pub fn canonical_json(v: &Value) -> String {
    match v {
        Value::Object(m) => {
            let mut keys: Vec<&String> = m.keys().collect();
            keys.sort();
            let parts: Vec<String> = keys
                .into_iter()
                .map(|k| {
                    format!(
                        "{}:{}",
                        ascii_escape(&serde_json::to_string(k).unwrap()),
                        canonical_json(&m[k])
                    )
                })
                .collect();
            format!("{{{}}}", parts.join(","))
        }
        Value::Array(a) => format!(
            "[{}]",
            a.iter().map(canonical_json).collect::<Vec<_>>().join(",")
        ),
        Value::String(_) => ascii_escape(&serde_json::to_string(v).unwrap()),
        other => serde_json::to_string(other).unwrap(),
    }
}

pub fn encode(frame: &Frame) -> Result<Vec<u8>, ProtocolError> {
    let mut out = Vec::with_capacity(64);
    match frame {
        Frame::Control { kind, body } => {
            if !kind.is_control() {
                return Err(ProtocolError::Invalid("not a control frame type".into()));
            }
            out.push(*kind as u8);
            out.push(VERSION);
            out.extend_from_slice(canonical_json(body).as_bytes());
        }
        Frame::DraftTree(m) => {
            out.push(FrameType::DraftTree as u8);
            out.push(VERSION);
            let flags = (if m.conditional { TREE_CONDITIONAL } else { 0 })
                | (if m.sampled { TREE_SAMPLED } else { 0 });
            out.extend_from_slice(&m.request_id.to_le_bytes());
            out.extend_from_slice(&m.epoch.to_le_bytes());
            out.extend_from_slice(&m.base_len.to_le_bytes());
            out.push(flags);
            out.extend_from_slice(&m.draft_us.to_le_bytes());
            if m.conditional {
                if m.assume_hash.len() != 16 {
                    return Err(ProtocolError::Invalid(
                        "assume_hash must be 16 bytes".into(),
                    ));
                }
                out.extend_from_slice(&m.assume_hash);
            }
            put_q(
                &mut out,
                if m.sampled {
                    m.tree.root_q.as_ref()
                } else {
                    None
                },
            )?;
            out.extend_from_slice(&(m.tree.nodes.len() as u16).to_le_bytes());
            for n in &m.tree.nodes {
                let q = if m.sampled { n.child_q.as_ref() } else { None };
                out.extend_from_slice(&(n.parent as i16).to_le_bytes());
                out.extend_from_slice(&n.token.to_le_bytes());
                out.push(n.multiplicity);
                out.push(n.drafter);
                match q {
                    None => out.push(0),
                    Some(q) => {
                        out.push(q.tokens.len() as u8);
                        for (t, w) in q.tokens.iter().zip(&q.weights) {
                            out.extend_from_slice(&t.to_le_bytes());
                            out.extend_from_slice(&w.to_le_bytes());
                        }
                    }
                }
            }
        }
        Frame::Verdict(m) => {
            out.push(FrameType::Verdict as u8);
            out.push(VERSION);
            let flags = (if m.finished { V_FINISHED } else { 0 })
                | (if m.stale { V_STALE } else { 0 })
                | (if m.soft_labels.is_some() { V_SOFT } else { 0 })
                | (if m.bonus { V_BONUS } else { 0 });
            out.extend_from_slice(&m.request_id.to_le_bytes());
            out.extend_from_slice(&m.epoch.to_le_bytes());
            out.push(flags);
            out.push(m.finish_reason as u8);
            out.extend_from_slice(&m.new_len.to_le_bytes());
            out.extend_from_slice(&m.verify_us.to_le_bytes());
            out.extend_from_slice(&(m.accepted.len() as u16).to_le_bytes());
            for a in &m.accepted {
                out.extend_from_slice(&a.to_le_bytes());
            }
            out.extend_from_slice(&(m.tokens.len() as u16).to_le_bytes());
            for t in &m.tokens {
                out.extend_from_slice(&t.to_le_bytes());
            }
            if let Some(q) = &m.soft_labels {
                put_q(&mut out, Some(q))?;
            }
        }
        Frame::Policy(p) => {
            out.push(FrameType::Policy as u8);
            out.push(VERSION);
            out.extend_from_slice(&p.max_nodes.to_le_bytes());
            out.push(p.max_depth);
            out.push(p.max_inflight);
            out.push(p.load_level);
            out.push(p.allow_conditional as u8);
            out.extend_from_slice(&p.verify_us_base.to_le_bytes());
            out.extend_from_slice(&p.verify_us_per_node.to_le_bytes());
        }
        Frame::Heartbeat { t_ns, echo } => {
            out.push(FrameType::Heartbeat as u8);
            out.push(VERSION);
            out.extend_from_slice(&t_ns.to_le_bytes());
            out.push(*echo as u8);
        }
    }
    Ok(out)
}

// ------------------------------------------------------------------ decode
pub fn decode(buf: &[u8]) -> Result<Frame, ProtocolError> {
    if buf.len() < 2 {
        return Err(ProtocolError::Truncated);
    }
    let kind = FrameType::from_u8(buf[0])?;
    if buf[1] != VERSION {
        return Err(ProtocolError::Version(buf[1]));
    }
    if kind.is_control() {
        let body: Value = serde_json::from_slice(&buf[2..])
            .map_err(|e| ProtocolError::BadControl(e.to_string()))?;
        if !body.is_object() {
            return Err(ProtocolError::BadControl(
                "control body must be a JSON object".into(),
            ));
        }
        return Ok(Frame::Control { kind, body });
    }
    let mut r = Reader { buf, pos: 2 };
    match kind {
        FrameType::DraftTree => {
            let request_id = r.u32()?;
            let epoch = r.u32()?;
            let base_len = r.u32()?;
            let flags = r.u8()?;
            let draft_us = r.u32()?;
            let conditional = flags & TREE_CONDITIONAL != 0;
            let sampled = flags & TREE_SAMPLED != 0;
            let assume_hash = if conditional {
                r.take(16)?.to_vec()
            } else {
                Vec::new()
            };
            let rk = r.u8()?;
            let mut tree = DraftTree {
                root_q: r.q(rk)?,
                nodes: Vec::new(),
            };
            let n = r.u16()? as usize;
            for i in 0..n {
                let parent = r.i16()? as i32;
                if parent < -1 || parent >= i as i32 {
                    return Err(ProtocolError::Invalid(format!(
                        "node {i}: bad parent {parent}"
                    )));
                }
                let token = r.u32()?;
                let multiplicity = r.u8()?;
                let drafter = r.u8()?;
                let qk = r.u8()?;
                let child_q = r.q(qk)?;
                tree.nodes.push(crate::tree::DraftNode {
                    parent,
                    token,
                    multiplicity,
                    drafter,
                    child_q,
                });
            }
            r.done()?;
            if !sampled && (tree.root_q.is_some() || tree.nodes.iter().any(|n| n.child_q.is_some()))
            {
                return Err(ProtocolError::Invalid(
                    "greedy tree must not carry draft distributions".into(),
                ));
            }
            tree.validate(sampled).map_err(ProtocolError::Invalid)?;
            Ok(Frame::DraftTree(DraftTreeMsg {
                request_id,
                epoch,
                base_len,
                tree,
                sampled,
                conditional,
                assume_hash,
                draft_us,
            }))
        }
        FrameType::Verdict => {
            let request_id = r.u32()?;
            let epoch = r.u32()?;
            let flags = r.u8()?;
            let finish = r.u8()?;
            let new_len = r.u32()?;
            let verify_us = r.u32()?;
            let na = r.u16()?;
            let accepted = (0..na).map(|_| r.u16()).collect::<Result<Vec<_>, _>>()?;
            let nt = r.u16()?;
            let tokens = (0..nt).map(|_| r.u32()).collect::<Result<Vec<_>, _>>()?;
            let soft_labels = if flags & V_SOFT != 0 {
                let k = r.u8()?;
                r.q(k)?
            } else {
                None
            };
            r.done()?;
            let finish_reason = match finish {
                0 => FinishReason::None,
                1 => FinishReason::Stop,
                2 => FinishReason::Length,
                3 => FinishReason::Cancelled,
                4 => FinishReason::Error,
                x => return Err(ProtocolError::Invalid(format!("bad finish reason {x}"))),
            };
            Ok(Frame::Verdict(VerdictMsg {
                request_id,
                epoch,
                new_len,
                accepted,
                tokens,
                finished: flags & V_FINISHED != 0,
                stale: flags & V_STALE != 0,
                bonus: flags & V_BONUS != 0,
                finish_reason,
                verify_us,
                soft_labels,
            }))
        }
        FrameType::Policy => {
            let p = PolicyMsg {
                max_nodes: r.u16()?,
                max_depth: r.u8()?,
                max_inflight: r.u8()?,
                load_level: r.u8()?,
                allow_conditional: r.u8()? != 0,
                verify_us_base: r.u32()?,
                verify_us_per_node: r.u32()?,
            };
            r.done()?;
            Ok(Frame::Policy(p))
        }
        FrameType::Heartbeat => {
            let t_ns = r.u64()?;
            let echo = r.u8()? != 0;
            r.done()?;
            Ok(Frame::Heartbeat { t_ns, echo })
        }
        _ => unreachable!("control frames handled above"),
    }
}

// ------------------------------------------------------------------ byte streams
/// Length-prefix a frame (`u32` little-endian) for byte-stream transports.
pub fn frame_stream(frame: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(frame.len() + 4);
    out.extend_from_slice(&(frame.len() as u32).to_le_bytes());
    out.extend_from_slice(frame);
    out
}

/// Incremental splitter for length-prefixed frames.
#[derive(Default)]
pub struct StreamDecoder {
    buf: Vec<u8>,
}

impl StreamDecoder {
    pub fn feed(&mut self, data: &[u8]) -> Result<Vec<Vec<u8>>, ProtocolError> {
        self.buf.extend_from_slice(data);
        let mut out = Vec::new();
        loop {
            if self.buf.len() < 4 {
                break;
            }
            let n = u32::from_le_bytes(self.buf[..4].try_into().unwrap()) as usize;
            if n > MAX_FRAME {
                return Err(ProtocolError::TooLarge);
            }
            if self.buf.len() < 4 + n {
                break;
            }
            out.push(self.buf[4..4 + n].to_vec());
            self.buf.drain(..4 + n);
        }
        Ok(out)
    }
}
