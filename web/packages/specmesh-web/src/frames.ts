/**
 * SMP/1 codec (see `proto/SMP1.md`). Header `[type: u8][version: u8 = 1]`; control frames
 * carry JSON (keys sorted, compact, non-ASCII escaped, like Python's json.dumps), hot-path
 * frames a little-endian binary layout. Byte-compatible with the Python and Rust codecs.
 */

import { blake2b } from "blakejs";
import { SparseDist } from "./sampling.js";
import { DraftTree } from "./tree.js";

export const VERSION = 1;

export enum FrameType {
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

export enum FinishReason {
  None = 0,
  Stop = 1,
  Length = 2,
  Cancelled = 3,
  Error = 4,
}

export class ProtocolError extends Error {}

export interface ControlMsg {
  kind: "control";
  type: FrameType;
  body: Record<string, unknown>;
}
export interface DraftTreeMsg {
  kind: "draft_tree";
  requestId: number;
  epoch: number;
  baseLen: number;
  tree: DraftTree;
  sampled: boolean;
  conditional: boolean;
  assumeHash: Uint8Array;
  draftUs: number;
}
export interface VerdictMsg {
  kind: "verdict";
  requestId: number;
  epoch: number;
  newLen: number;
  accepted: number[];
  tokens: number[];
  finished: boolean;
  stale: boolean;
  bonus: boolean;
  finishReason: FinishReason;
  verifyUs: number;
  softLabels: SparseDist | null;
}
export interface PolicyMsg {
  kind: "policy";
  maxNodes: number;
  maxDepth: number;
  maxInflight: number;
  loadLevel: number;
  allowConditional: boolean;
  verifyUsBase: number;
  verifyUsPerNode: number;
}
export interface HeartbeatMsg {
  kind: "heartbeat";
  tNs: bigint;
  echo: boolean;
}
export type Message = ControlMsg | DraftTreeMsg | VerdictMsg | PolicyMsg | HeartbeatMsg;

const CONTROL = new Set([1, 2, 3, 4, 5, 6]);

// ------------------------------------------------------------------ canonical JSON
function escapeAscii(s: string): string {
  return s.replace(/[\u0080-￿]/g, (c) => "\\u" + c.charCodeAt(0).toString(16).padStart(4, "0"));
}

export function canonicalJson(v: unknown): string {
  if (v === null || typeof v !== "object") {
    if (typeof v === "number" && Number.isInteger(v)) return String(v);
    return escapeAscii(JSON.stringify(v));
  }
  if (Array.isArray(v)) return "[" + v.map(canonicalJson).join(",") + "]";
  const obj = v as Record<string, unknown>;
  const keys = Object.keys(obj)
    .filter((k) => obj[k] !== undefined)
    .sort();
  return "{" + keys.map((k) => escapeAscii(JSON.stringify(k)) + ":" + canonicalJson(obj[k])).join(",") + "}";
}

// ------------------------------------------------------------------ writer / reader
class Writer {
  private buf = new Uint8Array(256);
  private view = new DataView(this.buf.buffer);
  len = 0;
  private grow(n: number) {
    if (this.len + n <= this.buf.length) return;
    const nb = new Uint8Array(Math.max(this.buf.length * 2, this.len + n));
    nb.set(this.buf);
    this.buf = nb;
    this.view = new DataView(nb.buffer);
  }
  u8(x: number) {
    this.grow(1);
    this.view.setUint8(this.len, x);
    this.len += 1;
  }
  u16(x: number) {
    this.grow(2);
    this.view.setUint16(this.len, x, true);
    this.len += 2;
  }
  i16(x: number) {
    this.grow(2);
    this.view.setInt16(this.len, x, true);
    this.len += 2;
  }
  u32(x: number) {
    this.grow(4);
    this.view.setUint32(this.len, x >>> 0, true);
    this.len += 4;
  }
  u64(x: bigint) {
    this.grow(8);
    this.view.setBigUint64(this.len, x, true);
    this.len += 8;
  }
  bytes(b: Uint8Array) {
    this.grow(b.length);
    this.buf.set(b, this.len);
    this.len += b.length;
  }
  q(d: SparseDist | null) {
    if (!d) return this.u8(0);
    if (d.tokens.length > 255) throw new ProtocolError("sparse distribution has more than 255 entries");
    this.u8(d.tokens.length);
    d.tokens.forEach((t, i) => {
      this.u32(t);
      this.u16(d.weights[i]);
    });
  }
  done(): Uint8Array {
    return this.buf.slice(0, this.len);
  }
}

class Reader {
  private view: DataView;
  pos: number;
  constructor(private buf: Uint8Array, pos = 0) {
    this.view = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
    this.pos = pos;
  }
  private need(n: number) {
    if (this.pos + n > this.buf.length) throw new ProtocolError("frame truncated");
  }
  u8() {
    this.need(1);
    return this.view.getUint8(this.pos++);
  }
  u16() {
    this.need(2);
    const v = this.view.getUint16(this.pos, true);
    this.pos += 2;
    return v;
  }
  i16() {
    this.need(2);
    const v = this.view.getInt16(this.pos, true);
    this.pos += 2;
    return v;
  }
  u32() {
    this.need(4);
    const v = this.view.getUint32(this.pos, true);
    this.pos += 4;
    return v;
  }
  u64() {
    this.need(8);
    const v = this.view.getBigUint64(this.pos, true);
    this.pos += 8;
    return v;
  }
  raw(n: number) {
    this.need(n);
    const out = this.buf.slice(this.pos, this.pos + n);
    this.pos += n;
    return out;
  }
  q(k: number): SparseDist | null {
    if (k === 0) return null;
    const toks: number[] = [];
    const ws: number[] = [];
    for (let i = 0; i < k; i++) {
      toks.push(this.u32());
      ws.push(this.u16());
    }
    try {
      return new SparseDist(toks, ws);
    } catch (e) {
      throw new ProtocolError(`bad sparse distribution: ${(e as Error).message}`);
    }
  }
  done() {
    if (this.pos !== this.buf.length) throw new ProtocolError(`${this.buf.length - this.pos} trailing bytes`);
  }
}

// ------------------------------------------------------------------ encode / decode
export function encode(m: Message): Uint8Array {
  const w = new Writer();
  switch (m.kind) {
    case "control": {
      if (!CONTROL.has(m.type)) throw new ProtocolError("not a control frame type");
      w.u8(m.type);
      w.u8(VERSION);
      w.bytes(new TextEncoder().encode(canonicalJson(m.body)));
      break;
    }
    case "draft_tree": {
      w.u8(FrameType.DraftTree);
      w.u8(VERSION);
      w.u32(m.requestId);
      w.u32(m.epoch);
      w.u32(m.baseLen);
      w.u8((m.conditional ? 1 : 0) | (m.sampled ? 2 : 0));
      w.u32(Math.min(m.draftUs, 0xffffffff));
      if (m.conditional) {
        if (m.assumeHash.length !== 16) throw new ProtocolError("assume_hash must be 16 bytes");
        w.bytes(m.assumeHash);
      }
      w.q(m.sampled ? m.tree.rootQ : null);
      w.u16(m.tree.nodes.length);
      for (const n of m.tree.nodes) {
        const q = m.sampled ? n.childQ : null;
        w.i16(n.parent);
        w.u32(n.token);
        w.u8(n.multiplicity);
        w.u8(n.drafter);
        w.q(q);
      }
      break;
    }
    case "verdict": {
      w.u8(FrameType.Verdict);
      w.u8(VERSION);
      w.u32(m.requestId);
      w.u32(m.epoch);
      w.u8((m.finished ? 1 : 0) | (m.stale ? 2 : 0) | (m.softLabels ? 4 : 0) | (m.bonus ? 8 : 0));
      w.u8(m.finishReason);
      w.u32(m.newLen);
      w.u32(m.verifyUs);
      w.u16(m.accepted.length);
      m.accepted.forEach((a) => w.u16(a));
      w.u16(m.tokens.length);
      m.tokens.forEach((t) => w.u32(t));
      if (m.softLabels) w.q(m.softLabels);
      break;
    }
    case "policy": {
      w.u8(FrameType.Policy);
      w.u8(VERSION);
      w.u16(m.maxNodes);
      w.u8(m.maxDepth);
      w.u8(m.maxInflight);
      w.u8(m.loadLevel);
      w.u8(m.allowConditional ? 1 : 0);
      w.u32(m.verifyUsBase);
      w.u32(m.verifyUsPerNode);
      break;
    }
    case "heartbeat": {
      w.u8(FrameType.Heartbeat);
      w.u8(VERSION);
      w.u64(m.tNs);
      w.u8(m.echo ? 1 : 0);
      break;
    }
  }
  return w.done();
}

export function decode(buf: Uint8Array): Message {
  if (buf.length < 2) throw new ProtocolError("frame shorter than header");
  const type = buf[0];
  if (!(type in FrameType)) throw new ProtocolError(`unknown frame type 0x${type.toString(16)}`);
  if (buf[1] !== VERSION) throw new ProtocolError(`unsupported protocol version ${buf[1]}`);
  if (CONTROL.has(type)) {
    let body: unknown;
    try {
      body = JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(buf.subarray(2)));
    } catch (e) {
      throw new ProtocolError(`bad control body: ${(e as Error).message}`);
    }
    if (body === null || typeof body !== "object" || Array.isArray(body)) {
      throw new ProtocolError("control body must be a JSON object");
    }
    return { kind: "control", type, body: body as Record<string, unknown> };
  }
  const r = new Reader(buf, 2);
  switch (type as FrameType) {
    case FrameType.DraftTree: {
      const requestId = r.u32();
      const epoch = r.u32();
      const baseLen = r.u32();
      const flags = r.u8();
      const draftUs = r.u32();
      const conditional = (flags & 1) !== 0;
      const sampled = (flags & 2) !== 0;
      const assumeHash = conditional ? r.raw(16) : new Uint8Array(0);
      const tree = new DraftTree();
      tree.rootQ = r.q(r.u8());
      const n = r.u16();
      for (let i = 0; i < n; i++) {
        const parent = r.i16();
        if (parent < -1 || parent >= i) throw new ProtocolError(`node ${i}: bad parent ${parent}`);
        const token = r.u32();
        const multiplicity = r.u8();
        const drafter = r.u8();
        const j = tree.add(parent, token, { multiplicity, drafter });
        tree.nodes[j].childQ = r.q(r.u8());
      }
      r.done();
      if (!sampled && (tree.rootQ || tree.nodes.some((x) => x.childQ))) {
        throw new ProtocolError("greedy tree must not carry draft distributions");
      }
      try {
        tree.validate(sampled);
      } catch (e) {
        throw new ProtocolError((e as Error).message);
      }
      return { kind: "draft_tree", requestId, epoch, baseLen, tree, sampled, conditional, assumeHash, draftUs };
    }
    case FrameType.Verdict: {
      const requestId = r.u32();
      const epoch = r.u32();
      const flags = r.u8();
      const finish = r.u8();
      const newLen = r.u32();
      const verifyUs = r.u32();
      const accepted = Array.from({ length: r.u16() }, () => r.u16());
      const tokens = Array.from({ length: r.u16() }, () => r.u32());
      const softLabels = flags & 4 ? r.q(r.u8()) : null;
      r.done();
      if (finish > 4) throw new ProtocolError(`bad finish reason ${finish}`);
      return {
        kind: "verdict",
        requestId,
        epoch,
        newLen,
        accepted,
        tokens,
        finished: (flags & 1) !== 0,
        stale: (flags & 2) !== 0,
        bonus: (flags & 8) !== 0,
        finishReason: finish,
        verifyUs,
        softLabels,
      };
    }
    case FrameType.Policy: {
      const m: PolicyMsg = {
        kind: "policy",
        maxNodes: r.u16(),
        maxDepth: r.u8(),
        maxInflight: r.u8(),
        loadLevel: r.u8(),
        allowConditional: r.u8() !== 0,
        verifyUsBase: r.u32(),
        verifyUsPerNode: r.u32(),
      };
      r.done();
      return m;
    }
    case FrameType.Heartbeat: {
      const tNs = r.u64();
      const echo = r.u8() !== 0;
      r.done();
      return { kind: "heartbeat", tNs, echo };
    }
    default:
      throw new ProtocolError(`unhandled frame type ${type}`);
  }
}

export function control(type: FrameType, body: Record<string, unknown>): ControlMsg {
  return { kind: "control", type, body };
}

// ------------------------------------------------------------------ chain hash
const ZERO: Uint8Array = new Uint8Array(16);

export function chainStep(h: Uint8Array, token: number): Uint8Array {
  const input = new Uint8Array(20);
  input.set(h, 0);
  new DataView(input.buffer).setUint32(16, token >>> 0, true);
  return blake2b(input, undefined, 16);
}

export function chainHash(tokens: Iterable<number>): Uint8Array {
  let h: Uint8Array = ZERO;
  for (const t of tokens) h = chainStep(h, t);
  return h;
}

export function toHex(b: Uint8Array): string {
  return Array.from(b, (x) => x.toString(16).padStart(2, "0")).join("");
}

export function fromHex(s: string): Uint8Array {
  const out = new Uint8Array(s.length / 2);
  for (let i = 0; i < out.length; i++) out[i] = parseInt(s.slice(2 * i, 2 * i + 2), 16);
  return out;
}
