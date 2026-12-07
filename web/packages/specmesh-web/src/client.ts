/**
 * Browser (and Node 22+) client for SMP/1 over WebSocket.
 *
 * ```ts
 * const client = await SpecMeshClient.connect("wss://gpu.example.com");
 * const drafter = new LookupDrafter();
 * for await (const tokens of client.generate({ messages, params: { temperature: 0, maxTokens: 256 }, drafter })) {
 *   ...
 * }
 * ```
 *
 * The draft-verify loop keeps one tree in flight; the Python and Rust clients additionally
 * pipeline conditional trees (algorithm A3).
 */

import { Calibrator, TreeBuilder, type CostModel } from "./builder.js";
import type { Drafter } from "./drafters.js";
import {
  control,
  decode,
  encode,
  FinishReason,
  FrameType,
  type Message,
  type PolicyMsg,
  type VerdictMsg,
} from "./frames.js";
import { samplingToJson, type SamplingParams } from "./sampling.js";
import { DraftTree } from "./tree.js";

export interface ServerInfo {
  model: string;
  tokenizer: string;
  vocabSize: number;
  eosTokenIds: number[];
  serverVersion: string;
}

export interface GenerateOptions {
  params: SamplingParams;
  promptTokens?: number[];
  prompt?: string;
  messages?: { role: string; content: string }[];
  drafter?: Drafter | null;
  signal?: AbortSignal;
}

export interface ClientStats {
  rounds: number;
  tokens: number;
  draftsSent: number;
  draftsAccepted: number;
  stale: number;
}

type Pending = { resolve: (b: Record<string, unknown>) => void; reject: (e: Error) => void };

export class SpecMeshClient {
  info: ServerInfo = { model: "", tokenizer: "", vocabSize: 0, eosTokenIds: [], serverVersion: "" };
  policy: PolicyMsg = {
    kind: "policy",
    maxNodes: 32,
    maxDepth: 12,
    maxInflight: 1,
    loadLevel: 0,
    allowConditional: false,
    verifyUsBase: 10_000,
    verifyUsPerNode: 100,
  };
  rtt = 0.05;
  stats: ClientStats = { rounds: 0, tokens: 0, draftsSent: 0, draftsAccepted: 0, stale: 0 };
  readonly builder = new TreeBuilder();
  private nextId = 1;
  private opens = new Map<number, Pending>();
  private queues = new Map<number, VerdictMsg[]>();
  private waiters = new Map<number, () => void>();
  private welcome: Pending | null = null;
  private pinger: ReturnType<typeof setInterval> | null = null;
  private throughput = 20; // tokens per second, learned

  private constructor(private ws: WebSocket) {}

  static async connect(url: string, opts: { apiKey?: string; clientName?: string } = {}): Promise<SpecMeshClient> {
    let u = url.replace(/\/$/, "");
    if (!u.endsWith("/smp")) u += "/smp";
    u = u.replace(/^http/, "ws");
    const ws = new WebSocket(u);
    ws.binaryType = "arraybuffer";
    const client = new SpecMeshClient(ws);
    await new Promise<void>((resolve, reject) => {
      ws.onopen = () => resolve();
      ws.onerror = () => reject(new Error(`cannot connect to ${u}`));
    });
    ws.onmessage = (ev) => client.onFrame(new Uint8Array(ev.data as ArrayBuffer));
    ws.onclose = () => client.onClose();
    const body = await new Promise<Record<string, unknown>>((resolve, reject) => {
      client.welcome = { resolve, reject };
      client.send(control(FrameType.Hello, { protocol: 1, client: opts.clientName ?? "specmesh-web", api_key: opts.apiKey ?? "" }));
    });
    client.info = {
      model: String(body.model ?? ""),
      tokenizer: String(body.tokenizer ?? ""),
      vocabSize: Number(body.vocab_size ?? 0),
      eosTokenIds: (body.eos_token_ids as number[]) ?? [],
      serverVersion: String(body.server_version ?? ""),
    };
    client.pinger = setInterval(() => {
      client.send({ kind: "heartbeat", tNs: BigInt(Math.round(performance.now() * 1e6)), echo: false });
    }, 2000);
    return client;
  }

  close(): void {
    if (this.pinger) clearInterval(this.pinger);
    this.ws.close();
  }

  private send(m: Message): void {
    this.ws.send(encode(m));
  }

  private onClose(): void {
    if (this.pinger) clearInterval(this.pinger);
    const err = new Error("connection closed");
    this.welcome?.reject(err);
    for (const p of this.opens.values()) p.reject(err);
    for (const [rid, q] of this.queues) {
      q.push({ kind: "verdict", requestId: rid, epoch: 0, newLen: 0, accepted: [], tokens: [], finished: true, stale: true, bonus: false, finishReason: FinishReason.Error, verifyUs: 0, softLabels: null });
      this.waiters.get(rid)?.();
    }
  }

  private onFrame(buf: Uint8Array): void {
    let m: Message;
    try {
      m = decode(buf);
    } catch {
      return;
    }
    if (m.kind === "verdict") {
      const q = this.queues.get(m.requestId);
      if (q) {
        q.push(m);
        this.waiters.get(m.requestId)?.();
      }
    } else if (m.kind === "policy") {
      this.policy = m;
    } else if (m.kind === "heartbeat" && m.echo) {
      const rtt = (performance.now() * 1e6 - Number(m.tNs)) / 1e9;
      this.rtt = 0.8 * this.rtt + 0.2 * rtt;
    } else if (m.kind === "control") {
      if (m.type === FrameType.Welcome) this.welcome?.resolve(m.body);
      else if (m.type === FrameType.Prefilled) {
        const p = this.opens.get(Number(m.body.request_id));
        this.opens.delete(Number(m.body.request_id));
        p?.resolve(m.body);
      } else if (m.type === FrameType.Error) {
        const rid = m.body.request_id;
        const err = new Error(String(m.body.message ?? "server error"));
        if (rid !== undefined && rid !== null && this.opens.has(Number(rid))) {
          this.opens.get(Number(rid))!.reject(err);
          this.opens.delete(Number(rid));
        } else if (this.welcome && this.info.model === "") {
          this.welcome.reject(err);
        }
      }
    }
  }

  private async nextVerdict(rid: number, signal?: AbortSignal): Promise<VerdictMsg> {
    const q = this.queues.get(rid)!;
    while (!q.length) {
      if (signal?.aborted) throw new Error("aborted");
      await new Promise<void>((resolve) => {
        this.waiters.set(rid, resolve);
        signal?.addEventListener("abort", () => resolve(), { once: true });
      });
    }
    return q.shift()!;
  }

  /** Stream committed tokens for one request. */
  async *generate(opts: GenerateOptions): AsyncGenerator<number[], FinishReason> {
    const rid = this.nextId++;
    this.queues.set(rid, []);
    const body: Record<string, unknown> = { request_id: rid, sampling: samplingToJson(opts.params) };
    if (opts.promptTokens) body.prompt_tokens = opts.promptTokens;
    else if (opts.messages) body.messages = opts.messages;
    else if (opts.prompt !== undefined) body.prompt = opts.prompt;
    else throw new Error("need promptTokens, prompt or messages");
    const pre = await new Promise<Record<string, unknown>>((resolve, reject) => {
      this.opens.set(rid, { resolve, reject });
      this.send(control(FrameType.OpenGen, body));
    });
    const committed = [...(pre.prompt_tokens as number[])];
    const drafter = opts.drafter ?? null;
    drafter?.reset?.();
    drafter?.observe?.(committed);
    const sampled = opts.params.temperature > 0;
    let epoch = 0;
    let finish = FinishReason.None;
    let last = performance.now();
    try {
      while (true) {
        this.builder.limits.maxNodes = this.policy.maxNodes;
        this.builder.limits.maxDepth = this.policy.maxDepth;
        const cost: CostModel = {
          tEval: 0.004,
          tVnode: this.policy.verifyUsPerNode / 1e6,
          rtt: this.rtt,
        };
        const built = drafter
          ? await this.builder.build(committed, drafter, opts.params, this.throughput, cost)
          : { tree: new DraftTree(), feats: [], seconds: 0, evals: 0 };
        epoch++;
        this.send({
          kind: "draft_tree",
          requestId: rid,
          epoch,
          baseLen: committed.length,
          tree: built.tree,
          sampled,
          conditional: false,
          assumeHash: new Uint8Array(0),
          draftUs: Math.round(built.seconds * 1e6),
        });
        this.stats.draftsSent += built.tree.length;
        let v: VerdictMsg;
        do {
          v = await this.nextVerdict(rid, opts.signal);
          if (v.stale) this.stats.stale++;
        } while (v.stale && !v.finished && v.epoch !== epoch);
        if (v.stale) {
          finish = v.finishReason;
          if (v.finished) return finish;
          continue;
        }
        const now = performance.now();
        const secs = Math.max((now - last) / 1000, 1e-4);
        last = now;
        this.throughput = 0.85 * this.throughput + 0.15 * (v.tokens.length / secs);
        if (built.tree.length) this.builder.learn(built, v.accepted, sampled, v.bonus);
        committed.push(...v.tokens);
        drafter?.observe?.(v.tokens);
        this.stats.rounds++;
        this.stats.tokens += v.tokens.length;
        this.stats.draftsAccepted += v.accepted.length;
        if (v.tokens.length) yield v.tokens;
        if (v.finished) {
          finish = v.finishReason;
          return finish;
        }
      }
    } finally {
      this.queues.delete(rid);
      this.waiters.delete(rid);
      if (this.ws.readyState === 1) this.send(control(FrameType.CloseGen, { request_id: rid }));
    }
  }
}

export { Calibrator };
