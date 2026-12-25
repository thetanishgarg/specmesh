/** The client's failure handling, against a scripted WebSocket. */
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { type Control, decode, encode, FrameType, SparseDist, SpecMeshClient, SpecMeshError, type Drafter } from "../src/index.js";

type Handler = (s: FakeSocket, m: ReturnType<typeof decode>) => void;
let handler: Handler;
let sockets: FakeSocket[] = [];

class FakeSocket {
  binaryType = "";
  readyState = 0;
  onopen: (() => void) | null = null;
  onerror: (() => void) | null = null;
  onclose: (() => void) | null = null;
  onmessage: ((e: { data: ArrayBuffer }) => void) | null = null;
  sent: ReturnType<typeof decode>[] = [];
  constructor(readonly url: string) {
    sockets.push(this);
    queueMicrotask(() => {
      if (this.readyState) return;
      this.readyState = 1;
      this.onopen?.();
    });
  }
  send(data: Uint8Array): void {
    if (this.readyState !== 1) throw new Error("socket is not open");
    const m = decode(data);
    this.sent.push(m);
    queueMicrotask(() => handler(this, m));
  }
  close(): void {
    if (this.readyState === 3) return;
    this.readyState = 3;
    queueMicrotask(() => this.onclose?.());
  }
  reply(type: FrameType, body: Record<string, unknown>): void {
    const b = encode({ kind: "control", type, body } as Control);
    this.onmessage?.({ data: b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength) as ArrayBuffer });
  }
}

/** Answers HELLO and OPEN_GEN; `onTree` decides what happens to the first tree. */
const server =
  (onTree: (s: FakeSocket, rid: number) => void): Handler =>
  (s, m) => {
    if (m.kind === "control" && m.type === FrameType.Hello) s.reply(FrameType.Welcome, { model: "m", vocab_size: 100 });
    else if (m.kind === "control" && m.type === FrameType.OpenGen) s.reply(FrameType.Prefilled, { request_id: m.body.request_id, prompt_tokens: [1], eos_token_ids: [] });
    else if (m.kind === "draft_tree") onTree(s, m.requestId);
  };

async function drain(c: SpecMeshClient, extra: { signal?: AbortSignal; drafter?: Drafter } = {}): Promise<number[]> {
  const out: number[] = [];
  for await (const t of c.generate({ promptTokens: [1], params: { temperature: 0, maxTokens: 5 }, ...extra })) out.push(...t);
  return out;
}

beforeEach(() => {
  sockets = [];
  vi.stubGlobal("WebSocket", FakeSocket);
});
afterEach(() => vi.unstubAllGlobals());

describe("client failure handling", () => {
  it("rejects connect with the server's reason, and closes the socket", async () => {
    handler = (s) => s.reply(FrameType.Error, { code: "unauthorized", message: "invalid API key" });
    await expect(SpecMeshClient.connect("ws://x")).rejects.toMatchObject({ name: "SpecMeshError", code: "unauthorized", message: "invalid API key" });
    expect(sockets[0].readyState).toBe(3);
  });

  it("times out when nobody answers HELLO", async () => {
    handler = () => {};
    await expect(SpecMeshClient.connect("ws://x", { timeoutMs: 20 })).rejects.toMatchObject({ code: "connection" });
    expect(sockets[0].readyState).toBe(3);
  });

  it("throws when the connection drops instead of ending as if finished", async () => {
    handler = server((s) => s.close());
    const c = await SpecMeshClient.connect("ws://x");
    const closed = vi.fn();
    c.onClosed = closed;
    await expect(drain(c)).rejects.toBeInstanceOf(SpecMeshError);
    expect(c.closed).toBe(true);
    expect(closed).toHaveBeenCalledOnce();
    await expect(drain(c)).rejects.toMatchObject({ code: "connection" });
  });

  it("throws when the server fails an active request, by id or for the whole connection", async () => {
    for (const byId of [true, false]) {
      handler = server((s, rid) => s.reply(FrameType.Error, { code: "protocol", message: "bad", ...(byId ? { request_id: rid } : {}) }));
      const c = await SpecMeshClient.connect("ws://x");
      await expect(drain(c)).rejects.toMatchObject({ code: "protocol" });
      c.close();
    }
  });

  it("aborts while waiting, and tells the server to stop", async () => {
    const ac = new AbortController();
    handler = server(() => ac.abort());
    const c = await SpecMeshClient.connect("ws://x");
    await expect(drain(c, { signal: ac.signal })).rejects.toMatchObject({ name: "AbortError" });
    expect(sockets[0].sent.some((m) => m.kind === "control" && m.type === FrameType.CloseGen)).toBe(true);
    c.close();
  });

  it("goes on without a drafter that throws, and never drafts unknown tokens", async () => {
    const warn = vi.spyOn(console, "warn").mockImplementation(() => {});
    const trees: number[][] = [];
    handler = (s, m) => {
      if (m.kind === "draft_tree") trees.push(m.tree.nodes.map((n) => n.token));
      server((x) => x.close())(s, m);
    };
    const base = { id: 1, name: "d" };
    const broken = { ...base, dist: () => Promise.reject(new Error("GPU lost")) } as unknown as Drafter;
    await expect(drain(await SpecMeshClient.connect("ws://x"), { drafter: broken })).rejects.toBeInstanceOf(SpecMeshError);
    expect(trees).toEqual([[]]);
    expect(warn).toHaveBeenCalled();
    const big = { ...base, dist: async () => new SparseDist([500, 5], [90, 10]) } as unknown as Drafter;
    await expect(drain(await SpecMeshClient.connect("ws://x"), { drafter: big })).rejects.toBeInstanceOf(SpecMeshError);
    expect(trees[1].length).toBeGreaterThan(0);
    expect(trees[1].every((t) => t === 5)).toBe(true);
    warn.mockRestore();
  });
});
