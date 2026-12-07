import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";
import {
  canonicalJson,
  chainHash,
  decode,
  DraftTree,
  encode,
  fromHex,
  LookupDrafter,
  type Message,
  mulberry32,
  ProtocolError,
  SparseDist,
  toHex,
  TreeBuilder,
  type Drafter,
} from "../src/index.js";

const vectors = JSON.parse(readFileSync(resolve(__dirname, "../../../../proto/testvectors/smp1.json"), "utf8"));

function q(d: SparseDist | null) {
  return d ? d.tokens.map((t, i) => [t, d.weights[i]]) : null;
}

function toJson(m: Message): unknown {
  switch (m.kind) {
    case "control":
      return { kind: "control", type: m.type, body: m.body };
    case "draft_tree":
      return {
        kind: "draft_tree",
        request_id: m.requestId,
        epoch: m.epoch,
        base_len: m.baseLen,
        sampled: m.sampled,
        conditional: m.conditional,
        assume_hash: toHex(m.assumeHash),
        draft_us: m.draftUs,
        root_q: m.sampled ? q(m.tree.rootQ) : null,
        nodes: m.tree.nodes.map((n) => ({
          parent: n.parent,
          token: n.token,
          multiplicity: n.multiplicity,
          drafter: n.drafter,
          child_q: m.sampled ? q(n.childQ) : null,
        })),
      };
    case "verdict":
      return {
        kind: "verdict",
        request_id: m.requestId,
        epoch: m.epoch,
        new_len: m.newLen,
        accepted: m.accepted,
        tokens: m.tokens,
        finished: m.finished,
        stale: m.stale,
        bonus: m.bonus,
        finish_reason: m.finishReason,
        verify_us: m.verifyUs,
        soft_labels: q(m.softLabels),
      };
    case "policy":
      return {
        kind: "policy",
        max_nodes: m.maxNodes,
        max_depth: m.maxDepth,
        max_inflight: m.maxInflight,
        load_level: m.loadLevel,
        allow_conditional: m.allowConditional,
        verify_us_base: m.verifyUsBase,
        verify_us_per_node: m.verifyUsPerNode,
      };
    case "heartbeat":
      return { kind: "heartbeat", t_ns: m.tNs, echo: m.echo };
  }
}

describe("SMP/1 golden vectors", () => {
  for (const f of vectors.frames) {
    it(`decodes and re-encodes ${f.name}`, () => {
      const m = decode(fromHex(f.hex));
      const got = JSON.parse(JSON.stringify(toJson(m), (_, v) => (typeof v === "bigint" ? Number(v) : v)));
      const want = f.value;
      if (f.value.kind === "heartbeat") {
        // 64-bit timestamps exceed double precision; compare exactly as bigint
        expect((m as any).tNs).toBe(BigInt("1700000000123456789"));
        want.t_ns = got.t_ns;
      }
      expect(got).toEqual(want);
      expect(toHex(encode(m))).toBe(f.hex);
    });
  }

  it("matches chain hash vectors", () => {
    for (const h of vectors.chain_hash) expect(toHex(chainHash(h.tokens))).toBe(h.hash);
  });

  it("rejects truncated and malformed frames", () => {
    for (const f of vectors.frames) {
      const b = fromHex(f.hex);
      if (b[0] < 0x10) continue;
      for (let cut = 2; cut < b.length; cut++) expect(() => decode(b.subarray(0, cut))).toThrow(ProtocolError);
      const extra = new Uint8Array(b.length + 1);
      extra.set(b);
      expect(() => decode(extra)).toThrow(ProtocolError);
    }
    expect(() => decode(new Uint8Array([0x7f, 1]))).toThrow(ProtocolError);
    expect(() => decode(new Uint8Array([0x01, 9, 123, 125]))).toThrow(ProtocolError);
    const rand = mulberry32(1);
    for (let i = 0; i < 5000; i++) {
      const b = Uint8Array.from({ length: Math.floor(rand() * 64) }, () => Math.floor(rand() * 256));
      if (b.length > 1) {
        b[0] = [0x10, 0x11, 0x12, 0x13][i % 4];
        b[1] = 1;
      }
      try {
        decode(b);
      } catch (e) {
        expect(e).toBeInstanceOf(ProtocolError);
      }
    }
  });

  it("writes canonical JSON like Python", () => {
    expect(canonicalJson({ b: 1, a: "héllo ✓", c: [1, { z: true, y: null }] })).toBe(
      '{"a":"h\\u00e9llo \\u2713","b":1,"c":[1,{"y":null,"z":true}]}',
    );
  });
});

describe("sampling and trees", () => {
  it("quantises like Python (largest weight 65535, round half up)", () => {
    const d = SparseDist.fromPairs([7, 9, 70000], [0.5, 0.25, 0.1]);
    expect(d.weights).toEqual([65535, 32768, 13107]);
    expect(d.probs.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 12);
  });

  it("lookup drafter copies spans", async () => {
    const lk = new LookupDrafter(3);
    lk.observe([1, 2, 3, 4, 5, 9, 1, 2, 3]);
    expect((await lk.dist([1, 2, 3]))!.top()[0]).toBe(4);
    expect(await lk.dist([77, 78])).toBeNull();
  });

  it("builder makes valid greedy and sampled trees", async () => {
    // deterministic fake model: next token = (last * 3 + 1) % 50 with prob 0.7
    const fake: Drafter = {
      name: "fake",
      id: 1,
      async dist(ctx) {
        const nxt = (ctx[ctx.length - 1] * 3 + 1) % 50;
        return SparseDist.fromPairs([nxt, (nxt + 1) % 50, (nxt + 2) % 50], [0.7, 0.2, 0.1]);
      },
    };
    const b = new TreeBuilder();
    const cost = { tEval: 1e-4, tVnode: 1e-4, rtt: 0.05 };
    const g = await b.build([1, 2], fake, { temperature: 0, maxTokens: 10 }, 20, cost);
    expect(g.tree.length).toBeGreaterThan(3);
    g.tree.validate(false);
    expect(g.tree.nodes[0].token).toBe(7);
    const s = await b.build([1, 2], fake, { temperature: 1, maxTokens: 10 }, 20, cost);
    expect(s.tree.length).toBeGreaterThan(0);
    s.tree.validate(true);
    const none = await b.build([1, 2], fake, { temperature: 0, maxTokens: 10 }, 1e9, cost);
    expect(none.tree.length).toBe(0);
    expect(DraftTree.chain([1, 2, 3]).pathTokens(2)).toEqual([1, 2, 3]);
  });
});
