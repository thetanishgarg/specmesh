/**
 * The browser drafter path the live demo uses: a demo server, its published training text,
 * an NGramDrafter, and a plain run to compare against.
 */
import { execFileSync, spawn, type ChildProcess } from "node:child_process";
import { createServer } from "node:net";
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import { NGramDrafter, SpecMeshClient } from "../src/index.js";

const PY = process.env.SPECMESH_PYTHON ?? "python3";

function havePython(): boolean {
  try {
    execFileSync(PY, ["-c", "import specmesh.demo"], { stdio: "ignore" });
    return true;
  } catch {
    return false;
  }
}

async function freePort(): Promise<number> {
  return new Promise((resolve) => {
    const s = createServer();
    s.listen(0, "127.0.0.1", () => {
      const port = (s.address() as any).port;
      s.close(() => resolve(port));
    });
  });
}

describe.skipIf(!havePython())("demo server with the n-gram browser drafter", () => {
  let proc: ChildProcess;
  let port = 0;

  beforeAll(async () => {
    port = await freePort();
    proc = spawn(PY, ["-m", "specmesh.cli", "serve", "--backend", "demo", "--host", "127.0.0.1", "--port", String(port), "--toy-step-ms", "1", "--keys-db", ":memory:"], { stdio: "ignore" });
    for (let i = 0; i < 100; i++) {
      try {
        if ((await fetch(`http://127.0.0.1:${port}/healthz`)).ok) return;
      } catch {
        /* not up yet */
      }
      await new Promise((r) => setTimeout(r, 100));
    }
    throw new Error("server did not start");
  }, 20_000);

  afterAll(() => proc?.kill());

  it("drafts most tokens and matches plain decoding exactly", async () => {
    const demo = (await (await fetch(`http://127.0.0.1:${port}/v1/demo`)).json()) as { words: string[]; corpus_tokens: number[] };
    expect(demo.words.length).toBeGreaterThan(100);
    const messages = [{ role: "user" as const, content: "The lighthouse stood" }];
    const params = { temperature: 0, maxTokens: 100 };

    const plain = await SpecMeshClient.connect(`ws://127.0.0.1:${port}`);
    expect(plain.info.model).toMatch(/^specmesh-demo/);
    const want: number[] = [];
    for await (const t of plain.generate({ messages, params })) want.push(...t);

    const spec = await SpecMeshClient.connect(`ws://127.0.0.1:${port}`);
    const got: number[] = [];
    for await (const t of spec.generate({ messages, params, drafter: new NGramDrafter(demo.corpus_tokens) })) got.push(...t);

    expect(got).toEqual(want);
    expect(want.length).toBe(100);
    expect(spec.stats.draftsAccepted).toBeGreaterThan(50);
    expect(spec.stats.rounds).toBeLessThan(plain.stats.rounds / 2);
    expect(demo.words[want[0]]).toBe("at"); // "The lighthouse stood at the end of ..."
    plain.close();
    spec.close();
  }, 30_000);
});
