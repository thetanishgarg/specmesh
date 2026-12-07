/**
 * TypeScript client against a real Python SpecMesh server (toy backend).
 * Needs a Python with `specmesh` installed: set SPECMESH_PYTHON, or have it on PATH.
 */
import { execFileSync, spawn, type ChildProcess } from "node:child_process";
import { createServer } from "node:net";
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import { LookupDrafter, SpecMeshClient } from "../src/index.js";

const PY = process.env.SPECMESH_PYTHON ?? "python3";

function havePython(): boolean {
  try {
    execFileSync(PY, ["-c", "import specmesh"], { stdio: "ignore" });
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

/** A prompt whose greedy continuation repeats text already in the prompt. */
function copyPrompt(): number[] {
  const code = `
import json, numpy as np
from specmesh.drafters import ToyLM, ToySpec
lm = ToyLM(ToySpec(vocab_size=512))
def greedy(ctx, n):
    ctx = list(ctx); out = []
    for _ in range(n):
        t = int(np.argmax(lm.logits(ctx))); ctx.append(t); out.append(t)
    return out
seed = [11, 12]; ref = greedy(seed, 120)
for k in range(40, 120):
    a = seed + ref[:k]
    if lm.regime(a) == 0:
        print(json.dumps(a + seed + ref[:20])); break`;
  return JSON.parse(execFileSync(PY, ["-c", code]).toString());
}

function plainGreedy(prompt: number[], n: number): number[] {
  const code = `
import json, numpy as np
from specmesh.drafters import ToyLM, ToySpec
lm = ToyLM(ToySpec(vocab_size=512)); ctx = ${JSON.stringify(prompt)}; out = []
for _ in range(${n}):
    t = int(np.argmax(lm.logits(ctx))); ctx.append(t); out.append(t)
    if t == 0: break
print(json.dumps(out))`;
  return JSON.parse(execFileSync(PY, ["-c", code]).toString());
}

const enabled = havePython();

describe.skipIf(!enabled)("interop with the Python server", () => {
  let proc: ChildProcess;
  let url = "";

  beforeAll(async () => {
    const port = await freePort();
    proc = spawn(PY, ["-m", "specmesh.cli", "serve", "--backend", "toy", "--host", "127.0.0.1", "--port", String(port), "--toy-step-ms", "0", "--keys-db", ":memory:"], { stdio: "ignore" });
    url = `ws://127.0.0.1:${port}`;
    for (let i = 0; i < 100; i++) {
      try {
        const r = await fetch(`http://127.0.0.1:${port}/healthz`);
        if (r.ok) return;
      } catch {
        /* not up yet */
      }
      await new Promise((r) => setTimeout(r, 100));
    }
    throw new Error("server did not start");
  }, 20_000);

  afterAll(() => {
    proc?.kill();
  });

  it("greedy generation matches plain greedy decoding, and drafts get accepted", async () => {
    const client = await SpecMeshClient.connect(url);
    expect(client.info.model).toBe("toy-512");
    // the target's continuation repeats text from the prompt, so lookup drafts are accepted
    const prompt = copyPrompt();
    const want = plainGreedy(prompt, 40);
    const got: number[] = [];
    for await (const t of client.generate({ promptTokens: prompt, params: { temperature: 0, maxTokens: 40 }, drafter: new LookupDrafter() })) {
      got.push(...t);
    }
    expect(got).toEqual(want);
    expect(client.stats.draftsAccepted).toBeGreaterThan(0);
    // no drafter at all still works (plain decoding through the protocol)
    const got2: number[] = [];
    for await (const t of client.generate({ promptTokens: [5, 6, 7], params: { temperature: 0, maxTokens: 10 } })) got2.push(...t);
    expect(got2).toEqual(plainGreedy([5, 6, 7], 10));
    // sampled mode runs and respects max tokens
    let n = 0;
    for await (const t of client.generate({ promptTokens: [9], params: { temperature: 0.9, maxTokens: 25, seed: 1 }, drafter: new LookupDrafter() })) n += t.length;
    expect(n).toBeGreaterThan(0);
    expect(n).toBeLessThanOrEqual(25);
    client.close();
  }, 30_000);
});
