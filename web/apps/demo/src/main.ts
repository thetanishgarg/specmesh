import { LookupDrafter, SpecMeshClient, TransformersDrafter, type Drafter } from "@specmesh/web";

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const status = (s: string) => ($("status").textContent = s);

let client: SpecMeshClient | null = null;
let clientUrl = "";
let neural: TransformersDrafter | null = null;
let decodeFn: ((ids: number[]) => string) | null = null;

$("drafter").addEventListener("change", () => {
  $("modelRow").hidden = ($("drafter") as HTMLSelectElement).value !== "transformers";
});

async function ensureClient(url: string): Promise<SpecMeshClient> {
  if (client && clientUrl === url) return client;
  client?.close();
  status("Connecting…");
  client = await SpecMeshClient.connect(url, { clientName: "specmesh-demo" });
  clientUrl = url;
  status(`Connected · ${client.info.model}`);
  return client;
}

async function getDrafter(): Promise<Drafter> {
  const kind = ($("drafter") as HTMLSelectElement).value;
  if (kind !== "transformers") return new LookupDrafter();
  const model = ($("model") as HTMLInputElement).value;
  if (!neural) {
    status("Downloading draft model…");
    neural = new TransformersDrafter(model);
    await neural.load();
    try {
      const name = "@huggingface/transformers";
      const tf: any = await import(/* @vite-ignore */ name);
      const tok = await tf.AutoTokenizer.from_pretrained(model);
      decodeFn = (ids) => tok.decode(ids, { skip_special_tokens: true });
    } catch {
      decodeFn = null;
    }
  }
  return neural;
}

$("go").addEventListener("click", async () => {
  const btn = $("go") as HTMLButtonElement;
  btn.disabled = true;
  const out = $("out");
  out.textContent = "";
  try {
    const c = await ensureClient(($("url") as HTMLInputElement).value);
    const drafter = await getDrafter();
    status(`Generating · drafting with ${drafter.name}`);
    const before = { ...c.stats };
    const t0 = performance.now();
    const all: number[] = [];
    let accepted = 0;
    for await (const toks of c.generate({
      messages: [{ role: "user", content: ($("prompt") as HTMLTextAreaElement).value }],
      params: { temperature: 0, maxTokens: 256 },
      drafter,
    })) {
      all.push(...toks);
      const acc = c.stats.draftsAccepted - before.draftsAccepted - accepted;
      accepted += acc;
      if (decodeFn) {
        out.textContent = decodeFn(all);
      } else {
        toks.forEach((t, i) => {
          const span = document.createElement("span");
          span.textContent = String(t) + " ";
          if (i < acc) span.className = "tok-d";
          out.appendChild(span);
        });
      }
      const rounds = c.stats.rounds - before.rounds;
      $("acc").textContent = String(accepted);
      $("tpr").textContent = (all.length / Math.max(rounds, 1)).toFixed(2);
      $("tps").textContent = (all.length / ((performance.now() - t0) / 1000)).toFixed(1);
      $("sent").textContent = String(c.stats.draftsSent - before.draftsSent);
    }
    status(`Done · ${all.length} tokens`);
  } catch (e) {
    status(`Error: ${(e as Error).message}`);
  } finally {
    btn.disabled = false;
  }
});
