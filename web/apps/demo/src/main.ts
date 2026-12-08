import { LookupDrafter, NGramDrafter, SpecMeshClient, TransformersDrafter, type Drafter } from "@specmesh/web";

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const status = (s: string) => ($("status").innerHTML = s);

const MAX_TOKENS = 160;
const NO_SPACE_BEFORE = new Set([".", ",", ":", ";", "!", "?", ")", "'s"]);

/** What the page knows about the server it is talking to. */
interface ServerInfo {
  url: string;
  model: string;
  words: string[] | null; // demo servers publish their vocabulary
  corpus: number[] | null; // ... and the text their drafter can learn from
}

let server: ServerInfo | null = null;
let neural: TransformersDrafter | null = null;
let neuralDecode: ((ids: number[]) => string) | null = null;

const params = new URLSearchParams(location.search);
const defaultUrl =
  params.get("server") ??
  (location.protocol.startsWith("http") && location.port ? `${location.protocol === "https:" ? "wss" : "ws"}://${location.host}` : "ws://localhost:8642");
($("url") as HTMLInputElement).value = defaultUrl;
if (params.get("prompt")) ($("prompt") as HTMLTextAreaElement).value = params.get("prompt")!;

$("drafter").addEventListener("change", () => {
  $("modelRow").hidden = ($("drafter") as HTMLSelectElement).value !== "transformers";
});
$("race").addEventListener("change", () => {
  $("raceBox").classList.toggle("single", !($("race") as HTMLInputElement).checked);
});

function httpBase(wsUrl: string): string {
  return wsUrl.replace(/^ws/, "http").replace(/\/smp\/?$/, "").replace(/\/$/, "");
}

async function connectInfo(url: string): Promise<ServerInfo> {
  if (server && server.url === url) return server;
  status("Connecting…");
  const probe = await SpecMeshClient.connect(url, { clientName: "specmesh-demo" });
  const model = probe.info.model;
  probe.close();
  let words: string[] | null = null;
  let corpus: number[] | null = null;
  try {
    const r = await fetch(`${httpBase(url)}/v1/demo`);
    if (r.ok) {
      const body = await r.json();
      words = body.words;
      corpus = body.corpus_tokens;
    }
  } catch {
    /* not a demo server */
  }
  server = { url, model, words, corpus };
  status(`Connected to <b>${model}</b>`);
  return server;
}

/** Each token's text as it appears in the output (the demo vocabulary's spacing rules). */
function pieces(info: ServerInfo, ids: number[], prevPiece: string): string[] {
  const out: string[] = [];
  let prev = prevPiece;
  for (const t of ids) {
    if (info.words) {
      const w = t > 1 && t < info.words.length ? info.words[t] : "";
      let p = "";
      if (w === "\n") p = "\n\n";
      else if (w) p = !prev || prev === "\n\n" || NO_SPACE_BEFORE.has(w) ? w : " " + w;
      out.push(p);
      if (p) prev = p;
    } else {
      out.push(`${t} `);
    }
  }
  return out;
}

async function makeDrafter(info: ServerInfo): Promise<Drafter> {
  const kind = ($("drafter") as HTMLSelectElement).value;
  if (kind === "ngram") {
    if (info.corpus) return new NGramDrafter(info.corpus, 3);
    status(`Connected to <b>${info.model}</b> · not a demo server, using prompt lookup`);
    return new LookupDrafter();
  }
  if (kind === "lookup") return new LookupDrafter();
  const model = ($("model") as HTMLInputElement).value;
  if (!neural) {
    status("Downloading draft model…");
    neural = new TransformersDrafter(model);
    await neural.load();
    try {
      const name = "@huggingface/transformers";
      const tf: any = await import(/* @vite-ignore */ name);
      const tok = await tf.AutoTokenizer.from_pretrained(model);
      neuralDecode = (ids) => tok.decode(ids, { skip_special_tokens: true });
    } catch {
      neuralDecode = null;
    }
  }
  return neural;
}

interface LaneResult {
  tokens: number[];
  seconds: number;
}

async function runLane(prefix: "p" | "s", info: ServerInfo, drafter: Drafter | null, prompt: string): Promise<LaneResult> {
  const out = $(prefix + "-out");
  out.textContent = "";
  $(prefix + "-tps").textContent = "–";
  $(prefix + "-tpr").textContent = "–";
  ($(prefix + "-bar") as HTMLElement).style.width = "0";
  if (prefix === "s") $("s-acc").textContent = "0";
  const client = await SpecMeshClient.connect(info.url, { clientName: "specmesh-demo" });
  const t0 = performance.now();
  const all: number[] = [];
  let accepted = 0;
  let prev = "";
  try {
    for await (const toks of client.generate({
      messages: [{ role: "user", content: prompt }],
      params: { temperature: 0, maxTokens: MAX_TOKENS },
      drafter,
    })) {
      const acc = client.stats.draftsAccepted - accepted;
      accepted = client.stats.draftsAccepted;
      all.push(...toks);
      if (neuralDecode && drafter === neural) {
        out.textContent = neuralDecode(all);
      } else {
        const ps = pieces(info, toks, prev);
        ps.forEach((p, i) => {
          if (!p) return;
          prev = p;
          const lead = p.match(/^\s*/)![0];
          if (lead) out.appendChild(document.createTextNode(lead));
          const span = document.createElement("span");
          span.textContent = p.slice(lead.length);
          if (i < acc && drafter) span.className = "tok-d";
          out.appendChild(span);
        });
      }
      out.scrollTop = out.scrollHeight;
      const secs = (performance.now() - t0) / 1000;
      $(prefix + "-tps").textContent = (all.length / secs).toFixed(1);
      $(prefix + "-tpr").textContent = (all.length / Math.max(client.stats.rounds, 1)).toFixed(2);
      ($(prefix + "-bar") as HTMLElement).style.width = `${Math.min(100, (100 * all.length) / MAX_TOKENS)}%`;
      if (prefix === "s") $("s-acc").textContent = String(accepted);
    }
  } finally {
    client.close();
  }
  return { tokens: all, seconds: (performance.now() - t0) / 1000 };
}

$("go").addEventListener("click", async () => {
  const btn = $("go") as HTMLButtonElement;
  btn.disabled = true;
  const result = $("result");
  result.classList.remove("show");
  try {
    const info = await connectInfo(($("url") as HTMLInputElement).value.trim());
    const drafter = await makeDrafter(info);
    const prompt = ($("prompt") as HTMLTextAreaElement).value;
    const race = ($("race") as HTMLInputElement).checked;
    status(`Connected to <b>${info.model}</b> · drafting with ${drafter.name}`);
    const [plain, spec] = await Promise.all([
      race ? runLane("p", info, null, prompt) : Promise.resolve(null),
      runLane("s", info, drafter, prompt),
    ]);
    if (plain) {
      const same = plain.tokens.length === spec.tokens.length && plain.tokens.every((t, i) => t === spec.tokens[i]);
      const speedup = spec.tokens.length / spec.seconds / (plain.tokens.length / plain.seconds);
      result.innerHTML = same
        ? `<span class="ok">✓ Identical output</span> <span>${spec.tokens.length} tokens · <b>${speedup.toFixed(1)}× faster</b> with SpecMesh · ${$("s-acc").textContent} tokens drafted in this browser</span>`
        : `<span class="bad">Outputs differ</span> <span>(this should never happen; please report it)</span>`;
      result.classList.add("show");
    }
  } catch (e) {
    status(`Error: ${(e as Error).message}`);
  } finally {
    btn.disabled = false;
  }
});

if (params.has("autorun")) $("go").click();
