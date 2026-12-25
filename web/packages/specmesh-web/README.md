# @specmesh/web

Browser client for [SpecMesh](https://github.com/thetanishgarg/specmesh): the visitor's device
drafts tokens, your server verifies them, and the output is what the server's model would have
produced alone.

```ts
import { LookupDrafter, SpecMeshClient, SpecMeshError } from "@specmesh/web";

const client = await SpecMeshClient.connect("wss://gpu.example.com", { apiKey });
try {
  for await (const tokens of client.generate({
    messages: [{ role: "user", content: "Hello" }],
    params: { temperature: 0, maxTokens: 256 },
    drafter: new LookupDrafter(),
    signal, // optional AbortSignal
  })) {
    // token ids; decode them with the target model's tokenizer
  }
} catch (e) {
  if (e instanceof SpecMeshError) console.error(e.code, e.message); // refused, failed or disconnected
}
```

`TransformersDrafter` drafts with a small model through WebGPU (needs
`@huggingface/transformers`); it must share the target model's tokenizer. `@specmesh/web/react`
has a `useSpecMeshChat` hook that reconnects when needed.

An API key in a web page is readable by every visitor. Give browsers short-lived or
rate-limited keys of their own, never the key your backend uses.
