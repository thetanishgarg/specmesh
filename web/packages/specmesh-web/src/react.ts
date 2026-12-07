/**
 * React hook: chat with a SpecMesh server, drafting on this device.
 *
 * ```tsx
 * const { send, text, busy, stats } = useSpecMeshChat("wss://gpu.example.com", { drafter });
 * ```
 *
 * Text decoding needs the target model's tokenizer; pass `decode` (for example from
 * transformers.js `AutoTokenizer`) or receive raw token ids through `onTokens`.
 */

import { useCallback, useEffect, useRef, useState } from "react";
import { SpecMeshClient, type ClientStats } from "./client.js";
import type { Drafter } from "./drafters.js";
import type { SamplingParams } from "./sampling.js";

export interface ChatOptions {
  apiKey?: string;
  drafter?: Drafter | null;
  params?: Partial<SamplingParams>;
  decode?: (tokens: number[]) => string;
  onTokens?: (tokens: number[]) => void;
}

export function useSpecMeshChat(url: string, opts: ChatOptions = {}) {
  const clientRef = useRef<SpecMeshClient | null>(null);
  const [connected, setConnected] = useState(false);
  const [busy, setBusy] = useState(false);
  const [tokens, setTokens] = useState<number[]>([]);
  const [stats, setStats] = useState<ClientStats | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    SpecMeshClient.connect(url, { apiKey: opts.apiKey })
      .then((c) => {
        if (cancelled) return c.close();
        clientRef.current = c;
        setConnected(true);
      })
      .catch((e: Error) => setError(e.message));
    return () => {
      cancelled = true;
      clientRef.current?.close();
      clientRef.current = null;
      setConnected(false);
    };
  }, [url, opts.apiKey]);

  const send = useCallback(
    async (messages: { role: string; content: string }[]) => {
      const c = clientRef.current;
      if (!c) throw new Error("not connected");
      setBusy(true);
      setTokens([]);
      setError(null);
      try {
        const params: SamplingParams = { temperature: 0.7, maxTokens: 512, ...opts.params };
        for await (const t of c.generate({ messages, params, drafter: opts.drafter ?? null })) {
          opts.onTokens?.(t);
          setTokens((prev) => [...prev, ...t]);
          setStats({ ...c.stats });
        }
      } catch (e) {
        setError((e as Error).message);
      } finally {
        setBusy(false);
      }
    },
    [opts.drafter, opts.params, opts.onTokens],
  );

  return { connected, busy, tokens, text: opts.decode ? opts.decode(tokens) : "", stats, error, send };
}
