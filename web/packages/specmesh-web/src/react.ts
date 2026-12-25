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

  const connect = useCallback(async () => {
    const c = await SpecMeshClient.connect(url, { apiKey: opts.apiKey });
    c.onClosed = () => {
      if (clientRef.current === c) setConnected(false);
    };
    return c;
  }, [url, opts.apiKey]);

  const mounted = useRef(0);
  useEffect(() => {
    const me = ++mounted.current;
    connect()
      .then((c) => {
        if (me !== mounted.current) return c.close();
        clientRef.current = c;
        setConnected(true);
      })
      .catch((e: Error) => me === mounted.current && setError(e.message));
    return () => {
      mounted.current++;
      const c = clientRef.current;
      clientRef.current = null;
      c?.close();
      setConnected(false);
    };
  }, [connect]);

  const send = useCallback(
    async (messages: { role: string; content: string }[]) => {
      setBusy(true);
      setTokens([]);
      setError(null);
      try {
        const me = mounted.current;
        let c = clientRef.current;
        if (!c || c.closed) {
          c = await connect(); // the phone slept, or the server restarted
          if (me !== mounted.current) return c.close();
          clientRef.current = c;
          setConnected(true);
        }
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
    [connect, opts.drafter, opts.params, opts.onTokens],
  );

  return { connected, busy, tokens, text: opts.decode ? opts.decode(tokens) : "", stats, error, send };
}
