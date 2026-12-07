"""Command line interface: ``specmesh serve | connect | keys | bench | replay | doctor | demo``."""

from __future__ import annotations

import argparse
import asyncio
import importlib
import json
import logging
import sys
from typing import Any

from ._version import __version__


def _setup_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )


# ============================================================================ serve
def cmd_serve(a: argparse.Namespace) -> int:
    from .server.app import ServerConfig, create_app
    from .tokenizers import load_tokenizer

    cfg = ServerConfig(
        host=a.host,
        port=a.port,
        require_auth=a.auth,
        keys_db=a.keys_db,
        target_step_ms=a.target_step_ms,
        max_nodes_per_session=a.max_nodes,
        max_context=a.max_context,
    )
    from aiohttp import web

    if a.backend == "toy":
        from .backends.toy import ToyBackend
        from .drafters.toy import ToySpec

        spec = ToySpec(vocab_size=a.vocab)
        backend: Any = ToyBackend(
            spec, step_base_s=a.toy_step_ms / 1000, step_per_node_s=a.toy_step_ms / 1000 / 200
        )
        tok = load_tokenizer("toy", a.vocab)
        app = create_app(backend, tok, cfg)
    elif a.backend == "hf":
        if not a.model:
            print("--model is required for --backend hf", file=sys.stderr)
            return 2
        from .backends.hf import HFBackend

        tok = load_tokenizer(a.tokenizer or a.model)
        backend = HFBackend(
            a.model, device=a.device, dtype=a.dtype, tokenizer_eos=list(tok.eos_token_ids)
        )
        app = create_app(backend, tok, cfg)
    elif a.backend == "vllm":
        if not a.model:
            print("--model is required for --backend vllm", file=sys.stderr)
            return 2
        from .vllm_plugin.engine import build_vllm_engine

        tok = load_tokenizer(a.tokenizer or a.model)
        engine = build_vllm_engine(a.model, tok, num_speculative_tokens=a.spec_tokens)
        app = create_app(None, tok, cfg, engine=engine)
    else:  # pragma: no cover - argparse restricts choices
        return 2
    logging.getLogger("specmesh").info(
        "SpecMesh %s serving %s on http://%s:%d "
        "(SMP/1 at /smp, OpenAI API at /v1, dashboard at /dashboard)",
        __version__,
        a.backend,
        a.host,
        a.port,
    )
    web.run_app(app, host=a.host, port=a.port, print=None)
    return 0


# ============================================================================ connect
def cmd_connect(a: argparse.Namespace) -> int:
    from .client.daemon import Daemon, DaemonConfig
    from .drafters.factory import make_drafter
    from .tokenizers import load_tokenizer

    tok = load_tokenizer(a.tokenizer, a.vocab)
    drafter = make_drafter(a.drafter, vocab_size=tok.vocab_size, adapter=a.adapter)
    learner = None
    if a.learn:
        from .drafters.hf import HFDrafter
        from .learn.lora import DrafterLearner

        if not isinstance(drafter, HFDrafter):
            print("--learn currently needs an hf: drafter", file=sys.stderr)
            return 2
        learner = DrafterLearner(drafter)
    cfg = DaemonConfig(
        server=a.server,
        api_key=a.api_key,
        host=a.host,
        port=a.port,
        pipelining=not a.no_pipelining,
        learn=a.learn,
    )
    d = Daemon(cfg, tok, drafter, learner)
    logging.getLogger("specmesh").info(
        "OpenAI-compatible endpoint on http://%s:%d/v1 -> %s", a.host, a.port, a.server
    )
    d.run()
    return 0


# ============================================================================ keys
def cmd_keys(a: argparse.Namespace) -> int:
    from .server.auth import KeyStore

    ks = KeyStore(a.keys_db)
    if a.action == "create":
        if not a.name:
            print("name required", file=sys.stderr)
            return 2
        print(ks.create(a.name, rpm=a.rpm))
    elif a.action == "list":
        for name, rpm, _created, revoked in ks.list():
            print(f"{name}\trpm={rpm}\t{'revoked' if revoked else 'active'}")
    elif a.action == "revoke":
        n = ks.revoke(a.name or "")
        print(f"revoked {n} key(s)")
    return 0


# ============================================================================ bench
def cmd_bench(a: argparse.Namespace) -> int:
    from .bench.harness import SimConfig, main_sim, run_remote, to_markdown

    if a.mode == "sim":
        cfg = SimConfig(
            links=tuple(a.links.split(",")),
            users=tuple(int(u) for u in a.users.split(",")),
            strategies=tuple(a.strategies.split(",")),
            max_tokens=a.max_tokens,
            step_base_ms=a.step_ms,
            drafter_noise=a.noise,
            draft_ms=a.draft_ms,
            temperature=a.temperature,
            requests_per_user=a.requests,
            tpot_target_ms=a.tpot_ms,
        )
        report = main_sim(cfg, a.out)
        print(to_markdown(report))
        return 0
    from .drafters.factory import make_drafter
    from .tokenizers import load_tokenizer

    tok = load_tokenizer(a.tokenizer, a.vocab)
    drafter = make_drafter(a.drafter, vocab_size=tok.vocab_size)
    if a.prompts:
        with open(a.prompts) as f:
            prompts = [line.strip() for line in f if line.strip()]
    else:
        prompts = ["Tell me about speculative decoding."] * 16
    rows = []
    for strategy in a.strategies.split(","):
        for users in (int(u) for u in a.users.split(",")):
            res = asyncio.run(
                run_remote(
                    a.url,
                    drafter=None if strategy == "plain" else drafter,
                    prompts=prompts,
                    users=users,
                    link=a.links.split(",")[0],
                    max_tokens=a.max_tokens,
                    temperature=a.temperature,
                    strategy=strategy,
                    api_key=a.api_key,
                )
            )
            rows.append(res.__dict__)
            print(json.dumps(res.__dict__), file=sys.stderr)
    if a.out:
        with open(a.out, "w") as f:
            json.dump(rows, f, indent=1)
    print("| strategy | users | tok/s per user | TPOT p95 (ms) | tokens/round | nodes/token |")
    print("| --- | --- | --- | --- | --- | --- |")
    for r in rows:
        print(
            f"| {r['strategy']} | {r['users']} | {r['tokens_per_s_user']:.1f} | "
            f"{r['tpot_ms_p95']:.1f} | {r['tokens_per_round']:.2f} | {r['nodes_per_token']:.2f} |"
        )
    return 0


# ============================================================================ replay
def cmd_replay(a: argparse.Namespace) -> int:
    import numpy as np

    from . import replay as R

    data = np.load(a.traces)
    passages = [data[k] for k in sorted(data.files)]
    rng = np.random.default_rng(a.seed)
    pooled = float(np.concatenate(passages).mean())
    ac = R.lag_autocorr(np.concatenate(passages), 1)
    print(f"passages={len(passages)} mean_acceptance={pooled:.3f} lag1_autocorr={ac:.3f}")
    print("gamma\tlandmark\treplay\terror_%")
    for g in [int(x) for x in a.gammas.split(",")]:
        reps = [R.replay(p, g, rng, replays=a.replays)[0] for p in passages]
        reps = [r for r in reps if np.isfinite(r)]
        rep = float(np.mean(reps))
        lm = R.landmark_tokens(pooled, g)
        print(f"{g}\t{lm:.3f}\t\t{rep:.3f}\t{100 * (lm / rep - 1):+.1f}")
    return 0


# ============================================================================ doctor
def cmd_doctor(a: argparse.Namespace) -> int:
    print(f"specmesh {__version__} on Python {sys.version.split()[0]}")
    for mod in (
        "numpy",
        "aiohttp",
        "torch",
        "transformers",
        "peft",
        "vllm",
        "mlx",
        "mlx_lm",
        "llama_cpp",
    ):
        try:
            m = importlib.import_module(mod)
            print(f"  [ok]   {mod} {getattr(m, '__version__', '')}")
        except Exception:
            print(f"  [--]   {mod} not installed")
    try:
        import torch

        cuda, mps = torch.cuda.is_available(), torch.backends.mps.is_available()
        print(f"  cuda available: {cuda}  mps available: {mps}")
    except Exception:
        pass
    if a.server:
        from .client.connection import WSConnection
        from .tokenizers import load_tokenizer

        async def probe() -> int:
            conn = await WSConnection(a.server, api_key=a.api_key).connect()
            i = conn.info
            print(f"  server: model={i.model} version={i.server_version} tokenizer={i.tokenizer}")
            await asyncio.sleep(2.5)
            print(f"  round trip: {conn.rtt * 1000:.1f} ms")
            rc = 0
            if a.tokenizer:
                local = load_tokenizer(a.tokenizer, a.vocab).fingerprint
                ok = local == conn.info.tokenizer
                print(
                    f"  tokenizer match: {'yes' if ok else 'NO - drafts would never be accepted'}"
                )
                rc = 0 if ok else 1
            await conn.close()
            return rc

        return asyncio.run(probe())
    return 0


# ============================================================================ demo
def cmd_demo(a: argparse.Namespace) -> int:
    """Run a toy server and a drafting client in one process and print what happens."""
    from aiohttp.test_utils import TestServer

    from .backends.toy import ToyBackend
    from .bench.netem import PROFILES, DelayedConnection
    from .client import DraftSession, Generation, WSConnection
    from .drafters.toy import ToyDrafter, ToySpec
    from .sampling import SamplingParams
    from .server.app import ServerConfig, create_app
    from .tokenizers import ToyTokenizer

    async def run() -> None:
        spec = ToySpec(vocab_size=512)
        app = create_app(
            ToyBackend(spec, step_base_s=0.02, step_per_node_s=1e-4),
            ToyTokenizer(512),
            ServerConfig(keys_db=":memory:"),
        )
        server = TestServer(app)
        await server.start_server()
        tok = ToyTokenizer(512)
        for label, drafter in (
            ("no drafting", None),
            ("SpecMesh drafting", ToyDrafter(spec, noise=0.3)),
        ):
            ws = await WSConnection(str(server.make_url("/"))).connect()
            conn = DelayedConnection(ws, PROFILES[a.link])
            ds = DraftSession(
                drafter,
                use_lookup=drafter is not None,
                pipelining=drafter is not None,
                bandit_seed=0,
            )
            import time

            t0 = time.perf_counter()
            text = ""
            n = 0
            for p in range(a.requests):
                gen = Generation(
                    conn,
                    ds,
                    SamplingParams(temperature=0.0, max_tokens=a.tokens),
                    prompt_tokens=[3 + p, 9, 27],
                )
                out = await gen.run()
                n += len(out)
                text = tok.decode(out)
            dt = time.perf_counter() - t0
            tpr = ds.stats.tokens / max(ds.stats.rounds, 1)
            print(
                f"{label:>18}: {n / dt:6.1f} tokens/s  {tpr:4.2f} tokens/round  "
                f"(link {a.link}, simulated 20 ms target step)"
            )
            await conn.close()
        print(f"\nlast output: {text[:120]}...")
        await server.close()

    asyncio.run(run())
    return 0


# ============================================================================ main
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="specmesh", description="Client devices draft, the GPU only verifies."
    )
    p.add_argument("--version", action="version", version=f"specmesh {__version__}")
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("serve", help="run the verification server")
    s.add_argument("--backend", choices=["toy", "hf", "vllm"], default="toy")
    s.add_argument("--model", help="model id or path (hf, vllm)")
    s.add_argument("--tokenizer", help="tokenizer id or path (defaults to --model)")
    s.add_argument("--host", default="0.0.0.0")
    s.add_argument("--port", type=int, default=8642)
    s.add_argument("--auth", action="store_true", help="require API keys")
    s.add_argument("--keys-db", default="specmesh.db")
    s.add_argument("--target-step-ms", type=float, default=50.0)
    s.add_argument("--max-nodes", type=int, default=128)
    s.add_argument("--max-context", type=int, default=32768)
    s.add_argument(
        "--spec-tokens", type=int, default=8, help="vLLM: drafted tokens verified per step"
    )
    s.add_argument("--device", default=None)
    s.add_argument("--dtype", default="auto", choices=["auto", "float32", "float16", "bfloat16"])
    s.add_argument("--vocab", type=int, default=512, help="toy backend vocabulary size")
    s.add_argument(
        "--toy-step-ms", type=float, default=20.0, help="toy backend simulated step time"
    )
    s.set_defaults(fn=cmd_serve)

    c = sub.add_parser("connect", help="run the local OpenAI-compatible drafting daemon")
    c.add_argument("server", help="server URL, e.g. https://gpu.example.com")
    c.add_argument(
        "--drafter",
        default="none",
        help="toy[:noise] | hf:<model> | mlx:<model> | gguf:<file> | none",
    )
    c.add_argument(
        "--tokenizer", default="toy", help="toy | byte | <hf id or path> (must match the server)"
    )
    c.add_argument("--adapter", default=None, help="LoRA adapter for the drafter")
    c.add_argument("--api-key", default=None)
    c.add_argument("--host", default="127.0.0.1")
    c.add_argument("--port", type=int, default=8643)
    c.add_argument("--no-pipelining", action="store_true")
    c.add_argument(
        "--learn", action="store_true", help="fine-tune the drafter from verdicts while idle"
    )
    c.add_argument("--vocab", type=int, default=512)
    c.set_defaults(fn=cmd_connect)

    k = sub.add_parser("keys", help="manage API keys")
    k.add_argument("action", choices=["create", "list", "revoke"])
    k.add_argument("name", nargs="?")
    k.add_argument("--rpm", type=int, default=600)
    k.add_argument("--keys-db", default="specmesh.db")
    k.set_defaults(fn=cmd_keys)

    b = sub.add_parser("bench", help="benchmarks")
    b.add_argument("mode", choices=["sim", "remote"])
    b.add_argument("url", nargs="?", help="server URL for remote mode")
    b.add_argument("--links", default="wifi,4g")
    b.add_argument("--users", default="1,4,16")
    b.add_argument("--strategies", default="plain,naive,specmesh")
    b.add_argument("--max-tokens", type=int, default=64)
    b.add_argument("--step-ms", type=float, default=20.0)
    b.add_argument("--noise", type=float, default=0.3)
    b.add_argument("--draft-ms", type=float, default=3.0, help="modelled drafter forward time")
    b.add_argument("--temperature", type=float, default=0.0)
    b.add_argument("--requests", type=int, default=2)
    b.add_argument("--tpot-ms", type=float, default=60.0)
    b.add_argument("--out", default=None, help="write the JSON report here")
    b.add_argument("--drafter", default="none")
    b.add_argument("--tokenizer", default="toy")
    b.add_argument("--vocab", type=int, default=512)
    b.add_argument("--prompts", default=None, help="file with one prompt per line (remote mode)")
    b.add_argument("--api-key", default=None)
    b.set_defaults(fn=cmd_bench)

    r = sub.add_parser("replay", help="exact replay analysis of acceptance traces (.npz)")
    r.add_argument("traces")
    r.add_argument("--gammas", default="1,2,3,4,6,8,10")
    r.add_argument("--replays", type=int, default=20)
    r.add_argument("--seed", type=int, default=0)
    r.set_defaults(fn=cmd_replay)

    d = sub.add_parser("doctor", help="check the environment (and optionally a server)")
    d.add_argument("--server", default=None)
    d.add_argument("--api-key", default=None)
    d.add_argument("--tokenizer", default=None)
    d.add_argument("--vocab", type=int, default=512)
    d.set_defaults(fn=cmd_doctor)

    m = sub.add_parser("demo", help="toy server + drafting client in one process")
    m.add_argument("--link", default="4g", choices=["lan", "wifi", "4g", "cross-region", "3g"])
    m.add_argument("--tokens", type=int, default=64)
    m.add_argument("--requests", type=int, default=3)
    m.set_defaults(fn=cmd_demo)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    _setup_logging(args.verbose)
    if args.cmd == "bench" and args.mode == "remote" and not args.url:
        print("bench remote needs a server URL", file=sys.stderr)
        return 2
    return int(args.fn(args) or 0)


if __name__ == "__main__":
    sys.exit(main())
