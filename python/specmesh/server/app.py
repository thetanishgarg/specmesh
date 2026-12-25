"""The SpecMesh server: SMP/1 over WebSocket, an OpenAI-compatible API, metrics, dashboard.

Routes
------
``GET  /smp``                  SMP/1 WebSocket for SpecMesh clients (drafting devices)
``POST /v1/chat/completions``  OpenAI-compatible (server-side lookup drafting)
``POST /v1/completions``
``GET  /v1/models``
``GET  /metrics``              Prometheus text exposition
``GET  /api/stats``            JSON snapshot for the dashboard
``GET  /dashboard``            live operator dashboard
``GET  /healthz``              liveness (503 when the engine has stopped)

With ``--auth``, ``/metrics``, ``/api/stats`` and ``/dashboard`` need a valid API key too
(``Authorization: Bearer`` or ``?api_key=``), unless the server runs with ``--public-metrics``
for a Prometheus or idle check on a private network. ``/healthz`` is always open.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import time
import uuid
from dataclasses import dataclass
from importlib import resources
from typing import Any

from aiohttp import WSMsgType, web

from .._version import __version__
from ..algorithms.policy import PolicyController
from ..backends.base import TargetBackend
from ..client.connection import LoopbackConnection
from ..client.generation import DraftSession, Generation
from ..demo import DemoTokenizer
from ..protocol import (
    Control,
    DraftTreeMsg,
    FrameType,
    HeartbeatMsg,
    Message,
    ProtocolError,
    control,
    decode,
    encode,
)
from ..sampling import SamplingParams
from ..tokenizers import Tokenizer, normalize_messages
from .adapters import AdapterHub
from .auth import KeyInfo, KeyStore
from .engine import Engine, EngineError, Overloaded
from .metrics import Metrics
from .openai_api import (
    GenHandle,
    GenRequest,
    add_openai_routes,
    error_body,
    generation_handle,
)

log = logging.getLogger("specmesh.server")


@dataclass
class ServerConfig:
    host: str = "0.0.0.0"
    port: int = 8642
    require_auth: bool = False
    keys_db: str = "specmesh.db"
    target_step_ms: float = 50.0
    max_nodes_per_session: int = 128
    max_depth: int = 16
    max_inflight: int = 3
    max_context: int = 32768
    default_max_tokens: int = 256
    session_idle_s: float = 600.0
    # Use the draft distributions clients report (rejection sampling, more accepted drafts).
    # Only for fleets of trusted devices: a dishonest client could then steer sampled output.
    trust_client_draft_probs: bool = False
    # with require_auth: leave /metrics, /api/stats and /dashboard open (private networks)
    public_metrics: bool = False
    cors: bool = True
    hello_timeout: float = 10.0
    federated_min_clients: int = 3
    federated_noise: float = 0.0
    # demo only: delay every frame the server sends, to show a slow link on localhost
    simulated_rtt_ms: float = 0.0


ENGINE: web.AppKey[Engine] = web.AppKey("engine", Engine)
HUB: web.AppKey[AdapterHub] = web.AppKey("hub", AdapterHub)


def create_app(
    backend: TargetBackend | None,
    tokenizer: Tokenizer,
    cfg: ServerConfig | None = None,
    *,
    engine: Any = None,
) -> web.Application:
    """Build the server around a target backend, or around a ready engine (e.g. vLLM)."""
    cfg = cfg or ServerConfig()
    if engine is None:
        if backend is None:
            raise ValueError("need a backend or an engine")
        policy = PolicyController(
            target_step_s=cfg.target_step_ms / 1000,
            max_nodes_per_session=cfg.max_nodes_per_session,
            max_depth=cfg.max_depth,
        )
        engine = Engine(
            backend,
            tokenizer,
            policy=policy,
            metrics=Metrics(),
            max_inflight=cfg.max_inflight,
            max_context=cfg.max_context,
            session_idle_s=cfg.session_idle_s,
            trust_client_draft_probs=cfg.trust_client_draft_probs,
        )
    backend = engine.backend
    metrics = engine.metrics
    policy = engine.policy
    keys = KeyStore(cfg.keys_db) if cfg.require_auth else None
    loop_conn = LoopbackConnection(engine, conn_id="openai")
    server_ds = DraftSession(None, tokenizer=tokenizer, pipelining=False, use_lookup=True)

    @web.middleware
    async def cors_mw(request: web.Request, handler):  # type: ignore[no-untyped-def]
        if request.method == "OPTIONS":
            resp: web.StreamResponse = web.Response()
        else:
            resp = await handler(request)
        if cfg.cors and not resp.prepared:
            resp.headers["Access-Control-Allow-Origin"] = "*"
            resp.headers["Access-Control-Allow-Headers"] = "Authorization, Content-Type"
            resp.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
        return resp

    app = web.Application(middlewares=[cors_mw], client_max_size=8 << 20)
    app[ENGINE] = engine

    def key_from_request(request: web.Request) -> str | None:
        h = request.headers.get("Authorization", "")
        if h.lower().startswith("bearer "):
            return h[7:].strip()
        return request.query.get("api_key")

    def check_key(key: str | None) -> KeyInfo | None:
        if keys is None:
            return KeyInfo("anonymous", 10**9)
        return keys.check(key)

    async def http_auth(request: web.Request) -> KeyInfo:
        info = check_key(key_from_request(request))
        if info is None:
            raise web.HTTPUnauthorized(
                text=json.dumps(error_body("invalid API key", "authentication_error")),
                content_type="application/json",
            )
        if keys is not None and not keys.allow(info):
            raise web.HTTPTooManyRequests(
                text=json.dumps(error_body("rate limit reached", "rate_limit_error")),
                content_type="application/json",
            )
        metrics.http_requests += 1
        return info

    def ops_auth(request: web.Request) -> None:
        """Operator pages: a valid key when auth is on; no rate limit, so scrapers keep working."""
        if keys is None or cfg.public_metrics:
            return
        if check_key(key_from_request(request)) is None:
            raise web.HTTPUnauthorized(
                text=json.dumps(error_body("invalid API key", "authentication_error")),
                content_type="application/json",
            )

    # ------------------------------------------------------------------ OpenAI (loopback)
    async def generate(req: GenRequest) -> GenHandle:
        gen = Generation(
            loop_conn,
            server_ds,
            req.params,
            messages=req.messages,
            prompt=req.prompt,
            prompt_tokens=req.prompt_tokens,
            json_keys=req.json_keys,
        )
        return generation_handle(gen)

    add_openai_routes(
        app,
        generate=generate,
        tokenizer=tokenizer,
        model_name=backend.model_id,
        auth=http_auth,
        default_max_tokens=cfg.default_max_tokens,
    )

    # ------------------------------------------------------------------ SMP/1 WebSocket
    live_ws: set[web.WebSocketResponse] = set()

    async def on_shutdown(app: web.Application) -> None:
        # tell devices to go elsewhere now; they reconnect and resume (SIGTERM, rolling update)
        await asyncio.gather(
            *(ws.close(code=1001, message=b"server shutting down") for ws in list(live_ws)),
            return_exceptions=True,
        )

    async def smp(request: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse(max_msg_size=4 << 20, heartbeat=30)
        await ws.prepare(request)
        conn_id = uuid.uuid4().hex[:12]
        live_ws.add(ws)
        outq: asyncio.Queue[Message] = asyncio.Queue()

        delayq: asyncio.Queue[tuple[float, bytes]] = asyncio.Queue()
        rtt = cfg.simulated_rtt_ms / 1000

        async def writer() -> None:
            while True:
                m = await outq.get()
                data = encode(m)
                metrics.bytes_out += len(data)
                if rtt > 0:
                    delayq.put_nowait((time.monotonic() + rtt, data))
                else:
                    await ws.send_bytes(data)

        async def delayed_writer() -> None:
            # the whole round trip is charged on the way back, in order
            while True:
                due, data = await delayq.get()
                wait = due - time.monotonic()
                if wait > 0:
                    await asyncio.sleep(wait)
                await ws.send_bytes(data)

        dtask = asyncio.create_task(delayed_writer()) if rtt > 0 else None

        wtask = asyncio.create_task(writer())
        out = outq.put_nowait
        authed = False
        api_key: str | None = None
        opens: dict[int, asyncio.Task] = {}
        try:
            try:
                first = await ws.receive(timeout=cfg.hello_timeout)
            except asyncio.TimeoutError:
                await ws.close(code=4000, message=b"hello timeout")
                return ws
            if first.type != WSMsgType.BINARY:
                await ws.close(code=4001, message=b"expected HELLO")
                return ws
            try:
                hello = decode(first.data)
            except ProtocolError:
                hello = None
            if not (isinstance(hello, Control) and hello.type == FrameType.HELLO):
                out(control(FrameType.ERROR, code="bad_hello", message="first frame must be HELLO"))
                await asyncio.sleep(0.05)
                await ws.close(code=4001)
                return ws
            sent_key = hello.body.get("api_key")
            api_key = sent_key if isinstance(sent_key, str) else None
            if check_key(api_key) is None:
                out(
                    control(
                        FrameType.ERROR,
                        code="unauthorized",
                        message="invalid API key",
                    )
                )
                await asyncio.sleep(0.05)
                await ws.close(code=4003)
                return ws
            authed = True
            out(
                control(
                    FrameType.WELCOME,
                    session=conn_id,
                    protocol=1,
                    server_version=__version__,
                    model=backend.model_id,
                    tokenizer=tokenizer.fingerprint,
                    vocab_size=backend.vocab_size,
                    eos_token_ids=list(tokenizer.eos_token_ids),
                    features=["resume"],
                )
            )
            out(engine.policy_for())
            async for m in ws:
                if m.type != WSMsgType.BINARY:
                    if m.type in (WSMsgType.CLOSE, WSMsgType.ERROR):
                        break
                    continue
                metrics.bytes_in += len(m.data)
                try:
                    msg = decode(m.data)
                except ProtocolError as e:
                    out(control(FrameType.ERROR, code="protocol", message=str(e)))
                    continue
                _handle(msg, conn_id, out, api_key, opens)
        finally:
            live_ws.discard(ws)
            for t in opens.values():
                t.cancel()
            await asyncio.gather(*opens.values(), return_exceptions=True)
            engine.close_conn(conn_id)
            # let queued frames flush briefly
            for _ in range(20):
                if outq.empty():
                    break
                await asyncio.sleep(0.005)
            wtask.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await wtask
            if dtask is not None:
                dtask.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await dtask
            if not authed:
                log.info("connection %s closed before HELLO", conn_id)
        return ws

    async def _open(body: dict[str, Any], conn_id: str, out, api_key: str | None) -> None:  # type: ignore[no-untyped-def]
        rid: Any = body.get("request_id")
        try:
            if type(rid) is not int or not 0 <= rid <= 0xFFFFFFFF:
                rid = None
                raise EngineError("request_id must be an unsigned 32-bit integer")
            # each generation counts against the key, and a revoked key stops working even on
            # a socket that is already open
            info = check_key(api_key)
            if info is None:
                raise EngineError("invalid API key")
            if keys is not None and not keys.allow(info):
                raise Overloaded("rate limit")
            params = SamplingParams.from_json(body.get("sampling") or {})
            if body.get("prompt_tokens") is not None:
                prompt = [int(t) for t in body["prompt_tokens"]]
            elif body.get("messages") is not None:
                prompt = tokenizer.chat(normalize_messages(body["messages"]))
            elif body.get("prompt") is not None:
                prompt = tokenizer.encode(str(body["prompt"]))
            else:
                raise EngineError("OPEN_GEN needs prompt_tokens, messages or prompt")
            await engine.open(
                conn_id,
                rid,
                prompt,
                params,
                out,
                want_soft_labels=bool(body.get("soft_labels")),
                resumed=int(body.get("resume_from") or 0),
            )
        except asyncio.CancelledError:
            raise
        except Exception as e:
            if isinstance(e, EngineError | ValueError | TypeError | KeyError | OverflowError):
                code, text = getattr(e, "code", "open"), str(e)
            else:  # a chat template, a tokenizer...: always answer, or the client would wait
                log.exception("OPEN_GEN failed")
                code, text = "open", "internal error while opening the request"
            out(
                control(
                    FrameType.ERROR,
                    code="open" if code == "request" else code,
                    message=text,
                    request_id=rid,
                )
            )
            return
        out(
            control(
                FrameType.PREFILLED,
                request_id=rid,
                prompt_tokens=prompt,
                base_len=len(prompt),
                eos_token_ids=list(tokenizer.eos_token_ids),
            )
        )

    def _handle(  # type: ignore[no-untyped-def]
        msg: Message, conn_id: str, out, api_key: str | None, opens: dict[int, asyncio.Task]
    ) -> None:
        if isinstance(msg, DraftTreeMsg):
            try:
                engine.submit(conn_id, msg)
            except EngineError as e:
                out(
                    control(
                        FrameType.ERROR, code="request", message=str(e), request_id=msg.request_id
                    )
                )
        elif isinstance(msg, HeartbeatMsg):
            if not msg.echo:
                out(HeartbeatMsg(msg.t_ns, echo=True))
        elif isinstance(msg, Control):
            body = msg.body
            if msg.type == FrameType.OPEN_GEN:
                # prefill may take seconds: do not stop reading the other generations' trees
                rid = body.get("request_id")
                n = rid if type(rid) is int and rid not in opens else -1 - id(body)
                task = asyncio.create_task(_open(body, conn_id, out, api_key))
                opens[n] = task
                task.add_done_callback(lambda _t: opens.pop(n, None))
            elif msg.type == FrameType.CLOSE_GEN:
                rid = body.get("request_id")
                if type(rid) is int:
                    if rid in opens:
                        opens[rid].cancel()  # still prefilling
                    engine.close(conn_id, rid)
            else:
                out(
                    control(
                        FrameType.ERROR, code="unexpected", message=f"unexpected {msg.type.name}"
                    )
                )
        else:
            out(control(FrameType.ERROR, code="unexpected", message=type(msg).__name__))

    # ------------------------------------------------------------------ ops
    def extra() -> dict[str, Any]:
        base, per = policy.step_model()
        return {
            "budget": policy.budget,
            "load_level": policy.current_load(),
            "verify_base_ms": base * 1000,
            "verify_per_node_us": per * 1e6,
            "model": backend.model_id,
            "version": __version__,
        }

    async def metrics_h(request: web.Request) -> web.Response:
        ops_auth(request)
        return web.Response(
            text=metrics.prometheus(len(engine.sessions), extra()), content_type="text/plain"
        )

    async def stats_h(request: web.Request) -> web.Response:
        ops_auth(request)
        return web.json_response(metrics.snapshot(len(engine.sessions), extra()))

    async def health(request: web.Request) -> web.Response:
        ok = bool(getattr(engine, "healthy", True))
        return web.json_response(
            {"ok": ok, "model": backend.model_id, "version": __version__}, status=200 if ok else 503
        )

    async def dashboard(request: web.Request) -> web.Response:
        ops_auth(request)
        html = resources.files("specmesh.server").joinpath("static/dashboard.html").read_text()
        return web.Response(text=html, content_type="text/html")

    hub = AdapterHub(min_clients=cfg.federated_min_clients, noise_multiplier=cfg.federated_noise)
    hub.add_routes(app, auth=http_auth)
    app[HUB] = hub

    async def demo_h(request: web.Request) -> web.Response:
        """Demo backend only: the vocabulary and training text, for the browser drafter."""
        from ..demo import corpus_tokens

        if not isinstance(tokenizer, DemoTokenizer):
            raise web.HTTPNotFound(text="not a demo server")
        return web.json_response(
            {"words": tokenizer.words, "corpus_tokens": corpus_tokens(tokenizer)}
        )

    app.router.add_get("/v1/demo", demo_h)
    app.router.add_get("/smp", smp)
    app.router.add_get("/metrics", metrics_h)
    app.router.add_get("/api/stats", stats_h)
    app.router.add_get("/healthz", health)
    app.router.add_get("/dashboard", dashboard)

    async def demo_page(request: web.Request) -> web.Response:
        """The browser demo (built from web/apps/demo), served so no npm is needed."""
        name = request.match_info.get("file") or "index.html"
        if name not in ("index.html", "main.js"):
            raise web.HTTPNotFound()
        if name == "index.html" and not request.path.endswith("/"):
            qs = f"?{request.query_string}" if request.query_string else ""
            raise web.HTTPFound("/demo/" + qs)
        body = resources.files("specmesh.server").joinpath(f"static/demo/{name}").read_text()
        ctype = "text/html" if name.endswith(".html") else "text/javascript"
        return web.Response(text=body, content_type=ctype)

    app.router.add_get("/demo", demo_page)
    app.router.add_get("/demo/", demo_page)
    app.router.add_get("/demo/{file}", demo_page)

    async def root(request: web.Request) -> web.Response:
        raise web.HTTPFound("/demo/" if isinstance(tokenizer, DemoTokenizer) else "/dashboard")

    app.router.add_get("/", root)

    async def on_start(app: web.Application) -> None:
        await engine.start()

    async def on_stop(app: web.Application) -> None:
        await engine.stop()
        server_ds.pool.shutdown(wait=False)

    app.on_startup.append(on_start)
    app.on_shutdown.append(on_shutdown)
    app.on_cleanup.append(on_stop)
    return app


def run(backend: TargetBackend, tokenizer: Tokenizer, cfg: ServerConfig) -> None:
    app = create_app(backend, tokenizer, cfg)
    web.run_app(app, host=cfg.host, port=cfg.port, print=lambda s: log.info(s))
