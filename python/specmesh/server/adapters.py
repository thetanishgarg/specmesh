"""Shared drafter adapters (federated mode of A6).

``POST /v1/specmesh/adapters/delta``   upload a clipped adapter delta (``.npz``) for a drafter
``GET  /v1/specmesh/adapters/latest``  download the current shared adapter for a drafter

Deltas are pooled per drafter name; once ``min_clients`` distinct clients have contributed,
the hub averages them with clipping and optional DP noise and publishes the new adapter
version. Every published adapter carries its SHA-256 in the ``X-SpecMesh-Digest`` header;
clients load an adapter only if its digest matches the body they received.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import numpy as np
from aiohttp import web

from ..learn.federated import State, apply, fedavg, from_npz, to_npz


@dataclass
class _Pool:
    base: State | None = None
    version: int = 0
    pending: dict[str, State] = field(default_factory=dict)


class AdapterHub:
    def __init__(
        self,
        *,
        min_clients: int = 3,
        clip_norm: float = 1.0,
        noise_multiplier: float = 0.0,
        max_bytes: int = 64 << 20,
        seed: int | None = None,
    ) -> None:
        self.min_clients = min_clients
        self.clip_norm = clip_norm
        self.noise_multiplier = noise_multiplier
        self.max_bytes = max_bytes
        self.pools: dict[str, _Pool] = {}
        self.rng = np.random.default_rng(seed)

    def submit(self, drafter: str, client: str, d: State) -> bool:
        pool = self.pools.setdefault(drafter, _Pool())
        if pool.base is not None and set(d) != set(pool.base):
            raise KeyError("delta does not match the published adapter's parameters")
        pool.pending[client] = d
        if len(pool.pending) < self.min_clients:
            return False
        avg = fedavg(
            list(pool.pending.values()),
            clip_norm=self.clip_norm,
            noise_multiplier=self.noise_multiplier,
            rng=self.rng,
        )
        pool.base = apply(pool.base, avg) if pool.base is not None else avg
        pool.version += 1
        pool.pending.clear()
        return True

    def latest(self, drafter: str) -> tuple[int, State] | None:
        pool = self.pools.get(drafter)
        if pool is None or pool.base is None:
            return None
        return pool.version, pool.base

    def add_routes(self, app: web.Application, auth=None) -> None:  # type: ignore[no-untyped-def]
        async def upload(request: web.Request) -> web.Response:
            if auth:
                await auth(request)
            drafter = request.query.get("drafter", "")
            client = request.query.get("client", "")
            if not drafter or not client:
                raise web.HTTPBadRequest(text="drafter and client are required")
            data = await request.content.read(self.max_bytes + 1)
            if len(data) > self.max_bytes:
                raise web.HTTPRequestEntityTooLarge(max_size=self.max_bytes, actual_size=len(data))
            try:
                d = from_npz(data)
                published = self.submit(drafter, client, d)
            except (ValueError, KeyError, OSError) as e:
                raise web.HTTPBadRequest(text=str(e)) from e
            pool = self.pools[drafter]
            return web.json_response(
                {"published": published, "version": pool.version, "pending": len(pool.pending)}
            )

        async def latest(request: web.Request) -> web.Response:
            if auth:
                await auth(request)
            got = self.latest(request.query.get("drafter", ""))
            if got is None:
                raise web.HTTPNotFound(text="no adapter published")
            version, state = got
            body = to_npz(state)
            return web.Response(
                body=body,
                content_type="application/octet-stream",
                headers={
                    "X-SpecMesh-Version": str(version),
                    "X-SpecMesh-Digest": hashlib.sha256(body).hexdigest(),
                },
            )

        app.router.add_post("/v1/specmesh/adapters/delta", upload)
        app.router.add_get("/v1/specmesh/adapters/latest", latest)
