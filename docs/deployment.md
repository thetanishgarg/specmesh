# Deployment

Four paths, from a laptop to a cluster.

## D1. Single machine

```bash
pip install "specmesh[vllm]"            # or [server] for the Transformers backend
specmesh serve --backend vllm --model Qwen/Qwen3-8B --auth
specmesh keys create alice              # prints sm-... ; give it to the device
```

## D2. Docker Compose

```bash
docker compose -f deploy/docker/compose.yml up --build                       # toy backend, CPU
SPECMESH_MODEL=Qwen/Qwen3-8B HF_TOKEN=... \
  docker compose -f deploy/docker/compose.yml -f deploy/docker/compose.gpu.yml up --build   # vLLM on GPU
```

Services: `server` (:8642), `gateway` (QUIC udp/4433, WebSocket :8640, health :8641),
`prometheus` (:9090), `grafana` (:3000, dashboard provisioned from `deploy/grafana`).

QUIC and browsers' WebTransport need TLS: pass `SPECMESH_TLS_CERT` / `SPECMESH_TLS_KEY` (PEM,
PKCS#8 key) to the gateway; without them it generates a self-signed certificate (dev only).
For browsers behind HTTPS, put a TLS-terminating proxy (Caddy, nginx, a cloud load balancer)
in front of the gateway's WebSocket port and use `wss://`.

## D3. Kubernetes (Helm)

```bash
helm install sm deploy/helm/specmesh \
  --set server.model=Qwen/Qwen3-8B --set server.replicas=2 \
  --set gateway.tlsSecret=specmesh-tls
```

- Servers run as a StatefulSet with a headless Service, so the gateway addresses each replica
  (`<release>-specmesh-server-N`) and routes a client's session to the same replica every
  time (rendezvous hashing on the HELLO `session` key) — that replica holds its KV cache.
- The gateway Service is `LoadBalancer` with UDP for QUIC; check your cloud supports UDP LBs.
- `serviceMonitor.enabled=true` scrapes `/metrics` with the Prometheus Operator.
- `autoscaling.enabled=true` adds a KEDA ScaledObject on `specmesh_policy_load_level`.
- API keys at the edge: create a ConfigMap with key `hashes` (one SHA-256 per line,
  `printf %s "$KEY" | sha256sum`) and set `gateway.keysHashesConfigMap`.

## D4. One GPU VM on AWS (Terraform)

```bash
cd deploy/terraform/aws
terraform init
terraform apply -var 'allowed_cidr=203.0.113.7/32' -var 'hf_token=hf_...'
```

Creates a `g5.xlarge` (A10G, 24 GB) from the Deep Learning AMI, opens the gateway ports,
starts the Compose stack with the vLLM override, and installs a cron job that stops the VM
after `idle_shutdown_minutes` without sessions. Outputs the gateway, API and dashboard URLs.

## Observability

| Metric | Meaning |
| --- | --- |
| `specmesh_tokens_per_round` | committed tokens per verification round (1.0 = no speculation) |
| `specmesh_drafts_accepted_total` / `specmesh_nodes_verified_total` | acceptance per node |
| `specmesh_acceptance_by_drafter{drafter}` | per drafter |
| `specmesh_conditional_rounds_total` | pipelining hits |
| `specmesh_p95_step_seconds`, `specmesh_policy_budget`, `specmesh_policy_load_level` | load control |
| `specmesh_bytes_total` | protocol traffic |

`/api/stats` returns the same as JSON; `/dashboard` renders it.

## Security model

- **Output integrity** is guaranteed by verification; clients are untrusted by design. In
  sampled mode this holds because the server ignores client-sent draft distributions by
  default; `--trust-client-draft-probs` raises acceptance but lets a dishonest client steer
  sampled output, so use it only when every drafting client is yours.
- **Abuse**: per-key rate limits (token bucket), per-session queue limits, server node budgets,
  automatic throttling of low-acceptance sessions, frame validation at the gateway, fuzz tests
  on every decoder.
- **Privacy**: prompts and outputs are on the server exactly as with any hosted model.
  Learning uploads only adapter deltas, opt-in, with clipping and optional DP noise.
- **Adapters** are served with a SHA-256 digest; clients reject a body that does not match.
- Report vulnerabilities privately (see `SECURITY.md`).
