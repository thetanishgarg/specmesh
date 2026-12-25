# Deployment

Four paths, from a laptop to a cluster.

## D1. Single machine

```bash
pip install "specmesh[vllm]"            # or [server] for the Transformers backend
specmesh serve --backend vllm --model Qwen/Qwen3-8B --auth
specmesh keys create alice              # prints sm-... ; give it to the device
```

Run `keys create` in the same directory (or with the same `--keys-db`). Without `--auth`, anyone
who can reach the port can use the model; the server warns about it at start.

## D2. Docker Compose

```bash
docker compose -f deploy/docker/compose.yml up --build                       # demo model, CPU
SPECMESH_MODEL=Qwen/Qwen3-8B HF_TOKEN=... \
  docker compose -f deploy/docker/compose.yml -f deploy/docker/compose.gpu.yml up --build   # vLLM on GPU
```

Only the gateway's ports are open to other machines; set `SPECMESH_BIND=0.0.0.0` to publish the
server's HTTP API and Grafana too. To require keys, start with `SPECMESH_EXTRA_ARGS=--auth` (GPU)
or `SPECMESH_SERVER_ARGS="--backend demo --host 0.0.0.0 --auth"` (CPU), then
`docker compose -f deploy/docker/compose.yml exec server specmesh keys create alice`.

Services: `server` (:8642), `gateway` (QUIC udp/4433, WebSocket :8640, health :8641),
`prometheus` (:9090), `grafana` (:3000, dashboard provisioned from `deploy/grafana`).

QUIC and browsers' WebTransport need TLS: pass `SPECMESH_TLS_CERT` / `SPECMESH_TLS_KEY` (PEM) to the gateway; without them it generates a self-signed certificate (dev only).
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
  time (rendezvous hashing on the HELLO `session` key). If that replica is down, the gateway
  uses the next one. A KV cache lives as long as its connection: after a reconnect the server
  prefills again.
- The gateway Service is `LoadBalancer` with UDP for QUIC; check your cloud supports UDP LBs.
- `serviceMonitor.enabled=true` scrapes `/metrics` with the Prometheus Operator.
- `autoscaling.enabled=true` adds a KEDA ScaledObject on `specmesh_policy_load_level`; the
  gateway is configured with all `maxReplicas` addresses.
- API keys at the servers: `server.auth.enabled=true` and `server.auth.keysSecret` (a Secret made
  from a `specmesh.db`; see `values.yaml`). It is mounted read-only, so a new or revoked key
  means updating the Secret and restarting the servers.
- API keys at the edge: create a ConfigMap with key `hashes` (one SHA-256 per line,
  `printf %s "$KEY" | sha256sum`) and set `gateway.keysHashesConfigMap`.

## D4. One GPU VM on AWS (Terraform)

```bash
cd deploy/terraform/aws
terraform init
terraform apply -var 'allowed_cidr=203.0.113.7/32' -var 'hf_token=hf_...'
```

The gateway accepts connections from `allowed_cidr` only, unless you set `clients_cidr`, and the
server requires API keys (`-var auth=false` turns that off). SSH in and run the command in the
`create_key` output to make one. The Hugging Face token ends up in the Terraform state and the
instance's user data: use a read-only token and keep the state private.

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

The gateway has its own `/metrics` on its health port (sessions, rejections, failovers).

`/api/stats` returns the same as JSON; `/dashboard` renders it.

## Security model

- **Output integrity:** no client can influence the output. Greedy output equals plain
  greedy decoding, and sampled output is drawn by the server itself (coupled sampling).
  `--trust-client-draft-probs` raises sampled acceptance by using the draft distribution a
  client reports; with it, a dishonest client can steer its own sampled output, so enable it
  only when every drafting device is yours. Seeded requests are always coupled. With
  `--backend vllm`, vLLM verifies client drafts as plain tokens with its own rejection
  sampler, which needs nothing from the client, so the flag has no effect there. See [architecture](architecture.md#why-correctness-never-depends-on-the-client).
- **Operator endpoints:** with `--auth`, `/metrics`, `/api/stats` and `/dashboard` need a valid
  key (`Authorization: Bearer KEY`, or `?api_key=KEY`, e.g. `/dashboard?api_key=KEY`).
  `--public-metrics` leaves them open for a Prometheus or idle check on a private network; the
  Helm chart adds it when its ServiceMonitor or autoscaling is on, and the Terraform VM adds it
  because its server port is limited to `allowed_cidr`. `/healthz` is always open. These pages
  show load and model name, no user text.
- **TLS:** the server speaks plain HTTP and WebSocket. The gateway encrypts QUIC; put a
  TLS proxy in front of every WebSocket or HTTP port that crosses a public network.
- **Abuse**: per-key rate limits (token bucket), per-session queue limits, server node budgets,
  automatic throttling of low-acceptance sessions, frame validation at the gateway, fuzz tests
  on every decoder.
- **Privacy**: prompts and outputs are on the server exactly as with any hosted model.
  Learning uploads only adapter deltas, opt-in, with clipping and optional DP noise.
- **Adapters** are served with a SHA-256 digest; clients reject a body that does not match.
- Report vulnerabilities privately (see `SECURITY.md`).
