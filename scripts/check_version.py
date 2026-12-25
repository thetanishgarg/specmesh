"""Check that every package in the repository has the given version (used by the release)."""

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def find(path: str, pattern: str) -> str:
    m = re.search(pattern, (ROOT / path).read_text(), re.MULTILINE)
    return m.group(1) if m else "missing"


chart = "deploy/helm/specmesh/Chart.yaml"
values = "deploy/helm/specmesh/values.yaml"
found = {
    "python": find("python/specmesh/_version.py", r'__version__ = "([^"]+)"'),
    "cargo": find("Cargo.toml", r'^version = "([^"]+)"'),
    "helm chart": find(chart, r"^version: (\S+)"),
    "helm appVersion": find(chart, r'^appVersion: "([^"]+)"'),
    "server image": find(values, r"specmesh-server-vllm:(\S+)"),
    "gateway image": find(values, r"specmesh-gateway:(\S+)"),
    "npm": json.loads((ROOT / "web/packages/specmesh-web/package.json").read_text())["version"],
}
want = sys.argv[1] if len(sys.argv) > 1 else found["python"]
wrong = {k: v for k, v in found.items() if v != want}
for k, v in wrong.items():
    print(f"{k}: {v}, expected {want}")
sys.exit(bool(wrong))
