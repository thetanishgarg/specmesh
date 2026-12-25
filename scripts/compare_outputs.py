#!/usr/bin/env python3
"""Send the same prompts to two OpenAI-compatible endpoints and compare the outputs.

Used by the GPU test plan (docs/gpu-test-plan.md): with greedy decoding, SpecMesh with device
drafting must give the same text as the target model alone. Standard library only, so it runs
on any machine that can reach both endpoints.

    python scripts/compare_outputs.py \\
        --a http://localhost:8643/v1 --model-a specmesh \\
        --b http://gpu-host:8000/v1 --model-b Qwen/Qwen3-8B \\
        --prompts scripts/gpu-prompts.txt --max-tokens 256

On a GPU that holds only one server at a time, save the reference outputs first and compare
against the file later:

    python scripts/compare_outputs.py --a http://gpu-host:8000/v1 --model-a Qwen/Qwen3-8B \
        --prompts scripts/gpu-prompts.txt --save plain.json
    python scripts/compare_outputs.py --a http://localhost:8643/v1 --reference plain.json \
        --prompts scripts/gpu-prompts.txt

Exit status: 0 when every output matches (or at most --allow-mismatches differ), 1 otherwise.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request


def complete(base: str, model: str, prompt: str, args: argparse.Namespace, key: str | None) -> str:
    body: dict = {
        "model": model,
        "prompt": prompt,
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
    }
    if args.seed is not None:
        body["seed"] = args.seed
    req = urllib.request.Request(
        base.rstrip("/") + "/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    if key:
        req.add_header("Authorization", f"Bearer {key}")
    with urllib.request.urlopen(req, timeout=args.timeout) as r:
        out = json.load(r)
    return str(out["choices"][0]["text"])


def first_difference(a: str, b: str) -> int:
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return min(len(a), len(b))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--a", required=True, help="first base URL, e.g. http://localhost:8643/v1")
    p.add_argument("--b", default=None, help="second base URL")
    p.add_argument("--reference", default=None, help="JSON list of outputs saved with --save")
    p.add_argument("--save", default=None, help="write the outputs of --a here and stop")
    p.add_argument("--model-a", default="specmesh")
    p.add_argument("--model-b", default="specmesh")
    p.add_argument("--key-a", default=os.environ.get("KEY_A"), help="or set KEY_A")
    p.add_argument("--key-b", default=os.environ.get("KEY_B"), help="or set KEY_B")
    p.add_argument("--prompts", required=True, help="file with one prompt per line")
    p.add_argument("--max-tokens", type=int, default=256)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--timeout", type=float, default=600.0)
    p.add_argument("--allow-mismatches", type=int, default=0)
    p.add_argument("--out", default=None, help="write per-prompt results as JSON here")
    args = p.parse_args(argv)

    with open(args.prompts, encoding="utf-8") as f:
        prompts = [line.strip() for line in f if line.strip()]
    if args.save:
        texts = [complete(args.a, args.model_a, q, args, args.key_a) for q in prompts]
        with open(args.save, "w", encoding="utf-8") as f:
            json.dump(texts, f, indent=1)
        print(f"saved {len(texts)} outputs to {args.save}")
        return 0
    reference: list[str] | None = None
    if args.reference:
        with open(args.reference, encoding="utf-8") as f:
            reference = json.load(f)
        if len(reference) != len(prompts):
            print("--reference has a different number of outputs than --prompts", file=sys.stderr)
            return 1
    elif not args.b:
        print("give --b, --reference or --save", file=sys.stderr)
        return 1
    results = []
    mismatches = 0
    for i, prompt in enumerate(prompts):
        try:
            t0 = time.perf_counter()
            a = complete(args.a, args.model_a, prompt, args, args.key_a)
            ta = time.perf_counter() - t0
            t0 = time.perf_counter()
            if reference is not None:
                b = reference[i]
            else:
                b = complete(args.b, args.model_b, prompt, args, args.key_b)
            tb = time.perf_counter() - t0
        except (urllib.error.URLError, KeyError, ValueError) as e:
            print(f"prompt {i}: request failed: {e}", file=sys.stderr)
            return 1
        same = a == b
        mismatches += not same
        at = first_difference(a, b)
        results.append(
            {"i": i, "same": same, "first_difference": None if same else at, "a_s": ta, "b_s": tb}
        )
        status = "same"
        if not same:
            status = f"DIFFERENT at char {at}: {a[at : at + 40]!r} vs {b[at : at + 40]!r}"
        print(f"prompt {i}: {status} ({ta:.1f} s vs {tb:.1f} s)")
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=1)
    print(f"{len(prompts) - mismatches} of {len(prompts)} outputs identical")
    return 0 if mismatches <= args.allow_mismatches else 1


if __name__ == "__main__":
    raise SystemExit(main())
