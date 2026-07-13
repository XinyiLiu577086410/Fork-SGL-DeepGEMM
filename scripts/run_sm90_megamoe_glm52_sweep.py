#!/usr/bin/env python3
"""Run the maintained SM90 MegaMoE GLM5.2 benchmark sweep.

This wrapper intentionally keeps the GLM5.2 shape and the single-node
communication environment in one maintained place.  It can run on 2/4/8 GPUs;
the default is the 4-GPU comparison lane used for SM90 MegaMoE optimization.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path


GLM52_SHAPE = {
    "hidden": 6144,
    "intermediate_hidden": 2048,
    "num_experts": 256,
    "num_topk": 8,
}

DEFAULT_TOKENS = (64, 128, 256, 512, 1024, 2048, 4096, 8192)
DEFAULT_ENV = {
    "TORCH_SYMM_MEM_DISABLE_MULTICAST": "1",
    "NVSHMEM_IBGDA_ENABLE": "0",
    "NVSHMEM_DISABLE_IBGDA": "1",
    "EP_DISABLE_GIN": "1",
    "DG_SM90_MOE_KERNEL": "cooperative",
}

RESULT_RE = re.compile(
    r"tokens=\s*(?P<tokens>\d+)\s+"
    r"recv=\s*(?P<recv>\d+)\s+"
    r"experts=\s*(?P<experts>\d+)\s+"
    r"(?P<latency_us>[0-9.]+)\s+us\s+"
    r"(?P<tflops>[0-9.]+)\s+TFLOPS\s+"
    r"(?P<hbm_gbs>[0-9.]+)\s+GB/s\s+"
    r"\(rank(?P<rank>\d+)\)"
)


def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def parse_env_pair(pair: str) -> tuple[str, str]:
    if "=" not in pair:
        raise argparse.ArgumentTypeError(f"expected KEY=VALUE, got {pair!r}")
    key, value = pair.split("=", 1)
    if not key:
        raise argparse.ArgumentTypeError(f"empty env key in {pair!r}")
    return key, value


def build_command(args: argparse.Namespace) -> list[str]:
    bench_script = Path(args.bench_script)
    if not bench_script.is_absolute():
        bench_script = repo_root() / bench_script

    cmd = [
        args.python,
        str(bench_script),
        "--num-processes",
        str(args.num_processes),
        "--batches",
        *[str(t) for t in args.tokens],
        "--hidden",
        str(GLM52_SHAPE["hidden"]),
        "--intermediate-hidden",
        str(GLM52_SHAPE["intermediate_hidden"]),
        "--num-experts",
        str(GLM52_SHAPE["num_experts"]),
        "--num-topk",
        str(GLM52_SHAPE["num_topk"]),
        "--activation-clamp",
        str(args.activation_clamp),
        "--fast-math",
        "1" if args.fast_math else "0",
        "--num-tests",
        str(args.num_tests),
    ]
    if args.baseline:
        cmd += [
            "--baseline",
            "--baseline-version",
            args.baseline_version,
            "--baseline-warmup",
            str(args.baseline_warmup),
            "--baseline-repeat",
            str(args.baseline_repeat),
        ]
    cmd += args.extra_arg
    return cmd


def build_env(args: argparse.Namespace) -> dict[str, str]:
    env = os.environ.copy()
    env.update(DEFAULT_ENV)
    if args.cuda_visible_devices:
        env["CUDA_VISIBLE_DEVICES"] = args.cuda_visible_devices
    elif "CUDA_VISIBLE_DEVICES" not in env:
        env["CUDA_VISIBLE_DEVICES"] = ",".join(str(i) for i in range(args.num_processes))
    for key, value in args.env:
        env[key] = value
    if args.jit_cache_dir:
        env["DG_JIT_CACHE_DIR"] = str(Path(args.jit_cache_dir).resolve())
    return env


def parse_results(log_text: str) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for match in RESULT_RE.finditer(log_text):
        item = match.groupdict()
        rows.append({
            "tokens_per_rank": int(item["tokens"]),
            "recv_tokens_rank": int(item["recv"]),
            "touched_experts_rank": int(item["experts"]),
            "latency_us": float(item["latency_us"]),
            "tflops": float(item["tflops"]),
            "hbm_gbs": float(item["hbm_gbs"]),
            "printed_rank": int(item["rank"]),
        })
    return rows


def write_results(output_dir: Path, rows: list[dict[str, object]]) -> None:
    csv_path = output_dir / "results.csv"
    fieldnames = [
        "tokens_per_rank",
        "recv_tokens_rank",
        "touched_experts_rank",
        "latency_us",
        "tflops",
        "hbm_gbs",
        "printed_rank",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-processes", type=int, choices=(2, 4, 8), default=4)
    parser.add_argument("--tokens", type=int, nargs="+", default=list(DEFAULT_TOKENS))
    parser.add_argument("--num-tests", type=int, default=30)
    parser.add_argument("--activation-clamp", type=float, default=10.0)
    parser.add_argument("--fast-math", type=int, choices=(0, 1), default=1)
    parser.add_argument("--label", default="glm52")
    parser.add_argument("--output-dir", default="")
    parser.add_argument("--bench-script", default="tests/bench_mega_moe_sm90.py")
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--cuda-visible-devices", default="")
    parser.add_argument("--jit-cache-dir", default="")
    parser.add_argument("--env", type=parse_env_pair, action="append", default=[],
                        help="Extra environment override, e.g. KEY=VALUE")
    parser.add_argument("--extra-arg", action="append", default=[],
                        help="Extra argument forwarded to bench_mega_moe_sm90.py")
    parser.add_argument("--baseline", action="store_true",
                        help="Also run the DeepEP+TileLang baseline from the bench script")
    parser.add_argument("--baseline-version", default="v2", choices=("v1", "v2", "both"))
    parser.add_argument("--baseline-warmup", type=int, default=5)
    parser.add_argument("--baseline-repeat", type=int, default=1)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    output_dir = Path(args.output_dir or f"benchmarks/sm90-megamoe/glm52_{args.num_processes}gpu_{timestamp}")
    if not output_dir.is_absolute():
        output_dir = repo_root() / output_dir

    cmd = build_command(args)
    env = build_env(args)
    metadata = {
        "label": args.label,
        "shape": GLM52_SHAPE,
        "tokens_per_rank": args.tokens,
        "num_processes": args.num_processes,
        "num_tests": args.num_tests,
        "activation_clamp": args.activation_clamp,
        "fast_math": bool(args.fast_math),
        "command": cmd,
        "env": {key: env.get(key, "") for key in sorted(set(DEFAULT_ENV) | {"CUDA_VISIBLE_DEVICES", "DG_JIT_CACHE_DIR"})},
    }

    if args.dry_run:
        print(" ".join(shlex.quote(part) for part in cmd))
        print(json.dumps(metadata, indent=2, sort_keys=True))
        return 0

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")

    log_path = output_dir / "bench.log"
    print(f"[glm52] output_dir={output_dir}", flush=True)
    print(f"[glm52] command={' '.join(shlex.quote(part) for part in cmd)}", flush=True)
    with log_path.open("w", encoding="utf-8") as log_file:
        log_file.write(f"output_dir={output_dir}\n")
        log_file.write(f"command={' '.join(shlex.quote(part) for part in cmd)}\n")
        log_file.write(f"shape={json.dumps(GLM52_SHAPE, sort_keys=True)}\n")
        log_file.flush()
        proc = subprocess.run(
            cmd,
            cwd=repo_root(),
            env=env,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            check=False,
        )
        print(proc.stdout, end="")
        log_file.write(proc.stdout)

    rows = parse_results(log_path.read_text(encoding="utf-8", errors="replace"))
    write_results(output_dir, rows)
    (output_dir / "results.json").write_text(json.dumps(rows, indent=2, sort_keys=True), encoding="utf-8")
    if not rows:
        print(f"[glm52] warning: no result rows parsed from {log_path}", file=sys.stderr)
    return proc.returncode


if __name__ == "__main__":
    raise SystemExit(main())
