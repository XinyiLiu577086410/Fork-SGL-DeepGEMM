#!/usr/bin/env python3
"""Run a tiny single-rank SM90 MegaMoE kt timeline smoke test."""

import argparse
import math
import os
import sys
import tempfile
from pathlib import Path

import torch
import torch.distributed as dist

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
TESTS_DIR = REPO_ROOT / "tests"
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

import deep_gemm
from deep_gemm.testing import get_arch_major
from deep_gemm.utils import per_token_cast_to_fp8
from test_mega_moe_sm90 import _quantize_grouped_fp8_block_128_128


def init_single_rank_group():
    torch.cuda.set_device(0)
    fd, path = tempfile.mkstemp(prefix="dg_sm90_megamoe_kt_", suffix=".dist")
    os.close(fd)
    os.unlink(path)
    dist.init_process_group(
        backend="nccl",
        init_method=f"file://{path}",
        rank=0,
        world_size=1,
    )
    return dist.group.WORLD


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("sm90_megamoe_kt_smoke"))
    parser.add_argument("--num-tokens", type=int, default=64)
    parser.add_argument("--hidden", type=int, default=512)
    parser.add_argument("--intermediate-hidden", type=int, default=512)
    parser.add_argument("--num-experts", type=int, default=8)
    parser.add_argument("--num-topk", type=int, default=2)
    parser.add_argument("--activation-clamp", type=float, default=10.0)
    parser.add_argument("--fast-math", type=int, default=1)
    parser.add_argument("--num-events", type=int, default=1 << 18)
    parser.add_argument("--sample-stride", type=int, default=16)
    parser.add_argument("--smem-records-per-track", type=int, default=8)
    parser.add_argument("--target-cta", type=int, default=0)
    args = parser.parse_args()

    group = init_single_rank_group()
    if get_arch_major() != 9:
        raise RuntimeError(f"SM90 MegaMoE requires SM90, got SM{get_arch_major()}0")

    torch.manual_seed(0)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    num_ranks = 1
    num_experts_per_rank = args.num_experts // num_ranks
    assert args.num_experts % num_ranks == 0
    assert args.hidden % 256 == 0
    assert args.intermediate_hidden % 128 == 0

    x_bf = torch.randn((args.num_tokens, args.hidden), dtype=torch.bfloat16, device="cuda")
    l1_bf = torch.randn(
        (num_experts_per_rank, args.intermediate_hidden * 2, args.hidden),
        dtype=torch.bfloat16,
        device="cuda",
    ) * 0.05
    l2_bf = torch.randn(
        (num_experts_per_rank, args.hidden, args.intermediate_hidden),
        dtype=torch.bfloat16,
        device="cuda",
    ) * 0.05
    scores = torch.randn((args.num_tokens, args.num_experts), dtype=torch.float, device="cuda")
    topk_w, topk_idx = torch.topk(scores, args.num_topk, dim=-1, largest=True, sorted=False)

    x_fp8, x_sf = per_token_cast_to_fp8(
        x_bf, use_ue8m0=False, gran_k=128, use_packed_ue8m0=False)
    l1_w_fp8, l1_w_sf = _quantize_grouped_fp8_block_128_128(l1_bf)
    l2_w_fp8, l2_w_sf = _quantize_grouped_fp8_block_128_128(l2_bf)
    transformed_l1, transformed_l2 = deep_gemm.transform_weights_for_mega_moe_sm90(
        (l1_w_fp8, l1_w_sf),
        (l2_w_fp8, l2_w_sf),
    )

    buffer = deep_gemm.get_symm_buffer_for_mega_moe(
        group,
        args.num_experts,
        args.num_tokens,
        args.num_topk,
        args.hidden,
        args.intermediate_hidden,
    )
    cum_stats = torch.zeros(num_experts_per_rank, dtype=torch.int, device="cuda")

    def run_once(timeline_buffer=None):
        buffer.x[:args.num_tokens].copy_(x_fp8)
        buffer.x_sf[:args.num_tokens].copy_(x_sf)
        buffer.topk_idx[:args.num_tokens].copy_(topk_idx)
        buffer.topk_weights[:args.num_tokens].copy_(topk_w)
        y = torch.empty((args.num_tokens, args.hidden), dtype=torch.bfloat16, device="cuda")
        deep_gemm.fp8_mega_moe(
            y,
            transformed_l1,
            transformed_l2,
            buffer,
            cumulative_local_expert_recv_stats=cum_stats,
            recipe=(128, 128, 128),
            activation="swiglu",
            activation_clamp=args.activation_clamp if math.isfinite(args.activation_clamp) else None,
            fast_math=bool(args.fast_math),
            timeline_buffer=timeline_buffer,
        )
        return y

    # Warm up / JIT compile without recording, then record a clean traced launch.
    y_warmup = run_once(None)
    torch.cuda.synchronize()
    timeline = deep_gemm.make_sm90_mega_moe_timeline_buffer(
        num_events=args.num_events,
        sample_stride=args.sample_stride,
        smem_records_per_track=args.smem_records_per_track,
        target_cta=args.target_cta,
        target_group=-1,
    )
    y = run_once(timeline)
    torch.cuda.synchronize()

    raw_path = args.output_dir / "sm90_megamoe_kt_timeline.pt"
    torch.save(timeline.detach().cpu(), raw_path)

    checksum = float(y.float().abs().sum().item())
    warmup_checksum = float(y_warmup.float().abs().sum().item())
    print(f"raw_trace={raw_path}")
    print(f"shape=tokens{args.num_tokens}_hidden{args.hidden}_ih{args.intermediate_hidden}_experts{args.num_experts}_topk{args.num_topk}")
    print(f"checksum={checksum:.6f} warmup_checksum={warmup_checksum:.6f}")

    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
