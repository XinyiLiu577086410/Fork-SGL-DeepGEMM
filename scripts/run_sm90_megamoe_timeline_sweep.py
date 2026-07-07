#!/usr/bin/env python3
import argparse
import os
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist


def _parse_activation_clamp(value: str):
    if value.lower() in ("none", "null", "inf", "infinity"):
        return None
    return float(value)


def main():
    parser = argparse.ArgumentParser(description="Run distributed SM90 MegaMoE timeline sweeps.")
    parser.add_argument("--tokens", type=int, nargs="+", default=[512, 1024, 4096])
    parser.add_argument("--hidden", type=int, default=4096)
    parser.add_argument("--intermediate-hidden", type=int, default=2048)
    parser.add_argument("--topk", type=int, default=6)
    parser.add_argument("--experts", type=int, default=256)
    parser.add_argument("--timeline-events", type=int, default=1 << 20)
    parser.add_argument("--timeline-sample-stride", type=int, default=1,
                        help="Keep every block/global scope, and sample K-loop tile events where k_block_idx %% stride == 0.")
    parser.add_argument("--output-dir", default="sm90_megamoe_timeline_sweep")
    parser.add_argument("--activation-clamp", default="10.0")
    parser.add_argument("--fast-math", type=int, default=1)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()

    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sys.path.insert(0, repo)
    sys.path.insert(0, os.path.join(repo, "tests"))

    import deep_gemm
    from deep_gemm.utils import per_token_cast_to_fp8
    from deep_gemm.utils.dist import init_dist
    from test_mega_moe_sm90 import _quantize_grouped_fp8_block_128_128

    if "LOCAL_RANK" in os.environ and "WORLD_SIZE" in os.environ:
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        torch.set_default_device("cuda")
        dist.init_process_group(backend="nccl")
        rank = dist.get_rank()
        world = dist.get_world_size()
        group = dist.new_group(list(range(world)))
    else:
        rank, world, group = init_dist(0, 1)

    hidden = args.hidden
    intermediate_hidden = args.intermediate_hidden
    num_topk = args.topk
    num_experts = args.experts
    num_experts_per_rank = num_experts // world
    max_tokens = max(args.tokens)
    activation_clamp = _parse_activation_clamp(args.activation_clamp)

    assert num_experts % world == 0
    assert hidden % 128 == 0 and intermediate_hidden % 128 == 0
    assert max_tokens > 0

    output_dir = Path(args.output_dir)
    if rank == 0:
        output_dir.mkdir(parents=True, exist_ok=True)
        print(
            f"timeline_sweep world={world} tokens={args.tokens} hidden={hidden} "
            f"ih={intermediate_hidden} experts={num_experts} topk={num_topk} "
            f"activation_clamp={activation_clamp} fast_math={bool(args.fast_math)} "
            f"timeline_events={args.timeline_events} "
            f"timeline_sample_stride={args.timeline_sample_stride}",
            flush=True,
        )
    dist.barrier()
    output_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(args.seed + rank)

    l1_bf = torch.randn(
        (num_experts_per_rank, intermediate_hidden * 2, hidden),
        dtype=torch.bfloat16,
        device="cuda",
    ) * 0.05
    l2_bf = torch.randn(
        (num_experts_per_rank, hidden, intermediate_hidden),
        dtype=torch.bfloat16,
        device="cuda",
    ) * 0.05
    l1_fp8, l1_sf = _quantize_grouped_fp8_block_128_128(l1_bf)
    l2_fp8, l2_sf = _quantize_grouped_fp8_block_128_128(l2_bf)
    transformed_l1, transformed_l2 = deep_gemm.transform_weights_for_mega_moe_sm90(
        (l1_fp8, l1_sf), (l2_fp8, l2_sf)
    )

    x_bf = torch.randn((max_tokens, hidden), dtype=torch.bfloat16, device="cuda")
    x_fp8, x_sf = per_token_cast_to_fp8(
        x_bf,
        use_ue8m0=False,
        gran_k=128,
        use_packed_ue8m0=False,
    )
    scores = torch.randn((max_tokens, num_experts), dtype=torch.float32, device="cuda")
    topk_w, topk_idx = torch.topk(scores, num_topk, dim=-1, largest=True, sorted=False)

    buffer = deep_gemm.get_symm_buffer_for_mega_moe(
        group,
        num_experts,
        max_tokens,
        num_topk,
        hidden,
        intermediate_hidden,
        use_fp8_dispatch=True,
        activation="swiglu",
    )

    def load_inputs(num_tokens):
        buffer.x[:num_tokens].copy_(x_fp8[:num_tokens])
        buffer.x_sf[:num_tokens].copy_(x_sf[:num_tokens])
        buffer.topk_idx[:num_tokens].copy_(topk_idx[:num_tokens])
        buffer.topk_weights[:num_tokens].copy_(topk_w[:num_tokens])

    def run_once(num_tokens, timeline_buffer=None):
        load_inputs(num_tokens)
        y = torch.empty((num_tokens, hidden), dtype=torch.bfloat16, device="cuda")
        deep_gemm.fp8_mega_moe(
            y,
            transformed_l1,
            transformed_l2,
            buffer,
            recipe=(128, 128, 128),
            activation="swiglu",
            activation_clamp=activation_clamp,
            fast_math=bool(args.fast_math),
            timeline_buffer=timeline_buffer,
        )
        return y

    for num_tokens in args.tokens:
        dist.barrier()
        start = time.time()
        y0 = run_once(num_tokens)
        torch.cuda.synchronize()
        no_timeline_s = time.time() - start

        dist.barrier()
        timeline = deep_gemm.make_sm90_mega_moe_timeline_buffer(
            args.timeline_events,
            sample_stride=args.timeline_sample_stride,
        )
        start = time.time()
        y1 = run_once(num_tokens, timeline)
        torch.cuda.synchronize()
        timeline_s = time.time() - start

        diff = (y0.float() - y1.float()).abs().max().item()
        event_count = int(timeline[0, 0].item())
        kept = min(event_count, args.timeline_events) + 1
        trimmed = timeline[:kept].detach().cpu()
        out_path = output_dir / f"glm51_t{num_tokens}_rank{rank}.pt"
        torch.save(trimmed, out_path)

        print(
            f"rank={rank} tokens={num_tokens} no_timeline={no_timeline_s:.6f}s "
            f"timeline={timeline_s:.6f}s events={event_count} kept={kept - 1} "
            f"diff={diff:.6f} saved={out_path}",
            flush=True,
        )
        dist.barrier()

    buffer.destroy()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
