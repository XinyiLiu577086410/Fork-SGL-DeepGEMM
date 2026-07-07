#!/usr/bin/env python3
import argparse
import os
import sys
import time

import torch
import torch.distributed as dist


def main():
    parser = argparse.ArgumentParser(description="Smoke-test SM90 MegaMoE with and without timeline tracing.")
    parser.add_argument("--tokens", type=int, default=1)
    parser.add_argument("--hidden", type=int, default=4096)
    parser.add_argument("--intermediate-hidden", type=int, default=2048)
    parser.add_argument("--topk", type=int, default=1)
    parser.add_argument("--experts", type=int, default=1)
    parser.add_argument("--timeline-events", type=int, default=1 << 18)
    parser.add_argument("--timeline-sample-stride", type=int, default=1,
                        help="Keep every block/global scope, and sample K-loop tile events where k_block_idx %% stride == 0.")
    parser.add_argument("--output", default="sm90_megamoe_timeline_smoke.pt")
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
    if rank == 0:
        print(f"rank={rank} world={world}", flush=True)
        print(f"timeline_helper={hasattr(deep_gemm, 'make_sm90_mega_moe_timeline_buffer')}", flush=True)

    torch.manual_seed(1234 + rank)
    hidden = args.hidden
    intermediate_hidden = args.intermediate_hidden
    num_tokens = args.tokens
    num_topk = args.topk
    num_experts = args.experts
    num_experts_per_rank = num_experts // world
    assert num_experts % world == 0
    assert num_topk == 1, "This smoke routes every token to expert 0 and currently expects topk=1"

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

    x_bf = torch.randn((num_tokens, hidden), dtype=torch.bfloat16, device="cuda")
    x_fp8, x_sf = per_token_cast_to_fp8(
        x_bf,
        use_ue8m0=False,
        gran_k=128,
        use_packed_ue8m0=False,
    )
    topk_idx = torch.zeros((num_tokens, num_topk), dtype=torch.int64, device="cuda")
    topk_w = torch.ones((num_tokens, num_topk), dtype=torch.float32, device="cuda")

    buffer = deep_gemm.get_symm_buffer_for_mega_moe(
        group,
        num_experts,
        num_tokens,
        num_topk,
        hidden,
        intermediate_hidden,
        use_fp8_dispatch=True,
        activation="swiglu",
    )

    def load_inputs():
        buffer.x[:num_tokens].copy_(x_fp8)
        buffer.x_sf[:num_tokens].copy_(x_sf)
        buffer.topk_idx[:num_tokens].copy_(topk_idx)
        buffer.topk_weights[:num_tokens].copy_(topk_w)

    load_inputs()
    y0 = torch.empty((num_tokens, hidden), dtype=torch.bfloat16, device="cuda")
    start = time.time()
    deep_gemm.fp8_mega_moe(
        y0,
        transformed_l1,
        transformed_l2,
        buffer,
        recipe=(128, 128, 128),
        activation="swiglu",
        activation_clamp=None,
        fast_math=True,
    )
    torch.cuda.synchronize()
    if rank == 0:
        print(
            f"no_timeline_ok elapsed={time.time() - start:.3f}s "
            f"y_absmax={y0.float().abs().max().item():.6f}",
            flush=True,
        )

    load_inputs()
    timeline = deep_gemm.make_sm90_mega_moe_timeline_buffer(
        args.timeline_events,
        sample_stride=args.timeline_sample_stride,
    )
    y1 = torch.empty((num_tokens, hidden), dtype=torch.bfloat16, device="cuda")
    start = time.time()
    deep_gemm.fp8_mega_moe(
        y1,
        transformed_l1,
        transformed_l2,
        buffer,
        recipe=(128, 128, 128),
        activation="swiglu",
        activation_clamp=None,
        fast_math=True,
        timeline_buffer=timeline,
    )
    torch.cuda.synchronize()
    event_count = int(timeline[0, 0].item())
    max_diff = (y0.float() - y1.float()).abs().max().item()
    if rank == 0:
        print(
            f"timeline_ok elapsed={time.time() - start:.3f}s "
            f"events={event_count} diff={max_diff:.6f}",
            flush=True,
        )
        torch.save(timeline.cpu(), args.output)
        print(f"saved={os.path.abspath(args.output)}", flush=True)

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
