# SM90 MegaMoE GLM5.2 H200 Baseline

This document tracks the maintained GLM5.2 4-GPU H200 benchmark lane for SM90
MegaMoE performance work.

## Shape

Source: `/Users/xinyiliu/Downloads/GLM5.2-config.json`.

| Field | Config key | Value |
| --- | --- | ---: |
| hidden | `hidden_size` | 6144 |
| expert intermediate | `moe_intermediate_size` | 2048 |
| routed experts | `n_routed_experts` | 256 |
| top-k | `num_experts_per_tok` | 8 |

Use `moe_intermediate_size`, not dense `intermediate_size=12288`, for the routed
expert GEMMs.

## Maintained Runner

Use [scripts/run_sm90_megamoe_glm52_sweep.py](/Users/xinyiliu/Desktop/TAI-Intern/Code/DeepGEMM/scripts/run_sm90_megamoe_glm52_sweep.py).

Default comparison lane:

```bash
python scripts/run_sm90_megamoe_glm52_sweep.py \
  --num-processes 4 \
  --tokens 64 128 256 512 1024 2048 4096 8192 \
  --num-tests 30
```

The runner also supports `--num-processes 2` and `--num-processes 8`, but the
optimization comparison lane is fixed to 4 GPUs unless explicitly stated
otherwise.

## Version Matrix

| Label | Commit | Included? | Reason |
| --- | --- | --- | --- |
| `pr360_original` | `f701b75e44083052f6870dd3ccba3bc6d902f64b` | yes | Original PR360 branch point: `Merge per128 kernel into sm90-mega-moe-pingpong-coop`. |
| `l2_per_k_ready` | `d8c2e16e9ce82fb75842d00a96dd5b2e76913e93` | yes | PR360-after performance change: L2 A readiness consumed per K-block. |
| `format_indent` | `928632218` | no | Formatting only. |
| timeline/profiler commits | `d182521cf`, `d684f975f`, `2e65b948f`, `515d3ee06` | no | Profiling infrastructure, not a production performance change. |

Current uncommitted dispatch double-buffer work is not part of this historical
git matrix. If measured, record it separately as a WIP candidate.

## H200 Host

Target host:

```text
ssh root@REDACTED-H200-HOST
```

Detected GPUs:

```text
0..3: NVIDIA H200, 143771 MiB
Driver Version: 580.126.09
CUDA Version: 13.0
Fabric State: Completed
Fabric Status: Success
```

Python environment:

```text
/root/deepgemm_glm52_history/.venv
managed by uv 0.11.28
torch 2.12.0.dev20260408+cu128
triton 3.7.0+git282c8251
```

Remote workspace:

```text
/root/deepgemm_glm52_history/
  .venv/
  shared_third_party/
  src/f701b75e4/
  src/d8c2e16e9/
  jit_cache/pr360_original_full/
  jit_cache/l2_per_k_ready_full/
  results/pr360_original_full/
  results/l2_per_k_ready_full/
```

Local copied results:

```text
profile_results/benchmark/glm52_h200_history/pr360_original_full/
profile_results/benchmark/glm52_h200_history/l2_per_k_ready_full/
```

## Previous Host Note

The previous host `root@REDACTED-H200-HOST` was blocked on CUDA initialization:

```text
torch.cuda allocation fails with CUDA error 802: system not yet initialized
nvidia-fabricmanager.service: failed
nvidia-smi -q: Fabric State = In Progress
```

After explicit authorization, `systemctl restart nvidia-fabricmanager` was
attempted on `root@REDACTED-H200-HOST`, but it still failed:

```text
request to query NVSwitch device information from NVSwitch driver failed
with error: WARNING Nothing to do [NV_WARN_NOTHING_TO_DO]
"/usr/bin/nv-fabricmanager -c /usr/share/nvidia/nvswitch/fabricmanager.cfg" failed
```

Additional observations:

```text
nvidia-smi topo -m: all GPU pairs show NV18
lsmod: nvidia_uvm/nvidia_drm/nvidia_modeset/nvidia are loaded
modinfo nvidia-nvswitch: no module information found
/proc/driver/nvidia-nvswitch exists, but only exposes permissions/devices metadata
```

The benchmark below was run on the replacement blank-image host
`root@REDACTED-H200-HOST`, where Fabric completed successfully.

## Results

Command, for each version after installing that source tree into the uv venv:

```bash
python scripts/run_sm90_megamoe_glm52_sweep.py \
  --num-processes 4 \
  --tokens 64 128 256 512 1024 2048 4096 8192 \
  --num-tests 30 \
  --activation-clamp 10.0 \
  --fast-math 1
```

Environment:

```text
CUDA_VISIBLE_DEVICES=0,1,2,3
DG_SM90_MOE_KERNEL=cooperative
TORCH_SYMM_MEM_DISABLE_MULTICAST=1
NVSHMEM_IBGDA_ENABLE=0
NVSHMEM_DISABLE_IBGDA=1
EP_DISABLE_GIN=1
```

Raw logs and parsed CSVs are under
`profile_results/benchmark/glm52_h200_history/{pr360_original_full,l2_per_k_ready_full}/`.

| Tokens/rank | PR360 latency us | L2 per-K latency us | Delta vs PR360 | PR360 TFLOPS | L2 per-K TFLOPS | PR360 HBM GB/s | L2 per-K HBM GB/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 671.8 | 669.9 | -0.28% | 57.4 | 57.6 | 3557 | 3567 |
| 128 | 685.1 | 681.7 | -0.50% | 113.7 | 114.3 | 3560 | 3578 |
| 256 | 687.3 | 689.3 | +0.29% | 228.7 | 228.0 | 3583 | 3573 |
| 512 | 872.4 | 885.4 | +1.49% | 357.2 | 351.9 | 2876 | 2834 |
| 1024 | 1441.4 | 1445.8 | +0.31% | 427.0 | 425.7 | 1804 | 1798 |
| 2048 | 2312.6 | 2333.8 | +0.92% | 532.9 | 528.0 | 1204 | 1193 |
| 4096 | 3944.8 | 4041.1 | +2.44% | 623.3 | 608.4 | 798 | 779 |
| 8192 | 7274.6 | 7417.4 | +1.96% | 682.1 | 669.0 | 536 | 525 |

Summary: under the fixed 4-GPU GLM5.2 H200 lane, the L2 per-K readiness change
does not improve end-to-end latency overall. It is a tiny win only at 64 and
128 tokens/rank, then regresses from 256 through 8192 tokens/rank. The largest
observed regression is 4096 tokens/rank at +2.44% latency.
