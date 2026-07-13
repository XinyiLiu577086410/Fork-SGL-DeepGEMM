# MEGAMOE SM90 开发日志

## 变更提交索引

说明：

- Git commit 本身不保存“创建时所在 branch”。下表的 branch 是当前仓库可见的开发/落地分支，或该 commit 仍被包含的 PR 分支。
- `未保留` 表示当时使用过临时插桩或临时脚本，但最终代码没有保留；只有实验记录随对应 commit 入库。
- 索引维护类提交只更新本表，不再单独列为 MegaMoE 功能变更。

| 变更 | Branch | Commit | 状态/说明 |
| --- | --- | --- | --- |
| PR360 原始 SM90 MegaMoE cooperative 基线 | `sm90-mega-moe-pingpong-coop`, `remotes/pr-360/sm90-mega-moe-pingpong-coop` | `f701b75e44083052f6870dd3ccba3bc6d902f64b` | `Merge per128 kernel into sm90-mega-moe-pingpong-coop` |
| L2 A readiness 改为按 K-block 消费；H200 K0 latency/A-B 结果记录 | `codex/sm90-megamoe-clean-dev` | `d8c2e16e9ce82fb75842d00a96dd5b2e76913e93` | 生产代码保留 per-K readiness；cycle-counter 插桩未保留 |
| HBM timeline profiler 第一版、scope v2、GLM5.1 timeline sweep、Math WG 空白细分 | `codex/sm90-megamoe-clean-dev` | `d182521cfa6674a7725fb7ce35e793b847b42bd9` | 后续已被新的 profiler 方向替换 |
| SMEM ring timeline buffer、timeline sampling v37 K-loop tile stride | `codex/sm90-megamoe-clean-dev` | `d684f975f9d249b52e79033992f9dd5a169b2238` | profiler 基础设施提交 |
| 细化 SM90 MegaMoE timeline events | `codex/sm90-megamoe-clean-dev` | `2e65b948f34c1f48b8fd27918cb5aebada3c0aed` | profiler 事件整理提交 |
| 移除 legacy SM90 MegaMoE timeline profiler | `codex/sm90-megamoe-clean-dev` | `515d3ee066dbafaea5459cbdf599a55a52f04481` | 移除旧版 HBM event timeline profiler |
| `DeepEP`/`kernel-tracer` submodule 化和 KT include 接入 | `codex/sm90-megamoe-clean-dev` | `283a1293c8068a5cdeecff7989612e8c85a1886a` | `third-party/DeepEP`、`third-party/kernel-tracer` gitlink；build/JIT 加入 KT include path |
| SM90 MegaMoE KT tracing 和 dispatch pull 双缓冲 | `codex/sm90-megamoe-clean-dev` | `272c94882deddf03d1dc6b75b9cae258b7279188` | KT fixed-track timeline、decode/smoke tooling、benchmark timeline flags；dispatch pull 使用双 SMEM staging；2026-07-13 消融未确认端到端收益 |
| GLM5.2 H200 baseline 文档和维护版 sweep runner | `codex/sm90-megamoe-clean-dev` | `05362dbffb174308182d663da46376956828372d` | 固定 GLM5.2 shape；2/4/8 卡 sweep runner；4 卡 H200 baseline 结果文档 |
| 文档移入 `docs/`、`profile_results/` ignore、开发日志提交索引 | `codex/sm90-megamoe-clean-dev` | `71718c67826c0993e7f86c5a7ec18de00f5a6b9b` | 文档/目录整理提交 |

### 2026-07-02：SM90 cooperative L2 A readiness 改为按 K-block 消费

#### 背景

前面 cycle counter 和 NCU 分析显示，SM90 cooperative MegaMoE 的 L2 首个 K-block 在 `math_a_full_barrier_wait_l2_k0` 上有明显等待。继续拆分后，问题不应理解成单个 A TMA 事务本身很慢，而是 L2 A-loader 在消费 L1 输出时，原代码需要等一个 M-block 下所有 L1 output N-block 都发布完成，才开始给 L2 这个 M-block 的 A pipeline 喂数据。

对当前 shape，有一个关键一一对应关系：

```text
L1 output N-block: BLOCK_N / 2 = 128 个 intermediate 列
L2 activation K-block: BLOCK_K = 128 个 intermediate 列
L1_SHAPE_N / BLOCK_N == L2_SHAPE_K / BLOCK_K
```

所以 L2 的每个 activation K-block 实际只依赖一个 L1 output N-block 的 ready bit，不需要等完整 mask。

#### 代码改动

开发 worktree：

```text
/Users/xinyiliu/Desktop/TAI-Intern/Code/DeepGEMM-clean-dev
branch: codex/sm90-megamoe-clean-dev
```

核心文件：

```text
deep_gemm/include/deep_gemm/impls/sm90_fp8_mega_moe_cooperative.cuh
csrc/apis/mega.hpp
```

主要改动：

```cpp
constexpr uint32_t kNumL1OutputBlockNs = L1_SHAPE_N / BLOCK_N;
constexpr uint32_t kNumL2ActKBlocks    = L2_SHAPE_K / BLOCK_K;
DG_STATIC_ASSERT(kNumL1OutputBlockNs == kNumL2ActKBlocks,
                 "Each L1 output N block must map to one L2 activation K block");
DG_STATIC_ASSERT(kNumL1OutputBlockNs <= 64,
                 "L2 arrival mask has one bit per L1 output N block");
```

旧逻辑是在 L2 K-loop 之前等待完整 `l2_arrival_mask == all_bits`。新逻辑是在 L2 K-loop 内按当前 `k_block_idx` 等对应 bit：

```cpp
if (block_phase == sched::BlockPhase::Linear2) {
    const uint64_t expected_bit = 1ull << k_block_idx;
    while ((ptx::ld_acq_gpu(l2_arrival_mask_ptr) & expected_bit) == 0)
        ;
}
```

含义变成：L2 A-loader 只在当前 L2 activation K-block 需要的 L1 output slice ready 后启动对应 A TMA，不再被同一 M-block 里后续 K-slice 的 L1 输出阻塞。

同时更新了 `csrc/apis/mega.hpp` 中 `l2_arrival_mask` 的注释，说明该 mask 现在被 SM90 L2 按 activation K-block 消费。

#### 同步到 g0033

用户要求直接使用远端：

```text
g0033:/mnt/beegfs/lxy/DeepGEMM
container: sglang-lxy
venv: /mnt/beegfs/lxy/DeepGEMM/.venv
```

只覆盖 `.cuh`/`mega.hpp` 后曾出现 illegal memory access。检查发现远端源树与本地 clean worktree 在 host/JIT 相关文件上也有差异，所以改为整块同步源码：

```bash
scp -r csrc deep_gemm tests scripts setup.py CMakeLists.txt install.sh develop.sh build.sh \
  g0033:/mnt/beegfs/lxy/DeepGEMM/
```

远端重新安装 editable extension：

```bash
ssh g0033 'docker exec sglang-lxy bash -lc "cd /mnt/beegfs/lxy/DeepGEMM; \
  export DG_USE_LOCAL_VERSION=0; \
  export DG_FORCE_BUILD=1; \
  .venv/bin/python -m pip install -e . --no-build-isolation"'
```

构建完成，远端安装版本从 `deep_gemm 2.5.0+local` 切到 `deep_gemm 2.5.0`。

另外，`DG_JIT_USE_NVRTC=1` 在该远端环境里会因为缺少 CUDA std/NVRTC 头文件路径而失败，所以正式测试均使用默认 JIT 路径，也就是 unset `DG_JIT_USE_NVRTC`。

#### 通用测试环境

所有测试均在 g0033 的 `sglang-lxy` 容器内运行：

```bash
cd /mnt/beegfs/lxy/DeepGEMM
export TORCH_SYMM_MEM_DISABLE_MULTICAST=1
export NVSHMEM_IBGDA_ENABLE=0
export NVSHMEM_DISABLE_IBGDA=1
export EP_DISABLE_GIN=1
unset DG_JIT_USE_NVRTC
export DG_SM90_MOE_KERNEL=cooperative
```

#### 2 卡 correctness

命令：

```bash
ssh g0033 'docker exec sglang-lxy bash -lc "cd /mnt/beegfs/lxy/DeepGEMM; \
  export CUDA_VISIBLE_DEVICES=0,1; \
  export TORCH_SYMM_MEM_DISABLE_MULTICAST=1; \
  export NVSHMEM_IBGDA_ENABLE=0; \
  export NVSHMEM_DISABLE_IBGDA=1; \
  export EP_DISABLE_GIN=1; \
  unset DG_JIT_USE_NVRTC; \
  export DG_SM90_MOE_KERNEL=cooperative; \
  export DG_JIT_CACHE_DIR=/mnt/beegfs/lxy/DeepGEMM/.deep_gemm_jit_perk_correctness_2rank_layers_0702_1; \
  .venv/bin/python tests/test_mega_moe_sm90.py --num-processes 2 --layers 1 2 3 4 --fail-fast"'
```

结果：

```text
SM90 MegaMoE test plan: 32 scenarios across layers [1, 2, 3, 4] on 2 ranks
...
PASSED all 32 scenarios
```

#### 8 卡 smoke correctness

命令：

```bash
ssh g0033 'docker exec sglang-lxy bash -lc "cd /mnt/beegfs/lxy/DeepGEMM; \
  export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7; \
  export TORCH_SYMM_MEM_DISABLE_MULTICAST=1; \
  export NVSHMEM_IBGDA_ENABLE=0; \
  export NVSHMEM_DISABLE_IBGDA=1; \
  export EP_DISABLE_GIN=1; \
  unset DG_JIT_USE_NVRTC; \
  export DG_SM90_MOE_KERNEL=cooperative; \
  export DG_JIT_CACHE_DIR=/mnt/beegfs/lxy/DeepGEMM/.deep_gemm_jit_perk_correctness_8rank_smoke_0702_1; \
  .venv/bin/python tests/test_mega_moe_sm90.py --num-processes 8 --layers 1 --fail-fast"'
```

结果：

```text
SM90 MegaMoE test plan: 1 scenarios across layers [1] on 8 ranks
  [L1.smoke                        ] diff=0.0001 (tol=0.01) OK

PASSED all 1 scenarios
```

#### 8 卡 layer-2 correctness

命令：

```bash
ssh g0033 'docker exec sglang-lxy bash -lc "cd /mnt/beegfs/lxy/DeepGEMM; \
  export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7; \
  export TORCH_SYMM_MEM_DISABLE_MULTICAST=1; \
  export NVSHMEM_IBGDA_ENABLE=0; \
  export NVSHMEM_DISABLE_IBGDA=1; \
  export EP_DISABLE_GIN=1; \
  unset DG_JIT_USE_NVRTC; \
  export DG_SM90_MOE_KERNEL=cooperative; \
  export DG_JIT_CACHE_DIR=/mnt/beegfs/lxy/DeepGEMM/.deep_gemm_jit_perk_correctness_8rank_l2_0702_1; \
  .venv/bin/python tests/test_mega_moe_sm90.py --num-processes 8 --layers 2 --fail-fast"'
```

结果：

```text
SM90 MegaMoE test plan: 8 scenarios across layers [2] on 8 ranks
  [L2.heur.small.t64               ] diff=0.0001 (tol=0.01) OK
  [L2.heur.midA.t256               ] diff=0.0001 (tol=0.01) OK
  [L2.heur.midB.t512               ] diff=0.0001 (tol=0.01) OK
  [L2.heur.large.t2048             ] diff=0.0001 (tol=0.01) OK
  [L2.profile_topk8.t16            ] diff=0.0001 (tol=0.01) OK
  [L2.profile_topk8.t64            ] diff=0.0001 (tol=0.01) OK
  [L2.profile_topk8.t260           ] diff=0.0001 (tol=0.01) OK
  [L2.profile_topk8.t1024          ] diff=0.0001 (tol=0.01) OK

PASSED all 8 scenarios
```

#### 8 卡正式 shape benchmark

命令：

```bash
ssh g0033 'docker exec sglang-lxy bash -lc "cd /mnt/beegfs/lxy/DeepGEMM; \
  export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7; \
  export TORCH_SYMM_MEM_DISABLE_MULTICAST=1; \
  export NVSHMEM_IBGDA_ENABLE=0; \
  export NVSHMEM_DISABLE_IBGDA=1; \
  export EP_DISABLE_GIN=1; \
  unset DG_JIT_USE_NVRTC; \
  export DG_SM90_MOE_KERNEL=cooperative; \
  export DG_JIT_CACHE_DIR=/mnt/beegfs/lxy/DeepGEMM/.deep_gemm_jit_perk_bench_8rank_official_0702_1; \
  .venv/bin/python tests/bench_mega_moe_sm90.py \
    --num-processes 8 \
    --batches 1 8 32 1024 4096 8192 \
    --hidden 7168 \
    --intermediate-hidden 2048 \
    --num-experts 256 \
    --num-topk 8 \
    --num-tests 3"'
```

结果：

```text
SM90 MegaMoE bench: ranks=8 hidden=7168 ih=2048 experts=256 topk=8 masked_ratio=0.0 fast_math=True baseline=False
 tokens=   1  recv=    7  experts=   7    178.8 us     3.4 TFLOPS    1725 GB/s  (rank0)
 tokens=   8  recv=   68  experts=  29    392.7 us    15.3 TFLOPS    3257 GB/s  (rank0)
 tokens=  32  recv=  229  experts=  32    431.6 us    46.7 TFLOPS    3279 GB/s  (rank0)
 tokens=1024  recv= 8206  experts=  32   1395.3 us   518.0 TFLOPS    1161 GB/s  (rank0)
 tokens=4096  recv=32846  experts=  32   4359.7 us   663.6 TFLOPS     516 GB/s  (rank0)
 tokens=8192  recv=65224  experts=  32   8480.6 us   677.4 TFLOPS     363 GB/s  (rank0)
```

注意：这轮 benchmark 是改动后的绝对值测试，未在同一远端环境中跑 baseline A/B，因此这里只记录“跑通和当前性能值”，不单独声明加速比。

#### 当前结论

- per-K `l2_arrival_mask` 消费逻辑在 2 卡全量 correctness、8 卡 smoke、8 卡 layer-2 correctness 下均通过。
- 8 卡正式 shape benchmark 能完整跑完 `tokens=1/8/32/1024/4096/8192`。
- 这次改动降低了 L2 A-loader 对同一 M-block 后续 L1 output slice 的不必要依赖；下一步如果要确认收益，需要在同一源码基线和同一机器上跑 baseline A/B，或者恢复 cycle counter 对 `math_a_full_barrier_wait_l2_k0`、`l2_mask_publish_to_a_ready` 做前后对比。

### 2026-07-03：4 卡 H200 上验证 L2 K0 latency

#### 目的

在用户提供的新 4 卡 H200 机器上，用 `DG_SM90_MEGAMOE_PROFILE=1`
重新验证 per-K `l2_arrival_mask` 之后的 K0 barrier latency。这里测的是
device-side `clock64()` cycle counter，不是 NCU stall 采样。

注意：本节使用的 device-side cycle-counter runner 属于临时插桩；最终提交只保留
per-K readiness 代码和实验记录，不保留 `profile_stats` API、`clock64()` 计数器
或临时 profile 脚本。

远端：

```text
ssh root@REDACTED-H200-HOST
GPU: 4 x NVIDIA H200
venv: /root/dg-venv
实验目录: /root/DeepGEMM-k0-latency-clean
本次日志: /root/DeepGEMM-k0-latency-clean/results/k0_latency_h200_4gpu_20260703_101554.log
```

说明：远端 `/root/DeepGEMM` 本身是旧实验脏目录，所以没有直接覆盖。先从它复制出
`/root/DeepGEMM-k0-latency-clean`，再从本地 clean-dev 同步 `csrc/`、`deep_gemm/`、
`scripts/`、`setup.py`、`CMakeLists.txt`，最后在 `/root/dg-venv` 中重新
`pip install -e . --no-build-isolation`。

#### 运行命令

```bash
cd /root/DeepGEMM-k0-latency-clean
source /root/dg-venv/bin/activate
mkdir -p results
export DG_JIT_CACHE_DIR=/root/dg_jit_cache_k0_latency_clean
export DG_SM90_MEGAMOE_PROFILE=1
export DG_SM90_MOE_KERNEL=cooperative
export TORCH_SYMM_MEM_DISABLE_MULTICAST=1
export NVSHMEM_IBGDA_ENABLE=0
export NVSHMEM_DISABLE_IBGDA=1
export EP_DISABLE_GIN=1
python scripts/profile_sm90_megamoe_k0_latency.py \
  --num-processes 4 \
  --tokens 1 8 32 1024 \
  --max-tokens 1024 \
  --hidden 4096 \
  --intermediate-hidden 2048 \
  --num-experts 256 \
  --topk 6 \
  --warmups 1 \
  --profile-iters 3 \
  --clock-mhz 1980 \
  2>&1 | tee results/k0_latency_h200_4gpu_20260703_101554.log
```

H200 的 `nvidia-smi --query-gpu=clocks.sm,clocks.max.sm` 显示空闲 clock
为 345 MHz，max SM clock 为 1980 MHz；下表按 1980 MHz 换算 us，cycles
是原始 counter 平均值。

#### 关键结果

```text
tokens=1, kernel elapsed mean 273.069 us
  a_loader_l2_mask_bit_wait_k0      47.548 us ( 94144.3 cyc), count=69
  a_loader_l2_mask_bit_wait_steady   0.601 us (  1189.1 cyc), count=1035
  math_full_barrier_wait_l2_k0      32.191 us ( 63737.5 cyc), count=8832
  math_full_barrier_wait_l2_steady   1.149 us (  2274.6 cyc), count=132480

tokens=8, kernel elapsed mean 1055.517 us
  a_loader_l2_mask_bit_wait_k0       2.432 us (  4816.3 cyc), count=390
  a_loader_l2_mask_bit_wait_steady   1.407 us (  2786.2 cyc), count=5850
  math_full_barrier_wait_l2_k0       3.665 us (  7256.3 cyc), count=49920
  math_full_barrier_wait_l2_steady   2.300 us (  4554.3 cyc), count=748800

tokens=32, kernel elapsed mean 1785.920 us
  a_loader_l2_mask_bit_wait_k0       5.320 us ( 10533.2 cyc), count=741
  a_loader_l2_mask_bit_wait_steady   1.864 us (  3691.2 cyc), count=11115
  math_full_barrier_wait_l2_k0       6.273 us ( 12421.1 cyc), count=94848
  math_full_barrier_wait_l2_steady   2.712 us (  5370.2 cyc), count=1422720

tokens=1024, kernel elapsed mean 3357.448 us
  a_loader_l2_mask_bit_wait_k0       5.861 us ( 11604.2 cyc), count=1536
  a_loader_l2_mask_bit_wait_steady   2.416 us (  4783.7 cyc), count=23040
  math_full_barrier_wait_l2_k0       5.347 us ( 10587.8 cyc), count=196608
  math_full_barrier_wait_l2_steady   2.740 us (  5425.5 cyc), count=2949120
```

#### 结论

- 新 per-K bit readiness 下，`math_full_barrier_wait_l2_k0` 没有再出现之前
  百微秒级的平均等待；4 卡 H200 上本次测到的是约
  `32.191 us (63737.5 cyc)` at tokens=1，tokens=8/32/1024 下约
  `3.665/6.273/5.347 us`。
- tokens=1 仍然有明显 K0 峰值，`a_loader_l2_mask_bit_wait_k0` 达到
  `47.548 us (94144.3 cyc)`，说明首个 L2 K-block 仍在等第一个对应 L1 output
  slice ready，但它已经不是“等待完整 16 个 L1 N-block”的旧语义。
- 这次 runner 带有 profile atomic counter，会扰动端到端 kernel elapsed；所以
  `elapsed_us` 只作为上下文，判断 K0 latency 以各 counter 的 cycles 为准。

### 2026-07-03：4 卡 H200 old/full-mask vs new/per-K 端到端 A/B

#### 目的

验证 per-K `l2_arrival_mask` readiness 虽然降低了 L2 K0 counter latency，是否能转化成
端到端 kernel latency 提升。

远端实例中途更换 IP，最终使用：

```text
ssh root@REDACTED-H200-HOST
实验目录: /root/DeepGEMM-k0-latency-clean
venv: /root/dg-venv
```

测试 shape 与 K0 counter 测试保持一致：

```text
ranks=4
hidden=4096
intermediate_hidden=2048
experts=256
topk=6
tokens=1 8 32 1024
```

环境：

```bash
unset DG_SM90_MEGAMOE_PROFILE
export DG_SM90_MOE_KERNEL=cooperative
export TORCH_SYMM_MEM_DISABLE_MULTICAST=1
export NVSHMEM_IBGDA_ENABLE=0
export NVSHMEM_DISABLE_IBGDA=1
export EP_DISABLE_GIN=1
export CUDA_VISIBLE_DEVICES=0,1,2,3
```

new/per-K 使用当前源码：

```cpp
const uint64_t expected_bit = 1ull << k_block_idx;
while ((ptx::ld_acq_gpu(l2_arrival_mask_ptr) & expected_bit) == 0)
    ;
```

old/full-mask 是临时 patch 同一个 `.cuh` 文件得到：

```cpp
const uint64_t expected_mask = num_k_blocks == 64
                               ? ~0ull
                               : ((1ull << num_k_blocks) - 1ull);
while ((ptx::ld_acq_gpu(l2_arrival_mask_ptr) & expected_mask) != expected_mask)
    ;
```

跑完后已恢复为 new/per-K 源码，远端确认：

```text
expected_bit = 1ull << k_block_idx
```

#### 端到端 benchmark 结果

命令模板：

```bash
python tests/bench_mega_moe_sm90.py \
  --num-processes 4 \
  --batches 1 8 32 1024 \
  --hidden 4096 \
  --intermediate-hidden 2048 \
  --num-experts 256 \
  --num-topk 6 \
  --num-tests 30
```

30-tests 结果：

```text
new/per-K
  tokens=   1  125.8 us
  tokens=   8  287.0 us
  tokens=  32  461.3 us
  tokens=1024  815.3 us

old/full-mask
  tokens=   1  198.2 us
  tokens=   8  288.3 us
  tokens=  32  461.8 us
  tokens=1024  813.9 us
```

其中 tokens=1 在多轮中波动较大。单独用 100-tests 复测 tokens=1：

```text
old/full-mask tokens=1: 128.0 us
new/per-K     tokens=1: 127.2 us
```

日志：

```text
/root/DeepGEMM-k0-latency-clean/results/ab_new_perk_30tests_4gpu_h200_20260703_110115.log
/root/DeepGEMM-k0-latency-clean/results/ab_old_fullmask_30tests_4gpu_h200_20260703_110232.log
/root/DeepGEMM-k0-latency-clean/results/ab_old_fullmask_t1_100tests_4gpu_h200_20260703_110321.log
/root/DeepGEMM-k0-latency-clean/results/ab_new_perk_t1_100tests_4gpu_h200_20260703_110359.log
```

#### 结论

- 端到端 kernel latency 没有看到稳定、可确认的提升。
- tokens=8/32/1024 下 new 与 old 差异约在 0.5% 内，基本属于噪声。
- tokens=1 的单次 sweep 波动较大；用 100-tests 单点复测后 new 仅比 old 快
  `0.8 us`，约 `0.6%`，不足以说明有实质端到端收益。
- 因此当前更准确的说法是：per-K readiness 明确降低了 L2 K0 局部等待，但端到端
  kernel 性能在该 4 卡 H200 shape 下没有显著提升。

### 2026-07-06：SM90 MegaMoE HBM timeline trace 第一版

目标：做一个轻量、可直接落地的 kernel 内 timeline 机制，用 HBM event buffer
记录关键生产/消费点，替代反复改 cycle counter 的临时插桩。

实现：

- Python helper：`deep_gemm.make_sm90_mega_moe_timeline_buffer(num_events, sample_stride=1)`
  分配 `(num_events + 1, 12)` 的 CUDA `int64` buffer。第 0 行是 header：
  word0 是 device 侧 atomic counter，word1 是 K-loop tile 级确定性采样 stride；
  后续每行是一条事件。
- API：`deep_gemm.fp8_mega_moe(..., timeline_buffer=None)` 和
  `deep_gemm.fp8_mega_moe_cooperative(..., timeline_buffer=None)` 末尾新增可选参数。
  不传 buffer 时走正式路径；传 buffer 时 JIT 生成 `kEnableTimeline=true` 的
  trace specialization。
- 默认只记录 `SM0`，避免 event 量过大；可用
  `DG_SM90_MEGAMOE_TIMELINE_FILTER_SM=-1` 记录所有 SM，或设成具体 SM id。
- 当前 `sample_stride` 语义：全局生命周期和每个 M/N block 外层 scope 总是保留；
  K-loop 内部流水事件仅在 `k_block_idx % sample_stride == 0` 时保留。这样
  Perfetto 上不会丢 block 生命周期，同时 K tile 细节不会全部铺满。
- 后处理脚本：`scripts/decode_sm90_megamoe_timeline.py`，支持输出 CSV、
  Chrome/Perfetto trace JSON 和 begin/end duration summary。

第一版事件点：

```text
l1_ready_wait_begin/end
l2_mask_wait_begin/end
a_load_tma_issue
b_load_tma_issue
a_full_barrier_wait_begin/end
l1_store_issue
l1_store_prev_wait_begin/end
l1_store_final_wait_begin/end
l2_mask_publish
```

典型用法：

```python
timeline = deep_gemm.make_sm90_mega_moe_timeline_buffer(1 << 20, sample_stride=8)
deep_gemm.fp8_mega_moe(
    y, l1_weights, l2_weights, sym_buffer,
    cumulative_local_expert_recv_stats=cum_stats,
    timeline_buffer=timeline,
)
torch.cuda.synchronize()
torch.save(timeline.cpu(), "sm90_megamoe_timeline.pt")
```

后处理：

```bash
python scripts/decode_sm90_megamoe_timeline.py \
  sm90_megamoe_timeline.pt \
  --csv sm90_megamoe_timeline.csv \
  --chrome-json sm90_megamoe_timeline.json \
  --summary-json sm90_megamoe_timeline.summary.json
```

注意：

- timestamp 来自 `%globaltimer`，脚本默认按 Hopper 上常见的 `1000 ticks/us`
  转换。
- `a_full_barrier_wait` 是 math WG 对 full barrier 的等待，不单独声称为 A-only；
  需要结合同一 tile 的 `a_load_tma_issue`、`l2_mask_wait` 和 B-loader后续事件做归因。
- 第一版没有单独记录 SFA TMA issue；如果下一步要精确区分 A/SFA/B 贡献，应补
  SFA issue event。

#### 远端 smoke 验证

机器：`ssh root@REDACTED-H200-HOST`，4 张 H200。

为了不污染远端已有的 `/root/DeepGEMM` 脏工作区，本次同步到独立目录：

```bash
/root/DeepGEMM-timeline-dev
```

关键步骤：

```bash
cd /root/DeepGEMM-timeline-dev
source /root/dg-venv/bin/activate
DG_FORCE_BUILD=1 pip install -e . --no-build-isolation
```

需要重新 build 的原因：`csrc/jit_kernels/impls/sm90_fp8_mega_moe_cooperative.hpp`
属于 `_C` 扩展的一部分；只同步 Python/header 不够，否则 JIT wrapper 仍来自旧
`.so`。

单卡 smoke：

```bash
CUDA_VISIBLE_DEVICES=0 \
EP_DISABLE_GIN=1 FLASHINFER_DISABLE_VERSION_CHECK=1 \
DG_JIT_CACHE_DIR=/root/dg_jit_cache_timeline_dev_smoke \
python scripts/run_sm90_megamoe_timeline_smoke.py \
  --tokens 1 --hidden 4096 --intermediate-hidden 2048 \
  --topk 1 --experts 1 \
  --output /root/DeepGEMM-timeline-dev/sm90_megamoe_timeline_smoke.pt
```

结果：

```text
no_timeline_ok elapsed=3.332s y_absmax=58.000000
timeline_ok    elapsed=2.437s events=198 diff=0.000000
```

解码：

```text
decoded 198 events (raw_count=198, capacity=262144, truncated=False)
a_full_barrier_wait  count=64  avg=0.504 us  p99=3.552 us
l1_ready_wait        count=1   avg=6.048 us
l1_store_final_wait  count=1   avg=0.288 us
```

4 卡 smoke：

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 \
EP_DISABLE_GIN=1 FLASHINFER_DISABLE_VERSION_CHECK=1 \
DG_JIT_CACHE_DIR=/root/dg_jit_cache_timeline_dev_smoke_4gpu \
torchrun --standalone --nproc-per-node=4 \
  scripts/run_sm90_megamoe_timeline_smoke.py \
  --tokens 1 --hidden 4096 --intermediate-hidden 2048 \
  --topk 1 --experts 4 \
  --output /root/DeepGEMM-timeline-dev/sm90_megamoe_timeline_smoke_4gpu.pt
```

结果：

```text
rank=0 world=4
no_timeline_ok elapsed=2.365s y_absmax=58.000000
timeline_ok    elapsed=2.488s events=198 diff=0.000000
```

解码：

```text
decoded 198 events (raw_count=198, capacity=262144, truncated=False)
a_full_barrier_wait  count=64  avg=5.220 us  p99=154.432 us
l1_ready_wait        count=1   avg=265.024 us
l1_store_final_wait  count=1   avg=0.256 us
```

默认 `DG_SM90_MEGAMOE_TIMELINE_FILTER_SM=0` 在该小 shape 下只抓到 L1 block。
用 `SM16` 抓 L2 block 验证 `l2_mask_wait`：

```bash
DG_SM90_MEGAMOE_TIMELINE_FILTER_SM=16 \
CUDA_VISIBLE_DEVICES=0 \
EP_DISABLE_GIN=1 FLASHINFER_DISABLE_VERSION_CHECK=1 \
DG_JIT_CACHE_DIR=/root/dg_jit_cache_timeline_dev_smoke \
python scripts/run_sm90_megamoe_timeline_smoke.py \
  --tokens 1 --hidden 4096 --intermediate-hidden 2048 \
  --topk 1 --experts 1 \
  --output /root/DeepGEMM-timeline-dev/sm90_megamoe_timeline_smoke_sm16.pt
```

结果：

```text
timeline_ok elapsed=0.011s events=128 diff=0.000000
decoded 128 events (raw_count=128, capacity=262144, truncated=False)
a_full_barrier_wait  count=32  avg=2.636 us  p99=32.736 us
l2_mask_wait         count=16  avg=2.678 us  p99=35.456 us
```

### 2026-07-06：timeline scope v2，覆盖 kernel 生命周期

目的：上一版 timeline 主要是关键等待点和 TMA issue 点，Perfetto 上会出现大段空白。
这版补 begin/end scope，让每条 role lane 更接近完整 kernel 生命周期：

- Dispatch warp：`dispatch_setup` / `dispatch_pull` / `dispatch_cleanup`。
- A-loader：`a_loader_block`，内部嵌套 `l1_ready_wait` / `l2_mask_wait`、
  `a_loader_empty_wait`、`a_load_tma_issue`。
- B-loader：`b_loader_block`，内部嵌套 `b_loader_empty_wait`、`b_load_tma_issue`。
- Math WG：`math_block`，K-loop 内拆 `a_full_barrier_wait`、`math_mma`、
  `math_accum`。
- Epilogue：按 block phase 拆 `l1_epilogue` / `l2_epilogue`，并保留
  `l1_store_issue`、`l1_store_prev_wait`、`l1_store_final_wait`、`l2_mask_publish`。
- Combine：`combine` 粗 scope 覆盖 combine 前 NVLink barrier 到写回 `y`。

实现位置：

```text
deep_gemm/include/deep_gemm/impls/sm90_fp8_mega_moe_cooperative.cuh
scripts/decode_sm90_megamoe_timeline.py
csrc/jit_kernels/impls/sm90_fp8_mega_moe_cooperative.hpp  # cooperative_v33_scope_timeline
```

本地校验：

```bash
git diff --check
python3 -m py_compile scripts/decode_sm90_megamoe_timeline.py \
  scripts/run_sm90_megamoe_timeline_smoke.py
python3 scripts/decode_sm90_megamoe_timeline.py \
  profile_results/kt/sm90_megamoe_timeline/sm90_megamoe_timeline_smoke.pt \
  --summary-json /tmp/sm90_megamoe_timeline_old.summary.json
```

远端机器：`root@REDACTED-H200-HOST`，测试目录：

```text
/root/DeepGEMM-timeline-dev
/root/dg-venv/bin/python
```

同步代码：

```bash
rsync -avR -e 'ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null' \
  deep_gemm/include/deep_gemm/impls/sm90_fp8_mega_moe_cooperative.cuh \
  csrc/jit_kernels/impls/sm90_fp8_mega_moe_cooperative.hpp \
  scripts/decode_sm90_megamoe_timeline.py \
  root@REDACTED-H200-HOST:/root/DeepGEMM-timeline-dev/
```

重编：

```bash
cd /root/DeepGEMM-timeline-dev
DG_FORCE_BUILD=1 /root/dg-venv/bin/python -m pip install -e . --no-build-isolation
```

单卡 SM0 smoke：

```bash
cd /root/DeepGEMM-timeline-dev
rm -rf /root/dg_jit_cache_timeline_v33_smoke
CUDA_VISIBLE_DEVICES=0 \
DG_JIT_CACHE_DIR=/root/dg_jit_cache_timeline_v33_smoke \
/root/dg-venv/bin/python scripts/run_sm90_megamoe_timeline_smoke.py \
  --output /root/DeepGEMM-timeline-dev/sm90_megamoe_scope_timeline_smoke.pt \
  --timeline-events 1048576

/root/dg-venv/bin/python scripts/decode_sm90_megamoe_timeline.py \
  /root/DeepGEMM-timeline-dev/sm90_megamoe_scope_timeline_smoke.pt \
  --csv /root/DeepGEMM-timeline-dev/sm90_megamoe_scope_timeline_smoke.csv \
  --chrome-json /root/DeepGEMM-timeline-dev/sm90_megamoe_scope_timeline_smoke.json \
  --summary-json /root/DeepGEMM-timeline-dev/sm90_megamoe_scope_timeline_smoke.summary.json
```

结果：

```text
no_timeline_ok elapsed=2.317s y_absmax=58.000000
timeline_ok    elapsed=2.574s events=610 diff=0.000000
decoded 610 events (raw_count=610, capacity=1048576, truncated=False)
```

关键 scope：

```text
dispatch_setup      count=2   avg=2.432 us
dispatch_pull       count=2   avg=6.848 us
dispatch_cleanup    count=2   avg=124.080 us
a_loader_block      count=1   avg=93.792 us
b_loader_block      count=1   avg=94.208 us
math_block          count=2   avg=105.712 us
math_mma            count=64  avg=0.658 us
math_accum          count=64  avg=0.554 us
l1_epilogue         count=2   avg=7.200 us
combine             count=2   avg=21.024 us
```

单卡 SM16 smoke（抓 L2 block）：

```bash
cd /root/DeepGEMM-timeline-dev
CUDA_VISIBLE_DEVICES=0 \
DG_SM90_MEGAMOE_TIMELINE_FILTER_SM=16 \
DG_JIT_CACHE_DIR=/root/dg_jit_cache_timeline_v33_smoke \
/root/dg-venv/bin/python scripts/run_sm90_megamoe_timeline_smoke.py \
  --output /root/DeepGEMM-timeline-dev/sm90_megamoe_scope_timeline_sm16.pt \
  --timeline-events 1048576

/root/dg-venv/bin/python scripts/decode_sm90_megamoe_timeline.py \
  /root/DeepGEMM-timeline-dev/sm90_megamoe_scope_timeline_sm16.pt \
  --csv /root/DeepGEMM-timeline-dev/sm90_megamoe_scope_timeline_sm16.csv \
  --chrome-json /root/DeepGEMM-timeline-dev/sm90_megamoe_scope_timeline_sm16.json \
  --summary-json /root/DeepGEMM-timeline-dev/sm90_megamoe_scope_timeline_sm16.summary.json
```

结果：

```text
timeline_ok elapsed=0.011s events=348 diff=0.000000
decoded 348 events (raw_count=348, capacity=1048576, truncated=False)
l2_mask_wait  count=16  avg=2.950 us  p99=38.560 us
l2_epilogue   count=2   avg=0.976 us
math_mma      count=32  avg=0.617 us
math_accum    count=32  avg=0.464 us
```

本地回传文件：

```text
profile_results/kt/sm90_megamoe_timeline/sm90_megamoe_scope_timeline_smoke.pt
profile_results/kt/sm90_megamoe_timeline/sm90_megamoe_scope_timeline_smoke.csv
profile_results/kt/sm90_megamoe_timeline/sm90_megamoe_scope_timeline_smoke.json
profile_results/kt/sm90_megamoe_timeline/sm90_megamoe_scope_timeline_smoke.summary.json
profile_results/kt/sm90_megamoe_timeline/sm90_megamoe_scope_timeline_sm16.pt
profile_results/kt/sm90_megamoe_timeline/sm90_megamoe_scope_timeline_sm16.csv
profile_results/kt/sm90_megamoe_timeline/sm90_megamoe_scope_timeline_sm16.json
profile_results/kt/sm90_megamoe_timeline/sm90_megamoe_scope_timeline_sm16.summary.json
```

### 2026-07-06：4 卡 GLM5.1 shape timeline sweep

目的：用 scope timeline v2 跑真实一点的 4 卡形状，观察 token=512/1024/4096
下各 WG role 的生命周期覆盖。

测试配置：

```text
机器: root@REDACTED-H200-HOST
目录: /root/DeepGEMM-timeline-dev
venv: /root/dg-venv/bin/python
ranks=4
hidden=4096
intermediate_hidden=2048
experts=256
topk=6
tokens=512 1024 4096
activation=swiglu
activation_clamp=10.0
fast_math=True
timeline_filter_sm=0
```

环境：

```bash
export CUDA_VISIBLE_DEVICES=0,1,2,3
export TORCH_SYMM_MEM_DISABLE_MULTICAST=1
export NVSHMEM_IBGDA_ENABLE=0
export NVSHMEM_DISABLE_IBGDA=1
export EP_DISABLE_GIN=1
export DG_SM90_MOE_KERNEL=cooperative
export DG_SM90_MEGAMOE_TIMELINE_FILTER_SM=0
export DG_JIT_CACHE_DIR=/root/dg_jit_cache_timeline_v33_glm51_4gpu
```

新增脚本：

```text
scripts/run_sm90_megamoe_timeline_sweep.py
```

脚本保存每个 rank 的裁剪后 timeline buffer，避免把整个 capacity 写盘。

运行命令：

```bash
cd /root/DeepGEMM-timeline-dev
mkdir -p timeline_glm51_4gpu_20260706_warm
torchrun --standalone --nproc-per-node=4 \
  scripts/run_sm90_megamoe_timeline_sweep.py \
  --tokens 512 1024 4096 \
  --hidden 4096 \
  --intermediate-hidden 2048 \
  --experts 256 \
  --topk 6 \
  --timeline-events 1048576 \
  --output-dir /root/DeepGEMM-timeline-dev/timeline_glm51_4gpu_20260706_warm \
  --activation-clamp 10.0 \
  2>&1 | tee /root/DeepGEMM-timeline-dev/timeline_glm51_4gpu_20260706_warm/run.log
```

注意：第一轮 cold/JIT timeline trace 的 `dispatch_pull` 会被各 rank JIT 编译耗时不同
造成的 kernel 入口偏斜污染；正式使用同一个热 JIT cache 复跑后的 `_warm` 目录。

正确性和事件数：

```text
tokens=512:
  rank0 events=7686 diff=0
  rank1 events=7424 diff=0
  rank2 events=7424 diff=0
  rank3 events=7424 diff=0

tokens=1024:
  rank0..3 events=14832 diff=0

tokens=4096:
  rank0 events=46578 diff=0
  rank1 events=46648 diff=0
  rank2 events=46910 diff=0
  rank3 events=46980 diff=0
```

正式不带 timeline benchmark：

```bash
python tests/bench_mega_moe_sm90.py \
  --num-processes 4 \
  --batches 512 1024 4096 \
  --hidden 4096 \
  --intermediate-hidden 2048 \
  --num-experts 256 \
  --num-topk 6 \
  --activation-clamp 10.0 \
  --num-tests 30
```

结果：

```text
tokens= 512  recv= 3056  experts=64    493.2 us  311.9 TFLOPS  3367 GB/s
tokens=1024  recv= 6202  experts=64    808.6 us  386.1 TFLOPS  2118 GB/s
tokens=4096  recv=24347  experts=64   1997.3 us  613.6 TFLOPS  1006 GB/s
```

本地回传目录：

```text
profile_results/kt/sm90_megamoe_timeline/timeline_glm51_4gpu_20260706_warm/
```

该目录包含每个 token/rank 的 `.pt`、`.csv`、Perfetto `.json`、`.summary.json`，
以及 `run.log`、`bench.log`。

## 2026-07-06 Math WG 空白 timeline 细分

目的：Perfetto 中 Math WG 的 `a_full_barrier`、`math_mma`、`math_accum` 之间仍有约
40% 的未标注空白。补充更细的 Math WG scope，尽量覆盖每个 K iteration 的生命周期。

新增事件：

```text
math_setup
math_k_iter
math_pre_mma
math_mma_issue
math_sfa_load
math_mma_wait
math_post_mma
math_loop_advance
```

对应代码：

```text
deep_gemm/include/deep_gemm/impls/sm90_fp8_mega_moe_cooperative.cuh
scripts/decode_sm90_megamoe_timeline.py
csrc/jit_kernels/impls/sm90_fp8_mega_moe_cooperative.hpp
```

注意：这组事件是细粒度归因 trace，不用于端到端性能判断。每个 K iteration 多写多条
HBM event，`math_mma` 本身会被 profile 开销放大。端到端性能仍应看无 timeline
benchmark，粗粒度占比应优先看上一节 warm trace。

远端测试机器：

```text
ssh root@REDACTED-H200-HOST
repo: /root/DeepGEMM-timeline-dev
venv: /root/dg-venv
```

同步、编译：

```bash
rsync changed files to /root/DeepGEMM-timeline-dev
cd /root/DeepGEMM-timeline-dev
DG_FORCE_BUILD=1 /root/dg-venv/bin/python -m pip install -e . --no-build-isolation
```

4 卡 GLM5.1 shape warm trace：

```bash
cd /root/DeepGEMM-timeline-dev
mkdir -p timeline_glm51_4gpu_20260706_mathgap_warm
CUDA_VISIBLE_DEVICES=0,1,2,3 \
TORCH_SYMM_MEM_DISABLE_MULTICAST=1 \
NVSHMEM_IBGDA_ENABLE=0 \
NVSHMEM_DISABLE_IBGDA=1 \
EP_DISABLE_GIN=1 \
DG_SM90_MOE_KERNEL=cooperative \
DG_SM90_MEGAMOE_TIMELINE_FILTER_SM=0 \
DG_JIT_CACHE_DIR=/root/dg_jit_cache_timeline_v34_mathgap_glm51_4gpu \
/root/dg-venv/bin/torchrun --standalone --nproc-per-node=4 \
  scripts/run_sm90_megamoe_timeline_sweep.py \
  --tokens 512 1024 4096 \
  --hidden 4096 \
  --intermediate-hidden 2048 \
  --experts 256 \
  --topk 6 \
  --timeline-events 262144 \
  --output-dir /root/DeepGEMM-timeline-dev/timeline_glm51_4gpu_20260706_mathgap_warm \
  --activation-clamp 10.0
```

正确性和事件数：

```text
tokens=512:
  rank0 events=18950 diff=0
  rank1 events=18240 diff=0
  rank2 events=18240 diff=0
  rank3 events=18240 diff=0

tokens=1024:
  rank0..3 events=36464 diff=0

tokens=4096:
  rank0 events=114626 diff=0
  rank1 events=114700 diff=0
  rank2 events=115410 diff=0
  rank3 events=115484 diff=0
```

decode：

```bash
for f in timeline_glm51_4gpu_20260706_mathgap_warm/glm51_t*_rank*.pt; do
  base=${f%.pt}
  /root/dg-venv/bin/python scripts/decode_sm90_megamoe_timeline.py "$f" \
    --csv "${base}.csv" \
    --chrome-json "${base}.json" \
    --summary-json "${base}.summary.json"
done
```

所有 rank/token 的 `unmatched_begins=0`、`unmatched_ends=0`。

三组 token 的 rank 平均耗时：

```text
tokens=512:
  math_k_iter             7.266 us
  a_full_barrier_wait     0.394 us
  math_pre_mma            0.314 us
  math_mma                2.991 us
  math_mma_issue          0.481 us
  math_sfa_load           0.462 us
  math_mma_wait           0.429 us
  math_post_mma           0.431 us
  math_accum              0.481 us
  math_loop_advance       0.341 us

tokens=1024:
  math_k_iter             8.443 us
  a_full_barrier_wait     0.446 us
  math_pre_mma            0.380 us
  math_mma                3.416 us
  math_mma_issue          0.547 us
  math_sfa_load           0.522 us
  math_mma_wait           0.482 us
  math_post_mma           0.491 us
  math_accum              0.537 us
  math_loop_advance       0.408 us

tokens=4096:
  math_k_iter             7.395 us
  a_full_barrier_wait     0.387 us
  math_pre_mma            0.320 us
  math_mma                3.022 us
  math_mma_issue          0.489 us
  math_sfa_load           0.463 us
  math_mma_wait           0.433 us
  math_post_mma           0.438 us
  math_accum              0.494 us
  math_loop_advance       0.356 us
```

本地回传目录：

```text
profile_results/kt/sm90_megamoe_timeline/timeline_glm51_4gpu_20260706_mathgap_warm/
```

## 2026-07-06 SMEM ring timeline buffer

目的：保留现有 `DG_SM90_MEGAMOE_TIMELINE_FILTER_SM` 的 SM 级过滤，同时减少
每条 timeline event 直接写 HBM、做 global atomic 的开销。

实现：

```text
event -> per-warp SMEM ring -> batched HBM timeline buffer
```

- 每个 warp 有独立 SMEM ring segment，避免不同 role/warp 争抢同一个 SMEM 队列。
- 每个 warp ring 容量为 8 条 event；满 8 条时由该 warp 批量 flush 到 HBM。
- flush 时只做一次 global `atomicAdd` 来 reserve 连续 HBM slots，然后把 8 条以内
  fixed-width records 写入 HBM timeline buffer。
- role 分支结束时每个 warp 再 flush 一次，保证尾部不足 8 条的 events 不丢。
- SMEM ring 只在 `timeline_buffer != None` 的 JIT specialization 中启用；正式无
  timeline 路径不增加 SMEM。
- timeline specialization 额外预留 16KB dynamic SMEM；host 侧必要时减少
  `num_stages` 来保证总 SMEM 不超过 SM90 capacity。
- K-loop tile 级 `sample_stride` 逻辑发生在 `%globaltimer` 和 SMEM 写入前。

修改位置：

```text
deep_gemm/include/deep_gemm/impls/sm90_fp8_mega_moe_cooperative.cuh
csrc/jit_kernels/impls/sm90_fp8_mega_moe_cooperative.hpp
```

远端 smoke：

```bash
cd /root/DeepGEMM-timeline-dev
CUDA_VISIBLE_DEVICES=0 \
TORCH_SYMM_MEM_DISABLE_MULTICAST=1 \
NVSHMEM_IBGDA_ENABLE=0 \
NVSHMEM_DISABLE_IBGDA=1 \
EP_DISABLE_GIN=1 \
DG_SM90_MOE_KERNEL=cooperative \
DG_JIT_CACHE_DIR=/root/dg_jit_cache_timeline_v36_smem_ring \
/root/dg-venv/bin/python scripts/run_sm90_megamoe_timeline_smoke.py \
  --tokens 1 \
  --hidden 4096 \
  --intermediate-hidden 2048 \
  --topk 1 \
  --experts 1 \
  --timeline-events 4096 \
  --timeline-sample-stride 1 \
  --output timeline_smem_ring_smoke/smoke.pt
```

结果：

```text
rank=0 world=1
timeline_helper=True
no_timeline_ok elapsed=3.060s y_absmax=58.000000
timeline_ok elapsed=7.182s events=1510 diff=0.000000
saved=/root/DeepGEMM-timeline-dev/timeline_smem_ring_smoke/smoke.pt
```

decode：

```bash
/root/dg-venv/bin/python scripts/decode_sm90_megamoe_timeline.py \
  timeline_smem_ring_smoke/smoke.pt \
  --csv timeline_smem_ring_smoke/smoke.csv \
  --chrome-json timeline_smem_ring_smoke/smoke.json \
  --summary-json timeline_smem_ring_smoke/smoke.summary.json
```

结果：

```text
decoded 1510 events (raw_count=1510, capacity=4096, sample_stride=1, truncated=False)
unmatched_begins=0
unmatched_ends=0
```

另跑 `tokens=128, --timeline-sample-stride 2`，正确性和 decode metadata 正常：

```text
timeline_ok elapsed=0.012s events=1510 diff=0.000000
decoded 1510 events (raw_count=1510, capacity=8192, sample_stride=2, truncated=False)
unmatched_begins=0
unmatched_ends=0
```

## 2026-07-06 GLM5.1 4-GPU stride timeline sweep, v36 old semantics

目的：

- 用当时的 pool-block 级 `sample_stride=8` 验证大 shape trace 可读性和完整性。
- 保持单 SM 过滤：`DG_SM90_MEGAMOE_TIMELINE_FILTER_SM=0`。
- 保留 L1/L2 tile 从 loader、barrier、MMA、epilogue 到 combine/cleanup 的完整事件链。

注意：这轮 sweep 使用的是 v36 旧采样语义：`pool_block_idx % stride == 0` 时保留
整个 block 的所有 K-loop 事件。该语义已在 v37 修正为 K-loop tile 级采样，因此这轮
结果不应用来判断新 stride trace 的可读性。

shape：

```text
tokens = 512, 1024, 4096
hidden = 4096
intermediate_hidden = 2048
experts = 256
topk = 6
world_size = 4
timeline_events = 65536
timeline_sample_stride = 8
```

远端：

```text
ssh root@REDACTED-H200-HOST
repo = /root/DeepGEMM-timeline-dev
venv = /root/dg-venv
```

先同步本地代码并重建：

```bash
rsync -avR -e 'ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null' \
  docs/MEGAMOE_SM90_DEV.md \
  csrc/jit_kernels/impls/sm90_fp8_mega_moe_cooperative.hpp \
  deep_gemm/include/deep_gemm/impls/sm90_fp8_mega_moe_cooperative.cuh \
  deep_gemm/mega/__init__.py \
  scripts/decode_sm90_megamoe_timeline.py \
  scripts/run_sm90_megamoe_timeline_smoke.py \
  scripts/run_sm90_megamoe_timeline_sweep.py \
  root@REDACTED-H200-HOST:/root/DeepGEMM-timeline-dev/

ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null root@REDACTED-H200-HOST \
  'cd /root/DeepGEMM-timeline-dev && \
   DG_FORCE_BUILD=1 /root/dg-venv/bin/python -m pip install -e . --no-build-isolation'
```

正式 sweep 前先用同样参数跑一轮 cold/warmup，让 JIT cache 建好；正式结果使用同一个
`DG_JIT_CACHE_DIR` 的第二轮：

```bash
cd /root/DeepGEMM-timeline-dev
CUDA_VISIBLE_DEVICES=0,1,2,3 \
TORCH_SYMM_MEM_DISABLE_MULTICAST=1 \
NVSHMEM_IBGDA_ENABLE=0 \
NVSHMEM_DISABLE_IBGDA=1 \
EP_DISABLE_GIN=1 \
DG_SM90_MOE_KERNEL=cooperative \
DG_SM90_MEGAMOE_TIMELINE_FILTER_SM=0 \
DG_JIT_CACHE_DIR=/root/dg_jit_cache_timeline_v36_smem_ring_glm5_stride8_4gpu \
/root/dg-venv/bin/torchrun --standalone --nproc-per-node=4 \
  scripts/run_sm90_megamoe_timeline_sweep.py \
  --tokens 512 1024 4096 \
  --hidden 4096 \
  --intermediate-hidden 2048 \
  --experts 256 \
  --topk 6 \
  --timeline-events 65536 \
  --timeline-sample-stride 8 \
  --output-dir /root/DeepGEMM-timeline-dev/timeline_glm5_4gpu_smem_ring_stride8_20260706 \
  --activation-clamp 10.0 \
  2>&1 | tee /root/DeepGEMM-timeline-dev/timeline_glm5_4gpu_smem_ring_stride8_20260706/run.log
```

正式 sweep 结果：

```text
tokens  rank  no_timeline  timeline   events  diff
512     0     0.009348s    0.004578s  11258   0.000000
512     1     0.009347s    0.004574s   5992   0.000000
512     2     0.009246s    0.004578s   9128   0.000000
512     3     0.009247s    0.004590s   9128   0.000000
1024    0     0.001401s    0.006020s   5992   0.000000
1024    1     0.001403s    0.006020s   5992   0.000000
1024    2     0.001403s    0.006015s   5992   0.000000
1024    3     0.001401s    0.006017s   5992   0.000000
4096    0     0.002303s    0.018077s  38298   0.000000
4096    1     0.002301s    0.018092s  13684   0.000000
4096    2     0.002301s    0.018088s  20370   0.000000
4096    3     0.002301s    0.018081s  24142   0.000000
```

decode：

```bash
cd /root/DeepGEMM-timeline-dev
for f in timeline_glm5_4gpu_smem_ring_stride8_20260706/glm51_t*_rank*.pt; do
  base=${f%.pt}
  /root/dg-venv/bin/python scripts/decode_sm90_megamoe_timeline.py "$f" \
    --csv "${base}.csv" \
    --chrome-json "${base}.json" \
    --summary-json "${base}.summary.json"
done
```

decode 检查：

```text
12/12 summary files decoded
sample_stride = 8 for all files
truncated = False for all files
max raw_count = 38298
timeline_events = 65536 at collection time
saved .pt files are compacted before decode, so decoded capacity equals raw_count
```

本地回传目录：

```text
profile_results/kt/sm90_megamoe_timeline/timeline_glm5_4gpu_smem_ring_stride8_20260706/
```

## 2026-07-06 timeline sampling v37：改为 K-loop tile stride

问题：

- v36 的 `sample_stride` 在 `tl::emit()` 内按 `pool_block_idx % stride` gate。
- 这等价于在 `(m, n, k)` 外面套了一层 pool/M-block 采样：某个 block 一旦被采中，
  该 block 内所有 K-loop tile 事件都会被记录；未采中的 block 连外层 scope 也不显示。
- 这不符合 Perfetto 可读性目标：我们希望每个 M/N block 大 scope 都能看到，只有
  K-loop 内部流水细节按 tile stride 均匀抽样。

修正：

```text
global/block scope events: always keep
K-loop tile events: keep only when k_block_idx % sample_stride == 0
```

代码位置：

```text
deep_gemm/include/deep_gemm/impls/sm90_fp8_mega_moe_cooperative.cuh
```

新增 `tl::is_k_tile_scope(event)`，只对这些 K-loop 内部事件应用 stride gate：

```text
l2_mask_wait
a_load_tma_issue
b_load_tma_issue
a_full_barrier_wait
a_loader_empty_wait
b_loader_empty_wait
math_k_iter
math_pre_mma
math_mma
math_mma_issue
math_sfa_load
math_mma_wait
math_post_mma
math_accum
math_loop_advance
```

这些外层/控制面事件不再被 stride 过滤：

```text
dispatch_setup / dispatch_pull / dispatch_cleanup
a_loader_block / b_loader_block / math_block
l1_ready_wait
l1_store_issue / l1_store_prev_wait / l1_store_final_wait
l2_mask_publish
l1_epilogue / l2_epilogue
combine
math_setup
```

JIT cache key bump：

```text
cooperative_v37_k_tile_timeline_sampling
```

下一次验证需要用新的 JIT cache 重新跑 GLM5 sweep；v36 的
`timeline_glm5_4gpu_smem_ring_stride8_20260706` 结果属于旧 pool-block 采样语义。

## 2026-07-06 GLM5.1 4-GPU K-tile stride timeline sweep, v37

目的：

- 重新跑 GLM5.1 四卡 sweep，验证 v37 的 K-loop tile stride 采样语义。
- `sample_stride=8`：每个 M/N block 外层 scope 全量保留，K-loop 内部事件只保留
  `k_block_idx = 0, 8, 16, 24, ...`。

shape：

```text
tokens = 512, 1024, 4096
hidden = 4096
intermediate_hidden = 2048
experts = 256
topk = 6
world_size = 4
timeline_events = 262144
timeline_sample_stride = 8
```

正式命令：

```bash
cd /root/DeepGEMM-timeline-dev
CUDA_VISIBLE_DEVICES=0,1,2,3 \
TORCH_SYMM_MEM_DISABLE_MULTICAST=1 \
NVSHMEM_IBGDA_ENABLE=0 \
NVSHMEM_DISABLE_IBGDA=1 \
EP_DISABLE_GIN=1 \
DG_SM90_MOE_KERNEL=cooperative \
DG_SM90_MEGAMOE_TIMELINE_FILTER_SM=0 \
DG_JIT_CACHE_DIR=/root/dg_jit_cache_timeline_v37_k_tile_stride8_4gpu \
/root/dg-venv/bin/torchrun --standalone --nproc-per-node=4 \
  scripts/run_sm90_megamoe_timeline_sweep.py \
  --tokens 512 1024 4096 \
  --hidden 4096 \
  --intermediate-hidden 2048 \
  --experts 256 \
  --topk 6 \
  --timeline-events 262144 \
  --timeline-sample-stride 8 \
  --output-dir /root/DeepGEMM-timeline-dev/timeline_glm5_4gpu_k_tile_stride8_20260706 \
  --activation-clamp 10.0 \
  2>&1 | tee /root/DeepGEMM-timeline-dev/timeline_glm5_4gpu_k_tile_stride8_20260706/run.log
```

结果：

```text
tokens  rank  no_timeline  timeline   events  diff
512     0     0.008894s    0.003279s   2654   0.000000
512     1     0.008954s    0.003294s   2560   0.000000
512     2     0.008790s    0.003294s   2560   0.000000
512     3     0.008839s    0.003290s   2560   0.000000
1024    0     0.001443s    0.006027s   5104   0.000000
1024    1     0.001439s    0.006026s   5104   0.000000
1024    2     0.001443s    0.006026s   5104   0.000000
1024    3     0.001442s    0.006026s   5104   0.000000
4096    0     0.002281s    0.016262s  16010   0.000000
4096    1     0.002277s    0.016262s  16028   0.000000
4096    2     0.002282s    0.016257s  16122   0.000000
4096    3     0.002279s    0.016262s  16140   0.000000
```

decode 检查：

```text
12/12 summary files decoded
sample_stride = 8 for all files
truncated = False for all files
max raw_count = 16140
```

采样语义抽查：

```text
file = glm51_t4096_rank0.csv
K-loop tile event k_block values = [0, 8, 16, 24]
math_block_begin count = 200
unique math block scopes = 200
```

本地回传目录：

```text
profile_results/kt/sm90_megamoe_timeline/timeline_glm5_4gpu_k_tile_stride8_20260706/
```

## 2026-07-13 dispatch pull 双 SMEM staging 消融测试

目的：

- 验证 `272c94882deddf03d1dc6b75b9cae258b7279188` 中的 dispatch pull 双 SMEM staging 是否带来端到端 kernel latency 收益。
- 只比较 dispatch pull staging 这一项，避免 KT timeline、JIT cache、环境差异混入结论。

测试机器：

```text
ssh root@REDACTED-H200-HOST
GPU: 4 x NVIDIA H200
```

测试代码和结果目录：

```text
remote source root:
  /root/deepgemm_glm52_history/src/dispatch_pull_db_ablation_20260713_173927

remote result root:
  /root/deepgemm_glm52_history/results/dispatch_pull_db_ablation_20260713_173927

local result root:
  profile_results/benchmark/dispatch_pull_db_ablation_20260713_173927/
```

两个变体：

- `double_buffer`：当前 `codex/sm90-megamoe-clean-dev` 代码，dispatch pull 使用两个 SMEM staging buffer。
- `single_buffer`：从 `double_buffer` 拷贝后只回退 dispatch pull staging 相关代码。

消融 patch 检查过只影响两处：

```text
csrc/jit_kernels/heuristics/sm90_mega_moe.hpp
  kNumDispatchPullStages: 2 -> 1

deep_gemm/include/deep_gemm/impls/sm90_fp8_mega_moe_cooperative.cuh
  去掉 pending store 数组、pull_stage 轮转、延迟一拍 tma_store_wait<1>()；
  恢复为单 pull_buffer，每次 remote token TMA load 后立即 TMA store 到 HBM，
  然后 tma_store_wait<0>() 并发布 L1 readiness。
```

测试 shape：

```text
model: GLM5.2
world_size = 4
hidden = 6144
intermediate_hidden = 2048
experts = 256
topk = 8
tokens_per_rank = 64, 128, 256, 512, 1024, 2048, 4096, 8192
num_tests = 30
timeline_events = 0
```

运行环境：

```text
TORCH_SYMM_MEM_DISABLE_MULTICAST=1
NVSHMEM_IBGDA_ENABLE=0
NVSHMEM_DISABLE_IBGDA=1
EP_DISABLE_GIN=1
DG_SM90_MOE_KERNEL=cooperative
```

运行方式：

```bash
DG_USE_LOCAL_VERSION=0 DG_FORCE_BUILD=1 \
  /root/.local/bin/uv pip install --python /root/deepgemm_glm52_history/.venv/bin/python \
  -e . --no-build-isolation

CUDA_VISIBLE_DEVICES=0,1,2,3 \
DG_JIT_CACHE_DIR=<variant-specific-cache> \
/root/.local/bin/uv run --python /root/deepgemm_glm52_history/.venv/bin/python \
  torchrun --standalone --nproc-per-node=4 \
  scripts/run_sm90_megamoe_glm52_sweep.py \
  --tokens 64 128 256 512 1024 2048 4096 8192 \
  --num-gpus 4 \
  --num-tests 30 \
  --activation-clamp 10.0 \
  --fast-math 1 \
  --output-dir <variant-result-dir>
```

每个变体重复 3 次。下表中 `delta` 按
`(double_buffer - single_buffer) / single_buffer` 计算，正数表示双缓冲更慢。

| tokens/rank | single median us | double median us | median delta | single mean us | double mean us | mean delta |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 670.1 | 678.9 | +1.31% | 670.2 | 679.0 | +1.32% |
| 128 | 683.7 | 694.2 | +1.54% | 684.8 | 693.2 | +1.23% |
| 256 | 688.9 | 703.0 | +2.05% | 689.9 | 702.1 | +1.76% |
| 512 | 890.2 | 898.8 | +0.97% | 885.4 | 898.9 | +1.52% |
| 1024 | 1440.7 | 1456.7 | +1.11% | 1439.0 | 1458.9 | +1.38% |
| 2048 | 2321.1 | 2335.3 | +0.61% | 2327.8 | 2340.1 | +0.53% |
| 4096 | 4065.7 | 4059.2 | -0.16% | 4063.4 | 4042.0 | -0.53% |
| 8192 | 7433.0 | 7453.7 | +0.28% | 7440.8 | 7444.9 | +0.06% |

原始三次结果：

```text
tokens  single_buffer(us)             double_buffer(us)
64      669.4, 670.1, 671.0           677.4, 680.8, 678.9
128     682.5, 688.3, 683.7           694.2, 696.0, 689.5
256     688.5, 692.4, 688.9           698.4, 704.9, 703.0
512     872.4, 890.2, 893.7           900.9, 897.0, 898.8
1024    1432.0, 1444.4, 1440.7        1456.7, 1464.4, 1455.5
2048    2313.7, 2348.5, 2321.1        2335.3, 2334.4, 2350.7
4096    4047.7, 4076.9, 4065.7        4001.4, 4065.5, 4059.2
8192    7406.1, 7433.0, 7483.4        7414.9, 7466.2, 7453.7
```

结论：

- dispatch pull 双 SMEM staging 没有确认端到端性能收益。
- 小 token 到中等 token 下，双缓冲版本稳定慢约 `+0.6% ~ +2.0%`，其中 `64/128/256/512/1024` tokens/rank 的中位数全是回退。
- `4096` tokens/rank 下双缓冲略快，但只有 `-0.16%` median / `-0.53%` mean，量级接近测试波动；`8192` 基本持平。
- 因此当前不能把 dispatch pull 双 SMEM staging 作为已验证性能优化。若后续保留该改动，应把理由限定为调度/trace 设计探索；若只保留确定收益的生产变更，建议将该改动拆出或回退后重新做主线 benchmark。
