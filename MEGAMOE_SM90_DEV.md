# MEGAMOE SM90 开发日志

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
