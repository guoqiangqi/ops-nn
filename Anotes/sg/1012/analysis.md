# grouped_matmul_situ_quant 实现、tiling 与 A8W4/910 系列基线对比

> 2026-10-13 小 shape 性能定位、批处理修复实测以及预展开 INT8 快路径见
> [02_small_shape_performance_optimization.md](02_small_shape_performance_optimization.md)。本文中关于“预处理无额外
> 性能开销”和“空 expert 未支持”的早期判断已被新的 profile/代码修正；小 shape 结论以 02 文档为准。

日期：2026-10-12

## 结论先行

1. `grouped_matmul_situ_quant` 是 ascend950/arch35 专用的单算子、单次 mixed launch 实现，逻辑上分三段：AIV 做 INT4 legacy C0=64 KN-NZ 解包为 INT8 NZ workspace；AIC+AIV 用 Blaze `GemmUniversal` 做 INT8 grouped matmul、FixPipe per-channel 反量化和 per-token scale，输出 BF16；AIV 再做 Situ 激活和逐行动态 INT8 量化。
2. **kernel 的 GMM 计算体直接复用了生产 Blaze/S8S4 模板的装配方式；tiling 不是直接复用模板 tiling。** 当前 host tiling 是 `ops-nn` 自写的简化版固定策略，只把生产公式的关键结果写入自有 `GroupedMatmulSituQuantTilingData`。
3. 业务形状 `E=14, M∈{1024,21504,25600,516096,512000}, K=3584, N=6144` 下，当前 `M=1024` 按平均 expert M 选 `baseM=64`，其余大 M 选 256；`baseN=256, baseK=128, kAL1=kBL1=256, nBufferNum=2, quantGroupSize=K, quantMode=PERCHANNEL`。当 baseM=256 时，950 的 256 KB L0C 不足以做 256x256xint32 双缓冲，`dbL0C=1` 是确定的；M=1024/baseM=64 时生产容量公式可能选 2，当前代码为了保持已验证精度仍固定为 1，这是预展开后需要板上 A/B 的剩余调优项。
4. 相较 A3 两算子链，当前融合结构理论上应节省一次 launch，但没有消除中间 BF16 GM 写回/读回，也没有改善 K3 的逐行串行向量流水。现有记录的“约慢 100%”没有附带完整的 A3/910B/910C/950 同形状实测表，必须以板上 benchmark 补齐。当前最可信的待验证主因是 950 S8S4/Blaze GMM 的绝对效率与 A3 arch22 W4A8/MSD GMM 的平台差异，其次是融合版 stage-2 的实际耗时。

## 1. 目标算子端到端实现

### 1.1 API、注册和输出

入口链路：

```text
Torch extension / C++ example
	-> aclnnGroupedMatmulSituQuantGetWorkspaceSize
	-> l0op::GroupedMatmulSituQuant
	-> OpDef + InferShape/InferDataType
	-> GroupedMatmulSituQuantTilingFunc
	-> grouped_matmul_situ_quant (MIX_AIC_1_2)
```

输入契约：`x=(totalM,K)` INT8 ND；`weight=(E,K,N)` INT4 FRACTAL_NZ，物理载体为 `(E,ceil(N/64),ceil(K/16),16,8)` INT32；`deq_scale=(E,1,N)` UINT64，低 32 位为 FP32 scale、bit46 选择 950 FixPipe M1；`per_token_scale=(totalM,)` FP32；`group_list=(E,)` INT64。输出为 `y=(totalM,N/2)` INT8 和 `y_scale=(totalM,)` FP32。

`grouped_matmul_situ_quant_def.cpp` 只注册 `ascend950`，没有 910B/910C 配置。`InferShape` 同时允许逻辑 3D weight 和 5D NZ carrier，并要求 N 为偶数。Torch wrapper 把 INT32 5D carrier 建成 INT4 FRACTAL_NZ，是 zero-copy 物理载体重解释，不是运行时重新打包。

### 1.2 Stage-0：INT4 -> INT8 预处理

`gmsq_gmm_blaze.h` 调用 `gmsq_int4_weight_to_int8_preprocess.h`，把 INT4 legacy C0=64 KN-NZ weight 通过 AIV 解包/半字节转换，写成 expanded INT8 NZ workspace。原因是 arch35 的该业务路径不能直接使用 910B 的 MSD INT4 cube 路径；950 上选择先展开为 INT8，再走 S8S4/fixpipe 计算栈。

该阶段后执行 `SyncAll<false>()` 和 `pipe.Reset()`，保证 expanded weight 的 GM 写入完成。

### 1.3 Stage-1：Blaze grouped matmul + FixPipe + per-token scale

`gmsq_gmm_blaze.h` 直接装配：`LayoutA=NDExtLayoutPtn`、`LayoutB=NZLayoutPtn`、`BTypeTuple=tuple<int8_t,uint64_t>`、`MatmulWithScaleFixpipeQuant<...,KernelGroupedMmadWithScaleFixpipeQuant>`、`BlockMmad`、`BlockEpiloguePerTokenScale<bfloat16_t,half>`、`BlockSchedulerGmmSwatWithTailSplit` 和 `GemmUniversal`。

数值顺序：

$$
acc_{m,n}=\sum_k x_{m,k}w8_{e,k,n}
$$
$$
fix_{m,n}=\operatorname{half}(acc_{m,n}\times deqScale_{e,n})
$$
$$
gmmOut_{m,n}=\operatorname{bf16}(fix_{m,n}\times perTokenScale_m)
$$

输出是 workspace 中的 BF16 `gmmOut`，保留了两算子基线中的 BF16 舍入边界。接口不带 bias，也不做 row-sum 修正：`withOffset=false`、`offsetGmAddr=nullptr`、`xRowSumGmAddr=nullptr`。业务约定是 MSD/weightAssistMatrix 辅助项由上游离线折算。

### 1.4 Stage-2：Situ + 动态量化

`gmsq_dsq_kernel.h` 移植 vLLM `DequantSituQuantK3Kernel<bfloat16_t>` 的 BF16 dynamic 分支。每个 AIV 处理若干完整行：

```text
gate = beta * tanh(gate / beta) * sigmoid(gate)
up   = linearBeta * tanh(up / linearBeta), if linearBeta > 0
situ = gate * up
scale = max(abs(situ)) / 127; zero row -> 1
q = rint(situ / scale), then three-hop cast to int8
```

移植变化：只保留 BF16 输入，删除 INT32、expert routing、weightScale、activationScale、bias、groupIndex；arch35 两处 Tanh 改为 out-of-place；临时 UB 使用 4H FP32；删除重复 WholeReduceMax；只由 AIV 执行。Stage-1 后再做一次完整 `SyncAll()`，确保 `gmmOut` 可见。

## 2. tiling 是否直接使用模板 tiling

### 2.1 答案

**不是直接使用模板 tiling；是“模板 kernel + 自有 tiling data/策略”。**

目标算子有自己的 `GroupedMatmulSituQuantTilingData`，host 侧是函数式 `GroupedMatmulSituQuantTilingFunc`，自行解析 shape、校验 UB、计算 workspace、序列化 tiling；没有调用生产 `GroupedS8S4BasicApiTiling::DoLibApiTiling`，也没有完整的生产 tiling registry、resource validation、tuningConfig/expectedToken 搜索。kernel 再把自有 `gmm` 字段逐项写入 Blaze `Params.gmmParams`。

所以准确表述是：**计算模板直接复用，host tiling 只复刻了生产公式的一部分。**

### 2.1.1 人话解释：什么叫“简化版固定策略”

这里的“简化”不是说 kernel 简单，也不是说计算精度被简化，而是说 **host 侧没有运行完整的模板选型流程**。

可以把 tiling 理解成“在片上内存和核之间切蛋糕”：一个大矩阵不能一次放进 L1/L0/UB，需要决定每块切多大、每个阶段放几份、多少核参与。生产 tiling 通常会根据输入 M/N/K、每个 expert 的 token 数、L1/L0/UB 容量和平台核数，经过约束检查和多种候选策略选择，最后生成一组参数。

当前算子做的是更直接的规则：

```text
M <= 16                         -> baseM = 16
16 < M <= 64                    -> baseM = 64
M > 64 and ceil(M/E) <= 128     -> baseM = 64
otherwise                       -> baseM = 256

N <= 64       -> baseN = 64
N > 64        -> baseN = 256

baseK = 128, kAL1 = kBL1 = min(256, ceil_align(K, 128))
dbL0C = 1, nBufferNum = 2
```

因此“固定”指的是：对大量不同的 M/N，tile 只在少数几个预先验证过的值之间跳转，而不是针对每个 shape 自动搜索最优值；`dbL0C` 甚至直接固定为 1。当前业务 `N=6144` 得到 `baseN=256`；`M=1024,E=14` 得到 `baseM=64`，更大业务 M 得到 256。这仍不代表代码调用了生产 tiling。

### 2.1.2 什么是“生产公式”

“生产公式”指的是已经用于生产 S8S4/Blaze 算子的 host tiling 规则，不是一个数学公式，也不是测出来的比例。例如：

```text
baseM = ceil_align(min(M, 256), 16)
baseN = ceil_align(min(N, 256), 16)
baseK = 128
kL1   = min(256, ceil_align(K, 256))
dbL0C = (tile_bytes * 2 <= L0C_size) ? 2 : 1
```

生产实现还会做 L1/L0A/L0B/L0C/UB 资源校验，并可能结合 expected token/tuningConfig 选择策略。当前算子只把这些规则的主要结果手工写进自己的 tiling struct；它没有调用生产实现，因此生产实现后续改变时，当前算子不会自动跟随。

### 2.1.3 “kernel 的 GMM 计算体直接复用”具体体现在哪里

这句话指的是 **设备端 GMM 的模板类型和调度组件沿用了生产 Blaze 组件**，不是说整个算子文件复制过来，也不是说 host tiling 复用。

在 `op_kernel/arch35/gmsq_gmm_blaze.h` 中可以直接看到：

```cpp
using DispatchPolicy =
	Blaze::Gemm::MatmulWithScaleFixpipeQuant<
		0UL, false, Blaze::Gemm::KernelGroupedMmadWithScaleFixpipeQuant>;
using BlockMmad = Blaze::Gemm::Block::BlockMmad<...>;
using BlockEpilogue = Blaze::Epilogue::Block::BlockEpiloguePerTokenScale<bfloat16_t, half>;
using BlockScheduler = Blaze::Gemm::Block::BlockSchedulerGmmSwatWithTailSplit;
using TensorApiKernel = Blaze::Gemm::Kernel::GemmUniversal<...>;
```

并且头文件直接包含：

```cpp
#include "blaze/gemm/kernel/kernel_qgmm_mix_fixpipe_quant.h"
```

这几行决定了 GMM 使用什么 cube/fixpipe/epilogue/scheduler。目标算子只是把业务输入、expanded weight、workspace 地址和自有 tiling 字段填进 `Params`：

```cpp
params.mmadParams.bGmAddr = expandedWeight;
params.mmadParams.scaleBGmAddr = deqScale;
params.epilogueParams.perTokenScaleGmAddr = perTokenScale;
params.epilogueParams.outGmAddr = gmmOut;
params.gmmParams.baseM = mm.baseM;
params.gmmParams.baseN = mm.baseN;
```

所以可以用一句更直白的话概括：**“发动机用的是生产 Blaze 发动机，方向盘和装载方式是这个融合算子自己做的；切块参数不是从生产车辆的配置器自动生成，而是自己按几条规则填写。”**

这确实可能影响性能，但影响分两种：业务大 shape 的基础 tile 字段已经对齐，不能仅凭“自有 tiling”就断言一定慢；真正可能造成性能差异的是生产 tiling 还包含当前版本没有的资源校验、expected-token 调优、候选策略选择和尾块优化。需要用同一平台上的 `t_gmm` A/B 或硬件 profile 证明。

### 2.2 当前策略

GMM tiling：

```text
baseM = M<=16 ? 16 : M<=64 ? 64 : ceil(M/E)<=128 ? 64 : 256
baseN = N<=64 ? 64 : 256
baseK = 128
kAL1 = kBL1 = min(256, ceil_align(K,128))
quantGroupSize = K
quantMode = 0x2 (PERCHANNEL_MODE)
nBufferNum = 2
dbL0C = 1
```

`baseM/baseN` 的 snap 是一次精度修复：历史失败集中在 `{32,48}` 和 `baseN=128`，而当前业务形状落在已验证网格 `{64,256}x256`。workspace 为：

```text
[expandedWeight]
[tileWorkspace: aicNum * ceil(baseM*baseN*2,512)]
[gmmOut: ceil(totalM*N*2,512), BF16]
```

总 workspace 另加 16 MiB system area。DSQ 采用整行常驻 UB 模型，`usedCoreNum=min(totalM,aivNum)`，并要求 `aivNum=2*aicNum`。

### 2.3 和生产 S8S4 tiling 的关系

| 字段 | 目标业务形状 | 生产行为 | 判定 |
|---|---:|---:|---|
| `baseM` | M=1024 为 64，其余大 M 为 256 | `ceil_align(min(M,256),16)` | 1024 场景不同 |
| `baseN` | 256 | `ceil_align(min(N,256),16)` | 一致 |
| `baseK` | 128 | 128 | 一致 |
| `kAL1/kBL1` | 256 | `min(256, ceil_align(K,256))` 或等价配置 | 业务形状一致 |
| `quantGroupSize` | K | per-channel 的 K | 一致 |
| `quantMode` | 0x2 | PERCHANNEL_MODE | 一致 |
| `nBufferNum` | 2 | 生产 invoke 固定 2 | 一致 |
| `dbL0C` | 1 | `tileBytes*2 <= l0cSize ? 2 : 1` | 950 业务形状结果一致 |
| 资源校验 | 简化 | L1/L0A/L0B/L0C/UB 校验 | 目标较弱 |
| tuningConfig | 无 | 可按 expected token 优化 | 目标缺失 |

早期曾把 `dbL0C=1` 视为差异并估算 30%~60% 损失；根据 950 host UT 的 `L0C_SIZE=262144` 修正后，业务 256x256 tile 已占满 L0C，生产公式同样得到 1。小 shape 可能得到 2，但不能外推到业务大 shape。

### 2.4 当前实际支持范围和约束

它不是“只支持文档里列出的五个业务 M”，但也不是任意 shape 都能高效或稳定运行。代码层面的约束如下：

| 类别 | 当前约束 |
|---|---|
| SoC | OpDef 只注册 `ascend950`；不是 910B/910C 通用算子 |
| x shape | rank 2 `(M,K)`，或 rank 1 的 collapsed storage |
| weight shape | rank 3 `(E,K,N)`，或 rank 5 的 legacy NZ carrier |
| 维度 | `E>0、K>0、N>0、M>=0`，x 的 K 必须等于 weight 的 K，N 必须为偶数 |
| scale | `deq_scale.numel = E*N`，实际编码为 UINT64 FixPipe scale |
| per-token | `per_token_scale.numel = M` |
| routing | `group_list.numel = E`，`group_list_type` 只能是 0(offset) 或 1(length) |
| 属性 | `beta` 不能为 0；`linear_beta` 可为 0；`activate_left` 可切换 gate/up 半区 |
| mixed core | 必须满足 `aivNum = 2*aicNum`，否则 host tiling 直接失败 |
| DSQ UB | stage-2 按整行读取 N，不能像原始 vLLM tiling 那样自由按列切块 |
| 空 expert | group list 中包含 0 的场景属于已知未覆盖/未充分验证范围 |

当前代码对 `group_list` 的数值和是否总和等于 M 没有在 host tiling 中完整验证，实际可用性还依赖 Blaze scheduler 的 group-list 处理。rank-5 carrier 还会按物理 padded shape 推导 `K=ceil(K/16)*16、N=ceil(N/64)*64`；非对齐逻辑 shape 应通过 torch wrapper 的 `weight_dims` 保留真实 `(E,K,N)`，不能只依赖 carrier 推导。

#### UB 约束需要以代码为准

当前 host check 的 DSQ UB 估算是：

```text
input xQueue       = 2N bytes
dequantBuf         = 4N bytes
tmpBuf             = 8N bytes
output             = N/2 + 32 bytes
reserved           = 1024 + 32 bytes
total              = 14.5N + 1056 bytes
```

因此在 UT 中的 `UB_SIZE=245760` 下，源代码检查给出的理论上限约为 `N<=16876`；在 256 KiB UB 下约为 `N<=18006`，还要考虑对齐和运行时 buffer 开销。README 中曾写的 `N<=~34000` 是旧的粗略估算，与当前 `InitBuffer` 和 tiling check 不完全一致；按当前代码，业务 `N=6144` 没问题，但更宽 N 需要重新计算并上板验证。

这也说明“固定策略”确实可能影响性能和可支持范围：它没有为不同 N 选择分列 DSQ 方案，N 变宽后可能直接因为整行 UB 失败，而不是自动换一种 tile。

## 3. ops-transformer `gmm/grouped_matmul` A8W4 基线

### 3.1 910B/910C(A3) A8W4/MSD

A8W4/MSD 由 `GMM_ANTI_QUANT_A8W4_MSD` 选择，典型文件是 `grouped_matmul_antiquant_a8w4_msd_pre.h`、`grouped_matmul_antiquant_a8w4_msd.h`、`grouped_matmul_antiquant_a8w4_msd_new.h`、`grouped_matmul_tiling_key.h` 和 host tiling。它是 910B/910_93 的 arch22 MSD 路线：INT8 activation + INT4 weight，经过 MSD 拆位/辅助 bias 预处理，调用 arch22 `MatmulImpl` cube，再做 vector dequant/merge/per-token scale，输出 BF16/FP16。

MSD 辅助 bias 通常沿 K 规约折算 `8 * weight * scale`，这解释了 910B A8W4 API 对 bias/weightAssistMatrix 的约束；目标 950 算子把该辅助项视作上游离线结果，不在接口中显式传入。`grouped_matmul_tiling_key.h` 还列出 `MSD_API_DEQUANT`、`MSD_VECTOR_DEQUANT`、`PERCHANNEL_ANTIQUANT`、`PERGROUP_ANTIQUANT`、`AUTOTILING`，但这些是 910B/910_93 的分支选择，不是 950 INT8xINT4 cube 的直接实现。

### 3.2 为什么不能按同名 A8W4 直接等价

ops-transformer 的 950/arch35 A8W4 主要是 FP8 x FP4/MX 伪量化组合，不是本目标 INT8 x INT4 W4A8。目标算子因此使用 `Int4WeightToInt8Preprocess + Blaze fixpipe`。与 910B/910C A8W4 比较是跨架构流水线比较；与 950 `GroupedMatmulWeightNz`/S8S4 比较才是同一 Blaze 计算模板比较。

| 维度 | 910B/910C A8W4/MSD | 目标 950 |
|---|---|---|
| 硬件 | arch22，910B/910_93 | arch35，950 |
| GMM | MSD 拆位 + `MatmulImpl` | INT4 先展开 INT8 + Blaze FixPipe |
| scale | MSD/anti-quant 语义 | UINT64 FixPipe M1 |
| bias | MSD 辅助项可能必需 | 上游离线折算，接口删除 |
| 输出 | BF16/FP16 | 固定 BF16，供同 launch DSQ |
| tiling | registry、平台分支、资源校验、可能 tuningConfig | 自写固定网格，无完整搜索 |

## 4. vllm-ascend `dequant_situ_quant` 的变化

源算子注册 `ascend910b` 和 `ascend910_93`，支持 INT32/BF16 输入，以及静态/动态量化、bias、weightScale、activationScale、groupIndex 等通用契约；BF16 dynamic 分支 key 为 `DSQ_BF16_DYNAMIC=40000`。

目标移植保留 BF16 K3 数学序列和三跳 cast：`F32 --CAST_RINT--> I32 --CAST_ROUND(deqScale=1)--> F16 --CAST_TRUNC--> I8`，但做了以下裁剪：

| 项 | vllm-ascend DSQ | 目标 stage-2 |
|---|---|---|
| 输入 | 独立 BF16/INT32 算子输入 | workspace 中 Stage-1 BF16 gmmOut |
| dequant | 通用输入契约 | 删除，Stage-1 已 FixPipe 反量化 |
| bias/scale/group | 可选支持 | 删除 |
| launch | 独立 kernel | mixed launch AIV 阶段 |
| tiling | `baseRowLen/baseColLen`，按 UB 可分列 | 整行驻留 UB，直接用 N |
| tanh | 910B K3 原实现 | arch35 改 out-of-place |
| reduce | 原始 K3 逻辑 | 删除重复归约 |
| 平台 | 910B/910_93 | 950/arch35 |

这是计算逻辑复用加接口/内存模型裁剪，不是把 vLLM DSQ 原样嵌入。

## 5. 性能对比与归因

### 5.1 已有事实

`Anotes/lanqu/performance/1012/` 已记录：950 融合算子相对 A3 `npu_grouped_matmul(W4A8) + dequant_situ_quant` 两算子链慢约 100%；并提供 `bench_fused_vs_single_ops.py`，支持 `M=1024,21504,25600,516096,512000`，用 NPU event 输出 mean/min/median，同时检查精度。当前 workspace 没有对应 `perf_results.json` 实测表，因此“约 100%”是现象记录，不能补写成精确跨平台数字。

### 5.2 成本模型

```text
t_fused = t_int4_unpack + t_gmm_950 + t_barrier_0
				 + t_gmmOut_GM_write/read + t_situ_950 + t_barrier_1

t_A3_chain = t_gmm_A3_arch22_MSD + t_launch_gap
						+ t_gmmOut_GM_write/read + t_dsq_A3
```

融合只确定节省一次 kernel launch/调度切换，没有消除 BF16 `gmmOut` 的 GM 中转。INT4->INT8 预处理在目标和生产 GMM 路径都存在，不能单独认定为融合新增成本。

业务 `M=21504,K=3584,N=6144,E=14` 的流量量级：expanded weight 为 `14*3584*6144=308,281,344` INT8 bytes，约 294 MiB；BF16 gmmOut 为 `21504*6144*2=264,241,152` bytes，约 252 MiB；stage-2 还要再读这约 252 MiB。总时延由 GMM cube/FixPipe/GM 带宽和 DSQ 向量吞吐共同决定。

### 5.3 归因排序

1. **950 模板绝对效率相对 A3 arch22 MSD 的差异**：先比较 `t_gmm_950_template` 与 `t_gmm_A3`。A3 是多年优化的 W4A8/MSD 流水，950 路径有 INT4->INT8 展开和 FixPipe 约束。
2. **stage-2 实际吞吐**：目标 DSQ 整行常驻 UB、queue depth=1、行内多次 `PipeBarrier`，在融合关键路径上不能被另一个 kernel 的 launch 间隙隐藏。
3. **tiling 搜索能力缺失**：基础业务字段已对齐生产，但缺少 per-shape tuningConfig、完整资源验证和多策略选择。
4. **同步和 GM 中转**：可见但 A3 两算子链也有对应 kernel 边界和 GM 中转，预计不是 100% 劣化的唯一来源。
5. **dbL0C**：业务形状不是已证实差异；只有小 tile 可能得到不同选择。

### 5.3.1 为什么 M=1024 可能明显劣化，而 M=20K 看起来接近

可以先用一个更符合当前 kernel 的粗略模型理解：

```text
T(M) = T_fixed_weight_unpack + T_launch/barrier
	+ T_gmm(M) + T_gmmOut_GM(M) + T_dsq(M)
```

其中：

- `T_fixed_weight_unpack` 基本与 M 无关。每次调用都要把 E 个专家的整个 INT4 weight 解包成 INT8 workspace；业务 `E=14,K=3584,N=6144` 时，expanded weight 约 294 MiB；
- `T_launch/barrier` 也基本是固定成本，当前单 launch 内仍有两次全局同步；
- `T_gmm(M)`、BF16 `gmmOut` 写读和 `T_dsq(M)` 才随 token 数 M 增长。

因此 M=1024 时，真正参与矩阵乘的 token 较少，AIC/AIV 的大部分并行能力没有被充分摊开，但固定的整权重解包、workspace 初始化/写回、launch 和 barrier 已经发生。你看到约 2000+ us，并不意味着 1024 的矩阵乘本身比 20K 慢；更可能是固定成本占比很高。

到 M=20K 后，矩阵乘和行量化的工作量变大，固定成本被摊薄，同时 AIC/AIV 工作量更容易填满，整体时间可能只从约 2 ms 增长到约 4 ms。这种现象反而符合“固定预处理成本 + 大 M 计算成本”的模型。

如果 M=50K 的“50K us”确实是 50,000 us，而不是 5,000 us，那么它已经不是简单的固定成本效应：从 20K 的约 4,000 us 到 50K 的约 50,000 us，增长远超 M 的 2.5 倍。仅凭当前代码不能把这个异常归因到 tiling，优先检查：

1. 50K 是否使用了相同的 E/K/N、group_list 分布和 dtype/layout；
2. 是否把首次 aclnn workspace allocation、JIT、同步或 host-to-device 拷贝算进了时间；
3. 是否使用了 warmup 后的 NPU event，并报告 mean/min/median，而不是单次 wall-clock；
4. group list 是否出现极不均匀 expert，导致 SWAT scheduler 的尾块/负载不平衡；
5. 50K 时 workspace、GM 带宽或系统内存压力是否触发了不同的运行状态。

固定 tiling 可能影响这些结果，但目前更准确的判断是：**M=1024 的劣化首先像固定权重预处理和同步成本占比过高；M=20K 接近说明大矩阵阶段把设备填满；50K 若真是 50 ms，则还存在未确认的测量口径、负载分布或带宽/调度问题。** 必须把 stage-0、stage-1、stage-2 分段计时才能定论。

### 5.3.2 为什么注释掉 `SyncAll()` 和 stage-2 后，性能可能完全不变

这个现象不应直接解释成“stage-2 没有执行”，需要按下面顺序排查。当前代码和 benchmark 存在几个非常具体的原因。

#### 原因 A：实际运行的可能不是刚修改的 kernel（二进制缓存/旧 wheel）

这是第一优先级，因为当前 Python 测试脚本的加载逻辑是：

```text
1. 先 import cann_ops_nn.ops.matmul.grouped_matmul_situ_quant
2. import 成功就直接调用已安装 wheel
3. 只有 import 失败才 JIT 编译当前源码
```

也就是说，修改 `op_kernel/arch35/grouped_matmul_situ_quant.cpp` 后，如果没有重新执行 ops-nn 构建并安装包含新 kernel 的 wheel，或者系统优先找到旧的 custom-op package，运行时间和输出都不会改变。即使 C++ 文件已经保存，设备侧实际加载的仍可能是旧的 `.o/.so` 或旧的 kernel binary。

最可靠的确认方式不是看源码，而是做一次“破坏性 A/B”：

1. 完整重编 `bash build.sh -R matmul/grouped_matmul_situ_quant -cu ascend950`；
2. 重新安装生成的 wheel，或明确删除旧 wheel/import 路径；
3. 清理 torch extension JIT cache，避免同名扩展复用旧产物；
4. 运行时打印 `torch.ops` 实际加载位置，并保存构建时间、SoC、tiling 日志；
5. 暂时让 stage-2 写入一个明显的 sentinel，或故意改变 `beta` 默认值做功能验证。若注释 stage-2 后 y/yScale 仍然稳定正确，说明运行的不是这份源码，或者测试没有调用这个 kernel。

当前 `tests/st/test_grouped_matmul_situ_quant_precision.py` 和 `bench_fused_vs_single_ops.py` 都存在“wheel 优先、JIT fallback”的路径，因此旧 wheel 是实际风险，不是抽象可能性。

#### 原因 B：stage-0/stage-1 已经决定了总时间，stage-2 被隐藏在测量误差内

源码中的两个阶段并不是两个独立 launch：

```cpp
InvokeGmmSituQuantStage1(...);  // AIV 预处理 + AIC/AIV GMM
AscendC::SyncAll();
if ASCEND_IS_AIV {
	GmsqSituQuantKernel op(...);
	op.Process();
}
```

`KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2)` 说明这是一个 mixed kernel。Stage-2 只在 AIV 执行；AIC 在全局 barrier 后没有 Stage-2 工作。因此总时间近似是：

```text
T_total = max(T_AIC_stage1, T_AIV_stage0+stage1) + T_barrier + T_AIV_stage2
```

而不是简单的 `T_stage0 + T_stage1 + T_stage2`。如果 AIC 的 GMM 或 AIV 的全量权重解包已经是关键路径，删掉一小段 AIV work 不一定改变 kernel end-to-end 时间；尤其 NPU event 的测量通常只看整个 launch 的开始到结束，不会直接显示每个 core 的空闲和等待。

对当前业务 shape，Stage-0 每次都处理所有专家的权重，工作量基本和 M 无关；Stage-1 还要为 GMM 写出 `M*N` 的 BF16 中间结果。M=1024 时，`T_fixed_weight_unpack + launch/barrier` 占比很可能很高，stage-2 即使被删掉，也可能只少掉几百微秒，最终被 event 抖动、workspace 分配或同步误差覆盖。

#### 原因 C：只删 `SyncAll`/stage-2 不等于删掉了 stage-1 内部同步

`InvokeGmmSituQuantStage1` 内部本来就有：

```cpp
WeightPreprocess(...);
AscendC::SyncAll<false>();
pipe->Reset();
```

这个 barrier 是 INT4 解包完成到 GMM 开始之间的必要同步，不能因为外层 stage-2 被删除而消失。外层 `SyncAll()` 只负责 `gmmOut` 对 Stage-2 可见；它可能不是主要成本，真正昂贵的是前面已经完成的 expanded weight 写入、GMM 和 BF16 GM 输出。

#### 原因 D：删除 stage-2 后输出变成未定义，测试可能只在测时间而没有验证语义

如果只注释：

```cpp
AscendC::SyncAll();
if ASCEND_IS_AIV { ... }
```

那么 `y` 和 `yScale` 不再被当前 kernel 写入。若 benchmark 没有立即检查输出，仍然可以得到一个“看起来正常”的时间；但这不是等价实现，只是 stage-1-only 的时间。此时应把它称为“上界/归因实验”，不能称为完整算子性能。

### 5.3.3 如何做一个可信的 stage A/B

建议不要只注释代码后直接重复跑，而是做四个明确变体：

| 变体 | Stage-0 | Stage-1 | 外层 barrier | Stage-2 | 用途 |
|---|---|---|---|---|---|
| Full | 有 | 有 | 有 | 有 | 真实算子 |
| No-DSQ | 有 | 有 | 保留 | 无 | 测 stage-2 上界，仍保留同步结构 |
| No-DSQ-No-Barrier | 有 | 有 | 无 | 无 | 只用于粗略判断 barrier，不能用于正确性 |
| Stage-2-only mock | 无意义 | 写入预置 gmmOut | 有 | 有 | 单独测 DSQ，需要独立输入/launch 更可靠 |

每个变体必须：

1. 使用不同的 build/output 目录或不同 op 名，避免旧 binary 复用；
2. 运行至少 warmup 10 次、active 50 次；
3. 同时记录 min/median/mean，而不是单次 wall-clock；
4. 检查 No-DSQ 变体的 y/yScale 是否明确变为 sentinel/未写状态；
5. 用 profiler 或 kernel timeline 拆出 preprocess、GMM、barrier、DSQ 的 duration。

最有判别力的结果是：

```text
Full - No-DSQ       ≈ Stage-2 实际贡献
No-DSQ - No-Barrier ≈ 外层 SyncAll 贡献
Full / template-GMM ≈ 融合包装、预处理和 DSQ 的剩余贡献
```

如果 Full 和 No-DSQ 的差异接近 0，同时 No-DSQ 输出确实没有被写，则说明 stage-2 不在关键路径或被其他 core 的尾部等待隐藏；如果输出仍然正确，则优先判定为旧 binary/旧 wheel。

### 5.3.4 1024 性能劣化的解决方向

#### 方案 1：先解决每次调用都全量解包 weight

当前 workspace 的 `expandedWeight` 是本次 launch 内生成的临时数据，Stage-0 每次调用都把约 294 MiB 的 INT4 weight 解包成 INT8。对于 M=1024，这个固定成本与实际 GMM 工作量不匹配，是最值得优先验证的方向。

可行方案：

- 在模型加载/权重更新阶段预先生成 INT8 NZ weight，运行时直接传入 expanded weight；
- 增加 persistent weight cache，按 weight 指针、shape、scale/version 做失效管理；
- 将 preprocess 从 fused kernel 拆成一次性初始化 kernel，而不是每次 token batch 都运行；
- 若权重必须动态更新，至少用权重版本号避免重复展开。

这类改动对 M=1024 最有效，对 M=20K 的收益相对小，因为大 M 已经开始被 GMM 主计算支配。

#### 方案 2：确认并优化 low-M 的 GMM 调度

当前业务固定 `baseM=256`。当总 M=1024、E=14 且 group list 不均匀时，某些 expert 的实际 M 可能远小于 256；SWAT scheduler 需要处理大量 tail/空块，AIC 并行度和有效 tile 利用率可能下降。

应做的 A/B：

- 相同总 M，比较均匀 `group_list` 和真实不均匀 `group_list`；
- 比较 `baseM=64/128/256` 的板上时间和精度；
- 查看每个 expert 的 token 数，确认是否存在大量小 expert；
- 记录 GMM kernel 的 cube active、MTE、FixPipe 和 tail block 指标。

不能只因为 20K 变快就断言 256 tile 最优；20K 可能只是把低利用率问题摊薄了。

#### 方案 3：不要优先优化外层 `SyncAll`

外层 barrier 必须保留，因为 Stage-2 读取的是 Stage-1 写入的完整 `gmmOut`，并且 Stage-2 做整行 reduce。删除它会带来数据竞争，不能作为生产优化。除非改成分 tile/分行的 producer-consumer pipeline，否则只删 barrier 不会形成正确实现。

#### 方案 4：把 DSQ 变成独立可测、可流水的实现

当前 DSQ 是 AIV 上的整行串行处理，`xQueue_` 和 `outQueue_` 深度都是 1，行内还有多次 `PipeBarrier`。如果 No-DSQ A/B 证明它确实占有显著时间，再考虑：

- queue depth 1 -> 2，并补齐 MTE2/V、V/MTE3 事件；
- 对较宽 N 使用列分块，避免整行 UB 常驻；
- 用两个独立 kernel launch 让运行时调度更清楚，先测是否比 mixed resident 组织更快；
- 只有在 profile 证明向量阶段是瓶颈时才做这些改动。

### 5.3.5 对“直接使用组件是否必然劣化”的明确回答

**不是。直接使用组件不等于必然劣化；但组件有自己的适用区间，尤其可能对低 M 不友好。**

本算子直接使用 Blaze GMM 组件时，组件仍然要承担：

- 固定的 grouped scheduler/初始化成本；
- INT4->INT8 展开后的 GM 流量；
- GMM tile 生产、FixPipe 和 BF16 中间结果写回；
- 对低 token 数可能不够饱和的 cube 调度。

因此“组件本身有低 M 固定成本”是可能的；但当前还没有 `template GMM alone`、`No-DSQ`、`Full` 三组同平台数据，不能把 1024 的全部劣化归咎于 Blaze。最小证据链应是：

```text
t_full(1024)
t_no_dsq(1024)
t_template_gmm(1024)
t_preprocess_only(1024)
```

只有当 `t_template_gmm` 本身就接近 `t_full`，才能说 GMM 组件/平台路径是主因；如果 `t_full-t_no_dsq` 很大，则是 DSQ；如果四者都很小但端到端仍大，则是 workspace/launch/同步或旧 binary/计时口径问题。

### 5.4 推荐实测矩阵

| 平台 | GMM | DSQ | 目的 |
|---|---|---|---|
| 950 | `torch_npu.npu_grouped_matmul` 路由到 WeightNz/S8S4/Blaze | 目标 stage-2 或单独移植 DSQ | 分离模板 GMM、DSQ、融合成本 |
| A3 / 910_93 | ops-transformer arch22 A8W4/MSD | vllm-ascend DSQ | 现网两算子基线 |
| 910B | ops-transformer arch22 A8W4/MSD | vllm-ascend DSQ | 另一 910 平台对比 |
| 910C（若 runtime 名为 910_93） | 同上，先确认 SoC 名 | 同上 | 不要把产品名直接等同代码 SoC 名 |

在各平台使用相同 `E/K/N/group_list`、相同 warmup/iters：

```bash
python3 ops-nn/Anotes/lanqu/performance/1012/bench_fused_vs_single_ops.py \
	--shapes 1024,21504,25600 --warmup 10 --iters 50
```

不能拿 950 的 kernel 时间与 910B 的 DSQ 时间跨机器直接相减；必须分别得到每台机器的 GMM、DSQ、链路和融合时间。

## 6. 后续优先级

- P0：在 950 生成 `perf_results.json`；在 A3/910B/910C 保存 GMM、DSQ、两算子链结果，并固定 `M=1024/21504/25600`。
- P1：尝试 stage-2 queue depth 1->2，同时补齐 V/MTE 事件依赖和精度回归，不能只改 queue depth。
- P2：在现有 tiling ABI 下引入生产 S8S4 的 L1/L0A/L0B/L0C/UB 资源检查、expected token/tuningConfig 和按 shape/token 分布的选择。

最终判断：该算子不是“完全复制模板”，而是“复用模板 kernel 组件、重新组织 workspace/同步/DSQ，并自行实现 host tiling”。性能必须拆成 950 GMM、950 DSQ、同步/中转和 A3/910B/910C 对应单算子分别测量；没有 `perf_results.json` 前，只能严谨报告代码结构差异，不能给出精确跨平台百分比排名。
