# 02 段1 GMM（Blaze fixpipe-quant）实现过程

源模板：`ops/gmm/grouped_matmul/op_kernel/arch35/weight_quant_basic_block/gmm_s8s4_perchannel_tensor_api.h`
（`InvokeGmmS8S4TensorApi`，132 行）。
产出：`ops-nn/matmul/grouped_matmul_situ_quant/op_kernel/arch35/gmsq_gmm_blaze.h`
（`InvokeGmmSituQuantStage1<bfloat16_t>`）+ `gmsq_int4_weight_to_int8_preprocess.h`（整文件移植）。

## 1. 逐段改造记录（S8S4 → GMSQ）

### 1.1 include 与命名空间

| S8S4 | GMSQ | 说明 |
| --- | --- | --- |
| `#include "blaze/gemm/kernel/kernel_gmm_fixpipe_quant.h"` | `#include "blaze/gemm/kernel/kernel_qgmm_mix_fixpipe_quant.h"` | 旧头是 deprecated alias（保留至 2027Q2，会打 `#pragma message`），新算子直接用新名 |
| `#include "gmm_s8s4_rowsum_preprocess.h"` | 删除 | 对称量化无 offset 修正，rowSum 阶段整体不需要 |
| `#include "../grouped_matmul_tiling_data_apt.h"`、`"../../grouped_matmul_utils.h"` | 换成本算子 `grouped_matmul_situ_quant_tiling_data.h` | tiling 结构自持；`GetTensorAddr<T>()` 工具（TensorList 场景取首指针）对单 tensor 等价于直接 reinterpret，故直接 `reinterpret_cast<GM_ADDR>` |
| `namespace GROUPED_MATMUL::S8S4V5` | `namespace GMSQ` | 自包含命名空间 |

### 1.2 函数签名

```cpp
// S8S4（模板 YType/WFormat 双参，weight 格式运行期两态）
template <typename YType, CubeFormat WFormat>
InvokeGmmS8S4TensorApi(x, weight, scale, offset, groupList, perTokenScale, y, workspace, pipe, tiling)

// GMSQ（YType 保留模板参便于测试；WFormat 固化 NZ；裁掉 offset；y 换成 workspace 内 gmmOut）
template <typename YType>
InvokeGmmSituQuantStage1(x, weight, deqScale, perTokenScale, groupList,
                         userWorkspace, tilingData, pipe)   // 实例化 YType=bfloat16_t
```

决策：S8S4 的 `WFormat` 模板参数驱动 `LayoutB = NZ ? NZLayoutPtn : NDExtLayoutPtn` 与
`inputTransposedNz/inputNzC032` 两个开关的排列。业务只有 FRACTAL_NZ 一种，把 `LayoutB` 固化为
`AscendC::Te::NZLayoutPtn`，预处理两个开关固化为 false/false（legacy C0=64 分支）——
少一层编译期组合，出错面更小。`YType` 保留模板参（unittest 可换 half 对照）。

### 1.3 Blaze 类型组装（逐行对照，S8S4 :39-53 → GMSQ 同序）

```cpp
using LayoutB      = AscendC::Te::NZLayoutPtn;              // 固化（S8S4 是条件类型）
using LayoutA/C/Bias = AscendC::Te::NDExtLayoutPtn;         // 原样
using BTypeTuple   = AscendC::Std::tuple<int8_t, uint64_t>; // 原样：B 数据 + uint64 FixPipe scale
using DispatchPolicy = Blaze::Gemm::MatmulWithScaleFixpipeQuant<
    0UL, false, Blaze::Gemm::KernelGroupedMmadWithScaleFixpipeQuant>;   // 原样
using BlockMmad    = Blaze::Gemm::Block::BlockMmad<DispatchPolicy, int8_t, LayoutA,
                          BTypeTuple, LayoutB, half, LayoutC, int32_t, LayoutBias>;  // 原样
using BlockEpilogue = Blaze::Epilogue::Block::BlockEpiloguePerTokenScale<YType, half>; // YType=bf16
using BlockScheduler = Blaze::Gemm::Block::BlockSchedulerGmmSwatWithTailSplit;        // 原样
using TensorApiKernel = Blaze::Gemm::Kernel::GemmUniversal<
    ProblemShape, BlockMmad, BlockEpilogue, BlockScheduler>;                          // 原样
```

Blaze 侧唯一"新组合"是 `BlockEpiloguePerTokenScale<bfloat16_t, half>`（S8S4 生产里 per-channel
路径限 half 输出、per-group 无限制；Blaze 头 static_assert 允许 OutType∈{float,half,bfloat16_t}，
且 `kernel_qgmm_mix_fixpipe_quant.h` 只约束 `BlockEpilogue::FixpipeType==CType==half`）。
bf16 输出是为段2 K3 的 `Cast(bf16→fp32, CAST_NONE)` 输入契约服务。

### 1.4 预处理段（S8S4 :64-88 → GMSQ）

保留结构：`Int4WeightToInt8Preprocess<LayoutB>` 以 `Params + pipe` 调用 → `AscendC::SyncAll<false>()`
→ `pipe->Reset()`。改动：

- `weightParams.inputTransposedNz = false; inputNzC032 = false;`（S8S4 里由
  `WFormat/specialWeightFormat` 运行期值决定；业务固定 legacy C0=64）。
- `S8S4RowSumPreprocess` 段整体删除（对称量化 `enabled=false` 时它也只是白跑 InitBuffer）。
- 组件文件整文件拷贝（`gmsq_int4_weight_to_int8_preprocess.h`），仅改 namespace
  `GROUPED_MATMUL::INT4_PREPROCESS → GMSQ::INT4_PREPROCESS`。该文件依赖仅
  `kernel_operator.h` + `blaze/gemm/utils/{common_utils,layout_utils}.h`（IsTrans/IsWeightNz），
  自包含性已核对。

`SyncAll<false>` 的含义（为什么是它而不是 `SyncAll()`）：模板参 false 跳过 blockNum 一致性
检查路径，两者都是全核栅栏；S8S4 生产选择 `<false>`，照抄。

### 1.5 Params 装配（S8S4 :90-121 → GMSQ）

| 字段 | S8S4 值 | GMSQ 值 | 理由 |
| --- | --- | --- | --- |
| `mmadParams.aGmAddr` | `GetTensorAddr<int8_t>(0, x)` | `reinterpret_cast<GM_ADDR>(x)` | 单 tensor 等价 |
| `mmadParams.bGmAddr` | expandedWeight | 同 | |
| `mmadParams.cGmAddr` | tileWorkspace | 同 | AIC Fixpipe 落 per-core half 槽 |
| `mmadParams.scaleBGmAddr` | `GetTensorAddr<uint64_t>(0, scale)` | `reinterpret_cast<GM_ADDR>(deqScale)` | |
| `epilogueParams.workspaceGmAddr` | tileWorkspace | 同 | AIV 从同槽读 half |
| `epilogueParams.perTokenScaleGmAddr` | perTokenScale | 同 | 注意 S8S4 此字段**不**过 GetTensorAddr，直传 |
| `epilogueParams.offsetGmAddr` | hasOffset?offset:nullptr | **nullptr** | 对称量化 |
| `epilogueParams.xRowSumGmAddr` | rowSumWorkspace | **nullptr** | 无 rowSum |
| `epilogueParams.outGmAddr` | 用户 y | **gmmOut（workspace 内）** | 段2 的输入；本算子最终输出由段2 产生 |
| `epilogueParams.withOffset` | dequantMode&&hasOffset | **false** | |
| `gmmParams.quantGroupSize` | s8s4.quantGroupSize | **k（3584）** | KGroupCount=1，per-channel 退化为单 scale 向量 |
| `gmmParams.quantMode` | dequantMode==0?PERGROUP:PERCHANNEL | **PERCHANNEL(0x2)** | 见 01 §2.2 的语义修正 |
| `gmmParams.nBufferNum` | 2U 硬编码 | 2U | |
| `gmmParams.dbL0C` | tiling 算 | 1（tiling 写死） | 保守 |
| 其余（m/n/k/base*/kAL1/kBL1/groupListType） | tiling | tiling | 字段名逐一保留 |

### 1.6 workspace 三段 → 本算子四段

S8S4：`expandedWeight(offset 0) | tileWorkspace | rowSum(仅 asym)`。
GMSQ：`expandedWeight(0) | tileWorkspace | gmmOut`（rowSum 换成 gmmOut，见 04 号文档 tiling 计算式）。
业务量级：expanded 294MB + tile 4MB(32AIC×128KB) + gmmOut 252MB。

## 2. 数据流核对（业务 shape 代入）

```
x        (21504,3584) int8 ND ──A── BlockMmad(mmad) ──► int32 L0C ──Fixpipe(×deqScale[e,n])──► half
weight   (14,3584,6144) int4 NZ ─stage0─► expandedWeight (14,224,192,16,32) int8 NZ ──B──┘
deqScale (14,1,6144) uint64 ──scaleB──┘                        │ per-core tileWorkspace (256×256 half)
perTokenScale (21504,) float ──epilogue──► half→fp32→×pts→bf16 ──► gmmOut (21504,6144) bf16
groupList (14,) int64（length 型，均匀 1536）──scheduler──► SWAT 波前调度
```

- Blaze 的 groupList 语义在 `kernel_qgmm_mix_fixpipe_quant.h` 常量区定义：type0=offset / type1=length /
  type2=sparse（`GMM_GROUP_LIST_*`）。业务 group_list_type=1 直传。
- N=6144、baseN=256 → 24 个 N-tile；M=21504、baseM=256 → 84 个 M-tile × 14 组由 SWAT 尾分裂调度。
- Fixpipe 语义：`half(acc) × scaleF32` 在 Fixpipe 单元完成（uint64 解码：低 32 位 fp32、bit46 选 M1 模式），
  对应 R1 风险点（05 号文档）。

## 3. 验证要点（上板前）

1. 先在 ops-tensor 仓跑 UT `test_gmm_fixpipe_quant`（PerChannel NZ 用例，
   `bash build.sh --opkernel -u --ops=quant_grouped_matmul`）确认 Blaze 栈在本机环境可用；
2. examples 先跑小 shape（E=2,M=8,K=256,N=64）golden 对比（y 容差 ±1、yScale 相对 1e-2）；
3. 业务全量 shape 冒烟：workspace ~550MB，注意 device 内存余量；
4. 若 gmmOut 数值异常：优先查 deqScale 编码（R1），其次查 weight 载体 n1/k2 语义（examples 打包
   函数与业务 `(14,96,224,16,8)` 逐维对照：96=⌈6144/64⌉、224=⌈3584/16⌉）。
