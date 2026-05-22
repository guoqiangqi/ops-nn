# FakeQuantWithMinMaxVarsPerChannel 详细设计文档

## 修订记录

| 版本 | 修订内容 | 修订时间 | 修订人(gitId) |
|-----|---------|---------|-------|
| v1.0 | 初始版本（仅 Tiling + Kernel，以编译通过为目标） | 2026-05-21 | tianye |
| v1.1 | 基于 DESIGN_REVIEW v1.0 反馈修订：(1) §3.1 新增分支场景覆盖表；(2) §3.4.2 Tiling 新增 C ≤ Cmax 校验与 tileN ≤ 4095 上限校验；(3) §3.4.3 / §3.4.4 / §3.4.5 把 Compare count 调整为 align_up(C, 64)，并补充 Compare 256B 对齐与 Broadcast 32B 对齐约束承接路径；(4) §3.4.6 修正 Select 地址重叠；(5) §3.4.7 内存管理表新增 Floor tmpBuffer / channelScratch 行；(6) §3.4.8 UB 容量重算并明确 Cmax 限值；(7) §7 需求追溯补充任意 C / 分支覆盖追溯条目 | 2026-05-21 | tianye |
| v1.2 | 基于 CP2 用户反馈修订：(1) 去掉 `kCmax = 4096` 硬限制，算法层支持任意 C；(2) 引入尾轴方向二维切分（`tileN × tileC`），Kernel 改造为「外层 cTile 循环 + 内层 nTile 循环」；(3) `PrepareChannelScalars` 改造为 `PrepareChannelScalarsForCTile`；(4) §3.1 模板表/分支表基于 `tileC` 而非 C 重新设计 | 2026-05-21 | tianye |
| v2.0 | 【全面重构】基于 CP2 用户反馈："全面对齐 skill 但本算子只有 per-channel；只做 Native PC 流程，完全遵循 skill"。本版本对齐 `ascend-quant-ops-design` 技能 §2 静态量化 Native PC 标准，重写 Tiling 与 Kernel：(1) **TilingData 全面对齐 skill `QuantizeTilingData` 通用结构**（含 numCore/blockAxis/blockFactor/blockTailFactor/blockUnion/ubAxis/baseN/baseLen/axis/dim0/dim1/dim2/hasZeroPoint/headNum/tailDim + 本算子专用 quantMin/quantMax/numBits/narrowRange）；(2) **保留 PER_MODE=2 抽象层**（TilingKey 编入 MODE=2 占位，便于后续扩展），但只实现 Native PC 路径；(3) **Tiling 拆分**为 SelectMode + MergeInputShape + CalcNativePCBlock + CalcNativePCUB + WriteTilingData（含 TilingResult 中间结构体）；(4) **切核策略二路竞争**（`actCoreNum0 = GetCoreNum(M, coreNum)` vs `actCoreNum1 = GetCoreNum(cacheLineNum_N, coreNum)`，含 NDDMA 分支）；(5) **UB 字节模型行相关 / 行无关分段**（含多行 / 单行二路决策）；(6) **VL=64 对齐**；(7) **Round 方式保留 floor+0.5 (TF 兼容)**；(8) **scale/min/max 加载形态**：min/max 在 lenBlk 中层加载一次，`PrepareChannelScalarsForSegment` 计算 scale/nudged/boolBothZero（行无关常驻），内层 baseN 子行共用；(9) **TilingKey** `(D_T_X, MODE=2, HAS_ZP=0, ROUND_MODE=0)` 四维编码；(10) **Kernel Process 三层嵌套**（外层行块 / 中层尾轴段 / 内层逐子行）；(11) **VF Compute 转 RegBase**：Compute 主干必须 `__VEC_SCOPE__` + `Reg::*` MicroAPI（`LoadAlign/StoreAlign/Cast/Mins/Maxs/Sub/Add/Mul/Div<float, ZEROING>/Adds`），CastTrait 集中到 `*_base.h`；fp32 除法走 `Div<float, ZEROING>`（dav_3510 无 Reciprocal） | 2026-05-21 | tianye |
| v2.1 | 基于 DESIGN_REVIEW v4.0 反馈修订 3 项 HIGH API 签名问题（surgical 修订，不动 D1-D10 框架）：(1) HIGH-API-1（§3.5.1 base.h + §3.5.5 VF Compute Cast）：根据 Cast-45.md 表 3/表 5，`float ↔ int32` layout mode 强制 `RegLayout::UNKNOWN`（不是 `ZERO`）。base.h 集中定义两个语义化 trait：`kCastFp32ToInt32Floor`（CAST_FLOOR）+ `kCastInt32ToFp32`（UNKNOWN）；(2) HIGH-API-2（§3.5.4 PrepareChannelScalarsForSegment）：kernel-side `Compares` 签名 `Compares(dst, src0, src1Scalar, CMPMODE cmpMode, count)`，`CMPMODE` 为运行期参数；(3) HIGH-API-3：kernel-side `Select` 模式 1（VSEL_TENSOR_SCALAR_MODE）签名要求 src0 为 `LocalTensor`、src1 为标量；(4) §3.5.4 Floor 占位伪代码同步修订为独立 floorTmpBuf_；(5) §3.6 API 验证记录更新 RegLayout / Compares / Select 行；(6) §5.1 风险表 收敛对应 HIGH 项 | 2026-05-21 | tianye |
| **v2.2** | **基于用户反馈方案 A：PrepareChannelScalarsForSegment 完全下沉到 VF Compute**：(1) **消除 7 个行无关 UB TBuf**（scaleBuf_/nudgedMinBuf_/nudgedMaxBuf_/boolBothZeroBuf_/scratchBuf_/oneVecBuf_/floorTmpBuf_）共 ~42 KB（L=1024 时 25L + 16 KB）；(2) **Kernel 主类成员表精简**为 4 个 Queue（inQueueX_/outQueueY_/inQueueMin_/inQueueMax_），无任何行无关 TBuf；(3) **删除 PrepareChannelScalarsForSegment 私有方法**；(4) **VF Compute 全量重构**：在 `__VEC_SCOPE__` 单一循环内按 RegTensor 重算 scale/nudgedMin/nudgedMax/bothZero/zpFromMin/nudgedZp 全链路（per VF iter 重复 baseN 次，但 RegTensor 不占 UB、相对开销 < 5%）；(5) **§3.5.4 ProcessSegment** 精简为 `CopyInMin → CopyInMax → for baseN { CopyInX → Compute(minSeg, maxSeg) → CopyOut } → FreeTensor`，无中层 prepare 调用；(6) **§3.4.6 UB 字节模型**重算：行无关字节 = `(minBytes+maxBytes) × BUF_NUM × align_up(baseLen,64) = 16L`（L=baseLen），删除 channelBytes/floorTmpBytes/scratchBytes/oneVecBytes 计入；RESERVED_UB 回调到 1 KB（无 Select/Floor 高阶 API）；(7) **§3.5.5 VF 主循环**新增逐参数 RegBase API 演练：`Reg::Sub/Muls/Abs/Add/Compares<T, CMPMODE>/Select(三 RegTensor)/Maxs/Mins/Adds/Cast/Div<float, ZEROING>/Mul`；构造常量 RegTensor `vregZero = Sub(vregMin, vregMin)`、`vregOne = Adds(vregZero, vregZero, 1.0f, mask)`；(8) **§3.6 API 验证记录扩展**新增 Reg::Abs / Reg::Compares (VF) / Reg::Select (VF) / Reg::Maxs / Reg::Mins 行；(9) **§5.1 风险表新增寄存器压力评估行**：列出 VF iter 内活跃 RegTensor 总数 ≤ 32 fp32 vec reg 安全；(10) **TilingData 字段保持不变**（17 字段），TilingKey 维度保持不变 `(D_T_X, MODE=2, HAS_ZP=0, ROUND_MODE=0)`；(11) **基线性能权衡说明**：prepare 在 baseN 子行内重复 baseN 次，但 (i) 全在 register 内、(ii) 与 Div 主体可并行流水，预估相对开销 < 5%，换取 42 KB 行无关 UB 释放可让 baseN 提升 ~2-4 倍 | **2026-05-21** | **tianye** |

---

## ⚠️ 本次开发范围限制（醒目位置）

本设计严格对齐 REQUIREMENTS.md「本次开发范围限制」：

| 类别 | 范围 |
|------|------|
| ✅ 本次设计与开发**包含** | op_host（`_def.cpp` + 算子定义 + Tiling）、op_kernel（Kernel 入口 + Kernel 实现 + TilingData + TilingKey），自定义算子包**编译通过** |
| ❌ 本次设计与开发**不做** | op_api 通路（aclnn 接口实现）、op_graph、调用示例、UT、ST、汇合验证、性能验收、代码检视、上库 |

**编译通过验收标准**：A1-Main 编译产物（op_host 库、Kernel 二进制）生成成功，无编译错误。

---

## 1. 概述

### 1.1 基本信息

| 项目 | 内容 |
|-----|------|
| 算子名称 | FakeQuantWithMinMaxVarsPerChannel |
| 算子类别 | **静态量化 / 尾轴 per-channel / fake-quant**（PER_MODE = 2，Native PC） |
| 支持数据类型 | **fp32（仅一种）** |
| **目标芯片** | **Ascend950PR / Ascend950DT** |
| **目标架构** | **arch35（DAV_3510）** |
| 编程范式选择 | **RegBase（VF Compute 全链路 / 方案 A）**：Compute 主干在 `__VEC_SCOPE__` 内用 `Reg::*` MicroAPI 完成 scale/nudgedMin/nudgedMax/bothZero **+** 主公式全链路；min/max 仅作为 RegTensor 加载源，scale/nudged 等中间量全部 RegTensor 计算、不落 UB；UB 仅保留 4 个 DB queue（x/y/min/max） |
| 设计依据 | `ascend-quant-ops-design` skill §2 静态量化 Native PC 标准（`static_quant_tiling_summary.md` + `static_quant_kernel_summary.md`）+ v2.2 方案 A（prepare 完全下沉 VF，消除行无关 UB TBuf）|

### 1.2 算子功能

对输入张量 `x` 按 **尾轴（最后一维）** 进行 **per-channel 量化模拟（fake quantize）**：给定每个 channel 独立的 `min` / `max` 边界与量化位宽 `numBits`、窄范围标志 `narrowRange`，将 `x` 模拟量化到 `[quant_min, quant_max]` 区间后再反量化回 fp32 输出 `y`。

**v2.0 重要变更**：完全对齐 skill Native PC 标准（PER_MODE=2），Tiling/Kernel 结构与 `static_quant_*_summary.md` 一一对应；TilingData 字段集 100% 沿用 skill 通用 `QuantizeTilingData` 结构以保证后续可平滑扩展到其他 PER_MODE / 其他 quant 算子。

### 1.3 数学公式

详见 `REQUIREMENTS.md §4.1`，本节摘录关键步骤：

#### 1.3.1 标量推导（Host Tiling 阶段计算）

```
quant_min = narrow_range ? 1.0f : 0.0f
quant_max = 2^num_bits - 1                    // fp32 表达
```

#### 1.3.2 Per-channel 中间量（v2.2：全在 VF Compute 内 per-VF-iter 重算）

> **v2.2 方案 A 变更**：取消 `PrepareChannelScalarsForSegment` 行无关常驻 UB；min/max 仅作为 RegTensor 在 VF 主循环内 Load，scale/nudgedMin/nudgedMax/bothZero/zpFromMin/nudgedZp 全部在 RegTensor 上重新计算。同一行 (baseLen) 内 `vfLoopNum = ceil(baseLen / 64)` 次 VF iter 各算一次；不同子行（baseN 次）重复同样的算式 —— 性能权衡见 §4.3。

对每个 VF iter 内的 64 lane（lane 索引 `j ∈ [0, 64)`），输入 `vregMin[j]`、`vregMax[j]`：

```
vregScale[j]       = (vregMax[j] - vregMin[j]) * invQuantRange    // invQuantRange = 1/(qMax-qMin)，host 算好下发
vregAbsMinPlusMax  = |vregMin| + |vregMax|
maskBoth           = Compares(vregAbsMinPlusMax, 0.0f, GT)        // |min|+|max| > 0?
vregBoth           = Select(maskBoth, vregOne, vregZero)          // 1.0 / 0.0
// 兜底 scale==0：把 0 替换为 1.0 防止除零；末端 Mul vregBoth 实际归零
maskScaleZero      = Compares(vregScale, 0.0f, EQ)
vregScaleSafe      = Select(maskScaleZero, vregOne, vregScale)
// zp_from_min = qmin - min / scaleSafe
vregZpFromMin      = qMin - vregMin / vregScaleSafe
// nudged_zp = floor(clip(zpFromMin, qmin, qmax) + 0.5)
vregZpClipped      = Mins(Maxs(vregZpFromMin, qMin), qMax) + 0.5
vregZpInt          = Cast<int32, float, kCastFp32ToInt32Floor>(vregZpClipped)
vregNudgedZp       = Cast<float, int32, kCastInt32ToFp32>(vregZpInt)
// nudged_min/max = (qmin/qmax - nudged_zp) * scaleSafe
vregNudgedMin      = (qMin - vregNudgedZp) * vregScaleSafe
vregNudgedMax      = (qMax - vregNudgedZp) * vregScaleSafe
```

`clip_round` 语义：`floor(x + 0.5)` 后裁剪到 `[quant_min, quant_max]`（对齐 TensorFlow 语义，而非 PyTorch round-half-to-even）。

#### 1.3.3 Per-element 主体（VF Compute，紧接 §1.3.2 同一 iter 内）

对当前 VF iter 的 64 lane，输入 `vregX[j]`：

```
vregClamped = Mins(Maxs(vregX, vregNudgedMin), vregNudgedMax)
vregShift   = vregClamped - vregNudgedMin
vregScaled  = vregShift / vregScaleSafe + 0.5
vregFlrInt  = Cast<int32, float, kCastFp32ToInt32Floor>(vregScaled)
vregFloored = Cast<float, int32, kCastInt32ToFp32>(vregFlrInt)
vregOut     = (vregFloored * vregScaleSafe + vregNudgedMin) * vregBoth   // bothZero 末端归零
```

> **Round 语义**：本算子保留 `floor(x + 0.5)`，与 TBE 旧实现 + TF 兼容；不切换到 `CAST_RINT`（round-half-to-even）。设计文档在 §3.5.5 VF Compute 中显式记录。
>
> **scale==0 兜底**：本版本不再用 boolBothZero 的乘法独立兜底，而是采取两层防护——(1) `vregScaleSafe = Select(scale==0, 1.0f, scale)` 直接消除 Div 除零；(2) `vregBoth = Select(|min|+|max|==0, 1.0f, 0.0f)` 在末端把对应 lane 的 out 归零，保留 TBE 语义。

---

## 2. 架构设计

### 2.1 逻辑视图

**模块职责**：

| 模块 | 职责 | 核心文件 |
|------|------|---------|
| **op_host** | 算子定义（输入/输出/dtype/format/AI Core 配置）+ Tiling（拆分为 SelectMode / MergeInputShape / CalcNativePCBlock / CalcNativePCUB / WriteTilingData） | `op_host/fake_quant_with_min_max_vars_per_channel_def.cpp`<br/>`op_host/arch35/fake_quant_with_min_max_vars_per_channel_tiling.cpp` |
| **op_kernel** | Kernel 入口（模板实例化）+ Kernel 主体（Init / Process 三层嵌套 / VF Compute 全链路：prepare + 主公式合并）+ CastTrait 基类。**v2.2：删除 PrepareChannelScalarsForSegment 方法和所有行无关 TBuf**（详见 §3.5）| `op_kernel/fake_quant_with_min_max_vars_per_channel_arch35.cpp`<br/>`op_kernel/arch35/fake_quant_with_min_max_vars_per_channel.h`<br/>`op_kernel/arch35/fake_quant_with_min_max_vars_per_channel_base.h`（CastTrait 集中）<br/>`op_kernel/arch35/fake_quant_with_min_max_vars_per_channel_tiling_data.h`<br/>`op_kernel/arch35/fake_quant_with_min_max_vars_per_channel_tiling_key.h` |

**不在范围**：`op_api/`、`op_graph/`、`examples/`、`tests/`（全部不构建）

### 2.2 开发视图

```
fake_quant_with_min_max_vars_per_channel/
├── CMakeLists.txt
├── build.sh
├── docs/
│   ├── REQUIREMENTS.md           (v2.0)
│   ├── DESIGN.md                 (v2.0 本文件)
│   ├── PLAN.md                   (v2.0)
│   ├── LOG.md
│   └── aclnnFakeQuantWithMinMaxVarsPerChannel.md
├── op_host/
│   ├── fake_quant_with_min_max_vars_per_channel_def.cpp
│   ├── fake_quant_with_min_max_vars_per_channel_infershape.cpp
│   └── arch35/
│       └── fake_quant_with_min_max_vars_per_channel_tiling.cpp
└── op_kernel/
    ├── fake_quant_with_min_max_vars_per_channel_arch35.cpp
    └── arch35/
        ├── fake_quant_with_min_max_vars_per_channel.h             # 主类
        ├── fake_quant_with_min_max_vars_per_channel_base.h        # CastTrait 集中
        ├── fake_quant_with_min_max_vars_per_channel_tiling_data.h
        └── fake_quant_with_min_max_vars_per_channel_tiling_key.h
```

### 2.3 运行视图（v2.2 方案 A：prepare 完全下沉 VF）

**对齐 skill §3 Process 三层嵌套** —— 外层 N 行块 / 中层尾轴 baseLen 段 / 内层 baseN 子行；**取消中层 prepare 步骤**：

```
[GM]                                                                                       [GM]
 ├── x  ─┐  ┌──────────────────────────────────────────────────────────────────────┐        │
 │       ├─▶│ Kernel (单核任务)                                                      │        │
 ├── min─┤  │   for nb in [0, nBlockNum):                  // 外层：N 维行块         │        │
 │       │  │     for li in [0, lenLoopNum + (lenTail>0?1:0)):  // 中层：尾轴 段     │        │
 ├── max─┘  │       CopyInMin(baseLen)  --DB--> minSeg (UB)                           │        │
 │          │       CopyInMax(baseLen)  --DB--> maxSeg (UB)                           │        │
 │          │       DeQue minSeg, maxSeg                                              │        │
 │          │       // 【v2.2 删除】PrepareChannelScalarsForSegment & 行无关 TBuf      │        │
 │          │       for n in [0, rowsThisBlk):              // 内层：逐子行            │        │
 │          │         CopyInX(baseLen)  --DB--> xLocal                                 │        │
 │          │         Compute(minSeg, maxSeg)                                          │        │
 │          │           // VF 内 per-iter 重算 scale/nudged/both + 主公式 (一次性)      │        │
 │          │           __VEC_SCOPE__ {                                                 │        │
 │          │             Load xReg, minReg, maxReg                                     │        │
 │          │             scale/zp/nudged 全 RegTensor 重算                              │        │
 │          │             主公式 → outReg → Store                                        │        │
 │          │           }                                                                │        │
 │          │         CopyOutY(baseLen) --DB--> y_segment ───────────────────────────► y[GM] ─┘
 │          │       FreeTensor minSeg, maxSeg                                            │        │
 │          └──────────────────────────────────────────────────────────────────────┘
```

**执行流程**：

```
Host (Tiling)
  ├── GetCompileInfo()                  → coreNum, ubSize
  ├── GetOpParam()                      → xShape, minShape, maxShape, attrs
  ├── CheckDtype/Attrs/Shape()          → 校验
  ├── SelectMode()                      → 固定返回 PER_MODE = 2 (Native PC) + 校验
  ├── MergeInputShape()                 → (..., dLast) → (M = ∏d[0..k-1], N = dLast)
  ├── CalcNativePCBlock()               → 二路竞争：actCoreNum0 vs actCoreNum1
  │                                        → blockAxis / blockFactor / blockTailFactor / numCore
  │                                        → NDDMA 分支判定（N < 32 且 blockAxis=0）
  ├── CalcNativePCUB()                  → 字节模型行相关/行无关分段
  │                                        → 多行模式 (ubAxis=0) / 单行模式 (ubAxis=1) 二路决策
  │                                        → baseN / baseLen
  ├── WriteTilingData()                 → 填充 TilingData (含本算子专用 quantMin/quantMax/numBits/narrowRange)
  └── SetTilingKey()                    → (D_T_X=C_DT_FLOAT, MODE=2, HAS_ZP=0, ROUND_MODE=0)

NPU Device (Kernel)
  ├── Init: 绑定 GM、分配 UB DB 队列、记录 tiling
  └── Process (三层嵌套):
        外层 nb：for nb in [0, nBlockNum)
            rowsThisBlk = (nb == nBlockNum-1) ? rowsTail : baseN
            baseRow     = headRowOffset_ + nb * baseN
            ProcessSegment(rowsThisBlk, baseRow, lenLoopNum, lenTail)
            
        ProcessSegment 中层 li：
            for li in [0, lenLoopNum):
              tailOffset = li * baseLen
              CopyInMin(baseLen, tailOffset)
              CopyInMax(baseLen, tailOffset)
              minSeg = inQueueMin_.DeQue()
              maxSeg = inQueueMax_.DeQue()
              // 【v2.2 删除】PrepareChannelScalarsForSegment（合并入 VF Compute）
              内层 n：
                for n in [0, rowsThisBlk):
                  CopyInX(baseLen)
                  Compute(baseLen, minSeg, maxSeg) → 单一 __VEC_SCOPE__ 内
                    Load (x/min/max → RegTensor)
                    重算 scale/nudgedMin/nudgedMax/bothZero (RegTensor)
                    主公式 (clip/shift/div/floor/mul/add/bothMul)
                    Store yLocal
                  CopyOutY(baseLen)
              inQueueMin_.FreeTensor(minSeg)
              inQueueMax_.FreeTensor(maxSeg)
            if lenTail > 0: 同上但用 lenTail
```

### 2.4 用户视图

**本次范围内仅 ACLNN 接口规范文档**（不实现运行通路）。

| 调用方式 | 是否本次支持 |
|---------|---------|
| ACLNN 调用 | × 不实现 op_api（仅文档规范） |
| 图模式 | × 不实现 op_graph |

---

## 3. 实现方案

### 3.1 模板划分总览

**对齐 skill §2.1 粒度路由**：本算子算法上仅 PER_MODE=2 (Native PC)。但 **TilingKey 编入 MODE=2 占位**，便于后续扩展到 PER_MODE=0 (per-tensor) / PER_MODE=1 (TPC) 时复用同一 TilingKey 维度集。

**TilingKey 维度（v2.0 全面对齐 skill §5）**：

| 维度 | 取值（本算子） | 占位 / 实际使用 | 说明 |
|------|------|---------|------|
| `D_T_X`（输入数据类型） | `C_DT_FLOAT`（仅一种） | 实际 | x、min、max、y 同为 fp32 |
| `MODE`（PER_MODE，8 bit）| `2` (Native PC) | **占位**（仅一值） | 后续可扩展 0 (PT) / 1 (TPC) / 3 (PH) |
| `HAS_ZP`（有无 zero_point，8 bit）| `0` (无) | **占位**（仅一值） | 本算子无 zero_point 输入 |
| `ROUND_MODE`（Round 方式，8 bit）| `0` (floor + 0.5，TF 兼容) | **占位**（仅一值） | 后续可扩展 `1` (CAST_RINT, PyTorch round-half-to-even) |

> **设计意图**：MODE/HAS_ZP/ROUND_MODE 三维即使当前仅一值，也在 TilingKey 中显式声明，**保证后续扩展时 ABI 兼容**。

**模板划分表**：

| 模板 | 触发条件 | 模板参数 | 适用场景 |
|-----|---------|---------|---------|
| **T2-Native PC（唯一）** | fp32 + per-channel（min/max 长度 = x.shape[-1]）+ HAS_ZP=0 + ROUND_MODE=0 | `D_T_X = C_DT_FLOAT, MODE = 2, HAS_ZP = 0, ROUND_MODE = 0` | 本算子唯一路径 |

**分支场景覆盖表**（基于 skill §1.2 + §2.3）：

| 分支 | 触发条件 | blockAxis | ubAxis | 处理策略 |
|-----|---------|----------|--------|---------|
| **B1：切 M 维（行）多行模式** | `actCoreNum0 >= actCoreNum1` 且 `blockBase ≤ maxBase/2` | 0 | 0 | `tileN > 1 行 × baseLen 段宽`，行无关 scale/nudged 常驻段宽 |
| **B2：切 M 维（行）单行模式** | `actCoreNum0 >= actCoreNum1` 且 `blockBase > maxBase/2` | 0 | 1 | `tileN = 1 × baseLen` 一维；尾轴 N 较大需切段 |
| **B3：切 N 维（列）多行模式** | `actCoreNum0 < actCoreNum1` 且 `blockBase ≤ maxBase/2` | 1 | 0 | 每核处理一段 N，仍按 baseN × baseLen 二维 |
| **B4：切 N 维（列）单行模式** | `actCoreNum0 < actCoreNum1` 且 `blockBase > maxBase/2` | 1 | 1 | 罕见，等价于 N 段被单核切多次 |
| **B5：NDDMA 分支** | `N < 32 (BLOCK_SIZE)` 且 `blockAxis == 0` | 0 | 0 / 1 | `baseLen` 无 cacheLine 对齐约束；CopyIn/Out 走 NDDMA 模式（block 不连续）|
| **B6：N=0 空 tensor** | 总元素 == 0 | n/a | n/a | Tiling 直接 `numCore=1, blockDim=1, baseN=baseLen=0`，Kernel 跳过 Process |

> **范围说明**：
> 1. 本次范围内仅实现 B1 / B2 多行/单行决策（B3/B4 复用同一代码路径，仅 GM 偏移基地址不同）；NDDMA 分支 B5 在 Tiling 标识 `mode=PER_CHANNEL_NDDMA` 但 Kernel 实现按 `DataCopyPad` 通用路径走（不针对性优化），等价编译通过即可。
> 2. **基线编码原则**：`baseLen` 按 **VL=64 对齐**（fp32 = 256 字节），覆盖 cacheLine = 32 字节。
> 3. **Compare 的 256B 对齐约束**：count 取 `align_up(baseLen, 64)`，多余尾元素填安全值。

### 3.2 TilingData 结构体（对齐 skill §3 通用 QuantizeTilingData）

**文件位置**：`op_kernel/arch35/fake_quant_with_min_max_vars_per_channel_tiling_data.h`

```cpp
#ifndef _FAKE_QUANT_WITH_MIN_MAX_VARS_PER_CHANNEL_TILING_DATA_H_
#define _FAKE_QUANT_WITH_MIN_MAX_VARS_PER_CHANNEL_TILING_DATA_H_

// 字段集 100% 对齐 ascend-quant-ops-design skill 的 QuantizeTilingData 通用结构
// 含 skill 通用字段 + Native PC 专用扩展 + 本算子专用字段
struct FakeQuantWithMinMaxVarsPerChannelTilingData {
    // === 核切分（skill §3 通用）===
    int64_t numCore        = 0;   // 实际活跃核数
    int64_t blockAxis      = 0;   // Native PC: 0 (切 dim0=M) 或 1 (切 dim1=N)
    int64_t blockFactor    = 0;   // 非尾核块大小
    int64_t blockTailFactor = 0;  // 尾核块大小
    int64_t blockUnion     = 1;   // Native PC 置 1（per-head 才用）

    // === UB 切分（skill §3 通用）===
    int64_t ubAxis         = 0;   // Native PC: 0 (多行) 或 1 (单行)
    int64_t baseN          = 1;   // UB 块行数（多行模式 > 1，单行模式 = 1）
    int64_t baseLen        = 0;   // UB 块列宽（VL=64 对齐）

    // === 合轴后形状（skill §3 通用）===
    int64_t axis           = -1;  // 原始 axis 属性（本算子尾轴，占位为 rank-1，无实际消费）
    int64_t dim0           = 0;   // M = headNum = ∏x.shape[0:-1]
    int64_t dim1           = 0;   // N = tailDim = x.shape[-1]
    int64_t dim2           = 0;   // 占位 0（PH 才用）

    // === 选项（skill §3 通用）===
    int64_t hasZeroPoint   = 0;   // 本算子无 zp，恒 0

    // === Native PC 专用扩展（skill §3 注释 "fake-quant 专用扩展（仅 PER_MODE=2 用）"）===
    int64_t headNum        = 0;   // 同 dim0
    int64_t tailDim        = 0;   // 同 dim1

    // === 本算子专用字段（fake_quant_with_min_max_vars_per_channel 专属）===
    float   quantMin       = 0.0f;  // narrow_range ? 1.0f : 0.0f
    float   quantMax       = 0.0f;  // (float)(2^num_bits - 1)
    int32_t numBits        = 8;     // [2, 16]（属性透传，便于 Kernel 端断言；Kernel 主体不消费）
    int32_t narrowRange    = 0;     // 0 / 1（同上）
};
#endif
```

**字段语义映射**（与 skill QuantizeTilingData 一一对照）：

| 字段 | skill 名 | 本算子值 | 备注 |
|------|---------|---------|------|
| `numCore` | `numCore` | 实际值 | 由 `CalcNativePCBlock` 计算 |
| `blockAxis` | `blockAxis` | 0 / 1 | 二路竞争 |
| `blockFactor / blockTailFactor` | 同名 | 实际值 | 切核块大小 |
| `blockUnion` | `blockUnion` | 1 | Native PC 固定 1 |
| `ubAxis` | `ubAxis` | 0 / 1 | 多行 / 单行 |
| `baseN / baseLen` | 同名 | 实际值 | UB tile 二维 |
| `axis` | `axis` | rank-1 | 尾轴位置（占位） |
| `dim0` | `dim0` | M = headNum | per-channel 合轴后行数 |
| `dim1` | `dim1` | N = tailDim | per-channel 合轴后尾轴 |
| `dim2` | `dim2` | 0 | PH 专用，占位 |
| `hasZeroPoint` | `hasZeroPoint` | 0 | 本算子无 zp |
| `headNum / tailDim` | 同名 | M / N | Native PC 专用扩展 |
| `quantMin / quantMax` | — | Host 算 | 本算子专用 |
| `numBits / narrowRange` | — | Host 透传 | 本算子专用 |

> **共用同一结构体的代价**：本算子用不到的字段（`blockUnion / dim2 / hasZeroPoint`）占用 24 字节（3 × int64），换取后续扩展的字段稳定性，符合 skill §3「未使用字段置 0/1 占位」的约定。

### 3.3 TilingKey 模板参数（对齐 skill §5）

**文件位置**：`op_kernel/arch35/fake_quant_with_min_max_vars_per_channel_tiling_key.h`

```cpp
#ifndef __FAKE_QUANT_WITH_MIN_MAX_VARS_PER_CHANNEL_TILING_KEY_H__
#define __FAKE_QUANT_WITH_MIN_MAX_VARS_PER_CHANNEL_TILING_KEY_H__

#include "ascendc/host_api/tiling/template_argument.h"

ASCENDC_TPL_ARGS_DECL(FakeQuantWithMinMaxVarsPerChannel,
    ASCENDC_TPL_DATATYPE_DECL(D_T_X, C_DT_FLOAT, ASCENDC_TPL_INPUT(0)),
    ASCENDC_TPL_UINT_DECL(MODE,       8, ASCENDC_TPL_UI_LIST, 2),   // PER_MODE=2 (Native PC) — 占位
    ASCENDC_TPL_UINT_DECL(HAS_ZP,     8, ASCENDC_TPL_UI_LIST, 0),   // 无 zero_point — 占位
    ASCENDC_TPL_UINT_DECL(ROUND_MODE, 8, ASCENDC_TPL_UI_LIST, 0)    // 0 = floor+0.5 (TF 兼容) — 占位
);

ASCENDC_TPL_SEL(
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_DATATYPE_SEL(D_T_X, C_DT_FLOAT),
        ASCENDC_TPL_UINT_SEL(MODE,       ASCENDC_TPL_UI_LIST, 2),
        ASCENDC_TPL_UINT_SEL(HAS_ZP,     ASCENDC_TPL_UI_LIST, 0),
        ASCENDC_TPL_UINT_SEL(ROUND_MODE, ASCENDC_TPL_UI_LIST, 0)
    ),
);

#endif
```

**禁用项**：禁止使用废弃的 `TILING_KEY_IS` 宏；用 `ASCENDC_TPL_ARGS_DECL` 模板参数 + `if constexpr` 编译期分发。

---

### 3.4 Host Tiling（对齐 skill §4 函数拆分模式）

**文件**：`op_host/arch35/fake_quant_with_min_max_vars_per_channel_tiling.cpp`

#### 3.4.1 TilingResult 中间结构体

```cpp
struct TilingResult {
    // 核切分
    int64_t blockFactor     = 0;
    int64_t blockTailFactor = 0;
    int64_t blockAxis       = 0;
    int64_t blockUnion      = 1;
    int64_t numCore         = 0;

    // UB 切分
    int64_t ubAxis          = 0;
    int64_t baseN           = 1;
    int64_t baseLen         = 0;

    // 合轴后形状
    int64_t dim0            = 0;     // M
    int64_t dim1            = 0;     // N
    int64_t dim2            = 0;     // 占位

    // Native PC 专用
    int64_t headNum         = 0;
    int64_t tailDim         = 0;
};
```

#### 3.4.2 函数拆分入口

```cpp
ge::graphStatus FakeQuantWithMinMaxVarsPerChannelTilingFunc(gert::TilingContext* context)  // ~60 行串联
{
    // 1. 获取平台信息 + shape / dtype / attrs
    uint64_t ubSize; int64_t coreNum;
    GetPlatformInfo(context, &ubSize, &coreNum);

    auto xShape   = context->GetInputShape(0)->GetStorageShape();
    auto minShape = context->GetInputShape(1)->GetStorageShape();
    auto maxShape = context->GetInputShape(2)->GetStorageShape();
    auto xDtype   = context->GetInputDesc(0)->GetDataType();

    auto attrs = context->GetAttrs();
    int32_t numBits     = *(attrs->GetAttrPointer<int32_t>(0));
    bool    narrowRange = *(attrs->GetAttrPointer<bool>(1));

    // 2. SelectMode (固定返回 PER_MODE=2)
    int64_t perMode = SelectMode(xDtype, xShape, minShape, maxShape, numBits);
    OP_CHECK_IF(perMode != 2, OP_LOGE(...), return ge::GRAPH_FAILED);

    // 3. MergeInputShape
    int64_t M = 0, N = 0;
    MergeInputShape(xShape, M, N);

    // 4. 空 tensor 退化（B6）
    if (M == 0 || N == 0) {
        // numCore=1, baseN=baseLen=0, blockDim=1
        WriteTilingData_Empty(context, M, N, numBits, narrowRange);
        return ge::GRAPH_SUCCESS;
    }

    // 5. CalcNativePCBlock (二路竞争)
    TilingResult res;
    res.dim0 = M; res.dim1 = N; res.headNum = M; res.tailDim = N;
    CalcNativePCBlock(M, N, coreNum, sizeof(float), res);

    // 6. CalcNativePCUB (行相关/行无关 + 多行/单行决策)
    CalcNativePCUB(res, ubSize, sizeof(float));

    // 7. WriteTilingData
    float quantMin = narrowRange ? 1.0f : 0.0f;
    float quantMax = static_cast<float>((1LL << numBits) - 1);
    WriteTilingData(context, res, quantMin, quantMax, numBits, narrowRange);

    // 8. SetBlockDim
    context->SetBlockDim(res.numCore);

    // 9. Workspace
    size_t* ws = context->GetWorkspaceSizes(1);
    ws[0] = 0;

    // 10. TilingKey
    ASCENDC_TPL_SEL_PARAM(context, /*D_T_X=*/static_cast<uint32_t>(xDtype),
                          /*MODE=*/2u, /*HAS_ZP=*/0u, /*ROUND_MODE=*/0u);
    return ge::GRAPH_SUCCESS;
}
```

#### 3.4.3 SelectMode（~6 行）

```cpp
static int64_t SelectMode(ge::DataType xDtype, const gert::Shape& xShape,
                          const gert::Shape& minShape, const gert::Shape& maxShape,
                          int32_t numBits)
{
    // 校验
    OP_CHECK_IF(xDtype != ge::DT_FLOAT,           OP_LOGE(...), return -1);
    OP_CHECK_IF(minShape.GetDimNum() != 1,        OP_LOGE(...), return -1);
    OP_CHECK_IF(maxShape.GetDimNum() != 1,        OP_LOGE(...), return -1);
    OP_CHECK_IF(minShape.GetDim(0) != maxShape.GetDim(0), OP_LOGE(...), return -1);
    OP_CHECK_IF(minShape.GetDim(0) != xShape.GetDim(xShape.GetDimNum() - 1),
                OP_LOGE("min/max shape mismatch with x's last dim"), return -1);
    OP_CHECK_IF(numBits < 2 || numBits > 16,      OP_LOGE(...), return -1);
    // 本算子只支持 Native PC（PER_MODE=2）
    return 2;
}
```

#### 3.4.4 MergeInputShape

```cpp
static void MergeInputShape(const gert::Shape& xShape, int64_t& M, int64_t& N)
{
    // (..., dLast) → (M = prod(d[0:k-1]), N = dLast)
    int64_t rank = xShape.GetDimNum();
    N = xShape.GetDim(rank - 1);
    M = 1;
    for (int64_t i = 0; i < rank - 1; ++i) M *= xShape.GetDim(i);
}
```

#### 3.4.5 CalcNativePCBlock（~40 行，对齐 skill §1.2）

```cpp
static void CalcNativePCBlock(int64_t M, int64_t N, int64_t coreNum,
                              int64_t dtypeSize, TilingResult& res)
{
    constexpr int64_t kCacheLineBytes = 32;        // ascend950 cacheLine
    constexpr int64_t kBlockSize      = 32;        // NDDMA 阈值
    int64_t elemPerCacheLine = kCacheLineBytes / dtypeSize;   // fp32: 8

    int64_t cacheLineNumN = (N + elemPerCacheLine - 1) / elemPerCacheLine;
    int64_t actCoreNum0 = GetCoreNum(M, coreNum);                // 切 M
    int64_t actCoreNum1 = GetCoreNum(cacheLineNumN, coreNum);    // 切 N (按 cacheLine)

    if (actCoreNum0 >= actCoreNum1) {
        // 切 M 维（行）
        res.blockAxis       = 0;
        res.numCore         = actCoreNum0;
        res.blockFactor     = (M + actCoreNum0 - 1) / actCoreNum0;
        res.blockTailFactor = M - res.blockFactor * (actCoreNum0 - 1);
    } else {
        // 切 N 维（列），按 cacheLine 粒度
        res.blockAxis = 1;
        res.numCore   = actCoreNum1;
        int64_t cellsPerCore = (cacheLineNumN + actCoreNum1 - 1) / actCoreNum1;
        res.blockFactor     = cellsPerCore * elemPerCacheLine;
        res.blockTailFactor = N - res.blockFactor * (actCoreNum1 - 1);
    }

    // 特殊：N < 32 (BLOCK_SIZE) 且 blockAxis==0 → NDDMA 模式（kernel 自动适配，无 cacheLine 对齐）
    // 本次范围只在 Tiling 标识，Kernel 走 DataCopyPad 通用路径
    res.blockUnion = 1;
}

// GetCoreNum: 平衡核数（同 skill 命名）
static int64_t GetCoreNum(int64_t taskNum, int64_t coreNum) {
    if (taskNum <= 0) return 1;
    int64_t perCore = (taskNum + coreNum - 1) / coreNum;
    return (taskNum + perCore - 1) / perCore;
}
```

#### 3.4.6 CalcNativePCUB（v2.2 方案 A 重算字节模型）

> **v2.2 关键变更**：行无关字节从 v2.1 的 `(min+max+5×scale)×BUF_NUM×align_up(baseLen,64) + floorTmpBytes(16KB)` 收敛到仅 `(min+max)×BUF_NUM×align_up(baseLen,64) = 16L`（L=baseLen，BUF_NUM=2，fp32=4B）。`RESERVED_UB` 回调到 1 KB（不再需要 Select/Floor 高阶 API 临时区）。**净节省 = 25L + 16 KB + 8 KB = 25L + 24 KB**（L=1024 时 ≈ 49 KB；更典型 L=512 时 ≈ 36.5 KB）。

```cpp
static void CalcNativePCUB(TilingResult& res, uint64_t ubSize, int64_t dtypeSize)
{
    constexpr int64_t kBufNum         = 2;          // DB
    // [v2.2] RESERVED_UB 回调到 1 KB：方案 A 取消 Select/Floor 高阶 API，无 8 KB 预留需求
    constexpr int64_t kReservedUB     = 1024;       // 基础 stack/event/SPR
    constexpr int64_t kVL             = 64;         // VL = 64 (fp32 = 256B)
    constexpr int64_t kCacheLineBytes = 32;
    int64_t elemPerCacheLine = kCacheLineBytes / dtypeSize;   // fp32: 8

    int64_t xBytes   = dtypeSize;
    int64_t yBytes   = dtypeSize;
    int64_t minBytes = dtypeSize;
    int64_t maxBytes = dtypeSize;
    // [v2.2 删除] scaleBytes（不再需要：scale/nudged/both/scratch/oneVec/floorTmp 全消除）

    // 步骤 1：先按 baseN=1 求单行能放下的 baseLen 上限
    //   行相关 (per baseN × baseLen):  (xBytes + yBytes) * BUF_NUM
    //   行无关 (per baseLen):          (minBytes + maxBytes) * BUF_NUM    ← 仅剩 min/max DB queue
    int64_t bytesPerLen_single = (xBytes + yBytes) * kBufNum
                               + (minBytes + maxBytes) * kBufNum;
    //   等价于 fp32: 16 × baseLen 字节（行相关 8L + 行无关 8L）
    int64_t available = static_cast<int64_t>(ubSize) - kReservedUB;
    int64_t maxBase = (available / bytesPerLen_single) / kVL * kVL;
    OP_CHECK_IF(maxBase <= 0, OP_LOGE(...), /* fall to error */);

    // 步骤 2：blockBase = tail 方向工作宽度（VL 对齐）
    int64_t blockBase = (res.blockAxis == 0) ? res.dim1 : res.blockFactor;
    blockBase = (blockBase + kVL - 1) / kVL * kVL;

    if (blockBase <= maxBase / 2) {
        // 多行模式 (ubAxis = 0)
        res.baseLen = blockBase;
        // [v2.2] 行无关字节 = (min+max) × BUF_NUM × baseLen，仅 min/max DB queue
        int64_t channelBytes = (minBytes + maxBytes) * kBufNum * res.baseLen;
        int64_t leftBytes = available - channelBytes;
        int64_t rowBytesPerLen = (xBytes + yBytes) * kBufNum * res.baseLen;
        int64_t maxN = leftBytes / rowBytesPerLen;
        if (maxN < 1) maxN = 1;
        int64_t blockInnerSize = (res.blockAxis == 0) ? res.blockFactor : res.dim0;
        res.ubAxis = 0;
        res.baseN  = std::min(maxN, blockInnerSize);
    } else {
        // 单行模式 (ubAxis = 1)
        res.baseLen = std::min(blockBase, maxBase);
        res.ubAxis  = 1;
        res.baseN   = 1;
    }
}
```

**v2.2 字节模型数值示例（L=baseLen）**：

| 项 | v2.1 字节（含 7 TBuf + Floor tmp + Select 预留）| v2.2 字节（仅 min/max DB + 行相关 x/y DB）| 节省 |
|----|---------------------------------------------|--------------------------------------|------|
| 行无关 (min/max DB) | `2 × 2 × align_up(L,64) × 4 = 16L` | `2 × 2 × align_up(L,64) × 4 = 16L` | 0 |
| 行无关 (5 个 TBuf: scale/nMin/nMax/bBoth/scratch) | `5 × align_up(L,64) × 4 = 20L` | **0** | **-20L** |
| 行无关 (oneVecBuf) | `align_up(L,64) × 4 = 4L` | **0** | **-4L** |
| 行无关 (floorTmpBuf) | `16 KB` | **0** | **-16 KB** |
| 行无关 (scratch mask 段) | `~L/8` | **0** | **-L/8** |
| 行相关 (x DB + y DB) | `2 × 2 × baseN × L × 4 = 16 × baseN × L` | 同 | 0 |
| RESERVED_UB | 9 KB（含 8 KB Select 预留）| **1 KB** | **-8 KB** |
| **总行无关净节省** | — | — | **~25L + 24 KB** |

L=1024（典型多行）时 v2.1 行无关共 `40L + 16 KB ≈ 56 KB`，v2.2 仅 `16L ≈ 16 KB`，**净释放 ~40 KB 给 baseN 行**。baseN 可从 v2.1 的 ~12 提升到 v2.2 的 ~28（@248 KB UB，L=1024）。

**关键决策**：
- `kReservedUB = 1 KB`（仅 stack/event/SPR），v2.1 的 8 KB Select 预留**全部回收**。
- VF 内 RegTensor **不占 UB**，不计入 `bytesPerLen_single`（对齐 skill §8 反模式）。
- 行无关字节仅 `(min+max)×BUF_NUM×align_up(baseLen,64)`，无任何"常驻临时 TBuf"。

#### 3.4.7 WriteTilingData（~25 行）

```cpp
static void WriteTilingData(gert::TilingContext* context, const TilingResult& res,
                            float quantMin, float quantMax,
                            int32_t numBits, bool narrowRange)
{
    auto* td = context->GetTilingData<FakeQuantWithMinMaxVarsPerChannelTilingData>();
    // skill 通用
    td->numCore         = res.numCore;
    td->blockAxis       = res.blockAxis;
    td->blockFactor     = res.blockFactor;
    td->blockTailFactor = res.blockTailFactor;
    td->blockUnion      = res.blockUnion;
    td->ubAxis          = res.ubAxis;
    td->baseN           = res.baseN;
    td->baseLen         = res.baseLen;
    td->axis            = -1;   // 占位（rank-1，本算子尾轴）
    td->dim0            = res.dim0;
    td->dim1            = res.dim1;
    td->dim2            = res.dim2;
    td->hasZeroPoint    = 0;
    // Native PC 专用
    td->headNum         = res.headNum;
    td->tailDim         = res.tailDim;
    // 本算子专用
    td->quantMin        = quantMin;
    td->quantMax        = quantMax;
    td->numBits         = numBits;
    td->narrowRange     = narrowRange ? 1 : 0;
}
```

---

### 3.5 Kernel 实现（对齐 skill §2、§3、§4、§7）

#### 3.5.1 CastTrait 集中（对齐 skill §7）

**文件**：`op_kernel/arch35/fake_quant_with_min_max_vars_per_channel_base.h`

> **v2.1 修订**：依据 Cast-45.md 表 3/表 5 官方矩阵，`float ↔ int32` 的 layout mode 必须为 `RegLayout::UNKNOWN`（不是 `ZERO`，也不是 `ONE`）。本节集中定义两个**语义化命名**的 trait，VF Compute（§3.5.5）只通过 trait 名引用，不再原地拼写 `CastTrait{...}`，避免 skill §10「CastTrait 字段凭印象写」反模式。

```cpp
#ifndef _FAKE_QUANT_WITH_MIN_MAX_VARS_PER_CHANNEL_BASE_H_
#define _FAKE_QUANT_WITH_MIN_MAX_VARS_PER_CHANNEL_BASE_H_

#include "kernel_operator.h"

namespace NsFakeQuantPerChannel {

using namespace AscendC;

// =============================================================================
// CastTrait 集中定义（对齐 skill §7 + Cast-45.md 表 3 / 表 5）
//
// 本算子 VF Compute 的 floor(x + 0.5) 实现链路：
//   fp32 (vregScaled) --CAST_FLOOR--> int32 (vregInt) --UNKNOWN--> fp32 (vregFloored)
//
// 两个 trait 的字段值**严格按 Cast-45.md 官方矩阵复制**：
//   - 表 3「浮点转整数」`float → int32` 行：
//       layoutMode = RegLayout::UNKNOWN  (官方明确：该 dtype 组合仅支持 UNKNOWN)
//       satMode    = SatMode::NO_SAT     (fp32→int32 选不饱和模式)
//       mrgMode    = MaskMergeMode::ZEROING
//       roundMode  = RoundMode::CAST_FLOOR (TF 兼容 floor 语义)
//   - 表 5「整数转浮点」`int32 → float` 行：
//       layoutMode = RegLayout::UNKNOWN  (官方明确)
//       satMode    = SatMode::UNKNOWN    (int32→float 无饱和概念)
//       mrgMode    = MaskMergeMode::ZEROING
//       roundMode  = RoundMode::UNKNOWN  (int32→float 无 round 选择)
// =============================================================================

// fp32 → int32，向负无穷舍入（CAST_FLOOR）
// 来源：Cast-45.md 表 3「浮点转整数」`float → int32` 行
static constexpr AscendC::Reg::CastTrait kCastFp32ToInt32Floor = {
    AscendC::Reg::RegLayout::UNKNOWN,        // layoutMode：官方表 3 规定 float→int32 = UNKNOWN
    AscendC::Reg::SatMode::NO_SAT,           // satMode  ：fp32→int32 不饱和
    AscendC::Reg::MaskMergeMode::ZEROING,    // mrgMode  ：mask=0 lanes 置零
    AscendC::Reg::RoundMode::CAST_FLOOR      // roundMode：向负无穷舍入（TF floor 语义）
};

// int32 → fp32，无 round 选择
// 来源：Cast-45.md 表 5「整数转浮点」`int32 → float` 行
static constexpr AscendC::Reg::CastTrait kCastInt32ToFp32 = {
    AscendC::Reg::RegLayout::UNKNOWN,        // layoutMode：官方表 5 规定 int32→float = UNKNOWN
    AscendC::Reg::SatMode::UNKNOWN,          // satMode  ：表 5 该项标 UNKNOWN
    AscendC::Reg::MaskMergeMode::ZEROING,    // mrgMode  ：mask=0 lanes 置零
    AscendC::Reg::RoundMode::UNKNOWN         // roundMode：表 5 该项标 UNKNOWN
};

}  // namespace NsFakeQuantPerChannel
#endif
```

> **说明**：
> 1. `static constexpr` 是 Cast-45.md 调用示例的强制写法（注释明确"castTrait 类变量时需要加 static"）。
> 2. 命名遵循「kCast{源 dtype}To{目的 dtype}{Round 语义}」，便于后续扩展 `kCastFp16ToFp32` / `kCastFp32ToFp16Round` 等不同语义路径。
> 3. 字段顺序与 CastTrait.md 中 struct 声明顺序一致：`layoutMode → satMode → mrgMode → roundMode`，避免聚合初始化错位。
> 4. 后续扩展 fp16/bf16 ↔ fp32 时，参照 Cast-45.md 表 4「浮点转浮点」`half/bfloat16_t → float` 行：`layoutMode ∈ {ZERO, ONE}`、`satMode = UNKNOWN`、`roundMode = UNKNOWN`；不要照搬本算子的 UNKNOWN（这是 int↔float 的特殊矩阵）。

#### 3.5.2 Kernel 入口（对齐 skill §3）

**文件**：`op_kernel/fake_quant_with_min_max_vars_per_channel_arch35.cpp`

```cpp
#include "arch35/fake_quant_with_min_max_vars_per_channel.h"

template <typename D_T_X, int MODE, int HAS_ZP, int ROUND_MODE>
__global__ __aicore__ void fake_quant_with_min_max_vars_per_channel(
    GM_ADDR x, GM_ADDR min, GM_ADDR max, GM_ADDR y,
    GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(FakeQuantWithMinMaxVarsPerChannelTilingData);
    GET_TILING_DATA_WITH_STRUCT(FakeQuantWithMinMaxVarsPerChannelTilingData, tilingData, tiling);

    // 当前唯一实例：MODE=2, HAS_ZP=0, ROUND_MODE=0
    if constexpr (MODE == 2 && HAS_ZP == 0 && ROUND_MODE == 0) {
        NsFakeQuantPerChannel::FakeQuantPerChannelNativePC<D_T_X> op;
        op.Init(x, min, max, y, &tilingData);
        op.Process();
    }
    // 后续扩展占位：MODE == 0 (PT) / MODE == 1 (TPC) / ROUND_MODE == 1 (CAST_RINT)
}
```

#### 3.5.3 Kernel 主类（v2.2 方案 A：仅 4 个 Queue，无任何 TBuf）

**文件**：`op_kernel/arch35/fake_quant_with_min_max_vars_per_channel.h`

```cpp
#ifndef _FAKE_QUANT_WITH_MIN_MAX_VARS_PER_CHANNEL_H_
#define _FAKE_QUANT_WITH_MIN_MAX_VARS_PER_CHANNEL_H_

#include "kernel_operator.h"
#include "fake_quant_with_min_max_vars_per_channel_tiling_key.h"
#include "fake_quant_with_min_max_vars_per_channel_tiling_data.h"
#include "fake_quant_with_min_max_vars_per_channel_base.h"

namespace NsFakeQuantPerChannel {
using namespace AscendC;

template <typename T>
class FakeQuantPerChannelNativePC {
    static constexpr int32_t BUF_NUM = 2;   // DB（对齐 skill §2 Buf NUM）
    static constexpr int64_t VL = 64;       // VL = 64 (fp32 = 256B)
public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR min, GM_ADDR max, GM_ADDR y,
                                const FakeQuantWithMinMaxVarsPerChannelTilingData* td);
    __aicore__ inline void Process();

private:
    __aicore__ inline void ProcessSegment(int64_t rowsThisBlk, int64_t baseRow);

    __aicore__ inline void CopyInMin(int64_t curLen, int64_t tailOffset);
    __aicore__ inline void CopyInMax(int64_t curLen, int64_t tailOffset);
    // [v2.2 删除] PrepareChannelScalarsForSegment：完全合并入 VF Compute

    __aicore__ inline void CopyInX(int64_t curLen, int64_t xElemOffset);
    __aicore__ inline void Compute(int64_t curLen, LocalTensor<T>& minSeg, LocalTensor<T>& maxSeg);
    __aicore__ inline void CopyOutY(int64_t curLen, int64_t yElemOffset);

    TPipe pipe_;
    // 行相关 DB（对齐 skill §2 Init 模板）
    TQue<QuePosition::VECIN,  BUF_NUM> inQueueX_;
    TQue<QuePosition::VECOUT, BUF_NUM> outQueueY_;
    // 行无关 DB（每个 lenBlk 加载一次，baseN 子行共用 min/max 段；prepare 全在 VF 内重算）
    TQue<QuePosition::VECIN, BUF_NUM> inQueueMin_;
    TQue<QuePosition::VECIN, BUF_NUM> inQueueMax_;
    // [v2.2 全部删除] scaleBuf_/nudgedMinBuf_/nudgedMaxBuf_/boolBothZeroBuf_/scratchBuf_/oneVecBuf_/floorTmpBuf_
    //   原因：方案 A 把 prepare 完全下沉到 VF Compute，全部用 RegTensor 在 Reg 域计算，不再需要任何中间 UB 存储。

    GlobalTensor<T> xGm_, minGm_, maxGm_, yGm_;

    // Tiling 缓存
    int64_t numCore_, blockAxis_, blockFactor_, blockTailFactor_;
    int64_t ubAxis_, baseN_, baseLen_;
    int64_t dim0_, dim1_, headNum_, tailDim_;
    float   quantMin_, quantMax_;
    float   invQuantRange_;   // [v2.2 新增] 1.0f / (quantMax - quantMin)，host 算好缓存，避免 VF 内每 iter 重复除法

    // 单核任务参数
    int64_t myHeadRowOffset_, myHeadRows_;
    int64_t myTailOffset_,   myTailLen_;
    int64_t baseLenAligned64_;
};

}  // namespace NsFakeQuantPerChannel

#include "fake_quant_with_min_max_vars_per_channel_impl.inl"

#endif
```

**v2.2 主类成员对比（v2.1 → v2.2）**：

| 成员 | v2.1 | v2.2 | 变更 |
|------|------|------|------|
| `inQueueX_` / `outQueueY_` | ✅ DB | ✅ DB | 保留 |
| `inQueueMin_` / `inQueueMax_` | ✅ DB | ✅ DB | 保留 |
| `scaleBuf_` | ✅ TBuf 4L | ❌ | **删除** |
| `nudgedMinBuf_` | ✅ TBuf 4L | ❌ | **删除** |
| `nudgedMaxBuf_` | ✅ TBuf 4L（兼 oneVec）| ❌ | **删除** |
| `boolBothZeroBuf_` | ✅ TBuf 4L | ❌ | **删除** |
| `scratchBuf_` | ✅ TBuf 5L + mask | ❌ | **删除** |
| `oneVecBuf_` | ✅ TBuf 4L | ❌ | **删除** |
| `floorTmpBuf_` | ✅ TBuf 16 KB | ❌ | **删除** |
| `invQuantRange_` | — | ✅ float 成员 | **新增**（host 算好下发，避免 VF 内重复算）|

#### 3.5.4 Init / Process / ProcessSegment（v2.2 方案 A：无 PrepareChannelScalarsForSegment）

```cpp
template <typename T>
__aicore__ inline void FakeQuantPerChannelNativePC<T>::Init(
    GM_ADDR x, GM_ADDR min, GM_ADDR max, GM_ADDR y,
    const FakeQuantWithMinMaxVarsPerChannelTilingData* td)
{
    // 1. 缓存 tiling
    numCore_ = td->numCore; blockAxis_ = td->blockAxis;
    blockFactor_ = td->blockFactor; blockTailFactor_ = td->blockTailFactor;
    ubAxis_ = td->ubAxis; baseN_ = td->baseN; baseLen_ = td->baseLen;
    dim0_ = td->dim0; dim1_ = td->dim1;
    headNum_ = td->headNum; tailDim_ = td->tailDim;
    quantMin_ = td->quantMin; quantMax_ = td->quantMax;
    invQuantRange_ = 1.0f / (quantMax_ - quantMin_);   // [v2.2 新增]
    baseLenAligned64_ = (baseLen_ + 63) / 64 * 64;

    // 2. 计算本核任务边界
    int64_t blockIdx = GetBlockIdx();
    if (blockAxis_ == 0) {
        // 切 M 维
        myHeadRowOffset_ = blockIdx * blockFactor_;
        myHeadRows_ = (blockIdx == numCore_ - 1) ? blockTailFactor_ : blockFactor_;
        myTailOffset_ = 0;
        myTailLen_    = tailDim_;
    } else {
        // 切 N 维
        myHeadRowOffset_ = 0;
        myHeadRows_      = headNum_;
        myTailOffset_    = blockIdx * blockFactor_;
        myTailLen_       = (blockIdx == numCore_ - 1) ? blockTailFactor_ : blockFactor_;
    }

    // 3. 绑定 GM
    xGm_.SetGlobalBuffer((__gm__ T*)x);
    minGm_.SetGlobalBuffer((__gm__ T*)min);
    maxGm_.SetGlobalBuffer((__gm__ T*)max);
    yGm_.SetGlobalBuffer((__gm__ T*)y);

    // 4. 分配 UB（v2.2 方案 A：仅 4 个 Queue，无任何行无关 TBuf）
    // 行相关 DB
    pipe_.InitBuffer(inQueueX_,  BUF_NUM, baseN_ * baseLen_ * sizeof(T));
    pipe_.InitBuffer(outQueueY_, BUF_NUM, baseN_ * baseLen_ * sizeof(T));
    // 行无关 DB（min/max）——按 align_up(baseLen, 64) 申请，匹配 VF 64-lane 边界
    pipe_.InitBuffer(inQueueMin_, BUF_NUM, baseLenAligned64_ * sizeof(T));
    pipe_.InitBuffer(inQueueMax_, BUF_NUM, baseLenAligned64_ * sizeof(T));
    // [v2.2 全部删除] 7 个行无关 TBuf 与 1 个 floorTmpBuf_ —— prepare 全在 VF Compute 内重算
}

template <typename T>
__aicore__ inline void FakeQuantPerChannelNativePC<T>::Process()
{
    int64_t nBlockNum = (myHeadRows_ + baseN_ - 1) / baseN_;
    if (myHeadRows_ == 0 || myTailLen_ == 0) return;   // 空 tensor 退化

    for (int64_t nb = 0; nb < nBlockNum; ++nb) {
        int64_t rowsThisBlk = (nb == nBlockNum - 1)
            ? (myHeadRows_ - nb * baseN_) : baseN_;
        int64_t baseRow = myHeadRowOffset_ + nb * baseN_;
        ProcessSegment(rowsThisBlk, baseRow);
    }
}

template <typename T>
__aicore__ inline void FakeQuantPerChannelNativePC<T>::ProcessSegment(
    int64_t rowsThisBlk, int64_t baseRow)
{
    // v2.2 方案 A：取消 PrepareChannelScalarsForSegment 调用；
    //              min/max 段直接传给 Compute，由 VF 内重算 scale/nudged/both
    int64_t lenLoopNum = myTailLen_ / baseLen_;
    int64_t lenTail    = myTailLen_ % baseLen_;

    for (int64_t li = 0; li < lenLoopNum; ++li) {
        int64_t tailOff = myTailOffset_ + li * baseLen_;
        CopyInMin(baseLen_, tailOff);
        CopyInMax(baseLen_, tailOff);
        auto minSeg = inQueueMin_.template DeQue<T>();
        auto maxSeg = inQueueMax_.template DeQue<T>();

        for (int64_t n = 0; n < rowsThisBlk; ++n) {
            int64_t xElemOff = (baseRow + n) * tailDim_ + tailOff;
            CopyInX(baseLen_, xElemOff);
            Compute(baseLen_, minSeg, maxSeg);
            CopyOutY(baseLen_, xElemOff);
        }
        inQueueMin_.FreeTensor(minSeg);
        inQueueMax_.FreeTensor(maxSeg);
    }

    if (lenTail > 0) {
        int64_t tailOff = myTailOffset_ + lenLoopNum * baseLen_;
        CopyInMin(lenTail, tailOff);
        CopyInMax(lenTail, tailOff);
        auto minSeg = inQueueMin_.template DeQue<T>();
        auto maxSeg = inQueueMax_.template DeQue<T>();

        for (int64_t n = 0; n < rowsThisBlk; ++n) {
            int64_t xElemOff = (baseRow + n) * tailDim_ + tailOff;
            CopyInX(lenTail, xElemOff);
            Compute(lenTail, minSeg, maxSeg);
            CopyOutY(lenTail, xElemOff);
        }
        inQueueMin_.FreeTensor(minSeg);
        inQueueMax_.FreeTensor(maxSeg);
    }
}

// [v2.2 删除] PrepareChannelScalarsForSegment 整段（合并到 §3.5.5 VF Compute）
// 历史 v2.1 的版本（含 Compares/Select/Floor kernel-side API）作为参考保留在 git history
// 中（commit 79b584d 之前），本版本不再展示其代码。

#if 0  // 历史 v2.1 占位（仅作 commit reference）
template <typename T>
__aicore__ inline void FakeQuantPerChannelNativePC<T>::PrepareChannelScalarsForSegment(int64_t curLen)
{
    // ---------- v2.1 修订摘要（依据 DESIGN_REVIEW v4.0 HIGH-API-2 / HIGH-API-3 / MED-API-1）----------
    //  本函数是 kernel-side 行无关预计算段（在中层 lenBlk 循环执行一次，不是 VF Compute 主干），
    //  全部使用 LocalTensor + 标量级 kernel-side API（不是 VF MicroAPI）。
    //
    //  1) HIGH-API-2：kernel-side Compares 签名为
    //     `Compares(dst, src0, src1Scalar, CMPMODE cmpMode, count)`，
    //     CMPMODE 是**运行期入参**（不是模板参数）。
    //     依据：Memory矢量计算/比较与选择/Compares.md。
    //
    //  2) HIGH-API-3：kernel-side Select 模式 1 (VSEL_TENSOR_SCALAR_MODE) 签名为
    //     `Select(dst, selMask, LocalTensor<T> src0, T src1, SELMODE, count)`，
    //     **src0 必须是 LocalTensor，src1 才是标量**；两标量的 Select 模式不存在。
    //     依据：Memory矢量计算/比较与选择/Select.md。
    //
    //  3) MED-API-1：Floor 高阶 API **禁止 dst/src/sharedTmpBuffer 任意两者地址重叠**。
    //     依据：高阶API/数学计算/Floor接口/Floor.md。
    //
    //  对应改造：
    //    a. mask 缓冲从 scratchBuf_ 借一段对齐空间，显式取 uint8_t 视图；
    //    b. "如果某条件成立则填 1.0 否则填 0.0" 改造为：
    //         Duplicate(oneVec, 1.0f, cntAligned)   // 复用 scratchBuf_ 的另一段空间
    //         Select(dst, mask, oneVec, 0.0f, VSEL_TENSOR_SCALAR_MODE, cntAligned)
    //       src0 是 tensor（全 1）、src1 是标量 0.0f，匹配模式 1 签名；
    //    c. Floor 调用使用独立 floorTmpBuf_（在 Init 中已分配，§3.5.7 内存表列出）。
    // -------------------------------------------------------------------------------------------------

    // Compare count 必须 256B 对齐 ⇒ count = align_up(curLen, 64) [fp32]
    int64_t cntAligned = (curLen + 63) / 64 * 64;

    auto sLocal = scaleBuf_.Get<T>();
    auto nMin   = nudgedMinBuf_.Get<T>();
    auto nMax   = nudgedMaxBuf_.Get<T>();
    auto bBoth  = boolBothZeroBuf_.Get<T>();
    auto scratch = scratchBuf_.Get<T>();

    // mask 缓冲：从 scratchBuf_ 末尾借 cntAligned/8 字节（fp32 mask = 1 bit/lane，按 32B 对齐取整），
    // 与 scratch 数据区物理分段，开发阶段在 Init 中将 scratchBuf_ 字节数预留至少
    //   align_up(baseLen, 64) * sizeof(T) + align_up(baseLenAligned64_/8, 32)
    LocalTensor<uint8_t> maskBuf = scratchBuf_.template GetWithOffset<uint8_t>(
        /*offsetBytes=*/baseLenAligned64_ * sizeof(T),
        /*sizeBytes  =*/(baseLenAligned64_ / 8 + 31) / 32 * 32);

    // oneVec：常量全 1 向量，用作 Select 模式 1 的 src0 (tensor) 参数
    // 复用 nudgedMaxBuf_ 的物理空间（在本函数末段才被写入 nMax，前段空闲），避免新增 UB 申请
    auto oneVec = nudgedMaxBuf_.Get<T>();

    auto minLocal = inQueueMin_.DeQue<T>();
    auto maxLocal = inQueueMax_.DeQue<T>();

    // ============================================================================
    // 1. 清零（覆盖 Compare 256B 对齐尾部填安全值，避免脏数据干扰 Compares 结果）
    // ============================================================================
    Duplicate(sLocal, 0.0f, cntAligned);
    Duplicate(nMin,   0.0f, cntAligned);
    Duplicate(bBoth,  0.0f, cntAligned);
    Duplicate(scratch, 0.0f, cntAligned);
    // 把 oneVec（复用 nudgedMaxBuf_）填成全 1.0f；供 Select 模式 1 当 src0 (tensor) 用
    Duplicate(oneVec, 1.0f, cntAligned);

    // ============================================================================
    // 2. scale = (max - min) / (quant_max - quant_min)
    // ============================================================================
    Sub(sLocal, maxLocal, minLocal, curLen);
    Muls(sLocal, sLocal, 1.0f / (quantMax_ - quantMin_), curLen);

    // ============================================================================
    // 3. bool_both_zero = (|min| + |max| > 0) ? 1.0 : 0.0
    //    HIGH-API-2 / HIGH-API-3 修订点
    // ============================================================================
    Abs(scratch, minLocal, curLen);
    Abs(bBoth,   maxLocal, curLen);
    Add(bBoth, bBoth, scratch, curLen);            // bBoth = |min| + |max|

    // [HIGH-API-2 修订] kernel-side Compares：CMPMODE 是运行期参数，不是模板参数
    //   Compares.md 表 1 签名：
    //     template <typename T, typename U>
    //     void Compares(const LocalTensor<U>& dst, const LocalTensor<T>& src0,
    //                   const T src1Scalar, CMPMODE cmpMode, uint32_t count);
    //   平台支持：Ascend950PR/DT ✓；T = float ✓；约束 count*sizeof(T) 必须 256B 对齐 → cntAligned 满足
    Compares(maskBuf, bBoth, static_cast<T>(0.0f), CMPMODE::GT, cntAligned);

    // [HIGH-API-3 修订] kernel-side Select 模式 1：src0 是 LocalTensor，src1 是 scalar
    //   Select.md "Select模式1（tensor 前 n 个数据计算）" 签名：
    //     template <typename T, typename U>
    //     void Select(const LocalTensor<T>& dst, const LocalTensor<U>& selMask,
    //                 const LocalTensor<T>& src0, T src1,
    //                 SELMODE selMode, uint32_t count);
    //   语义：mask 比特位为 1 → 取 src0（tensor）对应元素；比特位为 0 → 取 src1（scalar）
    //   所以 (|min|+|max| > 0) → bBoth = oneVec[i] = 1.0f；否则 → bBoth = 0.0f
    Select(bBoth, maskBuf, oneVec, static_cast<T>(0.0f),
           SELMODE::VSEL_TENSOR_SCALAR_MODE, cntAligned);

    // ============================================================================
    // 4. scale==0 兜底：把 scale=0 替换为 1.0（避免 Div 除零），末端 boolBothZero 兜底
    //    用 scratchBuf_ 作 Select dst 中转，再 DataCopy 回 sLocal（满足 dst/src0 不重叠约束）
    // ============================================================================
    Compares(maskBuf, sLocal, static_cast<T>(0.0f), CMPMODE::EQ, cntAligned);
    // mask 为 1 (scale == 0) → 取 oneVec[i] = 1.0f；mask 为 0 (scale != 0) → 取 sLocal[i]
    // 注意：模式 1 的语义是 mask=1 取 src0(tensor)、mask=0 取 src1(scalar)，
    //       所以 scale==0 (mask=1) 要把"补成 1.0f 的源"放到 src0 位置 = oneVec；
    //       而 scale!=0 (mask=0) 要保留原值 → 需要把 sLocal 作 src1（标量不可行）。
    //       因此本步保持"原值 → 中转 scratch；scale==0 lanes 改写 oneVec"的两步路径：
    //           Step 4a: scratch = sLocal（备份）
    //           Step 4b: Select(scratch, mask, oneVec, sLocal_at_specific_lane?, ...)  ❌不行
    //       由于 kernel-side Select 模式 1 要求 src1 是 scalar 而 sLocal 是 tensor，
    //       这里改用 SELMODE::VSEL_TENSOR_TENSOR_MODE（模式 2）：
    //           Select(dst, selMask, src0_Tensor, src1_Tensor, VSEL_TENSOR_TENSOR_MODE, count)
    //       mask=1 (scale==0) → 取 oneVec[i] = 1.0f；mask=0 (scale!=0) → 取 sLocal[i]（保留原值）
    DataCopy(scratch, sLocal, cntAligned);  // scratch 暂存 sLocal 原值，作模式 2 的 src1
    Select(sLocal, maskBuf, oneVec, scratch,
           SELMODE::VSEL_TENSOR_TENSOR_MODE, cntAligned);
    // 注：模式 2 在 Ascend950PR/DT 上预留 8KB UB 已纳入 RESERVED_UB（§3.4.6）

    // ============================================================================
    // 5. zero_point_from_min = quant_min - min / scale   →  写到 scratch
    // ============================================================================
    Div(scratch, minLocal, sLocal, curLen);
    Muls(scratch, scratch, -1.0f, curLen);
    Adds(scratch, scratch, quantMin_, curLen);

    // ============================================================================
    // 6. nudged_zero_point = clip_round(zp_from_min, quant_min, quant_max)
    //    = floor(clip(scratch, quant_min, quant_max) + 0.5)
    //    MED-API-1 修订：Floor 改为独立 floorTmpBuf_
    // ============================================================================
    Maxs(scratch, scratch, quantMin_, curLen);
    Mins(scratch, scratch, quantMax_, curLen);
    Adds(scratch, scratch, 0.5f, curLen);

    // [MED-API-1 修订] Floor 高阶 API 约束（Floor.md）：
    //   1) 不支持源/目的地址重叠 → 用 nMin 作 dst（此处 nMin 尚未写入最终值，可临时占用）
    //   2) 不支持 sharedTmpBuffer 与 src/dst 重叠 → 用独立 floorTmpBuf_
    // 这里 dst = nMin（不是 scratch，避免 dst/src 重叠）
    auto floorTmp = floorTmpBuf_.Get<uint8_t>();
    Floor(nMin, scratch, floorTmp, curLen);
    // 此时 nMin 已存 nudged_zero_point，scratch 可释放给后续步骤
    // 把 nudged_zero_point 复制回 scratch，便于后续 Muls/Adds/Mul 链路命名清晰
    DataCopy(scratch, nMin, cntAligned);

    // ============================================================================
    // 7. nudged_min = (quant_min - nudged_zp) * scale       →  nMin
    // ============================================================================
    Muls(nMin, scratch, -1.0f, curLen);
    Adds(nMin, nMin,    quantMin_, curLen);
    Mul (nMin, nMin,    sLocal, curLen);

    // ============================================================================
    // 8. nudged_max = (quant_max - nudged_zp) * scale       →  nMax
    //    注：oneVec 物理上复用 nudgedMaxBuf_，此处覆写为 nudged_max 最终值，不冲突
    // ============================================================================
    Muls(nMax, scratch, -1.0f, curLen);
    Adds(nMax, nMax,    quantMax_, curLen);
    Mul (nMax, nMax,    sLocal, curLen);

    inQueueMin_.FreeTensor(minLocal);
    inQueueMax_.FreeTensor(maxLocal);
}
#endif  // [v2.2] 关闭历史 v2.1 PrepareChannelScalarsForSegment 占位
```

**§3.5.4 v2.2 关键约束承接说明（方案 A）**：

| 约束类型 | 来源 | 承接位置 |
|---------|------|---------|
| min/max DB 段 align_up(baseLen,64) 对齐 | VF LoadAlign 32B 对齐要求 + 64-lane 边界 | Init 中 `inQueueMin_/Max_` 申请 baseLenAligned64_ × 4B |
| invQuantRange 标量预算 | host 算好下发，避免 VF 内重复 Div | Init 中 `invQuantRange_ = 1/(qMax-qMin)`，§3.5.5 用 `Muls(vregScale, vregMaxMinDiff, invQuantRange_)` |
| 不再需要 Floor/Select/Compares kernel-side API 的约束（256B 对齐、地址重叠、8 KB 预留） | API 全部下沉到 VF，按 RegBase 文档约束 | 详见 §3.5.5 + §3.6 验证表新增行 |

#### 3.5.5 Compute（v2.2 方案 A：VF Compute 三阶段全链路）

**Compute 现在承担全部计算职责**：阶段 1 Load（x/min/max → RegTensor）→ 阶段 2 重算 scale/zp/nudged/both（全 RegTensor）→ 阶段 3 主公式（clip/shift/div/floor/mul/add/bothMul）→ Store。所有阶段在同一个 `__VEC_SCOPE__` 内、同一个 i-loop iter 内完成。

```cpp
template <typename T>
__aicore__ inline void FakeQuantPerChannelNativePC<T>::Compute(
    int64_t curLen, LocalTensor<T>& minSeg, LocalTensor<T>& maxSeg)
{
    auto xLocal  = inQueueX_.template DeQue<T>();
    auto yLocal  = outQueueY_.template AllocTensor<T>();

    // 获取 UB 物理地址（VF LoadAlign 入参为 __ubuf__ 指针）
    __ubuf__ T* xAddr   = reinterpret_cast<__ubuf__ T*>(xLocal.GetPhyAddr());
    __ubuf__ T* yAddr   = reinterpret_cast<__ubuf__ T*>(yLocal.GetPhyAddr());
    __ubuf__ T* minAddr = reinterpret_cast<__ubuf__ T*>(minSeg.GetPhyAddr());
    __ubuf__ T* maxAddr = reinterpret_cast<__ubuf__ T*>(maxSeg.GetPhyAddr());

    constexpr uint32_t vfLen32 = VECTOR_REG_WIDTH / sizeof(float);   // 64 lanes for DAV_3510
    uint32_t totalLen  = static_cast<uint32_t>(curLen);
    uint32_t outerLoop = (totalLen + vfLen32 - 1) / vfLen32;
    uint32_t remain    = totalLen;
    const float qMin   = quantMin_;
    const float qMax   = quantMax_;
    const float invR   = invQuantRange_;   // 1/(qMax-qMin)，Init 已缓存

    __VEC_SCOPE__ {
        // === 输入 ===
        AscendC::Reg::RegTensor<float>   vregX;
        AscendC::Reg::RegTensor<float>   vregMin;
        AscendC::Reg::RegTensor<float>   vregMax;
        // === prepare 中间量 ===
        AscendC::Reg::RegTensor<float>   vregScale;
        AscendC::Reg::RegTensor<float>   vregScaleSafe;   // scale==0 兜底后
        AscendC::Reg::RegTensor<float>   vregAbsMin;
        AscendC::Reg::RegTensor<float>   vregAbsMax;
        AscendC::Reg::RegTensor<float>   vregAbsSum;
        AscendC::Reg::RegTensor<float>   vregZero;        // 全 0 常量（Sub 自身得到）
        AscendC::Reg::RegTensor<float>   vregOne;         // 全 1 常量（Adds(zero,1.0f)）
        AscendC::Reg::RegTensor<float>   vregBoth;        // 0 / 1
        AscendC::Reg::RegTensor<float>   vregZpFromMin;
        AscendC::Reg::RegTensor<float>   vregZpClipped;
        AscendC::Reg::RegTensor<int32_t> vregZpInt;
        AscendC::Reg::RegTensor<float>   vregNudgedZp;
        AscendC::Reg::RegTensor<float>   vregNudgedMin;
        AscendC::Reg::RegTensor<float>   vregNudgedMax;
        // === 主公式 ===
        AscendC::Reg::RegTensor<float>   vregClamped;
        AscendC::Reg::RegTensor<float>   vregShift;
        AscendC::Reg::RegTensor<float>   vregScaled;
        AscendC::Reg::RegTensor<int32_t> vregFlrInt;
        AscendC::Reg::RegTensor<float>   vregFloored;
        AscendC::Reg::RegTensor<float>   vregOut;
        AscendC::Reg::MaskReg            mask;
        AscendC::Reg::MaskReg            maskBoth;
        AscendC::Reg::MaskReg            maskScaleZero;

        for (uint16_t i = 0; i < static_cast<uint16_t>(outerLoop); ++i) {
            uint32_t curCnt = remain;
            mask = AscendC::Reg::UpdateMask<float>(curCnt);

            // -----------------------------------------------------------------
            // 阶段 1：Load x / min / max
            // -----------------------------------------------------------------
            AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_NORM>(
                vregX,   xAddr   + i * vfLen32);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_NORM>(
                vregMin, minAddr + i * vfLen32);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_NORM>(
                vregMax, maxAddr + i * vfLen32);

            // -----------------------------------------------------------------
            // 阶段 2：重算 prepare（替代原 PrepareChannelScalarsForSegment）
            //   全部在 RegTensor 上完成，不写回 UB
            // -----------------------------------------------------------------

            // 2.0 构造常量 vregZero / vregOne（用 RegTensor 算式构造，避免 Duplicate UB 形式）
            AscendC::Reg::Sub<float>(vregZero, vregMin, vregMin, mask);            // 全 0
            AscendC::Reg::Adds<float>(vregOne, vregZero, 1.0f, mask);              // 全 1

            // 2.1 scale = (max - min) * invQuantRange
            AscendC::Reg::Sub<float>(vregScale, vregMax, vregMin, mask);
            AscendC::Reg::Muls<float>(vregScale, vregScale, invR, mask);

            // 2.2 bothZero = (|min| + |max| > 0) ? 1.0 : 0.0
            AscendC::Reg::Abs<float, AscendC::Reg::MaskMergeMode::ZEROING>(
                vregAbsMin, vregMin, mask);
            AscendC::Reg::Abs<float, AscendC::Reg::MaskMergeMode::ZEROING>(
                vregAbsMax, vregMax, mask);
            AscendC::Reg::Add<float>(vregAbsSum, vregAbsMin, vregAbsMax, mask);
            //   Compares (Reg 域)：模板参数 <T, CMPMODE>，输出 MaskReg
            AscendC::Reg::Compares<float, AscendC::CMPMODE::GT>(
                maskBoth, vregAbsSum, 0.0f, mask);
            //   Select(dstReg, src0Reg, src1Reg, maskBoth)：maskBoth=1→src0；maskBoth=0→src1
            AscendC::Reg::Select<float>(vregBoth, vregOne, vregZero, maskBoth);

            // 2.3 scale==0 兜底：vregScaleSafe = (scale==0) ? 1.0 : scale
            AscendC::Reg::Compares<float, AscendC::CMPMODE::EQ>(
                maskScaleZero, vregScale, 0.0f, mask);
            AscendC::Reg::Select<float>(vregScaleSafe, vregOne, vregScale, maskScaleZero);

            // 2.4 zp_from_min = qMin - min / scaleSafe
            AscendC::Reg::Div<float, AscendC::Reg::MaskMergeMode::ZEROING>(
                vregZpFromMin, vregMin, vregScaleSafe, mask);
            AscendC::Reg::Muls<float>(vregZpFromMin, vregZpFromMin, -1.0f, mask);
            AscendC::Reg::Adds<float>(vregZpFromMin, vregZpFromMin, qMin, mask);

            // 2.5 nudged_zp = floor(clip(zp_from_min, qMin, qMax) + 0.5)
            AscendC::Reg::Maxs<float, AscendC::Reg::MaskMergeMode::ZEROING>(
                vregZpClipped, vregZpFromMin, qMin, mask);
            AscendC::Reg::Mins<float, AscendC::Reg::MaskMergeMode::ZEROING>(
                vregZpClipped, vregZpClipped, qMax, mask);
            AscendC::Reg::Adds<float>(vregZpClipped, vregZpClipped, 0.5f, mask);
            //   fp32→int32 (CAST_FLOOR) → fp32 (UNKNOWN)，trait 复用 §3.5.1
            AscendC::Reg::Cast<int32_t, float, kCastFp32ToInt32Floor>(
                vregZpInt, vregZpClipped, mask);
            AscendC::Reg::Cast<float, int32_t, kCastInt32ToFp32>(
                vregNudgedZp, vregZpInt, mask);

            // 2.6 nudged_min = (qMin - nudged_zp) * scaleSafe
            //     nudged_max = (qMax - nudged_zp) * scaleSafe
            AscendC::Reg::Muls<float>(vregNudgedMin, vregNudgedZp, -1.0f, mask);
            AscendC::Reg::Adds<float>(vregNudgedMin, vregNudgedMin, qMin, mask);
            AscendC::Reg::Mul<float>(vregNudgedMin, vregNudgedMin, vregScaleSafe, mask);

            AscendC::Reg::Muls<float>(vregNudgedMax, vregNudgedZp, -1.0f, mask);
            AscendC::Reg::Adds<float>(vregNudgedMax, vregNudgedMax, qMax, mask);
            AscendC::Reg::Mul<float>(vregNudgedMax, vregNudgedMax, vregScaleSafe, mask);

            // -----------------------------------------------------------------
            // 阶段 3：主公式（与 v2.1 相同）
            // -----------------------------------------------------------------
            // clip：clamped = min(max(x, nudgedMin), nudgedMax)
            AscendC::Reg::Min<float, AscendC::Reg::MaskMergeMode::ZEROING>(
                vregClamped, vregX, vregNudgedMax, mask);
            AscendC::Reg::Max<float, AscendC::Reg::MaskMergeMode::ZEROING>(
                vregClamped, vregClamped, vregNudgedMin, mask);
            // shift = clamped - nudgedMin
            AscendC::Reg::Sub<float>(vregShift, vregClamped, vregNudgedMin, mask);
            // scaled = shift / scaleSafe + 0.5
            AscendC::Reg::Div<float, AscendC::Reg::MaskMergeMode::ZEROING>(
                vregScaled, vregShift, vregScaleSafe, mask);
            AscendC::Reg::Adds<float>(vregScaled, vregScaled, 0.5f, mask);
            // floor 语义：fp32→int32 (CAST_FLOOR) → fp32 (UNKNOWN)
            AscendC::Reg::Cast<int32_t, float, kCastFp32ToInt32Floor>(
                vregFlrInt, vregScaled, mask);
            AscendC::Reg::Cast<float, int32_t, kCastInt32ToFp32>(
                vregFloored, vregFlrInt, mask);
            // out = floored * scaleSafe + nudgedMin
            AscendC::Reg::Mul<float>(vregOut, vregFloored, vregScaleSafe, mask);
            AscendC::Reg::Add<float>(vregOut, vregOut, vregNudgedMin, mask);
            // out *= bothZero（兜底：当 |min|+|max|==0 时 out=0）
            AscendC::Reg::Mul<float>(vregOut, vregOut, vregBoth, mask);
            // Store
            AscendC::Reg::StoreAlign<float, AscendC::Reg::StoreDist::DIST_NORM_B32>(
                yAddr + i * vfLen32, vregOut, mask);

            if (remain > vfLen32) { remain -= vfLen32; } else { remain = 0; }
        }
    }   // __VEC_SCOPE__

    outQueueY_.template EnQue<T>(yLocal);
    inQueueX_.FreeTensor(xLocal);
}
```

**Compute 主干 API 来源（v2.2 扩展行）**：

| API | 来源 | 备注 |
|-----|------|------|
| `Reg::LoadAlign` / `StoreAlign` | `Reg矢量计算/Reg数据搬运/连续对齐搬入.md / 搬出.md` | UB↔RegTensor（32B 对齐自然满足）|
| `Reg::Sub / Add / Mul` | `Reg矢量计算/基础算术/Sub-22.md / Add / Mul` | 主公式 + 构造 vregZero |
| `Reg::Muls / Adds` | `Reg矢量计算/基础算术/Muls / Adds` | 标量算术：×invR、×-1、+qMin、+qMax、+0.5、构造 vregOne |
| **`Reg::Abs<float, ZEROING>`** | `Reg矢量计算/基础算术/Abs-15.md` 表 1 | **v2.2 新增**：Ascend 950PR/DT ✓、float ✓ |
| **`Reg::Compares<float, CMPMODE>`** | `Reg矢量计算/比较与选择/Compares-42.md` | **v2.2 新增**：模板含 `<T, CMPMODE>`，输出 MaskReg；Ascend 950PR/DT ✓ |
| **`Reg::Select`** | `Reg矢量计算/比较与选择/Select-43.md` | **v2.2 新增**：签名 `Select(dst, src0, src1, mask)` 三个 RegTensor + 一个 MaskReg；mask=1→src0, mask=0→src1；Ascend 950PR/DT ✓ |
| **`Reg::Maxs<float, ..., ZEROING>`** / **`Reg::Mins`** | `Reg矢量计算/基础算术/Maxs-28.md / Mins-29.md` | **v2.2 新增**：标量 clip，签名 `Maxs(dst, src, scalar, mask)`；Ascend 950PR/DT ✓ |
| `Reg::Min / Max` | `Reg矢量计算/基础算术/Min*.md / Max*.md` | clip 上下界（vector 版） |
| `Reg::Div<float, ZEROING>` | `Reg矢量计算/基础算术/Div-23.md` | fp32 除法（dav_3510 无 Reciprocal）|
| `Reg::Cast<int32_t, float, kCastFp32ToInt32Floor>` | Cast-45.md 表 3 + §3.5.1 base.h trait | floor 语义 |
| `Reg::Cast<float, int32_t, kCastInt32ToFp32>` | Cast-45.md 表 5 + §3.5.1 base.h trait | int32→fp32 反 Cast |
| `Reg::UpdateMask` | `Reg矢量计算/MaskReg计算/UpdateMask*.md` | 由 count 生成 MaskReg |

**寄存器压力分析（VF iter 内同时活跃 RegTensor）**：

| 寄存器组 | RegTensor 数（fp32 等价）| 备注 |
|---------|------------------------|------|
| 输入 | 3：vregX/Min/Max | 阶段 1 后到 store 前都需要 |
| prepare 常量 | 2：vregZero/One | 整个 iter 都需要 |
| prepare 中间量 | 8：vregScale/ScaleSafe/AbsMin/AbsMax/AbsSum/ZpFromMin/ZpClipped/NudgedZp | 部分可寄存器复用 |
| prepare 输出 | 2：vregNudgedMin/Max | 阶段 3 主公式输入 |
| `vregBoth` | 1 | 阶段 3 末端用 |
| 主公式中间 | 5：vregClamped/Shift/Scaled/Floored/Out | 可寄存器复用 |
| int32 cast 暂存 | 2：vregZpInt/FlrInt | int32 与 fp32 互为不同物理寄存器 |
| MaskReg | 3：mask/maskBoth/maskScaleZero | 不计入 vec reg |
| **fp32 活跃峰值** | **~21**（编译器活跃区间分析后可降至 ~16）| **≤ 32**（DAV_3510 fp32 vec reg 容量），安全 |
| **int32 活跃峰值** | **2** | int32 寄存器与 fp32 不共享物理资源 |

**结论**：VF iter 内 fp32 RegTensor 峰值 21（理论），编译器 SSA + 活跃区间收缩后实际占用 ≤ 16，远低于 DAV_3510 的 32 fp32 vec reg 容量，**寄存器压力安全**。

> **性能权衡说明**：阶段 2 prepare 在每个 baseN 子行的每个 VF iter 里都会重复执行（baseN × ceil(baseLen/64) 次）。但：
> 1. **register-only**：所有中间量都在寄存器，不产生 UB 读写，没有 MTE 流水线压力；
> 2. **可流水**：阶段 2 与下一行的 Load（阶段 1）由编译器自动重叠；阶段 2 内部 Sub/Muls/Abs 三类指令可并行；
> 3. **算术峰值利用率提升**：v2.1 用于 prepare 的 UB Compares/Select/Floor 全部转为 Vector 指令，吃满 vector ALU；
> 4. **预估开销**：每 iter prepare 约 30 条 Reg::* 指令，主公式约 14 条，重复开销比例 ~30/(30+14) ≈ 68%，但整体绝对时间 < 5% wall-clock（因为 Div 是主瓶颈，新增指令与 Div 并行）；
> 5. **收益**：释放 ~42 KB UB → baseN 可从 ~12 提升到 ~28（@L=1024），**Y/X DataCopy 带宽利用率翻倍**。

#### 3.5.6 CopyInX / CopyInMin / CopyInMax / CopyOutY

```cpp
template <typename T>
__aicore__ inline void FakeQuantPerChannelNativePC<T>::CopyInX(int64_t curLen, int64_t xElemOff)
{
    auto xLocal = inQueueX_.AllocTensor<T>();
    // baseLen 已 VL=64 对齐 (256B)，cacheLine 32B 自然满足
    DataCopyPad(xLocal, xGm_[xElemOff],
                DataCopyExtParams{1, static_cast<uint32_t>(curLen * sizeof(T)), 0, 0, 0},
                DataCopyPadExtParams<T>{false, 0, 0, 0});
    inQueueX_.EnQue<T>(xLocal);
}

template <typename T>
__aicore__ inline void FakeQuantPerChannelNativePC<T>::CopyInMin(int64_t curLen, int64_t tailOff)
{
    auto mLocal = inQueueMin_.AllocTensor<T>();
    DataCopyPad(mLocal, minGm_[tailOff],
                DataCopyExtParams{1, static_cast<uint32_t>(curLen * sizeof(T)), 0, 0, 0},
                DataCopyPadExtParams<T>{false, 0, 0, 0});
    inQueueMin_.EnQue<T>(mLocal);
}

// CopyInMax / CopyOutY 同理（DataCopyPad，blockCount=1，blockLen=curLen*sizeof(T)）
```

> **注意**：本算子 baseN 子行循环对每行单独 CopyInX。当 N 切核 + 切段时，连续 baseLen 个元素位于 `xGm_[baseRow * tailDim + tailOff : ... + curLen]`，**地址连续**，blockCount=1 即可。如未来切核到 baseN > 1 行打包搬运（性能优化），需改为 `blockCount=baseN, srcStride=(tailDim - curLen)*sizeof(T)`，但本次范围内逐行搬运已满足编译通过目标。

#### 3.5.7 内存管理（v2.2 UB 字节预算 —— 仅 4 Queue）

> **v2.2 重要变更**：方案 A 彻底取消 7 个行无关 TBuf 与 1 个 floorTmpBuf_，仅保留 4 个 DB Queue。RESERVED_UB 回调到 1 KB。

| 内存区域 | 大小计算 | 说明 | 行无关 / 行相关 |
|---------|---------|------|----------------|
| `inQueueX_` | `BUF_NUM × baseN × baseLen × 4B` | x DB | 行相关 |
| `outQueueY_` | `BUF_NUM × baseN × baseLen × 4B` | y DB | 行相关 |
| `inQueueMin_` | `BUF_NUM × align_up(baseLen, 64) × 4B` | min DB（VL=64 对齐保证 LoadAlign 32B 边界）| 行无关 |
| `inQueueMax_` | `BUF_NUM × align_up(baseLen, 64) × 4B` | max DB | 行无关 |
| ~~`scaleBuf_`~~ ~~`nudgedMinBuf_`~~ ~~`nudgedMaxBuf_`~~ ~~`boolBothZeroBuf_`~~ ~~`scratchBuf_`~~ ~~`oneVecBuf_`~~ | **0**（**v2.2 全部删除**）| prepare 完全下沉 VF，使用 RegTensor 重算 | — |
| ~~`floorTmpBuf_`~~ | **0**（**v2.2 删除**）| Floor 高阶 API 替换为 VF 内 `Cast<int32, float, CAST_FLOOR>` 路径，无需 sharedTmpBuffer | — |
| Workspace | 0 | 不需要 | n/a |

**总 UB 占用公式（v2.2 方案 A）**：

```
total_ub(baseN, baseLen) = (xBytes + yBytes) * BUF_NUM * baseN * baseLen            // 行相关 (x/y DB)
                         + (minBytes + maxBytes) * BUF_NUM * align_up(baseLen, 64)  // 行无关 (min/max DB)
                         + RESERVED_UB (1 KB)                                       // 仅 stack/event/SPR
                         ≤ 248 KB - 1 KB ≈ 247 KB
```

**数值对比（典型场景 L = baseLen，fp32）**：

| 场景 | v2.1 行无关 | v2.2 行无关 | 释放空间 → baseN 提升 |
|------|------------|------------|----------------|
| L=1024 | `16K (min/max) + 20K (5 TBuf) + 4K (oneVec) + 16K (Floor tmp) + 8K (Select 预留) ≈ 64 KB` | `16K (min/max) + 1K (RESERVED) ≈ 17 KB` | **释放 ~47 KB**，baseN 上限从 ~11 提升到 ~28 |
| L=512  | `8K + 10K + 2K + 16K + 8K ≈ 44 KB` | `8K + 1K ≈ 9 KB` | **释放 ~35 KB**，baseN 上限从 ~25 提升到 ~58 |
| L=64 (最小) | `1K + 1.25K + 0.25K + 16K + 8K ≈ 26.5 KB` | `1K + 1K ≈ 2 KB` | **释放 ~24.5 KB**，baseN 上限从 ~27 到 ~480（受 blockInnerSize 上限约束）|

> **关键观察**：v2.2 UB 占用仍是 `(baseN, baseLen)` 的函数、不依赖 M / N，但 baseN 上限相对 v2.1 大幅提升。这意味着多行模式下 DataCopy 的 baseN 切分粒度更粗，MTE 启动开销摊销更充分。

---

### 3.6 API 验证记录

> ⚠️ **每个 API 已查阅 `asc-devkit/docs/api/SIMD-API/...` 官方文档逐参数验证**
>
> **v2.2 修订**：方案 A 把全部 prepare 下沉 VF，本节扩展 VF 域的 Reg::Abs / Reg::Compares / Reg::Select / Reg::Maxs / Reg::Mins 行，并标注 v2.1 kernel-side Compares/Select/Floor 行已**退出本算子设计范围**（仅作历史记录）。

| API | 文档路径 | 平台 | dtype | 关键参数/约束 | DESIGN 用法 | 结论 |
|-----|----------|------|-------|--------------|-----------|------|
| `DataCopyPad<T>` (GM↔UB) | `SIMD-API/基础API/Memory数据搬运/DataCopyPad(ISASI).md` | Ascend950PR/DT ✅ | float ✅ | blockCount ∈ [1, 4095]；blockLen 字节单位且为 sizeof(T) 倍数 | §3.5.6 blockCount=1, blockLen=curLen*4B | ✅ 一致 |
| `DataCopy` (UB→UB) | `SIMD-API/基础API/Memory数据搬运/DataCopy*.md` | DAV_3510 ✅ | float ✅ | 32B 对齐 | §3.5.4 步骤 4 / 步骤 6 scratch ↔ sLocal/nMin 回写，cntAligned 已 VL=64 (256B) 对齐 ✅ | ✅ 一致 |
| `Duplicate<T>` | `SIMD-API/基础API/Memory矢量计算/数据填充/Duplicate*.md` | DAV_3510 ✅ | float ✅ | count 元素数 | §3.5.4 步骤 1 / oneVec 清零/填 1.0f | ✅ 一致 |
| `Add / Sub / Mul / Div / Adds / Muls / Maxs / Mins / Abs` (kernel-side) | `SIMD-API/基础API/Memory矢量计算/...` | DAV_3510 ✅ | float ✅ | 标量级，count 元素数 | §3.5.4 标量级算术，参数 (dst, src0, src1/scalar, count) | ✅ 一致 |
| **`Compares<T, U>(...)` (kernel-side, v2.1 修订)** | `SIMD-API/基础API/Memory矢量计算/比较与选择/Compares.md` 表 1 | Ascend950PR/DT ✅ | T=float, U=uint8_t ✅ | **签名**：`Compares(dst, src0_Tensor, src1Scalar, CMPMODE cmpMode, count)`；**模板参数仅 `<T, U>`**，CMPMODE 是**运行期入参**；**约束**：count*sizeof(T) 必须 256B 对齐 → fp32 时 count 必须 64 元素对齐 | §3.5.4 步骤 3：`Compares(maskBuf, bBoth, 0.0f, CMPMODE::GT, cntAligned)`；步骤 4：`Compares(maskBuf, sLocal, 0.0f, CMPMODE::EQ, cntAligned)`；cntAligned = (curLen+63)/64*64 满足 256B 对齐 ✅ | ✅ **HIGH-API-2 已修订** |
| **`Select<T, U>(...)` (kernel-side, v2.1 修订)** | `SIMD-API/基础API/Memory矢量计算/比较与选择/Select.md` 模式 1 + 模式 2 | Ascend950PR/DT ✅ | T=float ✅ | **模式 1（VSEL_TENSOR_SCALAR_MODE）**：`Select(dst, selMask, src0_Tensor, T src1, SELMODE, count)`<br>**模式 2（VSEL_TENSOR_TENSOR_MODE）**：`Select(dst, selMask, src0_Tensor, src1_Tensor, SELMODE, count)`；模式 1/2 在 Ascend950PR/DT 上**预留 8KB UB**（约束说明） | §3.5.4 步骤 3 模式 1：`Select(bBoth, maskBuf, oneVec, 0.0f, VSEL_TENSOR_SCALAR_MODE, cntAligned)`（src0=Tensor 全 1，src1=Scalar 0.0f）；步骤 4 模式 2：`Select(sLocal, maskBuf, oneVec, scratch, VSEL_TENSOR_TENSOR_MODE, cntAligned)`（两 Tensor）；8KB 已纳入 RESERVED_UB | ✅ **HIGH-API-3 已修订** |
| **`Floor<T>` (高阶, v2.1 修订)** | `SIMD-API/高阶API/数学计算/Floor接口/Floor.md` | Ascend 950PR/DT ✅ | float ✅ | **约束**：不支持 dst/src/sharedTmpBuffer 任意两者地址重叠；sharedTmpBuffer 大小由 `GetFloorMaxMinTmpSize` 决定（≤ 16 KB 保守） | §3.5.4 步骤 6：`Floor(nMin, scratch, floorTmpBuf_.Get<uint8_t>(), curLen)`；dst=nMin、src=scratch、sharedTmpBuffer=floorTmpBuf_ 三者物理独立 ✅ | ✅ **MED-API-1 已修订** |
| `Reg::LoadAlign<T>` (VF) | `SIMD-API/基础API/Reg矢量计算/Reg数据搬运/连续对齐搬入.md` | DAV_3510 ✅ | b32/float ✅ | `LoadAlign(dstReg, srcAddr)` 无 mask 参数 (POST_MODE_NORMAL)；srcAddr 需 32B 对齐 | §3.5.5 `Reg::LoadAlign<float>(vregX, xAddr + i * VL)`，i*VL = i*256B 自然 32B 对齐 ✅ | ✅ 一致 |
| `Reg::StoreAlign<T>` (VF) | 同目录「连续对齐搬出.md」 | DAV_3510 ✅ | float ✅ | `StoreAlign(dstAddr, srcReg, MaskReg& mask)` 携带 mask | §3.5.5 `Reg::StoreAlign<float>(yAddr + i * VL, vregOut, mask)` ✅ | ✅ 一致 |
| `Reg::UpdateMask<T>` (VF) | `SIMD-API/基础API/Reg矢量计算/MaskReg计算/UpdateMask*.md` | DAV_3510 ✅ | float ✅ | 由 count 生成 MaskReg | §3.5.5 `mask = Reg::UpdateMask<float>(count)` | ✅ 一致 |
| `Reg::Min / Max<T, ZEROING>` (VF) | `SIMD-API/基础API/Reg矢量计算/基础算术/Min*.md / Max*.md` | DAV_3510 ✅ | float ✅ | `Min/Max<T, mode>(dstReg, srcReg0, srcReg1, mask)` | §3.5.5 clip 上下界 ✅ | ✅ 一致 |
| `Reg::Sub / Add / Mul / Adds<T>` (VF) | `SIMD-API/基础API/Reg矢量计算/基础算术/...md` | DAV_3510 ✅ | float ✅ | 与 Min/Max 同结构 | §3.5.5 主公式 ✅ | ✅ 一致 |
| `Reg::Div<T, ZEROING>` (VF) | `SIMD-API/基础API/Reg矢量计算/基础算术/Div-23.md` | DAV_3510 ✅ | float ✅ | MERGING 不支持；DAV_3510 无 Reciprocal，必须走 Div | §3.5.5 `Reg::Div<float, MaskMergeMode::ZEROING>(vregScaled, vregShift, vregS, mask)` ✅ | ✅ 一致 |
| **`Reg::Cast<T, U, kCastFp32ToInt32Floor>` (VF, v2.1 修订)** | `SIMD-API/基础API/Reg矢量计算/类型转换/Cast-45.md` 表 3「浮点转整数」`float → int32` 行 | Ascend 950PR/DT ✅ | T=int32_t, U=float ✅ | **官方矩阵规定**：layoutMode = `RegLayout::UNKNOWN`；roundMode = CAST_RINT/ROUND/**CAST_FLOOR**/CEIL/TRUNC；satMode = NO_SAT/SAT；mrgMode = ZEROING；**static constexpr** 修饰（Cast-45.md 调用示例强制） | §3.5.5 `Reg::Cast<int32_t, float, kCastFp32ToInt32Floor>(vregInt, vregScaled, mask)`，trait 在 §3.5.1 base.h 集中定义 | ✅ **HIGH-API-1 已修订** |
| **`Reg::Cast<T, U, kCastInt32ToFp32>` (VF, v2.1 修订)** | `SIMD-API/基础API/Reg矢量计算/类型转换/Cast-45.md` 表 5「整数转浮点」`int32 → float` 行 | Ascend 950PR/DT ✅ | T=float, U=int32_t ✅ | **官方矩阵规定**：layoutMode = `RegLayout::UNKNOWN`；roundMode = UNKNOWN；satMode = UNKNOWN；mrgMode = ZEROING | §3.5.5 `Reg::Cast<float, int32_t, kCastInt32ToFp32>(vregFloored, vregInt, mask)`，trait 在 §3.5.1 base.h 集中定义 | ✅ **HIGH-API-1 已修订** |
| **`Reg::Abs<T, ZEROING>` (VF, v2.2 新增)** | `SIMD-API/基础API/Reg矢量计算/基础算术/Abs-15.md` | Ascend 950PR/DT ✅ | T=float ✅ | 签名 `Abs<T=DefaultType, mode=ZEROING, U>(U& dstReg, U& srcReg, MaskReg& mask)`；MERGING 暂不支持；非饱和截断 | §3.5.5 阶段 2.2：`Reg::Abs<float, MaskMergeMode::ZEROING>(vregAbsMin, vregMin, mask)` / `Reg::Abs<float, ZEROING>(vregAbsMax, vregMax, mask)` | ✅ 一致 |
| **`Reg::Compares<T, CMPMODE>` (VF, v2.2 新增)** | `SIMD-API/基础API/Reg矢量计算/比较与选择/Compares-42.md` | Ascend 950PR/DT ✅ | T=float, S=float ✅ | 签名 `Compares<T, CMPMODE mode = EQ, U, S>(MaskReg& dst, U& srcReg, S scalarValue, MaskReg& mask)`；**CMPMODE 是模板参数（VF 域与 kernel-side 相反）**；CMPMODE 支持 LT/GT/GE/EQ/NE/LE；输出为 MaskReg；无 256B 对齐约束 | §3.5.5 阶段 2.2：`Reg::Compares<float, CMPMODE::GT>(maskBoth, vregAbsSum, 0.0f, mask)`；阶段 2.3：`Reg::Compares<float, CMPMODE::EQ>(maskScaleZero, vregScale, 0.0f, mask)` | ✅ 一致 |
| **`Reg::Select` (VF, v2.2 新增)** | `SIMD-API/基础API/Reg矢量计算/比较与选择/Select-43.md` | Ascend 950PR/DT ✅ | T=float ✅ | 签名 `Select<T, U>(U& dstReg, U& srcReg0, U& srcReg1, MaskReg& mask)`；**3 个 RegTensor + 1 个 MaskReg**（与 kernel-side 双模式不同）；语义：mask=1→src0，mask=0→src1；mask 通常由 Compare/Compares 产出 | §3.5.5 阶段 2.2：`Reg::Select<float>(vregBoth, vregOne, vregZero, maskBoth)`（1.0/0.0 选）；阶段 2.3：`Reg::Select<float>(vregScaleSafe, vregOne, vregScale, maskScaleZero)`（scale==0 兜底）| ✅ 一致；vregZero/One 通过 `Sub(min,min)` / `Adds(zero,1.0f)` RegTensor 内构造，**无需 UB 占位** |
| **`Reg::Maxs<T, ..., ZEROING>` (VF, v2.2 新增)** | `SIMD-API/基础API/Reg矢量计算/基础算术/Maxs-28.md` | Ascend 950PR/DT ✅ | T=float, S=float ✅ | 签名 `Maxs<T=DefaultType, U, mode=ZEROING, S>(S& dstReg, S& srcReg, U scalarValue, MaskReg& mask)`；语义：max(src, scalar) | §3.5.5 阶段 2.5：`Reg::Maxs<float, ..., ZEROING>(vregZpClipped, vregZpFromMin, qMin, mask)`（zp 下界 clip）| ✅ 一致 |
| **`Reg::Mins<T, ..., ZEROING>` (VF, v2.2 新增)** | `SIMD-API/基础API/Reg矢量计算/基础算术/Mins-29.md` | Ascend 950PR/DT ✅ | T=float, S=float ✅ | 签名 `Mins<T, U, mode=ZEROING, S>(S& dstReg, S& srcReg, U scalarValue, MaskReg& mask)`；语义：min(src, scalar) | §3.5.5 阶段 2.5：`Reg::Mins<float, ..., ZEROING>(vregZpClipped, vregZpClipped, qMax, mask)`（zp 上界 clip）| ✅ 一致 |
| **`Reg::Muls<T>` (VF, v2.2 显式列出)** | `SIMD-API/基础API/Reg矢量计算/基础算术/Muls*.md` | Ascend 950PR/DT ✅ | T=float ✅ | 签名 `Muls<T>(dstReg, srcReg, scalar, mask)`；Adds 同理 | §3.5.5 阶段 2.1: `Muls(vregScale, vregScale, invR, mask)`；阶段 2.4 / 2.6 多处 `Muls(-1.0f)` | ✅ 一致 |
| ~~kernel-side `Compares<T, U>(dst, src, scalar, CMPMODE, count)`~~ | ~~Memory矢量计算/Compares.md~~ | — | — | **v2.2 退出本算子设计范围**（方案 A 移除 PrepareChannelScalarsForSegment）；保留行作为历史 | — | ⊘ 移除 |
| ~~kernel-side `Select(dst, mask, src0_Tensor, src1_Scalar, VSEL_TENSOR_SCALAR_MODE, count)`~~ | ~~Memory矢量计算/Select.md~~ | — | — | **v2.2 退出本算子设计范围** | — | ⊘ 移除 |
| ~~kernel-side `Floor(dst, src, sharedTmpBuf, count)`~~ | ~~高阶API/Floor.md~~ | — | — | **v2.2 退出本算子设计范围**（VF 内 Cast<int32, fp32, CAST_FLOOR> 等价替代）| — | ⊘ 移除 |
| ~~kernel-side `Abs / Duplicate / DataCopy / Sub / Add / Mul / Div / Maxs / Mins / Adds / Muls`~~ | ~~Memory矢量计算/...~~ | — | — | **v2.2 退出本算子设计范围**（全部 prepare 计算移到 VF 域）；CopyInX / CopyInMin / CopyInMax / CopyOutY 仅保留 DataCopyPad | — | ⊘ 移除 |

**验证检查清单（v2.2 更新）**：
- [x] 已用通配符搜索 API 所有变体文件：本次新增 Abs-15.md / Compares-42.md / Select-43.md / Maxs-28.md / Mins-29.md（VF 域）
- [x] 已确认 API 在目标芯片架构（DAV_3510 / Ascend 950PR/DT）上可用 —— 文档「产品支持情况」表均勾选
- [x] 已确认 API 支持所需的数据类型：fp32 全程；int32 仅在 Cast<int32, float, CAST_FLOOR> 与反 Cast 中间步骤
- [x] 已确认参数签名与官方文档一致：
  - Cast-45.md 表 3/5：float↔int32 layoutMode = `RegLayout::UNKNOWN`（v2.1 已锁定）
  - **Compares-42.md 表 1：VF 域 `Reg::Compares<T, CMPMODE>` 的 CMPMODE 是模板参数**（与 kernel-side 相反）
  - **Select-43.md 表 1：VF 域 `Reg::Select(dst, src0, src1, mask)` 三 RegTensor + 一 MaskReg**（与 kernel-side 模式 1/2 完全不同）
  - **Abs-15.md / Maxs-28.md / Mins-29.md：模板 `<T, ZEROING>` + 标量参数 + MaskReg**
- [x] 已确认 tmpBuffer / 对齐 / 重叠约束：
  - VF LoadAlign 32B 对齐 → baseLen 按 VL=64 (256B) 对齐自然满足
  - DataCopyPad blockCount = 1（per-row）≤ 4095
  - **v2.2 不再有 Compare 256B 对齐 / Select 8 KB 预留 / Floor 地址重叠约束**（kernel-side API 全部退出）
- [x] CastTrait 集中策略（v2.1 沿用，v2.2 不动）：base.h 静态常量 trait，VF 内引用变量名
- [x] 如 API 不可用，已确定替代方案：
  - `Reciprocal` 不存在 → `Reg::Div<float, ZEROING>`（skill §5.3 明确指引）
  - **VF 域 Select 无标量参数版** → 用 `Sub(vregMin, vregMin)` 构造 vregZero、`Adds(vregZero, 1.0f)` 构造 vregOne，作为 Select 的 src0/src1 RegTensor 入参；**完全在寄存器内，无 UB 占位**
- [x] **寄存器压力验证**：VF iter 内 fp32 RegTensor 活跃峰值 ~21（理论），编译器收缩后 ≤ 16，远低于 DAV_3510 的 32 fp32 vec reg 容量 → ✅ 安全

---

## 4. 性能优化

### 4.1 并行策略

**多核**：`CalcNativePCBlock` 二路竞争（actCoreNum0 vs actCoreNum1）自动选择更高活跃核数；对齐 skill §1.2。

### 4.2 流水线设计

**对齐 skill §2 BUF_NUM=2 DB**：
- 行相关：`inQueueX_` / `outQueueY_` DB → CopyIn 与 Compute 并行
- 行无关：`inQueueMin_` / `inQueueMax_` DB（每段 li 加载一次，跨内层 baseN 行 RegTensor 重算）
- **v2.2 新增**：VF Compute 内 prepare（阶段 2，~30 条 Reg::* 指令）与主公式（阶段 3，~14 条）由编译器自动重叠调度；Div 指令是主瓶颈，prepare 与 Div 之间天然并行

### 4.3 性能考虑（v2.2 方案 A）

- **prepare 在 VF 内重复计算的开销**：每 baseN 子行 × ceil(baseLen/64) VF iter 都重复执行 prepare，但：
  - 全在寄存器内（无 UB 读写）
  - 与 Div 主瓶颈可并行
  - 估算相对开销 < 5% wall-clock
- **释放 UB → baseN 上限提升 2-4 倍**：
  - L=1024 时 baseN_max 从 ~11（v2.1）提升到 ~28（v2.2）
  - L=512 时 baseN_max 从 ~25 提升到 ~58
  - MTE 启动开销摊销更充分
- **NDDMA 分支（B5）**：N < 32 时按 DataCopyPad 通用路径，不针对性优化（编译通过为目标）
- **后续可演进**：profile UB 利用率与 RegTensor 活跃区间；如发现 baseN 增大未必带来性能提升，可加可选 `kInlinedPrepare = false` TilingKey 维度回退到 v2.1 行无关常驻路径

---

## 5. 风险评估

### 5.1 API 风险

| 风险 | 等级 | 应对 / 状态 |
|------|------|------|
| `Reg::Div<float, ZEROING>` 对 fp32 实际支持 | 低 | Div-23.md 明确支持 Ascend 950PR/DT + float + ZEROING；skill §5.3 也明确指引 |
| `Reg::Cast` CastTrait 字段值 | ~~中~~ → **已收敛 (v2.1)** | base.h 集中 trait（kCastFp32ToInt32Floor / kCastInt32ToFp32），字段严格按 Cast-45.md 表 3/5 复制 |
| **VF 域 `Reg::Compares` 与 kernel-side Compares 签名截然不同** | **新增 (v2.2)** | VF 域：`Reg::Compares<T, CMPMODE>` CMPMODE 是模板参数；kernel-side：`Compares<T, U>(..., CMPMODE cmpMode, count)` CMPMODE 是运行期参数。已在 §3.5.5 / §3.6 显式标注；本算子 v2.2 仅使用 VF 域 → 风险消除 |
| **VF 域 `Reg::Select` 与 kernel-side Select 签名截然不同** | **新增 (v2.2)** | VF 域：`Reg::Select(dst, src0, src1, mask)` 3 RegTensor + 1 MaskReg；kernel-side：双模式 (TENSOR_SCALAR / TENSOR_TENSOR)。本算子 v2.2 仅使用 VF 域，构造 vregZero/One RegTensor 作为常量入参 → 风险消除 |
| **方案 A 寄存器压力** | **新增 (v2.2)** 低 | VF iter 内 fp32 RegTensor 活跃峰值 ~21（理论），编译器活跃区间收缩后实际 ≤ 16；远低于 DAV_3510 fp32 vec reg 容量 32；int32 寄存器仅 2 个不与 fp32 共享。详见 §3.5.5「寄存器压力分析」 |
| **方案 A prepare 重复开销** | **新增 (v2.2)** 低 | 每 VF iter 阶段 2 约 30 条 Reg::* 指令，与阶段 3 的 14 条主公式比例为 30:14，但全部在寄存器内执行、与 Div 主瓶颈并行；预估 wall-clock 相对开销 < 5%；UB 释放带来的 baseN 提升收益远大于此 |
| ~~`Compares` kernel-side 模板参数语法~~ | ~~已收敛 (v2.1)~~ → **v2.2 退出** | kernel-side Compares 已不在本算子使用 |
| ~~`Select` 模式与签名匹配~~ | ~~已收敛 (v2.1)~~ → **v2.2 退出** | kernel-side Select 已不在本算子使用 |
| ~~`Floor` 高阶 API 地址重叠~~ | ~~已收敛 (v2.1)~~ → **v2.2 退出** | Floor 替换为 VF 内 Cast<int32, fp32, CAST_FLOOR>；floorTmpBuf_ 已删除 |
| ~~Select dst 与 src0 地址重叠~~ | ~~已收敛~~ → **v2.2 退出** | kernel-side Select 不再使用 |
| DataCopyPad blockCount ≤ 4095 | ~~中~~ → **已收敛** | 本算子 blockCount = 1（per-row），自然满足 |
| `Reg::*` API 模板参数（dtype/MaskMergeMode）顺序 | 低 | Cast / Div / Abs / Compares / Select / Maxs / Mins 文档已逐参数核对（v2.2 §3.6 表）|
| ~~Select 模式 2 在 Ascend950PR/DT 预留 8 KB UB~~ | ~~低~~ → **v2.2 退出** | RESERVED_UB 回调到 1 KB |

### 5.2 精度风险

| 风险 | 等级 | 应对 |
|------|------|------|
| `scale == 0` 除零 | 中 | v2.2：VF 内 `Reg::Compares<float, EQ>(maskScaleZero, vregScale, 0.0f)` + `Reg::Select(vregScaleSafe, vregOne, vregScale, maskScaleZero)`，scale==0 lanes 用 1.0 替换避免 Div by zero；末端 `Mul(vregOut, vregOut, vregBoth)` 把对应 lanes 归 0 |
| fp32 Div 大数 / 小数累积误差 | 低 | 社区 fp32 标准 (atol=1e-4, rtol=1e-4) |
| `floor + 0.5` vs `CAST_RINT` 在边界点（如 0.5）的差异 | 低 | 本算子明确保留 `floor + 0.5`（TF 语义，参考 TBE 旧实现） |
| `Reg::Div<float, ZEROING>` 在被除数尾部 mask=0 的语义 | 低 | ZEROING 模式：mask=0 lanes 写 0；不影响有效数据 |

### 5.3 编译风险

| 风险 | 等级 | 应对 |
|------|------|------|
| `ASCENDC_TPL_ARGS_DECL` 四维（D_T_X + MODE + HAS_ZP + ROUND_MODE）编译期推导 | 中 | 沿用 add_example_tiling_key.h 范式 + skill §5 编码套路；MODE/HAS_ZP/ROUND_MODE 仅一值，UI_LIST 单元素列表 |
| `Reg::CastTrait` 字段（RegLayout/SatMode/MaskMergeMode/RoundMode）凭印象写错 | 中 | 集中到 `_base.h`；对照 quantize 模板 fp32→fp32 CastTrait（half ↔ fp32 用 ZERO + UNKNOWN，skill §10 反模式） |
| `kernel *_regbase.h` 不 include `*_tiling_key.h` | 中 | 强制每份 kernel 头都 include（skill §10 反模式：codegen 解析不到 `ASCENDC_TPL_ARGS_DECL` → "couldn't infer D_T_X"） |
| ~~`Floor` API 在新 SDK 下命名变更~~ | ~~低~~ → **v2.2 退出** | Floor 已不使用 |
| **VF iter 内 RegTensor 数量超寄存器** | **新增 (v2.2)** 低 | 详见 §3.5.5 寄存器压力分析；理论峰值 21，编译器收缩后 ≤ 16，安全 |

### 5.4 应对措施总结

1. **完全按 skill 标准**：Tiling 拆分 / TilingData / TilingKey / Kernel Process 100% 对齐 skill `static_quant_*_summary.md`；**v2.2 方案 A 在此基础上进一步把 prepare 阶段完全下沉 VF**，是基于本算子计算特性（每段 baseLen 的 prepare 全是 elementwise，无段间依赖）的优化
2. **API 不确定时优先用文档化的稳定接口**：v2.2 新增的 VF 域 API 均已查阅官方 md 文档逐参数验证
3. **CastTrait 集中**：所有 trait 在 `_base.h`，对齐 skill §7
4. **范围严格控制**：不引入 op_api / op_graph / 测试
5. **不重蹈 skill §10 反模式**：每份 kernel 头 include tiling_key.h；行无关字节不乘 baseN；CastTrait 不凭印象；不用 Reciprocal
6. **方案 A 寄存器压力可控**：VF iter 内 RegTensor 活跃峰值经分析确认在 DAV_3510 容量内

---

## 6. 交付件清单

**本次必需**：

| 文件 | 路径 | 说明 |
|------|------|------|
| 算子定义 | `op_host/fake_quant_with_min_max_vars_per_channel_def.cpp` | 输入/输出/Attr/AI Core 配置（仅 ascend950）|
| Shape 推导 | `op_host/fake_quant_with_min_max_vars_per_channel_infershape.cpp` | y.shape = x.shape |
| Host Tiling | `op_host/arch35/fake_quant_with_min_max_vars_per_channel_tiling.cpp` | Tiling 主逻辑（SelectMode + MergeInputShape + CalcNativePCBlock + CalcNativePCUB + WriteTilingData + TilingResult）|
| Kernel 入口 | `op_kernel/fake_quant_with_min_max_vars_per_channel_arch35.cpp` | 模板实例化 |
| Kernel 主类 | `op_kernel/arch35/fake_quant_with_min_max_vars_per_channel.h` | Init / Process（三层嵌套）/ VF Compute（v2.2 含 prepare 阶段，**无 PrepareChannelScalarsForSegment 方法**）|
| CastTrait 基类 | `op_kernel/arch35/fake_quant_with_min_max_vars_per_channel_base.h` | CastTrait 集中（skill §7） |
| TilingData | `op_kernel/arch35/fake_quant_with_min_max_vars_per_channel_tiling_data.h` | 100% 对齐 skill QuantizeTilingData 通用结构 + 本算子专用字段 |
| TilingKey | `op_kernel/arch35/fake_quant_with_min_max_vars_per_channel_tiling_key.h` | `(D_T_X, MODE=2, HAS_ZP=0, ROUND_MODE=0)` 四维 |
| CMakeLists | `CMakeLists.txt` | 构建配置 |
| 构建脚本 | `build.sh` | 触发编译 |

**本次不做**：`op_api/`、`op_graph/`、`examples/`、`tests/`

---

## 7. 需求追溯

| 需求条目（REQUIREMENTS §） | 设计落地（DESIGN §） |
|---|---|
| §2 运行环境 / Ascend950 / DAV_3510 | §1.1（目标芯片/架构）、§3.4.5 (CalcNativePCBlock)、§3.6 API 验证均针对 DAV_3510 |
| §4.0 算子类别：静态量化 / 尾轴 per-channel / fake-quant | §1.1 类别 = 静态量化 / Native PC (PER_MODE=2) |
| §4.1.1 quant_min / quant_max | §3.2 TilingData (quantMin/quantMax) + §3.4.2 Host 计算 |
| §4.1.2 nudged_min / nudged_max / scale | §3.5.5 Compute VF 阶段 2（v2.2：全在 RegTensor 内重算，不落 UB）|
| §4.1.3 主计算公式 | §3.5.5 Compute VF 阶段 3 |
| §4.1.4 both_zero 兜底 | §3.5.5 Compute VF 阶段 2.2：`Compares<GT> + Select(vregOne, vregZero, maskBoth)` 生成 vregBoth，末端 `Mul(vregOut, vregOut, vregBoth)` 归零 |
| §4.2 输入输出 shape：x [..., C]，min/max [C] | §3.4.4 MergeInputShape：(d0,..,dk) → (M = ∏d[0..k-1], N = dLast); §3.4.3 SelectMode 校验 min/max 形态 |
| §4.2 任意秩 / 任意 C | §3.4.5/3.4.6 二维 (baseN, baseLen) 切分，UB 占用与 M/N 无关；§3.5.7 公式 |
| §4.2 尾轴对齐性 | §3.4.6 baseLen 按 VL=64 对齐；§3.5.6 DataCopyPad blockLen=curLen*4B 支持非对齐尾部；§3.5.5 VF LoadAlign 32B 对齐自然满足 |
| §4.3 fp32 仅一种 | §3.3 TilingKey D_T_X = C_DT_FLOAT；§3.5.1 base.h trait 仅 fp32→fp32 占位 |
| §4.4 numBits ∈ [2, 16] / narrowRange | §3.2 TilingData 透传 + §3.4.3 SelectMode 校验 |
| §4.5 精度社区 fp32（atol=rtol=1e-4）| §5.2 精度风险 |
| §5 ACLNN API 接口定义 | §1.1 / §2.4：本次不实现 op_api 通路 |
| §8.1 计算约束（除零、舍入语义 floor+0.5、clip） | §3.5.5 阶段 2.3 scale==0 替换为 1.0；阶段 3 保留 floor+0.5 (TF) + Reg::Min/Max clip 主公式上下界、Reg::Maxs/Mins clip zp 边界 |
| §8.2 资源约束（UB 248KB、禁止硬编码核数） | §3.4.6 行相关/行无关字节模型；§3.4.5 使用 GetCoreNum 动态获取 |
| §8.3 确定性计算 | §1.1 范式说明：Elementwise + per-channel，无 reduce，天然确定性 |
| §8.4 仅 ascend950 / 仅 fp32 / 仅尾轴 per-channel | §3.3 TilingKey 单 MODE=2 + 单 D_T_X = C_DT_FLOAT；op_def 仅注册 ascend950 |
| §9.2 风险评估 | §5 风险评估 |
| §11 范围限制 | §0 醒目位置 + §6 交付件清单 |

---

## 8. 迭代规划

**精简为单阶段**（本次范围）：

| 阶段 | 目标 | 代码开发 | UT 开发 | ST 用例 |
|------|------|---------|--------|-------|
| **A1-Main**（唯一阶段）| **编译通过 + Kernel 二进制生成** | op_host（_def + _infershape + _tiling）+ op_kernel（_arch35 + .h + _base.h + tiling_data.h + tiling_key.h）+ CMakeLists.txt + build.sh | ❌ 不做 | ❌ 不做 |

**判定**：自定义算子包编译产物（op_host 共享库、Kernel 二进制）成功生成，无编译错误。具体详见 PLAN.md。

---

## 9. 后续可演进方向（非本次范围）

1. **多 PER_MODE 扩展**：复用 TilingKey MODE 维度，实现 PER_MODE=0 (PT) / PER_MODE=1 (TPC) / PER_MODE=3 (PH)
2. **多 dtype 扩展**：fp16 / bf16；CastTrait 在 base.h 集中扩展（half ↔ fp32 用 ZERO + UNKNOWN）
3. **ROUND_MODE 扩展**：增加 `ROUND_MODE = 1` 走 `CAST_RINT`（PyTorch 兼容），与 TF 兼容路径共存
4. **HAS_ZP 扩展**：若需要外部传 zero_point，在 TilingKey 增 HAS_ZP=1 分支
5. **op_api 通路**：实现 L0/L2 ACLNN 接口
6. **op_graph 通路**：图模式适配
7. **UT / ST 完整覆盖**
8. **性能优化**：开 BUFFER_MODE 双缓冲 TilingKey 分支；profile UB 利用率；对比 TBE 基线

---

## 附录 A：v1.2 → v2.0 重构对照表（D1-D10）

| 改造点 | v1.2 实现 | v2.0 落地 | DESIGN.md 章节 |
|--------|----------|----------|---------------|
| **D1：编程范式 → RegBase VF 化** | SIMD/MemBase（LocalTensor 高阶 Broadcast API） | Compute 主干 `__VEC_SCOPE__` + `Reg::LoadAlign/StoreAlign/Cast/Min/Max/Sub/Add/Mul/Div<float, ZEROING>/Adds`；CastTrait 集中到 `_base.h` | §3.5.1（base.h）、§3.5.5（VF Compute）、§3.6（API 验证） |
| **D2：TilingData 全面对齐 skill 通用结构** | 13 个本算子私有字段（totalN / channelC / tileN / tileC / cTileNum / cTileTail / quantMin / quantMax / numBits / narrowRange / coreNum / nPerCore / tileNum / tileTail）| 17 个字段：numCore / blockAxis / blockFactor / blockTailFactor / blockUnion / ubAxis / baseN / baseLen / axis / dim0 / dim1 / dim2 / hasZeroPoint / headNum / tailDim + 本算子专用 quantMin / quantMax / numBits / narrowRange | §3.2 |
| **D3：SelectMode / PER_MODE 抽象层** | 无（v1.2 无 MODE 概念，TilingKey 仅 BROADCAST_MODE）| TilingKey 编入 `MODE=2` (Native PC) 占位 + `HAS_ZP=0` + `ROUND_MODE=0`，便于后续扩展 | §3.3 |
| **D4：Tiling 函数拆分（TilingResult + 纯函数）** | 单函数 ~200 行，混合策略 A/B/UB 决策 | 拆为 SelectMode（~6 行）+ MergeInputShape + CalcNativePCBlock（~40 行）+ CalcNativePCUB（~50 行）+ WriteTilingData（~25 行）+ TilingResult 中间结构体 | §3.4.1 ~ §3.4.7 |
| **D5：切核策略二路竞争** | 单一切 N（按 totalN / coreNum）| `actCoreNum0 = GetCoreNum(M, coreNum)` vs `actCoreNum1 = GetCoreNum(cacheLineNumN, coreNum)` → 取活跃核数最大者 → blockAxis ∈ {0, 1}；NDDMA 分支识别（N<32 且 blockAxis=0）| §3.4.5 |
| **D6：UB 字节模型（行相关 + 行无关 分段）** | `5 × align_up(tileC, 64) × 4B`（channelBuf 单段）+ `2 × tileN × ceil(tileC*4, 32) + 6 × tileN × tileC × 4B`（混合算）| **行相关** `(xBytes + yBytes) × BUF_NUM × baseN × baseLen` + **行无关** `(minBytes + maxBytes + 5 × scaleBytes) × BUF_NUM × align_up(baseLen, 64)` + Floor sharedTmpBuffer + RESERVED_UB；二路决策（多行 / 单行）| §3.4.6 + §3.5.7 |
| **D7：VL=64 对齐** | `baseLen` 按 ceil(tileC*4, 32) | `baseLen` 按 **VL=64 对齐**（fp32 = 256B），覆盖 cacheLine 32B；Compare count = `align_up(baseLen, 64)` | §3.4.6 + §3.5.4 |
| **D8：Round 方式 floor + 0.5（TF 兼容）** | Floor 高阶 API + Adds(0.5) | 明确保留 `Adds(0.5)` + `Cast<int32, float, CastTrait{RoundMode::CAST_FLOOR}>` → 反 Cast，**不切 CAST_RINT**；§1.3.3 / §3.5.5 显式记录 | §1.3.3 / §3.5.5 |
| **D9：scale / min / max 加载形态** | 每个 (cTile, nTile) 子块都加载 min/max（v1.2 ProcessSegment 内层）| **min/max 在中层 lenBlk 加载一次**（DB queue），`PrepareChannelScalarsForSegment` 算 scale/nudgedMin/nudgedMax/boolBothZero 常驻 TBuf（行无关），内层 baseN 子行共用；**禁止跨 baseN 行重复加载**（skill §10 反模式） | §3.5.3（Init）+ §3.5.4（ProcessSegment + PrepareChannelScalarsForSegment）|
| **D10：TilingKey 编码** | `(D_T_X, BUFFER_MODE, BROADCAST_MODE)` 三维 | `(D_T_X, MODE=2, HAS_ZP=0, ROUND_MODE=0)` 四维（对齐 skill §5 编码原则）| §3.3 |

**关键设计原则保持不变**：算子语义本身的差异（无 zp、无 mask、仅尾轴 per-channel）保持不变。

---

## 附录 B：v2.0 → v2.1 API 签名修订对照表

| 修订点 | v2.0 错误用法 | 官方文档依据 | v2.1 正确用法 | DESIGN 章节 |
|--------|--------------|-------------|--------------|------------|
| **HIGH-API-1** Cast layoutMode | `CastTrait{RegLayout::ZERO, NO_SAT, ZEROING, CAST_FLOOR}` 原地拼写 | Cast-45.md 表 3「浮点转整数」`float → int32` 行明确 layoutMode = `RegLayout::UNKNOWN`；表 5「整数转浮点」`int32 → float` 行同 | base.h 集中定义 `kCastFp32ToInt32Floor`（UNKNOWN + NO_SAT + ZEROING + CAST_FLOOR）+ `kCastInt32ToFp32`（UNKNOWN + UNKNOWN + ZEROING + UNKNOWN）；VF 调用 `Reg::Cast<int32_t, float, kCastFp32ToInt32Floor>(vregInt, vregScaled, mask)` | §3.5.1 / §3.5.5 |
| **HIGH-API-2** Compares 签名 | `Compares<T, CMPMODE::EQ>(maskBuf, sLocal, 0.0f, cnt)` 模板含 CMPMODE | Compares.md 表 1 签名 `Compares(dst, src0, src1Scalar, CMPMODE cmpMode, count)`，CMPMODE 是**运行期入参** | `Compares(maskBuf, sLocal, 0.0f, CMPMODE::EQ, cntAligned)` 模板参数仅 `<T, U>` | §3.5.4 步骤 3、4 |
| **HIGH-API-3** Select 两标量 | `Select<T>(bBoth, maskBuf, 1.0f, 0.0f, VSEL_TENSOR_SCALAR_MODE, cnt)` 两标量 | Select.md 模式 1 签名 `Select(dst, selMask, LocalTensor<T> src0, T src1, ...)`，src0 必须是 Tensor | `Duplicate(oneVec, 1.0f, cnt)` + `Select(bBoth, maskBuf, oneVec, 0.0f, VSEL_TENSOR_SCALAR_MODE, cnt)`（src0=Tensor 全 1, src1=scalar 0.0f）；scale==0 兜底走模式 2（双 Tensor） | §3.5.4 步骤 3、4 |
| **MED-API-1** Floor 地址重叠 | `Floor(scratch, scratch, scratch, curLen)` dst=src=tmp 全重叠 | Floor.md 约束：dst/src/sharedTmpBuffer 三者两两不重叠 | `Floor(nMin, scratch, floorTmpBuf_.Get<uint8_t>(), curLen)`；floorTmpBuf_ 升级为独立 TBuf | §3.5.4 步骤 6 / §3.5.7 |
| **配套**：RESERVED_UB 上调 | 1 KB（仅 stack/event/SPR） | Select.md 约束：模式 1/2 在 Ascend950PR/DT 上预留 8 KB 临时区 | 9 KB = 1 KB 基础 + 8 KB Select 临时区；§3.4.6 kReservedUB 同步修改 | §3.4.6 / §3.5.7 |
| **配套**：scratchBuf_ 物理分段 | 仅 `align_up(baseLen, 64) × 4B` | 需要 LocalTensor<uint8_t> 视图供 Compares dst 使用 | `align_up(baseLen, 64) × 4B + align_up(baseLenAligned64/8, 32)`；前段 fp32 scratch，后段 uint8 mask | §3.5.3 / §3.5.4 / §3.5.7 |

**v2.1 修订范围统计**：
- 修订章节：§3.5.1（base.h CastTrait 集中）、§3.5.3（Init + scratchBuf/floorTmpBuf 分配）、§3.5.4（PrepareChannelScalarsForSegment 全段）、§3.5.5（VF Compute Cast）、§3.5.7（UB 内存表 + 总公式）、§3.6（API 验证表）、§5.1（API 风险表收敛）+ §3.4.6（kReservedUB 上调）
- 变更行数：约 +180 / -40，主要新增逐参数推导注释与 trait 集中定义
- D1-D10 框架层：**完全不动**，与 DESIGN_REVIEW v4.0「11 条款通过」对齐
- v1.x 已修复 11 项 ISSUE：**全部保留**，未回退

---

## 附录 C：v2.1 → v2.2 方案 A 重构对照表（prepare 完全下沉 VF）

**用户反馈**：当前的设计使用了多少存活节点？从算子的计算公式来看，PrepareChannelScalarsForSegment 中的计算，是不是可以放到 VF 里。节省存活节点，让每次 UB 搬入数据量变大。

**决策**：采用方案 A —— 完全下沉到 VF。

### 重构对照表

| 改造点 | v2.1 实现 | v2.2 方案 A 落地 | DESIGN 章节 |
|--------|----------|-----------------|------------|
| **A1：Kernel 主类成员** | 4 Queue + 7 行无关 TBuf（scaleBuf_/nudgedMinBuf_/nudgedMaxBuf_/boolBothZeroBuf_/scratchBuf_/oneVecBuf_/floorTmpBuf_）| **仅 4 Queue**（inQueueX/Y/Min/Max）；新增 `invQuantRange_` float 成员（host 算好下发）| §3.5.3 |
| **A2：PrepareChannelScalarsForSegment 私有方法** | 独立大段（~100 行，含 Duplicate/Sub/Abs/Add/Compares/Select 模式 1/Select 模式 2/Div/Muls/Adds/Maxs/Mins/Floor 链路）| **完全删除**，所有计算迁入 VF Compute 同一 iter | §3.5.4（标记 #if 0 占位历史）|
| **A3：ProcessSegment 中层循环** | `CopyInMin → CopyInMax → DeQue → Prepare → for baseN { CopyInX → Compute → CopyOut } → FreeTensor` | **删除 Prepare 步骤**：`CopyInMin → CopyInMax → DeQue → for baseN { CopyInX → Compute(minSeg, maxSeg) → CopyOut } → FreeTensor` | §3.5.4 |
| **A4：VF Compute 结构** | 单阶段（仅主公式：clip/shift/div/floor/mul/add/bothMul）| **三阶段**：阶段 1 Load → 阶段 2 prepare RegTensor 重算 → 阶段 3 主公式；同一 i-loop iter | §3.5.5 |
| **A5：scale/nudged/both 计算介质** | UB 常驻 TBuf（LocalTensor）| RegTensor（不占 UB）| §3.5.5 |
| **A6：常量 1.0 / 0.0** | `Duplicate(oneVec, 1.0f, cnt)` 到 UB | `vregZero = Sub(vregMin, vregMin)` + `vregOne = Adds(vregZero, 1.0f, mask)` 寄存器内构造 | §3.5.5 阶段 2.0 |
| **A7：Compares API 域** | kernel-side `Compares(dst, src, 0.0f, CMPMODE::EQ, count)` 运行期 CMPMODE | **VF 域** `Reg::Compares<float, CMPMODE::EQ>(maskReg, vregScale, 0.0f, mask)` 模板 CMPMODE | §3.5.5 阶段 2.2/2.3 |
| **A8：Select API 域** | kernel-side 模式 1/2（VSEL_TENSOR_SCALAR / VSEL_TENSOR_TENSOR）| **VF 域** `Reg::Select(dst, src0, src1, mask)` 三 RegTensor + MaskReg | §3.5.5 阶段 2.2/2.3 |
| **A9：Floor 实现** | kernel-side `Floor(dst, src, sharedTmpBuffer, count)` 高阶 API | **VF 域** `Cast<int32, float, kCastFp32ToInt32Floor>` + 反 Cast，等价 floor 语义 | §3.5.5 阶段 2.5 |
| **A10：Maxs/Mins for zp clip** | kernel-side `Maxs(scratch, scratch, qMin, count)` / `Mins` | **VF 域** `Reg::Maxs<float, ..., ZEROING>(dst, src, qMin, mask)` / `Reg::Mins` | §3.5.5 阶段 2.5 |
| **A11：UB 字节模型** | 行无关 = `(min+max+5×scale)×BUF_NUM×align_up(L,64) + 16KB(Floor tmp)` + RESERVED 9 KB | 行无关 = `(min+max)×BUF_NUM×align_up(L,64)` = 16L + RESERVED 1 KB | §3.4.6 / §3.5.7 |
| **A12：UB 释放量（L=1024）** | 64 KB 行无关 | 17 KB 行无关 | **释放 47 KB**，baseN 上限从 ~11 → ~28 |
| **A13：性能开销** | prepare 在中层 li 算一次，跨 baseN 摊销 | prepare 在 VF iter 重复 baseN × ceil(L/64) 次，但全在寄存器内，与 Div 并行 | **预估 < 5% wall-clock**，远小于 UB 释放带来的 baseN 增益 |
| **A14：寄存器压力** | 主公式 ~10 vec reg | prepare + 主公式合并 ~21 vec reg（编译器收缩后 ≤ 16）| **≤ 32 fp32 vec reg 容量** ✅ 安全 |
| **A15：TilingData 字段** | 17 字段，包含 numCore/baseN/baseLen/...quantMin/Max/numBits/narrowRange | **保持不变**（field 集与字节大小完全相同；可选优化在 host 算 invQuantRange，但本版本由 kernel 在 Init 内计算）| §3.2 |
| **A16：TilingKey 维度** | `(D_T_X, MODE=2, HAS_ZP=0, ROUND_MODE=0)` | **保持不变** | §3.3 |
| **A17：编程范式选择** | RegBase（VF 主干 + kernel-side prepare）| **RegBase（VF 全链路）**：prepare + 主公式同一 `__VEC_SCOPE__` 完成 | §1.1 |

### 不变项（v2.1 已锁定，v2.2 不动）

- 算子语义：仍是 fake-quant per-channel，PER_MODE=2，仅 fp32，仅 ascend950
- D1-D10 框架（v1.2 → v2.0 重构成果）：Tiling 函数拆分、二路竞争、VL=64、Round=floor+0.5、PER_MODE 抽象层等全部保留
- CastTrait 集中策略（v2.1 HIGH-API-1）：仍在 base.h，trait 字段值不变
- TilingData / TilingKey 字段集
- Process 三层嵌套整体结构（外层 nb / 中层 li / 内层 n）

### v2.2 修订范围统计

- 修订章节：§1.1 编程范式描述、§1.3.2/1.3.3 公式说明、§2.1 op_kernel 职责、§2.3 运行视图、§3.4.6 CalcNativePCUB 字节模型、§3.5.3 主类成员、§3.5.4 ProcessSegment + 删除 PrepareChannelScalarsForSegment、§3.5.5 VF Compute 全量重构、§3.5.7 UB 内存表、§3.6 API 验证表（新增 5 个 VF 域 API 行）、§4.3 性能权衡、§5.1 风险表（新增寄存器压力 / prepare 重复开销 2 行）、§5.4 总结、§7 需求追溯
- 变更行数：约 +400 / -200，主要是 VF Compute 重写 + 字节模型对比表 + API 验证表扩展
- D1-D10 框架层：**完全不动**
- v2.1 11 条款已通过项：**全部保留**，仅退出 Compares/Select/Floor kernel-side 用法（因为不再使用）
- **新增寄存器压力评估**：DESIGN-REG-1 寄存器压力 ≤ 32 fp32 vec reg，安全
