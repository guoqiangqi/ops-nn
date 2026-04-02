# DynamicMxQuantWithDualAxis 算子代码架构分析与增量设计文档

## 1. 算子功能概述

DynamicMxQuantWithDualAxis 算子在 **-1轴和-2轴上同时** 进行 MX 量化，支持将 FP16/BF16 输入量化为 FP4（E2M1/E1M2）或 FP8（E4M3FN/E5M2）类型，同时输出两个轴方向上的量化结果及其对应的 scale（FLOAT8_E8M0 格式）。

**与 DynamicMxQuant 的核心区别**：
- DynamicMxQuant：用户指定单个 axis，blocksize 可配置（32的倍数，最大1024），一次量化一个轴
- DynamicMxQuantWithDualAxis：固定在 -1 和 -2 轴同时量化，blocksize 固定为 32，一次产出4个输出（y1, mxscale1, y2, mxscale2）

## 2. 目录结构与文件职责

```
dynamic_mx_quant_with_dual_axis/
├── CMakeLists.txt                          # 构建配置
├── README.md
├── docs/
│   ├── aclnnDynamicMxQuantWithDualAxis.md  # V1 接口文档
│   └── aclnnDynamicMxQuantWithDualAxisV2.md # V2 接口文档（新增）
├── op_host/                                # Host 侧代码
│   ├── dynamic_mx_quant_with_dual_axis_def.cpp        # OpDef 算子定义
│   ├── dynamic_mx_quant_with_dual_axis_infershape.cpp  # InferShape/InferDataType
│   ├── dynamic_mx_quant_with_dual_axis_tiling.h        # Tiling 头文件
│   ├── dynamic_mx_quant_with_dual_axis_tiling.cpp      # Tiling 实现
│   └── config/ascend950/                               # 平台配置
├── op_kernel/                              # Device 侧代码
│   ├── dynamic_mx_quant_with_dual_axis.cpp             # Kernel 入口（__global__函数）
│   └── arch35/                                         # Ascend950 架构实现
│       ├── dynamic_mx_quant_with_dual_axis_base.h      # Kernel 类核心实现
│       ├── dynamic_mx_quant_with_dual_axis_tilingdata.h # TilingData 结构体
│       └── dynamic_mx_quant_with_dual_axis_struct.h    # 模板参数声明
├── op_graph/
│   └── dynamic_mx_quant_with_dual_axis_proto.h         # 图协议
├── examples/                               # 调用示例
└── tests/ut/                               # 单元测试
```

## 3. Host 侧代码架构

### 3.1 OpDef 定义 (`_def.cpp`)

```
输入: x (FP16/BF16) — 8组数据类型组合
输出: y1, mxscale1, y2, mxscale2
属性:
  - round_mode: STRING, 可选, 默认 "rint"
  - dst_type:   INT64,  可选, 默认 40 (FP4_E2M1)
  - scale_alg:  INT64,  可选, 默认 0
平台: ascend950
```

**当前状态**：scale_alg 属性已预留，但代码中仅校验 `scaleAlg == 0`。

### 3.2 InferShape (`_infershape.cpp`)

- **y1/y2 shape** = x shape（直接复制）
- **mxscale1 shape**：将 x 的 -1 轴 `dim_size = ceil(x[-1]/32)`，做偶数对齐 `(dim_size+1)/2`，追加维度2。即 `[..., M, (ceil(N/32)+1)/2, 2]`
- **mxscale2 shape**：将 x 的 -2 轴 `dim_size = ceil(x[-2]/32)`，做偶数对齐 `(dim_size+1)/2`，追加维度2。即 `[..., (ceil(M/32)+1)/2, N, 2]`
- InferDataType：根据 dst_type 属性设置 y1/y2 的类型，mxscale1/mxscale2 固定为 FLOAT8_E8M0

### 3.3 Tiling 策略 (`_tiling.h/.cpp`)

#### 3.3.1 Tiling 流程

```
DoTiling()
  ├── GetPlatformInfo()   // 获取核数、UB大小、workspace大小
  ├── CheckDtype()        // 校验输入输出数据类型
  ├── GetAttr()           // 解析 roundMode, dstType, scaleAlg
  ├── CheckShape()        // 校验 x, y1, y2, mxscale1, mxscale2 的 shape
  ├── SetTilingParams()   // 核心切分逻辑
  │     ├── MergeAxis()   // 将 -2 之前的所有轴合并为 dim0
  │     └── SplitCore()   // 计算 UB 能装下的行数和列数
  ├── SetTilingKey()      // 生成模板参数组合 key
  ├── SetTilingData()     // 填充 TilingData 结构体
  └── PrintTilingData()   // 日志输出
```

#### 3.3.2 切分策略详解

**维度合并**：将多维输入简化为三维 `[dim0, dimNeg2, dimNeg1]`，其中 dim0 = 所有 batch 维的乘积。

**切块方式**：
- **-1 轴（列方向）**：按 `blockW = 256` 切分
- **-2 轴（行方向）**：按 `splitBlockH = BLOCK_PER_GROUP(2) × blockSize(32) × groupPerUb` 切分
- `groupPerUb` 由 UB 容量决定：`(ubSize - 1024) / DB_BUFFER / (每组所需UB大小)`

**每组 UB 内存分配**（双缓冲 × N_BUFFER=2）：

| Buffer | 大小计算 |
|--------|----------|
| x (输入) | blockSize × 2 × blockW × 2B |
| y1 (输出) | blockSize × 2 × blockW × 1B |
| y2 (输出) | blockSize × 2 × blockW × 1B |
| scale2Tmp (临时) | 2 × blockW × 2B |
| scale1Tmp (临时) | blockSize × 2 × CeilAlign(blockW/blockSize, blockSize) × 2B |
| scale2 (输出) | 2 × blockW × 1B |
| scale1 (输出) | blockSize × 2 × CeilAlign(blockW/blockSize, blockSize) × 1B |

**核间切分**：总任务数 = dim0 × dimNeg2SplitBlockNum × dimNeg1BlockNum，均匀分配给各核。

#### 3.3.3 TilingKey 编码

通过宏 `GET_TPL_TILING_KEY(mode, roundMode, scaleAlg)` 将三个模板参数编码为一个 key，用于 kernel 模板实例化的分发。

当前支持的组合：
- mode: {0, 1}
- roundMode: {RINT=4, ROUND=0, FLOOR=1}
- scaleAlg: {0, 1}（struct.h 中已声明 SCALE_ALG_1，但 tiling 中限制 scaleAlg!=0 报错）

#### 3.3.4 TilingData 结构体关键字段

| 字段 | 含义 |
|------|------|
| dim0/dimNeg2/dimNeg1 | 合轴后的三维形状 |
| blockSize=32 | 每组量化的元素数 |
| blockW=256 | -1轴切分块宽度 |
| splitBlockH | -2轴切分块高度 |
| groupPerUb | 一次 UB 能处理的 group 数 |
| dimNeg2SplitBlockNum | -2轴方向切分块数 |
| dimNeg1BlockNum | -1轴方向切分块数 |
| dimNeg2Tail/dimNeg1Tail | 各轴方向尾块大小 |
| dimNeg2IsOdd/dimNeg1IsOdd | scale 维度是否需要奇数补零 |
| dimNeg1IsPad | -1轴是否需要32对齐 |
| blockCountPerBatch | 一个batch的切分块总数 |
| scale1ColCountPerBatch | 一个batch的-1轴scale列数 |
| scale2RowCountPerBatch | 一个batch的-2轴scale行数 |

## 4. Device 侧代码架构

### 4.1 Kernel 入口 (`dynamic_mx_quant_with_dual_axis.cpp`)

```cpp
template <uint64_t mode, uint64_t roundMode, uint64_t scaleAlg>
__global__ __aicore__ void dynamic_mx_quant_with_dual_axis(
    GM_ADDR x, GM_ADDR y1, GM_ADDR mxScale1, GM_ADDR y2, GM_ADDR mxScale2,
    GM_ADDR workspace, GM_ADDR tiling)
```

- 使用 `KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0)` 指定 AIV 核类型
- 通过 `RoundModeMapper` 将 tiling key 中的 roundMode 映射为 `AscendC::RoundMode`
- 实例化 `DynamicMxQuantWithDualAxisBase` 模板类并调用 Init → Process

### 4.2 Kernel 核心类 (`_base.h`)

#### 4.2.1 类模板参数

```cpp
template <typename xDtype,          // 输入类型: half / bfloat16_t
          typename y1Dtype,         // -1轴输出类型: fp4x2_e2m1_t / fp4x2_e1m2_t / fp8_e4m3fn_t / fp8_e5m2_t
          typename y2Dtype,         // -2轴输出类型: 同 y1Dtype
          AscendC::RoundMode roundMode,  // 取整模式
          uint64_t scaleAlg>        // scale 算法选择（当前仅实现 0）
class DynamicMxQuantWithDualAxisBase
```

#### 4.2.2 内存资源布局

```
Queue/Buffer 结构:
├── inQueue      (VECIN,  DB=2)  — 输入 x 数据
├── outQueue1    (VECOUT, DB=2)  — -1轴量化结果 y1
├── outQueue2    (VECOUT, DB=2)  — -2轴量化结果 y2
├── mxScaleQueue1(VECOUT, DB=2)  — -1轴 scale 输出
├── mxScaleQueue2(VECOUT, DB=2)  — -2轴 scale 输出
├── mxScale1ReciprocalBuf (VECCALC) — -1轴 1/scale 临时缓冲
└── mxScale2ReciprocalBuf (VECCALC) — -2轴 1/scale 临时缓冲
```

#### 4.2.3 计算流程

```
Process()
  └── for each task in loopPerCore_:
        ├── 计算 xUbOffset, scale1Offset, scale2Offset
        └── ProcessOneLoop(calcCol, calcRow, ...)
              ├── CopyIn()      — GM → UB, 带 padding
              ├── ComputeAll()  — 核心计算
              │     ├── for each blockSize块 in -2轴:
              │     │     ├── ComputeScaleOcp()  — 计算 -1轴和-2轴的 scale
              │     │     └── ComputeYVf()       — 分发 FP4/FP8 量化计算
              │     │           ├── ComputeY1ToFP4/FP8()  — -1轴量化
              │     │           └── ComputeY2ToFP4/FP8()  — -2轴量化
              │     └── Interleave -2轴 scale (交织处理)
              └── CopyOut()     — UB → GM
```

#### 4.2.4 ComputeScaleOcp 详解（当前唯一的 scale 算法）

这是整个算子最核心的计算函数，同时计算 -1 轴和 -2 轴的 scale：

```
对于每一行（-2轴的一个元素对应-1轴的一行256个数据）:
  1. 交织加载: DataCopy(DIST_DINTLV_B16) → 将连续256个数据拆分为偶数位x0和奇数位x1
  2. 提取指数位: And(x, expMask)
  3. 特殊值处理: INF/NAN 检测
  4. -1轴ReduceMax: Max(x0, x1) → ReduceMaxWithDataBlock → 得到每32个数的max
  5. -2轴累加Max: Max(expMax1Dim2, expMax1Dim2, x0) 跨行累加最大值
  6. 计算-1轴scale: sub emax → shift right 7 → pack to uint8
  7. 计算-1轴1/scale: bias - sharedExp → 用于后续量化乘法
循环结束后:
  8. 计算-2轴scale（偶数行/奇数行分别处理）
  9. -2轴scale交织搬出: DataCopy(DIST_INTLV_B8)
```

**关键设计点**：
- 利用 BF16 格式直接操作指数位（右移7位即可得到 E8M0 格式的 scale）
- -1轴 scale 在行内通过 ReduceMax 计算（每32个数一组）
- -2轴 scale 在行间通过循环累加 Max 计算
- 1/scale 以 BF16 指数格式存储（`biasE8M0 - sharedExp`），避免浮点除法
- 交织（Interleave）处理使得相邻两行的 scale 可以高效存储

#### 4.2.5 Y 值量化计算

**FP8 路径** (ComputeY1ToFP8 / ComputeY2ToFP8):
```
1. 交织加载 x
2. 加载 1/scale (ReduceMax后的结果扩展到每个元素)
3. Cast to FP32
4. Mul(x, 1/scale)
5. Cast<FP8>(result)  — 使用硬件 Cast 指令
6. Pack + 搬出
```

**FP4 路径** (ComputeY1ToFP4 / ComputeY2ToFP4):
```
1. 交织加载 x
2. 加载 1/scale
3. Cast to FP32 (half输入) 或直接 Mul (BF16输入)
4. Mul(x, 1/scale)
5. ComputeFP4FromHalf()  — FP4 特殊截断处理
   - E2M1: 提取指数，缩放到FP4可表示范围，Truncate，缩放回来
   - E1M2: 乘4 → Truncate → 除4
6. Cast<BF16> → Cast<FP4>
7. Pack + 搬出
```

## 5. 增量需求分析

### 5.1 需求1：scaleAlg=1 — FP8 CuBALS Scale 算法

**变更范围**：V1接口（无新增参数）

**算法差异** vs scaleAlg=0 (OCP):

| 步骤 | scaleAlg=0 (OCP) | scaleAlg=1 (CuBALS) |
|------|-------------------|---------------------|
| 求最大值 | floor(log2(max\|Vi\|)) | max(\|di\|) |
| 计算scale | 2^(sharedExp - emax) | Amax / Amax(DType) |
| scale格式 | 直接指数位操作 | 需要提取指数+尾数，对指数做向上取整 |
| 量化方式 | x / scale | x × (1/scale)，其中1/scale = 1/S_ue8m0 |
| 适用类型 | FP4 + FP8 | **仅FP8** |

**需要修改的文件**：

| 文件 | 修改内容 |
|------|----------|
| `_def.cpp` | 无需修改（scale_alg 属性已预留） |
| `_tiling.cpp` | GetAttr() 中放开 scaleAlg=1 的校验；FP4 类型时 scaleAlg!=0 报错 |
| `_tiling.h` | 无需修改（scaleAlg 字段已有） |
| `_struct.h` | 已声明 TPL_SCALE_ALG_1，无需修改 |
| `_tilingdata.h` | 无需修改 |
| `_base.h` | **核心变更**：新增 `ComputeScaleCublas()` 函数，在 ComputeAll() 中根据 scaleAlg 模板参数分发 |
| `_infershape.cpp` | 无需修改 |

**Kernel 实现要点**：

CuBALS 算法核心步骤（以-1轴为例，-2轴类似）：
1. 每32个数求 Amax：取绝对值后 ReduceMax（与OCP类似，但在FP32精度下操作）
2. 计算 S_fp32 = Amax / Amax(DType)，其中 Amax(DType) 是目标FP8类型的最大值
3. 提取 S_fp32 的指数 E_int 和尾数 M_fixp
4. 指数向上取整：
   - 正规数且 E_int < 254 且 M_fixp > 0 → E_int + 1
   - 非正规数且 M_fixp > 0.5 → E_int + 1
   - 否则不变
5. S_ue8m0 = 2^E_int（即scale输出）
6. R = 1 / fp32(S_ue8m0)（即量化乘数）
7. 对每个元素：d = DType(d_fp32 × R)

### 5.2 需求2：scaleAlg=2 — FP4_E2M1 新进位方法（需V2接口）

**变更范围**：新增 V2 接口（新增 dstTypeMax 参数）

**需要新增/修改的文件**：

| 文件 | 修改内容 |
|------|----------|
| `_def.cpp` | 新增 `dst_type_max` 属性（FLOAT类型，默认0.0） |
| `_tiling.h` | TilingParam 增加 `dstTypeMax` 字段 |
| `_tiling.cpp` | 读取 dst_type_max 属性；scaleAlg=2 校验（仅FP4_E2M1）；dstTypeMax 取值校验 |
| `_tilingdata.h` | 增加 `dstTypeMax` 和 `invDstTypeMax` 字段 |
| `_struct.h` | 新增 `TPL_SCALE_ALG_2` 声明 |
| `_base.h` | 新增 `ComputeScaleAlg2()` 函数 |
| `_infershape.cpp` | 无需修改 |

**scaleAlg=2 算法（分两个子场景）**：

**子场景A**：dstTypeMax = 0.0 / 6.0 / 7.0 — 进位优化算法
- 与 OCP 类似，但对 floor(log2) 的结果根据尾数位高位进行条件进位（ceil）
- 参考 DynamicMxQuant 中的 `calcMode_ == ModeTwo` 实现
- 通过 `subNumForBF16Scale_` / `subNumForFP32Scale_` 常量控制进位逻辑

**子场景B**：dstTypeMax != 0.0/6.0/7.0 — CuBALS-like 算法（FP4 版本）
- 类似 scaleAlg=1 的 CuBALS 算法，但：
  - 目标类型为 FP4_E2M1（而非FP8）
  - Amax(DType) 使用用户传入的 dstTypeMax 值
  - 指数向上取整规则略有不同（非正规数不进位）
- 参考 DynamicMxQuant 中的 `calcMode_ == ModeOne` 实现

## 6. 实现计划

### 阶段一：scaleAlg=1（V1接口修改）

1. **Tiling 侧**：
   - `_tiling.cpp` GetAttr() 中修改 scaleAlg 校验：允许 0 和 1，但 FP4 类型时仅允许 0
   - 确认 UB 分配策略是否需要调整（CuBALS 需要额外的 FP32 临时空间）

2. **Kernel 侧**：
   - `_base.h` 新增 `ComputeScaleCublas()` 方法
   - `ComputeAll()` 中根据 `scaleAlg` 模板参数分发到 `ComputeScaleOcp()` 或 `ComputeScaleCublas()`
   - 需处理：invDtypeMax_（1/Amax(DType)）的初始化，区分 E4M3 和 E5M2

3. **测试**：扩展 UT 覆盖 scaleAlg=1 + FP8 场景

### 阶段二：scaleAlg=2（V2接口新增）

1. **OpDef**：新增 `dst_type_max` 属性（FLOAT，默认0.0）

2. **Tiling 侧**：
   - 新增 dstTypeMax 字段和解析逻辑
   - scaleAlg=2 校验：仅 FP4_E2M1 支持
   - dstTypeMax 取值范围校验
   - 计算 invDstTypeMax 并传递给 kernel

3. **TilingData**：新增 `dstTypeMax` / `invDstTypeMax` 字段

4. **Struct.h**：新增 `TPL_SCALE_ALG_2`

5. **Kernel 侧**：
   - 新增 `ComputeScaleAlg2()` 方法
   - 子场景A（dstTypeMax=0/6/7）：基于 OCP 算法加进位优化
   - 子场景B（其他 dstTypeMax）：CuBALS-like 算法，使用 invDstTypeMax

6. **InferShape**：V2 接口的 aclnn wrapper 适配

7. **测试**：覆盖 scaleAlg=2 的各种 dstTypeMax 取值

## 7. 风险与注意事项

1. **UB 内存**：CuBALS 算法涉及 FP32 精度操作（乘法、指数提取），可能需要更多 UB 空间。需在 SplitCore 中评估并可能调整 groupPerUb。
2. **模板实例化膨胀**：新增 scaleAlg=1/2 会增加模板实例数量（roundMode × scaleAlg 组合），但 scaleAlg=1 仅适用于 FP8、scaleAlg=2 仅适用于 FP4_E2M1，实际组合有限。
3. **-2轴 CuBALS**：-2轴的 scale 计算需要跨行累加 max，CuBALS 的指数取整逻辑需要在 FP32 精度下操作，注意 MicroAPI 寄存器压力。
4. **V1/V2 兼容**：V2 接口在 scaleAlg=0/1 时应与 V1 行为完全一致（dstTypeMax 此时被忽略或校验为0.0）。
5. **参考实现**：DynamicMxQuant 中的 `ComputeOcp` 系列函数和 `calcMode_` 分发逻辑可直接参考，但需适配双轴并行的数据流。
