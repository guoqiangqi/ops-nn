# AddRmsNormDynamicQuant 算子 910B vs 950 实现区别分析

## 概览

该算子实现了 Add + RmsNorm + DynamicQuant 的融合计算。910B 和 950 共享同一套代码框架，但通过编译宏、运行时平台检测和条件分支来适配不同平台。核心区别在于：
- **910B** 走 `非Regbase` 路径（旧架构），tiling key 为 0~3
- **950** 走 `Regbase` 路径（新架构 arch35），tiling key 为 100~199/500

---

## 1. Proto / OpDef 定义

**文件**: `op_graph/add_rms_norm_dynamic_quant_proto.h`, `op_host/add_rms_norm_dynamic_quant_def.cpp`

### 共同点
- 输入：x1, x2, gamma（required），smooth_scale1, smooth_scale2, beta（optional）
- 输出：y1, y2, x, scale1, scale2
- 属性：epsilon(float), output_mask(ListBool), dst_type(Int)
- 输入 dtype 支持：DT_FLOAT16, DT_BF16
- 格式：ND

### 区别

| 维度 | 910B | 950 |
|------|------|-----|
| y1/y2 输出 dtype | **INT8, INT4** | **INT8, HIFLOAT8, FLOAT8_E5M2, FLOAT8_E4M3FN** |
| FP8 类型支持 | 不支持 | 支持 e4m3fn / e5m2 |
| HiFloat8 支持 | 不支持 | 支持 |
| INT4 支持 | 支持 | 不支持 |

在 `_def.cpp` 中，910B 和 910_93 共用默认 AICoreConfig，950 使用独立的 `aicoreConfig`，显式注册了包含 FP8/HiFloat8 的数据类型组合（共 8 种输入输出 dtype 组合）。

```cpp
// 910B/910_93 默认配置
this->AICore().AddConfig("ascend910b");
this->AICore().AddConfig("ascend910_93");
// 950 独立配置
this->AICore().AddConfig("ascend950", aicoreConfig);
```

950 的 `yDataType91095` 数组额外包含了 `DT_FLOAT8_E4M3FN`, `DT_FLOAT8_E5M2`, `DT_HIFLOAT8`，910B 的默认配置只有 `DT_INT8, DT_INT4`。

---

## 2. InferShape

**文件**: `op_host/add_rms_norm_dynamic_quant_infershape.cpp`

### 共同点（两平台完全共享）
- InferShape 和 InferDataType 逻辑完全一致，无平台分支
- y1 shape = x1 shape，x shape = x1 shape
- scale1/2 shape = x1 的 reduce 维度（去掉 gamma 对应的最后维度）
- 支持 unknown rank 场景
- dst_type 支持：INT8, HIFLOAT8, FLOAT8_E5M2, FLOAT8_E4M3FN, INT4

---

## 3. Tiling（核心区别所在）

**文件**: `op_host/add_rms_norm_dynamic_quant_tiling.cpp`, `add_rms_norm_dynamic_quant_tiling_arch35.cpp`, `add_rms_norm_dynamic_quant_tiling_empty.cpp`

### 3.1 调度入口

`Tiling4AddRmsNormDynamicQuant` 是统一入口，通过 `IsRegbaseSocVersion(context)` 区分：

```cpp
if (IsRegbaseSocVersion(context)) {
    // 950 路径
    if (isEmptyTensor) {
        AddRmsNormDynamicQuantEmptyTiling emptyTiling(context);
        return emptyTiling.DoTiling();
    }
    AddRmsNormDynamicQuantRegbaseTiling regbaseTiling(context);
    return regbaseTiling.DoTiling();
}
// 910B 路径
AddRmsNormDynamicQuantTilingHelper helper(context);
```

### 3.2 Tiling 数据结构

| 维度 | 910B | 950 |
|------|------|-----|
| TilingData 结构体 | `AddRmsNormDynamicQuantTilingData` | `AddRmsNormDynamicQuantRegbaseTilingData` |
| 核心字段 | useCore, numFirstDim, numLastDimAligned, firstDimPerCore, firstDimPerLoop, lastDimSliceLen... | numM, numN, baseM, baseN, baseNDtypeAlign, baseNReduceAlign, powerSplit, powerLoop, mPerCore, mLastCore |
| Empty tensor 结构体 | 无 | `AddRmsNormDynamicQuantEmptyTilingData` |
| 设计理念 | 按 firstDim/lastDim 二维切分 | 按 M/N 矩阵化切分，baseM×baseN 基于UB精确计算 |

### 3.3 Tiling Key 体系

**910B** (3 种策略):
| Key | 策略 | 适用场景 |
|-----|------|---------|
| 1 | Normal | D 维度较小，可多行同时处理 |
| 2 | SingleRow | D 维度适中，每次处理 1 行 |
| 3 | SliceD | D 维度很大，需要沿 D 维切分 |

**950** (Regbase，按功能组合编码):
| Key 范围 | 含义 |
|----------|------|
| 101/121/131/141/161/171 | SplitReduce 模式（N 维切分，需要 workspace） |
| 102/122/132/142/162/172 | Perf 模式（全载优化 + buffer reuse + Muls） |
| 199 | UNRUN（空数据不执行） |
| 500 | Empty tensor（gamma 最后一维为 0） |

> 注：原 Normal 模板（keys 100/120/130/140/160/170）已被优化的 Perf 模板完全覆盖并删除。

Key 编码规则：`100 + has_beta * 40 + smooth_offset * 10 + tiling_type`，其中 smooth_offset 由 smooth_scale1/2 是否存在决定。

### 3.4 UB 切分策略

**910B**:
- 简单三级选择：Normal → SingleRow → SliceD（依次尝试）
- `UB_RESERVED_BYTE = 768` 预留空间
- `ROW_FACTOR = 128`，scale 以 128 行为批次输出
- SliceD 固定 `SLICE_COL_LEN = 8864`（int4 为 8832）

**950** (优化后):
- 两级 tiling 模板选择：Perf（buffer reuse 优先） → SplitReduce（切 N）
- 通过 `CalFullLoadBaseM()` 基于 buffer reuse 模型精确计算 baseM
- Perf 模板：1-row 双缓冲输入 + baseM 行 xoutTmp，Muls 代替 Div，workspace = 0
- SplitReduce：需要 workspace 存中间 reduce 结果，workspace = `3 * coreNum * N * sizeof(float)`

### 3.5 Beta 支持

- 910B：通过 `betaFlag` 字段传递，UB 中条件分配 weightBuf04
- 950：通过 tiling key 编码区分（INPUT_KEY > 3 表示有 beta），编译期常量优化

### 3.6 Workspace

| 维度 | 910B | 950 |
|------|------|-----|
| Normal/SingleRow | sysWorkspace + 1B user | 16MB（DEFAULT_SYS_WORKSPACE） |
| SliceD/SplitReduce | sysWorkspace + useCore * numLastDim * sizeof(float) * rows | 3 * coreNum * N * sizeof(float) + 16MB |
| Empty tensor | 不支持 | 16MB |

---

## 4. Kernel

**文件**: `op_kernel/add_rms_norm_dynamic_quant_apt.cpp`（统一入口）

### 4.1 编译期分支

```cpp
#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 310
    // 950 (arch35) 路径
    #include "arch35/add_rms_norm_dynamic_quant_regbase.h"
    #include "arch35/add_rms_norm_dynamic_quant_regbase_perf.h"
    #include "arch35/add_rms_norm_dynamic_quant_regbase_split_reduce.h"
    #include "arch35/add_rms_norm_dynamic_quant_empty.h"
#else
    // 910B 路径
    #include "add_rms_norm_dynamic_quant_normal_kernel.h"
    #include "add_rms_norm_dynamic_quant_single_row_kernel.h"
    #include "add_rms_norm_dynamic_quant_cut_d_kernel.h"
#endif
```

### 4.2 Kernel 类对比

| 维度 | 910B | 950 (优化后) |
|------|------|-----|
| Normal | `KernelAddRmsNormDynamicQuantNormal` | （已删除，由 Perf 完全覆盖） |
| SingleRow | `KernelAddRmsNormDynamicQuantSingleRow` | （由 Perf 统一处理 baseM=1 场景） |
| SliceD | `KernelAddRmsNormDynamicQuantSliceD` | `KernelAddRmsNormDynamicQuantRegbaseSplitReduce` |
| Perf | 无 | `KernelAddRmsNormDynamicQuantRegbasePerf`（buffer reuse + Muls + pipeline） |
| Empty | 无 | `KernelAddRmsNormDynamicQuantEmpty` |

### 4.3 Kernel 实现细节对比

**910B Normal Kernel**:
- UB 使用 `TQue` + `TBuf` 管理，Double Buffer (`BUFFER_NUM=2`)
- reduce 使用自定义 `ReduceSumHalfInterval` / `ReduceMaxInplace`（`helper.h`）
- 量化路径：float → int32 → half → T_Y（通过 `SetDeqScale` + 三级 Cast）
- scale 批量输出（`scalesBuf` 分配 `2 * numRowsAligned * sizeof(float)`）

**910B SingleRow Kernel**:
- 每次处理 1 行，`ROW_FACTOR=128` 行为一批输出 scale
- UB 分配：inRowsQue(2*D*T), yQue(D*T), xBufFp32(D*float), yBufFp32(D*float), smoothBuf(D*T), scalesQue(2*128*float)
- reduce 使用 `ReduceSumHalfInterval`

**910B SliceD Kernel**:
- D 维度切分，`lastDimSliceLen = 8864`
- 需要 workspace 存储中间结果（smoothNorm 结果）
- 多次遍历：先累加平方和 → 计算 rstd → 再遍历计算 Norm + SmoothMax → 最后量化输出
- `localMax1/localMax2/localSum` 跨 slice 维护

**950 RegbasePerf Kernel** (优化后，主力路径):
- Buffer reuse 模型：输入 1-row 双缓冲，仅 xoutTmp 按 baseM 缩放
- Muls 替代 Div 量化：~26 cycles/vector 节省
- Batch ReduceMax + 双缓冲 PhaseAdd pipeline
- baseM 通过 `CalFullLoadBaseM` 精确计算，比原始 Normal 提升 2.5-3.5x
- Perf 覆盖所有 N（只要 1 行放得进 UB），workspace = 0

**950 RegbaseSplitReduce Kernel** (优化后，大 N 路径):
- N 维切分 reduce，需要 workspace 存中间结果
- 同样应用了 Muls 替代 Div 优化（`SubProcessScaleFast` + `ComputeYFast`）
- 适用于 N 极大、单行输入无法放入 UB 的场景

**950 Empty Kernel**:
- 处理 gamma 最后一维为 0 的场景
- 仅输出 scale（设为 -inf），不执行实际计算

### 4.4 Reduce 实现对比

| 维度 | 910B | 950 |
|------|------|-----|
| ReduceSum | `ReduceSumHalfInterval`（自定义，在 helper.h） | `NormCommon::ReduceSumRstd`（公共库） |
| ReduceMax | `ReduceMaxInplace`（自定义，在 helper.h） | `ComputeYScale` 模板内封装 |
| 对齐要求 | 32B block 对齐 | 512B Reduce 对齐（`ALING_FACTOR_512`） |

---

## 5. OpAPI

**文件**: `op_host/op_api/` 目录

### 5.1 V1 API: `aclnnAddRmsNormDynamicQuant`

| 维度 | 910B | 950 |
|------|------|-----|
| 参数 | 无 beta, 无 outputMask, 无 dstType 参数 | 同左（共用接口） |
| y 输出 dtype 校验 | `REGBASE_DTYPE_SUPPORT_LIST_Y`: int8/fp8_e4m3fn/fp8_e5m2/hifloat8 | 同列表（但通过 `IsRegbase()` 决定检查路径） |
| 空 tensor 处理 | 无特殊 Regbase 空tensor 路径 | Regbase 空tensor 时直接调用 L0 算子（不做 Contiguous） |
| dstType 映射 | `dstTypeMap`: {DT_INT8→2, DT_HIFLOAT8→34, DT_FLOAT8_E5M2→35, DT_FLOAT8_E4M3FN→36} | 同映射 |
| beta 参数 | 始终传 nullptr | 同 |
| outputMask | 始终传 nullptr | 同 |

### 5.2 V2 API: `aclnnAddRmsNormDynamicQuantV2`

| 维度 | 910B | 950 |
|------|------|-----|
| 参数 | 新增 beta, outputMask, dstType 不作为直接参数 | 同 |
| y 输出 dtype 校验列表 | `ASCEND910B_DTYPE_SUPPORT_LIST_Y_SCALE`: **INT8, INT4, INT32** | `ASCEND950_DTYPE_SUPPORT_LIST_Y_SCALE`: **INT8, HIFLOAT8, FLOAT8_E5M2, FLOAT8_E4M3FN** |
| INT4 处理 | 支持 INT4 输出，有 INT4→INT32 packing 逻辑 | 不支持 INT4 |
| outputMask 传递 | 原样传递给 L0 | **强制设为 nullptr**（`outputMaskIn = nullptr`） |
| y2Out 无效输出检查 | 无 | Regbase 时检查 y2Out shape 必须为 [1] |

### 5.3 L0 接口: `AddRmsNormDynamicQuant`（共用）

```cpp
// 两个重载，一个默认 dstType=INT8，一个可指定
const std::array<aclTensor*, 5> AddRmsNormDynamicQuant(..., int dstType, ...);
const std::array<aclTensor*, 5> AddRmsNormDynamicQuant(..., double epsilon, ...); // 默认 INT8
```

两平台共用此 L0 层，通过 `executor->AllocTensor` 分配输出 tensor，通过 `ADD_TO_LAUNCHER_LIST_AICORE` 启动算子。

---

## 6. Binary Config

**文件**: `op_host/config/ascend910b/add_rms_norm_dynamic_quant_binary.json`, `op_host/config/ascend950/add_rms_norm_dynamic_quant_binary.json`

### 910B 二进制配置（4 个 binary）

| Binary 名称 | 输入 dtype | 输出 dtype |
|-------------|-----------|-----------|
| AddRmsNormDynamicQuant_fp16 | float16 | int8 |
| AddRmsNormDynamicQuant_bf16 | bfloat16 | int8 |
| AddRmsNormDynamicQuant_fp16_int4 | float16 | int4 |
| AddRmsNormDynamicQuant_bf16_int4 | bfloat16 | int4 |

### 950 二进制配置（8 个 binary）

| Binary 名称 | 输入 dtype | 输出 dtype |
|-------------|-----------|-----------|
| AddRmsNormDynamicQuant_fp16_int8 | float16 | int8 |
| AddRmsNormDynamicQuant_bf16_int8 | bfloat16 | int8 |
| AddRmsNormDynamicQuant_fp16_fp8_e4m3fn | float16 | float8_e4m3fn |
| AddRmsNormDynamicQuant_bf16_fp8_e4m3fn | bfloat16 | float8_e4m3fn |
| AddRmsNormDynamicQuant_fp16_fp8_e5m2 | float16 | float8_e5m2 |
| AddRmsNormDynamicQuant_bf16_fp8_e5m2 | bfloat16 | float8_e5m2 |
| AddRmsNormDynamicQuant_fp16_hifloat8 | float16 | hifloat8 |
| AddRmsNormDynamicQuant_bf16_hifloat8 | bfloat16 | hifloat8 |

**关键区别**：910B 支持 INT4 输出，950 不支持；950 支持 FP8/HiFloat8 输出，910B 不支持。

### simplified_key.ini
两平台均使用 `default=0`，无差异。

---

## 7. 总结表

| 维度 | 910B | 950 (优化后) |
|------|------|-----|
| **架构代号** | 非Regbase（__CCE_AICORE__ ≠ 310） | Regbase / arch35（__CCE_AICORE__ == 310） |
| **Tiling 类** | `AddRmsNormDynamicQuantTilingHelper` | `AddRmsNormDynamicQuantRegbaseTiling` |
| **Tiling 策略** | Normal/SingleRow/SliceD（3 种） | RegbasePerf/RegbaseSplitReduce + Empty（3 种，Normal 已删除） |
| **Tiling Key** | 0, 1, 2, 3 | 101~172, 199, 500（keys 100~170 type 0 已删除） |
| **Kernel 文件** | op_kernel/ 根目录 | op_kernel/arch35/ 目录 |
| **Reduce 实现** | 自定义 ReduceSum/Max | 公共库 NormCommon |
| **输出 dtype** | INT8, INT4 | INT8, FP8_E4M3FN, FP8_E5M2, HIFLOAT8 |
| **二进制数量** | 4 | 8 |
| **Empty Tensor** | 不支持 | 支持（tiling key 500） |
| **Beta 输入** | 运行时 flag 控制 | 编译期常量（tiling key 编码） |
| **outputMask(V2)** | 原样传递 | 强制设为 nullptr |
| **INT4→INT32 packing** | 支持（V2 API） | 不支持 |
| **UB Double Buffer** | 使用（BUFFER_NUM=2） | 输入双缓冲（DB_BUF_CNT=2），输出 buffer_num=1 |
| **workspace(Perf)** | N/A | 0（buffer reuse 消除 workspace） |
| **workspace(SplitReduce)** | useCore * numLastDim * sizeof(float) | 3 * coreNum * N * sizeof(float) + 16MB |
| **量化路径** | float→int32→half→T_Y（3级Cast + Div） | `ComputeBatchScale` + `ComputeRowY`（Muls 替代 Div） |
