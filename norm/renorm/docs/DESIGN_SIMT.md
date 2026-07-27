# SIMT Renorm 算子设计方案（纯 SIMT 版）

## 1. 概述

### 1.1 背景

renorm 算子已有完整 SIMD 实现（68 精度用例 PASS），但在 blockSize=1 的 stride 访问场景下性能极差：
- shape=(1,21,19,9,9,255), p=2, dim=5: blockSize=1, 性能 758x 慢于目标(80us)
- shape=(9,7,131073), p=2, dim=2: blockSize=1, 性能 1235x 慢于目标(100us)

根因：blockSize=1 时，SIMD 每个元素需 MTE2 加载(32B 对齐)→Cast→V 计算→MTE3 存储，同步开销远大于计算量。

### 1.2 目标

新增 SIMT 路径（tilingKey=USE_SIMT），针对小 blockSize 场景优化：
- 保持现有 SIMD 代码不变
- 通过 APT tilingKey 在编译期选择 SIMT/SIMD 路径
- 纯 SIMT 单 VF 函数：每个线程独立完成 norm 计算→scale→写 output

### 1.3 适用场景

- 触发条件：`blockSize <= SIMT_BLOCKSIZE_THRESHOLD`（初始值 16）
- 目标架构：A5 (dav-3510 / ascend950)

## 2. 架构设计：纯 SIMT 单阶段

```
┌──────────────────────────────────────────────┐
│              RenormSimt (纯 SIMT)             │
│                                               │
│  每个线程通过 grid-stride loop 处理 slice：    │
│                                               │
│  for each slice:                              │
│    1. 遍历所有元素，计算 raw norm（直接 GM 读）│
│    2. 标量变换：sqrtf / powf（线程局部变量）   │
│    3. 计算 scale（与 ComputeScale 逻辑一致）   │
│    4. 再次遍历元素，乘以 scale，写 output      │
│                                               │
│  无需 GM workspace                            │
│  无需 DCache 同步                             │
│  无需 SIMD/SIMT 跨范式同步                     │
└──────────────────────────────────────────────┘
```

### 2.1 路径选择

- `maxNorm=0` 且 `USE_SIMT=1`: SIMT 直接写零
- `maxNorm>0` 且 `USE_SIMT=1`: SIMT 计算 norm→scale→apply
- `USE_SIMT=0`: 现有 SIMD 路径（不变）

### 2.2 与混合方案对比

| 维度 | 混合 SIMT/SIMD（已废弃） | 纯 SIMT（采用） |
|------|------------------------|----------------|
| GM workspace | sliceCount*8 字节 | 不需要 |
| DCache 同步 | 需要 DataCacheCleanAndInvalid | 不需要 |
| Scalar-V 同步 | 需要 S_V/V_S 事件 | 不需要 |
| 代码复杂度 | 高（3 阶段+跨范式同步） | 低（单 VF 函数） |
| 元素读取次数 | 2 次（Phase1 + Phase3） | 2 次（norm + apply） |
| 标量数学 | SIMD 向量化 sqrt/pow | SIMT 标量 sqrtf/powf |

## 3. Tiling 设计

### 3.1 多核切分

沿 dim 轴切分，与现有 SIMD 路径一致：
- `slicesPerCore = CeilDiv(sliceCount, usedCoreNum)`
- `startSlice = blockIdx * slicesPerCore`
- `slicesThisCore = min(startSlice + slicesPerCore, sliceCount) - startSlice`

### 3.2 SIMT 线程分配

- 编译期线程数：`SIMT_THREAD_NUM = 512`（**待定**，后续根据性能数据调整）
- `LAUNCH_BOUND(SIMT_THREAD_NUM)` 必须与 `Simt::Dim3(SIMT_THREAD_NUM)` 一致
- Grid-stride loop：每个线程处理 `ceil(slicesThisCore / SIMT_THREAD_NUM)` 个 slice

### 3.3 SIMT 路径选择条件

```cpp
// 待定值，后续根据性能数据调整
constexpr int64_t SIMT_BLOCKSIZE_THRESHOLD = 16;
bool useSimt = (blockSize <= SIMT_BLOCKSIZE_THRESHOLD);
```

### 3.4 调度模式

SIMT 路径需要 `context->SetScheduleMode(1)`：batch mode，确保所有核同时启动。

纯 SIMT 不使用 UB（无 TPipe/TBuf），因此不需要 SetLocalMemorySize。

## 4. VF 函数设计

### 4.1 函数签名

```cpp
template <typename T>
__simt_vf__ __aicore__ LAUNCH_BOUND(SIMT_THREAD_NUM)
inline void RenormSimtProcess(
    __gm__ T* inputGm,
    __gm__ T* outputGm,
    int64_t sliceCount, int64_t blockSize, int64_t numBlocks,
    int64_t startSlice, int64_t slicesThisCore,
    float p, float maxNorm, float eps, int32_t normMode);
```

### 4.2 计算逻辑

每个线程通过 grid-stride loop 处理多个 slice，对每个 slice 执行 4 步：

```
for (s = tid; s < slicesThisCore; s += SIMT_THREAD_NUM):
    sliceIdx = startSlice + s

    // maxNorm=0: 直接写零
    if (normMode == MAXNORM_ZERO):
        for each element: outputGm = 0
        continue

    // Step 1: 计算 raw norm（直接 GM 标量读）
    norm = 0.0f
    for (b = 0; b < numBlocks; ++b):
        for (e = 0; e < blockSize; ++e):
            val = (float)inputGm[...]
            switch (normMode):
                case P_POSITIVE: norm += val^2 | |val| | powf(|val|, p)
                case P_ZERO:     if val!=0: norm += 1
                case P_INF:      norm = max(norm, |val|)

    // Step 2: 标量变换（sqrtf/powf，线程局部变量）
    if (normMode == P_POSITIVE && p != 1.0f):
        if (p == 2.0f): norm = sqrtf(norm)
        else: norm = powf(max(norm, eps), 1.0f / p)

    // Step 3: 计算 scale（R-01 修复：与 ComputeScale 一致）
    if (norm > maxNorm):
        scale = maxNorm / max(norm, eps)
    else:
        scale = 1.0f

    // Step 4: 应用 scale，写 output（直接 GM 标量读写）
    for (b = 0; b < numBlocks; ++b):
        for (e = 0; e < blockSize; ++e):
            val = (float)inputGm[...]
            outputGm[...] = (T)(val * scale)
```

### 4.3 normMode 分支

| normMode | 条件 | raw norm 计算 | 变换 |
|----------|------|--------------|------|
| P_POSITIVE | p>0, p!=inf | sum(|x|^p) | sqrtf(p=2) 或 powf(1/p) |
| P_ZERO | p=0 | count(x!=0) | 无 |
| P_INF | p=inf | max(|x|) | 无 |
| MAXNORM_ZERO | maxNorm=0 | 不计算 | 直接写零 |

### 4.4 Scale 计算（R-01 修复）

```cpp
// 正确逻辑（与 SIMD 路径 ComputeScale 一致）
if (norm > maxNorm) {
    float denom = max(norm, eps);
    scale = maxNorm / denom;
} else {
    scale = 1.0f;  // norm 未超限，不缩放
}
```

## 5. 同步设计

纯 SIMT 方案无需跨范式同步：

- **无 DCache 同步**：不通过 GM workspace 中转数据，scale 保存在线程局部变量
- **无 Scalar-V 同步**：所有标量数学（sqrtf/powf）在 SIMT 线程内完成，不涉及 Vector 管道
- **无 MTE2/V/MTE3 同步**：直接 GM 标量读写，不经过 UB
- `SetScheduleMode(1)` 确保所有核同时启动

## 6. Workspace 设计

**纯 SIMT 不需要 workspace**。scale 保存在线程局部变量，不需要 GM 中转。

Host 侧 workspace 分配保持 `WS_SYS_SIZE = 0`，与 SIMD 路径一致。

## 7. APT 模板设计

### 7.1 TilingKey 声明 (renorm_tiling_key.h)

新增 `USE_SIMT` UINT 维度：

```cpp
ASCENDC_TPL_ARGS_DECL(Renorm,
    ASCENDC_TPL_DATATYPE_DECL(D_T_X, C_DT_FLOAT, C_DT_FLOAT16, C_DT_BF16, ASCENDC_TPL_INPUT(0)),
    ASCENDC_TPL_UINT_DECL(USE_SIMT, 1, ASCENDC_TPL_UI_LIST, 0, 1)
);

ASCENDC_TPL_SEL(
    // USE_SIMT=0 (SIMD, 原有路径)
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_DATATYPE_SEL(D_T_X, C_DT_FLOAT),
        ASCENDC_TPL_UINT_SEL(USE_SIMT, 0)),
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_DATATYPE_SEL(D_T_X, C_DT_FLOAT16),
        ASCENDC_TPL_UINT_SEL(USE_SIMT, 0)),
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_DATATYPE_SEL(D_T_X, C_DT_BF16),
        ASCENDC_TPL_UINT_SEL(USE_SIMT, 0)),
    // USE_SIMT=1 (SIMT, 新增路径)
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_DATATYPE_SEL(D_T_X, C_DT_FLOAT),
        ASCENDC_TPL_UINT_SEL(USE_SIMT, 1)),
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_DATATYPE_SEL(D_T_X, C_DT_FLOAT16),
        ASCENDC_TPL_UINT_SEL(USE_SIMT, 1)),
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_DATATYPE_SEL(D_T_X, C_DT_BF16),
        ASCENDC_TPL_UINT_SEL(USE_SIMT, 1)),
);
```

### 7.2 Host 侧 TilingKey 选择 (renorm_tiling.cpp)

```cpp
uint32_t dType = static_cast<uint32_t>(dataType);
uint32_t useSimt = (blockSize <= SIMT_BLOCKSIZE_THRESHOLD) ? 1 : 0;
if (useSimt) {
    context->SetScheduleMode(1);
}
ASCENDC_TPL_SEL_PARAM(context, dType, useSimt);
```

### 7.3 Kernel 入口 (renorm.cpp)

```cpp
#include "arch35/renorm.h"
#include "arch35/renorm_simt.h"

template <typename D_T_X, uint32_t USE_SIMT>
__global__ __aicore__ void renorm(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(RenormTilingData);
    GET_TILING_DATA_WITH_STRUCT(RenormTilingData, tilingData, tiling);
    if constexpr (USE_SIMT) {
        NsRenorm::RenormSimt<D_T_X> op;
        op.Init(x, y, workspace, &tilingData);
        op.Process();
    } else {
        NsRenorm::Renorm<D_T_X> op;
        op.Init(x, y, &tilingData);
        op.Process();
    }
}
```

## 8. 文件修改清单

| 文件 | 修改类型 | 说明 |
|------|---------|------|
| `op_kernel/arch35/renorm_simt.h` | 重写 | 纯 SIMT 单 VF 函数，R-01 修复 |
| `op_kernel/arch35/renorm_tiling_key.h` | 修改 | 新增 USE_SIMT UINT 维度 |
| `op_kernel/renorm.cpp` | 修改 | 新增 USE_SIMT 模板参数，include renorm_simt.h |
| `op_host/arch35/renorm_tiling.cpp` | 修改 | 新增 SIMT 路径选择、SetScheduleMode |
| `op_kernel/arch35/renorm.h` | **不变** | 现有 SIMD 代码 |
| `op_kernel/arch35/renorm_common.h` | **不变** | SIMD 路径仍复用 |
| `op_kernel/arch35/renorm_tiling_data.h` | **不变** | 无需新增字段 |

## 9. 风险分析与缓解

| ID | 风险 | 等级 | 缓解措施 |
|----|------|------|---------|
| R-01 | Scale 计算逻辑 | HIGH | **已修复**：norm>maxNorm 才缩放，否则 scale=1.0 |
| R-02 | powf/sqrtf 在 SIMT 可用性 | LOW | 已确认 SIMT 支持浮点数学函数 |
| R-03 | ASCENDC_TPL_UINT_DECL 语法 | LOW | 代码库 100+ 处使用，语法正确 |
| P-04 | SIMT 线程数过大 | MEDIUM | 512 线程（待定），仅标量寄存器，无 UB 消耗，后续根据性能调整 |
| P-05 | blockSize 阈值不合理 | MEDIUM | 初始值 16（待定），后续根据性能数据调优 |
| R-08 | spec.yaml supported_chips | LOW | 实现后更新 |

## 10. 验证计划

### 10.1 精度验证
复用现有 6 个测试脚本，确保 SIMT 路径精度与 SIMD 一致。

### 10.2 性能验证
使用 perf_renorm.py 验证两个性能用例（target=80us/100us）。

### 10.3 回归验证
确保 blockSize > 阈值时仍走 SIMD 路径。
