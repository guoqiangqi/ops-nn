# SIMT Renorm 算子设计方案评审报告

**评审日期**: 2026-07-01  
**评审文件**: `docs/DESIGN_SIMT.md` (设计方案) + `op_kernel/arch35/renorm_simt.h` (实现代码)  
**参考代码**: 现有 SIMD 实现 (`renorm.h`, `renorm_common.h`, `renorm_tiling_data.h`, `renorm_tiling.cpp`, `renorm.cpp`, `renorm_tiling_key.h`)  
**评审方法**: 设计实现一致性检查 + 逐条款假设检验驱动检视  

---

## 评审总结

| 编号 | 评审要点 | 结论 | 置信度 |
|------|---------|------|--------|
| 1 | Scale 计算逻辑正确性 (R-01) | **FAIL** | HIGH (100%) |
| 2 | Scalar-V 跨流水同步 (P-02) | **FAIL** | HIGH (100%) |
| 3 | DCache 一致性 (N-01) | **FAIL** | HIGH (100%) |
| 4 | APT 模板匹配 | **FAIL** | HIGH (100%) |
| 5 | Workspace 设计 | **WARN** | HIGH (90%) |
| 6 | SIMT 约束 | **PASS** | HIGH (95%) |
| 7 | normMode 分支完整性 | **PASS** | HIGH (95%) |
| 8 | 文件修改清单一致性 | **WARN** | HIGH (90%) |

**总体结论: 不通过**

设计文档本身质量良好，正确识别了 R-01/P-02/N-01 三个 HIGH 级风险并给出了正确的修复方案。但实现代码 `renorm_simt.h` **未落实设计文档声称的任何一项修复**，三个 HIGH 级 bug 全部原样保留。此外，APT 模板集成（tiling_key.h / renorm.cpp / renorm_tiling.cpp）完全未实施，SIMT 路径无法被编译期选中，当前代码不具备可运行性。

---

## 评审点 1: Scale 计算逻辑正确性 (R-01)

### 结论: FAIL (置信度: HIGH 100%)

### 假设检验

**假设**: 设计文档 §5.3 声称修复 R-01，实现代码应使用与 SIMD 路径 `ComputeScale` 一致的逻辑。

**证据链**:

1. SIMD 路径正确逻辑 — `renorm_common.h` 第75-82行 `ComputeScale`:
```cpp
__aicore__ inline float ComputeScale(float norm, float maxNorm, float eps)
{
    if (norm > maxNorm) {
        float denom = (norm > eps) ? norm : eps;
        return maxNorm / denom;
    }
    return 1.0f;
}
```

2. 设计文档 §5.3 声称的正确逻辑（与 ComputeScale 一致）:
```cpp
if (norm > maxNorm_) {
    float denom = max(norm, eps_);
    scale = maxNorm_ / denom;
} else {
    scale = 1.0f;
}
```

3. 实际实现代码 — `renorm_simt.h` 第294行:
```cpp
float scale = (norm > eps_) ? (maxNorm_ / norm) : 0.0f;
```

**差异分析**:

| 维度 | 正确逻辑 (ComputeScale) | 实现代码 (buggy) | 后果 |
|------|------------------------|-----------------|------|
| 缩放条件 | `norm > maxNorm` | `norm > eps` | 当 `eps < norm <= maxNorm` 时，不应缩放却执行了缩放 |
| 未缩放时的值 | `1.0f` (保持原值) | `0.0f` (置零) | 当 `norm <= eps` 时，输出被错误地全部置零 |
| 除法分母保护 | `max(norm, eps)` | `norm` (无保护) | 当 `norm` 极小但 > eps 时，可能除零或放大误差 |

**自信值计算**: 设计文档明确标注该代码为"错误代码"并给出了正确版本，实现代码与"错误代码"完全一致 → 100% 确认违规。

### 修复建议

在 `renorm_simt.h` 中 include `renorm_common.h`，并直接调用 `ComputeScale`:

```cpp
#include "common/renorm_common.h"  // 添加 include

// Phase 2 循环内，第294行替换为:
float scale = ComputeScale(norm, maxNorm_, eps_);
scalesLocal.SetValue(i, scale);
```

---

## 评审点 2: Scalar-V 跨流水同步 (P-02)

### 结论: FAIL (置信度: HIGH 100%)

### 假设检验

**假设**: 设计文档 §5.2 声称使用 `renorm_common.h` 中的 `ScalarSqrt`/`ScalarPow` 函数（带正确的 S_V/V_S 事件链），实现代码应调用这些函数。

**证据链**:

1. 设计文档 §5.2 明确要求:
> 使用 `renorm_common.h` 中的 `ScalarSqrt` / `ScalarPow` 函数，这些函数已实现正确的 S_V/V_S 同步链

2. `renorm_common.h` 中 `ScalarSqrt` 的正确同步模式 (第194-215行):
```cpp
Duplicate(tmpBuf, 0.0f, FP32_ALIGN);
{ V_S event }                    // V→S 同步
tmpBuf.SetValue(0, val);         // S: 标量写入
{ S_V event }                    // S→V 同步
Sqrt(tmpBuf, tmpBuf, FP32_ALIGN);
{ V_S event }                    // V→S 同步
return tmpBuf.GetValue(0);       // S: 标量读取
```

3. 实际实现代码 — `renorm_simt.h` 第270-289行:
```cpp
// p=2 路径 (第273-277行):
tmpLocal.SetValue(0, rawNorm);   // S: 标量写入
PipeBarrier<PIPE_V>();           // 仅同步 V 管道内部，不保证 S→V 可见性!
Sqrt(tmpLocal, tmpLocal, 1);     // V: 可能读到旧数据
PipeBarrier<PIPE_V>();           // 仅同步 V 管道内部，不保证 V→S 可见性!
norm = tmpLocal.GetValue(0);     // S: 可能读到旧数据

// general p 路径 (第280-289行): 同样使用 PipeBarrier<PIPE_V> 代替 S_V/V_S
```

4. `renorm_simt.h` 第14-18行 include 列表中**没有** `#include "common/renorm_common.h"`。

**差异分析**:

| 维度 | 设计要求 (ScalarSqrt) | 实现代码 | 问题 |
|------|----------------------|---------|------|
| include | `#include "common/renorm_common.h"` | 缺失 | 无法调用 ScalarSqrt/ScalarPow |
| S→V 同步 | `HardEvent::S_V` | `PipeBarrier<PIPE_V>()` | PipeBarrier 仅同步 V 管道内部，不保证 Scalar 写入对 Vector 可见 |
| V→S 同步 | `HardEvent::V_S` | `PipeBarrier<PIPE_V>()` | 不保证 Vector 写入对 Scalar 可见 |
| 向量操作元素数 | `FP32_ALIGN` (8) | `1` | 可能不满足对齐要求 |
| Maxs 保护 | `ScalarPow` 中有 `Maxs(tmpBuf, tmpBuf, eps, FP32_ALIGN)` | 实现用 `rawNorm > eps_ ? rawNorm : eps_` 在标量侧做 | 逻辑等价但同步链不正确 |

**附加发现**: Phase 2 中 `scalesLocal.SetValue(i, scale)` (第295行，Scalar 写) 后使用 `V_MTE3` 同步 (第299-301行)，但 `V_MTE3` 仅保证 V 管道对 MTE3 可见，不保证 Scalar 写入对 MTE3 可见。正确做法应先 `S_V` 再 `V_MTE3`。

**自信值计算**: 设计文档明确指出 `PipeBarrier<PIPE_V>()` 无法保证 Scalar 写入可见，实现代码恰使用了被明确否定的模式 → 100% 确认违规。

### 修复建议

```cpp
#include "common/renorm_common.h"  // 添加 include

// Phase 2 循环内替换为:
if (normMode_ == SIMT_NORM_MODE_P_POSITIVE && p_ != 1.0f) {
    if (p_ == 2.0f) {
        norm = ScalarSqrt(tmpLocal, rawNorm);
    } else {
        float safeRawNorm = rawNorm > eps_ ? rawNorm : eps_;
        norm = ScalarPow(tmpLocal, safeRawNorm, 1.0f / p_, eps_);
    }
}
float scale = ComputeScale(norm, maxNorm_, eps_);
scalesLocal.SetValue(i, scale);

// 循环结束后，添加 S_V 同步再 V_MTE3:
TEventID eSv = GetTPipePtr()->FetchEventID(HardEvent::S_V);
SetFlag<HardEvent::S_V>(eSv);
WaitFlag<HardEvent::S_V>(eSv);
// 然后才是 V_MTE3 同步...
```

---

## 评审点 3: DCache 一致性 (N-01)

### 结论: FAIL (置信度: HIGH 100%)

### 假设检验

**假设**: 设计文档 §7 声称在 Phase 1→2 和 Phase 2→3 之间添加 `DataCacheCleanAndInvalid`，实现代码应包含这些调用。

**证据链**:

1. 设计文档 §7.1 (Phase 1→2):
> 在 Phase 1 完成后、Phase 2 开始前，调用 `DataCacheCleanAndInvalid` 刷新 DCache 到 GM

2. 设计文档 §7.2 (Phase 2→3):
> 在 Phase 2 MTE3 写完成后、Phase 3 开始前，调用 `DataCacheCleanAndInvalid` invalidate DCache

3. 实际实现代码 — `renorm_simt.h` `Process()` 方法 (第224-316行):
   - Phase 1 VF_CALL (第240-244行) → 直接 DataCopyPad (第258行)，**无 DCache flush**
   - Phase 2 MTE3_MTE2 同步 (第306-308行) → 直接 Phase 3 VF_CALL (第311-315行)，**无 DCache invalidate**

4. 全文搜索 `DataCacheCleanAndInvalid` 在 `renorm_simt.h` 中: **0 处匹配**。

**风险分析**:

| 阶段过渡 | 数据生产者 | 数据消费者 | 缺失 DCache 操作的后果 |
|---------|-----------|-----------|----------------------|
| Phase 1→2 | SIMT 标量写 (DCache) | SIMD MTE2 读 (从 GM) | DCache 脏行未刷新到 GM，MTE2 读到旧数据 |
| Phase 2→3 | SIMD MTE3 写 (到 GM) | SIMT 标量读 (从 DCache) | DCache 中缓存行 stale，标量读到旧数据 |

**自信值计算**: 设计文档提供了完整的 `DataCacheCleanAndInvalid` 代码示例，实现代码中完全不存在该调用 → 100% 确认违规。

### 修复建议

在 `Process()` 方法中添加 DCache 操作:

```cpp
// Phase 1 VF_CALL 之后、Phase 2 DataCopyPad 之前:
{
    GlobalTensor<float> tmpGm;
    tmpGm.SetGlobalBuffer(normsGm_ + startSlice_, slicesThisCore_);
    DataCacheCleanAndInvalid<float, CacheLine::ENTIRE_DATA_CACHE,
        DcciDst::CACHELINE_OUT>(tmpGm);
}

// Phase 2 MTE3_MTE2 同步之后、Phase 3 VF_CALL 之前:
{
    GlobalTensor<float> tmpGm;
    tmpGm.SetGlobalBuffer(scalesGm_ + startSlice_, slicesThisCore_);
    DataCacheCleanAndInvalid<float, CacheLine::ENTIRE_DATA_CACHE,
        DcciDst::CACHELINE_OUT>(tmpGm);
}
```

注意: 需要将 `normsGm_` / `scalesGm_` 从 `__gm__ float*` 改为 `GlobalTensor<float>` 或通过 `SetGlobalBuffer` 构造临时 GlobalTensor。

---

## 评审点 4: APT 模板匹配

### 结论: FAIL (置信度: HIGH 100%)

### 假设检验

**假设**: 设计文档 §9 要求在 3 个文件中新增 USE_SIMT 维度，实现代码应已完成这些修改。

**证据链**:

1. 设计文档 §9.1 — `renorm_tiling_key.h` 应新增 USE_SIMT:
```cpp
ASCENDC_TPL_ARGS_DECL(Renorm,
    ASCENDC_TPL_DATATYPE_DECL(D_T_X, ...),
    ASCENDC_TPL_UINT_DECL(USE_SIMT, 1, ASCENDC_TPL_UI_LIST, 0, 1)  // 新增
);
```

2. 实际 `renorm_tiling_key.h` 第16-18行 — **未修改**:
```cpp
ASCENDC_TPL_ARGS_DECL(Renorm,
    ASCENDC_TPL_DATATYPE_DECL(D_T_X, C_DT_FLOAT, C_DT_FLOAT16, C_DT_BF16, ASCENDC_TPL_INPUT(0))
    // 缺少 USE_SIMT 维度
);
```

3. 设计文档 §9.3 — `renorm.cpp` 应新增 USE_SIMT 模板参数:
```cpp
template <typename D_T_X, uint32_t USE_SIMT>
__global__ __aicore__ void renorm(...)
```

4. 实际 `renorm.cpp` 第13-14行 — **未修改**:
```cpp
template <typename D_T_X>
__global__ __aicore__ void renorm(...)
```

5. 设计文档 §9.2 — `renorm_tiling.cpp` 应新增 SIMT 路径选择:
```cpp
uint32_t useSimt = (blockSize <= SIMT_BLOCKSIZE_THRESHOLD) ? 1 : 0;
ASCENDC_TPL_SEL_PARAM(context, dType, useSimt);
```

6. 实际 `renorm_tiling.cpp` 第257-258行 — **未修改**:
```cpp
uint32_t dType = static_cast<uint32_t>(dataType);
ASCENDC_TPL_SEL_PARAM(context, dType);  // 缺少 useSimt 参数
```

**后果**: SIMT 路径无法被编译期选中，`RenormSimt` 类永远不会被实例化，当前代码不具备可运行性。

**自信值计算**: 三个文件的当前内容与设计要求的修改后内容明确不一致 → 100% 确认未实施。

### 修复建议

按设计文档 §9 修改三个文件:
1. `renorm_tiling_key.h`: 添加 `ASCENDC_TPL_UINT_DECL(USE_SIMT, ...)` 和对应的 `ASCENDC_TPL_SEL` 条目
2. `renorm.cpp`: 添加 `uint32_t USE_SIMT` 模板参数和 `if constexpr (USE_SIMT)` 分支
3. `renorm_tiling.cpp`: 添加 `useSimt` 变量和 `ASCENDC_TPL_SEL_PARAM(context, dType, useSimt)`

---

## 评审点 5: Workspace 设计

### 结论: WARN (置信度: HIGH 90%)

### 假设检验

**假设**: 设计文档 §8 描述的 workspace 布局和大小计算应在 Host 侧和 Kernel 侧均正确实现。

**证据链**:

1. Kernel 侧偏移 — `renorm_simt.h` 第209-210行:
```cpp
normsGm_ = (__gm__ float*)workspace;
scalesGm_ = normsGm_ + sliceCount_;
```
- `normsGm_` 指向 workspace 起始
- `scalesGm_ = normsGm_ + sliceCount_`，因为 `normsGm_` 是 `float*`，加 `sliceCount_` 等于偏移 `sliceCount_ * sizeof(float)` 字节
- **正确**

2. Host 侧 workspace 分配 — `renorm_tiling.cpp` 第167-173行:
```cpp
static ge::graphStatus GetWorkspaceSize(gert::TilingContext* context)
{
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = WS_SYS_SIZE;  // WS_SYS_SIZE = 0
    return ge::GRAPH_SUCCESS;
}
```
- **未实现** SIMT 路径的 workspace 分配
- 设计要求 `currentWorkspace[0] = sliceCount * sizeof(float) * 2`，但实际仍返回 0

3. Host 侧调度配置 — 设计 §3.4 要求:
```cpp
context->SetScheduleMode(1);
context->SetLocalMemorySize(ubSize - DCACHE_SIZE);
```
- `renorm_tiling.cpp` 中**未实现**这两个调用

4. 潜在类型问题 — `normsGm_` / `scalesGm_` 声明为 `__gm__ float*` (第155-156行)，但 `DataCopyPad` API 通常要求 `GlobalTensor<T>` 参数。SIMD 路径使用 `GlobalTensor<D_T_X>` (renorm.h 第52-53行)。`DataCopyPad(normsLocal, normsGm_[startSlice_], ...)` 中 `normsGm_[startSlice_]` 返回引用而非 GlobalTensor，可能导致编译错误。

**自信值计算**: Kernel 侧偏移计算逻辑正确，但 Host 侧完全未实现，且存在潜在类型不匹配 → 90% 确认问题。

### 修复建议

1. 在 `renorm_tiling.cpp` 的 `GetWorkspaceSize` 或 `RenormTilingFunc` 中添加:
```cpp
if (useSimt) {
    currentWorkspace[0] = static_cast<size_t>(sliceCount * sizeof(float) * 2);
    context->SetScheduleMode(1);
    context->SetLocalMemorySize(ubSize - DCACHE_SIZE);
}
```
2. 将 `normsGm_` / `scalesGm_` 改为 `GlobalTensor<float>` 类型，或使用 `SetGlobalBuffer` 构造。

---

## 评审点 6: SIMT 约束

### 结论: PASS (置信度: HIGH 95%)

### 假设检验

**假设**: 实现代码应遵守 SIMT 编程约束规范（constexpr 线程数、LAUNCH_BOUND 与 Dim3 一致、VF_CALL 启动、参数大小限制）。

**证据链**:

1. 编译期线程数 — `renorm_simt.h` 第25行:
```cpp
constexpr uint32_t SIMT_THREAD_NUM = 512;
```
- **正确**: 使用 constexpr，非 tilingData 运行时变量

2. LAUNCH_BOUND 与 Dim3 一致性:
- 第42行: `LAUNCH_BOUND(SIMT_THREAD_NUM)` (ComputeNorm)
- 第91行: `LAUNCH_BOUND(SIMT_THREAD_NUM)` (ApplyScale)
- 第119行: `LAUNCH_BOUND(SIMT_THREAD_NUM)` (WriteZeros)
- 第233行: `Simt::Dim3(SIMT_THREAD_NUM)` (Process 中调用)
- 第312行: `Simt::Dim3(SIMT_THREAD_NUM)` (Process 中调用)
- **正确**: 三处使用同一 constexpr 常量

3. VF_CALL 启动方式 — 使用 `Simt::VF_CALL<...>(Simt::Dim3(...), args...)`
- **正确**: 符合 SIMT 编程约束

4. VF 参数大小限制 (28x32bit):
- `RenormSimtComputeNorm`: 2(__gm__ T*) + 2(__gm__ float*) + 6*2(int64_t) + 1(float) + 1(int32_t) = 16 units
- `RenormSimtApplyScale`: 3*2(__gm__ T* / __gm__ float*) + 5*2(int64_t) = 16 units
- `RenormSimtWriteZeros`: 1*2(__gm__ T*) + 5*2(int64_t) = 12 units
- **正确**: 均在 28x32bit 限制内

5. `__launch_bounds__` 范围: 512 在 1-2048 范围内，每个线程可用 64 个寄存器
- **正确**

6. `__simt_vf__` 修饰符: 三个 VF 函数均有 `__simt_vf__ __aicore__ LAUNCH_BOUND(SIMT_THREAD_NUM)` 修饰
- **正确**

**自信值计算**: 所有 SIMT 编程约束均满足 → 95% 确认通过（5% 保留给未验证的 powf 在 SIMT 中的可用性）。

---

## 评审点 7: normMode 分支完整性

### 结论: PASS (置信度: HIGH 95%)

### 假设检验

**假设**: 实现代码应覆盖所有 4 个 normMode 分支。

**证据链**:

| normMode | Phase 1 (ComputeNorm) | Phase 2 (Process 循环) | Phase 3 / 快捷路径 | 覆盖 |
|----------|----------------------|----------------------|-------------------|------|
| P_POSITIVE (0) | 第62-70行: p=2 求平方和, p=1 求绝对值和, general p 求 |x|^p | 第270-291行: p=2 做 sqrt, general p 做 pow(1/p) | Phase 3 ApplyScale | ✓ |
| P_ZERO (1) | 第71-74行: count(x!=0) | 跳过变换 (rawNorm 即最终 norm) | Phase 3 ApplyScale | ✓ |
| P_INF (2) | 第75-79行: max(|x|) | 跳过变换 | Phase 3 ApplyScale | ✓ |
| MAXNORM_ZERO (3) | 不进入 Phase 1 | 不进入 Phase 2 | 第231-237行: WriteZeros 快捷路径 | ✓ |

**注意**: Phase 2 中 P_POSITIVE 的 sqrt/pow 变换存在同步 bug（已在评审点 2 中记录），但分支覆盖本身是完整的。

**自信值计算**: 4 个分支全部有对应的处理路径 → 95% 确认通过。

---

## 评审点 8: 文件修改清单一致性

### 结论: WARN (置信度: HIGH 90%)

### 假设检验

**假设**: 设计文档 §10 的文件修改清单应与"现有 SIMD 代码不变"的要求一致，且实现应按清单执行修改。

**证据链**:

1. 设计文档 §10 文件清单:

| 文件 | 设计标注 | 与"SIMD 不变"要求一致性 |
|------|---------|----------------------|
| `renorm.h` | 不变 | ✓ 现有 SIMD 核心代码 |
| `renorm_common.h` | 不变 | ✓ 复用 ScalarSqrt/ScalarPow/ComputeScale |
| `renorm_tiling_data.h` | 不变 | ✓ SIMT 模式由 APT 模板参数决定，无需新增 TilingData 字段 |
| `renorm_simt.h` | 修改 | ✓ 新增 SIMT 实现 |
| `renorm_tiling_key.h` | 修改 | ✓ 新增 USE_SIMT 维度 |
| `renorm.cpp` | 修改 | ✓ 新增模板参数分支 |
| `renorm_tiling.cpp` | 修改 | ✓ 新增路径选择和 workspace |

- **设计清单本身正确**: 与"现有 SIMD 代码不变"要求一致

2. 实际修改状态:

| 文件 | 设计要求 | 实际状态 | 一致性 |
|------|---------|---------|--------|
| `renorm_simt.h` | 修改 (修复 R-01/P-02/N-01, include renorm_common.h) | 已修改但 3 个 bug 未修复, 缺少 include | ✗ |
| `renorm_tiling_key.h` | 修改 (新增 USE_SIMT) | 未修改 | ✗ |
| `renorm.cpp` | 修改 (新增 USE_SIMT 模板参数) | 未修改 | ✗ |
| `renorm_tiling.cpp` | 修改 (SIMT 路径选择, workspace, SetScheduleMode) | 未修改 | ✗ |
| `renorm.h` | 不变 | 未修改 | ✓ |
| `renorm_common.h` | 不变 | 未修改 | ✓ |
| `renorm_tiling_data.h` | 不变 | 未修改 | ✓ |

**自信值计算**: 设计清单正确，但 4 个应修改的文件中仅 1 个被修改且修改不完整 → 90% 确认问题。

---

## 附加发现

### 附加发现 A: Phase 2 GetValue 后缺少 MTE2→S 同步

**位置**: `renorm_simt.h` 第258-267行

**问题**: `DataCopyPad` (MTE2 写 UB) 后使用 `MTE2_V` 同步，但随后 `GetValue` (S 读 UB)。`MTE2_V` 仅保证 MTE2 写入对 V 管道可见，不保证对 Scalar 管道可见。

**正确做法**: 应使用 `MTE2_S` 或 `MTE2_V` + `V_S` 链式同步。

### 附加发现 B: 向量 API 元素数为 1 而非 FP32_ALIGN

**位置**: `renorm_simt.h` 第275行 `Sqrt(tmpLocal, tmpLocal, 1)`, 第283行 `Log(tmpLocal, tmpLocal, 1)` 等

**问题**: `ScalarSqrt`/`ScalarPow` 使用 `FP32_ALIGN` (8) 个元素，实现代码使用 1。部分向量 API 可能要求元素数对齐到 8，使用 1 可能导致未定义行为。

**建议**: 改用 `ScalarSqrt`/`ScalarPow` 后自动解决此问题。

### 附加发现 C: __gm__ 指针与 GlobalTensor 类型不匹配

**位置**: `renorm_simt.h` 第155-156行 `__gm__ float* normsGm_` / `scalesGm_`，第258行 `DataCopyPad(normsLocal, normsGm_[startSlice_], ...)`

**问题**: `DataCopyPad` API 通常接受 `GlobalTensor<T>` 参数，`__gm__ float*` 的 `operator[]` 返回引用而非 GlobalTensor。SIMD 路径使用 `GlobalTensor<D_T_X>` (renorm.h 第52-53行)。

**建议**: 将 `normsGm_` / `scalesGm_` 改为 `GlobalTensor<float>`，使用 `SetGlobalBuffer` 初始化。

### 附加发现 D: UB→GM DataCopyPad 参数不一致

**位置**: `renorm_simt.h` 第303行 `DataCopyPad(scalesGm_[startSlice_], scalesLocal, copyParams, padParams)`

**问题**: SIMD 路径的 UB→GM `DataCopyPad` (renorm_common.h 第140行) 不传 `padParams`，实现代码传了 `padParams`。两种重载的行为可能不同。

**建议**: 参照 SIMD 路径，UB→GM `DataCopyPad` 不传 `padParams`。

---

## 修复优先级

| 优先级 | 问题 | 影响 |
|--------|------|------|
| P0 (阻断) | 评审点 4: APT 模板未实现 | SIMT 路径无法编译选中，代码不可运行 |
| P0 (阻断) | 评审点 1: R-01 Scale 计算 bug | 精度错误：norm<=eps 时输出全零，norm<=maxNorm 时不必要缩放 |
| P0 (阻断) | 评审点 3: N-01 DCache 一致性缺失 | 数据竞争：Phase 2/3 可能读到旧数据 |
| P1 (严重) | 评审点 2: P-02 Scalar-V 同步不足 | 数据竞争：Scalar 写入可能对 Vector 不可见 |
| P1 (严重) | 评审点 5: Host 侧 workspace 未分配 | 运行时崩溃：workspace 为 0 字节 |
| P2 (一般) | 附加发现 A: MTE2→S 同步缺失 | 潜在数据竞争 |
| P2 (一般) | 附加发现 C: 类型不匹配 | 潜在编译错误 |
| P3 (低) | 附加发现 B/D: API 用法细节 | 潜在兼容性问题 |

---

## 总体结论

**不通过**

设计文档 `DESIGN_SIMT.md` 质量良好:
- 正确识别了 R-01 (Scale 计算错误)、P-02 (Scalar-V 同步不足)、N-01 (DCache 一致性) 三个 HIGH 级风险
- 给出了与 SIMD 参考实现 (`ComputeScale`, `ScalarSqrt`, `ScalarPow`) 一致的正确修复方案
- 三阶段混合 SIMT/SIMD 架构设计合理
- SIMT 约束 (constexpr 线程数、LAUNCH_BOUND、VF_CALL) 遵守正确
- normMode 分支覆盖完整
- 文件修改清单与"现有 SIMD 代码不变"要求一致

但实现代码 `renorm_simt.h` 存在严重问题:
1. **设计声称修复的 3 个 HIGH 级 bug (R-01/P-02/N-01) 全部未落实**，错误代码原样保留
2. **APT 模板集成完全未实施**，3 个集成文件 (tiling_key.h / renorm.cpp / renorm_tiling.cpp) 未修改
3. **Host 侧 workspace 和调度配置未实现**，workspace 大小为 0
4. 存在 4 个附加问题 (MTE2→S 同步、API 元素数、类型不匹配、DataCopyPad 参数)

**建议**: 实现者应严格对照设计文档 §5.2/§5.3/§7/§8/§9 逐条落实修改，特别是:
1. include `renorm_common.h` 并调用 `ComputeScale` / `ScalarSqrt` / `ScalarPow`
2. 添加 Phase 1→2 和 Phase 2→3 的 `DataCacheCleanAndInvalid` 调用
3. 完成 tiling_key.h / renorm.cpp / renorm_tiling.cpp 的 APT 模板集成
4. 实现 Host 侧 workspace 分配和 `SetScheduleMode` / `SetLocalMemorySize`

---

*评审报告结束*
