# CTCLossV3 A5(950) 迁移处理方案与依赖分析

## 1. 项目概述

### 1.1 迁移目标

将 `ctc_loss_v3` 算子从 A2/A3（910B/910_93）迁移到 A5（950），使其在 ascend950 平台上正确运行。

### 1.2 算子架构特点

CTCLossV3 采用**接口共享、内核分离**的设计模式：

- **aclnn 接口层**：由 `ctc_loss_v2` 统一提供 `aclnnCtcLoss` API，v3 不生成独立 aclnn 接口
- **内核层**：v2 和 v3 各自拥有独立的 kernel 实现，由 v2 的路由层根据平台条件分发

### 1.3 迁移层级判定

| 判定条件 | 结果 |
|---------|------|
| 性能关键路径 | 否 |
| 量化 Cast 链路复杂 | 否 |
| 950 新增数据类型（FP8/HiFloat8） | 否 |
| Scatter/Gather 操作 | 否 |
| **迁移层级** | **L1：基础适配** |

---

## 2. 依赖关系分析

### 2.1 依赖项总览

| 依赖项 | 所属工程 | 依赖类型 | 依赖说明 |
|--------|---------|---------|---------|
| `ctc_loss_v2` | `ops-nn/loss/ctc_loss_v2` | 构建依赖 + aclnn 接口依赖 | v3 复用 v2 的 `aclnnCtcLoss` API |
| `aclnnop/aclnn_ctc_loss.h` | `ctc_loss_v2/op_api/` | 头文件依赖 | v3 示例代码引用此头文件 |
| `l0op::CtcLossV2()` | `ctc_loss_v2/op_api/ctc_loss_v2.cpp` | 路由依赖 | aclnn 内部调用此函数进行 kernel 分发 |

### 2.2 具体依赖文件清单

#### 2.2.1 ctc_loss_v3 工程内依赖 ctc_loss_v2 的文件

| 文件路径 | 依赖方式 | 依赖内容 |
|---------|---------|---------|
| `op_host/CMakeLists.txt` | 构建系统依赖 | `DEPENDENCIES ctc_loss_v2` 声明 |
| `examples/test_aclnn_ctc_loss_v3.cpp` | 头文件包含 + 函数调用 | `#include "aclnnop/aclnn_ctc_loss.h"`，调用 `aclnnCtcLossGetWorkspaceSize()` 和 `aclnnCtcLoss()` |
| `README.md` | 文档交叉引用 | 链接指向 `../ctc_loss_v2/docs/aclnnCtcLoss.md` |

#### 2.2.2 ctc_loss_v2 工程中影响 v3 迁移的关键文件

| 文件路径 | 影响说明 |
|---------|---------|
| `op_api/ctc_loss_v2.cpp` | 包含 `CtcLossV2()` 路由函数，决定 950 上调用哪个 kernel |
| `op_api/ctc_loss_v2.h` | 声明 `l0op::CtcLossV2()` 和 `l0op::CtcLossV3()` |
| `op_api/aclnn_ctc_loss.cpp` | aclnn 接口实现，包含 dtype 校验和 `IsRegbase()` 判断 |
| `op_api/aclnn_ctc_loss.h` | `aclnnCtcLoss` API 声明 |
| `op_host/ctc_loss_v2_def.cpp` | v2 算子定义，已包含 `ascend950` 配置 |
| `op_kernel/ctc_loss_v2_apt.cpp` | v2 的 950 RegBase kernel 入口 |
| `op_host/arch35/ctc_loss_v2_tiling_arch35.cpp` | v2 的 950 独立 tiling |
| `op_host/arch35/ctc_loss_v2_tiling_arch35.h` | v2 的 950 tiling 数据结构 |

#### 2.2.3 ctc_loss_v3 工程中无 ctc_loss_v2 依赖的文件

| 文件路径 | 说明 |
|---------|------|
| `op_host/ctc_loss_v3_tiling.cpp` | 仅引用框架头文件 |
| `op_host/ctc_loss_v3_tiling.h` | 自定义 tiling 数据结构 |
| `op_host/ctc_loss_v3_def.cpp` | 算子定义，已含 ascend950 配置 |
| `op_kernel/ctc_loss_v3.cpp` | 910B/910_93 kernel 入口 |
| `op_kernel/ctc_loss_v3.h` | 910B/910_93 kernel 实现 |
| `op_kernel/ctc_loss_v3_apt.cpp` | 950 RegBase kernel 入口 |
| `op_kernel/arch35/ctc_loss_v3.h` | 950 kernel 实现 |
| `op_host/config/ascend950/*` | 950 编译配置 |
| `tests/ut/*` | 单元测试 |

---

## 3. 核心问题分析

### 3.1 问题一：950 路由到错误的 kernel

**现状**：`ctc_loss_v2/op_api/ctc_loss_v2.cpp` 中 `CtcLossV2()` 的路由逻辑：

```
950 上调用 aclnnCtcLoss
  → l0op::CtcLossV2()
    → IsregBaseAiCoreSupport() = true   (IsRegbase()=true, dtype匹配V3列表)
      → CtcLossAiCore()
        → ADD_TO_LAUNCHER_LIST_AICORE(CTCLossV2, ...)
          → 启动 CTCLossV2 kernel  ← 错误！应该启动 CTCLossV3
```

**根因**：`IsregBaseAiCoreSupport()` 返回 true 时，路由到 `CtcLossAiCore()`（启动 CTCLossV2 kernel），而非 `CtcLossV3AiCore()`（启动 CTCLossV3 kernel）。

**影响**：
- v3 已完成的 950 适配代码（`_apt.cpp` + `arch35/` + `config/ascend950/`）永远不会被调用
- 950 上实际运行的是 v2 的 SIMT kernel，而非 v3 的 RegBase kernel

### 3.2 问题二：alpha 输出 shape 对齐不一致

**现状**：`CtcLossNpuOutputShape()` 中 alpha 维度的对齐策略因平台而异：

| 平台 | alphaTailSizeAlign 计算 | 结果 |
|------|------------------------|------|
| 950 (IsRegbase=true) | `alphaTailSize`（不对齐） | 如 maxTargetLength=2 → alphaTailSize=5，align=5 |
| 910B/910_93 | `(alphaTailSize + 7) / 8 * 8`（8对齐） | 如 maxTargetLength=2 → alphaTailSize=5，align=8 |

但 v3 的 tiling 中始终做 8 对齐：

```cpp
alphaLength = NUM_TWO * maxTargetLength + 1;
int64_t alphaTailSizeAlign = (alphaLength + NUM_SEVEN) / EIGHT_ALIGN * EIGHT_ALIGN;
```

**影响**：如果 950 路由到 v3 kernel，aclnn 层分配的 alpha shape 未对齐，但 v3 kernel 期望 8 对齐，会导致内存越界。

### 3.3 问题三：IsV3AiCoreSupport 排除 950

```cpp
static bool IsV3AiCoreSupport(...) {
    auto SocVersion = GetCurrentPlatformInfo().GetSocVersion();
    if ((SocVersion != SocVersion::ASCEND910B) && (SocVersion != SocVersion::ASCEND910_93)) {
        return false;  // 950 被排除
    }
    ...
}
```

即使修复了路由优先级，`IsV3AiCoreSupport` 也会阻止 950 走 v3 路径。

---

## 4. 处理方案

### 4.1 方案总览

| 序号 | 改动项 | 改动位置 | 改动类型 |
|------|--------|---------|---------|
| 1 | 修改路由逻辑：950 路由到 CtcLossV3AiCore | `ctc_loss_v2/op_api/ctc_loss_v2.cpp` | **必须** |
| 2 | 扩展 IsV3AiCoreSupport 支持 950 | `ctc_loss_v2/op_api/ctc_loss_v2.cpp` | **必须** |
| 3 | 统一 alpha 输出 shape 对齐策略 | `ctc_loss_v2/op_api/ctc_loss_v2.cpp` | **必须** |
| 4 | 确认 v3 tiling 与 alpha 对齐一致 | `ctc_loss_v3/op_host/ctc_loss_v3_tiling.cpp` | 验证 |

### 4.2 改动 1：修改路由逻辑

**文件**：`ctc_loss_v2/op_api/ctc_loss_v2.cpp`

**修改位置**：`CtcLossV2()` 函数（约第 248 行）

**修改前**：

```cpp
if (IsregBaseAiCoreSupport(logProbs) && !targets->IsEmpty()) {
    return CtcLossAiCore(
        logProbs, targets, inputLengthsTensor, targetLengthsTensor, negLogLikelihood, logAlpha, blank, zeroInfinity,
        executor);
} else if (IsV3AiCoreSupport(logProbs, logAlpha, targets) && !targets->IsEmpty()) {
    return CtcLossV3AiCore(
        logProbs, targets, inputLengthsTensor, targetLengthsTensor, negLogLikelihood, logAlpha, blank, zeroInfinity,
        executor);
} else if (IsV2AiCoreSupport(logProbs, logAlpha, targets, inputLengthsTensor) && !targets->IsEmpty()) {
    return CtcLossAiCore(
        logProbs, targets, inputLengthsTensor, targetLengthsTensor, negLogLikelihood, logAlpha, blank, zeroInfinity,
        executor);
} else {
    return CtcLossAiCpu(
        logProbs, targets, inputLengthsTensor, targetLengthsTensor, negLogLikelihood, logAlpha, blank, zeroInfinity,
        executor);
}
```

**修改后**：

```cpp
if (IsregBaseAiCoreSupport(logProbs) && !targets->IsEmpty()) {
    return CtcLossV3AiCore(
        logProbs, targets, inputLengthsTensor, targetLengthsTensor, negLogLikelihood, logAlpha, blank, zeroInfinity,
        executor);
} else if (IsV3AiCoreSupport(logProbs, logAlpha, targets) && !targets->IsEmpty()) {
    return CtcLossV3AiCore(
        logProbs, targets, inputLengthsTensor, targetLengthsTensor, negLogLikelihood, logAlpha, blank, zeroInfinity,
        executor);
} else if (IsV2AiCoreSupport(logProbs, logAlpha, targets, inputLengthsTensor) && !targets->IsEmpty()) {
    return CtcLossAiCore(
        logProbs, targets, inputLengthsTensor, targetLengthsTensor, negLogLikelihood, logAlpha, blank, zeroInfinity,
        executor);
} else {
    return CtcLossAiCpu(
        logProbs, targets, inputLengthsTensor, targetLengthsTensor, negLogLikelihood, logAlpha, blank, zeroInfinity,
        executor);
}
```

**改动说明**：将 `IsregBaseAiCoreSupport` 分支从 `CtcLossAiCore`（CTCLossV2 kernel）改为 `CtcLossV3AiCore`（CTCLossV3 kernel），使 950 上正确路由到 v3。

### 4.3 改动 2：扩展 IsV3AiCoreSupport 支持 950

**文件**：`ctc_loss_v2/op_api/ctc_loss_v2.cpp`

**修改位置**：`IsV3AiCoreSupport()` 函数（约第 140 行）

**修改前**：

```cpp
static bool IsV3AiCoreSupport(const aclTensor* logProbs, const aclTensor* logAlpha, const aclTensor* targets)
{
    ...
    auto SocVersion = GetCurrentPlatformInfo().GetSocVersion();
    if ((SocVersion != SocVersion::ASCEND910B) && (SocVersion != SocVersion::ASCEND910_93)) {
        return false;
    }
    return CheckType(logProbs->GetDataType(), V3_AICORE_DTYPE_SUPPORT_LIST);
}
```

**修改后**：

```cpp
static bool IsV3AiCoreSupport(const aclTensor* logProbs, const aclTensor* logAlpha, const aclTensor* targets)
{
    ...
    auto SocVersion = GetCurrentPlatformInfo().GetSocVersion();
    if ((SocVersion != SocVersion::ASCEND910B) && (SocVersion != SocVersion::ASCEND910_93) &&
        !Ops::NN::AclnnUtil::IsRegbase()) {
        return false;
    }
    return CheckType(logProbs->GetDataType(), V3_AICORE_DTYPE_SUPPORT_LIST);
}
```

**改动说明**：增加 `IsRegbase()` 判断，允许 950 平台通过 SoC 版本校验。此改动确保即使路由优先级调整后，`IsV3AiCoreSupport` 也不会成为 950 走 v3 路径的阻碍。

### 4.4 改动 3：统一 alpha 输出 shape 对齐策略

**文件**：`ctc_loss_v2/op_api/ctc_loss_v2.cpp`

**修改位置**：`CtcLossNpuOutputShape()` 函数（约第 219 行）

**推荐方案：950 统一使用 8 对齐**

**修改前**：

```cpp
int64_t alphaTailSize = 2 * maxLength + 1;
int64_t alphaTailSizeAlign = (Ops::NN::AclnnUtil::IsRegbase()) ? alphaTailSize : (alphaTailSize + 7) / 8 * 8;
```

**修改后**：

```cpp
int64_t alphaTailSize = 2 * maxLength + 1;
int64_t alphaTailSizeAlign = (alphaTailSize + 7) / 8 * 8;
```

**改动说明**：移除 `IsRegbase()` 条件判断，所有平台统一 8 对齐。这样 v3 kernel 的 tiling 和 kernel 代码无需修改，910B 和 950 行为一致。

**对 v2 kernel 的影响**：v2 的 950 kernel（`ctc_loss_v2_apt.cpp`）使用独立的 `arch35/ctc_loss_v2_tiling_arch35.cpp` tiling，其 `laTargetStride` 等参数由 tiling 自行计算，alpha shape 由 aclnn 层分配后传入 kernel，8 对齐对 v2 kernel 无副作用。

### 4.5 验证项：v3 tiling 与 alpha 对齐一致性

**文件**：`ctc_loss_v3/op_host/ctc_loss_v3_tiling.cpp`

**当前状态**：v3 tiling 始终 8 对齐，与改动 3 后的 aclnn 层一致，无需修改。

```cpp
alphaLength = NUM_TWO * maxTargetLength + 1;
int64_t alphaTailSizeAlign = (alphaLength + NUM_SEVEN) / EIGHT_ALIGN * EIGHT_ALIGN;
```

---

## 5. v3 已完成的 L1 适配确认

以下 v3 的 L1 适配工作已就绪，无需额外修改：

| 适配项 | 文件 | 状态 |
|--------|------|------|
| `_def.cpp` 独立配置 | `op_host/ctc_loss_v3_def.cpp` | ✅ 已含 `ascend950` 配置，`opFile.value = "ctc_loss_v3_apt"` |
| `_apt.cpp` RegBase 入口 | `op_kernel/ctc_loss_v3_apt.cpp` | ✅ 已创建，include 指向 `arch35/ctc_loss_v3.h` |
| `arch35/` kernel 实现 | `op_kernel/arch35/ctc_loss_v3.h` | ✅ 已创建，BF16 条件编译已移除 |
| `config/ascend950/` | `op_host/config/ascend950/` | ✅ 已含 `ctc_loss_v3_binary.json` 和 `ctc_loss_v3_simplified_key.ini` |
| CMakeLists.txt | `op_host/CMakeLists.txt` | ✅ `DEPENDENCIES ctc_loss_v2` 声明正确 |

---

## 6. 实施步骤

### 步骤 1：修改 v2 路由层（改动 1 + 改动 2 + 改动 3）

修改 `ctc_loss_v2/op_api/ctc_loss_v2.cpp`，共 3 处改动：

1. `CtcLossV2()` 函数：`IsregBaseAiCoreSupport` 分支改为调用 `CtcLossV3AiCore`
2. `IsV3AiCoreSupport()` 函数：增加 `IsRegbase()` 判断
3. `CtcLossNpuOutputShape()` 函数：移除 `IsRegbase()` 条件，统一 8 对齐

### 步骤 2：编译验证

```bash
source <cann_path>/set_env.sh
bash build.sh --pkg --ops=ctc_loss_v3 --soc=ascend950 2>&1 | tee build.log
```

检查项：
- 编译通过，无报错
- `grep -n "[Ee]rror" build.log` 无关键错误
- 生成 run 包

### 步骤 3：功能验证

使用 `examples/test_aclnn_ctc_loss_v3.cpp` 在 950 环境上运行验证：

1. 确认 `aclnnCtcLoss` 在 950 上正确路由到 CTCLossV3 kernel
2. 确认输出结果与 910B 一致
3. 确认 BF16/FP16/FP32 数据类型均正常

### 步骤 4：回归验证

确认 910B/910_93 平台行为不受影响：

1. 路由逻辑：`IsregBaseAiCoreSupport` 在非 950 平台返回 false，不影响原有路由
2. alpha 对齐：910B/910_93 原本就是 8 对齐，改动 3 无影响
3. dtype 校验：`aclnn_ctc_loss.cpp` 中 `IsRegbaseSocVersion` 分支独立，不影响 910B 逻辑

---

## 7. 注意事项

### 7.1 共享 aclnn 接口算子的迁移通则

对于 v3 依赖 v2 aclnn 接口的算子族，迁移到 950 时**必须同步修改 v2 的路由层**。仅修改 v3 的代码是不够的，因为：

1. v3 使用 `ACLNNTYPE aclnn_exclude`，不生成独立 aclnn 接口
2. 所有调用都通过 v2 的 `aclnnCtcLoss` 进入
3. 路由逻辑在 v2 的 `op_api/ctc_loss_v2.cpp` 中，决定最终启动哪个 kernel

### 7.2 alpha shape 对齐的跨层一致性

alpha 输出的 shape 由三个层面共同决定，必须保持一致：

| 层面 | 文件 | 对齐策略 |
|------|------|---------|
| aclnn 输出 shape 分配 | `ctc_loss_v2.cpp` → `CtcLossNpuOutputShape()` | 改动后统一 8 对齐 |
| v3 tiling 计算 | `ctc_loss_v3_tiling.cpp` | 始终 8 对齐 |
| v3 kernel 使用 | `op_kernel/ctc_loss_v3.h` / `arch35/ctc_loss_v3.h` | 依赖 tiling 传入的值 |

任何一层的对齐策略不一致都会导致内存越界或数据错乱。

### 7.3 v2 kernel 在 950 上的保留

修改路由后，v2 的 950 适配代码（`ctc_loss_v2_apt.cpp` + `arch35/` + `config/ascend950/`）仍然需要保留，原因：

1. v2 kernel 可能被其他路径（如 AICPU fallback 升级）调用
2. v2 的 950 tiling 是独立的（`arch35/ctc_loss_v2_tiling_arch35.cpp`），与 v3 tiling 互不影响
3. 保持 v2 的完整性，便于后续维护

### 7.4 编译注意事项

| 注意项 | 说明 |
|--------|------|
| bisheng shebang | 编译前检查 `build/gen_bisheng_dir/bisheng` 首行是否有 `#!/bin/bash`，缺少则添加 |
| `--soc` 参数 | 必须使用双横线 `--soc=ascend950`，单横线会报 usage 错误 |
| OOM | 如编译进程被 Kill，减少并行线程 `-j4` |
| BF16 条件编译 | v3 的 `arch35/ctc_loss_v3.h` 中已移除 `__CCE_AICORE__ == 220` 和 `__NPU_ARCH__` 保护，确认无残留 |

### 7.5 ToFloat<> 潜在问题

950 上 `ToFloat<>` 仅支持 `bfloat16_t`/`fp8_e5m2_t`/`fp8_e4m3fn_t` 等新类型。如果 v3 的 `arch35/ctc_loss_v3.h` 中存在对非 BF16 类型调用 `ToFloat<>` 的情况，需要先 ReinterpretCast 为 `bfloat16_t`：

```cpp
// 错误：
logProbBlank = ToFloat(logProbBlankTensor.GetValue(0));

// 修复：
logProbFirstChar = ToFloat(logProbFirstTensor.template ReinterpretCast<bfloat16_t>().GetValue(0));
```

---

## 8. 修改文件汇总

| 文件 | 改动类型 | 改动内容 |
|------|---------|---------|
| `ctc_loss_v2/op_api/ctc_loss_v2.cpp` | **修改** | 路由逻辑 + IsV3AiCoreSupport + alpha 对齐（3处） |
| `ctc_loss_v3/op_host/ctc_loss_v3_tiling.cpp` | 验证 | 确认 alpha 8 对齐与 aclnn 层一致 |
| `ctc_loss_v3/op_kernel/arch35/ctc_loss_v3.h` | 验证 | 确认无 ToFloat<> 兼容问题 |

---

## 9. 依赖项名称汇总

### 9.1 构建依赖

| 依赖名称 | 声明位置 | 说明 |
|---------|---------|------|
| `ctc_loss_v2` | `ctc_loss_v3/op_host/CMakeLists.txt` 的 `DEPENDENCIES` | v3 复用 v2 的 aclnn 接口层 |

### 9.2 头文件依赖

| 头文件 | 来源 | 引用文件 |
|--------|------|---------|
| `aclnnop/aclnn_ctc_loss.h` | `ctc_loss_v2/op_api/` | `ctc_loss_v3/examples/test_aclnn_ctc_loss_v3.cpp` |
| `ctc_loss_v2.h` | `ctc_loss_v2/op_api/` | `ctc_loss_v2/op_api/aclnn_ctc_loss.cpp` |

### 9.3 函数调用依赖

| 函数 | 声明位置 | 调用位置 |
|------|---------|---------|
| `aclnnCtcLossGetWorkspaceSize()` | `ctc_loss_v2/op_api/aclnn_ctc_loss.h` | `ctc_loss_v3/examples/test_aclnn_ctc_loss_v3.cpp` |
| `aclnnCtcLoss()` | `ctc_loss_v2/op_api/aclnn_ctc_loss.h` | `ctc_loss_v3/examples/test_aclnn_ctc_loss_v3.cpp` |
| `l0op::CtcLossV2()` | `ctc_loss_v2/op_api/ctc_loss_v2.h` | `ctc_loss_v2/op_api/aclnn_ctc_loss.cpp` |
| `l0op::CtcLossNpuOutputShape()` | `ctc_loss_v2/op_api/ctc_loss_v2.h` | `ctc_loss_v2/op_api/ctc_loss_v2.cpp`、`aclnn_ctc_loss.cpp` |

### 9.4 框架/平台依赖

| 依赖项 | 说明 |
|--------|------|
| `Ops::NN::AclnnUtil::IsRegbase()` | 950 平台标识判断，影响路由和 dtype 校验 |
| `platform_ascendc::PlatformAscendC` | tiling 中获取核心数和 UB 大小 |
| `ADD_TO_LAUNCHER_LIST_AICORE` | kernel 启动宏，需匹配正确的 OP_TYPE |

---

## 10. 风险评估

| 风险项 | 等级 | 说明 | 缓解措施 |
|--------|------|------|---------|
| 路由修改影响 910B/910_93 | 低 | `IsregBaseAiCoreSupport` 在非 950 返回 false | 回归测试验证 |
| alpha 对齐修改影响 v2 kernel | 低 | v2 950 使用独立 tiling，alpha shape 由 aclnn 分配 | 功能测试验证 |
| v3 arch35 kernel 运行时错误 | 中 | BF16 条件编译、ToFloat 兼容性 | 编译 + 上板验证 |
| v2 路由层修改引入回归 | 中 | 修改涉及核心路由逻辑 | 910B/910_93 全量回归 |
