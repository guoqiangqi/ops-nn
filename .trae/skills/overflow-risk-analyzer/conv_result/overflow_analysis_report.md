# Ascend C 代码检视报告：conv3d_v2 整数溢出风险分析

## 检视类别
数值运算安全 — 整数溢出（AscendC 算子溢出模式）

## 检视范围
`/root/workspace/ops-nn/conv/conv3d_v2/` 全部源文件（host tiling + kernel）

## 参考规范
- `01_numeric_operations.md` — C++安全编码规范 - 数值运算安全
- `02_ascendc_overflow_patterns.md` — AscendC算子溢出模式

---

## 风险点汇总

| # | 缩略标签 | 文件:行号 | 问题描述 | 严重级别 |
|---|---------|----------|---------|---------|
| 1 | `OVF-TIL` | `conv3d_base_tiling.cpp:766-768` | workspace 计算 uint32 乘法链溢出 | 🟡 中 |
| 2 | `OVF-MUL` | `conv3d_v2_base_tiling.cpp:707` | kernelHxkernelW 乘法链 uint32→uint64 | 🟢 低 |
| 3 | `OVF-MUL` | `conv3d_v2_base_tiling.cpp:712` | nL0xk0 uint32 乘法溢出 | 🟢 低 |
| 4 | `OVF-MUL` | `conv3d_v2_base_tiling_check_limits.cpp:99` | weightShapeValue 乘法链 uint32→uint64 | 🟢 低 |
| 5 | `OVF-CHK` | `conv3d_v2_base_tiling_check_limits.cpp` | 缺少跨维度乘积上限校验 | 🟡 中 |

---

## 详细分析

### 风险点 #1 🟡 `OVF-TIL` — Workspace 计算 uint32 乘法链溢出

**文件**: `op_host/op_tiling/conv3d_base_tiling.cpp:760-773`

```cpp
// 行 766-769
wssize += numBlocksRes.batchDim * numBlocksRes.nDim * numBlocksRes.mDim *
          numBlocksRes.doDim * numBlocksRes.groupDim * WORKSPACE_NUM *
          tilingData_.convApiTiling.nL0 * tilingData_.convApiTiling.mL0 *
          Conv3dApiTiling::g_dtypeSizeTab.at(engine_->conv3dApiTiling_.cubeInfo.madType);
```

**假设检验过程**:
- **H0**: 该代码段安全（乘积不溢出 uint32_t）
- **H1**: 乘法链在 uint32_t 域溢出

**证据收集**:

| 证据类型 | 分析 | 分值 |
|---------|------|------|
| `OVF-TIL` 规范违反 | 所有操作数均为 `uint32_t`（`batchDim`, `nDim`, `mDim`, `doDim`, `groupDim`, `nL0`, `mL0`），8个因子连乘，`static_cast<size_t>` 在赋值时才隐式发生，溢出已在 32 位域发生 | +40% |
| 上下文防御缺失 | 作用域内无对乘积上限的显式校验 | +30% |

**自信值**: 70% → **判定存在风险**

**分析**: Block 维度乘积受 AI Core 总数约束（通常 ≤ 128），但 `nL0 × mL0 × dtypeSize` 额外因子放大后，理论最大可达 `128 × 2 × 131072 × 4 ≈ 1.3×10⁸`（L0C 256KB），当前尚在 uint32_t 范围内。但若将来 L0 缓冲增大或 `WORKSPACE_NUM` 变大，存在溢出可能。

**修复建议**（修复模式 5）:
```cpp
// 乘法链开头显式提升到 size_t
wssize += static_cast<size_t>(numBlocksRes.batchDim) * numBlocksRes.nDim * numBlocksRes.mDim *
          numBlocksRes.doDim * numBlocksRes.groupDim * WORKSPACE_NUM *
          tilingData_.convApiTiling.nL0 * tilingData_.convApiTiling.mL0 *
          Conv3dApiTiling::g_dtypeSizeTab.at(engine_->conv3dApiTiling_.cubeInfo.madType);
```

---

### 风险点 #2 🟢 `OVF-MUL` — kernelHxkernelW 乘法链 uint32→uint64

**文件**: `op_host/op_tiling/arch35/conv3d_v2_base_tiling.cpp:707`

```cpp
tilingData_.convApiTiling.kernelHxkernelW =
    tilingData_.convApiTiling.kernelH * tilingData_.convApiTiling.kernelW;
```

**假设检验过程**:
- **H0**: 安全
- **H1**: uint32_t 乘法溢出

**证据**: `kernelH` 和 `kernelW` 为 `uint32_t`，结果赋给 `uint64_t kernelHxkernelW`。典型的 OVF-MUL 模式。

**误报排除**: Load3D 指令限制 `kernelH ≤ 511`、`kernelW ≤ 511`，乘积最大 `511×511 = 261,121 << UINT32_MAX`，实际不可能溢出。

**自信值**: 10%（被硬件约束排除）→ **判定为低风险**

---

### 风险点 #3 🟢 `OVF-MUL` — nL0xk0 uint32 乘法

**文件**: `op_host/op_tiling/arch35/conv3d_v2_base_tiling.cpp:712`

```cpp
tilingData_.convApiTiling.nL0xk0 = tilingData_.convApiTiling.nL0 * k0;
// nL0xk0 字段为 uint32_t
```

**误报排除**: `nL0` 受 L0 缓冲大小严格约束（`≤ L0BSize / (k0 × weightDTypeSize)`），典型值 16-128，`k0` 为 16/32，乘积 < 4096，远小于 `UINT32_MAX`。

**自信值**: 5% → **判定为低风险**

---

### 风险点 #4 🟢 `OVF-MUL` — CheckLoad3DWeight weightShapeValue

**文件**: `op_host/op_tiling/arch35/conv3d_v2_base_tiling_check_limits.cpp:99`

```cpp
uint64_t weightShapeValue = shapeInfo_.kh * shapeInfo_.kw * k0;
// kh,kw 为 uint32_t，k0 为 uint32_t，乘法在 32 位域完成
```

**分析**: 当 `GetLoad3dMaxFilterHW()` 返回 0（非 3D 格式）时，kh/kw 不经过 Load3D 限制。理论上若 kh,kw 极大（如 > 16384），乘法可能溢出。但实际卷积核尺寸不可能达到此量级。且后续检查 `weightShapeValue > MAX_16_BIT_NUM(65535)` 即使溢出绕过，也不影响正确性（溢出后的错误小值可能导致误通过，但概率极低且需要 kh×kw×k0 恰好 wrap 到 ≤ 65535）。

**自信值**: 5% → **判定为低风险**

---

### 风险点 #5 🟡 `OVF-CHK` — 缺少跨维度乘积上限校验

**文件**: `op_host/op_tiling/arch35/conv3d_v2_base_tiling_check_limits.cpp`

**分析**: Tiling 侧做了 Load3D/DataCopy/FixPipe 指令约束校验（单个维度范围），但缺少对 `groupNum × K × N` 等跨维度乘积的上限校验。由于 kernel 侧已将维度收窄为 `uint32_t`（参见 `TConv3DTiling` 结构体中 `orgCi`, `orgCo`, `singleCoreGroups` 等字段的类型收窄 OVF-NARR），乘积溢出只能由 tiling 侧防御。

**现有防护**: `conv3d_api_tiling_base.cpp:954-978` 的 `CheckParamsOverflow()` 使用了 `MulWithOverflowCheck` 对 fmap/weight/output 的 tensor 总大小做 uint64 溢出校验，覆盖了主要场景。但该函数未校验 `groupNum × K × N × sizeof(T)` 用于 workspace 的乘积。

**修复建议**（修复模式 6）:
在 `CheckInstructionLimits()` 或新增校验函数中追加：
```cpp
OP_TILING_CHECK(kAxis > 0 && nAxis > UINT32_MAX / kAxis, ...,
    "k × n exceeds UINT32_MAX");
```

---

## 整体评估

| 维度 | 评价 |
|------|------|
| Host 侧溢出防护 | 🟢 较好 — `CheckParamsOverflow()` 使用了 `MulWithOverflowCheck` 模板对主要 tensor 路径做校验 |
| Kernel 侧乘法安全 | 🟢 较好 — 关键路径（`fmapOneBatchSize`, `outputOneBatchSize`）乘法中 `uint64_t` 操作数在链首，自动提升 |
| Tiling 类型收窄 | 🟡 可控 — `TConv3DTiling` 中维度字段收窄为 `uint32_t`，但各 rank 单维度通常可放入 32 位 |
| Workspace 计算 | 🟡 建议加固 — OVF-TIL 模式虽在当前硬件约束下实际不溢出，但代码层面缺少防护 |
| 跨 group 累加 | 🟢 无风险 — 本算子是 conv3d，未发现跨 group 循环累加模式（与 Matmul AlltoAll 不同） |

**结论**: 代码整体整数安全水平较好，关键路径有 `MulWithOverflowCheck` 防护。建议对 workspace 计算（风险点 #1）做防御性加固，采用修复模式 5 在乘法链开头加 `static_cast<size_t>`。

---

## 附录：扫描文件清单

共扫描源文件 81 个，重点分析以下关键文件：

### Host Tiling 侧
- `op_host/op_tiling/arch35/conv3d_v2_base_tiling.cpp` — tiling 主流程、SetAdditionalTilingInfo
- `op_host/op_tiling/arch35/conv3d_v2_base_tiling_check_limits.cpp` — 指令约束校验
- `op_host/op_tiling/arch35/conv3d_v2_base_tiling.h` — tiling 类声明
- `op_host/op_tiling/arch35/conv3d_v2_tiling.h` — tiling 数据结构定义
- `op_host/op_tiling/conv3d_base_tiling.cpp` — base tiling、workspace 计算、PostTiling
- `op_host/op_tiling/conv3d_api_tiling.cpp` — API tiling 入口
- `op_host/op_tiling/conv3d_api_tiling_base.cpp` — CheckParamsOverflow、SetFinalTiling
- `op_host/op_tiling/conv3d_api_tiling_algorithm.cpp` — L0/L1 tiling 决策
- `op_host/op_tiling/conv3d_api_tiling_utils.cpp` — LCM/Gcd 辅助函数
- `op_host/op_tiling/conv3d_common_utils.h` — MulWithOverflowCheck、CeilDiv 等公共工具

### Kernel 侧
- `op_kernel/conv3d_v2_tiling_data.h` — kernel 侧 tiling 数据结构
- `op_kernel/arch35/conv3d_v2_common_func.h` — kernel 初始化、fmapOneBatchSize 计算
- `op_kernel/arch35/conv3d_v2_instr_impl.h` — LoadAL1 指令实现

### OVF-NARR 类型收窄速查

Tiling struct `TConv3DTiling` 中以下字段从 `int64_t`（GE shape API 返回类型）收窄为 `uint32_t`：

| 字段 | tiling 定义类型 (conv3d_v2_tiling.h) | kernel struct 类型 (conv3d_v2_tiling_data.h) |
|------|-------------------------------------|---------------------------------------------|
| `orgCi` | `uint32_t` | `uint32_t` |
| `orgCo` | `uint32_t` | `uint32_t` |
| `singleCoreCo` | `uint32_t` | `uint32_t` |
| `singleCoreCi` | `uint32_t` | `uint32_t` |
| `singleCoreGroups` | `uint32_t` | — |
| `groups` | `uint32_t` | `uint32_t` |
| `kernelH`/`kernelW`/`kernelD` | `uint32_t` | `uint32_t` |
| `mL0`/`kL0`/`nL0` 等 L0/L1 参数 | `uint32_t` | `uint32_t` |

以上收窄为合理设计（单 rank 维度可放入 32 位），但 Kernel 侧基于这些字段做乘法时仍在 32 位域，需在 Tiling 侧完成乘积校验。
