# FakeQuantWithMinMaxVarsPerChannel 需求文档

## 修订记录

| 版本 | 修订内容 | 修订时间 | 修订人(gitId) |
|-----|---------|---------|-------|
| v1.0 | 初始版本 | 2026-05-21 | tianye |
| v1.1 | 基于 DESIGN_REVIEW v1.0 / ISSUE-TIL-1 反馈，追加 **C ≤ 4096 (Cmax)** 约束 | 2026-05-21 | tianye |
| v1.2 | 基于 CP2 用户反馈，移除 v1.1 引入的 `C ≤ 4096 (Cmax)` 硬限制，引入尾轴二维切分（`tileN × tileC`）支持任意 C | 2026-05-21 | tianye |
| **v2.0** | **基于 CP2 用户反馈"全面对齐 skill 但本算子只有 per-channel；只做 Native PC 流程，完全遵循 skill"**：(1) 算子定位明确为**静态量化 / per-channel (尾轴) / fake-quant / PER_MODE=2 (Native PC)**；(2) §4.0 算子类别由 "Elementwise + 尾轴 Broadcast" 修订为 "静态量化 / 尾轴 per-channel / fake-quant（PER_MODE=2，Native PC）"；(3) §2 运行环境的"编程范式"由"RegBase（由 architect 在 1.3 决策）" 收敛为"**RegBase（VF Compute 主干）+ 普通 kernel-side（UB staging/DataCopy）**"；(4) §9.2 风险评估同步标注"已落地 skill §2 Native PC 标准（详见 DESIGN.md v2.0）"；其他需求条目（输入输出规格、数据类型、属性、精度标准、调用方式、ACLNN API 定义、约束与要求、范围限制）**保持 v1.2 不变**——因为本次重构是 Tiling/Kernel 实现路径的全面对齐，不改变算子语义、输入输出、属性、精度要求** | **2026-05-21** | **tianye** |

---

## ⚠️ 本次开发范围限制（醒目位置）

**本次开发范围严格限定为「以编译通过为目标」**，**仅**完成以下事项：

| 类别 | 范围 |
|------|------|
| ✅ **包含** | <ul><li>需求分析（本文档）</li><li>aclnnAPI 接口规范文档（仅接口规范，不含可运行调用示例）</li><li>详细设计（DESIGN.md，含 Tiling / Kernel 方案）</li><li>方案评审（DESIGN_REVIEW.md）</li><li>主线代码开发（A1-Main：op_host 的 OpDef + Tiling、op_kernel 的 Kernel 实现）</li><li>自定义算子包编译通过，Kernel 二进制生成</li></ul> |
| ❌ **不做** | <ul><li>1.4 测试设计</li><li>阶段二 B 轨道 ST 用例开发</li><li>阶段二 A2 轨道 UT 开发</li><li>汇合验证、测试工程师验收</li><li>阶段三性能验收</li><li>阶段四上库（含调用示例代码、代码检视、开发总结）</li></ul> |

**验收标准**：A1-Main 编译产物（op_host 库、Kernel 二进制）生成成功，无编译错误。

> 备注：aclnnAPI 接口文档仍正常生成（标识只支持 fp32 + ascend950 + 尾轴 per-channel），调用示例占位即可。

---

## 1. 需求背景

- **需求来源**：将 TBE DSL 旧实现（`canndev/ops/built-in/tbe/impl/dynamic/fake_quant_with_min_max_vars_per_channel.py`）以 **AscendC 编程范式** 重写，适配 ascend950（arch35 / RegBase），形成新的自定义算子包。
- **基线对齐**：
  - [ ] 框架 API（如 PyTorch, 版本:）
  - [ ] 论文公式（论文标题:）
  - [x] **用户给定公式**（公式来源：`canndev` 仓的 TBE DSL 参考实现，逐步算法在 §4.1 数学公式中完整记录）

### 模型结构分析（可选）

本算子为单算子，非融合算子，无需模型结构分析。

---

## 2. 运行环境

| 项 | 值 |
|----|----|
| **服务器型号** | Atlas A5 训练/推理系列产品（ascend950 PR/DT） |
| **芯片号** | **ascend950**（仅此一款，不兼容其他芯片） |
| **编译宏架构** | **DAV_3510**（arch35） |
| **编程范式** | **RegBase（VF Compute 主干）+ 普通 kernel-side（UB staging / DataCopy）**：Compute 主干在 `__VEC_SCOPE__` 内用 `Reg::*` MicroAPI；UB staging / 标量预计算（PrepareChannelScalarsForSegment）走普通 kernel-side LocalTensor API。本路径由 architect 在 v2.0 方案设计阶段最终确定（详见 DESIGN.md v2.0 §3.5）|
| **CANN 工具包** | `/home/tianye/Ascend/cann-9.0.0/`（CANN 9.0.0） |
| **设备状态** | 当前环境无物理 NPU 设备（模拟/编译环境），与"以编译通过为目标"的范围一致 |

---

## 3. 调用方式

| 调用方式 | 是否支持 | 说明 |
|---------|---------|------|
| ACLNN 调用 | √（接口文档生成，不含可运行示例） | aclnn 接口规范在本次范围内输出，但**不实现 op_api 通路**（用户明确"不拓展通路和验证"） |
| GE IR 构图 | × | 本次范围外 |
| torch_npu 单算子 | × | 本次范围外 |
| torch.compile 入图 | × | 本次范围外 |
| GE 图模式-静态 shape | × | 本次范围外 |
| GE 图模式-动态 shape | × | 本次范围外 |

> 备注：根据用户原始需求"只做 tiling/kernel 的方案设计和代码开发。不拓展通路和验证"，本次仅产出 op_host（含算子定义、Tiling）与 op_kernel；不构建 op_api / op_graph / examples 通路。aclnnAPI 接口文档作为**接口规范规划**输出，便于后续扩展。

---

## 4. 算子规格

### 4.0 基本信息

| 项 | 值 |
|----|----|
| 算子名称 | `FakeQuantWithMinMaxVarsPerChannel` |
| Op Type | `FakeQuantWithMinMaxVarsPerChannel` |
| 算子类别 | **静态量化 / 尾轴 per-channel / fake-quant（PER_MODE=2，Native PC）**（对齐 `ascend-quant-ops-design` skill §2 静态量化标准；详见 DESIGN.md v2.0 §1.1）|
| 仓规划 | `operators/fake_quant_with_min_max_vars_per_channel/` |

### 4.1 数学公式（完整算法分解，作为 Kernel 开发依据）

对输入张量 `x` 按 **尾轴（最后一维）** 进行 **per-channel 量化模拟**。设 `x.shape = [..., C]`（`C = x.shape[-1]`），`min.shape = max.shape = [C]`。

#### 4.1.1 量化范围（标量推导，每个 channel 独立）

设 `num_bits ∈ [2, 16]`，`narrow_range ∈ {true, false}`。

  $$
  quant\_min = \begin{cases} 1.0 & \text{if } narrow\_range = true \\ 0.0 & \text{otherwise} \end{cases}
  $$

  $$
  quant\_max = 2^{num\_bits} - 1
  $$

> 说明：`quant_min` / `quant_max` 是**全算子级标量**（与 channel 无关），可在 Tiling 阶段提前算好作为 TilingData 字段下发，避免 Kernel 反复计算。

#### 4.1.2 nudged_min / nudged_max 计算（per-channel）

对每个 channel `c ∈ [0, C)`，输入 `min[c]`、`max[c]`：

  $$
  scale[c] = \frac{max[c] - min[c]}{quant\_max - quant\_min}
  $$

  $$
  zero\_point\_from\_min[c] = quant\_min - \frac{min[c]}{scale[c]}
  $$

对 `zero_point_from_min[c]` 进行 **clip + 四舍五入**：

  $$
  nudged\_zero\_point[c] = \begin{cases}
    quant\_min & \text{if } zero\_point\_from\_min[c] < quant\_min \\
    quant\_max & \text{if } zero\_point\_from\_min[c] > quant\_max \\
    \lfloor zero\_point\_from\_min[c] + 0.5 \rfloor & \text{otherwise}
  \end{cases}
  $$

  $$
  nudged\_min[c] = (quant\_min - nudged\_zero\_point[c]) \times scale[c]
  $$

  $$
  nudged\_max[c] = (quant\_max - nudged\_zero\_point[c]) \times scale[c]
  $$

> 说明：`scale[c]` / `nudged_min[c]` / `nudged_max[c]` 是 **per-channel 向量**（长度 = C），可在 Kernel 入口处对每个 channel 计算一次并缓存到 UB（或 Register），后续 elementwise 阶段直接复用。

#### 4.1.3 主计算公式（per-element + per-channel broadcast）

对每个元素 `x_i`（其所在 channel 为 `c = i mod C`，前提：尾轴 per-channel）：

  $$
  clamped_i = \text{clip}(x_i, nudged\_min[c], nudged\_max[c])
  $$

  $$
  out_i = \left\lfloor \frac{clamped_i - nudged\_min[c]}{scale[c]} + 0.5 \right\rfloor \times scale[c] + nudged\_min[c]
  $$

#### 4.1.4 特殊情况：min 与 max 同时为 0

参考 TBE 实现 `_bool_both_zero_compute`，当 `|min[c]| + |max[c]| == 0`（即 `min[c]` 和 `max[c]` 都为 0）时，输出强制为 0：

  $$
  out_i = 0 \quad \text{if } |min[c]| + |max[c]| = 0
  $$

实现上可通过 **乘上 `bool_both_zero[c] ∈ {0, 1}` 掩码**（参考实现方式），或在 Kernel 入口针对 `scale[c] == 0` 的 channel 设置 `out_i = 0` 兜底（具体实现策略由 1.3 方案设计阶段确定）。

> 备注：当 `min[c] == max[c] == 0` 时，`scale[c] = 0 / (quant_max - quant_min) = 0`，后续 `min[c] / scale[c]` 会出现除零，此时按 0 兜底符合参考实现语义。

### 4.2 输入输出规格

#### 输入

| 参数 | shape | dtype | 含义 |
|------|-------|-------|------|
| `x` | `[..., C]`（任意秩，最后一维为 channel；常见形态 `[D]`、`[B, D]`、`[B, H, W, D]`；**支持任意 C ≥ 1**）| float32 | 待量化模拟的输入张量 |
| `min` | `[C]`（1 维，长度 = `x.shape[-1]`；**支持任意 C ≥ 1**）| float32 | per-channel 下界 |
| `max` | `[C]`（1 维，长度 = `x.shape[-1]`；**支持任意 C ≥ 1**）| float32 | per-channel 上界 |

> 说明：x 的"任意秩"在 Kernel 实现上等价于将前 N-1 维展平为 N 维（batch-like），即 `x` 视为 `[N, C]`（`N = prod(x.shape[0:-1])`）。
>
> **C 取值约束（v1.2 修订）**：算法层面支持任意 `C ≥ 1`，**移除 v1.1 引入的 `C ≤ 4096` 硬限制**。算子内部通过 **尾轴二维切分（`tileN × tileC`）** 保证 UB 容量在任意 C 下不超限（详见 DESIGN.md v1.2 §3.4.2 / §3.4.7 / §3.4.8）。Tiling 阶段会根据 C 的实际取值在 (tileN, tileC) 二维空间中选择合适的切分组合：
> - C 较小时：tileC=C（单 C-tile 直接装下整个 C），与 v1.1 行为一致；
> - C 较大时：tileC < C（C 维被切分为多个 cTileNum 个 C-tile），逐 C-tile 切换 PrepareChannelScalarsForCTile。
>
> 算子在 int64 范围内可表达的所有 C 都被支持；理论失败仅当 UB 连 `(tileN=1, tileC=1)` 都装不下时触发（实际不会发生，对算子规格不构成约束）。

#### 输出

| 参数 | shape | dtype | 含义 |
|------|-------|-------|------|
| `y` | 与 `x` 完全相同 | float32 | 量化模拟输出 |

### 4.3 数据类型支持

- [ ] fp16
- [x] **fp32（仅此一种）**
- [ ] bfloat16
- [ ] int8

**强约束**：`x`、`min`、`max`、`y` **均为 float32**。其他数据类型在本次开发范围内**不支持**。

### 4.4 属性定义

| 属性 | 类型 | 默认值 | 取值范围 | 说明 |
|------|------|--------|----------|------|
| `num_bits` | int | 8 | [2, 16]（含两端） | 量化位宽。超出范围在 Host 侧 OpDef / Tiling 校验阶段拦截 |
| `narrow_range` | bool | false | {false, true} | true → `quant_min = 1.0`；false → `quant_min = 0.0` |

### 4.5 精度要求

**精度标准**（由 `ops-precision-standard` skill 路由决策）：

- 算子类型：浮点计算类（输入输出均为 fp32）
- 用户是否明确说明使用商用标准：**否**
- → 采用 **浮点计算类社区标准**

| dtype | atol（绝对误差） | rtol（相对误差） | 说明 |
|-------|------------------|------------------|------|
| fp32 | `1e-4` | `1e-4` | 社区标准的 fp32 容忍度（详见 `ops-precision-standard` 技能的 `reference/float_compute_community.md`） |

> 说明：本次开发不做精度验证（属于范围外），此处仅作为后续扩展的精度规划记录。

---

## 5. ACLNN API 接口定义

> 说明：本次开发**不实现 op_api 通路**，本节仅作为接口规范，便于后续扩展。aclnnAPI 接口文档详见 `aclnnFakeQuantWithMinMaxVarsPerChannel.md`。

### 5.1 接口声明

```cpp
// 第一段：计算 workspace 大小
aclnnStatus aclnnFakeQuantWithMinMaxVarsPerChannelGetWorkspaceSize(
    const aclTensor* x,
    const aclTensor* min,
    const aclTensor* max,
    int64_t          numBits,
    bool             narrowRange,
    aclTensor*       y,
    uint64_t*        workspaceSize,
    aclOpExecutor**  executor);

// 第二段：执行计算
aclnnStatus aclnnFakeQuantWithMinMaxVarsPerChannel(
    void*           workspace,
    uint64_t        workspaceSize,
    aclOpExecutor*  executor,
    aclrtStream     stream);
```

### 5.2 参数说明

| 参数名 | 输入/输出 | 类型 | 说明 |
|-------|-----------|------|------|
| `x` | 输入 | `const aclTensor*` | 待量化模拟的输入张量；任意秩；dtype 仅 fp32；ND 格式 |
| `min` | 输入 | `const aclTensor*` | per-channel 下界；shape 为 1 维 `[C]`，`C = x.shape[-1]`；dtype 仅 fp32；ND 格式 |
| `max` | 输入 | `const aclTensor*` | per-channel 上界；shape 为 1 维 `[C]`，`C = x.shape[-1]`；dtype 仅 fp32；ND 格式 |
| `numBits` | 输入 | `int64_t` | 量化位宽，可选，默认 8，范围 `[2, 16]` |
| `narrowRange` | 输入 | `bool` | 是否使用窄范围，可选，默认 false |
| `y` | 输出 | `aclTensor*` | 量化模拟输出；shape 与 `x` 相同；dtype 仅 fp32；ND 格式 |
| `workspaceSize` | 输出 | `uint64_t*` | Device 侧需申请的 workspace 大小 |
| `executor` | 输出 | `aclOpExecutor**` | op 执行器，包含算子计算流程 |

### 5.3 约束与限制

- **类型推导规则**：`x.dtype == min.dtype == max.dtype == y.dtype == FLOAT32`（不做隐式类型转换）。
- **shape 约束**：
  - `x.shape` 任意秩，最后一维 `C = x.shape[-1]`。
  - **支持任意 `C ≥ 1`**（v1.2 修订：**移除 v1.1 引入的 `C ≤ 4096` 约束**）。算法层面无 Cmax 上限，由算子内部尾轴二维切分保证 UB 容量。
  - `min.shape = max.shape = [C]`（**仅 1 维，长度等于 x 的尾轴**）。
  - `y.shape = x.shape`。
- **属性约束**：
  - `numBits ∈ [2, 16]`，越界返回 `ACLNN_ERR_PARAM_INVALID`。
- **广播规则**：`min` / `max` 沿尾轴 `[C]` 隐式广播到 `x` 形状；其他广播形态**不支持**。
- **边界情况处理**：
  - 当 `min[c] == max[c] == 0` 时，对应 channel 输出强制为 0（详见 §4.1.4）。
  - 空 tensor 支持度：本次范围不验证，留待后续扩展。
- **芯片支持**：仅 ascend950（PR/DT），其他芯片不支持。

---

## 6. 图模式 IR 定义（可选）

本次开发**不涉及**图模式 IR 通路，本节不展开。

---

## 7. 性能要求（可选）

本次开发**不做性能验收**（用户明确"以编译通过为目标"），无性能指标。

---

## 8. 约束与要求

### 8.1 计算约束

- **数值溢出**：在计算 `scale = (max - min) / (quant_max - quant_min)` 时，若 `max - min == 0`，`scale == 0`，后续 `min / scale` 出现除零，按 §4.1.4 的"both zero"语义处理。其他正常区间内 fp32 计算不溢出。
- **舍入语义**：`round(x) = floor(x + 0.5)`（不使用银行家舍入）。
- **clip 语义**：`clip(x, lo, hi) = max(min(x, hi), lo)`，即 `x` 先与 `hi` 取小、再与 `lo` 取大。

### 8.2 资源约束（可选）

- **目标 UB 容量**：DAV_3510（ascend950）单核 UB = **248 KB**（详见 `npu-arch` 技能 `npu-hardware-params.md`），具体 UB 预算在 1.3 方案设计的 Tiling 章节中规划。
- **核数**：禁止硬编码核数，使用 `GetBlockDim()` 动态获取（具体在 Tiling 中通过 `PlatformAscendC::GetCoreNumV` / `GetCoreNumAiv` 接口获取）。
- **对齐要求**：fp32 元素 4 字节，DataCopy 对齐边界 = 32 字节 = 8 个 fp32 元素；非对齐尾轴需使用 `DataCopyPad`。
- **workspace**：本算子无需大块 workspace（min/max 较小可常驻 UB），具体大小在 Tiling 阶段确定。

### 8.3 确定性计算（可选）

- **是否含 Reduce / MatMul**：**否**（本算子为 Elementwise + per-channel broadcast，无沿轴 Reduce / 无矩阵运算）。
- **默认支持**：是（无并行累加，输出严格由输入决定，天然确定性）。
- **数值精度**：不涉及。
- **性能影响**：无。
- **实现策略**：N/A。

### 8.4 特殊约束（可选）

- **仅尾轴 per-channel**：不支持 per-tensor / per-axis（非尾轴）/ per-block 等粒度。
- **仅 fp32**：参考实现 `canndev` 也仅支持 fp32，AscendC 版本保持一致。
- **仅 ascend950**：不在 ascend910B / ascend910_93 等架构上编译/运行。

> **注意**：输入 shape、dtype、广播规则、边界情况等约束已在 §5 ACLNN API 接口定义中说明，此处不重复。

---

## 9. 可行性评估

### 9.1 技术可行性

| 维度 | 评估 |
|------|------|
| **算法可行性** | ✅ 算法完整、确定性、无未明确的近似步骤。参考 TBE DSL 实现已落地多年，正确性已验证。 |
| **范式选型** | ✅ DAV_3510 / ascend950 上 vector 类算子默认走 **RegBase**。v2.0 已最终确定：Compute 主干 `__VEC_SCOPE__` + `Reg::*` MicroAPI；UB staging / 标量预计算走普通 kernel-side API。 |
| **API 可用性** | ✅ 主要使用：`Reg::LoadAlign / StoreAlign / Cast / Min / Max / Sub / Add / Mul / Div<float, ZEROING> / Adds / UpdateMask`（VF Compute）+ `DataCopyPad / Duplicate / Compares / Select / Floor / Sub / Mul / Adds / Abs`（PrepareChannelScalarsForSegment 标量预计算）。这些 API 在 ascend950 上均可用，已在 DESIGN.md v2.0 §3.6 API 验证记录中完成强制验证。 |
| **UB 容量** | ✅ DAV_3510 UB = 248 KB。v2.0 完全对齐 skill §2.3 字节模型：行相关 (xBytes + yBytes) × BUF_NUM × baseN × baseLen + 行无关 (minBytes + maxBytes + 5 × scaleBytes) × BUF_NUM × align_up(baseLen, 64) + Floor sharedTmpBuffer + RESERVED_UB；二路决策（多行 / 单行）保证任意 M / N / C 都可装入。详见 DESIGN.md v2.0 §3.4.6。 |
| **核数利用** | ✅ v2.0 已对齐 skill §1.2 二路竞争策略：`actCoreNum0 (切 M) vs actCoreNum1 (切 N 按 cacheLine)` 取较大者，自动应对 M 大 / N 大 / 双方均不大的各种场景。 |

### 9.2 风险评估

| 风险 | 级别 | 缓解措施 |
|------|------|----------|
| `scale == 0` 除零 | 中 | 按 §4.1.4 的 `bool_both_zero` 掩码语义兜底，或在 Kernel 入口对每个 channel 显式判断 |
| `C` 极大 | ~~中~~ → **已收敛（v2.0：复用 skill Native PC 标准）** | v2.0 修订：通过 skill §2.3 的 baseN × baseLen 二维 + 行相关 / 行无关字节模型 + 多行 / 单行二路决策，UB 占用与 M / C 无关；详见 DESIGN.md v2.0 §3.4.6 + §3.5.7 |
| `N` 极小（M 切核活跃核数低）| ~~中~~ → **已收敛（v2.0）** | v2.0 修订：CalcNativePCBlock 二路竞争 `actCoreNum0 vs actCoreNum1`，N 极小时自然走 `blockAxis = 1`（切 N 维），保证核利用；详见 DESIGN.md v2.0 §3.4.5 |
| 非对齐尾轴 | ~~中~~ → **已收敛（v2.0）** | v2.0 修订：`baseLen` 按 VL=64 (256B) 对齐，`DataCopyPad` 支持任意尾长；不需要 BROADCAST_MODE 分支（v1.x 的 Broadcast 高阶 API 在 v2.0 已被 RegBase VF 内 LoadAlign + Reg::* 链路取代）|
| RegBase 编程约束 | ~~中~~ → **已收敛（v2.0）** | v2.0 已落地：Compute 主干 `__VEC_SCOPE__` + `Reg::LoadAlign / StoreAlign / Cast / Min / Max / Sub / Add / Mul / Div<float, ZEROING> / Adds`；CastTrait 集中到 `_base.h`；fp32 除法走 `Div<float, ZEROING>`（dav_3510 无 Reciprocal）。详见 DESIGN.md v2.0 §3.5.5 + §3.6 |
| **PER_MODE 抽象层扩展性** | 低 | v2.0 TilingKey 编入 MODE=2 / HAS_ZP=0 / ROUND_MODE=0 三维占位，后续扩展 PT/TPC/PH/有 zp/CAST_RINT 时只需在 UI_LIST 增枚举，不破坏 ABI |

### 9.3 结论

✅ **本算子在 ascend950 / DAV_3510 / RegBase 路径下技术可行**，无颠覆性风险。1.3 方案设计 v2.0 已最终确认（详见 DESIGN.md v2.0）：
1. ✅ RegBase / SIMD 路线决策 → RegBase VF Compute 主干（§3.5.5）；
2. ✅ 切核与 UB 切分策略 → 完全对齐 skill Native PC 标准 §1.2 / §2.3（§3.4.5 / §3.4.6）；
3. ✅ per-channel scale / nudged 标量缓存到 UB 行无关 TBuf（每 baseLen 段计算一次，跨 baseN 行复用）（§3.5.4）；
4. ✅ `scale == 0` 除零兜底 → PrepareChannelScalarsForSegment 把 scale=0 替换为 1.0 + 末端 Mul boolBothZero（§3.5.4）；
5. ✅ 非对齐尾轴 → DataCopyPad + Compare count align_up(curLen, 64) + baseLen 按 VL=64 对齐（§3.4.6 / §3.5.4 / §3.5.6）。

---

## 10. 需求确认清单

| 必需信息 | 状态 | 说明 |
|----------|------|------|
| 需求来源 / 基线对齐 | ✅ | TBE DSL 参考实现 |
| 服务器型号 / 芯片号 / 编译宏 | ✅ | Atlas A5 / ascend950 / DAV_3510 |
| 调用方式 | ✅ | 本次仅 aclnnAPI 接口规范，不构建运行通路 |
| 算子名称 / 数学公式 / 输入输出规格 | ✅ | §4 |
| 数据类型 | ✅ | 仅 fp32 |
| 精度要求 | ✅ | 浮点计算类社区标准 |
| ACLNN API 接口定义 | ✅ | §5 |
| 性能要求 | ⏭️ | 本次范围外 |
| 约束与要求 | ✅ | §8 |
| 范围限制 | ✅ | 文档开头醒目位置 |
