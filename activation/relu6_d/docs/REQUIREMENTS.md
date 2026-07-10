# Relu6D 需求文档

## 修订记录

| 版本 | 修订内容 | 修订时间 | 修订人(gitId) |
|-----|---------|---------|-------|
| v1.0 | 初始版本（基于 `req_analysis_result/Relu6D` 定稿需求分析产出） | 2026-07-07 | ascendc-ops-architect（自动生成） |
| v1.1 | 落实 CP1 决策：①目标平台锁定 Ascend950（dav-3510/arch35）单目标，不扩展 A2/A3；②通路定位 GE IR 对外交付（上库）+ aclnn 降级为 aclnn_inner（内部 UT/ST 验收接口，不对外上库）；③精度验收锁定「双千双万」商用标准。数学口径/公式/scale 语义/dtype 矩阵保持不变。 | 2026-07-07 | ascendc-ops-architect（CP1 反馈修订） |
| v1.2 | 订正「芯片类型 → 需求文档平台口径矛盾登记」#3 佐证的事实描述：经 canndev 源码实核（`reference/cann/canndev/ops/built-in/kernel/binary_config/ascend950/` 下仅有 Relu6/Relu6Grad、**无 Relu6D**），原表述"ascend950 有独立 binary_config"被误用作"存在 950 binary"佐证并不准确——950 上官方用 Relu6 替代废弃的 Relu6D，此恰为本次从零 AscendC 重建 Relu6D 到 950 的理由。同步修订矛盾焦点与 CP1 结论 #3 对该佐证的引用。**仅订正此条佐证事实描述，数学口径/dtype/平台结论（CP1 已定 Ascend950 单目标）均不受影响。** | 2026-07-09 | 文档准确性订正 |

> **真值源声明**：本文档所有数学口径、dtype 口径、scale 语义严格来源于已定稿的只读需求分析产物 `req_analysis_result/Relu6D/`（`req_analysis.md` + `research/cann/{formula.md,golden.py,code_walkthrough.md,code_design.md}` + `research/opensource/pytorch/*` + `research/model_research.md`）与 `docs/LOG.md` 需求区口径约束。若下游发现本文档与需求分析产物冲突，以需求分析产物为准并回退修订本文档。

## 1. 需求背景

- **需求来源**：客户需在昇腾平台使用带 `scale` 参数的 ReLU6 激活函数变体（Relu6D）。该算子源于轻量级视觉网络（MobileNetV1/V2/V3）激活层，用于将激活值限制在 `[0, 6*scale]` 区间，提升低精度量化（FP16/INT8）场景的数值稳定性。本任务为**长尾算子从零生成**（AscendC 重建），需求分析目录已定稿。
- **基线对齐**：
  - [x] 框架 API（PyTorch：`torch.nn.functional.relu6` / `torch.clamp`，对标 clamp 逐元素语义）
  - [x] 用户给定公式（`y = min(max(x, 0), 6 * scale)`，CANN 私有 `scale` 扩展）
  - [ ] 论文公式
- **算子性质说明**：Relu6D 是 CANN 历史 TBE DSL 算子（GEIR 原型标注**已废弃**，官方建议用固定阈值的 `Relu6` 替代）。历史交付件形态为：仅 GEIR 原型 + TBE DSL 动态 shape kernel，**无 aclnn / OpDef / 显式 InferShape / Tiling**。本任务**不复用历史 TBE DSL 实现**，而是按 registry-invoke 工程规范以 AscendC 从零重建，保留 `scale` 语义。

### 模型结构分析

- **模型场景**：MobileNet 系列（V1/V2/V3）深度可分离卷积单元中的激活层：`Conv/DWConv → BatchNorm → Relu6D`。V2 引入 Inverted Residual Block（扩展层/深度卷积层后使用，投影层用线性激活）；V3 部分层由 NAS 选用 Relu6D 或 Hard-Swish。
- **算子在模型中的作用**：逐元素激活，输入输出同形状 `[N, C, H, W]`，输出值域 `[0, 6*scale]`。属单输入、单输出、逐元素（elementwise）算子，模型中无融合强约束（历史存在 conv+relu6 融合 PASS，但针对 `Relu6` 而非 `Relu6D`）。

## 功能描述

Relu6D（Rectified Linear Unit 6 with scale）对输入张量 `x` 逐元素执行"下截断到 0、上截断到 `6*scale`"的 clamp 操作，即先做 `max(x, 0)` 消除负值，再做 `min(·, 6*scale)` 限制上界。当 `scale = 1.0`（默认）时，Relu6D 与标准 `Relu6`（固定阈值 6）等价。

算子为**纯逐元素运算**：无 exp/指数运算、无 reduce/矩阵运算、无 workspace、无 NaN 特殊处理（NaN 行为遵从底层 min/max 指令的硬件默认语义，与历史 TBE DSL 一致，不做显式 NaN 传播）。

### 数学公式

核心计算公式（来源 `research/cann/formula.md`）：

$$
\text{Relu6D}(x) = \min(\max(x, 0),\ 6 \cdot \text{scale})
$$

分段定义：

$$
\text{Relu6D}(x) = \begin{cases}
0 & x \leq 0 \\
x & 0 < x < 6 \cdot \text{scale} \\
6 \cdot \text{scale} & x \geq 6 \cdot \text{scale}
\end{cases}
$$

### 符号与常量

| 符号 | 含义 | 取值范围/约束 |
|------|------|--------------|
| $x$ | 输入张量（逐元素） | RealNumberType，本算子取 int32 / float16 / float32 / bfloat16 |
| $\text{scale}$ | 阈值缩放系数（属性） | Float，默认 `1.0`（CANN 私有扩展，保留语义） |
| $y$ | 输出张量 | 与 $x$ 同 dtype、同 shape，值域 $[0,\ 6\cdot\text{scale}]$ |
| 阈值基数 | ReLU6 固定基数 `6` | 常量，阈值 = `6 * scale` |

### 计算逻辑（两步 clamp）

1. `tmp = max(x, 0)`：负值截断为 0（对应 AscendC `Maxs(·, 0)`，历史 TBE `vmaxs`）。
2. `y = min(tmp, 6 * scale)`：超阈值截断为 `6*scale`（对应 AscendC `Mins(·, 6*scale)`，历史 TBE `vmins`）。
3. `scale` 为算子属性，`6*scale` 阈值由 host 侧（Tiling）或 kernel 侧结合 `scale` 计算得到。

### 与 Relu6 的关系

| 特性 | Relu6 | Relu6D（本算子） |
|------|-------|-----------------|
| 数学公式 | `min(max(x,0), 6)` | `min(max(x,0), 6*scale)` |
| 属性 | 无 | `scale`（Float，默认 1.0） |
| 阈值 | 固定 6 | 可配置 `6*scale` |
| `scale=1.0` 时 | — | 与 Relu6 等价 |

### 数学性质（用于测试断言）

1. **非负性**：`y ≥ 0`（由 `max(x,0)` 保证）。
2. **有界性**：`y ≤ 6*scale`（由 `min(·, 6*scale)` 保证）。
3. **单调性**：`x1 < x2 ⇒ y1 ≤ y2`。
4. **连续性**：在 `x=0` 与 `x=6*scale` 处连续。
5. **形状/类型保持**：输出 shape、dtype 与输入一致。

## 支持数据类型

以需求文档 dtype 矩阵为准（来源 `req_analysis §5.4.4` 动态 shape 版本 `check_list = ("int32","float16","float32","bfloat16")`，与 `docs/LOG.md` dtype 口径一致）。

| dtype | 是否支持 | 说明 |
|-------|---------|------|
| int32 | ✅ | 整数类型（量化场景） |
| float16 | ✅ | 半精度浮点 |
| float32 | ✅ | 单精度浮点（历史 TBE DSL 需 `tbe.dsl.vmaxs` 平台检查；AscendC 重建按目标 arch 的向量 `Maxs/Mins` 能力重新评估，dav-3510 支持 fp32 向量运算） |
| bfloat16 | ✅ | 历史仅动态 shape 版本支持；AscendC 重建统一支持 |

- 输入/输出 dtype 一一对应（**输出 dtype = 输入 dtype**，无类型提升、无混合精度转换）。
- **精度中间计算约定**：clamp（min/max）为**精确运算**，不引入舍入误差；`scale` 默认 1.0 时阈值 `6.0` 在 fp16/bf16 中可精确表示。因此 FP16/BF16 **不强制** `FP16/BF16→FP32→FP16/BF16` 中间上转（遵从需求文档；若设计阶段为统一 clamp 阈值精度而上转，属实现细节，不改变数学口径）。

## 芯片类型

> ✅ **CP1 已确认：最终目标平台 = Ascend950（dav-3510 / arch35）单目标，不扩展 A2/A3。** 本节保留原平台支持性矛盾登记作为背景，矛盾已由 CP1 用户拍板消解（采纳"'不支持 950' 是历史废弃 TBE DSL 交付件的构建/验证状态、非数学约束"的判定），结论以本节末「CP1 已确认结论」为准。

### 运行环境（本机实测，来源 `docs/LOG.md` 环境信息 + npu-arch 映射）

| 项目 | 内容 | 来源 |
|------|------|------|
| 芯片号 | Ascend950（NPU 架构 dav-3510 / arch35） | ascendc-env-check `get_npu_arch.py` 实测 |
| 服务器型号 | Atlas A5 训练/推理系列（950DT Decode / 950PR Prefill） | npu-arch 产品映射表 |
| 编译宏架构 | `DAV_3510`（`__NPU_ARCH__=3510`，arch35） | npu-arch |
| CANN 版本 | cann-9.0.0 | version.info |
| NPU 设备 | 1 个（davinci0，Available） | ascendc-env-check |

### 需求文档平台口径矛盾登记

| # | 来源 | 表述 | 指向 |
|---|------|------|------|
| 1 | `req_analysis §7.2` 客户运行环境 | 芯片平台：**Ascend 950PR/950DT** | 目标 = 950 |
| 2 | `req_analysis §1`/`§6`/`§7.2` 兼容性警告 | Relu6D **不支持 950**（仅 910b/910_93），建议用 Relu6 替代 | 不支持 950 |
| 3 | `req_analysis §5.5.1` + canndev 源码实核（`reference/cann/canndev/ops/built-in/kernel/binary_config/`）| canndev ascend950 binary_config 下**仅有 Relu6/Relu6Grad、无 Relu6D**（Relu6D binary_config 仅存在于 ascend910/910_93/910b/310p；950 上官方用 Relu6 替代废弃的 Relu6D）| 950 无 Relu6D binary → 佐证需从零重建 |
| 4 | 本机实测（`docs/LOG.md`） | **Ascend950（dav-3510）**，NPU 设备可用 | 环境 = 950 |

**矛盾焦点**：#1（客户要 950）、#4（实测环境 950）指向"目标/可用 950"；#2（不支持 950/建议用 Relu6）与订正后的 #3（ascend950 binary_config 仅有 Relu6/Relu6Grad、无 Relu6D）一致反映"950 无现成 Relu6D 交付件"——二者均为历史废弃 TBE 交付件的构建/验证状态、非数学约束，恰是本次从零 AscendC 重建 Relu6D 到 950 的理由（详见「CP1 已确认结论」#3）。

### CP1 已确认结论

> 以下为 CP1 用户拍板结论，取代原「建议口径」。矛盾消解依据同步登记。

1. **最终目标平台 = Ascend950（dav-3510 / arch35）单目标**，服务器形态 Atlas A5 训练/推理系列（950DT Decode / 950PR Prefill）。编译宏 `DAV_3510`（`__NPU_ARCH__=3510`，arch35）。**本任务目的即在 950 上生成 Relu6D**。
2. **不扩展 Atlas A2（Ascend910B）/ A3（Ascend910_93）**：CP1 明确本次不新增 `arch32`（`DAV_2201`）编译分支，下游 spec/设计/开发仅按 arch35 单目标推进（不再保留多 arch 扩展位）。
3. **矛盾消解（CP1 拍板）**：登记表 #2"不支持 950 / 建议用 Relu6 替代"与订正后的 #3"ascend950 binary_config 仅有 Relu6/Relu6Grad、无 Relu6D"是**历史废弃 TBE DSL 交付件的构建/验证状态，非数学约束**——Relu6D 为逐元素 clamp，`max`/`min` 在任意昇腾架构均可实现，dav-3510 向量 `Maxs/Mins` 完备支持 int32/fp16/fp32/bf16；#2/#3 均只说明"950 上没有现成的废弃 Relu6D 交付件、官方用 Relu6 替代"，恰恰是本次**从零 AscendC 重建 Relu6D 到 950** 的理由，不适用于**复用历史废弃算子**的替代建议场景。故与 #1（客户目标 950PR/950DT）、#4（本机实测 950/dav-3510）一致收敛到"950 单目标"。
4. **数学口径与 dtype 矩阵不变**：平台收敛不改动核心公式 `y=min(max(x,0),6*scale)`、`scale` 默认 1.0、dtype 矩阵 `{int32, float16, float32, bfloat16}`。

## 输入输出规格

### 输入

- `x`：`[任意形状]`（0~8 维），dtype ∈ {int32, float16, float32, bfloat16}，Format = ND。

### 输出

- `y`：`[与 x 相同形状]`，dtype = 输入 dtype，Format = ND，值域 `[0, 6*scale]`。

### 属性

- `scale`：Float，默认 `1.0`。阈值 = `6 * scale`。

> 说明：单输入逐元素算子，**无广播**（输出 shape 恒等于输入 shape）。

## 调用方式

> ✅ **CP1 已确认通路定位**：**GE IR = 对外交付（上库交付件）**；**aclnn = aclnn_inner（仅用于内部 UT/ST 精度验收，不作为对外交付件上库）**。

| 调用方式 | 是否支持 | 交付定位 | 说明 |
|---------|---------|---------|------|
| GE IR 构图 | [x] | **对外交付（上库）** | 保留 GEIR 原型 `Relu6D`（x/y/scale），图模式默认支持；本算子对外交付上库通路 |
| ACLNN 调用 | [x] | **aclnn_inner（内部验收，不上库）** | 从零重建按 registry-invoke 规范新增 aclnn L2 接口（历史 Relu6D 无 aclnn）；仅供内部 UT/ST 精度验收调用，**不对外上库** |
| torch_npu 单算子 | [ ] | — | 需求文档未要求；历史无 op-plugin 适配 |
| torch.compile 入图 | [ ] | — | 需求文档未要求；历史 torchair 转换器未实现 |
| GE 图模式-静态 shape | [ ] | — | 需求文档未要求 |
| GE 图模式-动态 shape | [ ] | — | 需求文档未要求 |

> **与历史交付件差异**：历史 Relu6D 无 aclnn（TBE DSL 无 Level-2 接口），仅经框架插件走 GE Graph；本次从零重建按工程规范同时构建 **GE IR + aclnn** 两条通路，但**交付定位不同**——GE IR 为对外上库交付件，aclnn 降级为 aclnn_inner 内部验收接口（不上库）。

## ACLNN API 接口定义（aclnn_inner，内部验收接口，不对外上库）

> ✅ **CP1 交付定位**：本 aclnn 接口为 **aclnn_inner**——仅用于内部 UT/ST 精度验收调用，**不作为对外交付件上库**（对外交付走 GE IR）。接口设计仍需保留（内部 UT/ST 依赖其做精度校验）。
>
> 历史 Relu6D 无 aclnn 接口，以下为**从零重建新增**的 aclnn L2 两段式接口设计（最终签名在 spec/设计阶段锁定）。

### 接口声明

```cpp
// 第一段：计算 workspace 大小
aclnnStatus aclnnRelu6DGetWorkspaceSize(
    const aclTensor *x,
    double           scale,
    aclTensor       *out,
    uint64_t        *workspaceSize,
    aclOpExecutor  **executor);

// 第二段：执行计算
aclnnStatus aclnnRelu6D(
    void          *workspace,
    uint64_t       workspaceSize,
    aclOpExecutor *executor,
    aclrtStream    stream);
```

### 参数说明

| 参数名 | 类型 | 输入/输出 | 说明 |
|-------|------|-----------|------|
| x | const aclTensor* | 输入 | 输入特征张量，对应公式 `x`；dtype ∈ {FLOAT16, FLOAT, INT32, BFLOAT16}，Format=ND，支持空 Tensor |
| scale | double | 输入 | 阈值缩放系数，对应公式 `scale`；默认语义值 `1.0`（对应标准 Relu6），阈值 = `6*scale` |
| out | aclTensor* | 输出 | 输出张量，对应公式 `y`；dtype/shape 与 `x` 一致 |
| workspaceSize | uint64_t* | 输出 | 返回 Device 侧 workspace 大小（本算子无中间缓存，预期为 0） |
| executor | aclOpExecutor** | 输出 | 返回算子执行器 |

### 约束与限制

- 类型推导：`out` dtype = `x` dtype（无提升/无转换）。
- shape 约束：`out` shape = `x` shape（无广播）。
- 边界情况：支持空 Tensor（0 元素 → 输出空 Tensor，同 shape）；`out` 不支持空指针。
- `scale` 约束：Float 属性，任意有限正/非负值均可（`6*scale` 即上界阈值）；`scale ≤ 0` 时上界 `≤ 0`，与下界 0 叠加使输出恒为 0（数学上合法，属边界语义）。

## 图模式 IR 定义（对外交付上库通路）

> ✅ **CP1 交付定位**：GE IR 为本算子**对外交付（上库）通路**，`Relu6D` GEIR 原型为对外交付件。

- **IR 算子名称**：`Relu6D`（沿用历史 GEIR 原型，来源 `ops_proto_legacy.h`）。
- **输入输出规格**：
  - INPUT `x`：Tensor，`RealNumberType()`（本算子 dtype 子集 {FLOAT16, FLOAT, INT32, BF16}），ND。
  - OUTPUT `y`：Tensor，与 `x` 同类型，ND。
- **属性定义**：`scale`（Float，默认 `1.0`）。
- **动态 shape 支持**：是（历史 TBE DSL 动态 shape 版本已支持；重建保持动态 shape 能力）。

```cpp
REG_OP(Relu6D)
    .INPUT(x, TensorType::RealNumberType())
    .OUTPUT(y, TensorType::RealNumberType())
    .ATTR(scale, Float, 1.0)
    .OP_END_FACTORY_REG(Relu6D)
```

## 精度要求

> ✅ **CP1 已确认：锁死「双千双万」商用精度标准**（不再采用社区单标杆 Threshold 标准）。整型口径与误差指标参照 `ops-precision-standard` skill（浮点计算类 / 整数计算类）；浮点分级（fp16→双千分之一、fp32→双万分之一）参照 `ascendc-docs-gen` 需求分析模板。

**「双千双万」定义**：按浮点位宽分级的「相对误差门限 + 误差超阈元素占比门限」双重判定——
- **双千分之一**（16-bit 浮点 fp16/bf16）：逐元素相对误差 > `1e-3`（千分之一）记为误差元素，**误差元素占比 ≤ `1e-3`（千分之一）** 判为通过。
- **双万分之一**（32-bit 浮点 fp32）：逐元素相对误差 > `1e-4`（万分之一）记为误差元素，**误差元素占比 ≤ `1e-4`（万分之一）** 判为通过。

| dtype | 类别 | 标准（商用·双千双万） | atol（近零绝对兜底） | rtol（相对误差门限） | 判定口径（误差超阈元素占比门限） |
|-------|------|---------------------|--------------------|--------------------|------------------------------|
| float16 | 浮点计算类 | 双千分之一 | `1e-3` | `1e-3` | 相对误差 > `1e-3` 的元素占比 ≤ `1e-3`（千分之一）|
| bfloat16 | 浮点计算类 | 双千分之一 | `1e-3` | `1e-3` | 相对误差 > `1e-3` 的元素占比 ≤ `1e-3`（千分之一）|
| float32 | 浮点计算类 | 双万分之一 | `1e-4` | `1e-4` | 相对误差 > `1e-4` 的元素占比 ≤ `1e-4`（万分之一）|
| int32 | 整数计算类 | 二进制一致 / 绝对误差 0 | `0` | `0` | `bitwise_match or abs_error==0`（整数类不套用相对误差占比）|

- **误差指标**：相对误差 = `|actual-golden|/(|golden|+1e-7)`（引入 `1e-7` 避免除零，来源 `ops-precision-standard`）；`atol` 为 golden 近零（`|golden|→0`）时的绝对误差兜底门限。
- **bfloat16 说明**：bf16 尾数仅 8bit（ULP≈`2^-8≈3.9e-3`），双千分之一（`1e-3`）相对门限对一般 bf16 算子偏严；本算子 clamp 精确、输出与 bf16 golden 逐元素一致，仍零风险通过（如需按 bf16 ULP 放宽由 spec/ST 阶段依实测调整）。
- **int32 保持整数计算类**：二进制一致 / 绝对误差 0（`ops-precision-standard` 整数计算类），不套用双千双万相对误差占比。
- **golden 口径**：ST 精度 golden 以 `research/cann/golden.py`（`min(max(x,0),6*scale)`，torch 小算子拼接：`clamp_min → mul → clamp_max`）为准；golden 独立于 kernel、人工审核。
- **零通过风险说明**：Relu6D 为逐元素 clamp（min/max），属**精确运算**，不引入舍入误差，**实际误差 ≈ 0**（scale=1.0 时阈值 `6.0` 在 fp16/bf16 可精确表示）。故即便锁死双千双万商用标准，各 dtype 误差超阈元素占比预期为 0——**双千双万零通过风险**。clamp 精确、非小值域、无 exp，无需特殊精度复检。

## 约束与要求

### 计算约束

- 中间结果 `max(x,0) ∈ [0, +∞)`，`min` 后限定 `[0, 6*scale]`，无溢出风险（clamp 天然有界）。
- 无 exp/指数、无 reduce、无矩阵运算。

### 资源约束

- **无 workspace**（逐元素运算，无中间缓存需求，`workspaceSize` 预期为 0）。
- 多核切分/UB 切分策略在方案设计阶段确定；对齐要求（如 32 字节）在设计阶段结合 dtype 与 DataCopy 约束明确。

### 确定性计算

- **默认支持（天然确定性）**：纯逐元素 clamp，无并行累加、无 reduce/matmul，相同输入必然产生相同输出，不涉及累加顺序问题。对性能无影响。

### 特殊约束

- **无 NaN 特殊处理**：遵从需求文档口径，NaN 行为交由底层 min/max 指令的硬件默认语义决定（与历史 TBE DSL 一致），不做 PyTorch 式显式 NaN 传播。
- 无性能指标要求（需求文档未给出利用率/带宽/延迟基线），性能达标验收为可选项。

> **注意**：输入 shape、dtype、边界情况等约束已在「ACLNN API 接口定义」说明，此处不重复。

## 可行性评估

| 维度 | 评估 | 结论 |
|------|------|------|
| 计算复杂度 | 两步逐元素 clamp（`Maxs` 后 `Mins`），无 reduce/matmul/exp | 极低，高度可行 |
| AscendC API | `Maxs(dst, src, 0)` + `Mins(dst, src, 6*scale)`，标准 Vector 标量运算 API | 直接可用 |
| dtype 覆盖 | int32/fp16/fp32/bf16 均在 Vector `Maxs/Mins` 支持范围内（fp32 按目标 arch 复核，dav-3510 支持） | 可行 |
| 迁移性 | PyTorch `clamp_min(0)+clamp_max(6*scale)` / 历史 TBE `vmaxs+vmins` → AscendC `Maxs+Mins` 一一对应 | 直接迁移 |
| 属性传递 | `scale` 经 Tiling/host 计算 `6*scale` 阈值下发 kernel | 简单 |
| workspace | 无需 workspace | 无风险 |
| 主要风险/开放项 | 平台已 CP1 确认为 Ascend950（dav-3510）单目标；fp32 向量运算 dav-3510 完备支持 | 低风险，无阻塞开放项 |

**总体结论**：算子数学简单、API 完备、无 workspace、确定性天然满足，实现风险低。原唯一开放项（目标平台范围）已由 CP1 确认为 **Ascend950 单目标**（详见「芯片类型 → CP1 已确认结论」），无遗留人工决策项。

## 附：需求追溯与 CP1 已确认项

| 追溯项 | 本文档取值 | 真值源 |
|--------|-----------|--------|
| 核心公式 | `y = min(max(x,0), 6*scale)` | `research/cann/formula.md` |
| scale 语义 | Float，默认 1.0，阈值 `6*scale` | `research/cann/formula.md` / `req_analysis §5.9` |
| dtype 矩阵 | int32/float16/float32/bfloat16 | `req_analysis §5.4.4` / LOG dtype 口径 |
| golden 口径 | `clamp_min(0)→mul→clamp_max(6*scale)` | `research/cann/golden.py` |
| 算子性质 | 逐元素 clamp，无 exp/workspace/NaN 处理 | LOG 需求区核心计算口径 |

**CP1 已确认项**（原「待 CP1 人工核对项」，2026-07-07 用户拍板）：
1. ✅ **目标平台范围**：确认 **Ascend950（dav-3510/arch35）单目标**，**不扩展** Atlas A2/A3（不新增 arch32/DAV_2201 分支）。原 950 支持性矛盾已消解（"不支持 950" 判定为历史废弃 TBE DSL 交付件构建状态、非数学约束），详见「芯片类型 → CP1 已确认结论」。
2. ✅ **通路定位**：确认 **GE IR 为对外交付（上库）通路**，**aclnn 降级为 aclnn_inner**（仅内部 UT/ST 精度验收调用，不对外上库）。详见「调用方式」「ACLNN API 接口定义」「图模式 IR 定义」。
3. ✅ **精度标准**：确认锁死 **「双千双万」商用标准**（fp16/bf16 双千分之一、fp32 双万分之一、int32 二进制一致/绝对误差 0），不再采用社区标准。详见「精度要求」。
