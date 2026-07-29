# FusedSgd 需求文档（新增 Ascend 950 / A5 RegBase 平台支持）

## 修订记录

| 版本 | 修订内容 | 修订时间 | 修订人(gitId) |
|-----|---------|---------|-------|
| v1.0 | 初始版本：为现有生产算子 FusedSgd 新增 Ascend 950 (A5, DAV_3510) 平台支持，采用 RegBase 编程范式全新编写 A5 kernel，功能/语义/dtype 与 A2/A3 完全一致 | 2026-07-28 | huang-qiang |

---

## 0. 本次开发范围（Scope）

> **本节为硬约束，优先级最高**：明确本次需求的边界，避免下游误改 A2/A3 既有行为。

- **本次开发范围 = 仅新增 Atlas A5（Ascend 950 / DAV_3510）平台的 RegBase kernel 实现**。
- **功能、数学语义、输入输出规格、数据类型矩阵、边界行为、错误码，A5 与现有 A2/A3 完全一致，不增不减**。
- **A2/A3（Ascend910B / Ascend910_93，Ascend C 高阶 API 实现）行为不变**：A5 kernel 与 A2/A3 kernel 并存，互不影响。现有 A2/A3 的 op_kernel 高阶 API 实现文件（`fused_sgd_f32.h`、`fused_sgd_f16_bf16.h`、`fused_sgd_base.h` 等）不改动语义。
- **明确不做**：不新增/删除输入输出、不新增/删除属性、不改动数学公式、不扩展新数据类型、不改变 aclnn 接口签名、不改动 A2/A3 精度基线。

### 现状梳理（决定 A5 落地的具体改动面）

研读现有 A2/A3 实现后确认各层与 SoC 的耦合情况：

| 层 | 文件 | 现状 | A5 需要的动作 |
|----|------|------|--------------|
| 算子原型 op def | `op_host/fused_sgd_def.cpp` | 仅 `AICore().AddConfig("ascend910b")` + `AddConfig("ascend910_93")` | **新增** `AddConfig("ascend950")`（A5 平台注册） |
| InferShape / InferDataType | `op_host/fused_sgd_infershape.cpp` | SoC 无关（纯 shape/dtype 透传） | 无需改动，A5 复用 |
| Tiling | `op_host/fused_sgd_tiling.cpp/.h` | 通过 `PlatformAscendC` 动态获取 coreNum/ubSize，SoC 无关 | 复用；A5 UB/核数由 `PlatformAscendC` 返回，需确认 RegBase kernel 的 UB 布局与 tiling 契约一致 |
| aclnn 接口 op_api | `op_api/aclnn_fused_sgd.cpp/.h` | **已含** `ASCEND950_DTYPE_SUPPORT_LIST` 与 `NpuArch::DAV_3510` 分支（dtype 支持列表已就绪） | 无需改动，A5 复用 |
| L2 接口 | `op_api/fused_sgd.cpp/.h` | SoC 无关 | 复用 |
| op_kernel | `op_kernel/fused_sgd.cpp` + `*.h` | Ascend C 高阶 API（A2/A3），按 `ORIG_DTYPE_PARAMS` 分发 BF16/FP16/FP32 | **新增** RegBase 实现，与高阶 API 实现并存；kernel 入口按平台/架构分发到 A5 RegBase 或 A2/A3 高阶 API |
| binary config | `op_host/config/ascend910b/`、`ascend910_93/` | 仅 A2/A3 | **新增** `config/ascend950/fused_sgd_binary.json`（A5 编译配置） |

> **结论**：Host 侧（infershape/tiling/aclnn）绝大部分已 SoC 无关或已预置 A5 分支，本次核心新增工作集中在 **op_kernel 的 RegBase 实现** + **op def 平台注册** + **A5 binary config**。

---

## 1. 需求背景

- **需求来源**: 现有生产算子 FusedSgd 当前仅支持 Atlas A2/A3（Ascend910B / Ascend910_93），随着 Atlas A5（Ascend 950）平台上线，训练优化器 FusedSgd 需要在 A5 平台可用。A5 采用新的 RegBase 编程范式（区别于 A2/A3 的 Ascend C 高阶 API），需为 A5 全新编写 kernel 以获得平台支持。
- **基线对齐**:
  - [x] 框架 API（对齐 PyTorch `torch.optim.SGD` 的融合语义，含 momentum / weight_decay / dampening / nesterov / maximize / grad_scale）
  - [x] 用户给定公式（与现有 A2/A3 实现完全一致的融合 SGD 更新公式，见 §4.1）
  - **权威基线 = 现有 A2/A3 实现**：本次 A5 实现以现有 A2/A3 的数学语义、输入输出、边界行为为唯一权威基线，逐项对照，不得自行改动。

### 算子扩展场景

**适用场景**: 基于已有算子扩展（新增平台支持）

| 项目 | 说明 |
|-----|------|
| 源算子信息 | FusedSgd，代码路径 `optim/fused_sgd/`，现支持 dtype: FLOAT / FLOAT16 / BFLOAT16，现支持平台: Atlas A2 (Ascend910B) / Atlas A3 (Ascend910_93) |
| 扩展内容 | 新增 Atlas A5（Ascend 950 / DAV_3510）平台支持，使用 RegBase 范式全新编写 A5 kernel，与 A2/A3 高阶 API 实现并存 |
| 扩展原因 | A5 平台（Ascend 950）为新一代硬件，采用 RegBase 编程范式；训练优化器 FusedSgd 需在 A5 上可用，且功能须与 A2/A3 保持完全一致 |

---

## 2. 运行环境

| 项目 | 本次新增（A5） | 现有保留（A2/A3） |
|-----|---------------|------------------|
| **服务器型号** | Atlas A5 训练系列 / Atlas A5 推理系列 | Atlas A2 训练/推理系列、Atlas A3 训练/推理系列 |
| **芯片号** | Ascend950DT（训练/Decode）、Ascend950PR（推理/Prefill） | Ascend910B（A2）、Ascend910_93（A3） |
| **SocVersion** | ASCEND950 | ASCEND910B |
| **编译宏架构** | **DAV_3510**（`__NPU_ARCH__=3510`） | DAV_2201（`__NPU_ARCH__=2201`） |
| **编程范式** | **RegBase**（SIMD-Regbase） | Ascend C 高阶 API |

- **当前开发环境（已确认）**: 设备 **Ascend950PR**，运行时 arch **dav-3510**，CANN **9.0.0-beta.2**（详见 `docs/LOG.md` 环境检查记录）。
- **架构映射依据**（`npu-arch` 技能 §0 产品映射表）: Atlas A5 训练/推理 → SocVersion `ASCEND950` → NpuArch `DAV_3510` → `__NPU_ARCH__=3510`。Ascend950PR = Prefill（推理形态），Ascend950DT = Decode（训练形态）。
- **A5 平台能力边界**（`npu-arch` 技能）: DAV_3510 新增 FP8 / RegBase / SIMT / NDDMA 等能力。**本算子为纯逐元素向量计算（无 Cube / 无 Reduce / 无 FP8），仅使用 RegBase 的 SIMD 向量语义即可，不依赖 A5 的 FP8/矩阵/CCU 等特性。**

---

## 3. 调用方式

| 调用方式 | 是否支持 | 说明 |
|---------|---------|------|
| ACLNN 调用 | ✅ 支持 | 复用现有两段式 `aclnnFusedSgdGetWorkspaceSize` / `aclnnFusedSgd`，接口签名不变；A5 复用现有 op_api（已含 DAV_3510 分支） |
| GE IR 构图 | ✅ 支持 | 复用现有 `FusedSgd` 算子原型 + InferShape；A5 需在 op def 新增 `AddConfig("ascend950")` |
| torch_npu 单算子 | ❌ 不支持 | 与 A2/A3 一致，本次不新增 |
| torch.compile 入图 | ❌ 不支持 | 与 A2/A3 一致，本次不新增 |
| GE 图模式-静态 shape | ❌ 不支持 | 与 A2/A3 一致，本次不新增 |
| GE 图模式-动态 shape | ❌ 不支持 | 与 A2/A3 一致，本次不新增 |

> A5 的调用方式与 A2/A3 完全一致，本次不改变任何调用入口，仅使既有 ACLNN / GE IR 调用能落到 A5 平台。

---

## 4. 算子规格

### 4.1 基本信息

- **算子名称**: FusedSgd（IR 名）/ fused_sgd（kernel 入口）
- **仓规划**: `optim/fused_sgd/`（现有生产算子，本次新增 A5 实现）
- **数学公式**（与 A2/A3 完全一致）:

  逐 tensor、逐元素计算。记待更新参数 θ（params）、梯度 g（grads）、动量 v（x / momentum buffer）、梯度缩放 s（gradScale）：

  ```
  (Step 1) 梯度缩放:   g̃_t = g_t / s              (s 存在)   否则  g̃_t = g_t
  (Step 2) 最大化:     ĝ_t = -g̃_t                 (maximize) 否则  ĝ_t = g̃_t
  (Step 3) 权重衰减:   ḡ_t = ĝ_t + weightDecay · θ_t
  (Step 4) 动量更新:   v_{t+1} = ḡ_t                            (isFirstStep, 存在动量)
                       v_{t+1} = μ·v_t + (1 - dampening)·ḡ_t    (非首步, 存在动量)
  (Step 5) final grad: g_final = ḡ_t + μ·v_{t+1}                (nesterov, 存在动量)
                       g_final = v_{t+1}                        (存在动量, 非 nesterov)
                       g_final = ḡ_t                            (无动量)
  (Step 6) 参数更新:   θ_{t+1} = θ_t - lr · g_final
  (Step 7) 梯度回写:   g_{t+1} = g̃_t              (仅在梯度缩放生效时回写缩放后的梯度)
  ```

  其中 μ = momentum。上述公式与现有实现（`op_kernel/fused_sgd_f32.h`、`fused_sgd_f16_bf16.h` 逐行核对）一致。

- **计算与精度实现约束（须与 A2/A3 一致）**:
  - **FP32 输入**: 全程 FP32 计算（`FusedSgdF32`）。
  - **FP16 / BF16 输入**: 搬入后 Cast 到 FP32，全程以 **FP32 中间精度**计算，最终 Cast 回原始类型（`RoundMode::CAST_RINT`）写回（`FusedSgdF16Bf16`）。A5 RegBase 实现须保持相同的「低精度输入→FP32 中间计算→低精度输出」策略，以对齐 A2/A3 精度基线。

### 4.2 输入输出规格

#### 输入

| 参数 | 角色 | shape | dtype | format | 可选 |
|------|------|-------|-------|--------|------|
| params (θ) | 输入/输出（原地更新） | 每 tensor ≤ 8 维，各 tensor 独立 | BFLOAT16 / FLOAT16 / FLOAT | ND | 否（DYNAMIC 动态输入，TensorList） |
| grads (g) | 输入/输出（缩放后可回写） | 与同索引 params 相同 | BFLOAT16 / FLOAT16 / FLOAT | ND | 否（DYNAMIC，TensorList） |
| x (v, 动量) | 输入 | 与同索引 params 相同 | BFLOAT16 / FLOAT16 / FLOAT | ND | 是（OPTIONAL，为空则无动量分支） |
| grad_scale (s) | 输入 | [1] | FLOAT | ND | 是（OPTIONAL，为空则跳过缩放） |

#### 输出

| 参数 | 角色 | shape | dtype | format |
|------|------|-------|-------|--------|
| params (out) | 更新后的参数 θ_{t+1} | 与输入 params 相同 | 与输入 params 相同 | ND |
| grads (out) | 缩放后的梯度 g̃_t（仅缩放生效时回写） | 与输入 grads 相同 | 与输入 grads 相同 | ND |
| y (v out) | 更新后的动量 v_{t+1} | 与输入 x 相同 | 与输入 x 相同 | ND |

- **约束**: params / grads / x 三者同索引 tensor 的 dtype 相同、shape 相同；grad_scale 固定为 FLOAT、shape=[1]。输出 dtype/shape 由 InferDataType/InferShape 透传自对应输入。

### 4.3 数据类型支持（A5 与 A2/A3 一致）

- [x] fp16（FLOAT16）
- [x] fp32（FLOAT）
- [x] bfloat16（BFLOAT16）
- [ ] int8（不支持）

**dtype 矩阵**:

| params | grads | x (动量) | grad_scale | 输出 params/grads/y | 支持 |
|--------|-------|----------|-----------|---------------------|------|
| FLOAT | FLOAT | FLOAT | FLOAT | FLOAT | ✅ |
| FLOAT16 | FLOAT16 | FLOAT16 | FLOAT | FLOAT16 | ✅ |
| BFLOAT16 | BFLOAT16 | BFLOAT16 | FLOAT | BFLOAT16 | ✅ |

> params / grads / x 必须同 dtype（tiling 与 op_api 双重校验）；grad_scale 恒为 FLOAT。

### 4.4 精度要求

FusedSgd 为浮点计算类算子（输入输出均为浮点），采用 **MERE/MARE Threshold 单标杆比对**（依据 `ops-precision-standard` 浮点计算类标准）。通过标准: MERE < Threshold 且 MARE < 10 × Threshold。

| 数据类型 | Threshold | MERE 上限 | MARE 上限 |
|---------|-----------|-----------|-----------|
| FLOAT16 | 2^-10 (≈9.77e-4) | < 2^-10 | < 10 × 2^-10 |
| BFLOAT16 | 2^-7 (≈7.81e-3) | < 2^-7 | < 10 × 2^-7 |
| FLOAT32 | 2^-13 (≈1.22e-4) | < 2^-13 | < 10 × 2^-13 |

- **A5 精度基线 = A2/A3**: A5 RegBase 实现的精度须与 A2/A3 对齐（同为低精度输入 FP32 中间计算），并满足上述 Threshold 标准。

---

## 5. ACLNN API 接口定义（与 A2/A3 一致，A5 复用）

### 5.1 接口声明

```cpp
// 第一段：计算 workspace 大小
aclnnStatus aclnnFusedSgdGetWorkspaceSize(
    const aclTensorList *paramsRef,
    const aclTensorList *gradsRef,
    const aclTensorList *momentumBufferListOptionalRef,
    const aclTensor     *gradScaleOptional,
    float                weightDecay,
    float                momentum,
    float                lr,
    float                dampening,
    bool                 nesterov,
    bool                 maximize,
    bool                 isFirstStep,
    uint64_t            *workspaceSize,
    aclOpExecutor      **executor);

// 第二段：执行计算
aclnnStatus aclnnFusedSgd(
    void          *workspace,
    uint64_t       workspaceSize,
    aclOpExecutor *executor,
    aclrtStream    stream);
```

### 5.2 参数说明

| 参数名 | 类型 | 输入/输出 | 说明 |
|-------|------|----------|------|
| paramsRef | const aclTensorList* | 输入/输出 | 待更新参数 θ。BFLOAT16/FLOAT16/FLOAT，ND，≤8 维，不支持空 Tensor |
| gradsRef | const aclTensorList* | 输入/输出 | 梯度 g。dtype/shape 与 params 一致，不支持空 Tensor |
| momentumBufferListOptionalRef | const aclTensorList* | 输入/输出 | 动量 v。dtype/shape 与 params 一致，支持空 TensorList（为空则无动量） |
| gradScaleOptional | const aclTensor* | 输入 | 梯度缩放 s。FLOAT，shape=[1]，支持空（为空则跳过缩放） |
| weightDecay | float | 属性 | 权重衰减，默认 0.0，≥ 0 |
| momentum | float | 属性 | 动量因子 μ，默认 0.0，≥ 0（有动量时须 > 0，无动量时须为 0） |
| lr | float | 属性 | 学习率，默认 1e-3，≥ 0 |
| dampening | float | 属性 | 动量阻尼，默认 0.0 |
| nesterov | bool | 属性 | 是否启用 Nesterov，默认 false（启用时须 momentum > 0 且 dampening = 0） |
| maximize | bool | 属性 | 是否最大化目标，默认 false |
| isFirstStep | bool | 属性 | 是否首步更新，默认 true |
| workspaceSize | uint64_t* | 输出 | 返回 device workspace 大小 |
| executor | aclOpExecutor** | 输出 | 返回算子执行器 |

### 5.3 约束与限制（与 A2/A3 一致）

- **类型约束**: params/grads/x 三者及各自 TensorList 内所有 tensor 同 dtype，且 ∈ {FLOAT, FLOAT16, BFLOAT16}；grad_scale 恒为 FLOAT。
- **shape 约束**: params/grads/x 中每个 tensor 维度 ≤ 8；同索引 tensor shape 相同；grad_scale shape=[1]。
- **广播规则**: 无广播（逐元素、同 shape 计算）。
- **属性约束**: lr/momentum/weightDecay ≥ 0；gradScale ≠ 0；nesterov 时须 momentum>0 且 dampening=0；有动量时 momentum>0，无动量时 momentum=0。
- **边界情况处理**:
  - paramsRef/gradsRef **不支持空 Tensor**；momentumBufferListOptionalRef、gradScaleOptional **支持空**（为空按对应分支跳过）。
  - `paramsRef->Size() == 0`（空 TensorList）: 直接返回 ACLNN_SUCCESS（no-op）。
  - InferShape/tiling 中单个 tensor 元素数为 0 时跳过（`continue`）。
  - isFirstStep 在无动量时无效（仅告警 OP_LOGW）。
- **错误码**:

  | 返回值 | 错误码 | 触发条件 |
  |--------|--------|---------|
  | ACLNN_ERR_PARAM_NULLPTR | 161001 | paramsRef/gradsRef/momentum/grad_scale 中含空指针 |
  | ACLNN_ERR_PARAM_INVALID | 161002 | dtype 不支持 / dtype 不一致 / shape 不一致 / 维度 >8 / lr,momentum,weightDecay<0 / gradScale=0 / nesterov 前置不满足 |

---

## 6. 图模式 IR 定义

- **IR 算子名称**: `FusedSgd`
- **输入**: params (DYNAMIC)、grads (DYNAMIC)、x (DYNAMIC)、grad_scale (OPTIONAL)，DataType {DT_FLOAT, DT_FLOAT16, DT_BF16}（grad_scale 恒 DT_FLOAT），Format ND
- **输出**: params (DYNAMIC)、grads (DYNAMIC)、y (DYNAMIC)，DataType {DT_FLOAT, DT_FLOAT16, DT_BF16}，Format ND
- **属性定义**: weight_decay(float,0.0)、momentum(float,0.0)、lr(float,1e-3)、dampening(float,0.0)、nesterov(bool,false)、maximize(bool,false)、is_first_step(bool,true)
- **InferShape**: 输出 shape 透传对应输入 shape；InferDataType 透传对应输入 dtype
- **动态 shape 支持**: 否（与 A2/A3 一致，本次不新增）
- **平台注册（本次 A5 新增）**: `AICore().AddConfig("ascend910b")` + `AddConfig("ascend910_93")` 基础上**新增** `AddConfig("ascend950")`

---

## 7. 性能要求

- 本次为平台功能对齐需求，**无强制性能指标**。
- 建议 A5 RegBase 实现达到与算子计算规模相称的向量吞吐（逐元素、访存密集型），性能验收为可选（若执行，对标 A2/A3 同规模用例的相对加速比或利用率）。

---

## 8. 约束与要求

### 8.1 计算约束

- 低精度（FP16/BF16）输入须以 **FP32 中间精度**计算再 Cast 回，避免中间结果精度损失（与 A2/A3 一致）。
- 各计算步骤的分支条件（gradScale / maximize / weightDecay / useMomentum / isFirstStep / nesterov）须与 A2/A3 逐一对齐，尤其：
  - 梯度缩放生效时须回写缩放后的梯度到 grads 输出。
  - nesterov 分支须在动量写回 GM 之后再计算 `g_final = ḡ + μ·v_{t+1}`。
  - 无动量分支 `g_final = ḡ_t`。

### 8.2 资源约束

- workspace: 复用现有 tiling 的 `sysWorkspaceSize`（LibApiWorkSpaceSize），本次不新增额外 workspace 需求。
- 核数 / UB: A5 由 `PlatformAscendC` 运行时返回（DAV_3510 UB 典型 248KB，核数因 SKU 而异），**禁止硬编码**；RegBase kernel 的 UB 布局须与 tiling 计算的 `coreCalcMax` 契约一致。
- 对齐: 沿用 32 字节对齐搬运约定（DataCopyPad / 块对齐）。

### 8.3 确定性计算

**适用场景**: 本算子为逐元素计算，**不含 Reduce / 矩阵运算**，无跨元素累加顺序问题。

- **默认支持**: 是（逐元素运算天然确定性，相同输入产生相同输出）。
- **累加顺序**: 不涉及（无归约）。
- **数值精度 / 性能影响**: 无额外确定性代价。

### 8.4 特殊约束

- **功能一致性（硬要求）**: A5 RegBase 实现的数学语义、参数语义、边界行为、错误码必须与现有 A2/A3 逐项一致，不得自行简化或改动。
- **并存不干扰**: A5 kernel 与 A2/A3 高阶 API kernel 并存；不得改动 A2/A3 既有实现的语义与精度基线。

> **注意**: 输入 shape、dtype、广播规则、边界情况等约束已在 §5 ACLNN API 接口定义中说明，此处不重复。

---

## 9. 可行性评估（RegBase 全新实现）

| 维度 | 评估结论 |
|------|---------|
| **算子性质** | 纯逐元素向量算子（Muls / Add / Sub / Cast，无 Cube / 无 Reduce / 无广播），与 RegBase SIMD 向量语义高度契合，实现复杂度低 ✅ |
| **A5 特性依赖** | 不依赖 FP8 / 矩阵 / CCU / NDDMA 等 A5 独有高级特性，仅需基础 RegBase 向量 API ✅ |
| **Host 侧改动面** | infershape/tiling/op_api 绝大部分已 SoC 无关，op_api 已预置 `DAV_3510` dtype 分支；核心新增仅 op_kernel（RegBase）+ op def 平台注册 + A5 binary config，改动面可控 ✅ |
| **精度对齐** | 沿用「低精度输入→FP32 中间计算→低精度输出」策略即可对齐 A2/A3 精度基线（MERE/MARE Threshold）✅ |
| **参考资产** | RegBase 有 `ascendc-regbase-best-practice` 技能（API 白名单、实现结构、pitfalls、真实参考算子表）可指导实现；设计阶段须据此定位真实 RegBase 参考实现 ✅ |
| **环境就绪** | Ascend950PR / DAV_3510 / CANN 9.0.0-beta.2 设备与环境已就绪（LOG.md 环境检查通过）✅ |
| **风险点** | (1) RegBase 向量 API 与高阶 API 语义映射需逐一确认（避免凭函数名猜测）；(2) UB 布局与 tiling `coreCalcMax` 契约需对齐；(3) FP16/BF16 的 Cast 舍入模式须匹配 A2/A3（CAST_RINT）以对齐精度。以上均属实现细节，由方案设计阶段（1.3）细化。 |

**结论**: RegBase 全新实现 A5 kernel **可行**，风险可控，核心工作量集中在 op_kernel。功能一致性通过「逐项对照 A2/A3 + spec.yaml 机器化锁定 + 精度 Threshold 验收」三重保障。

---

## 附：与 A2/A3 一致性核对清单（供下游 spec / 设计 / 测试对照）

- [x] 数学公式 7 步逐行核对（对照 `fused_sgd_f32.h` / `fused_sgd_f16_bf16.h`）一致
- [x] dtype 矩阵（FLOAT/FLOAT16/BFLOAT16，grad_scale=FLOAT）一致
- [x] 输入输出规格（params/grads/x/grad_scale → params/grads/y）一致
- [x] 属性集合（7 个属性及默认值）一致
- [x] 约束与错误码（161001/161002 触发条件）一致
- [x] 边界行为（空 TensorList / 空 tensor / 空动量 / 空缩放 / isFirstStep 无动量告警）一致
- [x] 精度策略（低精度 FP32 中间计算 + CAST_RINT 回写）一致
