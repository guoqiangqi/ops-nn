# ApplyFtrl 需求文档

## 修订记录

| 版本 | 修订内容 | 修订时间 | 修订人(gitId) |
|-----|---------|---------|-------|
| v1.0 | 初始版本（1.2 需求分析） | 2026-06-14 | zhaohujie |
| v1.1 | CP5 后 4.2 代码检视 MED-A 文档一致性修订（仅文档对齐，不改需求/数值）：§8.2 workspace 修订为「本 ascend910b registry-invoke UB-only kernel user workspace=0」；原「系统 16 MB SYS_WORKSPACE=16777216」系 mainline arch35/baseline 假设，不适用本实现。详见 DESIGN §3.8 / 修订记录 v1.2。 | 2026-06-15 | zhaohujie |

## 1. 需求背景

- **需求来源**: SoC 扩展任务。`ops-nn/optim/apply_ftrl` 已是完整算子，但其 `AddConfig` 仅覆盖 `ascend950`（kernel 仅在 `op_kernel/arch35/`，基于 atvoss `ElewiseSch` DAG），开源仓内**无 ascend910b 原生 kernel**。本任务为 ascend910b 补一份开源的原生 AscendC kernel 实现（registry-invoke 方式，自带 Kernel/Tiling），落在 `experimental/optim/apply_ftrl/`。
- **基线对齐**:
  - [x] 框架 API：TensorFlow `tf.raw_ops.ApplyFtrl`（FTRL-proximal 优化器；**无 PyTorch 等价**）
  - [ ] 论文公式
  - [x] 用户给定公式（见 §4.1；与 `optim/apply_ftrl` proto/README + canndev TBE `apply_ftrl_d.py` 一致）
- **语义/接口真值源**（当前检出树）:
  - `optim/apply_ftrl/op_graph/apply_ftrl_proto.h`（`REG_OP(ApplyFtrl)` 输入/输出/属性定义）
  - `optim/apply_ftrl/op_host/apply_ftrl_def.cpp`、`apply_ftrl_infershape.cpp`、`apply_ftrl_tiling.{h,cpp}`
  - `optim/apply_ftrl/op_kernel/arch35/apply_ftrl_dag.h`（确认 Out0=var / Out1=accum / Out2=linear 的原地更新语义）
- **算法/数值真值源**（仅供阅读对标，不并入构建、不注册 OpType）:
  - canndev TBE/DSL：`/home/zhj-container/repo/CANN-Dev/ops/built-in/tbe/impl/apply_ftrl_d.py`（`apply_ftrl_d_compute` 完整算法：fp32 内算、`_pow=exp(index*ln(data))`、sign + 软阈值）及 `dynamic/apply_ftrl_d.py`
  - 算子原型：`/home/zhj-container/repo/CANN-Dev/ops/built-in/op_proto/inc/nn_training_ops.h:1750`（`REG_OP(ApplyFtrl)`）
- **kernel 模板真值源**（registry-invoke 布局/签名/模板键）: `experimental/optim/apply_proximal_adagrad`（经典 AscendC intrinsic kernel + `ASCENDC_TPL_*` 模板键，`PAD_TAIL`/`HAS_L1`）。

### 模型结构分析(可选)

不适用。ApplyFtrl 为单算子（优化器更新算子），非融合算子。FTRL（Follow-The-Regularized-Leader）是带 L1/L2 正则的在线学习优化器，常用于大规模稀疏特征（推荐/广告 CTR）模型的参数更新。

## 2. 运行环境

- **服务器型号**: Atlas A2 训练/推理系列产品、Atlas A3 训练/推理系列产品（ascend910b 家族）
- **芯片号**: **ascend910b**（本机环境为 Ascend 910B3，与目标芯片家族一致）
- **编译宏架构**: **DAV_2201**（`__NPU_ARCH__=2201`，arch 目录简写 `arch22`；运行时 `NpuArch::DAV_2201`）
- **CANN 版本**: 9.0.0（本机；运行时依赖基线 9.0）
- **架构能力**: UB 192KB、Cube 核数典型 24（运行时以 `PlatformAscendC` 接口动态获取，禁止硬编码）
- **OpType 注册说明**: 本任务为 SoC 扩展，**刻意复用同名 OpType `ApplyFtrl`**（与主线 `optim/apply_ftrl` 一致，不改名）。主线（外层）与 experimental 通过 `ENABLE_EXPERIMENTAL` 开关**互斥构建**，构建期不冲突。

> **注**：arch35（ascend950）路径已存在，使用 atvoss DAG（`ElewiseSch`），属 DAV_3510 能力分支；本任务**仅新增 ascend910b（DAV_2201）原生经典 intrinsic kernel**，不改动 arch35 既有实现。

## 3. 调用方式

| 调用方式 | 是否支持 | 说明 |
|---------|---------|------|
| ACLNN 调用 | △（本任务新增、派生） | ApplyFtrl **无 CANN 已部署的 aclnn 接口**。registry-invoke 自带 kernel 可派生一套两段式 aclnn 封装（详见 §5，标注为本任务新增、非 CANN 已部署接口）。 |
| GE 图模式-静态 shape | ✅ | 接口真值源 = `apply_ftrl_proto.h`；样例见 `optim/apply_ftrl/examples/test_geir_apply_ftrl.cpp` |
| GE 图模式-动态 shape | ✅ | def 已声明 `DynamicShapeSupportFlag(true)` / `DynamicRankSupportFlag(true)` / `DynamicCompileStaticFlag(true)` |
| torch_npu 单算子 | ❌ | 无 PyTorch 等价 |
| torch.compile 入图 | ❌ | 无 PyTorch 等价 |
| TensorFlow 算子 | ✅（兼容语义） | 对标 `tf.raw_ops.ApplyFtrl` |

## 4. 算子规格

### 4.1 基本信息

- **算子名称**: apply_ftrl（OpType: `ApplyFtrl`）
- **算子功能**: 根据 FTRL-proximal 方案**原地更新**变量 `var`，并同步原地更新 `accum`、`linear`。
- **范式**: Elementwise（逐元素独立计算，无跨元素/跨核依赖；scalar 输入广播到张量 shape）
- **仓规划**: `experimental/optim/apply_ftrl/`（ascend910b registry-invoke 开源实现）
- **数学公式**（与 proto / README / canndev TBE 一致；逐元素）:

  $$
  accum\_new = accum + grad \times grad
  $$

  $$
  linear = linear + grad - \frac{accum\_new^{-lr\_power} - accum^{-lr\_power}}{lr} \times var
  $$

  $$
  quadratic = \frac{accum\_new^{-lr\_power}}{lr} + 2 \times l2
  $$

  $$
  var =
  \begin{cases}
  \dfrac{sign(linear) \times l1 - linear}{quadratic}, & |linear| > l1 \\[2ex]
  0, & |linear| \le l1
  \end{cases}
  $$

  $$
  accum = accum\_new
  $$

  - 其中 `sign(x) ∈ {-1, 0, +1}`（`x>0→1`，`x<0→-1`，`x=0→0`；DAG 通过 `Compare(>0)`/`Compare(<0)` + `Select` 实现）。
  - 上式中 `linear`、`accum`、`var` 在公式右侧均指**本次更新前**的值，左侧为更新后写回值。`var` 的更新使用的是**新 linear**（即 `linear_new`）。
  - **幂运算**：`a^{-lr\_power}`。canndev TBE 以 `_pow(data, index) = exp(index × ln(data))` 实现（要求 `data > 0`）。新 910b kernel 的 `Power` 实现方式（直接 `Power` API vs `Exp(index*Ln(data))` 分解）在 1.3 方案设计阶段经 API 验证后确定。

### 4.2 输入输出规格

#### 输入（8 个；顺序固定，与 proto / GE IR 一致）

| 序号 | 参数名 | 角色 | shape | dtype | 格式 | 说明 |
|----|--------|------|-------|-------|------|------|
| 0 | var | 张量（Ref，原地更新） | 任意 ND，与 accum/linear/grad 一致 | BF16/FLOAT16/FLOAT | ND | 待更新参数，来自 Variable |
| 1 | accum | 张量（Ref，原地更新） | 同 var | 同 var | ND | 梯度平方累加器（要求各元素 ≥ 0） |
| 2 | linear | 张量（Ref，原地更新） | 同 var | 同 var | ND | 校正项，来自 Variable |
| 3 | grad | 张量 | 同 var | 同 var | ND | 当前步梯度 |
| 4 | lr | 标量 | 0-D 或 1 元素 1-D | 同 var | ND | 学习率（缩放因子；要求 lr ≠ 0） |
| 5 | l1 | 标量 | 0-D 或 1 元素 1-D | 同 var | ND | L1 正则化系数 |
| 6 | l2 | 标量 | 0-D 或 1 元素 1-D | 同 var | ND | L2 正则化系数 |
| 7 | lr_power | 标量 | 0-D 或 1 元素 1-D | 同 var | ND | 缩放因子幂次 |

#### 输出

| 序号 | 参数名 | shape | dtype | 格式 | 说明 |
|----|--------|-------|-------|------|------|
| 0 | var | 同输入 var | 同输入 var | ND | 更新后的 var（与输入 var 共享存储） |

#### 原地更新语义（关键）

- GE proto **仅声明 1 个输出端口 `var`**（`.OUTPUT(var, ...)`）。
- **三个张量 `var` / `accum` / `linear` 均被原地更新**（Ref Tensor 语义）：
  - `var` 经显式输出端口写回（output[0]）；
  - `accum`、`linear` 经各自的 **input ref 端口**原地写回（对应 arch35 DAG 的 `Placeholder::Out1<U>=accum`、`Placeholder::Out2<U>=linear`）。
- registry-invoke kernel 入口签名（参照 `apply_proximal_adagrad`，全输入 → 全输出 → workspace → tiling）：`(var, accum, linear, grad, lr, l1, l2, lr_power, var_out, workspace, tiling)`；kernel 内将形参 `accum`/`linear` 同时当作输入与原地写回端口。
- 调用方须将 `var` / `accum` / `linear` 视为**可被算子修改的存储**。

### 4.3 数据类型支持

支持 3 种浮点 dtype。**所有 8 个输入与输出 dtype 必须严格一致**（无类型推导/提升，无混合精度入参）。

- [x] **fp16**（FLOAT16）
- [x] **fp32**（FLOAT）
- [x] **bfloat16**（BF16）
- [ ] int8 / 其它（不支持）

| 用例 | var/accum/linear/grad | lr/l1/l2/lr_power | 输出 var | 内部计算 dtype |
|------|------------------------|-------------------|----------|----------------|
| 1 | FLOAT | FLOAT | FLOAT | FLOAT（直接计算） |
| 2 | FLOAT16 | FLOAT16 | FLOAT16 | **FLOAT32**（入口 Cast 升精度，末尾 Cast 回 fp16） |
| 3 | BF16 | BF16 | BF16 | **FLOAT32**（入口 Cast 升精度，末尾 Cast 回 bf16） |

- **内部计算策略（参 canndev `apply_ftrl_d.py`）**：bf16/fp16 输入在 kernel 内统一 Cast 到 fp32 完成全部中间计算（含 `accum_new`、幂运算、sign+软阈值、`quadratic`、`div`），最后 Cast 回原 dtype 输出，以提升数值精度。fp32 直接计算。
- **已知工程约束（从 `apply_proximal_adagrad` 承接）**：bf16 路径上 `lr/l1/l2/lr_power` 标量读取与 tail padding 构造，需通过 LocalTensor 借道 + Vector Cast，规避 bisheng 后端 scalar 路径上的 "not support bf16 type cast" 限制（详见 §8.4，设计/开发阶段落实）。

### 4.4 精度要求

依据 `ops-precision-standard` 决策树：输入输出**均为浮点** → 用户未明确要求商用标准 → **浮点计算类社区标准**（MERE/MARE Threshold，单标杆比对）。

| 数据类型 | Threshold | 数值 | 判定 |
|---------|-----------|------|------|
| **FLOAT16** | 2^-10 | ≈ 0.000977 | MERE < Threshold 且 MARE < 10×Threshold |
| **BFLOAT16** | 2^-7 | ≈ 0.00781 | MERE < Threshold 且 MARE < 10×Threshold |
| **FLOAT32** | 2^-13 | ≈ 0.000122 | MERE < Threshold 且 MARE < 10×Threshold |

- MERE = `avg(|actual - golden| / (|golden| + 1e-7))`；MARE = `max(|actual - golden| / (|golden| + 1e-7))`。
- **标杆构造**：CPU golden 按 §4.1 公式在 fp64/fp32 上实现（对标 `tf.raw_ops.ApplyFtrl` 语义）；输入需保证 `accum ≥ 0`、`lr ≠ 0` 以避免幂/除法奇点（见 §8）。
- 三个原地更新输出（var、accum、linear）均参与精度比对。

## 5. ACLNN API 接口定义

> **接口状态说明（重要）**：`ApplyFtrl` **无 CANN 已部署的 aclnn 接口**——它是 GE 图模式 / TensorFlow 算子，接口真值源为 `op_graph/apply_ftrl_proto.h`。
> 本节 §5.1 给出**真值源 GE 图模式签名**；§5.2 给出**基于本算子定义派生的 aclnn 两段式原型**（**本任务新增、非 CANN 已部署接口**，仅当按 registry-invoke 自带 kernel 提供 aclnn 封装时落地，最终签名以 1.3 方案设计 + L0 实现为准）。

### 5.1 GE 图模式签名（真值源）

```
REG_OP(ApplyFtrl)
    .INPUT(var,      TensorType::NumberType())   // BF16/FLOAT16/FLOAT, ND
    .INPUT(accum,    TensorType::NumberType())
    .INPUT(linear,   TensorType::NumberType())
    .INPUT(grad,     TensorType::NumberType())
    .INPUT(lr,       TensorType::NumberType())    // scalar
    .INPUT(l1,       TensorType::NumberType())    // scalar
    .INPUT(l2,       TensorType::NumberType())    // scalar
    .INPUT(lr_power, TensorType::NumberType())    // scalar
    .OUTPUT(var,     TensorType::NumberType())    // 仅 var；accum/linear 经 input ref 原地更新
    .ATTR(use_locking, Bool, false)               // 仅支持 false
    .OP_END_FACTORY_REG(ApplyFtrl)
```

- 构图调用样例：`optim/apply_ftrl/examples/test_geir_apply_ftrl.cpp`（按 `var→accum→linear→grad→lr→l1→l2→lr_power` 串接 8 个 `Data`，scalar 输入 shape `{1}`，`set_attr_use_locking(false)`）。

### 5.2 派生 aclnn 两段式原型（本任务新增，非 CANN 已部署）

```cpp
// 第一段：计算 workspace 大小（参数顺序与 proto 输入一致；varRef 同时为输入与原地输出）
aclnnStatus aclnnApplyFtrlGetWorkspaceSize(
    aclTensor*       varRef,      // 输入/输出（原地更新）
    aclTensor*       accumRef,    // 输入/输出（原地更新）
    aclTensor*       linearRef,   // 输入/输出（原地更新）
    const aclTensor* grad,
    const aclTensor* lr,          // scalar tensor（0-D 或 1 元素）
    const aclTensor* l1,
    const aclTensor* l2,
    const aclTensor* lrPower,
    bool             useLocking,  // 仅 false
    uint64_t*        workspaceSize,
    aclOpExecutor**  executor);

// 第二段：执行计算
aclnnStatus aclnnApplyFtrl(
    void*           workspace,
    uint64_t        workspaceSize,
    aclOpExecutor*  executor,
    aclrtStream     stream);
```

### 5.2.1 参数说明（派生 aclnn）

| 参数名 | 类型 | 说明 |
|-------|------|------|
| varRef | aclTensor* | 待更新参数，原地更新（公式 var）；BF16/FLOAT16/FLOAT，ND |
| accumRef | aclTensor* | 梯度平方累加器，原地更新（公式 accum，要求 ≥ 0）；同 var dtype/shape |
| linearRef | aclTensor* | 校正项，原地更新（公式 linear）；同 var dtype/shape |
| grad | const aclTensor* | 当前步梯度；同 var dtype/shape |
| lr | const aclTensor* | 学习率标量（0-D 或 1 元素）；同 var dtype；要求 ≠ 0 |
| l1 | const aclTensor* | L1 正则系数标量；同 var dtype |
| l2 | const aclTensor* | L2 正则系数标量；同 var dtype |
| lrPower | const aclTensor* | 缩放因子幂次标量；同 var dtype |
| useLocking | bool | 是否加锁，仅支持 false |
| workspaceSize | uint64_t* | 输出，Device workspace 大小 |
| executor | aclOpExecutor** | 输出，算子执行器 |

### 5.3 约束与限制

- **dtype**：var/accum/linear/grad/lr/l1/l2/lr_power 与输出 var **dtype 必须完全一致**，取值 ∈ {BF16, FLOAT16, FLOAT}；无类型推导，无混合精度入参。
- **shape**：var/accum/linear/grad **shape 必须完全一致**（逐元素）；lr/l1/l2/lr_power 必须为 **0-D 或 1 元素 1-D** 标量。
- **广播**：仅 scalar（lr/l1/l2/lr_power）广播到张量 shape；张量之间不广播。
- **空 Tensor / 0 元素**：infershape 直通（output var shape = input var shape）；kernel 须对 0 元素安全处理（无计算、不写越界）。
- **use_locking**：仅 false；true 不支持。
- **原地更新**：var/accum/linear 均被原地修改（见 §4.2）。

## 6. 图模式 IR 定义

- **IR 算子名称**: `ApplyFtrl`
- **输入输出规格**: 8 输入（var/accum/linear/grad + lr/l1/l2/lr_power），1 声明输出（var）；张量 dtype ∈ {BF16, FLOAT16, FLOAT}，格式 ND。
- **属性定义**: `use_locking`（Bool，默认 false，仅支持 false）。
- **InferShape**: `var_out.shape = var.shape`（`apply_ftrl_infershape.cpp`）。
- **InferDataType**: `var_out.dtype = var.dtype`。
- **动态 shape 支持**: 是（`DynamicShapeSupportFlag`/`DynamicRankSupportFlag`/`DynamicCompileStaticFlag` 均 true）。

## 7. 性能要求

- **性能目标（软目标，未达标不阻断）**: 力争 kernel 端到端耗时（ascend910b，目标 shape/dtype）**≤ 基线耗时的 0.6 倍**。
- **基线选取优先级**:
  1. 本仓**无** ascend910b 开源同算子（mainline `optim/apply_ftrl` 仅 arch35/ascend950）→ 跳过；
  2. **CANN 包内内建 ApplyFtrl**（经 GE 图模式下发，参考 `apply_ftrl_proto.h` + `examples/test_geir_apply_ftrl.cpp`）—— **首选基线**；
  3. 若内建不可运行 → CANN-Dev TBE/DSL（`apply_ftrl_d.py`）参考实现；
  4. 皆不可运行 → 写绝对 us/op 目标并标注「无基线」。
- **测量方法**: `msprof op`（`--warm-up>=10 --launch-count>=5`）或 ATK 取 `Avg Time(us)`；上报 `custom_avg / baseline_avg`（目标 ≤ 0.6）。
- **测量条件**: 固定 ascend910b；**≥ 8 组代表性 (shape, dtype)** 逐例上报（覆盖 fp32/fp16/bf16 × 对齐/非对齐尾块 × 小/中/大 shape）。
- **利用率 / 带宽 / 延迟**: Elementwise 算子为 IO-bound，关注 UB 搬运带宽利用率；具体阈值不设硬性指标（软目标）。

## 8. 约束与要求

### 8.1 计算约束

- **内部计算 fp32**：bf16/fp16 入口 Cast 到 fp32，全程 fp32 计算，末尾 Cast 回原 dtype（避免半精度中间溢出/精度损失）。
- **值域前置条件（由调用方保证，算子内不做运行时值域校验）**:
  - `accum ≥ 0` 且 `accum_new = accum + grad^2 ≥ 0`（幂运算 `a^{-lr_power}` 经 `exp(index·ln(a))` 实现，要求底数 > 0）。
  - `lr ≠ 0`（公式含 `/lr`）。
- **特殊值行为**（与 TF / canndev 原生一致，调用方规避）:
  - `accum_new = 0`（如 accum=0 且 grad=0）且 `lr_power > 0` → `accum_new^{-lr_power}` 产生 Inf/NaN；
  - `quadratic = 0` → 除法产生 Inf/NaN；
  - `lr = 0` → 除以 0 产生 Inf/NaN。
  - 软阈值边界：`|linear| ≤ l1` 时 `var = 0`（即使 `quadratic` 异常也短路为 0，与 Select 语义一致）。

### 8.2 资源约束(可选)

- **workspace**: 本 ascend910b registry-invoke UB-only kernel 无 user workspace（GM scratch）需求 → tiling `GetWorkspaceSizes(1)[0] = USER_WORKSPACE_SIZE = 0`（MED-A 修订）。原「系统 workspace 16 MB（`SYS_WORKSPACE = 16777216`）」系 mainline arch35/baseline tiling 假设，**不适用**本 UB-only 实现；系统保留 workspace（若有）由 runtime 自动追加，与 user workspace 请求是两个独立概念。
- **AI Core 数量**: 不写死核数，运行时 `GetBlockDim()` / `PlatformAscendC` 动态获取（ascend910b 典型 Cube 核 24）。
- **内存对齐**: GM↔UB 搬运 32 字节对齐；非对齐尾块用 `DataCopyPad`（参 `apply_proximal_adagrad` 的 `PAD_TAIL` 模板键）。
- **UB 容量**: ascend910b UB 192KB（多输入 4 张量 + 4 标量 + fp32 中间量 + DoubleBuffer，需在 1.3 做 UB 预算并切 chunk）。

### 8.3 确定性计算(可选)

- **默认支持**: 是。
- **累加顺序**: 不涉及跨元素/跨核归约——Elementwise 逐元素独立计算，天然确定性。
- **数值精度**: 无确定性带来的精度损失。
- **性能影响**: 无。
- **实现策略**: 逐元素映射，无跨核依赖。

### 8.4 特殊约束(可选)

- **OpType 复用**: 复用 `ApplyFtrl`，与 mainline 互斥构建（`ENABLE_EXPERIMENTAL`）。
- **bf16 scalar cast 限制**: bisheng 后端在 scalar 路径上不支持 bf16 类型转换（"not support bf16 type cast"）。bf16 路径上 `lr/l1/l2/lr_power` 标量与 tail padding 构造须经 LocalTensor 借道 + Vector Cast（承接 `apply_proximal_adagrad`；设计/开发阶段落实，DAG 真值源亦对 bf16 的 L1/L2/lr_power 走 `Duplicate` 而非 `CopyIn` 印证此差异）。
- **kernel 路线**: ascend910b 走**经典 AscendC intrinsic** 路线（非 arch35 atvoss DAG）；以 `experimental/optim/apply_proximal_adagrad` 为模板（registry-invoke 签名 + `ASCENDC_TPL_*` 模板键）。

### 8.5 可行性评估

| 维度 | 结论 |
|------|------|
| 范式契合度 | ✅ Elementwise，逐元素独立，天然适配 registry-invoke 模板（`apply_proximal_adagrad` 已验证同族可行） |
| 算子族成熟度 | ✅ 同族 `apply_proximal_adagrad` / `apply_proximal_gradient_descent` 已在 experimental 落地，结构/模板键可直接复用 |
| API 可用性 | ✅ 所需 vector 算子（Mul/Add/Sub/Div/Muls/Adds/Abs/Compare/Select/Cast/Duplicate）+ Power/Ln/Exp/Sign 在 asc-devkit 均有 API 文档；910b/fp32 平台支持与签名待 1.3 API 验证逐条确认 |
| 数值精度 | ✅ fp32 内算策略可达社区标准；幂/除法奇点由调用方规避（与 TF 原生一致） |
| 主要风险 | 见下 |

**风险点**:
1. **Power 实现路线**（中）：910b 经典 intrinsic 路径上 `Power` API 的 dtype/平台支持需在 1.3 验证；若不可用则用 `Exp(index·Ln(data))` 分解（canndev `_pow` 同款），需注意 `ln(data)` 对 `data≤0` 的奇点。
2. **bf16 scalar cast**（中）：bisheng 后端限制，需 LocalTensor 借道 + Vector Cast 规避（已有同族解法）。
3. **UB 预算**（低-中）：8 路输入 + fp32 中间量较多，需在 1.3 精细规划 chunk 与 buffer 复用，避免 UB 溢出。
4. **基线可运行性**（低，软目标）：内建 ApplyFtrl 经 GE 图模式下发的基线若不可跑，回退 TBE/DSL 或绝对 us/op + 标注无基线。
5. **三输出原地更新 ABI**（低）：proto 仅声明 1 输出，accum/linear 经 input ref 原地写回；需在 def/kernel 签名上正确落地（参 `apply_proximal_adagrad` 的 accum input-ref 写回模式）。
