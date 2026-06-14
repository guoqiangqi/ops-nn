# ApplyAdamD 需求文档

## 修订记录

| 版本 | 修订内容 | 修订时间 | 修订人(gitId) |
|-----|---------|---------|-------|
| v1.0 | 初始版本：基于现有 arch35 真值源 + CANN-Dev TBE/DSL 对标，完成 ascend910b SoC 扩展需求分析 | 2026-06-14 | zhaohujie |

## 1. 需求背景

- **需求来源**: SoC 扩展。`ops-nn/optim/apply_adam_d` 已是完整算子，但开源 `op_kernel/` 仅有 `arch35/apply_adam_d.cpp`、`op_host/apply_adam_d_def.cpp` 仅 `AddConfig("ascend950")`——目标芯片 **ascend910b** 的开源原生 AscendC kernel 缺失。本任务补 ascend910b 原生 kernel + tiling 的开源实现，落地 `experimental/optim/apply_adam_d/`。
- **基线对齐**:
  - [x] 框架 API（TensorFlow `ApplyAdam`，第三方框架兼容；本算子为其 "_d" 变体，额外输出更新后的 m、v）
  - [x] 用户给定公式（见 §4.1，已与下述真值源交叉核对一致）
  - [x] 现有 arch35 实现（语义与接口真值源）：`optim/apply_adam_d/op_host/apply_adam_d_def.cpp`、`apply_adam_d_infershape.cpp`、`op_graph/apply_adam_d_proto.h`、`op_kernel/arch35/`、`op_host/arch35/apply_adam_d_tiling.cpp`
  - [x] CANN-Dev TBE/DSL（算法/数值语义/边界真值源）：`/home/zhj-container/repo/CANN-Dev/ops/built-in/tbe/impl/apply_adam_d.py`、`dynamic/apply_adam_d.py`；算子原型 `op_proto/{nn_training_ops.cc, inc/nn_training_ops.h}`

### 范围与约束（重要）

- **仅补 ascend910b 开源原生 AscendC kernel/tiling**，落地 `experimental/`。
- 现有 `optim/apply_adam_d` 的 arch35 实现为语义/接口真值源；CANN-Dev TBE/DSL + 已部署 builtin 仅作算法/接口对标与性能基线，**不并入 experimental 构建、不注册其 OpType**。
- 算子原型标注 `DEPRECATED. Please use ApplyAdam instead`——本任务仅做 SoC 扩展（补端侧 kernel），不改变其已废弃定位，沿用既有 IR。

### 模型结构分析（可选）

不涉及融合算子。本算子为 Adam 优化器单步更新的独立 Elementwise 算子。

## 2. 运行环境

- **服务器型号**: Atlas A2 训练系列产品/Atlas A2 推理系列产品（ascend910b 系列）
- **芯片号**: Ascend910B（实测环境 Ascend 910B3，运行时 NpuArch = dav-2201）
- **编译宏架构**: DAV_2201（目录简写 arch22）
- **CANN 版本**: cann-9.0.0（运行时依赖基线 9.0）

> 真值源现状：开源仓仅 `AddConfig("ascend950")` + `arch35/` kernel。本任务新增 ascend910b（arch22）原生实现，与 arch35 路径代际隔离、互不影响。

## 3. 调用方式

| 调用方式 | 是否支持 | 说明 |
|---------|---------|------|
| ACLNN 调用 | ❌ | **本算子无 aclnn L2 接口**（CANN-Dev 无 `aclnn_apply_adam_d.h`），为 TF/GE 风格图模式算子 |
| torch_npu 单算子 | ❌ | 不在本任务范围 |
| torch.compile 入图 | ❌ | 不在本任务范围 |
| GE 图模式-静态 shape | ✅ | 通过算子 IR（`REG_OP(ApplyAdamD)`）构图调用 |
| GE 图模式-动态 shape | ✅ | `DynamicShapeSupportFlag(true)` + `DynamicRankSupportFlag(true)` |

> experimental CMakeLists 使用 `ACLNNTYPE aclnn_exclude`（与相邻 `experimental/optim/apply_adadelta`、`apply_adamax` 一致；现有 `optim/apply_adam_d` 亦如此，并带 `DISABLE_IN_OPP TRUE`）。

## 4. 算子规格

### 4.1 基本信息

- **算子名称**: ApplyAdamD（OpType=ApplyAdamD，snake_case 目录名 apply_adam_d，核函数入口 `apply_adam_d`）
- **算子类别**: optim（优化器），范式 Elementwise（同形张量 + 标量参数，逐元素独立计算）
- **功能说明**: 根据 Adam 算法对参数张量 `var` 做单步更新。"_d" 变体与 `ApplyAdam` 计算逻辑相同，但**除原地更新 `var` 外，额外输出更新后的 `m`、`v`**。
- **数学公式**:

  $$
  lr' = lr \times \frac{\sqrt{1 - beta2\_power}}{1 - beta1\_power}
  $$

  $$
  m_{new} = m + (1 - beta1) \times (grad - m) \quad\equiv\quad beta1 \times m + (1 - beta1) \times grad
  $$

  $$
  v_{new} = v + (1 - beta2) \times (grad \times grad - v) \quad\equiv\quad beta2 \times v + (1 - beta2) \times grad \times grad
  $$

  - 若 `use_nesterov = False`：

    $$
    var_{new} = var - lr' \times \frac{m_{new}}{\epsilon + \sqrt{v_{new}}}
    $$

  - 若 `use_nesterov = True`：

    $$
    var_{new} = var - lr' \times \frac{m_{new} \times beta1 + (1 - beta1) \times grad}{\epsilon + \sqrt{v_{new}}}
    $$

- **仓规划**: `experimental/optim/apply_adam_d/`（ascend910b 原生开源实现）。

#### 公式核对与取舍说明

| 来源 | 结论 |
|------|------|
| 用户给定公式 | 与 arch35 kernel（`apply_adam_d_dag.h`：`CalcMt`/`CalcVt`/`CalcVarT`/`CalcVarTNesterov`）、proto 注释、README、TBE compute **完全一致** |
| `m`/`v` 两种写法 | `m + (1-beta1)(grad-m)` 与 `beta1·m + (1-beta1)·grad` 代数等价（golden.py 用后者，kernel 用前者），无语义差异 |
| 分母中的 `v` | 两分支（含 nesterov）分母均使用**更新后**的 `v_new`（arch35 `CalcVarTNesterov` 用 `regVt`=更新后 v）。⚠️ 现有 `optim/apply_adam_d/tests/assets/golden.py` 第 69 行 nesterov 分支误用未定义变量 `v_hat`（应为 `v_new`，会触发 NameError），**在 1.4 测试设计阶段须修正 golden 为 `np.sqrt(v_new)`** |
| TBE 静态 docstring "only support float16, float32" | 与 dynamic TBE（`support_bfp16=True`，注释 "only support bfloat16, float16, float32"）、arch35 def、ascend910b builtin binary_config 冲突；**以支持 {BF16, FLOAT16, FLOAT} 为准** |

### 4.2 输入输出规格

#### 输入（10 个，顺序固定）

| 序号 | 参数名 | 类别 | shape | dtype | format | 说明 |
|-----|--------|------|-------|-------|--------|------|
| 0 | var | 张量（可变/ref） | 任意 rank，与 m/v/grad 同 shape | BF16 / FLOAT16 / FLOAT | ND | 待更新参数，应来自 Variable |
| 1 | m | 张量（可变/ref） | 同 var | 同 var | ND | 一阶矩估计 |
| 2 | v | 张量（可变/ref） | 同 var | 同 var | ND | 二阶矩估计 |
| 3 | beta1_power | 标量 | `[1]` 或标量（GetShapeSize()==1） | 同 var | ND | beta1 的幂次 |
| 4 | beta2_power | 标量 | `[1]` 或标量 | 同 var | ND | beta2 的幂次 |
| 5 | lr | 标量 | `[1]` 或标量 | 同 var | ND | 学习率 learning_rate |
| 6 | beta1 | 标量 | `[1]` 或标量 | 同 var | ND | 一阶矩衰减率 |
| 7 | beta2 | 标量 | `[1]` 或标量 | 同 var | ND | 二阶矩衰减率 |
| 8 | epsilon | 标量 | `[1]` 或标量 | 同 var | ND | 数值稳定小常数 |
| 9 | grad | 张量 | 同 var | 同 var | ND | 梯度 |

#### 输出（3 个，原地/ref 更新）

| 序号 | 参数名 | shape | dtype | format | 说明 |
|-----|--------|-------|-------|--------|------|
| 0 | var | = 输入 var | 同 var | ND | 更新后参数（原地） |
| 1 | m | = 输入 m | 同 var | ND | 更新后一阶矩（原地） |
| 2 | v | = 输入 v | 同 var | ND | 更新后二阶矩（原地） |

#### 属性（2 个）

| 序号 | 属性名 | 类型 | 默认值 | 说明 |
|-----|--------|------|--------|------|
| 0 | use_locking | bool | false | 是否加锁保护更新（语义保留，端侧实现不影响数值结果） |
| 1 | use_nesterov | bool | false | 是否使用 Nesterov 加速；决定 var 更新分支 |

#### shape / dtype / 原地语义约束

- **同形约束**: var、m、v、grad 必须 shape 完全相同（infershape：output var/m/v = input var/m/v shape）。
- **标量约束**: beta1_power、beta2_power、lr、beta1、beta2、epsilon 必须为标量（`IsScalar()` 或 `GetShapeSize()==1`），否则 tiling 校验失败。
- **同 dtype 约束**: 10 个输入与 3 个输出 dtype 必须与 var 一致（tiling `CheckDtype` 强制；不一致返回 GRAPH_FAILED）。
- **原地/ref 语义**: var/m/v 为 ref 输入输出（TF ApplyOp 语义），输出张量与对应输入张量同地址原地更新。

### 4.3 数据类型支持

dtype 三档（CP1 待用户定稿；对齐现有 arch35 TilingKey 三档与 useNesterov 分支）：

- [x] BFLOAT16（BF16）
- [x] FLOAT16（FP16）
- [x] FLOAT（FP32）
- [ ] int8（不支持）

**dtype × useNesterov 支持矩阵（6 组）**：

| dtype | useNesterov=False | useNesterov=True | arch35 TilingKey 参考 |
|-------|:----------------:|:----------------:|----------------------|
| FLOAT16 | ✅ | ✅ | 101 |
| BFLOAT16 | ✅ | ✅ | 102 |
| FLOAT | ✅ | ✅ | 103 |

> arch35 TilingKey：FLOAT16→101 / BF16→102 / FLOAT→103，每档再按 `useNesterov` 运行时分支。ascend910b（arch22）端侧 TilingKey 方案在 1.3 方案设计阶段确定，dtype 三档语义须与上表一致。

**计算精度（内部）**: 三种 dtype 计算时均**内部升精度到 FP32**（arch35 `ApplyAdamDDagFusion<T, U=float>`：输入 `Cast<U,T,CAST_MODE_NONE>` 升精度、输出 `Cast<T,U,CAST_MODE_RINT>` 降回；BF16/FP16 标量也 `ToFloat` 升精度）。golden.py 同样对 BF16/FP16 先 `astype(float32)` 计算后转回，二者一致。ascend910b 实现须沿用 FP32 内部计算以保证精度。

### 4.4 精度要求

数据类型均为浮点、无量化，采用**浮点计算类社区标准**（降低开发门槛，默认；商用标准为可选项）。判定方法：单标杆比对（MERE/MARE Threshold），CPU/numpy golden 为标杆，golden 对 BF16/FP16 走 FP32 计算后转回。

| 数据类型 | Threshold（MERE 上限） | MARE 上限（10×Threshold） |
|---------|----------------------|--------------------------|
| FLOAT16 | 2⁻¹⁰ ≈ 0.000977 | ≈ 0.00977 |
| BFLOAT16 | 2⁻⁷ ≈ 0.00781 | ≈ 0.0781 |
| FLOAT32 | 2⁻¹³ ≈ 0.000122 | ≈ 0.00122 |

判定：`MERE < Threshold` 且 `MARE < 10 × Threshold` 同时成立为通过。

## 5. ACLNN API 接口定义

**本算子无 aclnn L2 接口。** ApplyAdamD 为 TF/GE 风格图模式算子，CANN-Dev 中不存在 `aclnn_apply_adam_d.h`/`aclnnApplyAdamD` 函数原型，仅通过图模式（GE / IR `REG_OP`）下发调用。详见 §6 与 `docs/aclnnApplyAdamD.md`（该文档明确说明无 aclnn 接口、仅图模式调用，不臆造两段式函数原型）。

- 接口形态：`ACLNNTYPE aclnn_exclude`，不生成 aclnn 公共头。
- 调用入口：图模式构图（`OpType=ApplyAdamD`，10 输入 / 3 输出 / 2 属性）。

## 6. 图模式 IR 定义

- **IR 算子名称**: `ApplyAdamD`（`REG_OP(ApplyAdamD)`）
- **输入输出规格**:
  - 10 输入：`var, m, v, beta1_power, beta2_power, lr, beta1, beta2, epsilon, grad`（proto 中均 `TensorType::NumberType()`；端侧 def 收敛为 {BF16, FLOAT16, FLOAT}，ND）
  - 3 输出：`var, m, v`（`TensorType::NumberType()`，ND，原地/ref）
- **属性定义**: `use_locking`（Bool, 默认 false）、`use_nesterov`（Bool, 默认 false）
- **动态 shape 支持**: 是（`DynamicCompileStaticFlag(true)` + `DynamicShapeSupportFlag(true)` + `DynamicRankSupportFlag(true)`）
- **InferShape**: output var/m/v 各自拷贝对应输入 var/m/v 的 shape（`InferShape4ApplyAdamD`）
- **第三方框架兼容**: TensorFlow `ApplyAdam`

## 7. 性能要求

> 软目标，非门禁；未达标说明原因不阻断，仅上报。

- **延迟（端到端 kernel 耗时）**: 力争 ascend910b 端到端 kernel 耗时 ≤ 基线的 **0.6 倍**。
- **性能基线**:
  - 主基线：ascend910b 已部署 builtin `ApplyAdamD`（图模式 / GE 下发；binary_config 存在于 `CANN-Dev/.../binary_config/ascend910b/ApplyAdamD/`）。
  - 回退基线：CANN-Dev TBE（`tbe/impl/apply_adam_d.py` / `dynamic/apply_adam_d.py`）。
- **测量方法**: `msprof op`（`--warm-up>=10 --launch-count>=5`）或 ATK `performance_device` 取 Avg Time(us)；≥8 组代表性 `(shape, dtype)` 组合；逐例上报 `custom_avg / baseline_avg`（目标 ≤ 0.6）。
- **利用率/带宽**: 本算子为带宽受限的 Elementwise，无硬性利用率/带宽门禁；以端到端耗时为准。

## 8. 约束与要求

### 8.1 计算约束

- 内部统一升精度到 FP32 计算（避免 BF16/FP16 在 `sqrt`、除法、累加上的精度损失），结果按 RINT 降回原 dtype。
- `epsilon + sqrt(v_new)` 作分母：要求 `v_new >= 0`（Adam 语义下 v 为平方累计，正常为非负；epsilon 提供数值稳定）。
- `1 - beta1_power` 作分母：依赖外部传入合法（非 0），算子不额外做零分母兜底（与 TBE/arch35 一致）。

### 8.2 资源约束（可选）

- **workspace**: 仅系统预留（arch35 tiling `SYS_WORKSPACE`，无额外算子 workspace 需求）。
- **AI Core 数量**: 不写死核数，运行时由 tiling 按 `GetCoreNumAiv()` 动态获取 blockNum（参考 arch35 `ElewiseBaseTiling`）。
- **对齐**: 遵循 32 字节对齐；非对齐尾块用 mask/Pad 处理（Elementwise 通用）。

### 8.3 确定性计算（可选）

- **默认支持**: 是（纯 Elementwise，无跨元素 Reduce / 无原子累加；相同输入必产生相同输出）。
- **累加顺序**: 不涉及跨核/跨元素归约，无累加顺序问题。
- **数值精度 / 性能影响**: 无确定性带来的额外开销。

### 8.4 特殊约束（可选）

- `use_locking` 属性在端侧 AscendC 实现中不改变数值结果（仅图层语义），保留接口位。
- 算子已被原型标注 deprecated（建议用 `ApplyAdam`）；本任务仅补 ascend910b 端侧实现，不扩展功能、不改 IR。

## 9. 可行性评估

| 维度 | 评估 | 结论 |
|------|------|------|
| 算法可行性 | 纯 Elementwise，公式已由 arch35 kernel + TBE + golden 三方验证一致 | ✅ 可行 |
| dtype 可行性 | {BF16, FLOAT16, FLOAT} 内部 FP32 计算；ascend910b（dav-2201）原生支持 FP32 矢量运算与 Cast | ✅ 可行 |
| 接口可行性 | 复用现有 def/infershape/proto（OpType/输入输出/属性已定）；仅新增 arch22 kernel+tiling+AddConfig("ascend910b") | ✅ 可行 |
| 工程可行性 | 相邻 `experimental/optim/apply_adadelta`、`apply_adamax` 同范式、同 `aclnn_exclude` 模式可直接对照 | ✅ 可行 |
| 难度评估 | Level 2（多输入 Elementwise，含标量参数 + 双分支 useNesterov + 三 dtype） | 预计 2-3 天 |
| 主要风险 | (1) golden.py nesterov 分支 `v_hat` 笔误需在测试设计修正；(2) BF16 社区标准阈值较宽，FP32 内部计算须保证；(3) 性能软目标依赖基线可在本机跑通 | 见 §4.1 / §4.4 / §7 |

## 10. 需求确认要点（CP1）

> 以下要点建议在进入 1.2.5 spec 生成前与用户确认：

1. **dtype 三档是否定稿**：{BF16, FLOAT16, FLOAT}（对齐 arch35 + 动态 builtin + ascend910b binary_config）。
2. **golden 修正**：确认 nesterov 分支分母用更新后的 `v_new`（修正现有 golden.py `v_hat` 笔误）。
3. **精度标准**：采用浮点计算类社区标准（默认），如需商用标准请明示。
