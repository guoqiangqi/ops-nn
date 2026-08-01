# ApplyFtrl 需求文档

## 修订记录

| 版本 | 修订内容 | 修订时间 | 修订人(gitId) |
|-----|---------|---------|-------|
| v1.0 | 初始版本（RegBase 重写需求分析） | 2026-07-28 | huang-qiang |

## 1. 需求背景

- **需求来源**: 性能优化 + 硬件新特性支持。`apply_ftrl` 目录下现有的 arch35 实现（`op_kernel/arch35/apply_ftrl.cpp` + `apply_ftrl_dag.h`，基于 atvoss DAG + `ElementwiseSch` 高层抽象框架）视为"原始 A5"参考基线。本次需求为在 Ascend 950 / A5（arch35 / DAV_3510）平台上，用 **RegBase（DAV_3510 SIMD 寄存器级）编程模型重写 kernel** 以提升性能，**功能必须与该 DAG 基线严格一致**。
- **基线对齐**:
  - [x] 框架 API（TensorFlow `ApplyFtrl`，Ftrl-proximal 方案；proto 声明 `Compatible with the TensorFlow operator ApplyFtrl`）
  - [ ] 论文公式
  - [x] 用户给定公式（以现有 README.md 计算公式 + `apply_ftrl_dag.h` 计算图为准，二者一致）
- **开发模式**: **RegBase 重写 + 原地开发**。所有工作流产物落在算子目录 `/workspace/huangqiang/hq_claude/ops-nn_fusedsgd/optim/apply_ftrl/docs/` 下，不在别处新建 `operators/` 目录。

### 算子扩展场景

**适用场景**: 基于已有 arch35 DAG 实现的编程范式重写（性能优化型扩展，非功能扩展）。

| 项目 | 说明 |
|-----|------|
| 源算子信息 | 算子名 `apply_ftrl`；参考基线代码 `op_kernel/arch35/apply_ftrl.cpp`（模板 kernel 入口，经 `ElementwiseSch` 调度）+ `op_kernel/arch35/apply_ftrl_dag.h`（atvoss DAG 计算图）；当前支持 dtype BFLOAT16 / FLOAT16 / FLOAT，格式 ND |
| 扩展内容 | 用 RegBase 寄存器级编程模型重写 kernel 计算与调度，替换 atvoss DAG + `ElementwiseSch` 高层抽象；host 侧 tiling 的 shape/dtype 校验与元素级多核切分逻辑可复用或微调 |
| 扩展原因 | DAV_3510 SIMD-Regbase 支持寄存器内计算（减少 UB 访问带宽）、OOO 指令双发（Vector 性能提升）、非 32B 对齐数据处理；现基线依赖高层 DAG 抽象，未充分利用 RegBase 硬件能力，存在性能提升空间 |

## 2. 运行环境

- **服务器型号**: Atlas A5 训练/推理系列产品（本次聚焦）
- **芯片号**: **Ascend950PR / Ascend950DT**（当前开发环境实测为 Ascend950PR，见环境检查）
- **编译宏架构**: **DAV_3510**（arch35，SIMD-Regbase 编程模型）
- **CANN 版本**: 9.0.0-beta.2（运行时基线 9.0）
- **环境检查结论**: NPU 0 = Ascend950PR，`get_npu_arch.py` 返回 `dav-3510`，与目标平台一致；设备空闲、CANN 环境完整，满足 RegBase 算子开发与真实 NPU 验证条件。

> **说明**: 现有 `op_host/apply_ftrl_def.cpp` 仅声明 `AICore().AddConfig("ascend950", ...)` 单一 AICore 配置，`PrecisionReduceFlag(false)`，`DynamicShapeSupportFlag(true)` / `DynamicRankSupportFlag(true)`。README.md/proto.h 中声明的 A2/A3 等产品支持为算子历史声明，**本次 RegBase 重写聚焦 Ascend 950 / arch35，不改变对其他架构的既有实现与支持声明**。

## 3. 调用方式

| 调用方式 | 是否支持 | 说明 |
|---------|---------|------|
| ACLNN 调用 | [x] | 默认支持（aclnnApplyFtrl 两段式接口，原地更新 var/accum/linear） |
| GE IR 构图 | [x] | 默认支持（IR 算子 `ApplyFtrl`，`op_graph/apply_ftrl_proto.h`，`test_geir_apply_ftrl` 示例） |
| torch_npu 单算子 | [ ] | 本次不涉及 |
| torch.compile 入图 | [ ] | 本次不涉及 |
| GE 图模式-静态 shape | [x] | `DynamicCompileStaticFlag(true)` |
| GE 图模式-动态 shape | [x] | `DynamicShapeSupportFlag(true)` / `DynamicRankSupportFlag(true)` |

## 4. 算子规格

### 4.1 基本信息

- **算子名称**: `apply_ftrl`（IR 名 `ApplyFtrl`）
- **算子功能**: 根据 Ftrl-proximal（Follow The Regularized Leader）方案原地更新优化器变量 `var`，同时原地更新累积项 `accum` 与校正项 `linear`。属于典型的 elementwise（逐元素）优化器算子。
- **仓规划**: `ops-nn_fusedsgd/optim/apply_ftrl`（原地开发）

- **数学公式**（FTRL-proximal 完整更新公式，与 README.md / `apply_ftrl_dag.h` / proto.h 严格一致）：

  记 `T = float`（中间计算统一提升到 FP32），`U` 为输入/输出原 dtype（BFLOAT16 / FLOAT16 / FLOAT）。所有张量输入先 Cast 到 FP32 计算，末端再 Cast 回 `U`。

  **步骤 1 — 累积项更新**：

  $$
  accum\_new = accum + grad \times grad
  $$

  **步骤 2 — 校正项 linear 更新**：

  $$
  linear = linear + grad - \frac{accum\_new^{-lr\_power} - accum^{-lr\_power}}{lr} \times var
  $$

  **步骤 3 — 二次项 quadratic 计算**：

  $$
  quadratic = \frac{accum\_new^{-lr\_power}}{lr} + 2 \times l2
  $$

  **步骤 4 — var 分支更新**（`|linear| > l1` 分支 与 否则分支）：

  - 若 $|linear| > l1$：

    $$
    var = \frac{sign(linear) \times l1 - linear}{quadratic}
    $$

  - 否则：

    $$
    var = 0.0
    $$

  **步骤 5 — accum 原地回写**：

  $$
  accum = accum\_new
  $$

  **变量说明**：
  - `var`：待更新参数张量（优化器变量）
  - `accum`：梯度平方累积项
  - `linear`：FTRL 校正项（线性项）
  - `grad`：当前梯度
  - `lr`：学习率（标量）
  - `l1`：L1 正则化系数（标量）
  - `l2`：L2 正则化系数（标量）
  - `lr_power`：学习率幂次（标量，公式中以 `-lr_power` 作为幂指数）
  - `sign(x)`：符号函数，`x>0` 为 +1，`x<0` 为 -1，`x=0` 为 0
  - `accum^(-lr_power)`：幂运算，基线用 `Vec::Power`，幂指数 = `lr_power × (-1)`

### 4.2 输入输出规格

#### 输入（8 个）

**4 个张量输入**（同形、同 dtype、ND）：

| 参数 | shape | dtype | 说明 |
|-----|-------|-------|------|
| var | 任意 ND shape | BFLOAT16 / FLOAT16 / FLOAT | 待更新参数张量，来自 Variable |
| accum | 与 var 相同 | 与 var 相同 | 梯度累积值，来自 Variable |
| linear | 与 var 相同 | 与 var 相同 | FTRL 校正项，来自 Variable |
| grad | 与 var 相同 | 与 var 相同 | 梯度张量 |

**4 个标量输入**（0D 或 shape size 为 1，dtype 与 var 一致，ND）：

| 参数 | shape | dtype | 说明 |
|-----|-------|-------|------|
| lr | 0D 或 size 1 | 与 var 相同 | 学习率（缩放因子） |
| l1 | 0D 或 size 1 | 与 var 相同 | L1 正则化系数 |
| l2 | 0D 或 size 1 | 与 var 相同 | L2 正则化系数 |
| lr_power | 0D 或 size 1 | 与 var 相同 | 缩放因子幂次 |

#### 输出（1 个显式输出 + 2 个原地更新输入）

| 参数 | 类型 | shape | dtype | 说明 |
|-----|------|-------|-------|------|
| var | 输出（原地） | 与输入 var 相同 | 与输入 var 相同 | 更新后的参数张量（DAG `Out0` / IR `.OUTPUT(var)`） |
| accum | in-place 输出 | 与输入 accum 相同 | 与输入 accum 相同 | 原地回写 `accum = accum_new`（DAG `Out1`，update input1） |
| linear | in-place 输出 | 与输入 linear 相同 | 与输入 linear 相同 | 原地回写更新后的 linear（DAG `Out2`，update input2） |

> **原地更新语义**: 参考基线 kernel 入口 `Init` 传入三路原地回写（var_out / accum / linear）。IR proto 仅声明 `.OUTPUT(var)` 一个输出，`accum` / `linear` 通过 in-place 方式回写到对应输入内存（`OpCopyOutAccum` → `Placeholder::Out1`，`OpCopyOutLinear` → `Placeholder::Out2`）。RegBase 重写必须保持这一三路原地更新语义。

#### 属性

| 属性 | 类型 | 默认值 | 说明 |
|-----|------|-------|------|
| use_locking | Bool | false | 是否使用锁机制保护更新操作。**仅支持 False**（proto: `Only support "False"`）。为 True 时行为未定义 |

### 4.3 数据类型支持

- [x] fp16（FLOAT16）
- [x] fp32（FLOAT）
- [x] bfloat16（BFLOAT16）
- [ ] int8

**dtype 约束**：8 个输入 dtype 必须与 var 一致；输出 var dtype = 输入 var dtype（infershape `InferDataTypeForApplyFtrl`：output dtype = input var dtype）。中间计算统一提升到 FP32（DAG 中 `T=float`），末端 Cast 回原 dtype。

### 4.4 精度要求

依据 `ops-precision-standard`（浮点计算类算子，输入输出均为浮点），采用 MERE/MARE Threshold 单标杆比对：

| 数据类型 | Threshold（MERE 上限） | MARE 上限（10×Threshold） |
|---------|---------------------|--------------------------|
| FLOAT16 | 2^-10 ≈ 0.000977 | ≈ 0.00977 |
| BFLOAT16 | 2^-7 ≈ 0.00781 | ≈ 0.0781 |
| FLOAT32 | 2^-13 ≈ 0.000122 | ≈ 0.00122 |

**判定条件**：MERE < Threshold 且 MARE < 10×Threshold（两条件同时满足）。

**标杆构造**：以 FP32 CPU Golden 实现 FTRL-proximal 完整公式（含 `|linear|>l1` 分支与 `var=0` 分支）作为参考；RegBase 重写结果需与该标杆按上表精度达标。

## 5. ACLNN API 接口定义

> 说明：以下为 aclnnApplyFtrl 两段式接口的预期定义，供后续设计/开发阶段确认。详细接口文档见 `docs/aclnnApplyFtrl.md`。

### 5.1 接口声明

```cpp
// GetWorkspaceSize（第一段：入参校验 + 计算 workspace 大小）
aclnnStatus aclnnApplyFtrlGetWorkspaceSize(
    aclTensor        *varRef,      // var，输入/输出（原地）
    aclTensor        *accumRef,    // accum，输入/输出（原地）
    aclTensor        *linearRef,   // linear，输入/输出（原地）
    const aclTensor  *grad,
    const aclTensor  *lr,
    const aclTensor  *l1,
    const aclTensor  *l2,
    const aclTensor  *lrPower,
    bool              useLocking,  // 仅支持 false
    uint64_t         *workspaceSize,
    aclOpExecutor    **executor);

// 执行接口（第二段）
aclnnStatus aclnnApplyFtrl(
    void           *workspace,
    uint64_t        workspaceSize,
    aclOpExecutor  *executor,
    aclrtStream     stream);
```

> **接口形态说明**: `apply_ftrl` 为原地优化器算子，`var` / `accum` / `linear` 三者同时作为输入并被原地更新（in-place）。最终 aclnn 接口的参数命名与原地/非原地形态以设计阶段与 CANN 接口生成规范为准，本文档记录其语义要求。

### 5.2 参数说明

| 参数名 | 类型 | 说明 |
|-------|------|------|
| varRef | aclTensor* | 待更新参数张量（输入/输出，原地），对应公式 var |
| accumRef | aclTensor* | 梯度累积值（输入/输出，原地），对应公式 accum，回写 accum_new |
| linearRef | aclTensor* | FTRL 校正项（输入/输出，原地），对应公式 linear |
| grad | const aclTensor* | 梯度张量，对应公式 grad |
| lr | const aclTensor* | 学习率标量（0D 或 size 1），对应公式 lr |
| l1 | const aclTensor* | L1 正则化系数标量，对应公式 l1 |
| l2 | const aclTensor* | L2 正则化系数标量，对应公式 l2 |
| lrPower | const aclTensor* | 学习率幂次标量，对应公式 lr_power |
| useLocking | bool | 是否加锁，仅支持 false |
| workspaceSize | uint64_t* | 返回 Device 侧 workspace 大小 |
| executor | aclOpExecutor** | 返回算子执行器 |

### 5.3 约束与限制

- **类型推导规则**: 8 个输入 dtype 必须全部与 var 一致（无隐式类型提升/推导）；输出 var dtype = 输入 var dtype。
- **shape 约束**: 4 个张量（var/accum/linear/grad）shape 必须完全一致；4 个标量（lr/l1/l2/lr_power）必须为 0D 或 shape size 为 1。
- **广播规则**: 张量间**不做广播**（要求同 shape）；标量参与逐元素运算时按标量语义广播到张量（基线通过 `Duplicate` / `Muls` / `Adds` 等标量算子实现，非 tensor-tensor broadcast）。
- **边界情况处理**:
  - `use_locking=True`：行为未定义，仅支持 False。
  - `lr=0`：公式中出现除以 lr，`lr=0` 会产生 Inf/NaN，属退化输入（需在测试中作为边界记录，行为与基线一致）。
  - `accum=0` 且 `lr_power≠0`：`accum^(-lr_power)` 中底数为 0、指数为负会产生 Inf，属退化输入（与基线一致，见约束 8.1）。
  - 空 tensor / 0 元素：行为与基线一致（elementwise 算子对空 tensor 无计算）。
  - `|linear| == l1`（相等边界）：走 `else` 分支（`var=0`），因基线判定为严格大于 `>`。

## 6. 图模式 IR 定义

- **IR 算子名称**: `ApplyFtrl`（`op_graph/apply_ftrl_proto.h`，`REG_OP(ApplyFtrl)`）
- **输入输出规格**:
  - 输入：var / accum / linear / grad / lr / l1 / l2 / lr_power，均 `TensorType::NumberType()`
  - 输出：var，`TensorType::NumberType()`（`InferShape`：output var shape = input var shape；`InferDataType`：output var dtype = input var dtype）
- **属性定义**: `use_locking`（Bool，默认 false，仅支持 False）
- **动态 shape 支持**: 是（`DynamicShapeSupportFlag(true)` / `DynamicRankSupportFlag(true)` / `DynamicCompileStaticFlag(true)`）

## 7. 性能要求

- **优化目标**: RegBase 重写相对 DAG 基线**性能提升**（本算子为带宽敏感的 elementwise 优化器算子，重点在搬运效率与流水）。
- **性能基线**: 现有 arch35 DAG + `ElementwiseSch` 实现（同平台、同 shape、同 dtype）。RegBase 重写在功能一致前提下，端到端耗时应不劣于基线，目标为优于基线。
- **利用率 / 带宽 / 延迟**: 本阶段未给出硬性数值指标；性能验收以"相对 DAG 基线加速比 ≥ 1"为最低门槛，具体量化指标待设计/性能验收阶段结合 profiling 明确。

> **RegBase 重写性能提升点分析（可行性评估，供后续设计阶段参考）**：
>
> 1. **寄存器内计算减少 UB 访存**：FTRL 计算链较长（GradSquare → AccumNew → Power → linear 更新 → sign → 分支 select），DAG 基线每个中间节点需经 UB 中转；RegBase 可在向量寄存器内完成连续算子链，减少 UB 读写带宽压力。
> 2. **OOO 指令双发**：DAV_3510 SIMD-Regbase 支持乱序双发，长计算链可提升 Vector 单元吞吐（Vector 算力 47T/54T @950PR，约为 910B2 22T 的 2×+）。
> 3. **非 32B 对齐处理**：RegBase 支持 LB 非 32B 对齐数据，尾块处理更灵活，减少对齐 padding 开销。
> 4. **Power 高开销算子优化**：`accum^(-lr_power)` 与 `accum_new^(-lr_power)` 是本算子最重的两处运算；RegBase 下可显式编排 Power 计算与前后搬运的流水掩盖。
> 5. **host tiling 可复用**：现有 `ElewiseBaseTiling` 元素级多核切分与 shape/dtype 校验逻辑与编程范式解耦，RegBase 重写主要改动集中在 kernel 侧，host 侧改动小、风险可控。
>
> **可行性结论**：目标平台设备就位、CANN 环境完整；算子为纯 elementwise 结构、无跨核依赖，RegBase 重写切分逻辑成熟；功能对齐点明确（见第 9 节）。RegBase 重写在功能一致前提下具备可行性与性能提升空间。

## 8. 约束与要求

### 8.1 计算约束

- 中间计算统一提升到 FP32（`T=float`），末端 Cast 回原 dtype，保证低精度 dtype（BF16/FP16）下的数值稳定性（与基线一致）。
- `accum^(-lr_power)` 幂运算：底数为累积项（非负），指数为 `-lr_power`；当 `accum=0` 且指数为负时结果为 Inf，属退化输入，行为与基线一致，不做特殊拦截。
- `quadratic` 作为除数：由 `accum_new^(-lr_power)/lr + 2*l2` 组成，理论非负；`lr=0` 或 `quadratic=0` 属退化输入，行为与基线一致。
- **溢出行为与基线一致**：不新增溢出保护逻辑，退化输入产生的 Inf/NaN 传播行为需与 DAG 基线逐位对齐（在功能一致约束下验证）。

### 8.2 资源约束

- **workspace**: 固定 16MB 系统 workspace（基线 `SYS_WORKSPACE = 16777216`）。RegBase 重写沿用或按需调整，不超过基线规模。
- **多核切分**: 复用 `ElewiseBaseTiling` 元素级多核切分，BlockDim = `elewiseTiling.blockNum`（运行时按平台核数确定，禁止硬编码）。
- **对齐要求**: RegBase 支持非 32B 对齐处理；尾块处理需覆盖非对齐场景。
- **UB 容量**: 运行时以 `GetCoreMemSize(UB, ...)` 为准（950PR 典型 248KB），禁止硬编码。

### 8.3 确定性计算

**适用场景**: 本算子为纯 elementwise 逐元素计算，**不含 Reduce / 矩阵运算**，无跨元素累加顺序依赖。

- **默认支持**: 是（elementwise 算子天然确定性，相同输入产生相同输出）。
- **累加顺序**: 不涉及（无 Reduce）。
- **数值精度**: 无确定性/非确定性差异。
- **性能影响**: 无（确定性不引入额外开销）。
- **实现策略**: 各元素独立计算，多核切分不改变单元素计算结果。

### 8.4 特殊约束（功能一致性 — 本次核心约束）

- **⚠️ 功能与现有 arch35 DAG 基线一致（强制）**：RegBase 重写的计算结果必须与 `op_kernel/arch35/apply_ftrl_dag.h`（`ApplyFtrlDag`）表达的 DAG 计算图在相同精度标准下一致。功能一致是本次重写的第一约束，不得为性能而改变数学语义。
- **sign 实现对齐**：基线 `sign(linear)` 通过两次 Compare（GT 0 / LT 0）+ Select 相减实现（`x=0` 时 sign=0）。RegBase 实现需保持 `x=0 → sign=0` 语义。
- **分支实现对齐**：`|linear|>l1` 分支通过 Abs + Compare(GT) + Select 选择 `(sign·l1 − linear)/quadratic` 或 `0`。相等边界（`|linear|==l1`）走 else 分支（严格 `>`）。

### 8.5 待对齐的基线行为（RegBase 重写必须逐一对齐记录）

> 以下为基线在不同 dtype 下的标量/分支处理差异，RegBase 重写须显式对齐或在功能等价前提下重新实现，并在设计/开发阶段逐项核对：

| # | 基线行为 | bf16 分支 | fp16 / fp32 分支 | RegBase 重写要求 |
|---|---------|----------|------------------|-----------------|
| 1 | lr 标量搬入 | `Vec::Duplicate`（`OpCopyInLr`，所有 dtype 统一 Duplicate） | 同左 | 保持标量广播语义 |
| 2 | l1 标量搬入 | `Vec::Duplicate`（`OpCopyInL1`） | `Vec::CopyIn` | 结果等价即可，需覆盖两条分支 |
| 3 | l2 标量搬入 | `Vec::Duplicate`（`OpCopyInL2`） | `Vec::CopyIn` | 同上 |
| 4 | lr_power 标量搬入 | `Vec::Duplicate`（`OpCopyInLrPower`） | `Vec::CopyIn` | 同上 |
| 5 | sign×l1 | `Vec::Mul`（tensor×tensor，`OpSignMulL1`） | `Vec::Muls`（tensor×scalar） | 结果等价 |
| 6 | quadratic 的 +2*l2 | `Vec::Add`（tensor+tensor，`OpAdd2L2`） | `Vec::Adds`（tensor+scalar） | 结果等价 |
| 7 | 幂指数计算 | `Vec::Muls(lr_power, -1)` → `Vec::Power`（统一） | 同左 | 保持 `accum^(-lr_power)` 语义 |
| 8 | 中间精度 | 统一 Cast 到 FP32 计算，末端 Cast 回 U | 同左 | 保持 FP32 中间计算 |
| 9 | 内存策略 | `MemOptCfg<MemLevel::LEVEL_2>` | 同左 | RegBase 下等价的内存/流水编排，不劣于基线 |

> **说明**: bf16 与 fp16/fp32 在标量处理上走不同分支，主要是 Membase DAG 抽象下的实现差异；RegBase 重写只要保证**最终数值结果等价**并覆盖全部三种 dtype 即可，不强制照搬 Membase 的 Duplicate/CopyIn 分支形态，但必须在测试中验证三种 dtype 的功能一致性。

## 9. 功能一致性对齐清单（验收依据）

RegBase 重写完成后，须逐项对齐以下基线行为（作为方案设计与测试设计的功能一致性验收依据）：

1. [ ] 步骤 1：`accum_new = accum + grad*grad`
2. [ ] 步骤 2：`linear += grad - (accum_new^(-lr_power) - accum^(-lr_power))/lr * var`
3. [ ] 步骤 3：`quadratic = accum_new^(-lr_power)/lr + 2*l2`
4. [ ] 步骤 4a：`|linear|>l1` 时 `var = (sign(linear)*l1 - linear)/quadratic`
5. [ ] 步骤 4b：否则 `var = 0.0`（含 `|linear|==l1` 边界走 else）
6. [ ] 步骤 5：`accum = accum_new` 原地回写
7. [ ] linear 原地回写（in-place Out2）
8. [ ] var 输出（Out0）
9. [ ] sign(0)=0 语义
10. [ ] 三种 dtype（BF16/FP16/FP32）全覆盖，FP32 中间计算
11. [ ] use_locking 仅 False
12. [ ] 标量 0D / size-1 校验 + 张量同形同类型校验（host tiling 复用）
