# apply_ftrl 设计文档

## 修订记录

| 版本 | 修订内容 | 修订时间 | 修订人(gitId) |
| --- | --- | --- | --- |
| v1.0 | 基于 spec.yaml 生成初始方案设计（Ascend950 / arch35 RegBase 重写，功能与现有 arch35 DAG 基线严格一致） | 2026-07-28 | huang-qiang |
| v1.1 | 修正 op_api 沿用既有错误假设：经 git 历史核实 apply_ftrl 原始 A5 基线从未有 op_api/（无 aclnn 对外接口），接口验证路线改 graph 图模式 / kernel 直调（复用 probe_full_chain 直调范式），交付件与目录结构移除 op_api/（用户决策） | 2026-07-28 | huang-qiang |

## 1. 概述

### 1.1 基本信息

| 项目 | 内容 |
| --- | --- |
| 算子名称 | `apply_ftrl`（IR 名 `ApplyFtrl`） |
| 算子类别 | `Stateful` |
| 范式 | `Stateful`、`MaskPredicate`、`Broadcast` |
| 条件范式路由 | 无（spec 未声明 `paradigm_routing` / `paradigm_groups`；MaskPredicate 与 Broadcast 始终在同一 elementwise 计算链中串联执行，无横向组合语义） |
| 支持数据类型 | `bfloat16` / `float16` / `float32`（8 个输入 dtype 必须与 var 一致，输出 var dtype = 输入 var dtype；`dtype_policy.supported_combinations` 定义 3 组同 dtype 组合） |
| 目标芯片 | `Ascend950PR` / `Ascend950DT`（开发环境实测 NPU 0 = Ascend950PR） |
| 目标架构 | `DAV_3510`（arch35，SIMD-Regbase 编程模型） |
| 编程框架 | AscendC（RegBase 寄存器级 SIMD 路线，详见 DESIGN_PREP §1） |

### 1.2 算子功能

`apply_ftrl` 是一个 In-place FTRL-proximal（Follow The Regularized Leader）优化器更新算子，属于典型的 elementwise（逐元素）优化器算子。它根据当前梯度 `grad` 与 4 个标量超参（`lr` / `l1` / `l2` / `lr_power`），按 FTRL-proximal 方案原地更新优化器变量 `var`，同时原地更新梯度平方累积项 `accum`（`Out1`）与 FTRL 校正项 `linear`（`Out2`）：

- **步骤 1（累积项更新）**：`accum_new = accum + grad*grad`。
- **步骤 2（校正项 linear 更新）**：`linear_new = linear + grad - (accum_new^(-lr_power) - accum^(-lr_power))/lr * var`。
- **步骤 3（二次项 quadratic 计算）**：`quadratic = accum_new^(-lr_power)/lr + 2*l2`。
- **步骤 4（var 分支更新）**：当 `|linear_new| > l1` 时 `var = (sign(linear_new)*l1 - linear_new)/quadratic`，否则 `var = 0.0`。
- **步骤 5（accum 原地回写）**：`accum = accum_new`。

其中 `sign(x)` 为符号函数（`x>0` 取 +1，`x<0` 取 -1，`x=0` 取 0）；张量间不做广播（`var`/`accum`/`linear`/`grad` 要求同形同 dtype），4 个标量（`lr`/`l1`/`l2`/`lr_power`，0D 或 size-1）按标量语义广播到张量 shape 参与逐元素运算。属性 `use_locking` 仅支持 `False`（为 True 时行为未定义）。

本次为 Ascend950 / arch35（DAV_3510）平台上的 RegBase 重写，功能必须与现有 arch35 DAG 基线（`op_kernel/arch35/apply_ftrl_dag.h`）在相同精度标准下严格一致，不得为性能而改变数学语义。

### 1.3 数学公式

记 `T = float`（中间计算统一提升到 FP32），`U` 为输入/输出原 dtype（`bfloat16` / `float16` / `float32`）。所有张量输入先 Cast 到 FP32 计算，末端再 Cast 回 `U`。

**步骤 1 — 累积项更新**：

$$
accum\_new = accum + grad \times grad
$$

**步骤 2 — 校正项 linear 更新**：

$$
linear\_new = linear + grad - \frac{accum\_new^{-lr\_power} - accum^{-lr\_power} }{lr} \times var
$$

**步骤 3 — 二次项 quadratic 计算**：

$$
quadratic = \frac{accum\_new^{-lr\_power} }{lr} + 2 \times l2
$$

**步骤 4 — var 分支更新**（`|linear\_new| > l1` 与否则分支）：

$$
var =
\begin{cases}
\dfrac{sign(linear\_new) \times l1 - linear\_new}{quadratic}, & |linear\_new| > l1 \\[2ex]
0.0, & \text{否则}
\end{cases}
$$

**步骤 5 — accum 原地回写**：

$$
accum = accum\_new
$$

**输入 / 输出 / 属性含义**：

- 张量输入（同形、同 dtype、ND）：`var`（待更新参数张量）、`accum`（梯度平方累积项）、`linear`（FTRL 校正项）、`grad`（当前梯度）。
- 标量输入（0D 或 size-1，dtype 与 var 一致）：`lr`（学习率）、`l1`（L1 正则化系数）、`l2`（L2 正则化系数）、`lr_power`（学习率幂次，公式中以 `-lr_power` 作为幂指数）。
- 输出：显式输出 `var`（`Out0`，与输入 `var` 原地共享内存）；`accum`（`Out1`）与 `linear`（`Out2`）通过 in-place 方式原地回写到对应输入内存（三路原地更新语义）。
- 属性：`use_locking`（Bool，默认 false，仅支持 False）。
- `sign(x)`：符号函数，`x>0` 为 +1，`x<0` 为 -1，`x=0` 为 0（`sign(0)=0` 语义须对齐基线）。
- `accum^(-lr_power)`：幂运算，基线以 `Vec::Power` 实现，幂指数 = `lr_power × (-1)`。

> **边界与退化行为**（与基线一致，不新增溢出保护）：`|linear_new| == l1` 相等边界走 else 分支（严格 `>`）；`lr=0` 时公式除以 lr 产生 Inf/NaN；`accum=0` 且 `lr_power≠0` 时 `accum^(-lr_power)` 底数 0 指数负产生 Inf；`grad` 含 NaN/±Inf 沿计算链传播。以上退化输入的传播行为须与 DAG 基线逐位/精度对齐。

### 1.4 spec.yaml 一致性映射

| spec 字段 | 设计承接位置 | 状态 | 说明 |
| --- | --- | --- | --- |
| `op.paradigm_groups` | §1.1 基本信息（条件范式路由）/ §2 架构设计 | 已承接 | spec 明确无 `paradigm_groups`（无 combination 横向组合）；MaskPredicate 与 Broadcast 在同一 elementwise 计算链中串联，按单一计算链承接，不做分区子表（详见 DESIGN_PREP §2.1） |
| `reduction` | 不适用 | 已承接 | 纯 elementwise 逐元素算子，spec `determinism.partition_constraint` 明确无 Reduce / 无跨核依赖，无 axis_source，不涉及归约 Tiling |
| `dtype_policy.supported_combinations` | §1.1 基本信息 / §3 实现方案（数据类型支持方案）/ §1.3 数学公式 | 已承接 | 3 组同 dtype 组合（bf16/fp16/fp32）；8 输入 dtype 与 var 一致，输出 var dtype = 输入 var dtype；中间统一提升 FP32（`T=float`）末端 Cast 回 U |
| `outputs[].shape_rule` / `broadcast` | §1.2 算子功能 / §2 架构设计 / §3 实现方案 | 已承接 | 输出 `var.shape = grad.shape`（4 张量同形）；`broadcast.kind: numpy`——张量间不做 tensor-tensor 广播（要求同形），4 标量按标量语义广播（`Duplicate`/`Muls`/`Adds` 承接，非 tensor-tensor broadcast，详见 DESIGN_PREP §2.1） |
| `math_semantics.formula` / `reference_oracle` | §1.3 数学公式 / §5 质量规划（精度） | 已承接 | 完整 FTRL-proximal 公式见 §1.3；`reference_oracle.absent: true`（无单一 framework callable），以 FP32 CPU Golden（含 `\|linear\|>l1` 分支与 sign(0)=0）+ invariants + boundary/extreme 断言作为语义真值 |
| `boundary_conditions` / `extreme_inputs` | §1.3 数学公式（边界与退化行为）/ §5 质量规划（风险与测试） | 已承接 | boundary（同形/rank0/空 tensor/跨调用状态保持/标量广播/不可广播报错/`\|linear\|==l1`/sign(0)=0/lr=0/accum=0 退化）与 extreme（grad NaN/+inf、全零、全 True/False mask）在功能一致性验收中逐项覆盖；退化输入 Inf/NaN 传播须与基线对齐 |
| `numerical_tolerance.per_dtype` | §5 质量规划（精度要求） | 已承接 | MERE/MARE 单标杆：bf16 rtol/atol=7.8e-03、fp16=9.8e-04、fp32=1.3e-04（`max_relative`），来源 `ops-precision-standard/float_compute.md`，REQUIREMENTS §4.4 |
| `determinism` | §2 架构设计 / §3 实现方案（多核切分） | 已承接 | `required: true`、`bitwise_reproducible: true`、`accumulation_order: none`；各元素独立计算，多核元素级切分不改变单元素结果（无 Reduce / 无跨核依赖），自写 elementwise 元素级 64 对齐分核 |

## 2. 架构设计

### 2.1 逻辑视图

`apply_ftrl` 为原地优化器算子，按 CANN 单算子三层职责划分（op_host / op_kernel / op_graph）。本次为 RegBase（DAV_3510 SIMD-Regbase）重写，改动集中在 `op_kernel`，其余层沿用现有算子目录结构与既有实现。

> **接口形态说明**：经 git 历史核实，apply_ftrl 原始 A5 基线**从未有 `op_api/` 目录**，即**无 aclnn 对外接口**（无 `aclnnApplyFtrl`）。原始 A5 通过 `op_graph/`（图模式）+ `framework/`（TF 插件）调用。op proto（`op_host/apply_ftrl_def.cpp`）声明 8 Input + 单 `Output("var")`，`accum`/`linear` 为输入原地更新。本次 RegBase 重写**保持与 A5 基线一致，不新增 op_api / 不交付 aclnn 接口**（用户决策，2026-07-28）。

| 层 | 职责 | 核心文件 | 本次改动 |
|----|------|----------|----------|
| `op_host` | 算子定义（OpDef）、InferShape/InferDataType、Tiling。Tiling 为**自写标准 elementwise 分核**（`DoElewiseTiling`，已脱离 atvoss `ElewiseBaseTiling` 框架）+ shape/dtype 校验 | `apply_ftrl_def.cpp`、`apply_ftrl_infershape.cpp`、`apply_ftrl_tiling.cpp`、`arch35/apply_ftrl_tiling_data.h`、`arch35/apply_ftrl_tiling_key.h` | 自写核间/核内 64 对齐分核，per-dtype UB cap 按 kernel DB+3vf 足迹一步定 ubFormer |
| `op_kernel` | Kernel 计算与调度。**本次重写核心**：以 RegBase VF（`__VEC_SCOPE__` + `RegTensor`）重写 FTRL 计算链，替换基线的 atvoss DAG + `ElementwiseSch` 高层抽象 | `arch35/apply_ftrl.cpp`（模板 kernel 入口）、`arch35/*_regbase.h`（VF 计算体）；功能基线 `arch35/apply_ftrl_dag.h` 保留为参考 | 全量重写 kernel 计算/调度，功能与 DAG 基线严格一致 |
| `op_graph` | 图模式 IR 原型：`REG_OP(ApplyFtrl)`，8 输入 1 显式输出（var），`accum`/`linear` 通过 in-place 回写 | `apply_ftrl_proto.h` | 沿用既有；IR 定义见 REQUIREMENTS §6。**对外调用主入口** |

**输入 / 输出**（与 spec.yaml 一致）：
- 输入 8 个：`var`、`accum`、`linear`、`grad`（4 张量，同形同 dtype，ND）+ `lr`、`l1`、`l2`、`lr_power`（4 标量，0D 或 size-1，dtype 与 `var` 一致）。
- 显式输出 1 个：`var`（DAG `Out0`，`aliasing: inplace_with(var)`）；`accum`、`linear` 通过 `role=state` 原地回写（DAG `Out1`/`Out2`）。RegBase 重写必须保持三路原地更新语义。

**验证 / 调用路线**：与 A5 基线一致，走 **graph 图模式 / kernel 直调**——图模式经 `op_graph/apply_ftrl_proto.h`（`REG_OP(ApplyFtrl)`）下发；功能验证复用已在真机验证通过的 kernel 直调范式（`probe/probe_full_chain/`：harness 直接 `#include` 生产 kernel header，在 device pass 执行 `Kernel<U>::Process()`）。kernel 数学正确性已由 probe_full_chain 真机 3/3 dtype 证明。**不交付 op_api / 无 aclnn ST**。

### 2.2 开发视图

目标架构为 DAV_3510（arch35），单一 AICore 配置（`AddConfig("ascend950", ...)`），仅涉及 `arch35` 目录，不涉及 `arch22`。原地开发，所有产物落在现有算子目录 `ops-nn_fusedsgd/optim/apply_ftrl/`。

```text
ops-nn_fusedsgd/optim/apply_ftrl/
├── CMakeLists.txt
├── README.md
├── op_host/
│   ├── apply_ftrl_def.cpp                               # 算子定义（单 AICore ascend950）
│   ├── apply_ftrl_infershape.cpp                        # InferShape / InferDataType
│   └── arch35/
│       ├── apply_ftrl_tiling.cpp                        # Tiling（自写 elementwise 分核，脱离 atvoss）
│       ├── apply_ftrl_tiling_data.h                     # TilingData（含 elewiseTiling）
│       └── apply_ftrl_tiling_key.h                      # TilingKey（schMode 单值塌缩 SCH_MODE_0）
├── op_kernel/
│   └── arch35/
│       ├── apply_ftrl.cpp                               # 模板 kernel 入口（RegBase 重写）
│       ├── apply_ftrl_regbase.h                         # VF 计算体（__VEC_SCOPE__，本次核心）
│       └── apply_ftrl_dag.h                             # 功能基线（DAG 计算图，参考保留）
├── op_graph/
│   └── apply_ftrl_proto.h                               # IR 原型 REG_OP(ApplyFtrl)
└── tests/
    ├── ut/                                              # Host 单元测试
    └── st/                                              # 系统测试（graph 图模式 / kernel 直调，FP32 CPU Golden 精度比对）
```

> `op_kernel/arch35/` 下具体 RegBase 头文件命名（如 `apply_ftrl_regbase.h`）以开发阶段落地为准；`apply_ftrl_dag.h` 作为功能一致性基线保留，不删除。

### 2.3 运行视图

单核运行期数据流（elementwise，合轴后为一维线性处理；标量 lr/l1/l2/lr_power 按标量语义广播，通过 `Duplicate` 载入向量寄存器，不经 tensor-tensor 广播通路）：

```text
GM 输入读取
  ├─ 张量：var / accum / linear / grad —— DataCopyPad(GM → UB tile)，支持非 32B 对齐
  └─ 标量：lr / l1 / l2 / lr_power —— 读入后 Duplicate 广播入向量寄存器
        │
        ▼
UB → 向量寄存器（__VEC_SCOPE__ / RegTensor）
        │  Cast(U → FP32)：张量输入统一升到 FP32 中间计算
        ▼
计算步骤（FTRL 计算链，全链 FP32 中间量，尽量在 RegTensor 内消解、不落 UB）
  1) accum_new = accum + grad * grad
  2) accum^(-lr_power) / accum_new^(-lr_power)：Power 无原生 VF API，
     用恒等分解 Exp((-lr_power) · Ln(accum)) 计算（详见 §3）
  3) linear += grad - (accum_new^(-lr_power) - accum^(-lr_power)) / lr * var
  4) quadratic = accum_new^(-lr_power) / lr + 2 * l2
  5) 分支：|linear| > l1 ? (sign(linear)*l1 - linear) / quadratic : 0.0
     —— Abs + Compare(GT) → MaskReg → Select；sign 由两次 Compare(GT0/LT0) + Select 相减，sign(0)=0
  6) accum = accum_new（原地回写准备）
        │  Cast(FP32 → U)：末端转回原 dtype
        ▼
UB tile
        │
        ▼
GM 输出写回（三路原地）
  ├─ var    —— DataCopyPad(UB → GM)，写回 Out0（原地）
  ├─ accum  —— DataCopyPad(UB → GM)，原地回写 accum_new（Out1）
  └─ linear —— DataCopyPad(UB → GM)，原地回写更新后 linear（Out2）
```

UB / L1 / workspace 使用：
- **UB**：驻留单 tile 的输入 4 路 + 输出 3 路（double-buffer），FP32 中间量尽量在向量寄存器内消解以减少 UB 读写带宽（RegBase 核心收益）；UB 容量运行时以 `GetCoreMemSize(UB, ...)` 为准（950PR 典型 248KB），禁止硬编码。
- **L1**：不使用（纯 elementwise、无 Cube）。
- **workspace**：固定 16MB 系统 workspace（`SYS_WORKSPACE = 16777216`），RegBase 沿用不超基线规模。
- **多核**：各核处理不重叠的元素区间，无跨核依赖（elementwise 天然确定性）；核数运行时由自写分核算出的 `blockNum`（`SetBlockDim(blockNum)` 下发）/ `GetBlockDim()` 动态确定，禁止写死核数。

### 2.4 用户视图

| 调用方式 | 支持 | 说明 |
|---------|------|------|
| ACLNN 调用 | 否 | apply_ftrl **无 aclnn 对外接口**（与 A5 基线一致，原始即无 `op_api/`）；不交付 `aclnnApplyFtrl` |
| GE IR 构图 | 是 | **对外调用主入口**。IR 算子 `ApplyFtrl`（`op_graph/apply_ftrl_proto.h`），`test_geir_apply_ftrl` 示例；输出 `var`，`accum`/`linear` 原地回写 |
| GE 图模式-静态 shape | 是 | `DynamicCompileStaticFlag(true)` |
| GE 图模式-动态 shape | 是 | `DynamicShapeSupportFlag(true)` / `DynamicRankSupportFlag(true)` |
| kernel 直调 | 是 | 功能验证入口。复用 `probe/probe_full_chain/` 直调范式：harness 直接 `#include` 生产 kernel header，在 device pass 执行 `Kernel<U>::Process()`，与 A5 kernel 数学语义一致 |

不承诺的调用入口（REQUIREMENTS §3 明确本次不涉及）：torch_npu 单算子、torch.compile 入图。

## 3. 实现方案

### 3.1 技术路径决策

**选型结论：RegBase（DAV_3510 寄存器级 SIMD）重写 kernel 计算与调度。** 直接承接 DESIGN_PREP §1 路线决策结论，不重新决策。

| 项 | 结论 | 依据 |
|----|------|------|
| 目标架构 | Ascend950PR / Ascend950DT，编译宏 `DAV_3510`（arch35，SIMD-Regbase） | REQUIREMENTS §2；`npu-arch` 归一化 `dav-3510` → arch35 |
| 触发条件 | 目标架构 = `DAV_3510` **且** 算子类型 = vector 类（纯 elementwise，无 Reduce / 无矩阵 / 无跨核依赖） | DESIGN_PREP §1.1 |
| 最终路线 | **RegBase** 重写 kernel VF 计算体；host 侧**自写标准 elementwise 分核**（`DoElewiseTiling`，脱离 atvoss `ElewiseBaseTiling`）+ shape/dtype 校验 | DESIGN_PREP §1.2 |
| 选择依据 | ① 寄存器内计算减少 UB 访存（带宽敏感型算子收益直接）；② OOO 指令双发提升长计算链 Vector 吞吐；③ 非 32B 对齐尾块处理更灵活；④ Power 高开销算子（Ln/Exp 分解）流水掩盖；⑤ host tiling 与编程范式解耦，改动集中在 kernel 侧，风险可控 | DESIGN_PREP §1.3 |

**架构约束**：
- 功能必须与现有 arch35 DAG 基线（`apply_ftrl_dag.h`，`ApplyFtrlDag`）在相同精度标准下严格一致（REQUIREMENTS §8.4/§9）；不得为性能改变数学语义。
- 中间计算统一提升到 FP32（`T=float`），末端 Cast 回原 dtype（bf16/fp16/fp32），保证低精度 dtype 数值稳定性。
- SIMD/MemBase（现有 DAG + `ElementwiseSch`）仅作为**功能基线**参考，不作为最终实现路线。
- **RegBase VF 无原生 `Power`**（DESIGN_PREP §3.1 #1 / §3.2）：`accum^(-lr_power)` 必须用恒等分解 `Exp((-lr_power)·Ln(accum))` 实现（Exp/Ln/Neg 均已验证），此为本算子最大功能一致性风险点。

### 3.2 模板划分总览

以 DESIGN_PREP §2.3 TilingKey 划分基线为准，沿用现有 `op_kernel/arch35/apply_ftrl_tiling_key.h`。spec `op.paradigms = [Stateful, MaskPredicate, Broadcast]` **无 `paradigm_groups`（无 combination 横向组合）**：MaskPredicate（`|linear|>l1` 分支 select）与 Broadcast（标量广播）始终在**同一 elementwise 计算链**中串联执行，故按单一 elementwise 计算链做模板划分，**不设范式分区列**。

**合轴（DimensionCollapse）前置推导（证明 OneDim 路由前提，broadcast/patterns.md §合轴 四步）**：

合轴是所有 Broadcast 分支的公共前置步骤。本算子有 4 张量输入（var/accum/linear/grad，同形，rank 0~8）+ 4 标量输入（lr/l1/l2/lr_power，0D 或 size-1）+ 1 输出（var，与 4 张量同形），按 patterns.md 四步逐步推导（以张量 rank=R、输出 shape = `out[0..R-1]` 为例，令输入位次 bit0=lr, bit1=l1, bit2=l2, bit3=lr_power, bit4=grad, bit5=linear, bit6=accum, bit7=var）：

1. **补维**：4 标量补维到输出 rank——每个标量左侧补 1，得 `lr/l1/l2/lr_power = [1,1,...,1]`（R 个 1）；4 张量本已与输出同形，无需补维。补维后全部输入 shape 对齐到 `[out[0], out[1], ..., out[R-1]]`。
2. **标记广播轴（flag 位图）**：对每个轴 j 计算 flag——某输入在该轴 dim=1 而输出 dim>1 → 对应 bit 置 1。
   - **4 张量**（var/accum/linear/grad）：每轴与输出严格同形（spec `shape_constraints`「shape(var)==shape(accum)==shape(linear)==shape(grad)」），**任何轴均无 dim=1 广播需求** → bit4~bit7 恒为 0。
   - **4 标量**（lr/l1/l2/lr_power）：补维后**每个轴 dim 均为 1** → 每轴 bit0~bit3 恒为 1（4 标量在所有轴上都需广播）。
   - 故**每个轴的 flag 位图完全相同** = `0b00001111`（低 4 位标量置 1，高 4 位张量置 0），与轴序号无关。
3. **合并相邻同 flag 轴**：因所有轴 flag 均相同（`0b00001111`）→ **全部 R 个轴合并为 1 个轴**（维度相乘）。合轴后：4 张量 shape = `[∏out]`（记 `totalNum = ∏out[j]`，即展平后元素总数）；4 标量 shape = `[1]`。
4. **计算 stride（从右到左累乘，广播轴 stride 置 0）**：合轴后仅剩 1 维。
   - 4 张量：`stride = [1]`（连续，非广播）。
   - 4 标量：该轴 dim=1 而输出 dim=totalNum>1 → **`stride = [0]`（广播轴）**，即标量在整条向量上复用同一值。

**推导结论**：合轴后仅剩 **1 维**（`totalNum`），4 张量同形 stride=1、4 标量 dim=1 stride=0 → 命中 patterns.md 场景判定 Step 1「合轴后只剩 1 维 → OneDim（纯 Elementwise，可能有标量输入）」。故本算子落 **OneDim 分支**（`onedim.md`），**非 tensor-tensor broadcast**，也不进入 UB Broadcast / NDDMA / dynamic-ub-broadcast 等多维分支。标量的 stride=0 广播语义在 kernel 侧由 TensorScalar 接口（`Muls`/`Adds`，见下）承接。

| 模板 ID | 触发条件 | dtype 覆盖 | shape / layout 覆盖 | 该模板存在的原因 |
|---------|----------|-----------|---------------------|------------------|
| `schMode = ELEMENTWISE_TPL_SCH_MODE_0`（0，**唯一 key**） | 自写 `DoElewiseTiling` 固定置 `scheMode=0`（RegBase 单 kernel 实例，schMode 空间已塌缩为单值） | bf16 / fp16 / fp32（kernel 内 `DTYPE_VAR` 模板参数统一承接，FP32 中间） | 任意 ND，rank 0~8；4 张量同形；4 标量 0D 或 size-1 | RegBase DB+3vf 单路 kernel，自写分核覆盖对齐/尾块/大小 shape 全部数据流 |

- **TilingKey 数量 = 1**（`schMode` 塌缩为单值 `ELEMENTWISE_TPL_SCH_MODE_0`），RegBase DB+3vf 单 kernel 实例，无调度模式维度分裂。
- **dtype 处理**：bf16/fp16/fp32 通过 kernel 内 `DTYPE_VAR` 模板参数 + FP32 中间计算统一承接，**不额外拆 TilingKey**；host 自写 `DoElewiseTiling` 按 dtype 选 per-dtype UB cap（fp32=3072 / fp16bf16=4096）算分核，但 TilingKey 恒取单值 `scheMode=0`。
- **标量广播语义**：4 标量按 OneDim 分支处理——合轴后本算子为纯 elementwise（4 张量同形，标量 dim=1 stride=0）。标量处理**优先用 TensorScalar 接口**（`Muls`/`Adds`，onedim.md §一/§4.1/§141「TensorScalar 接口 > Duplicate + TensorTensor」，省 Duplicate 操作与一个 Buffer）；**仅当无对应 TensorScalar 接口时才用 `Duplicate` 入寄存器展开 + TensorTensor**，**非 tensor-tensor broadcast**（对齐 spec `broadcast.notes` 与 REQUIREMENTS §5.3）。bf16 与 fp16/fp32 须保证三 dtype 数值一致（REQUIREMENTS §8.5）：即便统一走 `Muls`/`Adds`，也须逐 dtype 核验结果等价于基线 bf16 `Mul`/`Add`（tensor×tensor）分支。
- **分发方式**：编译期模板参数 `ASCENDC_TPL_ARGS_DECL` / `ASCENDC_TPL_SEL_PARAM`（`if constexpr`），**全文禁用废弃宏 `TILING_KEY_IS` / `BEGIN_TILING_DATA_DEF`**。

> TilingKey 数量 = 1（≤3）→ iteration_count = 1（无需穿刺），供 §7 迭代规划 / PLAN.md 承接。

### 3.3 TilingData 结构体

采用**自定义 POD 结构体** `ApplyFtrlOpTiling::ApplyFtrlEleTiling`（内联定义于 `op_kernel/arch35/apply_ftrl_tiling_data.h`），**不再 include `atvoss/elewise/elewise_base_struct.h`、不依赖 atvoss elewise 头文件**。该 POD 的字段名 / 顺序 / 类型是 `Ops::Base::EleBaseTilingData` 的**逐字节等价拷贝**（11 字段 POD，字节布局完全一致），使自写 host tiling、RegBase kernel、ST/perf harness 三方仍可对 `__gm__` 指针做 `reinterpret` 并逐字段拷贝共享同一结构。外层 `ApplyFtrlRegbaseTilingData` 内联 `ApplyFtrlEleTiling elewiseTiling`。字段（11 项，与源码 1:1）：

| 字段 | 类型 | 用途 | 对应 spec / 需求 |
|------|------|------|------------------|
| `dim0` | `int64_t` | 合轴后元素总数（4 张量同形展平后长度，= `elemNum`） | spec `shape_constraints`（4 张量严格同形） |
| `coreNum` | `int32_t` | 平台 aiv 核数（`GetCoreNumAiv()`），驱动核间分核 | REQUIREMENTS §8.2（禁止硬编码核数） |
| `ubFormer` | `int32_t` | 单次 UB tile 元素数（按 per-dtype cap 固定，FP32_VL=64 对齐） | 自写 elementwise UB 切分（见 §3.4/§3.9） |
| `blockFormer` | `int64_t` | 每核处理的元素数（64 对齐，非尾核） | 自写核间分核 |
| `blockNum` | `int64_t` | 实际使用核数 = `ceilDiv(elemNum, blockFormer)`，`SetBlockDim` 下发 | 自写核间分核（≤ coreNum） |
| `ubLoopOfFormerBlock` | `int64_t` | 非尾核内 UB tile 迭代次数 = `ceilDiv(blockFormer, ubFormer)` | 自写核内切分 |
| `ubLoopOfTailBlock` | `int64_t` | 尾核内 UB tile 迭代次数 = `ceilDiv(blockTail, ubFormer)` | 自写核内切分 |
| `ubTailOfFormerBlock` | `int64_t` | 非尾核最后一个 UB tile 元素数 | 自写核内切分（尾块） |
| `ubTailOfTailBlock` | `int64_t` | 尾核最后一个 UB tile 元素数 | 自写核内切分（尾块） |
| `elemNum` | `int64_t` | 合轴后元素总数（与 `dim0` 同值，kernel 侧偏移/边界依据） | spec `shape_constraints` |
| `scheMode` | `uint64_t` | 调度模式标志，固定置 0（RegBase 单路，见 §3.2/§3.4） | schMode 单值塌缩 |

> **说明**：字段名 / 顺序 / 类型以 `op_kernel/arch35/apply_ftrl_tiling_data.h` 的 `ApplyFtrlEleTiling` 定义为准（上表 1:1 对应）。字节布局与 `Ops::Base::EleBaseTilingData` 一致是 host/kernel/harness 通过 `__gm__` reinterpret 共享结构体的前提。TilingKey（`schMode`）通过 `GET_TPL_TILING_KEY` + `ASCENDC_TPL_SEL_PARAM` 编码，不作为可变 TilingData 字段（`scheMode` 字段本身固定为 0）。

### 3.4 Host 侧 Tiling 方案

采用**自写标准 elementwise 分核** `ApplyFtrlRegbaseTiling::DoElewiseTiling`（`op_host/apply_ftrl_tiling.cpp`），**已彻底脱离 atvoss `ElewiseBaseTiling` 框架**：不再调用 atvoss `DoTiling`（其分核公式仅以二进制 `.so` 交付、无源码），也不再依赖 atvoss/elewise 头文件。因部署的图 kernel 是手写 RegBase DB+3vf kernel（`op_kernel/arch35/apply_ftrl_regbase.h`），并不执行 atvoss DAG，`ubFormer` 完全由 kernel 自身的 per-dtype UB 足迹决定，故直接一步定分核，无需 atvoss「seed-then-clamp」两步收敛。

**读取与校验**（直接对应 spec.yaml）：
- `CheckSameShape`：4 张量（var/accum/linear/grad）shape 必须完全一致 → 对应 spec `shape_constraints.global_constraints`「shape(var)==shape(accum)==shape(linear)==shape(grad)」。
- `CheckScalarShape`：4 标量（lr/l1/l2/lr_power）必须 0D 或 size-1 → 对应「numel(lr)==1 and ...」。
- `CheckSameDtype`：8 输入 dtype 必须全部与 var 一致，无隐式提升 → 对应「dtype(var)==...==dtype(lr_power)」及 `dtype_policy.supported_combinations`（bf16/fp16/fp32 三组同 dtype）。

**per-dtype UB cap（具名 constexpr + static_assert）**：`ubFormer` 直接取 dtype 对应的固定 cap，不从动态 UB 容量反推：
- `UB_CAP_FP32 = 3072`（fp32：3072 × 72 B/elem = 216 KB）；
- `UB_CAP_FP16BF16 = 4096`（fp16/bf16：4096 × 44 B/elem = 176 KB）；
- arch35 UB = 248 KB，两 cap 均 ≤ 248 KB，编译期由 `static_assert(UB_CAP_FP32 * 72 <= 248*1024)` / `static_assert(UB_CAP_FP16BF16 * 44 <= 248*1024)` 固化；
- 该 op 非 HBM-bound、DB 掩盖 DMA 延迟，固定大 cap 的 tile 近最优，无需按动态 UB cap 推导 ubFormer。

**Tiling 计算**（自写公式，`FP32_VL = 64` = 256B reg / 4B fp32；`elemNum` 为合轴后展平元素总数）：
- **ubFormer**：`ubFormer = (varDType==fp32) ? UB_CAP_FP32 : UB_CAP_FP16BF16`，随后**无条件** FP32_VL 对齐 `ubFormer = (ubFormer / 64) * 64`，并加非零兜底（`ubFormer<=0 → 64`）。
- **核间分核（64 对齐）**，与 kernel 消费契约一致：
  - `blockFormer = ceil64(ceilDiv(elemNum, coreNum))`（每核元素数，向上 64 对齐，非零兜底 ≥ 64）；
  - `blockNum = ceilDiv(elemNum, blockFormer)`（实际使用核数，自然 ≤ coreNum）；
  - `blockTail = elemNum - (blockNum - 1) * blockFormer`（末核持尾元素数，> 0）。
- **核内切分**（由 ubFormer 推导）：
  - `ubLoopOfFormerBlock = ceilDiv(blockFormer, ubFormer)`；
  - `ubTailOfFormerBlock = blockFormer - (ubLoopOfFormerBlock - 1) * ubFormer`；
  - `ubLoopOfTailBlock = ceilDiv(blockTail, ubFormer)`；
  - `ubTailOfTailBlock = blockTail - (ubLoopOfTailBlock - 1) * ubFormer`。
- `scheMode` 固定置 0。
- kernel 消费契约（不变）：`blockOffset = blockFormer * blockIdx`，末核（`blockIdx == blockNum - 1`）持尾。

> **说明**：旧的 seed-then-clamp 收敛函数 `ClampUbFormerForRegbase` 已删除——现在直接按 kernel 真实 DB+3vf UB 足迹一步定 ubFormer，64 对齐对所有路径统一无条件生效。

**TilingKey 生成**：
- 使用 `GET_TPL_TILING_KEY(ELEMENTWISE_TPL_SCH_MODE_0)` + `ASCENDC_TPL_SEL_PARAM`（编译期 `if constexpr` 分发）；schMode 空间已塌缩为单值 `ELEMENTWISE_TPL_SCH_MODE_0`（RegBase 单 kernel 实例，`scheMode`∈{0,1} 均映射到该唯一 key，强制取 0 保证 GE 选中唯一实例）。
- **不得使用废弃宏 `BEGIN_TILING_DATA_DEF` / `TILING_KEY_IS`**。
- `SetBlockDim(blockNum)` 下发实际使用核数。
- 本算子无 `op.paradigm_routing`（spec 无 combination），无需读取属性映射范式分区；`use_locking` 仅支持 False（proto 约束），host 侧不据其分支 TilingKey。

**workspace**：固定 16MB 系统 workspace（`SYS_WORKSPACE = 16777216`），沿用不超基线规模（REQUIREMENTS §8.2）。

### 3.5 Kernel 侧计算方案

RegBase elementwise 全载模板（4 layer：Host tiling → Kernel 外壳 → UB 层 CopyIn/Compute/CopyOut → VF 计算内层 `__VEC_SCOPE__`）。参考同仓 arch35 RegBase 真实实现（DESIGN_PREP §2.2）：`fake_quant_with_min_max_vars_per_channel_gradient`（Compare/Select 分支范式）、`foreach_exp`（VF Exp）、`foreach_addcmul_scalar`（标量广播）。

**模板实例化**：`ASCENDC_TPL_SEL_PARAM` 选择 `schMode` 分支；`DTYPE_VAR` 模板参数承接 bf16/fp16/fp32；VF 计算内层 dtype 统一 `float`（FP32 中间）。

**Init**：绑定三路原地输出 GM 地址（var / accum / linear，对应 DAG Out0/Out1/Out2）+ grad + 4 标量 GM；按 `blockNum`/`blockFormer`/`ubFormer` 计算本核偏移与循环次数；`GetBlockIdx()` / `GetBlockDim()` 动态获取核索引与核数（禁止硬编码）。

**Process 主循环**（每核遍历 `blockLoopNum` 个 tile，onedim.md §4.3）：
- 本核 tile 组数 `blockLoopNum = (GetBlockIdx()==blockNum-1) ? blockTail : blockFormer`；偏移 `offset = GetBlockIdx() * blockFormer * ubFormer`。
- 每个 tile 长度 `curLen = (尾核尾块) ? ubTail : ubFormer`（非 32B 对齐尾块用 `DataCopyPad`）。

**CopyIn**：`DataCopyPad` 搬入 var/accum/linear/grad（4 张量，`curLen`）；4 标量按标量语义处理，**优先直接作为 `Muls`/`Adds` 等 TensorScalar 接口的 scalar 立即数参与逐元素运算**（省 Duplicate 操作与一个 Buffer，onedim.md §4.1/§141），**无需搬入完整向量**；**仅当某处运算无对应 TensorScalar 接口时（如 `sign×l1` 需 tensor×tensor 形态对齐 bf16 基线），才用 `Duplicate` 将标量载入寄存器展开后走 TensorTensor 接口**。

**Compute（VF `__VEC_SCOPE__` 内，严格对齐 arch35 DAG 计算链，全程 FP32）**：
1. **Cast 升精度**：`Cast<float,U,0>` 将 var/accum/linear/grad 转 FP32（若 U≠fp32）。
2. **步骤 1 — accum_new**：`accum_new = accum + grad*grad`；`Mul(gradSq, grad, grad)` → `Add(accum_new, accum, gradSq)`。
3. **步骤 — 幂运算（Power 分解，DESIGN_PREP §3.2）**：`idx = (-lr_power)` 是标量，指数乘法**优先用 TensorScalar 接口 `Muls`（tensor×scalar）直接乘到 `Ln(·)` 结果上**（TensorScalar > Duplicate + TensorTensor，省 `Duplicate(lrpReg,…)` 展开与 `Mul` tensor×tensor）：
   - `accum_new_pow = accum_new^(-lr_power) = Exp((-lr_power) · Ln(accum_new))`：`Ln(t1, accum_new)` → `Muls(t2, t1, -lr_power)` → `Exp(accum_new_pow, t2)`。
   - `accum_pow = accum^(-lr_power) = Exp((-lr_power) · Ln(accum))`：`Ln(t3, accum)` → `Muls(t4, t3, -lr_power)` → `Exp(accum_pow, t4)`。
   - 其中 scalar `-lr_power` 由标量取负得到（`Neg`/`Muls(lr_power,-1)`，DESIGN_PREP §3.2）；无需将 lr_power `Duplicate` 展开为向量。
4. **步骤 2 — linear**：`linear = linear + grad - (accum_new_pow - accum_pow)/lr * var`；`Sub(dpow, accum_new_pow, accum_pow)` → `Div(dl, dpow, lr)` → `Mul(dlv, dl, var)` → `Add(lg, linear, grad)` → `Sub(linear_new, lg, dlv)`。
5. **步骤 3 — quadratic**：`quadratic = accum_new_pow/lr + 2*l2`；`Div(q1, accum_new_pow, lr)` → `Adds(quadratic, q1, 2*l2)`（fp16/fp32 分支 `Adds`；bf16 基线用 `Add` tensor+tensor，结果等价，统一 `Adds` 即可，见 §3.6 与 REQUIREMENTS §8.5）。
6. **sign(linear_new)（双 Compare 相减，sign(0)=0）**：`Compare<float,GT>(mGT, linear_new, zero)` → `Compare<float,LT>(mLT, linear_new, zero)`；`Select(pGT, one, zero, mGT)`、`Select(pLT, one, zero, mLT)` → `Sub(sign, pGT, pLT)`（正得 +1、负得 -1、零得 0）。
7. **步骤 4 — var 分支（`|linear|>l1` select）**：
   - true 分支：`Muls(sl1, sign, l1)`（或 bf16 基线 `Mul` tensor×tensor，结果等价）→ `Sub(num, sl1, linear_new)` → `Div(varTrue, num, quadratic)`。
   - false 分支：`Duplicate(varFalse, 0.0)`（`var = 0`）。
   - mask：`Abs(absL, linear_new)` → `Compare<float,GT>(mBr, absL, l1)`（严格 `>`，`|linear|==l1` 走 else）→ `Select(var_new, varTrue, varFalse, mBr)`。
8. **步骤 5 — accum 原地回写**：`accum_out = accum_new`。
9. **Cast 降精度**：`Cast<U,float,1>` 将 var_new / accum_new / linear_new 转回原 dtype U。

**CopyOut（三路原地写回，DESIGN_PREP §2.1 Stateful）**：`DataCopyPad` 写回 var（Out0）、accum（Out1，`=accum_new`）、linear（Out2，`=linear_new`）到各自原地 GM 地址。

**边界 / 有效 case（与 spec 一致）**：
- **空 tensor / 0 元素**：`totalNum == 0` 时无计算，与基线一致（elementwise 对空 tensor 无操作）。
- **标量 0D / size-1**：按标量语义广播——优先 TensorScalar 接口（`Muls` / `Adds`），无对应接口时才 `Duplicate` 展开，非 tensor-tensor broadcast。
- **rank 0~8**：合轴后展平为一维处理，不影响单元素计算。
- **`|linear|==l1`**：严格 `>` 判定，走 else 分支 `var=0`（spec `invariants.var_zero_in_else_branch` + REQUIREMENTS §5.3）。
- **退化输入**（`lr=0`、`accum=0 且 lr_power≠0`、`quadratic=0`）：产生 Inf/NaN，行为与基线一致，不新增拦截（spec `extreme_inputs` / REQUIREMENTS §8.1）；`Ln(0)=-inf` → `(-lr_power)·(-inf)=+inf` → `Exp(+inf)=+inf`，与基线 `Power` 底数 0 指数负 → Inf 对齐（DESIGN_PREP §3.2）。

### 3.6 API 映射

| 计算步骤 | Ascend C API | 参数签名 | 平台验证 | dtype 支持 | 约束说明 | 替代方案 |
|----------|--------------|----------|----------|-----------|----------|----------|
| grad² / sign×l1(bf16) / (dl)×var | `Mul` | `Mul(dst,s0,s1,mask)` | 已验证（DESIGN_PREP §3.1 #2） | FP32（中间） | VF 二元 tensor×tensor | — |
| accum+grad² / linear+grad / bf16 quadratic+2l2 | `Add` | `Add(dst,s0,s1,mask)` | 已验证（#3） | FP32 | VF 二元 | — |
| accum_new_pow−accum_pow / linear−dlv / sign 相减 / sl1−linear | `Sub` | `Sub(dst,s0,s1,mask)` | 已验证（#4） | FP32 | VF 二元 | — |
| /lr（linear 与 quadratic）/ num/quadratic | `Div` | `Div(dst,s0,s1,mask)` | 已验证（#5） | FP32 | VF 二元 | — |
| 幂指数 `(-lr_power)·Ln(·)`（TensorScalar 优先）/ sign×l1 | `Muls` | `Muls(dst,src,scalar,mask)` | 已验证（#6） | FP32 | VF tensor×scalar（标量优先接口，省 Duplicate+Mul） | 无对应接口时才 `Duplicate`+`Mul`（广播寄存器） |
| fp16/fp32 quadratic+2*l2 | `Adds` | `Adds(dst,src,scalar,mask)` | 已验证（#7） | FP32 | VF tensor+scalar | bf16 基线用 `Add`，结果等价 |
| 标量入寄存器广播 / var=0 常量 / 立即数(-1/0/1) | `Duplicate` | `Duplicate(dst,scalar[,mask])` | 已验证（#8/#13） | FP32 | 标量广播入寄存器 | — |
| sign 双比较 / `|linear|>l1` | `Compare` | `Compare<float,CMPMODE::GT/LT>(mask,a,b,pMask)` | 已验证（#9，参考算子证据） | FP32 → `MaskReg` | 出 `MicroAPI::MaskReg` | — |
| sign 选择 / var 分支选择 | `Select` | `Select(dst,ifTrue,ifFalse,mask)` | 已验证（#10，参考算子证据） | FP32 | mask 选择 | — |
| `\|linear_new\|` | `Abs` | `Abs(dst,src,mask)` | 已验证（#11） | FP32 | 逐元素绝对值（另有融合 `AbsSub`） | — |
| accum^(-lr_power) 分解 | `Ln` | `Ln(dst,src,mask)` | 已验证（#1） | FP32 | 定义域 accum≥0（梯度平方累积项非负） | — |
| accum^(-lr_power) 分解 | `Exp` | `Exp(dst,src,mask)` | 已验证（#1） | FP32 | 与 Ln/Neg 组合替代 Power | — |
| (-lr_power) 取负 | `Neg` / `Muls(·,-1)` | `Neg(dst,src,mask)` | 已验证（#1） | FP32 | 取负 | `Muls(x,-1)` 等价 |
| U↔FP32 输入输出转换 | `Cast` | `Cast<T,U,0>` / `Cast<U,T,1>` | 已验证（#12） | bf16/fp16/fp32 ↔ FP32 | 升/降精度 | — |
| **`accum^(-lr_power)` 原生幂** | ~~`Power`~~ | — | **RegBase VF 不存在（DESIGN_PREP §3.1 #1）** | — | **阻塞点** | **`Exp((-lr_power)·Ln(accum))`（Ln/Neg/Exp，已验证；精度需穿刺阶段用 CPU Golden 逐 dtype 核验）** |
| CopyIn / CopyOut（非对齐） | `DataCopyPad` | `DataCopyPad(dst,src,{...})` | 待验证（DESIGN_PREP 未列 RegBase 搬运 API 验证记录） | 全 dtype | 非 32B 对齐尾块搬运 | 后续动作：开发前查 `ascendc-docs-search` 确认 RegBase 搬运接口签名 |

> 未在 DESIGN_PREP.md 验证记录中出现的 API（如 RegBase 搬运接口 `DataCopyPad` / `LoadAlign` / `StoreAlign` 的具体签名）一律标「待验证」，开发前须经 `ascendc-docs-search` / `ascendc-api-best-practices` 查证后再落地。

### 3.7 API 验证记录

以下条目全部来自 DESIGN_PREP §3.1 逐项验证表与「附：验证证据来源清单」，不在此现场补验证结论。

| API 名称 | 官方文档路径或来源 | 通配符搜索结果 | 验证状态 | 备注 |
|----------|---------------------|-----------------|----------|------|
| `Exp` | `.../reg_compute/kernel_reg_compute_vec_unary_intf.h:40`（CANN 9.0.0-beta.2） | 命中 `Exp(dst,src,mask)` | ✅ 已验证 | Power 分解 Exp 环节 |
| `Ln` | `.../kernel_reg_compute_vec_unary_intf.h:46` | 命中 `Ln(dst,src,mask)` | ✅ 已验证 | Power 分解 Ln 环节；定义域 accum≥0 |
| `Neg` | `.../kernel_reg_compute_vec_unary_intf.h:58` | 命中 `Neg(dst,src,mask)` | ✅ 已验证 | 取负指数，可用 `Muls(x,-1)` 等价 |
| `Abs` | `.../kernel_reg_compute_vec_unary_intf.h:30/34`（融合 `AbsSub`:33） | 命中 | ✅ 已验证 | `|linear_new|` |
| `Mul` | `.../kernel_reg_compute_vec_binary_intf.h:36` | 命中 | ✅ 已验证 | tensor×tensor |
| `Div` | `.../kernel_reg_compute_vec_binary_intf.h:39` | 命中 | ✅ 已验证 | tensor÷tensor |
| `Add` / `Sub` | `.../kernel_reg_compute_vec_binary_intf.h`（binary 族） | 命中 | ✅ 已验证 | tensor±tensor |
| `Muls` | `.../kernel_reg_compute_vec_binary_scalar_intf.h:33` | 命中 | ✅ 已验证 | tensor×scalar |
| `Adds` | `.../kernel_reg_compute_vec_binary_scalar_intf.h:30` | 命中 | ✅ 已验证 | tensor+scalar |
| `Duplicate` | `.../kernel_reg_compute_vec_duplicate_intf.h:30/33/37` | 命中 | ✅ 已验证 | 标量广播入寄存器 / 立即数 |
| `Cast` | `.../kernel_reg_compute_vec_vconv_intf.h:31` | 命中 | ✅ 已验证 | U↔FP32 |
| `Compare` | 参考算子 `fake_quant_..._gradient_regbase.h:242/255/256` | 参考证据命中 | ✅ 已验证 | `Compare<float,CMPMODE::GT/LT/LE>` 出 `MicroAPI::MaskReg` |
| `Select` | 参考算子 `fake_quant_..._gradient_regbase.h:258/259/266/267` | 参考证据命中 | ✅ 已验证 | `Select(dst,ifTrue,ifFalse,mask)` |
| `Power` / `Pow` | 全 `reg_compute` intf grep | **无匹配** | ❌ 不存在 | 用 `Exp(Neg(lr_power)·Ln(accum))` 替代（本表 Exp/Ln/Neg 已验证） |
| `DataCopyPad`（RegBase 搬运） | 未列入 DESIGN_PREP 验证记录 | 未验证 | ⚠️ 待验证 | 开发前查 `ascendc-docs-search` 确认签名（后续动作） |

> 可信来源仅限官方 CANN 头文件（DESIGN_PREP 附录列出的 `reg_compute` intf 路径）与同仓 arch35 RegBase 参考算子。`Power` 的「不存在」结论与替代方案见 §3.6 阻塞点行。

### 3.8 数据流设计

单模板（OneDim elementwise），两个 `schMode` 分支数据流一致，仅 tile 组织不同。以下按编号步骤描述单核单 tile 数据流：

1. **CopyIn（GM → UB）**：`DataCopyPad` 搬入 var/accum/linear/grad 四路张量（`curLen` 元素）到 UB inQueue；4 标量 lr/l1/l2/lr_power **优先作为 `Muls`/`Adds` 等 TensorScalar 接口的 scalar 立即数直接参与逐元素运算**（TensorScalar 接口 > Duplicate + TensorTensor，省一个 Buffer，onedim.md §141），**不占完整 tile buffer**；仅在无对应 TensorScalar 接口的运算处（如需 tensor×tensor 对齐 bf16 基线）才经 `Duplicate` 载入向量寄存器展开。
2. **Cast 升精度**：`Cast<float,U,0>` 将四路张量转 FP32（U≠fp32 时）。
3. **VF 计算（`__VEC_SCOPE__` 寄存器内）**：按 §3.5 步骤 1~8 在 `RegTensor` 内串联 grad²→accum_new→Ln/Exp 幂分解→linear→quadratic→sign→Abs→分支 select；中间量尽量在寄存器内消解，减少 UB 中转（RegBase 核心收益）。
4. **Cast 降精度**：`Cast<U,float,1>` 将 var_new / accum_new / linear_new 转回原 dtype U。
5. **CopyOut（UB → GM）**：`DataCopyPad` 三路原地写回 var（Out0）/ accum（Out1）/ linear（Out2）到各自原地 GM 地址。

```
GM(var,accum,linear,grad) ──DataCopyPad──▶ UB inQueue ──Cast→FP32──┐
GM(lr,l1,l2,lr_power) ──优先作 TensorScalar(Muls/Adds) 立即数───────┤
                       └(无对应接口时)Duplicate──▶ RegTensor(标量广播)┤
                                                                    ▼
                              __VEC_SCOPE__: grad²→accum_new→Ln/Exp幂→linear
                                            →quadratic→sign(双Compare)→Abs
                                            →Compare(|linear|>l1)→Select(var)
                                                                    ▼
                          Cast→U ──▶ UB outQueue ──DataCopyPad──▶ GM(var/accum/linear 原地)
```

### 3.9 内存管理

| 资源 | 用途 | 大小 / 策略 | dtype 影响 |
|------|------|-------------|-----------|
| UB inQueue（4 张量） | var/accum/linear/grad 搬入 | `ubFormer × sizeof(U) × 4`（double buffer 时 ×2） | `sizeof(U)`：bf16/fp16=2B，fp32=4B |
| UB outQueue（3 张量） | var/accum/linear 原地写回 | `ubFormer × sizeof(U) × 3`（double buffer 时 ×2） | 同上 |
| 向量寄存器（`RegTensor`） | FP32 中间量（accum_new / accum_new_pow / accum_pow / linear_new / quadratic / sign / abs 等） | 寄存器内消解，**不落 UB**（RegBase 收益） | 均 FP32（4B），不占 UB tile buffer |
| 标量寄存器 | lr/l1/l2/lr_power 广播 + 常量(-1/0/1/2*l2) | **优先作 `Muls`/`Adds` 立即数**（TensorScalar 接口 > Duplicate + TensorTensor，省 Buffer）；无对应接口时才 `Duplicate` 载入。均不占 tile buffer | FP32 |
| workspace | 系统 workspace | 固定 16MB（`SYS_WORKSPACE = 16777216`），沿用基线 | 与 dtype 无关 |
| L1 | 不使用 | — | elementwise 无需 L1 |
| double buffer | 输入/输出搬运与计算流水掩盖 | 开 DB（onedim.md §3.1「先分 UB，开 DB」） | — |

**Buffer 大小公式**（自写分核，按 kernel DB+3vf 真实足迹核算，per-dtype 每元素字节数固定）：

```
UB 足迹 = DB(depth-2 ping-pong) 覆盖 7 路 payload tile
        + 4 路跨 VF fp32 carrier（单缓冲，×1）
每元素字节数（per-elem footprint）：
  fp32     = 7 payload × 4B × 2(DB) + 4 carrier × 4B × 1 = 56 + 16 = 72 B/elem
  fp16/bf16= 7 payload × 2B × 2(DB) + 4 carrier × 4B × 1 = 28 + 16 = 44 B/elem
UB tile 总占用 = ubFormer × per-elem footprint
  fp32     : 3072 × 72 B = 216 KB ≤ 248 KB（arch35 UB）
  fp16/bf16: 4096 × 44 B = 176 KB ≤ 248 KB
```

> **DB+3vf UB 足迹说明**：本算子走 **RegBase DB+3vf 路线**，UB 承载两类 buffer：
> 1. **7 路 payload tile**（CopyIn 侧 4 路输入张量 var/accum/linear/grad + CopyOut 侧 3 路原地输出张量 var/accum/linear）以 **depth-2 ping-pong double-buffer（×2）** 落地，掩盖 CopyIn/CopyOut 与 Compute；标量 lr/l1/l2/lr_power 走 TensorScalar 立即数/寄存器广播，不占 UB。
> 2. **4 路跨 VF fp32 carrier**（powNew / pow / quad / linearNew）：生产 kernel 将 FTRL 计算拆为 3 个 `__VEC_SCOPE__` 段（VF1/VF2/VF3），跨 VF 边界需稳定读回的中间量以 fp32 carrier 传递，为**单缓冲（×1）**（carrier 单缓冲是 DB+3vf 数据流的正确设计——跨段稳定读回无需 ping-pong）。
> 3. 每元素字节数据此为 **fp32 72 B（= 7×4×2 + 4×4）**、**fp16/bf16 44 B（= 7×2×2 + 4×4）**；`ubFormer` 直接取 per-dtype cap（fp32=3072、fp16/bf16=4096，均 64 对齐），乘以上述足迹后分别为 216 KB / 176 KB，均 ≤ arch35 248 KB UB。
>
> **说明**：其余 FP32 中间量（`accum_new` 等段内量）在 `__VEC_SCOPE__` 内以 `RegTensor` 寄存器承载并逐算子消解，不落 UB；仅上述 4 路需跨 VF 传递的 carrier 计入 UB 足迹。`ubFormer` 由 host `DoElewiseTiling` 按上述固定 cap 一步定（§3.4），不由 atvoss 框架反推。

### 3.10 UB 容量验证

| 平台 | 可用 UB | Buffer 总和公式 | 验证结论 |
|------|---------|-----------------|----------|
| DAV_3510（Ascend950PR/DT） | arch35 UB = **248 KB** | `ubFormer × per-elem footprint ≤ 248 KB`；`per-elem footprint = fp32 72B（7×4×2 + 4×4）/ fp16bf16 44B（7×2×2 + 4×4）` | ✅ fp32 3072×72B=216KB、fp16/bf16 4096×44B=176KB，均 ≤ 248 KB，编译期 `static_assert` 固化 |

**逐项核算**（按 kernel DB+3vf 真实足迹，per-dtype 固定 cap）：

```
fp32     : ubFormer = UB_CAP_FP32     = 3072 → 3072 × 72 B = 216 KB ≤ 248 KB  ✅
fp16/bf16: ubFormer = UB_CAP_FP16BF16 = 4096 → 4096 × 44 B = 176 KB ≤ 248 KB  ✅
其中 per-elem footprint = 7 payload × dsize × 2(DB depth-2) + 4 fp32 carrier × 4B × 1(单缓冲)
  fp32     : 7×4×2 + 4×4 = 56 + 16 = 72 B
  fp16/bf16: 7×2×2 + 4×4 = 28 + 16 = 44 B
编译期固化: static_assert(UB_CAP_FP32 * 72 <= 248*1024)、static_assert(UB_CAP_FP16BF16 * 44 <= 248*1024)
```

- **核数**：`GetBlockDim()` / `blockNum`（`SetBlockDim(blockNum)` 下发）动态获取，**禁止写死核数**（REQUIREMENTS §8.2）。
- **段内中间量**：段内 FP32 中间张量（`accum_new` 等）在 `RegTensor` 寄存器内消解，**不落 UB**；仅 4 路跨 VF fp32 carrier（powNew/pow/quad/linearNew）需 UB 单缓冲承载，已计入上述 per-elem footprint 的 `+4×4` 项（§3.9）。
- **UB 预算**：`ubFormer` 由 host `DoElewiseTiling` 直接取 per-dtype cap 一步定（§3.4），**不由 atvoss 框架反推动态 UB cap**；cap 已被 `static_assert` 编译期固化，保证不越界。

## 4. 性能优化

### 4.1 并行策略

- **核间切分**：自写 elementwise 元素级 64 对齐分核（`DoElewiseTiling`，脱离 atvoss，§3.4）。算子为纯 elementwise，各元素独立计算、无 Reduce / 无跨核依赖（spec `determinism.partition_constraint`），天然适合按元素展平后均分多核。
- **block 维度**：`BlockDim = blockNum`（`SetBlockDim(blockNum)` 下发），`blockNum = ceilDiv(elemNum, blockFormer)`，`blockFormer = ceil64(ceilDiv(elemNum, coreNum))`；kernel 侧以 `GetBlockDim()` 动态获取，**禁止硬编码核数**（REQUIREMENTS §8.2；DESIGN_PREP §4）。
- **tile 粒度**：合轴后为 OneDim（单维 elementwise + 4 个标量输入 lr/l1/l2/lr_power 按标量语义广播），单核内按 `ubFormer` 分块线性遍历；`ubFormer` 直接取 per-dtype UB cap（fp32=3072 / fp16bf16=4096，64 对齐），`ubLoopOf*Block / ubTailOf*Block` 由 ubFormer 推导（§3.4）。
- **负载均衡**：按展平后元素总量以 `blockFormer`（64 对齐）均分各核，末核持尾 `blockTail = elemNum - (blockNum-1)*blockFormer`；`blockNum` 自然 ≤ coreNum。ubFormer 为固定大 cap tile（op 非 HBM-bound、DB 掩盖 DMA 延迟，近最优），tileLen / double-buffer 足迹核算见 §3.9/§3.10。

### 4.2 流水线设计

- **流水结构**：CopyIn（GM→UB）→ Compute（VF `__VEC_SCOPE__` 内寄存器级计算）→ CopyOut（UB→GM），三路原地输出（var/accum/linear，Stateful in-place Out0/Out1/Out2）。
- **搬运接口**：张量输入/输出统一走 `DataCopyPad`（RegBase 支持非 32B 对齐，尾块经 mask 处理，覆盖非对齐场景，REQUIREMENTS §8.2；DESIGN_PREP §4）；标量输入 lr/l1/l2/lr_power 以 `Duplicate` 载入寄存器广播，不占 tile buffer（DESIGN_PREP §3.3 / §4）。
- **double buffer**：7 路 payload tile（输入 4 + 输出 3）开 depth-2 ping-pong double-buffer（×2），4 路跨 VF fp32 carrier 单缓冲（×1），掩盖 CopyIn/CopyOut 与 Compute；per-elem 足迹（fp32 72B / fp16bf16 44B）已在 §3.9 显式核算，`ubFormer` 取固定 per-dtype cap（§3.4）。
- **精度策略**：全链 FP32 中间计算（`T=float`），输入侧 Cast U→FP32、输出侧 Cast FP32→U（bf16/fp16/fp32），保证低精度 dtype 数值稳定性（spec `math_semantics`；REQUIREMENTS §8.1）。
- **RegBase 收益点**：长计算链（GradSquare→AccumNew→Power 分解→linear 更新→sign→Abs→分支 select）在向量寄存器 `RegTensor` 内串联消解中间量，减少 UB 读写带宽；`accum^(-lr_power)` 两处最重运算（经 Ln/Exp 分解，DESIGN_PREP §3.2）与前后搬运显式编排流水掩盖；OOO 指令双发提升 Vector 单元吞吐（DESIGN_PREP §1.3）。

### 4.3 性能目标与基线

- **性能基线**：现有 arch35 DAG + `ElementwiseSch` 实现（同平台、同 shape、同 dtype），见 REQUIREMENTS §7。
- **优化目标**：RegBase 重写在功能一致前提下，端到端耗时不劣于基线，目标优于基线；本算子为带宽敏感的 elementwise 优化器算子，重点在搬运效率与流水。
- **验收门槛**：以「相对 DAG 基线加速比 ≥ 1」为最低门槛。需求未给出硬性数值指标（利用率 / 带宽 / 延迟），具体量化指标待设计 / 性能验收阶段结合 profiling 明确（REQUIREMENTS §7）。

## 5. 风险评估

### 5.1 API 风险

| 风险项 | 说明 | 状态 / 来源 |
|--------|------|-------------|
| `Power` 在 RegBase VF 不存在 | `accum^(-lr_power)` 无原生 Power API，须用 `Exp(Neg(lr_power)·Ln(accum))` 恒等分解替代（accum 为梯度平方累积项，非负，满足 Ln 定义域） | ⚠️ 已验证替代可行（Exp/Ln/Neg 均已验证，DESIGN_PREP §3.1 #1、§3.2） |
| VF 算术 / 搬运 / 转换 API | Mul/Add/Sub/Div/Muls/Adds/Duplicate/Cast 逐项在 CANN 9.0.0-beta.2 `reg_compute` 头文件核验 | ✅ 已验证（DESIGN_PREP §3.1 #2~#8、#12） |
| Compare / Select 分支 API | `Compare<float,CMPMODE::GT/LT/LE>` + `Select`（MaskReg），用于 `|linear|>l1` 分支与 sign(0)=0 双比较 | ✅ 已验证（参考算子 `fake_quant_..._gradient_regbase.h`，DESIGN_PREP §3.1 #9/#10） |
| `Abs` API | `Abs(dst,src,mask)`（另有融合 `AbsSub`），用于 linear 绝对值 | ✅ 已验证（DESIGN_PREP §3.1 #11） |
| dtype 支持 | bf16 / fp16 / fp32 三 dtype 经 kernel 内 `DTYPE_VAR` 模板参数 + FP32 中间计算统一承接，不额外拆 TilingKey | ✅ 已验证（DESIGN_PREP §2.3、spec `dtype_policy`） |
| 平台约束 | 仅 Ascend950PR / Ascend950DT（DAV_3510）；VF API 为 DAV_3510 专属 | ✅ 与 spec `platform_constraints` / REQUIREMENTS §2 一致 |

### 5.2 精度风险

| 风险项 | 说明 | 应对 |
|--------|------|------|
| Power Ln/Exp 分解精度 | Ln/Exp 分解与基线 `Vec::Power` 存在数值差异，是本算子最大功能一致性风险点（DESIGN_PREP §3.2） | 逐 dtype 用 FP32 CPU Golden 核验，差异必须落入 spec `numerical_tolerance`（bf16 rtol/atol 7.8e-3、fp16 9.8e-4、fp32 1.3e-4，metric=max_relative）；建议列为独立功能穿刺项 |
| bf16 三 dtype 一致性 | 基线 bf16 与 fp16/fp32 走不同标量分支（Duplicate/CopyIn、Mul/Muls、Add/Adds），RegBase 统一以 Duplicate/Muls 处理，须保证三 dtype 最终数值等价 | 测试中逐一验证三 dtype 功能一致（REQUIREMENTS §8.5 / §9 第 10 项；DESIGN_PREP §3.3） |
| 退化输入 Inf/NaN 传播 | `lr=0`（除以 lr）、`accum=0 且 lr_power≠0`（Ln(0)=-inf → Exp(+inf)=+inf）、grad 含 NaN/+inf 时的传播行为须与 DAG 基线逐位一致，不新增溢出保护 | 覆盖 spec `boundary_conditions`（lr=0、accum=0 且 lr_power≠0、\|linear\|==l1、sign(0)=0）与 `extreme_inputs`（NaN 传播 produces_nan、+inf matches_oracle、全零 / 全 True / 全 False mask）；与基线对齐（REQUIREMENTS §8.1 / §8.4） |
| numerical_stability | spec `numerical_stability.required=false`，无额外稳定化技巧；FP32 中间计算即为精度保障手段 | 保持全链 FP32 中间 + 末端 Cast（REQUIREMENTS §8.1） |
| 确定性 | spec `determinism.required=true`、`bitwise_reproducible=true`；elementwise 无跨核累加顺序依赖 | 各元素独立计算，多核切分不改变单元素结果（spec `determinism.partition_constraint`；REQUIREMENTS §8.3），无风险 |

### 5.3 性能风险

| 风险项 | 说明 |
|--------|------|
| 带宽敏感 | 计算链长、中间量多，若中间量落 UB 而未在 `RegTensor` 内消解，带宽收益无法兑现；须在 kernel 侧尽量寄存器内串联（DESIGN_PREP §4） |
| UB 容量 | 运行时以 `GetCoreMemSize(UB, ...)` 为准（950PR 典型 248KB），禁止硬编码；输入 4 路 + 输出 3 路 double-buffer 主导 UB 占用，tileLen 过大将挤占 double-buffer（DESIGN_PREP §4；见 §3.10 显式核算） |
| workspace | 固定 16MB 系统 workspace（`SYS_WORKSPACE=16777216`），沿用不超基线规模（REQUIREMENTS §8.2；DESIGN_PREP §4） |
| broadcast | 仅标量广播（lr/l1/l2/lr_power），标量入寄存器广播开销小；张量间不做广播（要求同形），无 tensor-tensor broadcast 性能开销（合轴后为 OneDim） |
| 尾块 / 非对齐 | RegBase 支持非 32B 对齐，尾块经 mask 处理；尾块处理不当会引入分支开销或对齐 padding（REQUIREMENTS §8.2） |
| 多 dtype | bf16/fp16/fp32 统一走 FP32 中间计算 + 末端 Cast，Cast 引入额外指令；三 dtype 共用一套 kernel 模板，无 dtype 维 TilingKey 膨胀 |

### 5.4 应对措施

- **Power 分解精度**：建立 FP32 CPU Golden（含 `|linear|>l1` 分支、sign(0)=0、var=0 分支），逐 dtype 比对 Ln/Exp 分解结果落入 spec `numerical_tolerance`；作为独立功能穿刺项优先验证。
- **三 dtype 一致性**：ST/UT 用例逐一覆盖 bf16/fp16/fp32，验证标量统一处理后三 dtype 数值等价（REQUIREMENTS §9 第 10 项）。
- **退化输入对齐**：按 spec `boundary_conditions` / `extreme_inputs` 逐条构造用例，与 DAG 基线逐位/精度对齐（NaN 传播 produces_nan、Inf matches_oracle）。
- **UB 核算**：§3.10 按 `tileLen × sizeof(dtype) × (输入4+输出3) × db系数 ≤ 可用UB` 显式核算，确保不越界。
- **性能验证**：以 profiling 采集端到端耗时，验证相对 DAG 基线加速比 ≥ 1。
- **核数动态化**：BlockDim / UB 容量全部运行时获取，禁止硬编码，保证跨 950PR / 950DT 一致。

## 6. 交付件清单

> apply_ftrl **无 aclnn 对外接口**（与 A5 基线一致，原始即无 `op_api/`），**不交付 op_api/**；验证/调用走 graph 图模式 / kernel 直调。

- `op_host/`：算子定义（`apply_ftrl_def.cpp`）、infershape、tiling（自写 elementwise 分核 `ApplyFtrlRegbaseTiling::DoElewiseTiling`，脱离 atvoss；自定义 POD `ApplyFtrlEleTiling`、TilingKey）
- `op_kernel/`：arch35 RegBase kernel（VF `__VEC_SCOPE__` 计算体，替换 atvoss DAG + `ElementwiseSch`），三路原地回写
- `op_graph/`：图模式适配（`apply_ftrl_proto.h`，`REG_OP(ApplyFtrl)`），对外调用主入口
- `tests/ut/`：Host UT
- `tests/st/`：上库 ST 用例（`arch35/` TTK kernel 直调 CSV）
- `tests/harness/`：本地直调 harness（复用 `probe/probe_full_chain/` 直调范式；三 dtype + 边界 + 退化输入 + 标量广播）
- `CMakeLists.txt`：构建配置
- `README.md`：算子说明
- `docs/TEST.md`：测试设计文档
- `docs/PLAN.md`：迭代执行计划

## 7. 迭代规划

TilingKey 数量 = 1（schMode 单值塌缩 SCH_MODE_0，≤3），iteration_count = 1（无需穿刺，DESIGN_PREP §2.3 / §7），与独立 `PLAN.md` 保持一致。

| 迭代 | 目标 | 代码开发 | UT 开发 | ST 用例 |
| --- | --- | --- | --- | --- |
| 迭代一 | 全功能实现 | 全功能 + 全 dtype（bf16/fp16/fp32）+ 边界（\|linear\|==l1、sign(0)=0、空 tensor、rank=0）+ 退化输入（lr=0、accum=0 且 lr_power≠0、NaN/Inf 传播）+ 标量广播 + Power Ln/Exp 分解精度对齐 | 全覆盖用例 | L0+L1 全覆盖 |

> Power Ln/Exp 分解为最大功能一致性风险点（DESIGN_PREP §3.2），迭代一内作为独立功能穿刺项优先用 FP32 CPU Golden 逐 dtype 核验精度。

## 8. Design Contract

> 以下章节为开发阶段的强制约束，Developer 实现必须逐条符合。

| 约束类别 | DESIGN.md 来源 |
|---------|---------------|
| Programming Model | §3.1 |
| Compute Chain | §3.5, §3.6 |
| API Constraints | §3.6, §3.7 |
| Precision Strategy | §4.2, §5.2 |
| Memory Strategy | §3.9, §3.10 |
