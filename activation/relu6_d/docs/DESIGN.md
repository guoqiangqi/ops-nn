# relu6_d 设计文档

## 修订记录

| 版本 | 修订内容 | 修订时间 | 修订人 |
| --- | --- | --- | --- |
| v1.0 | 基于 `spec.yaml`（L0 数学契约，9-stage 全 PASS）与 `REQUIREMENTS.md` v1.1（CP1 已确认）生成初始方案设计 | 2026-07-08 | spec-to-design（自动生成） |
| v1.1 | bf16 实现路径回写：原设计假设 bf16「原 dtype 直算」，迭代二开发期发现 DAV_3510 backend 拒绝 bf16 标量 clamp（`not support bf16 type cast`），bf16 改走 cast-compute 路径（bf16→Cast fp32→fp32 Maxs/Mins clamp→Cast fp32→bf16 CAST_RINT）；fp16/fp32/int32 直算路径不变。据 `INTEGRATION_REPORT.md` §4 + `issues/issue_20260708_bf16_scalar_cast_backend_reject_02.md`。数学口径 / 精度双千双万 / 4 TilingKey / dtype 矩阵 / workspace=0 / 平台单目标均不变（属实现能力 gap 同步，非方案变更）。 | 2026-07-08 | design-fix（ascendc-ops-designer） |

## 1. 概述

### 1.1 基本信息

| 项目 | 内容 |
| --- | --- |
| 算子名称 | `relu6_d` |
| 算子类别 | Elementwise |
| 范式 | Elementwise |
| 条件范式路由 | 无（`op.paradigm_routing` 未声明；单范式，无 `paradigm_groups` 组合/融合） |
| 支持数据类型 | `float16`、`float32`、`bfloat16`、`int32`（输入输出 dtype 一一对应，无类型提升/转换：`x:bfloat16→y:bfloat16`、`x:float16→y:float16`、`x:float32→y:float32`、`x:int32→y:int32`） |
| 目标芯片 | Ascend950PR / Ascend950DT（Atlas A5 训练/推理系列） |
| 目标架构 | `DAV_3510` / arch35（编译宏 `__NPU_ARCH__=3510`） |
| 编程框架 | AscendC |

### 1.2 算子功能

Relu6D（Rectified Linear Unit 6 with scale）对输入张量 `x` 逐元素执行带缩放系数的 clamp 操作：先 `max(x, 0)` 下截断消除负值，再 `min(·, 6*scale)` 上截断限制上界，输出值域为 `[0, 6*scale]`，输出的 shape 与 dtype 与输入 `x` 完全一致。当 `scale = 1.0`（默认）时，Relu6D 与标准 Relu6（固定阈值 6）等价。

算子为纯逐元素（Elementwise）运算：无 exp/指数、无 reduce/归约、无矩阵运算、无 workspace 中间缓存；不做显式 NaN 特殊处理（NaN 行为遵从底层 min/max 指令的硬件默认语义）。

### 1.3 数学公式

核心计算公式（真值源：`spec.yaml` `math_semantics.formula`）：

$$
y = \min(\max(x, 0),\ 6 \cdot \text{scale})
$$

对应 spec 表达式 `y = np.minimum(np.maximum(x, 0), 6 * scale).astype(x.dtype)`，其中 `.astype(x.dtype)` 保证输出 dtype 等于输入 dtype（无类型提升、无中间转换）。等价的分段定义（来源 REQUIREMENTS 数学公式，与上式等价）：

$$
y = \begin{cases}
0 & x \le 0 \\
x & 0 < x < 6 \cdot \text{scale} \\
6 \cdot \text{scale} & x \ge 6 \cdot \text{scale}
\end{cases}
$$

符号与参数含义：

| 符号 | 角色 | 含义 |
| --- | --- | --- |
| `x` | 输入张量 | 逐元素 clamp 到 `[0, 6*scale]`；dtype ∈ {`float16`, `float32`, `bfloat16`, `int32`}，rank 0~8，layout ND |
| `scale` | 属性 | 阈值缩放系数，`float32`，默认 `1.0`；上界阈值 = `6*scale`；Float 属性，任意有限值合法 |
| `y` | 输出张量 | shape/dtype 与 `x` 一致，值域 `[0, 6*scale]` |

> 说明：`scale ≤ 0` 时上界 `6*scale ≤ 0`，与下界 0 叠加使输出恒为 0（数学上合法的边界语义，见 `boundary_conditions`）。

### 1.4 spec.yaml 一致性映射

| spec 字段 | 设计承接位置 | 状态 | 说明 |
| --- | --- | --- | --- |
| `op.paradigm_groups` | — | 不适用 | spec 未声明该字段；单范式 Elementwise，无 fusion/combination 组合，无需承接 |
| `reduction` | — | 不适用 | spec 未声明该字段；纯逐元素运算无归约，不涉及 axis_source 对 Host Tiling / Kernel 的影响 |
| `dtype_policy.supported_combinations` | §1.1 基本信息 / §3.2 模板划分总览 / §3.4 Host 侧 Tiling 方案 | 已承接 | 4 组 dtype 一一对应（`promotion: same_as_first_input`，无提升）；§3.2 按 dtype 维度划分 4 个 TilingKey（fp16/bf16/fp32/int32） |
| `outputs[].shape_rule` / `broadcast` | §1.3 数学公式 / §2.3 运行视图 / §3.5 Kernel 侧计算方案 | 已承接 | `y.shape = x.shape`；`broadcast.kind = none`，无广播，展平为 1D 线性处理 |
| `math_semantics.formula` / `reference_oracle` | §1.2 算子功能 / §1.3 数学公式 / §3.5 Kernel 侧计算方案 / §3.6 API 映射；`reference_oracle` → §5.2 精度风险 / §7 迭代规划 | 已承接 | 公式 `min(max(x,0),6*scale)` 落地为两步 clamp（`Maxs`→`Mins`）；torch golden DAG（`clamp_min → mul → clamp_max`）作为 ST 精度 golden 口径 |
| `boundary_conditions` / `extreme_inputs` | §3.5 Kernel 侧计算方案 / §5.2 精度风险 / §7 迭代规划 | 已承接 | 边界：空 Tensor、rank=0 标量、x=0/x=6*scale 拐点、scale=0、out 空指针（`null_input`）；极值：全零/大正值饱和/大负值截断，均由 §3.5 边界处理与 ST 用例覆盖 |
| `numerical_tolerance.per_dtype` | §5.2 精度风险 | 已承接 | 双千双万商用标准：fp16/bf16 `rtol/atol=1e-3`、fp32 `=1e-4`、int32 `bitwise_equal`；clamp 精确，零通过风险 |
| `determinism` | §4.2 流水线设计 / §5.2 精度风险 | 已承接 | `required=true`、`accumulation_order=none`、`bitwise_reproducible=true`；纯逐元素无累加，天然确定性 |

## 2. 架构设计

Relu6D 为纯逐元素 clamp 算子（`y = min(max(x, 0), 6*scale)`），命中 Elementwise 单范式，落地 **RegBase（SIMD-Regbase）路线**，目标架构 **DAV_3510（arch35）单目标**（无 arch22/arch32 扩展位）。整体采用 `op_api` / `op_host` / `op_kernel` / `op_graph` 四模块结构：Kernel 走 RegBase VF 通路的 EleWise 1D 模板，按 dtype 分两类 compute 路径 —— **fp16/fp32/int32 原 dtype 直算**（`Maxs`→`Mins` 两步 clamp，不升精度、无 FP32 中间量）；**bf16 走 cast-compute 路径**（升 fp32 clamp 后降回 bf16，因 DAV_3510 backend 不支持 bf16 标量 clamp，见 §3.2 Step 2 / §3.5，据 `issue_02`），fp32 中间量在向量寄存器承载，UB 结构与直算路径同构、无 workspace；对外交付主通路为 GE IR 图模式，`aclnn` 降级为 aclnn_inner（仅内部 UT/ST 精度验收，不上库）。

### 2.1 逻辑视图

四模块职责与核心文件（文件名遵循 registry-invoke 工程命名约定）：

| 模块 | 职责 | 核心文件（代表性） | 交付定位 |
| --- | --- | --- | --- |
| `op_graph` | GE IR 原型 `Relu6D` 定义：`INPUT(x)` / `OUTPUT(y)` / `ATTR(scale, Float, 1.0)`，`RealNumberType()` 上取本算子 dtype 子集，支持动态 shape | `relu6_d_proto.cpp` | **对外交付（上库）主通路** |
| `op_api` | aclnn L2 两段式接口（`aclnnRelu6DGetWorkspaceSize` + `aclnnRelu6D`）与 L0 kernel launch 适配 | `aclnn_relu6_d.h` / `aclnn_relu6_d.cpp` | **aclnn_inner（内部 UT/ST 验收，不上库）** |
| `op_host` | OpDef 注册（x / y / scale）、InferShape（`y.shape = x.shape`）、InferDataType（`y.dtype = x.dtype`）、Tiling（TilingKey/TilingData 计算，`workspaceSize = 0`） | `relu6_d_def.cpp`、`relu6_d_tiling.h` / `relu6_d_tiling.cpp` | 主机侧交付件 |
| `op_kernel` | RegBase VF EleWise 1D kernel：Init/Process、两步 clamp（`max(x,0)`→`min(·,6*scale)`），按 dtype 分派 fp16/fp32/int32 原 dtype 直算与 bf16 cast-compute（升 fp32），DAV_3510 单目标 | `relu6_d.cpp`（入口）、`arch35/`（DAV_3510 实现） | 设备侧交付件 |

**输入 / 输出一致性（对齐 spec.yaml）**：单输入 `x`、单输出 `y`、单属性 `scale`。`x` dtype ∈ {float16, float32, bfloat16, int32}，rank_range `[0, 8]`，layout ND；`y.shape = x.shape`、`y.dtype = x.dtype`（`broadcast.kind = none`，无广播、无类型提升，`dtype_policy.promotion = same_as_first_input`）。aclnn 接口输出参数 `out` 映射公式输出 `y`。

**ACLNN 接口参数（来源 REQUIREMENTS 接口定义）**：

```cpp
aclnnStatus aclnnRelu6DGetWorkspaceSize(
    const aclTensor *x,          // 输入 x；dtype ∈ {FLOAT16, FLOAT, INT32, BFLOAT16}, ND
    double           scale,      // 属性 scale；阈值 = 6*scale，默认语义值 1.0
    aclTensor       *out,        // 输出 y；dtype/shape 与 x 一致
    uint64_t        *workspaceSize,  // 返回 workspace 大小（本算子预期 0）
    aclOpExecutor  **executor);
aclnnStatus aclnnRelu6D(
    void *workspace, uint64_t workspaceSize, aclOpExecutor *executor, aclrtStream stream);
```

**ACLNN 接口生成路径**：ACLNNTYPE = `aclnn_exclude`（模板默认推荐，手写 L2 + L0）。`op_api/` 下 L2 两段式接口与 L0 kernel launch 适配全部手写交付，无构建系统自动生成部分。选择依据：aclnn 定位为 aclnn_inner（内部验收接口），且带自定义 `scale`（`double`）属性入参，手写可精确控制签名与 `6*scale` 阈值下发。

### 2.2 开发视图

目标架构为 DAV_3510（`__NPU_ARCH__=3510`，arch35）单目标，`op_kernel` 下仅保留 `arch35/` 子目录，不含 `arch22`/`arch32` 分支（REQUIREMENTS CP1 结论：不扩展 A2/A3，不新增 arch32/DAV_2201）。

```text
operators/relu6_d/
├── CMakeLists.txt
├── README.md
├── op_api/            # aclnn_inner L2+L0 手写接口（内部 UT/ST 验收，不上库）
├── op_host/           # OpDef 注册 + InferShape/InferDataType + Tiling
├── op_kernel/         # RegBase VF EleWise 1D kernel（fp16/fp32/int32 直算 + bf16 cast-compute）
│   └── arch35/        # DAV_3510 单目标实现（无 arch22/arch32 分支）
├── op_graph/          # GE IR 原型 Relu6D（对外交付上库主通路）
├── docs/              # spec.yaml / REQUIREMENTS.md / DESIGN.md / PLAN.md
└── tests/
    ├── ut/            # 单元测试
    └── st/            # 系统测试（经 aclnn_inner 做双千双万精度验收）
```

### 2.3 运行视图

运行期为单核内「搬入 → 两步 clamp → 搬出」的一趟数据流；多核间按 Host 下发的 TilingData 切分（TilingKey/模板划分见 §3.2 / §3.4，本节不重复）。

**数据流**：

```text
GM[x] --DataCopyPad--> UB(VECIN) --Reg::Maxs(·,0)--> UB --Reg::Mins(·,6*scale)--> UB(VECOUT) --DataCopyPad--> GM[y]
```

1. **GM 输入读取**：当前核按 blockFormer 偏移（`blockFormer * GetBlockIdx()`）定位本核数据区间，用 `DataCopyPad` 将 `x` 分块搬入 UB（尾块 / 非 32B 对齐安全）；对齐块可用 `DataCopy`。
2. **UB / L1 / workspace 使用**：
   - **UB**：单输入 `x` + 单输出 `y` 队列，double buffer 流水；**fp16/fp32/int32 原 dtype 直算，无 FP32 中间 Buffer；bf16 走 cast-compute 路径，fp32 cast 中间量在向量寄存器（`RegTensor<float>`）承载，UB 仍按 bf16(2B) 收发、与直算路径同构、不新增 UB Buffer**；ubFormer 按 256B 对齐（alignFactor：fp16/bf16 = 128、fp32/int32 = 64）。fp16/fp32/int32 两步 clamp 在同一 UB 块内串联（`Maxs` 输出喂 `Mins`，支持 `dst==src` 原地）；bf16 在寄存器内 Cast→clamp→Cast，均不引入额外 UB 中间 Buffer。
   - **L1 / L0C**：不使用（纯 Vector，不涉及 Cube）。
   - **workspace**：**0**（逐元素运算无中间缓存，`workspaceSize` 预期 0）。
3. **计算步骤**（RegBase VF 通路，`AscendC::Reg::*`，别名 `AscendC::MicroAPI::*`）：
   - Step 1：`Reg::Maxs(·, 0)` —— 下截断，负值归 0。
   - Step 2：`Reg::Mins(·, 6*scale)` —— 上截断，超阈值归 `6*scale`；阈值 `6*scale` 由 Host 计算后按 kernel dtype `T` 以标量形式下发。
4. **GM 输出写回**：计算结果用 `DataCopyPad` 写回 GM 的 `y`（`y.shape = x.shape`）。

**边界场景运行期数据流覆盖**（均不引入独立数据流分支）：

| 场景 | 运行期数据流行为 | 来源 |
| --- | --- | --- |
| 空 Tensor（0 元素） | 由 Host 侧 `blockNum` 守卫短路，不发起 GM 读 / 写；输出为同 shape 空 Tensor | DESIGN_PREP §2.1 / REQUIREMENTS 边界情况 |
| rank=0 标量 | 展平为 `dim0 = 1`，走同一 1D 搬运 + clamp 路径 | DESIGN_PREP §2.1 |
| `x=0` / `x=6*scale` 拐点 | 由 clamp（`Maxs`/`Mins`）数值语义天然覆盖，无特殊处理 | DESIGN_PREP §2.1 |
| `scale=0` | 上界阈值 `6*scale=0`，`min(max(x,0), 0)` 使输出恒为 0 | REQUIREMENTS 约束与限制 |
| `scale<0` | 上界 `6*scale<0`，`Mins` 标量按 `T` 表示下发，输出 = `6*scale`（负值） | DESIGN_PREP §3 API 验证记录 |

### 2.4 用户视图

按 REQUIREMENTS「调用方式」CP1 已确认定位，仅提供以下两条已承诺入口，不承诺需求未要求的调用方式。

**GE 图模式调用（对外交付上库主通路）**：通过 GE IR 原型 `Relu6D` 构图调用，输入 `x`、输出 `y`、属性 `scale`（Float，默认 `1.0`，阈值 `6*scale`），支持动态 shape。此为本算子对外交付上库通路。

**ACLNN 调用（aclnn_inner，仅内部 UT/ST 精度验收，不对外上库）**：两段式接口——

1. `aclnnRelu6DGetWorkspaceSize(x, scale, out, &workspaceSize, &executor)`：计算 workspace（本算子预期 `workspaceSize = 0`）。
2. `aclnnRelu6D(workspace, workspaceSize, executor, stream)`：执行计算。

约束：`out` dtype/shape 与 `x` 一致（无提升、无广播）；支持空 Tensor（0 元素 → 输出同 shape 空 Tensor）；`out` **不支持空指针**（对应 spec `error_codes.null_input`）。该接口仅供内部精度验收调用。

**不提供的调用入口**（需求未承诺，不写入）：torch_npu 单算子（历史无 op-plugin 适配，需求未要求）、torch.compile 入图（需求未要求）。

## 3. 实现方案

Relu6D 为纯逐元素 clamp 算子（`y = min(max(x, 0), 6*scale)`），本章承接 DESIGN_PREP 的路线/模板/API/UB 前置结论落地实现方案：RegBase（SIMD-Regbase）路线、DAV_3510（arch35）单目标、EleWise 1D 模板，核心计算为两步 clamp（`Maxs(·, 0)` → `Mins(·, 6*scale)`），`6*scale` 阈值经 Host（Tiling）计算后下发。按 dtype 分两类 compute 路径（迭代二开发期定型，据 `INTEGRATION_REPORT.md` §4 + `issue_02`）：

- **fp16 / fp32 / int32 —— 原 dtype 直算**：`T` 标量直接喂 `Reg::Maxs`/`Reg::Mins`，不升精度、无 FP32 中间量、无 workspace。
- **bf16 —— cast-compute 路径**：DAV_3510 bisheng backend 不支持 bf16 标量 clamp（运行时 `float→bf16` 标量 cast 与 `vmaxs/vmins` bf16 标量物化均报 `not support bf16 type cast`），故 bf16 升 fp32 直算 —— `Cast bf16→fp32 → fp32 Maxs/Mins（float 标量）→ Cast fp32→bf16（CAST_RINT）`。fp32 cast 中间量承载于向量寄存器（`RegTensor<float>`），UB 仍按 bf16(2B) 收发、与直算路径同构、无 workspace（详见 §3.5 / §3.9）。

两类路径共享同一份 1D EleWise tiling 结构与 TilingKey 划分（§3.2），仅 compute 内核不同。TilingKey 与 Tiling 结构在 §3.2 单一承接（§2.3 运行视图不重复）。

### 3.1 技术路径决策

**选型结论：RegBase（SIMD-Regbase）**。直接承接 DESIGN_PREP §1 路线决策，不重新决策。

| 决策项 | 结论 | 依据（DESIGN_PREP §1 / REQUIREMENTS CP1） |
| --- | --- | --- |
| 目标芯片 | Ascend950（Ascend950PR / Ascend950DT，Atlas A5 训练/推理系列） | spec `platform_constraints.supported_chips=[Ascend950PR, Ascend950DT]`；REQUIREMENTS 芯片类型 CP1 结论 #1 |
| 目标架构（NpuArch） | `DAV_3510`（arch35） | npu-arch 产品映射：SocVersion `ASCEND950` → `DAV_3510` |
| 编译宏 | `__NPU_ARCH__=3510`（`DAV_3510`），算子仓目录简写 `arch35` | npu-arch（archXX = DAV 编号前两位） |
| 触发条件 | npu-arch 归一化结果 = `DAV_3510` | 决策树 Step 2：归一化 = `DAV_3510` → 路线固定 RegBase |
| 最终路线 | **RegBase（SIMD-Regbase）** | 决策树 Step 2 命中；非通用 SIMD / MemBase 路线 |
| 选择依据 | Ascend950 唯一目标，归一化落在 `DAV_3510`，决策树强制 RegBase；CP1「不扩展 A2/A3、不新增 arch32/DAV_2201 分支」→ 单目标 arch35，无多 arch 扩展位 | REQUIREMENTS 芯片类型 CP1 结论 #1/#2 |

**架构约束（落地强约束，供后续开发遵循）**：

- 计算走 RegBase VF 通路：`AscendC::Reg::*`（源码常见别名 `AscendC::MicroAPI::*`，`namespace MicroAPI = Reg` 定义于 `.../asc/impl/basic_api/kernel_macros.h:141`）。
- 运行时架构、核数、UB 容量一律用 `PlatformAscendC` 接口获取，**禁止硬编码**：`GetCurNpuArch()`（返回 `DAV_3510`）、`GetCoreNumAiv()`、`GetCoreMemSize(CoreMemType::UB, size)`；kernel 侧核内定位用 `GetBlockIdx()` / `GetBlockDim()`。
- `op_kernel` 仅保留 `arch35/` 单目标实现，未采用的通用 SIMD / MemBase 路线不适用本算子，不覆盖最终 RegBase 结论。

### 3.2 模板划分总览

命中 paradigm = **Elementwise**（spec `op.paradigms=[Elementwise]`，无 `paradigm_groups`/`paradigm_routing`，单范式无组合/融合分区）。因此**无「范式分区」列**，全部落到单一 Kernel 模板架构。

**模板架构（唯一）**：EleWise 标准 1D 模板（RegBase VF）——多核切分（blockFormer / blockNum）+ UB 切分（ubFormer / ubLoop / 首尾 block）+ Compute 两步 clamp（`max(x, 0)` → `min(·, 6*scale)`，compute 内核按 dtype 分派：fp16/fp32/int32 原 dtype 直算、bf16 cast-compute 升 fp32）。场景判定依据 `elewise/patterns.md`：

- **Step 1（Shape）**：spec `broadcast.kind=none`、`y.shape=x.shape`，输入输出 shape 完全相同 → EleWise，展平为 1D 线性处理（`dim0` = 全维乘积）。
- **Step 2（dtype × 运算）**：运算为 `Maxs` / `Mins`（clamp 标量运算），**非** Add/Sub 累加链路。**fp16/fp32/int32 走原 dtype 直算分支**（不升精度、不引入 FP32 中间 Buffer）。**bf16 例外 —— 走 cast-compute 分支**：DAV_3510 bisheng backend 不支持 bf16 标量 clamp（`fatal error: error in backend: not support bf16 type cast`，运行时 `float→bf16` 标量 cast 与 `vmaxs/vmins` bf16 标量物化均触发），故 bf16 升 fp32 clamp、边界降回 bf16（据 `issues/issue_20260708_bf16_scalar_cast_backend_reject_02.md`，与同仓已上库 bf16 VF 算子 `fused_mul_add_n_half`/`nan_to_num` 及 RegBase 最佳实践「raise precision early, lower precision late」一致）。此升精度仅发生在 compute 通路的向量寄存器内（fp32 中间量不落 UB），故 `elewise/tiling.md §六`（FP16/BF16 升精度 **UB 预算**）对 4 类 dtype 的 UB 结构仍**不适用**（UB 均按原 dtype 收发，见 §3.9/§3.10）。

**TilingKey 划分（单一维度 = dtype，4 键与 dtype 一一对应）**：

| TilingKey | dtype | elemBytes | alignFactor（256B/elemBytes） | 触发条件 | dtype 覆盖 | shape / layout 覆盖 | 该键存在的原因 |
| --- | --- | :---: | :---: | --- | --- | --- | --- |
| `KEY_FP16` | float16 | 2 | 128 | Host 读 `x.dtype == float16` | float16 | rank 0~8，layout ND，`y.shape=x.shape` | 2B 元素宽 → 独立 `alignFactor`/`ubFormer`；模板参数 `T=half`、阈值按 `half` 标量 |
| `KEY_BF16` | bfloat16 | 2 | 128 | Host 读 `x.dtype == bfloat16` | bfloat16 | 同上 | 2B 元素宽（同 fp16 的 `alignFactor`/`ubFormer`），`T=bfloat16_t`；**Compute 非直算 —— cast bf16→fp32→clamp→bf16**（fp32 clamp，float 标量阈值，CAST_RINT 降回 bf16；backend 不支持 bf16 标量 clamp，见 §3.2 Step 2 / §3.5，据 `issue_02`） |
| `KEY_FP32` | float32 | 4 | 64 | Host 读 `x.dtype == float32` | float32 | 同上 | 4B 元素宽 → 独立 `alignFactor`/`ubFormer`；`T=float`；阈值按 `float` 标量 |
| `KEY_INT32` | int32 | 4 | 64 | Host 读 `x.dtype == int32` | int32 | 同上 | 4B 元素宽；`T=int32_t`；阈值按 `int32_t` 标量（`static_cast`，与 spec `.astype(x.dtype)` 一致） |

**划分说明（对齐 spec `dtype_policy.supported_combinations` 与 `broadcast.kind=none`）**：

- 4 个 TilingKey 共享同一份 1D EleWise tiling 结构（多核 / UB 切分、`ubFormer`/`blockFormer` 对齐、UB 收发按原 dtype），差异在 dtype 模板参数 `T`（fp16/bf16 = 2B、int32/fp32 = 4B，影响 `alignFactor` 与 `ubFormer`）与 **Compute 内核**：`KEY_FP16`/`KEY_FP32`/`KEY_INT32` 为 `Maxs→Mins` 原 dtype 直算（`T` 标量阈值）；`KEY_BF16` 为 cast-compute（bf16→fp32 clamp→bf16，float 标量阈值，fp32 中间量在向量寄存器、不落 UB，见 §3.2 Step 2）。dtype 一一对应输出（`y.dtype = x.dtype`，无提升、无混合精度），输出精度均满足 §5.2 双千双万标准。
- **boundary case 不新增 TilingKey**（与 spec `shape_constraints`/REQUIREMENTS 边界一致）：空 Tensor（0 元素）由 Host `blockNum` 守卫短路；rank=0 标量展平为 `dim0=1` 走同一 1D 路径；`x=0` / `x=6*scale` 拐点与 `scale=0` / `scale<0` 边界由 clamp 数值语义天然覆盖。
- 本表为 §2.3 运行视图未展开的 TilingKey 单一承接处。

### 3.3 TilingData 结构体

按 `elewise/tiling.md §四` 最小可执行 Tiling 模板扩展一个上界阈值字段，支撑模板选择、shape 推导、tile 大小、循环次数、边界处理与 UB 规划；workspace 恒为 0（无字段需求）。

```cpp
// registry-invoke 工程约定的 TilingData 结构（不使用废弃宏 BEGIN_TILING_DATA_DEF）
struct Relu6DTilingData {
    int64_t dim0;                 // 展平元素总数 = ∏(x.shape)；rank=0 → 1，空 Tensor → 0
    int32_t coreNum;              // 求 blockFormer 的除数 = min(按 4KB 阈值算得核数, GetCoreNumAiv())；非最终工作核数，恒 ≥ blockNum
    int64_t blockFormer;          // 每核基础元素数（对齐到 512 元素 ELEM_ALIGN_FACTOR）
    int64_t blockNum;             // 真正发起 GM 读写的工作核数 = ⌈dim0/blockFormer⌉（kernel 守卫 GetBlockIdx() >= blockNum 短路）；恒 ≤ coreNum，空 Tensor → 0
    int64_t ubFormer;             // 每个 UB 块基础元素数（对齐到 256B）
    int64_t ubLoopOfFormerBlock;  // 首 block 的 UB 循环次数
    int64_t ubTailOfFormerBlock;  // 首 block 尾部元素数
    int64_t ubLoopOfTailBlock;    // 尾 block 的 UB 循环次数
    int64_t ubTailOfTailBlock;    // 尾 block 尾部元素数
    float   upperThreshold;       // 上界阈值 = 6 * scale（Host 计算，float 载体；kernel 侧按 T 转标量）
};
```

字段职责映射：

| 字段 | 支撑用途 | 来源 / 计算约束 |
| --- | --- | --- |
| `dim0` | shape 推导 + 多核/UB 切分基数 | `x.shape` 全维乘积（spec `y.shape=x.shape`）；rank=0 → 1，空 Tensor → 0 |
| `coreNum` / `blockFormer` / `blockNum` | 多核切分 | `elewise/tiling.md §一`；`coreNum` = 求 `blockFormer` 的除数（上限 `GetCoreNumAiv()`，非工作核数），`blockNum` = 真正发起 GM 读写的工作核数（`=⌈dim0/blockFormer⌉`，恒 ≤ `coreNum`） |
| `ubFormer` / `ubLoop*` / `ubTail*` | UB 切分与首/尾 block 循环 | `elewise/tiling.md §二/§三`；`ubFormer` 按 256B 对齐 |
| `upperThreshold` | 上截断阈值下发 | `= 6 * scale`（Host 计算）；kernel 侧按 `T` 转标量传入 `Mins` |

> workspace = 0：spec/REQUIREMENTS 资源约束「无中间缓存，`workspaceSize` 预期 0」，TilingData 不设 workspace 字段。fp16/fp32/int32 原 dtype 直算无 FP32 中间 Buffer；bf16 cast-compute 的 fp32 中间量在向量寄存器承载、不落 UB/workspace，UB 仍按原 dtype(2B) 收发，故 TilingData 无 workspace/中间 Buffer 相关字段（`elewise/tiling.md §六` 的 UB 升精度预算不适用）。TilingData 已含 fp32 载体 `upperThreshold`（=`6*scale`），bf16 路径直接复用该 fp32 阈值下发。

### 3.4 Host 侧 Tiling 方案

Host 侧（`op_host` 的 InferShape / InferDataType / Tiling）读取输入 shape、dtype 与属性 `scale`，计算 TilingKey、TilingData 与 workspace。shape / dtype 规则直接对应 spec.yaml。

**Step 1 — shape / dtype 读取与推导（直接对应 spec.yaml）**：

- InferShape：`y.shape = x.shape`（spec `outputs[y].shape_rule: y.shape = x.shape`；`broadcast.kind=none`）。
- InferDataType：`y.dtype = x.dtype`（spec `outputs[y].dtype_rule: y.dtype = x.dtype`；`dtype_policy.promotion=same_as_first_input`）。
- `dim0 = ∏(x.shape)`（rank 0~8，spec `shape_constraints.global_constraints: rank(x) <= 8`）；rank=0 标量 → `dim0=1`；空 Tensor（任一维为 0）→ `dim0=0`。

**Step 2 — TilingKey 选择（模板参数 + `ASCENDC_TPL_SEL_PARAM`，不使用废弃 `TILING_KEY_IS`）**：

按 `x.dtype` 映射到 4 个 TilingKey（§3.2）：`float16→KEY_FP16`、`bfloat16→KEY_BF16`、`float32→KEY_FP32`、`int32→KEY_INT32`。TilingKey 编码 dtype 维度，经 `ASCENDC_TPL_SEL_PARAM` 选择 kernel 模板参数 `T`（`half` / `bfloat16_t` / `float` / `int32_t`）与对应 `elemBytes`（2/2/4/4）、`alignFactor`（256/elemBytes = 128/128/64/64）。

**Step 3 — 阈值计算与下发**：

- `upperThreshold = 6.0f * scale`（`scale` 为 Float 属性，spec `attributes[scale].type=float32`，默认 `1.0`；aclnn 入参为 `double`，Host 计算后以 `float` 载体写入 TilingData）。
- `scale=0` → `upperThreshold=0`；`scale<0` → `upperThreshold<0`（真值源语义，输出=6*scale 负值）。kernel 侧按 `T` 转标量（int32 经 `static_cast<int32_t>` 截断，与 spec `formula` 的 `.astype(x.dtype)` 一致）。

**Step 4 — TilingData 计算（`elewise/tiling.md §一/§二`，常量禁止用硬编码核数替代）**：

```text
常量：MIN_TILING_BITS = 32768 (bits, 每核≥4KB)、ELEM_ALIGN_FACTOR = 512 (元素)、ALIGN_256 = 256 (B)
minDtypeBits = elemBytes * 8

# 空 Tensor 早退守卫（dim0=0）：先短路，避免下方 blockFormer/blockNum 除零；与 Step 5 空 Tensor 声明衔接
if (dim0 == 0) { coreNum = 0; blockFormer = 0; blockNum = 0; /* ub* 切分字段一并置 0 */ return; }

# 多核切分（核数动态取 GetCoreNumAiv()，禁止写死）
# coreNum = 求 blockFormer 的除数（上限 GetCoreNumAiv()，非工作核数）；blockNum = 真正发起 GM 读写的工作核数
coreNum     = (dim0 * minDtypeBits + MIN_TILING_BITS - 1) / MIN_TILING_BITS
coreNum     = min(coreNum, GetCoreNumAiv())
blockFormer = ((dim0 + coreNum - 1)/coreNum + ELEM_ALIGN_FACTOR - 1)/ELEM_ALIGN_FACTOR * ELEM_ALIGN_FACTOR
blockNum    = (dim0 + blockFormer - 1) / blockFormer      # 恒 ≤ coreNum（blockFormer 已 512 元素上取整）

# UB 切分（ubSize 动态取 GetCoreMemSize(CoreMemType::UB, ubSize)；bufferNum = double-buffer in/out 并发数）
bufferDivisor = bufferNum * elemBytes          # byte 量纲：bufferNum × elemBytes(B)（UB 按原 dtype 收发，bf16 亦 2B；tiling.md §二）
maxElemNum    = (ubSize - extraSize) / bufferDivisor      # 注①：byte÷(B/elem)=elem；刻意省去 tiling.md §二/§四 字面 ×8
alignFactor   = ALIGN_256 / elemBytes          # 注②：=256/elemBytes（fp16/bf16=128、fp32/int32=64），采信 §二/§五 非 §四
ubFormer      = (maxElemNum / alignFactor) * alignFactor

# 首/尾 block 循环次数与尾部
ubLoopOfFormerBlock = (blockFormer + ubFormer - 1) / ubFormer
ubTailOfFormerBlock = blockFormer - (ubLoopOfFormerBlock - 1) * ubFormer
blockTail           = dim0 - (blockNum - 1) * blockFormer
ubLoopOfTailBlock   = (blockTail + ubFormer - 1) / ubFormer
ubTailOfTailBlock   = blockTail - (ubLoopOfTailBlock - 1) * ubFormer
```

> **注①（`maxElemNum` 背离 tiling.md 字面 `×8`）**：`elewise/tiling.md §二/§四` 字面写作 `maxElemNum = (ubSize − extraSize) * 8 / bufferDivisor`（含 `×8`）。本设计**刻意背离该 `×8`**：`bufferDivisor` 已按 byte 量纲（`bufferNum × elemBytes` 字节），`maxElemNum = byte ÷ (B/elem) = elem` 量纲自洽，无需再乘 8；tiling.md 侧的 `×8` 系分子转 bit、分母仍为 byte 的 **bit/byte 量纲笔误**（照它算 `ubFormer` 放大 8×、UB 溢出约 8×至 1984 KB）。本设计以 byte 量纲为准，UB 预算 §3.10 已交叉验证 fp16=31744 / fp32=15872、totalUB=253952 B=248 KB 恰不溢出。**严禁按 tiling.md 字面 `×8` 回改本公式。**
>
> **注②（`alignFactor` 追溯断点）**：`alignFactor` 采信 `tiling.md §二`（`REPEAT_BYTES*8/minDtypeBits = 256/elemBytes`）与 `§五`（「`256/elemBytes`，FP32=64」），得 fp16/bf16=128、fp32/int32=64（量纲：`256B ÷ elemBytes` = 元素数）。§3.3 声称承接的「`§四` 最小可执行模板」line 151 却写作 `ALIGN_256*8/elemBytes`（fp32 得 512），与 `§二/§五` **自相矛盾**——此为 `§四` 同族 `×8` 笔误（512 元素 ×4B=2048B 对齐，已非文档标称的「256B 对齐」）。**本设计取 `§二/§五` 正确值（256/elemBytes），不采用 `§四` line 151；读者若以 `§四` 字面为准会得错误对齐粒度并令 `ubFormer` 8× 膨胀。**

**Step 5 — workspace 与边界守卫**：

- `workspaceSize = 0`（spec/REQUIREMENTS 无中间缓存）。
- 空 Tensor（`dim0=0`）：`coreNum`/`blockNum` 短路为 0，kernel 侧据此不发起 GM 读写，输出为同 shape 空 Tensor（REQUIREMENTS 边界：支持空 Tensor）。
- `out` 空指针：由 aclnn / Host 校验返回错误（spec `error_codes.null_input`），不进入 Tiling 主路径。

### 3.5 Kernel 侧计算方案

Kernel 位于 `op_kernel/arch35/`，RegBase VF EleWise 1D 模板，按 dtype 模板参数 `T` 实例化，`ProcessTile` 内以 `if constexpr (IsSameType<T, bfloat16_t>)` 分派两类 compute 路径（fp16/fp32/int32 原 dtype 直算 `Relu6DVF<T>`；bf16 cast-compute `Relu6DVFBf16`）。算法步骤足够具体以直接实现。

**模板实例化**：

```cpp
template <typename T>   // T ∈ {half, bfloat16_t, float, int32_t}，由 TilingKey 经 ASCENDC_TPL_SEL_PARAM 选定
class KernelRelu6D {
public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const Relu6DTilingData& t);
    __aicore__ inline void Process();
private:
    __aicore__ inline void ProcessTile(int64_t ubOffset, int64_t len);
    // GlobalTensor<T> xGm_, yGm_; TQue<VECIN> inQue_; TQue<VECOUT> outQue_;
    // int64_t coreOffset_, loopNum_, tailNum_, ubFormer_; T lowerBound_ = (T)0; T upperThr_;
};
```

**Init**：

1. 解析 `Relu6DTilingData`（`dim0` / `coreNum` / `blockFormer` / `blockNum` / `ubFormer` / `ubLoop*` / `ubTail*` / `upperThreshold`）。
2. `blockIdx = GetBlockIdx()`；本核 GM **元素**偏移 `coreOffset_ = blockFormer * blockIdx`（元素数）。**背离说明**：`elewise/tiling.md §一` 的 `CalcBlockOffset` 返回 `blockFormer * GetBlockIdx() * sizeof(DataType)`（**字节**偏移，适用于裸 `GM_ADDR` 指针字节寻址）；本设计 `coreOffset_` 为**元素偏移**，刻意丢弃 `* sizeof(DataType)`，因下方以 `xGm_[coreOffset_ + ubOffset]` 按元素索引 `GlobalTensor<T>`（`operator[]` 单位为元素）。若照搬 §一 字节偏移作元素下标会再乘一次 `sizeof(T)` 造成越界，故此处**不采用** §一 的 `CalcBlockOffset` 字节量纲。
3. 判定 `isLastBlock = (blockIdx == blockNum - 1)`，据此选取本核循环参数：`loopNum_ = isLastBlock ? ubLoopOfTailBlock : ubLoopOfFormerBlock`，`tailNum_ = isLastBlock ? ubTailOfTailBlock : ubTailOfFormerBlock`。
4. 设置 `GlobalTensor<T> xGm_ / yGm_`；`InitBuffer` 分配 `inQue_`（VECIN）与 `outQue_`（VECOUT），块大小 `ubFormer * sizeof(T)`，double buffer。
5. 阈值标量（按 compute 路径分派，`if constexpr (IsSameType<T, bfloat16_t>)`）：
   - **fp16 / fp32 / int32（直算）**：`lowerBound_ = (T)0`；`upperThr_ = static_cast<T>(upperThreshold)`（int32 截断向零，与 spec `.astype` 一致；fp16/fp32 为对应浮点标量）。
   - **bf16（cast-compute）**：**不做** `float→bf16` 标量 cast（backend 报 `not support bf16 type cast`），仅保留 fp32 载体 `upperThrF_ = upperThreshold`（=`6*scale`），下界固定 `0.0f`；`Maxs`/`Mins` 在 fp32 通路用 float 标量，故 bf16 路径不引用 `upperThr_`（据 `issue_02`）。

**Process（主循环 + 尾块）**：

```cpp
__aicore__ inline void Process() {
    if (GetBlockIdx() >= blockNum) { return; }         // 空 Tensor / 冗余核守卫（blockNum=0 时全部短路）
    int64_t offset = 0;
    for (int64_t i = 0; i < loopNum_ - 1; ++i) {        // 完整 UB 块
        ProcessTile(offset, ubFormer_);
        offset += ubFormer_;
    }
    ProcessTile(offset, tailNum_);                       // 最后一个（可能不完整）UB 块
}
```

**ProcessTile（搬入 → 两步 clamp → 搬出；compute 按 dtype 分派）**：搬入 / 搬出对全 4 dtype 一致（`DataCopyPad`，UB 按原 dtype 收发）；compute 以 `if constexpr` 分两条路径。

*路径 A —— fp16 / fp32 / int32 原 dtype 直算*（Maxs 为 VECIN→VECOUT，Mins 原地）：

```cpp
__aicore__ inline void ProcessTile(int64_t ubOffset, int64_t len) {
    LocalTensor<T> xLocal = inQue_.AllocTensor<T>();
    DataCopyPad(xLocal, xGm_[coreOffset_ + ubOffset], /*len 非对齐安全*/ ...);   // GM → UB(VECIN)
    inQue_.EnQue(xLocal);  xLocal = inQue_.DeQue<T>();

    LocalTensor<T> yLocal = outQue_.AllocTensor<T>();
    // RegBase VF 两步 clamp：Step 1 Maxs 为 VECIN→VECOUT（dst=yLocal ≠ src=xLocal，非原地）；
    // Step 2 Mins 于 VECOUT 原地（dst==src==yLocal）；Maxs 输出直接喂 Mins，不引入额外中间 Buffer
    AscendC::Reg::Maxs(yLocal, xLocal, lowerBound_);     // Step 1：下截断 max(x, 0)，xLocal(VECIN) → yLocal(VECOUT)
    AscendC::Reg::Mins(yLocal, yLocal, upperThr_);       // Step 2：上截断 min(·, 6*scale)，yLocal 原地
    outQue_.EnQue(yLocal);  inQue_.FreeTensor(xLocal);

    yLocal = outQue_.DeQue<T>();
    DataCopyPad(yGm_[coreOffset_ + ubOffset], yLocal, /*len*/ ...);              // UB(VECOUT) → GM
    outQue_.FreeTensor(yLocal);
}
```

*路径 B —— bf16 cast-compute*（`T=bfloat16_t`，据 `issue_02`）：DAV_3510 backend 不支持 bf16 标量 clamp，故 compute 段升 fp32 直算，UB 收发仍按 bf16(2B)。仅 compute 段与路径 A 不同（搬入/搬出/队列结构一致）：

```cpp
// Compute 段（bf16 分支，替换路径 A 的 Reg::Maxs/Mins 两行）：
//   载 bf16(2B) → widen fp32 → fp32 两步 clamp（float 标量）→ narrow bf16(CAST_RINT) → 存 bf16(2B)
RegTensor<bfloat16_t> srcRegB, dstRegB;   RegTensor<float> regF;
MicroAPI::DataCopy<bfloat16_t, LoadDist::DIST_UNPACK_B16>(srcRegB, xLocalPhyAddr);
MicroAPI::Cast<float, bfloat16_t, g_relu6dCastWiden>(regF, srcRegB, mask);   // bf16 → fp32（无舍入）
MicroAPI::Maxs(regF, regF, 0.0f, mask);          // Step 1：max(x, 0)（float 标量）
MicroAPI::Mins(regF, regF, upperThrF_, mask);    // Step 2：min(·, 6*scale)（float 标量 = 6*scale）
MicroAPI::Cast<bfloat16_t, float, g_relu6dCastNarrow>(dstRegB, regF, mask);  // fp32 → bf16（CAST_RINT，唯一一次降精度）
MicroAPI::DataCopy<bfloat16_t, StoreDist::DIST_PACK_B32>(yLocalPhyAddr, dstRegB, mask);
// 注：bf16 lane 宽以 fp32 为准（GetVecLen()/sizeof(float)），unpack 后 bf16 占 fp32 lane。
```

> RegBase VF 通路以向量寄存器为处理单元（`AscendC::Reg::*`，指针须在 `__ubuf__`）。**路径 A（fp16/fp32/int32 直算）**：Level2 LocalTensor 形式 `Maxs(dst, src, scalar)` / `Mins(dst, src, scalar)` 为等价可用替代（起始地址 32B 对齐），二者均已在 DAV_3510 验证（§3.7）。两步 clamp 在同一 UB 块内串联：第一步 `Maxs` 从 VECIN（`xLocal`）写入 VECOUT（`yLocal`）**非原地**，第二步 `Mins` 在 VECOUT（`yLocal`）**原地**，`Maxs` 输出直接喂 `Mins`，不引入额外计算中间 Buffer（`Maxs` 保持 VECIN→VECOUT 可保全 double-buffer 语义，与 §3.9 `bufferNum=4` 自洽）。**路径 B（bf16 cast-compute）**：`Cast`（widen/narrow）与 `Maxs`/`Mins` 全部在 fp32 向量寄存器内串联，`RegTensor<float>` 中间量**不占 UB**（VECIN/VECOUT 仍各 2 buffer×`ubFormer`×2B，与直算路径同构），clamp 全程 fp32 精确、仅输出边界一次 `fp32→bf16` CAST_RINT，满足 bf16 精度 rtol/atol=1e-3（clamp 精确、零通过风险）。CastTrait（`g_relu6dCastWiden`/`g_relu6dCastNarrow`）与同仓已上库 bf16 VF 算子 `fused_mul_add_n_half`/`nan_to_num` 一致。

**边界 case（与 spec / REQUIREMENTS 一致，均不新增模板/分支）**：

| 边界 case | Kernel 行为 | 来源 |
| --- | --- | --- |
| 空 Tensor（0 元素） | `blockNum=0`，`Process` 首行守卫 `return`，不发起 GM 读写；输出同 shape 空 Tensor | spec 边界；REQUIREMENTS 边界情况 |
| rank=0 标量 | `dim0=1`，`loopNum_=1`、`tailNum_=1`，走单元素 1D 路径 | DESIGN_PREP §2.1 |
| `x=0` / `x=6*scale` 拐点 | 由 `Maxs`/`Mins` 数值语义天然覆盖，无特殊分支 | spec `math_semantics`；DESIGN_PREP §2.1 |
| `scale=0` | `upperThr_=0`，`Mins(max(x,0), 0)` 使输出恒为 0 | REQUIREMENTS 约束与限制 |
| `scale<0` | 上界阈值 <0（fp16/fp32/int32 为 `upperThr_`（按 `T`）、bf16 为 fp32 载体 `upperThrF_`），输出 = `6*scale`（负值） | DESIGN_PREP §3 |
| int32 阈值 | `upperThr_ = static_cast<int32_t>(6*scale)`（截断向零），与 golden `.astype(x.dtype)` 一致 | spec `formula`；REQUIREMENTS golden 口径 |

> 无广播（spec `broadcast.kind=none`）：不存在广播 case，`y.shape` 恒等 `x.shape`。无 NaN 特殊处理（REQUIREMENTS 特殊约束）：NaN 行为遵从底层 `Maxs`/`Mins` 硬件默认语义（bf16 路径为 fp32 通路的 `Maxs`/`Mins`，同样不做显式 NaN 处理）。上表边界行对 4 类 dtype 一致，bf16 cast-compute 不改变边界数值语义（clamp 在 fp32 精确执行，边界值经 CAST_RINT 降回 bf16）。

### 3.6 API 映射

计算步骤到 Ascend C API 的映射（平台验证 / dtype 支持均取自 DESIGN_PREP §3 API 验证记录，未验证一律标「待验证」）：

| 计算步骤 | Ascend C API | 参数签名 | 平台验证 | dtype 支持 | 约束说明 | 替代方案 |
| --- | --- | --- | --- | --- | --- | --- |
| GM → UB 搬入（尾块/非对齐） | `DataCopyPad` | `DataCopyPad(dstLocal, srcGlobal, copyParams, padParams)` | ✅ DAV_3510 | int32/fp16/fp32/bf16 | GM 起始无对齐约束；LocalTensor 起始 32B 对齐；leftPadding/rightPadding ≤ 32B；通路 GM↔VECIN | 严格 32B 对齐块可用 `DataCopy` |
| Step 1 下截断 `max(x, 0)` | `Reg::Maxs`（别名 `MicroAPI::Maxs`） | `Reg::Maxs(dstReg, srcReg, scalar=(T)0)` | ✅ DAV_3510 | int32/fp16/fp32/bf16 | VF-safe，指针须在 `__ubuf__`；`scalarValue` 类型须与 `T` 一致；支持 `dst==src` 原地 | Level2 `Maxs(dstLocal, srcLocal, (T)0)`（起始 32B 对齐） |
| Step 2 上截断 `min(·, 6*scale)` | `Reg::Mins`（别名 `MicroAPI::Mins`） | `Reg::Mins(dstReg, srcReg, scalar=upperThr_)` | ✅ DAV_3510 | int32/fp16/fp32（**bf16 用 float 标量**） | 同 `Maxs`；直算路径 `6*scale` 按 `T`（int32 截断向零）；**bf16 走 cast-compute，用 float 标量 `upperThrF_`** | Level2 `Mins(dstLocal, srcLocal, upperThr_)` |
| （bf16）widen `bf16→fp32` | `MicroAPI::Cast`（trait `g_relu6dCastWiden`） | `Cast<float, bfloat16_t, widen>(regF, srcRegB, mask)` | ✅ DAV_3510 | bf16→fp32 | 仅 bf16 路径；寄存器内 widen（无舍入），fp32 中间量不落 UB；trait 同 `fused_mul_add_n_half` | —（bf16 直算不可行，backend 拒绝，见 §3.2/§3.5） |
| （bf16）narrow `fp32→bf16` | `MicroAPI::Cast`（trait `g_relu6dCastNarrow`，`CAST_RINT`） | `Cast<bfloat16_t, float, narrow>(dstRegB, regF, mask)` | ✅ DAV_3510 | fp32→bf16 | 仅 bf16 路径；输出边界唯一一次降精度（就近舍入），满足 rtol/atol=1e-3 | — |
| （bf16）载/存 2B ↔ fp32 lane | `MicroAPI::DataCopy`（`DIST_UNPACK_B16` / `DIST_PACK_B32`） | `DataCopy<bfloat16_t, DIST_UNPACK_B16/DIST_PACK_B32>(...)` | ✅ DAV_3510 | bf16 | 仅 bf16 路径；UB 按 bf16(2B) 收发，reg 内按 fp32 lane 处理（lane=`GetVecLen()/4`） | — |
| UB → GM 写回 | `DataCopyPad` | `DataCopyPad(dstGlobal, srcLocal, copyParams)` | ✅ DAV_3510 | int32/fp16/fp32/bf16 | LocalTensor 起始 32B 对齐；通路 VECOUT↔GM | 严格 32B 对齐块可用 `DataCopy` |
| （Host/标量）`6*scale` → `T` 阈值 | 标量 `static_cast<T>`（fp16/fp32/int32；**bf16 不做 `float→bf16` 标量 cast**） | `static_cast<T>(6.0f * scale)`；bf16 保留 fp32 载体 `upperThrF_` | — （Host/标量，无向量 API） | — | 直算路径 Host/标量类型转换（int32 截断向零与 `.astype` 一致）；**bf16 运行时 `float→bf16` 标量 cast 被 backend 拒绝**，故保留 fp32 载体、由向量 `Cast` 完成升降精度 | bf16 走向量 `Cast`（本行下方及 widen/narrow 行） |

> **fp16/fp32/int32 原 dtype 直算，不引入 tensor `Cast`**；**bf16 走 cast-compute，采用向量 `Cast`（widen/narrow）+ `MicroAPI::DataCopy`（UNPACK/PACK）在寄存器内升 fp32 clamp**（DAV_3510 backend 拒绝 bf16 标量 clamp，据 `issue_02`）。`Cast` 在 DESIGN_PREP §3 标为「已验证可用」，bf16 路径落地采用；以上映射的 API 均已在 DESIGN_PREP §3 / SDK impl 验证，无「待验证」项。

### 3.7 API 验证记录

每个关键 API 的可信来源（全部条目取自 DESIGN_PREP §3 API 验证记录；可信来源限官方文档 / 已安装 SDK 头文件 / 用户明确提供）：

| API 名称 | 官方文档路径或来源 | 通配符搜索结果 | 验证状态 | 备注 |
| --- | --- | --- | --- | --- |
| `Maxs` | 白名单 Scalar helpers + VF Scalar reg compute；`.../asc/impl/basic_api/dav_3510/kernel_operator_vec_binary_scalar_impl.h`；VF 原型 `reg_compute/kernel_reg_compute_vec_binary_scalar_intf.h:36 Reg::Maxs`；语义配图 `figures/zh-cn_formulaimage_0000002358669730.png`（`dst_i=Max(src_i,scalar)`） | `MaxsImpl` Level2 `static_assert(SupportType<T, uint8_t,int8_t,half,bfloat16_t,float,int16_t,int32_t,int64_t,uint64_t>)`；Level0 mask `SupportType<half,bfloat16_t,float,int16_t,int32_t>` → int32/fp16/fp32/bf16 **全命中** | ✅ 已验证 | dav_3510 impl `static_assert` 实证；覆盖 CANN 8.5.0 旧文档缺 bf16 的缺口（REQUIREMENTS CP1 #3） |
| `Mins` | 同上文件 `MinsImpl`；VF 原型 `...binary_scalar_intf.h:39 Reg::Mins`；语义配图 `figures/zh-cn_formulaimage_0000002358673010.png`（`dst_i=Min(src_i,scalar)`） | `MinsImpl` Level2 `SupportType<...bfloat16_t,float,int16_t,int32_t...>`；Level0 `SupportType<half,bfloat16_t,float,int16_t,int32_t>` → 4 类 **全命中** | ✅ 已验证 | 同 `Maxs`；`6*scale` 阈值以 `T` 标量下发 |
| `DataCopyPad` | 白名单 Data movement；`.../asc/impl/basic_api/dav_3510/kernel_operator_data_copy_impl.h`；文档 `DataCopyPad(ISASI).md`（表2） | 表2 dtype 含 half/bfloat16_t/float/int32_t 等 → 4 类均支持 | ✅ 已验证 | GM 起始无对齐、LocalTensor 起始 32B 对齐；leftPadding/rightPadding ≤ 32B；通路 GM↔VECIN/VECOUT |
| `DataCopy` | 白名单 Data movement；文档 `DataCopy.md` | 与 dtype 无关 | ✅ 已验证 | **仅当严格 32B 对齐时可用**；非对齐必须改用 `DataCopyPad` |
| `Cast`（`MicroAPI::Cast`，trait widen/narrow） | 文档 `Cast.md`（A2/A3 表：`bfloat16_t↔float`、`half↔float`、`int32_t↔float`）；arch35 vconv impl 存在；同仓范式 `fused_mul_add_n_half.h` / `nan_to_num_dag.h`（`DIST_UNPACK_B16`→`Cast`→compute→`Cast CAST_RINT`→`DIST_PACK_B32`）| bf16↔float / half↔float / int32↔float 可用 | ✅ 已验证 / **bf16 路径采用** | **bf16 cast-compute 采用**（widen `bf16→fp32` + narrow `fp32→bf16 CAST_RINT`），因 backend 拒绝 bf16 标量 clamp（`issue_02`）；fp16/fp32/int32 直算不采用 tensor `Cast` |
| `MicroAPI::DataCopy`（`DIST_UNPACK_B16`/`DIST_PACK_B32`） | RegBase VF 载/存原语；同仓 `fused_mul_add_n_half.h` / `nan_to_num_dag.h` 实证 | bf16 2B ↔ fp32 lane 布局 | ✅ 已验证 / **bf16 路径采用** | 仅 bf16 路径；UB 按 bf16(2B) 收发、reg 内 fp32 lane（`GetVecLen()/4`）处理 |

**验证结论（承接 DESIGN_PREP §3 + 迭代二开发期定型）**：核心 clamp 通路 `Maxs`/`Mins` 与搬运 `DataCopyPad`/`DataCopy` 在 dav_3510 已验证支持，无未验证 API 阻塞。**dtype 分两类 compute 路径**：fp16/fp32/int32 走 `Maxs`/`Mins` **原 dtype 直算**（SDK impl `static_assert` 实证 dav_3510 支持，覆盖 CANN 8.5.0 旧文档缺 bf16 缺口）；**bf16 走 cast-compute**（`Cast` widen/narrow + `MicroAPI::DataCopy` UNPACK/PACK 升 fp32 clamp），因 DAV_3510 bisheng backend 拒绝 bf16 标量 clamp（`not support bf16 type cast`，据 `issue_02`），与同仓已上库 bf16 VF 算子 `fused_mul_add_n_half`/`nan_to_num` 范式一致。注：REQUIREMENTS/CP1 #3 的 `Maxs`/`Mins` `SupportType` 含 `bfloat16_t` 系 API 声明层面支持，但 backend codegen 对 bf16 **标量** clamp 不支持（编译期实证），故 bf16 改走 fp32 通路——这是 API 白名单支持与 backend 能力的差异，非白名单错误。

### 3.8 数据流设计

单一 EleWise 1D 模板，单核内一趟「搬入 → 两步 clamp → 搬出」数据流；核间按 TilingData 切分并行。搬入/搬出对 4 类 dtype 一致（`DataCopyPad`，UB 按原 dtype 收发），compute 段按 dtype 分两条路径。

*fp16 / fp32 / int32（原 dtype 直算，`Maxs` VECIN→VECOUT、`Mins` VECOUT 原地）*：

```text
GM[x] --DataCopyPad--> UB(VECIN, ubFormer×T)
        --Reg::Maxs(·, 0)（VECIN→VECOUT，非原地）--> UB(VECOUT, ubFormer×T)
        --Reg::Mins(·, 6*scale)（VECOUT 原地 dst==src）--> UB(VECOUT, ubFormer×T)
        --DataCopyPad--> GM[y]
```

*bf16（cast-compute，升 fp32 clamp；fp32 中间量在向量寄存器、UB 仍按 bf16(2B) 收发，据 `issue_02`）*：

```text
GM[x] --DataCopyPad--> UB(VECIN, ubFormer×bf16/2B)
        --DIST_UNPACK_B16 载入 + Cast bf16→fp32--> reg(fp32)      # 升精度，不落 UB
        --MicroAPI::Maxs(·, 0.0f)（float 标量）--> reg(fp32)
        --MicroAPI::Mins(·, 6*scale)（float 标量 upperThrF_）--> reg(fp32)
        --Cast fp32→bf16(CAST_RINT) + DIST_PACK_B32 存回--> UB(VECOUT, ubFormer×bf16/2B)   # 边界降精度
        --DataCopyPad--> GM[y]
```

编号步骤（单个 UB 块 `ProcessTile`）：

1. **数据搬入**：当前核按 `coreOffset_ = blockFormer * GetBlockIdx()`（**元素**偏移，量纲见 §3.5 Init 步骤 2 背离说明）定位数据区间，`DataCopyPad` 将 `x` 的 `len` 个元素搬入 `inQue_`（VECIN）的 `LocalTensor<T>`（尾块 / 非 32B 对齐安全）。
2. **计算（按 dtype 分派）**：
   - *fp16/fp32/int32（直算）*：第一步 `Reg::Maxs(yLocal, xLocal, (T)0)` 将 VECIN 的 `x` 下截断负值归 0 后写入 **VECOUT**（`dst=yLocal ≠ src=xLocal`，**非原地**）；第二步 `Reg::Mins(yLocal, yLocal, upperThr_)` 在 **VECOUT 原地**（`dst==src`）上截断超阈值归 `6*scale`。以向量寄存器为单位处理。
   - *bf16（cast-compute）*：VECIN 的 bf16 经 `DIST_UNPACK_B16` 载入并 `Cast` 升 fp32（寄存器），`MicroAPI::Maxs`/`Mins`（float 标量）在 fp32 寄存器完成两步 clamp，再 `Cast` 降回 bf16（`CAST_RINT`）经 `DIST_PACK_B32` 写入 VECOUT。fp32 中间量全程在 `RegTensor<float>`，不落 UB。
3. **临时缓冲**：fp16/fp32/int32 无 FP32 中间 Buffer（原 dtype 直算，`Mins` 于 VECOUT 原地不额外占计算 Buffer）；bf16 的 fp32 cast 中间量承载于向量寄存器（`RegTensor<float>`），**不占 UB、不占 workspace**。两类路径均仅用 VECIN / VECOUT 两队列，无 workspace。
4. **数据搬出**：`DataCopyPad` 将结果从 `outQue_`（VECOUT）写回 GM 的 `y`（`y.shape=x.shape`）。

首/尾 block 循环差异（循环选取逻辑见 `elewise/tiling.md §三`；`blockFormer` 512 **元素**对齐依据 `§一/§五`）：`blockFormer` 按 512 元素对齐可能略大于平均分配，末 block 原始数据量 `blockTail` 可能更小，故 `ubLoopOfFormerBlock` ≠ `ubLoopOfTailBlock`、`ubTailOfFormerBlock` ≠ `ubTailOfTailBlock`，Kernel 按 `isLastBlock` 选取对应循环参数。double buffer 使搬入 / 计算 / 搬出跨迭代流水重叠。（对齐粒度采信 `§一/§五`「512 **元素**」；`§三` line 111 字面「512B」与 `§一/§五` 冲突，判为量纲笔误、不采信。）

### 3.9 内存管理

| 存储层 | 使用 | 说明 |
| --- | --- | --- |
| UB | ✅ | 单输入 `x`（VECIN）+ 单输出 `y`（VECOUT）队列，double buffer 流水；UB 按原 dtype 收发（bf16 亦 2B）。fp16/fp32/int32 无 FP32 中间 Buffer；bf16 cast-compute 的 fp32 中间量在向量寄存器（`RegTensor<float>`）、不落 UB，故 4 类 dtype UB 结构同构（仅 elemBytes/alignFactor 随 dtype 变） |
| L1 / L0C / BT | ❌ | 纯 Vector，不涉及 Cube（DESIGN_PREP §4：L1/L0C/BT 不使用） |
| workspace | 0 | 逐元素运算无中间缓存（spec/REQUIREMENTS，`workspaceSize` 预期 0）；bf16 fp32 中间量在寄存器，不引入 workspace |
| scalar / register 元数据 | ✅ | TilingData（`dim0`/`coreNum`/`blockFormer`/`blockNum`/`ubFormer`/`ubLoop*`/`ubTail*`/`upperThreshold`）；直算路径 `upperThr_`、`lowerBound_`（`T` 标量）传入 `Mins`/`Maxs`；bf16 路径用 fp32 载体 `upperThrF_`（=`6*scale`）+ `RegTensor<float>` 承载升 fp32 的 clamp 中间量；RegBase VF 均以向量寄存器承载中间数据 |
| double buffer | ✅ | in/out 队列各 2 buffer，流水重叠搬运与计算 |

**Buffer 大小公式（dtype 对 element size 的影响）**：

- 单 buffer 大小：`singleBuf = ubFormer × elemBytes`（`elemBytes = sizeof(T)`）。
- UB 总占用：`totalUB = bufferNum × ubFormer × elemBytes`，`bufferDivisor = bufferNum × elemBytes`（byte 量纲，UB 按原 dtype 收发，bf16 亦 2B）。承 `elewise/tiling.md §二` 的 `bufferDivisor` 定义，但 `maxElemNum` **刻意省去 §二/§四 字面 `×8`**（量纲背离理由见 §3.4 注① 与 §3.10 标注，勿按字面 `×8` 回改）。
- `bufferNum`：double buffer 下 in/out 队列并发 buffer 数，基线 **4**（2×VECIN + 2×VECOUT），4 类 dtype 一致。fp16/fp32/int32 直算两步 clamp（`Maxs` VECIN→VECOUT、`Mins` VECOUT 原地）不新增计算中间 Buffer；bf16 cast-compute 的 fp32 中间量在向量寄存器（`RegTensor<float>`）、**不占 UB Buffer**，故 `bufferNum=4` 对 4 类 dtype 均成立，与 §3.5 代码及 §3.10 UB 预算自洽。
- dtype 影响：`elemBytes` = fp16/bf16 → 2、fp32/int32 → 4；`alignFactor = 256 / elemBytes` = fp16/bf16 → 128、fp32/int32 → 64；`ubFormer` 按 `alignFactor` 对齐。**UB 侧无升精度分支**（bf16 升 fp32 只在寄存器内、不落 UB），`bufferDivisor` 不含 FP32 中间 UB 项（区别于 `elewise/tiling.md §六` 的 UB 升精度预算，本算子 UB 侧不适用）。
- 多核对齐：`blockFormer` 按 512 元素（`ELEM_ALIGN_FACTOR`）对齐，每核 ≥ 4KB（`MIN_TILING_BITS = 32768` bits）。

### 3.10 UB 容量验证

目标架构 DAV_3510（arch35）UB 预算校验。可用 UB 运行时以 `GetCoreMemSize(CoreMemType::UB, ubSize)` 为准（名义 248 KB / 253952 B）；核数动态 `GetCoreNumAiv()` / `GetBlockDim()`，**禁止写死**。

| 平台 | 可用 UB | Buffer 总和公式 | 验证结论 |
| --- | --- | --- | --- |
| DAV_3510（arch35） | 名义 248 KB（253952 B），运行时 `GetCoreMemSize(UB)` | `totalUB = bufferNum × ubFormer × elemBytes`（`bufferNum=4`：2×VECIN + 2×VECOUT；UB 无 FP32 中间 Buffer —— bf16 升 fp32 只在向量寄存器、不落 UB） | ✅ ≤ 可用 UB（`ubFormer` 由 `maxElemNum = (ubSize − extraSize) / (bufferNum × elemBytes)` 反推并按 `alignFactor` 对齐，构造上恒 ≤ 可用 UB） |

**逐项核算（bufferNum = 4，`ubSize = 253952 B`，`extraSize` 为对齐/框架预留，取运行时值；下表以 `extraSize=0` 上界演示）**：

> **量纲背离标注（承接 §3.4 注①）**：下表 `ubFormer = ⌊ubSize / (bufferNum × elemBytes) / alignFactor⌋ × alignFactor` **无 `×8` 因子**，刻意背离 `elewise/tiling.md §二 line 71 / §四 line 150` 字面的 `maxElemNum = (ubSize × 8) / bufferDivisor`。理由：`bufferNum × elemBytes` 为 byte 量纲，`ubSize(B) ÷ (B/elem) = elem` 已自洽；tiling.md 的 `×8` 系 bit/byte 笔误，若照它算 `ubFormer` 放大 8× → totalUB≈1984 KB（8× 溢出）。本表数值即「以实现侧（无 ×8）为准」的交叉验证证据（fp16=31744 / fp32=15872、totalUB 均=253952 B=248 KB 恰不溢出）。**数值本身勿改、勿按 tiling.md 字面 `×8` 回改。**

| dtype（TilingKey） | elemBytes（UB 收发） | 每元素 UB 占用 `bufferNum × elemBytes` | `alignFactor` | `ubFormer` 上界（对齐后） | UB 总和 `bufferNum × ubFormer × elemBytes` | 是否 ≤ 248 KB |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| `KEY_FP16` / `KEY_BF16` | 2 | 8 B | 128 | ⌊(253952 / 8) / 128⌋ × 128 = 31744 | 4 × 31744 × 2 = 253952 B | ✅ = 248 KB |
| `KEY_FP32` / `KEY_INT32` | 4 | 16 B | 64 | ⌊(253952 / 16) / 64⌋ × 64 = 15872 | 4 × 15872 × 4 = 253952 B | ✅ = 248 KB |

> **bf16 UB 占用说明**：`KEY_BF16` 的 UB 收发与 `KEY_FP16` 完全同构（`elemBytes=2`、`alignFactor=128`、`ubFormer=31744`、totalUB=253952 B），因 bf16 cast-compute 的 fp32 升精度**仅发生在向量寄存器**（`RegTensor<float>`）、不落 UB —— UB 中始终是 bf16(2B) 数据。故 bf16 与 fp16 共用上表同一行，UB 预算数值不因 cast-compute 变化（fp32 中间量属寄存器资源，非 UB 资源）。

**验证结论**：4 个 TilingKey 的 UB 总和均由 `ubFormer` 反推公式约束在可用 UB 以内，构造上恒 ≤ 248 KB；实际运行时 `ubSize` 与 `extraSize`（对齐 / 框架预留）经 `GetCoreMemSize` 获取后代入，`ubFormer` 随之收敛留出裕量，总占用严格 < 名义上界。UB 无 FP32 中间 Buffer（bf16 升 fp32 在寄存器）、无 workspace，UB 预算无溢出风险；核数动态获取，不随核数写死变化。

## 4. 性能优化

### 4.1 并行策略

**论证**：Relu6D 为纯逐元素 clamp，输入输出 shape 完全一致（spec `broadcast.kind=none`，`y.shape=x.shape`），元素间无依赖，可展平为 1D（`dim0` = 全维乘积）做线性切分，天然适合多核并行、无跨核同步依赖。

- **核间切分**：将 `dim0` 按 `blockFormer` 切分到多核。核数动态取 `GetCoreNumAiv()`（**禁止硬编码**；名义 950PR PCIE=56 / Server=64，CubeCore:VectorCore=1:2），并以「每核 ≥ 4KB 数据」为下限（`MIN_TILING_BITS=32768` bits）约束实际开核数：`coreNum = min(⌈dim0*minDtypeBits/32768⌉, availableCoreNum)`。此下限论证：小 shape 若过度开核，调度/启动开销大于并行收益，故按最小粒度收敛核数。
- **block 维度**：`blockFormer = ⌈(dim0/coreNum)/512⌉*512`（按 `ELEM_ALIGN_FACTOR=512` 元素对齐），`blockNum = ⌈dim0/blockFormer⌉`；核间 GM 偏移 = `blockFormer * GetBlockIdx()`。
- **tile 粒度**：单核内按 `ubFormer` 分块，`ubFormer` 按 256B 对齐（Vector 指令最优），`alignFactor = 256/elemBytes`（fp16/bf16=128、fp32/int32=64）。
- **负载均衡**：区分首/尾 block —— 尾 block 原始数据量 `blockTail` 可能小于 `blockFormer`，故首/尾 block 的 UB 循环次数（`ubLoopOfFormerBlock`/`ubLoopOfTailBlock`）与尾部大小（`ubTailOfFormerBlock`/`ubTailOfTailBlock`）分别计算，避免尾核越界或空转。

### 4.2 流水线设计

**论证**：算子为访存密集型（compute 仅两步标量 clamp，算力占用极低），性能瓶颈在 GM↔UB 搬运，需用 double buffer 让搬入/计算/搬出重叠以隐藏搬运延迟。

- **double buffer**：单输入 `x` 队列 + 单输出 `y` 队列均启用 double buffer；UB 按原 dtype 收发（bf16 亦 2B，fp32 升精度在寄存器、不落 UB），`bufferDivisor = bufferNum * elemBytes`，4 类 dtype 一致。
- **三级流水**：CopyIn（`DataCopyPad` GM→UB，尾块/非 32B 对齐安全）→ Compute（两步 clamp；bf16 为寄存器内 Cast→clamp→Cast）→ CopyOut（`DataCopyPad` UB→GM）。
- **Compute 内联优化**：fp16/fp32/int32 两步 clamp 在同一 UB 块内串联，`Reg::Maxs(·,0)` 输出喂给 `Reg::Mins(·,6*scale)`（支持 `dst==src` 原地），减少中间 Buffer 占用与搬运次数；bf16 的 widen→clamp→narrow 全程在向量寄存器串联，同样不引入额外 UB 中间 Buffer。
- **同步策略**：RegBase（DAV_3510）以 **BufferID 同步取代传统 set/wait 强配对**，配合 double buffer 管理 CopyIn/Compute/CopyOut 的流水依赖，实现搬运与计算重叠。

### 4.3 性能目标与基线

REQUIREMENTS §特殊约束明确「无性能指标要求」（需求文档未给出利用率/带宽/延迟基线），性能达标验收为可选项 —— **本算子无性能要求**。

按模板兜底口径：需求未给出明确性能基线，后续以功能正确和基础带宽利用率为验收起点。作为访存密集型逐元素算子，理论性能上界受 GM↔UB 带宽约束，基础带宽利用率即为合理的验收参考起点。

## 5. 风险评估

### 5.1 API 风险

承接 DESIGN_PREP §3 API 验证记录：核心 clamp 通路 `Maxs`/`Mins` 与搬运 `DataCopyPad`/`DataCopy` 在 dav_3510 上 4 类 dtype（int32/fp16/fp32/bf16）**全部已验证支持，无「待验证」API 阻塞项**。残留风险与已知约束如下：

| 风险项 | 说明 | 状态 |
| --- | --- | --- |
| **bf16 标量 clamp backend 不支持** | `Maxs`/`Mins` 的 `SupportType` 声明含 `bfloat16_t`，但 DAV_3510 bisheng backend 对 **bf16 标量** clamp（`vmaxs/vmins` bf16 标量物化 + 运行时 `float→bf16` 标量 cast）报 `fatal error: error in backend: not support bf16 type cast`（编译期实证，`issue_02`）| **已消解 —— bf16 改走 cast-compute**（升 fp32 clamp、边界 CAST_RINT 降回 bf16），与同仓 `fused_mul_add_n_half`/`nan_to_num` 范式一致；fp16/fp32/int32 直算不受影响 |
| bf16 旧文档缺口 | 本地 asc-devkit API 文档为 CANN 8.5.0，`Maxs.md`/`Mins.md` 产品表未列 Ascend950、dtype 未列 bfloat16 | 已消解 —— API 声明层面以 CANN 9.0.0 `dav_3510` impl `static_assert` 支持集为真值源（含 `bfloat16_t`）；但 backend codegen 对 bf16 标量 clamp 不支持（见上一行），故 bf16 实际走 fp32 通路 |
| scalarValue 类型约束 | 直算路径 `Reg::Maxs`/`Reg::Mins` 的 `scalarValue` 类型须与 `T` 一致（fp16/fp32/int32 阈值按 `T` 表示）；**bf16 路径用 float 标量**（`upperThrF_`），不构造 bf16 标量 | 已知约束，开发期落地 |
| 指针/对齐约束 | `Reg::Maxs`/`Reg::Mins`（含 bf16 路径 `MicroAPI::Cast`/`Maxs`/`Mins`）指针须在 `__ubuf__`；kernel-side LocalTensor 起始地址 32B 对齐；`DataCopyPad` 的 leftPadding/rightPadding ≤ 32B | 已知约束 |
| DataCopy 对齐限制 | `DataCopy` 仅严格 32B 对齐时可用；非对齐/尾块必须改用 `DataCopyPad` | 已知约束 |
| Cast 采用（bf16） | fp16/fp32/int32 直算不需 tensor Cast（`6*scale` 仅 host 侧标量转换）；**bf16 采用向量 `Cast`（widen `bf16→fp32` + narrow `fp32→bf16 CAST_RINT`）** 完成升降精度 | bf16 关键路径；已验证（§3.7）|

### 5.2 精度风险

承接 spec `numerical_tolerance`/`numerical_stability`/`extreme_inputs`/`determinism`：

- **精度标准（`numerical_tolerance`，锁定不降级）**：fp16/bf16 双千分之一（rtol/atol=1e-3）、fp32 双万分之一（rtol/atol=1e-4）、int32 二进制一致（rtol/atol=0，`bitwise_equal`）。来源 ops-precision-standard 商用·双千双万，取最严值，未放宽。
- **数值稳定性（`numerical_stability.required=false`）**：无 exp/reduce/matmul，clamp（min/max）为精确运算，不引入舍入误差；`affects_invariants=false`，无需特殊稳定化技巧。
- **零通过风险**：clamp 精确、输出与 golden 逐元素一致，各 dtype 误差超阈元素占比预期为 0 —— 双千双万零通过风险（scale=1.0 时阈值 6.0 在 fp16/bf16 可精确表示）。bf16 cast-compute 路径 clamp 在 fp32 精确执行，仅输出边界一次 `fp32→bf16` CAST_RINT 就近舍入（等价于原生 bf16 结果的正确舍入），不引入额外误差。
- **bf16 说明（cast-compute 路径）**：bf16 尾数仅 8bit（ULP≈2^-8≈3.9e-3），双千分之一（1e-3）相对门限对一般 bf16 算子偏严；本算子 bf16 走 cast-compute（升 fp32 clamp、边界 CAST_RINT 降回 bf16，据 `issue_02`），clamp 精确、逐元素一致仍零风险通过。真机验证 bf16 cast-compute 精度 rtol/atol=1e-3 达标（误差 0，见 `INTEGRATION_REPORT.md`/守门③）。如需按 bf16 ULP 放宽，由 spec/ST 阶段依实测调整（不改本设计锁定的双千双万标准）。
- **极端输入（`extreme_inputs`）**：全零→全 0（下界零值）、大正值（1000.0）→饱和 `6*scale`、大负值（-1000.0）→截断到下界 0；**无 NaN 特殊处理**（NaN 行为遵从硬件 min/max 默认语义，不做显式 NaN 传播），故不断言具体 NaN 行为。
- **边界语义**：`scale=0` → 上界阈值 `6*scale=0`，输出恒为 0（spec `boundary_conditions`）；`scale<0` → 上界 `6*scale<0`，输出 = `6*scale`（负值，DESIGN_PREP §3 真值源语义），此时 spec `nonneg` 不变式仅在 `scale≥0` 正常域成立、不适用 `scale<0`。
- **确定性（`determinism.required=true`）**：纯逐元素、无并行累加/reduce，`accumulation_order=none`、`bitwise_reproducible=true` 天然满足，相同输入必产生相同输出。

### 5.3 性能风险

| 维度 | 风险 | 评估 |
| --- | --- | --- |
| 带宽 | 访存密集型（compute 仅两步 clamp），性能主要受 GM↔UB 带宽约束 | 主要因素；double buffer 隐藏搬运延迟 |
| UB 容量 | DAV_3510 名义 248 KB（253952 B）；单输入+单输出 double buffer、UB 按原 dtype 收发（bf16 亦 2B，fp32 升精度在寄存器、不落 UB，无 FP32 中间 Buffer） | 预算宽松，无溢出风险 |
| workspace | 无 workspace（`workspaceSize=0`）| 无风险 |
| broadcast | `broadcast.kind=none`，无广播 | 无广播开销 |
| 尾块 | 尾 block 数据量可能 < 首 block，负载不均 | 由首/尾 block 分别计算循环次数 + `DataCopyPad` 兜底覆盖 |
| 多 dtype | 4 类 dtype（fp16/bf16 2B、fp32/int32 4B），alignFactor 128/64 不同 | 共享同一 1D tiling 结构，仅模板参数 `T` 与阈值标量表示不同，无额外分支开销 |

### 5.4 应对措施

- **API**：以 CANN 9.0.0 `dav_3510` impl `static_assert` 为最终真值源确认 4 类 dtype 支持（覆盖 8.5.0 旧文档缺口）；开发期用编译期 `static_assert` 校验 `T` 在支持集内；`Reg::Mins` 的 `scalarValue` 按 `T` 表示 `6*scale`。
- **搬运对齐**：GM↔UB 统一用 `DataCopyPad` 保证尾块/非 32B 对齐安全，LocalTensor 起始地址保证 32B 对齐；仅严格 32B 对齐块可选用 `DataCopy`。
- **精度**：ST 经 aclnn_inner 用 `research/cann/golden.py`（`clamp_min(0)→mul→clamp_max(6*scale)`）做双千双万验收，golden 独立于 kernel、人工审核；bf16 如实测偏严由 spec/ST 阶段依实测调整（不降级锁定标准）。
- **边界**：空 Tensor 由 Host `blockNum` 守卫短路（不发起 GM 读写）；rank=0 展平为 `dim0=1` 走同一 1D 路径；`scale=0` 输出恒 0、`scale<0` 输出=`6*scale` 由 clamp 数值语义天然覆盖。
- **性能**：无强制性能基线，以功能正确 + 基础带宽利用率为验收起点；核数 / UB 容量 / 架构运行时用 `PlatformAscendC`（`GetCoreNumAiv()` / `GetCoreMemSize()` / `GetCurNpuArch()`）获取，禁止硬编码。

## 6. 交付件清单

| 交付件 | 内容 | 交付定位 |
| --- | --- | --- |
| `op_api/` | aclnn L2 两段式接口（`aclnnRelu6DGetWorkspaceSize` + `aclnnRelu6D`）+ L0 kernel launch 适配，ACLNNTYPE=`aclnn_exclude`（手写 L2+L0）| aclnn_inner（内部 UT/ST 精度验收，**不对外上库**）|
| `op_host/` | OpDef 注册（x/y/scale）、InferShape（`y.shape=x.shape`）、InferDataType（`y.dtype=x.dtype`）、Tiling（4 个 TilingKey + TilingData，`workspaceSize=0`）| 主机侧交付件 |
| `op_kernel/` | RegBase VF EleWise 1D kernel，两步 clamp（`max(x,0)`→`min(·,6*scale)`）；fp16/fp32/int32 原 dtype 直算 + bf16 cast-compute（升 fp32），仅 `arch35/`（DAV_3510 单目标）| 设备侧交付件 |
| `op_graph/` | GE IR 原型 `Relu6D`（`INPUT x` / `OUTPUT y` / `ATTR scale,Float,1.0`，`RealNumberType()`，动态 shape）| **对外交付（上库）主通路** |
| `tests/ut/` | UT 用例：覆盖 4 类 dtype、Tiling 分支（多核/UB 切分、首尾 block）、边界（空 Tensor / rank=0 / 拐点 / scale=0 / scale<0）| 测试交付件 |
| `tests/st/` | ST 用例：经 aclnn_inner 做双千双万精度验收，覆盖 L0/L1（golden 用 `research/cann/golden.py`）| 测试交付件 |
| `CMakeLists.txt` | 工程构建配置（arch35 单目标，无 arch22/arch32 分支）| 构建交付件 |
| `README.md` | 算子说明（功能、公式、dtype、scale 语义、调用方式）| 文档交付件 |
| `docs/TEST.md` | 测试设计文档（测试因子、用例分级、精度判定口径）| 文档交付件 |
| `docs/PLAN.md` | 迭代计划（iteration_count=2，与本文档 §7 一致）| 文档交付件 |

## 7. 迭代规划

TilingKey 数量为 **4**（dtype 维度：fp16/bf16/fp32/int32，DESIGN_PREP §2.1），按 `iteration_count` 规则（TilingKey 4~6 → 2）确定 **iteration_count = 2**，与独立 `PLAN.md`（05-plan 分段）保持同一划分。本算子 `broadcast.kind=none`（无广播），下表「边界」不含广播项。

| 迭代 | 目标 | 代码开发 | UT 开发 | ST 用例 |
| --- | --- | --- | --- | --- |
| 迭代一 | 骨架搭建 | 单 TilingKey（KEY_FP16）+ 单 dtype（float16）+ 核心 clamp 路径（`Maxs→Mins`）| 核心路径用例 | L0 基础用例 |
| 迭代二 | 整合 + 全功能 | 整合穿刺 + 全 4 dtype（fp16/bf16/fp32/int32）+ 边界（空 Tensor / rank=0 / 拐点 / scale=0 / scale<0，无广播）| 全覆盖用例 | L0+L1 全覆盖 |

## 8. Design Contract

> 以下章节为开发阶段的强制约束，Developer 实现必须逐条符合。每项可追溯到 spec 切片或 DESIGN_PREP.md，不引入新事实。

| 约束类别 | DESIGN.md 来源 | 强制约束（可追溯） | 追溯源 |
| --- | --- | --- | --- |
| Programming Model | §3.1 | RegBase（SIMD-Regbase）路线，DAV_3510/arch35 单目标；计算走 `AscendC::Reg::*`（别名 `MicroAPI`）VF 通路；架构/核数/UB 一律用 `PlatformAscendC`（`GetCurNpuArch`/`GetCoreNumAiv`/`GetCoreMemSize`）获取，禁止硬编码 | DESIGN_PREP §1 |
| Compute Chain | §3.5, §3.6 | 两步 clamp `max(x,0)`→`min(·,6*scale)`，按 dtype 分派：**fp16/fp32/int32 原 dtype 直算**（`Reg::Maxs(·,0)`→`Reg::Mins(·,6*scale)`，`T` 标量阈值，不升精度、无 FP32 中间 Buffer）；**bf16 cast-compute**（`Cast bf16→fp32`→`Maxs`/`Mins`（float 标量）→`Cast fp32→bf16 CAST_RINT`，fp32 中间量在向量寄存器、不落 UB，因 backend 拒绝 bf16 标量 clamp，据 `issue_02`）；`6*scale` 由 host 计算后下发（直算按 `T`、bf16 用 fp32 载体 `upperThrF_`）| spec `math_semantics`；DESIGN_PREP §2 / §3；`issue_02` |
| API Constraints | §3.6, §3.7 | `Maxs`/`Mins`/`DataCopyPad`/`DataCopy` 4 类 dtype 已验证；**bf16 额外用 `MicroAPI::Cast`（widen/narrow）+ `MicroAPI::DataCopy`（`DIST_UNPACK_B16`/`DIST_PACK_B32`）**；`Reg::*`/`MicroAPI::*` 指针须 `__ubuf__`、LocalTensor 起始 32B 对齐；直算 `scalarValue` 类型须与 `T` 一致、bf16 用 float 标量；非对齐/尾块用 `DataCopyPad` | DESIGN_PREP §3；`issue_02` |
| Precision Strategy | §4.2, §5.2 | 双千双万锁定不降级：fp16/bf16 rtol/atol=1e-3、fp32=1e-4、int32 bitwise（rtol/atol=0）；clamp 精确零通过风险；golden `clamp_min(0)→mul→clamp_max(6*scale)` | spec `numerical_tolerance` / `reference_oracle` |
| Memory Strategy | §3.9, §3.10 | `workspaceSize=0`；单输入+单输出 double buffer；ubFormer 按 256B 对齐（alignFactor fp16/bf16=128、fp32/int32=64）、blockFormer 按 512 元素对齐、每核 ≥4KB；UB 名义 248KB | DESIGN_PREP §4；elewise/tiling.md |
