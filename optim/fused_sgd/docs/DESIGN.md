# fused_sgd 设计文档

## 修订记录

| 版本 | 修订内容 | 修订时间 | 修订人(gitId) |
| --- | --- | --- | --- |
| v1.0 | 基于 spec.yaml 与 DESIGN_PREP.md 生成初始方案设计：为现有生产算子 FusedSgd 新增 Atlas A5（Ascend 950 / DAV_3510）平台的 RegBase kernel 实现，功能 / 数学语义 / dtype 矩阵 / 边界 / 错误码与现有 A2/A3 完全一致，A2/A3（Ascend C 高阶 API）不改动、并存 | 2026-07-28 | huang-qiang |

## 1. 概述

### 1.1 基本信息

| 项目 | 内容 |
| --- | --- |
| 算子名称 | `fused_sgd`（IR 名 `FusedSgd` / kernel 入口 `fused_sgd`） |
| 算子类别 | `Stateful`（动量 buffer 为跨调用持久状态） |
| 范式 | `Stateful`、`Elementwise`、`FusedComposite`、`Broadcast`（Broadcast 仅来自可选标量 `grad_scale=[1]` 除法，主路径逐元素无广播） |
| 条件范式路由 | 无（spec 无 `op.paradigm_routing`） |
| 支持数据类型 | params/grads/x ∈ {float16, float32, bfloat16}（三者同 dtype）；grad_scale 恒为 float32。支持组合：`(float32, float32, float32, float32)`、`(float16, float16, float16, float32)`、`(bfloat16, bfloat16, bfloat16, float32)`（顺序：params/grads/x/grad_scale） |
| 目标芯片 | 本次新增：Ascend950PR、Ascend950DT（Atlas A5）；保留：Ascend910B（A2）、Ascend910_93（A3） |
| 目标架构 | 本次新增 A5：DAV_3510 / arch35（`__NPU_ARCH__=3510`）；保留 A2/A3：DAV_2201 / arch22。本次开发范围仅新增 A5（DAV_3510）RegBase kernel |
| 编程框架 | AscendC（A5 采用 RegBase / SIMD-Regbase 范式；A2/A3 保留 Ascend C 高阶 API 实现，并存不干扰） |

### 1.2 算子功能

FusedSgd 是融合式 SGD 优化器单步更新算子，对齐 PyTorch `torch.optim.SGD` 的融合语义（含 momentum / weight_decay / dampening / nesterov / maximize / grad_scale）。算子逐 tensor、逐元素地把「梯度缩放 → 最大化 → 权重衰减 → 动量更新 → 参数更新 → 缩放梯度回写」融合为一次计算：

- **待更新参数 θ（params）**：原地更新为 θ_{t+1}。
- **梯度 g（grads）**：参与计算；当梯度缩放生效时，回写缩放后的梯度 g̃。
- **动量 buffer v（x）**：跨调用持久状态，原地更新为 v_{t+1}（OPTIONAL，为空则无动量分支）。
- **梯度缩放值 s（grad_scale）**：可选标量，恒为 float32、shape=[1]（OPTIONAL，为空则跳过缩放）。

计算沿融合链逐步推进，中间张量（`g_scaled` / `g_max` / `g_wd` / `g_final`）为 composition 内部量，不外漏到输出（`no_leak` 不变量）。低精度（fp16/bf16）输入以 fp32 中间精度计算，最终 cast 回原始类型（`CAST_RINT`），以对齐 A2/A3 精度基线。params/grads/x 为 DYNAMIC TensorList，每个 tensor ≤ 8 维，逐 tensor 独立处理；单个 tensor 元素数为 0 时跳过。

本次开发范围为新增 A5（DAV_3510）RegBase 实现，其功能、数学语义、输入输出规格、dtype 矩阵、边界行为、错误码与现有 A2/A3 完全一致，不增不减。

### 1.3 数学公式

逐 tensor、逐元素计算。记待更新参数 θ（params）、梯度 g（grads）、动量 v（x）、梯度缩放 s（grad_scale），属性含义见下表。以下为数学契约（fp32 语义，dtype cast 由实现负责）：

$$g_{scaled} = grads / grad\_scale$$
$$g_{max} = \begin{cases} -g_{scaled} & \text{if } maximize \\ g_{scaled} & \text{otherwise} \end{cases}$$
$$g_{wd} = g_{max} + weight\_decay \cdot params$$
$$v_{next} = \begin{cases} g_{wd} & \text{if } is\_first\_step \\ momentum \cdot x + (1 - dampening) \cdot g_{wd} & \text{otherwise} \end{cases}$$
$$g_{final} = \begin{cases} g_{wd} + momentum \cdot v_{next} & \text{if } nesterov \\ v_{next} & \text{otherwise} \end{cases}$$
$$params = params - lr \cdot g_{final}$$
$$grads = g_{scaled} \quad (\text{仅在梯度缩放生效时回写})$$
$$y = v_{next}$$

**输入 / 输出含义**：

| 符号 | 名称 | 含义 |
| --- | --- | --- |
| θ | params（输入/输出） | 待更新参数，原地更新为 θ_{t+1} |
| g | grads（输入/输出） | 梯度；缩放生效时回写缩放后的梯度 g̃ |
| v | x（输入） / y（输出） | 动量 buffer，原地更新为 v_{t+1} |
| s | grad_scale（输入） | 梯度缩放值，float32、shape=[1] |

**属性含义**：

| 属性 | 类型 | 默认值 | 含义与约束 |
| --- | --- | --- | --- |
| `weight_decay` | float32 | 0.0 | 权重衰减系数；须 ≥ 0 |
| `momentum` | float32 | 0.0 | 动量因子 μ；有动量时须 > 0，无动量时须为 0；须 ≥ 0 |
| `lr` | float32 | 0.001 | 学习率；须 ≥ 0 |
| `dampening` | float32 | 0.0 | 动量阻尼；须 ≥ 0 |
| `nesterov` | bool | false | 是否启用 Nesterov 动量；启用时须 momentum > 0 且 dampening = 0 |
| `maximize` | bool | false | 是否最大化目标函数（ĝ = −g̃） |
| `is_first_step` | bool | true | 是否首步更新；首步且有动量时 v_{t+1} = g_wd；无动量时无效（仅告警） |

参考 oracle：`torch._fused_sgd_`（framework: torch），对 float16 / float32 / bfloat16 均可用。

### 1.4 spec.yaml 一致性映射

| spec 字段 | 设计承接位置 | 状态 | 说明 |
| --- | --- | --- | --- |
| `op.paradigms`（Stateful/Elementwise/FusedComposite/Broadcast） | §1.1 基本信息、§1.2 算子功能、§3 实现方案 | 已承接 | Elementwise 逐元素主路径；FusedComposite 融合链；Stateful 动量跨调用持久；Broadcast 仅标量 grad_scale 除法（`Muls(1/s)`，不物化广播） |
| `op.paradigm_groups` | 无 | 已承接 | spec 未定义 `paradigm_groups`（无 fusion/combination 分区），无需分区承接 |
| `reduction` | 无 | 已承接 | spec 未定义 `reduction`；算子逐元素无归约（`determinism.accumulation_order: none`），Host Tiling / Kernel 均无归约逻辑 |
| `dtype_policy.supported_combinations` | §1.1 基本信息、§3 实现方案（TilingKey 按 dtype 划分） | 已承接 | 三组合（fp32/fp16/bf16，grad_scale 恒 fp32）；`accumulator_dtype: float32`，低精度输入 fp32 中间计算 |
| `outputs[].shape_rule` / `broadcast` | §1.2 算子功能、§2 架构设计、§3 实现方案 | 已承接 | 输出 shape/dtype 透传对应输入（params=grads, y=x）；`broadcast.kind: numpy`，主路径逐元素同 shape，仅 grad_scale=[1] 标量广播 |
| `math_semantics.formula` / `reference_oracle` | §1.3 数学公式、§3 实现方案 | 已承接 | 7 步融合公式逐项承接；reference_oracle=`torch._fused_sgd_` 供精度比对 |
| `boundary_conditions` / `extreme_inputs` | §5 风险评估、§6 交付件清单（测试用例） | 已承接 | 空 TensorList no-op、单 tensor 元素 0 跳过、null/dtype/shape/属性越界报错；NaN/Inf/全零逐元素传播，由 §4-8 分段承接细化 |
| `numerical_tolerance.per_dtype` | §4 性能优化 / §5 风险评估（精度） | 已承接 | MERE/MARE Threshold：fp32=2^-13、fp16=2^-10、bf16=2^-7，由 §4-8 分段承接 |
| `determinism` | §2 架构设计（多核切分）、§3 实现方案 | 已承接 | 逐元素、按 tensor 独立切分，无跨核归约，bitwise 可复现（`partition_constraint`） |

## 2. 架构设计

> 本次范围（硬约束，来自 REQUIREMENTS §0）：仅新增 Atlas A5（Ascend 950 / DAV_3510）平台的 RegBase kernel 实现；功能 / 数学语义 / 输入输出规格 / dtype 矩阵 / 边界 / 错误码与现有 A2/A3（Ascend910B / Ascend910_93，Ascend C 高阶 API）完全一致，A5 与 A2/A3 kernel 并存、互不影响。以下各视图在此前提下描述，A5 新增部分显式标注。

### 2.1 逻辑视图

FusedSgd 沿用四层职责划分，本次仅新增 A5（DAV_3510 / arch35）RegBase kernel 与其平台注册、binary config；Host 侧（op_api/op_graph/infershape/tiling）绝大部分已 SoC 无关或已预置 DAV_3510 分支，复用不改语义。

| 分层 | 职责 | 核心文件 | 本次动作（A5） |
|------|------|---------|---------------|
| `op_api` | ACLNN 两段式接口与 L0/L2 实现；dtype 支持列表校验、TensorList 处理、workspace 计算、算子执行器构造 | `aclnn_fused_sgd.cpp/.h`（L2）、`fused_sgd.cpp/.h`（L0） | 复用（已含 `ASCEND950_DTYPE_SUPPORT_LIST` 与 `NpuArch::DAV_3510` 分支），不改动 |
| `op_host` | 算子原型定义、平台注册、InferShape/InferDataType、Tiling（多核切分 / UB 布局 / `coreCalcMax`）、binary config | `fused_sgd_def.cpp`、`fused_sgd_infershape.cpp`、`fused_sgd_tiling.cpp/.h`、`config/ascend950/fused_sgd_binary.json` | op_def 新增 `AddConfig("ascend950")`；新增 `config/ascend950/fused_sgd_binary.json`；InferShape/tiling 复用（SoC 无关，UB/核数由 `PlatformAscendC` 运行时返回） |
| `op_kernel` | 设备侧计算实现：TensorList 逐 tensor 迭代、CopyIn/Compute/CopyOut、融合 SGD 更新链 | A2/A3：`fused_sgd.cpp` + `fused_sgd_base.h` / `fused_sgd_f32.h` / `fused_sgd_f16_bf16.h`（保留）；A5：`arch35/fused_sgd.cpp`（arch35 入口，dtype 路由）+ `arch35/fused_sgd_regbase.h`（RegBase body） | 新增 arch35 RegBase 实现，与 A2/A3 高阶 API 实现并存 |
| `op_graph` | 图模式算子原型（InferShape/InferDataType 透传）与融合适配 | `op_graph/`（含 `fusion_pass/`） | 复用现有 `FusedSgd` 原型，不改动（A5 平台落地由 op_def `AddConfig("ascend950")` 承担） |

ACLNN 接口（与 A2/A3 一致，A5 复用，来自 REQUIREMENTS §5）：

- 两段式接口：`aclnnFusedSgdGetWorkspaceSize(paramsRef, gradsRef, momentumBufferListOptionalRef, gradScaleOptional, weightDecay, momentum, lr, dampening, nesterov, maximize, isFirstStep, workspaceSize, executor)` / `aclnnFusedSgd(workspace, workspaceSize, executor, stream)`。
- 输入（与 spec.yaml 一致）：`params`（DYNAMIC TensorList）、`grads`（DYNAMIC TensorList）、`x`（动量 buffer，OPTIONAL）、`grad_scale`（OPTIONAL，恒 float32、shape=[1]）。
- 输出（与 spec.yaml 一致）：`params`（原地更新 θ_{t+1}）、`grads`（缩放生效时回写 g̃）、`y`（原地更新到输入 x 的动量 v_{t+1}）。
- 属性：`weight_decay` / `momentum` / `lr` / `dampening` / `nesterov` / `maximize` / `is_first_step`（7 个，默认值与语义见 REQUIREMENTS §5.2）。

ACLNN 接口生成路径：

- ACLNNTYPE 配置值：`aclnn_exclude`（手写 L2 + L0）。op_api/ 下 `aclnn_fused_sgd.cpp/.h`（L2）与 `fused_sgd.cpp/.h`（L0）均为手写并已存在于现有生产算子中，本次复用不重新生成。
- 该配置与「本次不改动 aclnn 接口签名、A5 复用现有 op_api」的范围约束一致。

### 2.2 开发视图

算子仓目录结构（现有生产算子，本次仅在 `op_kernel/arch35/` 与 `op_host/config/ascend950/` 新增 A5 交付件，其余复用）：

```text
optim/fused_sgd/
├── CMakeLists.txt
├── README.md
├── op_api/
│   ├── aclnn_fused_sgd.cpp / aclnn_fused_sgd.h   # L2 接口（复用，已含 DAV_3510 分支）
│   └── fused_sgd.cpp / fused_sgd.h               # L0 接口（复用）
├── op_host/
│   ├── fused_sgd_def.cpp                         # 算子原型；新增 AddConfig("ascend950")
│   ├── fused_sgd_infershape.cpp                  # InferShape/InferDataType（复用，SoC 无关）
│   ├── fused_sgd_tiling.cpp / fused_sgd_tiling.h # Tiling（复用，UB/核数经 PlatformAscendC）
│   └── config/
│       ├── ascend910b/                           # A2 binary config（保留）
│       ├── ascend910_93/                         # A3 binary config（保留）
│       └── ascend950/                            # 【新增】A5 binary config
│           └── fused_sgd_binary.json
├── op_kernel/
│   ├── fused_sgd.cpp                             # A2/A3 高阶 API 入口（保留）
│   ├── fused_sgd_base.h                          # A2/A3 公共基类（保留）
│   ├── fused_sgd_f32.h                           # A2/A3 FP32 实现（保留）
│   ├── fused_sgd_f16_bf16.h                      # A2/A3 FP16/BF16 实现（保留）
│   ├── fused_sgd_tiling_data.h                   # TilingData 结构（Host/Kernel 共享）
│   └── arch35/                                    # 【新增】A5 RegBase 实现
│       ├── fused_sgd.cpp                          # arch35 入口（dtype 路由）
│       └── fused_sgd_regbase.h                    # RegBase body（Init/Process/CopyIn/Compute/CopyOut + VF）
├── op_graph/
│   ├── CMakeLists.txt
│   └── fusion_pass/                              # 图模式融合适配（复用）
└── tests/                                         # UT / ST
```

目标架构目录说明：

- **arch35**：对应 DAV_3510（`__NPU_ARCH__=3510`，取 DAV 编号前两位 = arch35），即本次新增的 A5 RegBase kernel 目录 `op_kernel/arch35/`。构建系统按 op_def `AddConfig("ascend950")` 选择编译 arch35 编译单元。
- **A2/A3（DAV_2201 / arch22）**：现有高阶 API 实现直接位于 `op_kernel/` 根（`fused_sgd.cpp` 等），本次保留不动；A5 arch35 与之同名 kernel 入口 `fused_sgd`，由构建系统按平台选择编译单元隔离（参考 `foreach_addcmul_scalar`）。

### 2.3 运行视图

单核对一批分配到本核的 tensor 执行逐 tensor、逐元素的融合 SGD 更新；对每个 tensor 按 `coreCalcMax` 分块流水处理。数据流按「GM 读入 → UB staging → RegTensor 计算 → GM 写回」四段组织（A5 RegBase 路径）。

数据流步骤：

1. **多核切分与 tensor 迭代**：Host tiling 依 `PlatformAscendC` 返回的核数/UB 计算切分参数；kernel 用 `ListTensorDesc`/`GetDataPtr`/`GetDesc` 解析 DYNAMIC TensorList，本核按分配到的 tensor 子集逐个处理。空 TensorList 直接 no-op 返回；单 tensor 元素数为 0 跳过（continue）。
2. **标量预读（Init 阶段）**：若 `grad_scale` 存在，以标量方式读入其唯一元素（`GetValue(0)`）并求倒数，缓存为 host/kernel 标量参与后续标量乘；`grad_scale` 恒 float32、shape=[1]，不进入向量广播缓冲。
3. **GM 输入读取（CopyIn / MTE2）**：按 `coreCalcMax` 分块，用 `DataCopyPad` 将当前分块的 `params`、`grads`、以及（存在动量时）`x` 从 GM 搬入 UB staging buffer；沿用 32 字节块对齐搬运约定，非对齐由 `DataCopyPad` 处理。
4. **UB / RegTensor 使用**：
   - UB：per-tensor 分块的 params/grads/x staging buffer（`TQue<VECIN/VECOUT>`，Double Buffer `BUFFER_NUM=2`）。FP32 分支各 buffer 为 `coreCalcMax*sizeof(float)`；FP16/BF16 分支额外含 fp32 中间区（窄类型 staging + fp32 计算区，偏移布局对齐 A2/A3）。UB 总量须 ≤ `PlatformAscendC` 返回的可用 UB（`coreCalcMax` 由 tiling 反算保证，详见 §3.10）。
   - RegTensor：VF（`__VEC_SCOPE__`）内以 `RegTensor` 承载计算；fp16/bf16 经 `Cast(CAST_NONE)` 升 fp32 后全程以 fp32 中间精度计算（对齐 spec `accumulator_dtype: float32` 与 A2/A3 精度基线）。
   - L1 / workspace：本算子为纯逐元素向量计算，**不使用 L1**；workspace 复用现有 tiling 的 `sysWorkspaceSize`（LibApiWorkSpaceSize），本次不新增额外 workspace 需求。
5. **计算步骤（Compute，VF 内融合链）**：对每个元素按顺序执行融合 SGD 更新（数学语义见 §1.3 / REQUIREMENTS §4.1）——梯度缩放（`g̃ = grads·(1/s)`，标量乘）→ maximize 取负 → 权重衰减（`+weight_decay·θ`）→ 动量更新（首步 `v=ḡ`，非首步 `v=μ·v+(1−dampening)·ḡ`）→ final grad（nesterov `ḡ+μ·v`、有动量非 nesterov `v`、无动量 `ḡ`）→ 参数更新（`θ−=lr·g_final`）。各分支条件（gradScale / maximize / weightDecay / useMomentum / isFirstStep / nesterov）与 A2/A3 逐一对齐；nesterov 分支须在动量写回 GM 之后再算 `g_final`。
6. **GM 输出写回（CopyOut / MTE3）**：fp16/bf16 经 `Cast(CAST_RINT)` 降回原 dtype 后，用 `DataCopyPad` 将结果写回 GM——`params`（原地 θ_{t+1}，恒回写）、`grads`（仅梯度缩放生效时回写缩放后的 g̃）、`y`（存在动量时原地写回 x 的 v_{t+1}）。链中途 grads/momentum 的 GM 回写点需 V↔MTE3 事件同步（`V_MTE3`/`MTE3_V`，对齐 A2/A3），保证回写与后续计算的依赖正确。

> 说明：本算子主路径逐元素、同 shape、无广播（`grad_scale=[1]` 的标量除法实现为标量乘 `Muls(1/s)`，不物化广播缓冲），无归约、无 Cube；命中 Elewise 「所有输入输出 shape 相同 → 展平 1D 线性处理」基线。TilingKey / 模板划分由 §3.2 单一承接，本视图不重复。

### 2.4 用户视图

调用方式与 A2/A3 完全一致，本次不改变任何调用入口，仅使既有调用能落到 A5（Ascend 950）平台（来自 REQUIREMENTS §3）：

| 调用方式 | 是否支持 | 说明 |
|---------|:---:|------|
| ACLNN 调用 | ✅ 支持 | 两段式 `aclnnFusedSgdGetWorkspaceSize` → `aclnnFusedSgd`；接口签名不变，A5 复用现有 op_api（已含 DAV_3510 分支） |
| GE IR 构图 | ✅ 支持 | 复用现有 `FusedSgd` 算子原型 + InferShape；A5 由 op_def 新增 `AddConfig("ascend950")` 使其在 A5 平台可编译落地 |
| torch_npu 单算子 | ❌ 不支持 | 与 A2/A3 一致，本次不新增 |
| torch.compile 入图 | ❌ 不支持 | 与 A2/A3 一致，本次不新增 |
| GE 图模式-静态 shape | ❌ 不支持 | 与 A2/A3 一致，本次不新增 |
| GE 图模式-动态 shape | ❌ 不支持 | 与 A2/A3 一致，本次不新增 |

ACLNN 调用要点（与 A2/A3 一致）：`params`/`grads` 为 DYNAMIC TensorList、不支持空 Tensor；`x`（动量）、`grad_scale` 为 OPTIONAL，可传空（为空则按对应分支跳过）；属性约束（lr/momentum/weight_decay ≥ 0、grad_scale ≠ 0、nesterov 时 momentum > 0 且 dampening = 0）与错误码（161001 空指针 / 161002 参数非法）均沿用 A2/A3，详见 REQUIREMENTS §5。

## 3. 实现方案

### 3.1 技术路径决策

**技术路径：RegBase（SIMD-Regbase），全新编写 A5 kernel，落 `op_kernel/arch35/`。**

- **目标架构**：Atlas A5（Ascend950DT / Ascend950PR）→ SocVersion `ASCEND950` → NpuArch **DAV_3510** → 编译宏 `__NPU_ARCH__=3510`（arch35）。
- **触发条件**：目标架构 = DAV_3510 且算子类型为 vector 类（逐 tensor 逐元素向量计算，无 Cube / 无 Reduce / 无广播主路径），命中「DAV_3510 + vector 类 → 默认 RegBase」路线规则。
- **选择依据**（承接 DESIGN_PREP §1.3）：
  1. 目标架构 DAV_3510 且为纯逐元素向量算子，与 RegBase SIMD 向量能力高度契合。
  2. REQUIREMENTS §2 / 用户已明确 A5 走 RegBase 全新 kernel。
  3. 不依赖 A5 的 FP8 / 矩阵 / CCU / NDDMA 特性，仅用基础 RegBase 向量语义。
- **未选择路线**：SIMD/MemBase（Ascend C 高阶 API）仅作为 A2/A3（Ascend910B / Ascend910_93，DAV_2201）保留实现存在，语义不动、与 A5 并存；A5 不复用 A2/A3 kernel。
- **架构约束**：核数、UB 容量由 `PlatformAscendC` 运行时返回（DAV_3510 UB 典型 248 KB，核数因 SKU 而异），**禁止硬编码**；arch 维度通过 `__NPU_ARCH__` / arch35 目录隔离，由构建系统按 `AddConfig("ascend950")` 选择编译单元。
- **arch 维度分发**（承接 DESIGN_PREP §1.4）：
  - 保留 A2/A3：`op_kernel/fused_sgd.cpp` + `fused_sgd_f32.h` / `fused_sgd_f16_bf16.h` / `fused_sgd_base.h`（高阶 API，语义不动）。
  - 新增 A5 RegBase：`op_kernel/arch35/fused_sgd.cpp`（arch35 入口，TilingKey 路由）+ `op_kernel/arch35/fused_sgd_regbase.h`（RegBase body）。

### 3.2 模板划分总览

**EleWise Step 1 shape 判定（P-1 承接）**：spec `outputs[].shape_rule` 锁定 `params.shape = grads.shape`、`grads.shape = params.shape`、`y.shape = x.shape`，即同索引 params/grads/x（及各自输出）**shape 完全相同**，满足 EleWise Step 1「所有输入输出 shape 相同」判定。因此**每个 tensor 内部按逐元素独立计算，其多维 shape 展平为 dim0（元素总数）做 1D 线性处理**（各维度相乘得 dim0），无跨元素依赖、无广播主路径。DYNAMIC TensorList 只是把「多个独立 EleWise 张量」组织为一批，逐 tensor 处理时每个 tensor 均按上述 1D 线性模型展开（tensor 内部 tile 切分见 §3.4）。

**TilingKey 口径（与所复用 tiling 契约一致，HIGH 修订）**：所复用的权威 `op_host/fused_sgd_tiling.cpp` 为 **`SetTilingKey(0)` 单一静态 TilingKey**（见 `SetTilingData`），Host 侧不按 dtype emit 多个 TilingKey。**dtype 分支在 kernel 入口内选择**——沿用 A2/A3 `op_kernel/fused_sgd.cpp` 的 `ORIG_DTYPE_PARAMS` 分发模式，A5 RegBase 版在 arch35 入口按 dtype 编译期实例化对应模板（`<float,float>` / `<half,float>` / `<bfloat16_t,float>`），用 `ASCENDC_TPL_ARGS_DECL` / `ASCENDC_TPL_SEL_PARAM`（编译期 `if constexpr`）选择，**禁用废弃宏 `TILING_KEY_IS` / `BEGIN_TILING_DATA_DEF`**。「tiling 复用不改」与此口径自洽：Host 单一静态 key，dtype 路由发生在 arch35 kernel 编译期，不改动 tiling.cpp 的 TilingKey 逻辑。`grad_scale` 恒 float32，不参与 dtype 路由（Init 阶段以标量读入并求倒数）。shape/boundary 由运行期 tiling（`coreCalcMax`）与逐 tensor 循环处理。

**Host TilingKey 基线数量 = 1（静态 key=0）；kernel 内 dtype 编译期分支 = 3**：

| kernel 分支 | 触发条件（dtype params/grads/x） | dtype 覆盖 | shape/layout 覆盖 | 计算模板 `<T, ScalarT>` | 该分支存在的原因 |
|---|---|---|---|---|---|
| FP32 分支 | float32 | FLOAT | ND，每 tensor ≤ 8 维 | `<float, float>` | 全程 fp32 直接计算，无 Cast |
| FP16 分支 | float16 | FLOAT16 | ND，每 tensor ≤ 8 维 | `<half, float>` | 低精度输入：load→Cast(CAST_NONE)→fp32 融合链→Cast(CAST_RINT) 回 half，对齐 A2/A3 精度基线 |
| BF16 分支 | bfloat16 | BFLOAT16 | ND，每 tensor ≤ 8 维 | `<bfloat16_t, float>` | 低精度输入：load→Cast(CAST_NONE)→fp32 融合链→Cast(CAST_RINT) 回 bf16，对齐 A2/A3 精度基线 |

> spec 未声明 `op.paradigm_routing`，本算子按 dtype 单维路由（kernel 编译期），Host 侧 TilingKey 恒为 0（单一静态 key），模板划分表无「范式分区」列。
>
> **可选标量 `grad_scale=[1]` 合轴 trace（P-7 承接，broadcast/patterns.md §DimensionCollapse）**：grad_scale 原 shape=[1] 与元素张量 `grads`（展平 dim0）做 numpy 广播 → ① 补维：grad_scale 对齐到与 grads 同 rank（[1] → [1,...,1]）；② 标记广播轴：grad_scale 全部轴 size=1，均标记为广播轴（stride=0）；③ 合并：所有广播轴合并、非广播轴（grads 的 dim0）合并 → 剩 1 维；④ 判定 → **OneDim（纯 Elementwise，标量输入）**。由于合轴后 grad_scale 退化为单标量值，实现为 `Muls(grads, 1/grad_scale)`（Init 阶段 `GetValue(0)` 读入求倒数），**不物化广播缓冲、不进 VF 广播、不新增模板**。

### 3.3 TilingData 结构体

TilingData 字段须支撑模板选择、逐 tensor shape 推导、tile 大小、循环次数、边界处理与 UB 规划。字段设计（沿用 A2/A3 tiling 契约，DESIGN_PREP §0 确认 `op_host/fused_sgd_tiling.cpp/.h` SoC 无关、A5 复用）：

| 字段 | 含义 | 用途 |
|---|---|---|
| `tensorNum` / TensorList 数量 | DYNAMIC TensorList 内 tensor 个数 | 逐 tensor 循环上界 |
| `tensorsPerCore` / `usedCoreNum` | 每核处理的 tensor 数 / 实际使用核数 | 多核切分（逐 tensor 独立，无跨核归约） |
| `coreCalcMax` | 单核单次可处理的最大元素数 | UB tile 大小上界（由可用 UB 反算） |
| 逐 tensor 元素数 / 偏移数组 | 每个 tensor 的元素总数与在 TensorList 中的地址偏移 | shape 推导、DataCopyPad 循环次数、tail 计算 |
| 属性透传字段（weight_decay/momentum/lr/dampening/nesterov/maximize/is_first_step） | 7 个 SGD 属性 | Kernel 分支条件（scalar，不进 UB） |
| workspace 相关 | 复用 `sysWorkspaceSize`（LibApiWorkSpaceSize） | 本次不新增额外 workspace |

> 具体字段名与 A2/A3 现有 TilingData 一致（待补充：字段精确命名需回查 `op_host/fused_sgd_tiling.h`）；本次 A5 不改动 tiling 结构，仅要求 RegBase kernel 的 UB 布局与 `coreCalcMax` 契约一致。

### 3.4 Host 侧 Tiling 方案

- **shape / dtype 读取**：从输入 TensorList（params/grads/x）逐 tensor 读取 shape 与 dtype，透传规则直接对应 `spec.yaml`：`params.shape = grads.shape`、`params.dtype = grads.dtype`、`y.shape/y.dtype = x.shape/x.dtype`；grad_scale 恒 float32、shape=[1]。
- **属性读取**：读取 7 个属性（weight_decay/momentum/lr/dampening/nesterov/maximize/is_first_step），透传进 TilingData。
- **TilingKey 计算（复用不改，HIGH 修订）**：Host 侧 **`SetTilingKey(0)` 单一静态 TilingKey**，沿用权威 `fused_sgd_tiling.cpp`，**Host 不按 dtype emit 多个 TilingKey**。dtype 路由不在 Host、而在 **arch35 kernel 入口内编译期选择**（沿用 A2/A3 `ORIG_DTYPE_PARAMS` 分发模式，见 §3.2 与 §3.5）；kernel 内 dtype 分支用模板参数 + `ASCENDC_TPL_SEL_PARAM` 选择，**禁用废弃宏 `BEGIN_TILING_DATA_DEF` / `TILING_KEY_IS`**。
- **TilingData / workspace**：`coreCalcMax` 由 tiling 依可用 UB（`PlatformAscendC` 返回）反算；`usedCoreNum` / `tensorsPerCore` 按 tensor 数动态切分（`GetBlockDim()` 动态获取核数，**禁止写死核数**）；workspace 复用 `sysWorkspaceSize`。
- **边界**：`paramsRef->Size()==0`（空 TensorList）→ no-op（返回 ACLNN_SUCCESS）；单 tensor 元素数为 0 时跳过（`continue`）；这些逻辑沿用 A2/A3。
- spec 未声明 `op.paradigm_routing`，Host 侧无需读取 routing attribute 映射分区；Host TilingKey 恒为 0，dtype 分支在 kernel 编译期完成。

#### 3.4.1 多核切分模型：对 EleWise `tiling.md` per-element 模型的刻意偏离（P-3 留痕）

> **偏离声明**：EleWise 主范式 `tiling.md §一` 规定的多核切分模型为「**单一张量**元素总数 `dim0` → `coreNum`（保证每核 ≥ 4KB，`MIN_TILING_BITS=32768` bits）→ `blockFormer` 对齐 512 元素（`ELEM_ALIGN_FACTOR`）→ `blockNum`」，即**在一个张量内部按 dim0 元素切分到多核**。本算子**刻意偏离**该 per-element 模型，改用 **foreach-family「按 tensor 数切分」**（`usedCoreNum` / `tensorsPerCore`），理由如下：

1. **输入形态本质差异**：本算子输入为 DYNAMIC TensorList（多个独立张量、各张量 shape 互不相同、每张量 ≤ 8 维），不是 EleWise 单一张量。tiling.md 的 `dim0` 是「单张量展平元素总数」，无法直接表达「一批异构张量」的切分。
2. **多核负载单元 = tensor**：沿用 A2/A3 权威基线（REQUIREMENTS §0 硬约束「功能/边界与 A2/A3 完全一致」、DESIGN_PREP §4.3），多核切分单元为**整个 tensor**（`tensorsPerCore` 个 tensor 分给一个核），保证「逐 tensor 独立、无跨核归约」（对齐 spec `determinism` bitwise 可复现约束）；若改按 dim0 跨核切单张量，会破坏 A2/A3 既有 tensor 粒度切分契约。
3. **512 元素 / 4KB 最小粒度约束的承接位置**：本算子不在「多核（tensor 间）」层做 512/4KB 对齐，而是**把 tile 对齐下沉到「tensor 内部 tile 切分」层**（见 §3.4.2 与 §3.10）——即每个 tensor 内部按 `coreCalcMax` 切 tile 时保证 tile 按 **32B 块对齐**（与所复用 tiling.cpp:266 `alignSize` 一致：FP32=8 元素、FP16/BF16=16 元素），从而在 tensor 内部保留 Vector 指令效率与访存对齐收益。多核（tensor 间）层因负载单元是整 tensor，`MIN_TILING_BITS`（每核最小 4KB）语义退化为「每核至少分到 1 个非空 tensor」；空 TensorList / 元素数 0 的 tensor 按 §3.5 边界 `continue` 跳过。

> **结论**：本算子多核层沿用 A2/A3 foreach「按 tensor 切分」，是相对 tiling.md per-element 模型的**刻意设计选择**（异构 TensorList + A2/A3 一致性硬约束驱动），tile 对齐约束（32B 块对齐，见 §3.4.2 / §3.10）下沉到 tensor 内 tile 层承接，并非省略。

#### 3.4.2 tensor 内 tile 切分：首/尾 tile 模型（P-5 承接，对齐 tiling.md §二/§三 思想）

单个 tensor（元素数 `elemNum`）内部按 `coreCalcMax`（tile 上界，32B 块对齐见 §3.10）切 tile，采用 tiling.md §三「区分首/尾 block」的循环模型（此处「block」映射为「tensor 内 tile」）：

| 参数（tensor 内 tile 语义） | 含义 | 计算公式 |
|---|---|---|
| `tileFormer`（= `coreCalcMax`，32B 块对齐） | 每个满 tile 的元素数 | 见 §3.10 coreCalcMax 对齐公式 |
| `ubLoopOfFormer`（满 tile 循环次数） | 该 tensor 需要的 tile 循环数 | `(elemNum + tileFormer - 1) / tileFormer` |
| `ubTailOfTail`（尾 tile 元素数） | 最后一个不满 tile 的元素数 | `elemNum - (ubLoopOfFormer - 1) * tileFormer` |

- **首/尾 tile 循环差异**：满 tile 处理 `tileFormer` 个元素、循环 `ubLoopOfFormer - 1` 次；**尾 tile** 处理 `ubTailOfTail` 个元素（`ubTailOfTail` 可能 < `tileFormer`），单独处理。即 tiling.md §三「首/尾 block 循环次数与 tail 大小不同（`ubLoopOfFormerBlock ≠ ubLoopOfTailBlock`）」在本算子表现为「tensor 内满 tile 与尾 tile 的元素数不同」，由 VF 侧 `UpdateMask<float>` 生成 `MaskReg` 控制尾 tile 有效 lane（见 §3.5）。
- **说明**：因多核单元是整 tensor（§3.4.1），本算子无「跨核首/尾 block」概念，首/尾区分落在**每个 tensor 内部的 tile 维度**；不同 tensor 因 `elemNum` 不同，各自的 `ubLoopOfFormer` / `ubTailOfTail` 独立计算。

### 3.5 Kernel 侧计算方案

RegBase 逐元素融合链，外层 shell（普通 kernel-side）+ 内层 VF（`__VEC_SCOPE__` + RegTensor 融合链）。融合 SGD 计算链（缩放+g̃回写 → maximize → weight_decay → 动量更新 → nesterov/final → param 更新，共 6 个计算阶段，其中 grads 回写内嵌于缩放阶段）逐步对齐 A2/A3 kernel 语义（承接 REQUIREMENTS §4.1 / spec `composition`）。

**模板实例化（kernel 编译期，非 Host TilingKey）**：`<T, ScalarT>` 按 dtype 在 arch35 kernel 入口内选择（`<float,float>` / `<half,float>` / `<bfloat16_t,float>`），编译期 `if constexpr` 分发；Host 侧 TilingKey 恒为 0（单一静态 key，见 §3.2/§3.4）。

**Init**：
- 解析 DYNAMIC TensorList（`ListTensorDesc` / `GetDataPtr` / `GetDesc`）获取每个 tensor 的地址与 shape。
- 读取 7 个属性到标量；若 grad_scale 存在，以 `GetValue(0)` 读入并求倒数 `1/grad_scale`（对齐 A2/A3 `fused_sgd_f32.h`，避免 VF 内张量除法与广播）。
- 建立 UB buffer（TPipe/TQue<VECIN/VECOUT>，Double Buffer `BUFFER_NUM=2`）。

**Process（逐 tensor 循环 → 逐 tile 循环）**：对本核负责的每个 tensor（多核层按 tensor 切分，见 §3.4.1），按 §3.4.2 的首/尾 tile 模型切 tile：满 tile 循环 `ubLoopOfFormer - 1` 次、每次处理 `tileFormer`（= `coreCalcMax`，32B 块对齐）个元素，逐 tile 执行 CopyIn → Compute(VF) → CopyOut；**尾 tile** 单独处理 `ubTailOfTail` 个元素（可能小于 `tileFormer`）。满 tile 与尾 tile 的元素数不同（`ubTailOfTail ≠ tileFormer`），尾 tile 由 VF 侧 `UpdateMask<float>` 控制有效 lane。不同 tensor 因 `elemNum` 不同，各自 `ubLoopOfFormer` / `ubTailOfTail` 独立计算。

**CopyIn**：`DataCopyPad` 将 params/grads、以及有动量时的 x 从 GM 搬入 UB（非 32B 对齐场景必用 DataCopyPad，沿用 A2/A3 对齐约定）。

**Compute（VF，`__VEC_SCOPE__`）融合链**（逐步对齐 A2/A3 `fused_sgd_f32.h:123-181` / `fused_sgd_f16_bf16.h:140-202`；fp16/bf16 先 `Load`+`Cast(CAST_NONE)` 升 fp32，fp32 直接 `Load`）。**关键顺序（HIGH 修订）：grads 回写发生在 Step 1 缩放之后、Step 2 maximize 之前——回写的是缩放后但尚未取负的 g̃，绝不能挪到链末尾**（否则会回写被 maximize 污染 / 被 weight_decay·momentum 覆盖的错误值）：
1. **梯度缩放（含 g̃ 立即回写）**：`g_scaled = grads * (1/grad_scale)`（`Muls`）；**紧随缩放立即回写 grads**——fp32 直接、fp16/bf16 先 `Cast(CAST_RINT)` 降回窄类型，经 `V_MTE3` 同步后 `DataCopyPad(gmGradsRef, g̃)`，再 `MTE3_V` 同步（对齐 A2/A3 mid-chain 回写）。grad_scale 为空时 `g_scaled = grads`、**不缩放也不回写 grads**（A2/A3 仅在 `hasGradScale` 为真时回写）。
2. **最大化**：maximize 时 `g_max = -g_scaled`（`Muls(-1)`，原位覆盖 g_scaled）；否则 `g_max = g_scaled`。**此步及之后对 grads 缓冲的覆盖不再回写 GM**。
3. **权重衰减**：`g_wd = g_max + weight_decay * params`（`Muls(weight_decay)` + `Add`；weight_decay=0 时跳过整步，`g_wd = g_max`）。
4. **动量更新**：有动量且 is_first_step → `v_next = g_wd`；有动量非首步 → `v_next = momentum*x + (1-dampening)*g_wd`（`Muls`+`Muls`+`Add`）；动量 `v_next` 经 `V_MTE3`/`MTE3_V` 同步立即回写 GM（对齐 A2/A3）。**无动量分支：整个 Step 4 块跳过，grads 缓冲保持 `g_wd` 直接进 Step 6，`v` 不更新、`y` 不写回**。
5. **nesterov / final grad（仅有动量时进入）**：有动量且 nesterov → `g_final = g_wd + momentum*v_next`（`Muls`+`Add`，须在 `v_next` 回写 GM 之后计算）；有动量非 nesterov → `g_final = v_next`。**无动量时不进入本步**（grads 缓冲即 `g_wd`，见 Step 4）。
6. **参数更新**：`params = params - lr * g_final`（`Muls(lr)`+`Sub`），经 `V_MTE3` 同步后 `DataCopyPad(gmParamsRef, params)` 回写（始终执行）。

fp16/bf16 各输出（grads@Step1 / momentum@Step4 / params@Step6）在回写前均 `Cast(CAST_RINT)` 降回原窄类型；tail 通过 `UpdateMask<float>` 生成 `MaskReg` 控制有效 lane。

> **与 A2/A3 权威实现的对齐要点**：grads_ref 在整条链中**只在 Step 1（缩放后、maximize 前）回写一次**，链末尾**没有独立的 grads 回写步骤**；params 在 Step 6 回写；momentum/y 在 Step 4（有动量时）回写。三处 GM 回写点均在链中途 / 链末，各自紧跟 V↔MTE3 同步。

**CopyOut**：链中途 / 链末的三处 GM 回写（grads@Step1 仅缩放生效、momentum/y@Step4 仅有动量、params@Step6 始终）由 `DataCopyPad` 完成，**各回写点均需 V↔MTE3 同步**（`V_MTE3` / `MTE3_V`，对齐 A2/A3）；尤其 **grads 回写严格在 maximize 之前（Step 1 内）**、**nesterov 分支须在动量 v_next 写回 GM 之后再计算 `g_final`**（REQUIREMENTS §8.1）。

**边界 case（与 spec 一致）**：
- 空 TensorList（`paramsRef->Size()==0`）→ no-op。
- 单 tensor 元素数为 0 → 跳过（`continue`）。
- 动量 x 为空 → 走无动量分支（`g_final = g_wd`，不写 y）。
- grad_scale 为空 → 跳过 Step 1 缩放、不回写 grads。
- is_first_step 在无动量时无效（仅告警，OP_LOGW）。
- rank ≤ 8、逐元素同 shape、无广播主路径（grad_scale=[1] 标量按 OneDim 处理）。

### 3.6 API 映射

| 计算步骤 | Ascend C API | 参数签名 | 平台验证 | dtype 支持 | 约束说明 | 替代方案 |
|---|---|---|---|---|---|---|
| Step1 梯度缩放 `grads*(1/gs)` | `Muls` | `Muls(dst,src,scalar,mask)` | DAV_3510 已验证 | fp32（中间） | 除法转标量乘 `1/grad_scale`，避免 VF 张量除法/广播 | — |
| Step2 最大化 `-g_scaled` | `Muls` | `Muls(dst,src,-1,mask)` | DAV_3510 已验证 | fp32 | maximize 分支 | — |
| Step3 权重衰减 `g_max+wd*params` | `Muls`+`Add`（基线，对齐 A2/A3） | `Add(dst,s0,s1,mask)` | DAV_3510 已验证 | fp32 | A2/A3 权威用 `Muls`+`Add`（`fused_sgd_f32.h:139-141`）；融合乘加优化见备注 | 融合乘加：`MulAddDst`/`Mull`（VF 内）或 `Axpy`（作用域待确认） |
| Step4 动量更新 | `Muls`+`Muls`+`Add`（基线，对齐 A2/A3） | 同上 | DAV_3510 已验证 | fp32 | 首步/非首步分支，A2/A3 用 `Muls`+`Muls`+`Add`（`fused_sgd_f32.h:151-155`） | 融合乘加见备注 |
| Step5 nesterov 合并 | `Muls`+`Add`（基线，对齐 A2/A3） | 同上 | DAV_3510 已验证 | fp32 | 须在 v_next 回写 GM 后计算（`fused_sgd_f32.h:164-166`） | 融合乘加见备注 |
| Step6 参数更新 `params-lr*g_final` | `Muls`+`Sub`（基线，对齐 A2/A3） | `Sub(dst,s0,s1,mask)` | DAV_3510 已验证 | fp32 | A2/A3 用 `Muls`+`Sub`（`fused_sgd_f32.h:175-177`） | — |
| 二元乘（张量形态 `momentum*x`） | `Mul` | `Mul(dst,s0,s1,mask)` | DAV_3510 已验证 | fp32 | 参考 foreach_addcmul_scalar | — |
| 精度升/降 | `Cast` | `Cast(...,RoundMode)` | DAV_3510 已验证 | fp16/bf16↔fp32 | 入 CAST_NONE，出 CAST_RINT（round mode 写码回查 `RoundMode`） | — |
| UB→Reg 加载（含升 fp32） | `Load` / `LoadAlign`（helper `LoadOneTensorForDtypeT<T>`） | 见 SDK header | DAV_3510 已验证 | 全 dtype | 同仓 foreach_utils/arch35 helper 已封装 | — |
| Reg→UB 存回（含降窄类型） | `Store` / `StoreAlign`（helper `StoreOneTensorForDtypeT<T>`） | 见 SDK header | DAV_3510 已验证 | 全 dtype | 同仓 helper 已封装 | — |
| tail 有效通道控制 | `UpdateMask<float>` / `MaskReg` | `maskReg=UpdateMask<float>(sreg)` | DAV_3510 已验证 | — | VL=VRegSize/sizeof(float) | — |
| 寄存器计算容器 | `RegTensor<float>` / `RegTensor<T>` | — | DAV_3510 已验证 | fp16/bf16 用 `RegTensor<float>` 中间 | — | — |
| GM↔UB 搬运 | `DataCopyPad` | — | DAV_3510 已验证 | 全 dtype | 非 32B 对齐必用 | — |
| TensorList 解析 | `ListTensorDesc` / `GetDataPtr` / `GetDesc` | — | DAV_3510 已验证 | — | 沿用 A2/A3 写法 | — |
| UB buffer / pipeline | `TPipe` / `TQue<VECIN/VECOUT>` / `LocalTensor` | — | DAV_3510 已验证 | — | RegBase 外层 shell 仍用 TPipe/TQue | — |
| 同步 | `PipeBarrier<PIPE_V>` / `SetFlag`/`WaitFlag` | — | DAV_3510 已验证 | — | 链中途 GM 回写需 V↔MTE3 同步 | — |

> **计算基线以 A2/A3 权威实现（`fused_sgd_f32.h`/`fused_sgd_f16_bf16.h`）为准：全部乘加用 `Muls`+`Add`/`Sub`，不强制依赖融合乘加 API**。若写码时确认 VF 内有 VF-safe 的 FusedMulAdd（`MulAddDst`/`Mull`）可作等价优化；**`Axpy` 的 VF 作用域待确认**（RegBase 白名单将 `Axpy` 列于 kernel-side Binary compute 行，VF Binary reg compute 行的 FusedMulAdd surface 为 `MulAddDst`/`Mull`），故设计不在 VF 内承诺 `Axpy`——若确需融合乘加，优先 `MulAddDst`/`Mull`，否则退回 `Muls`+`Add`。最终参数签名 / 模板默认值 / round mode 须在写代码时回查 CANN 9.0.0 `basic_api/reg_compute/` header。

### 3.7 API 验证记录

（承接 DESIGN_PREP §3；验证来源：`ascendc-regbase-best-practice` RegBase API 白名单 + 同仓真实 RegBase 参考实现 `foreach_addcmul_scalar_regbase.h`，已编译运行；候选 API 已与 regbase API 白名单交叉验证。）

| API 名称 | 官方文档路径或来源 | 通配符搜索结果 | 验证状态 | 备注 |
|---|---|---|---|---|
| `Muls` | RegBase 白名单 Scalar reg compute | 已确认 | 已验证 | `Muls(dst,src,scalar,mask)`，mask 控制有效 lane |
| `Add` | RegBase 白名单 Binary reg compute | 已确认 | 已验证 | `Add(dst,s0,s1,mask)` |
| `Sub` | RegBase 白名单 Binary reg compute | 已确认 | 已验证 | `Sub(dst,s0,s1,mask)` |
| `Mul` | RegBase 白名单 Binary reg compute | 已确认 | 已验证 | 参考 foreach_addcmul_scalar |
| `Axpy` | RegBase 白名单 **kernel-side** Binary compute（FusedMulAdd 家族） | 已确认 | **VF 作用域待确认** | 白名单将 `Axpy` 列于 kernel-side 行；VF Binary reg compute 行的 FusedMulAdd surface 为 `MulAddDst`/`Mull`。设计不在 VF 内承诺 `Axpy`——计算基线用 `Muls`+`Add`（对齐 A2/A3）；若需 VF 融合乘加，写码时回查 `reg_compute/` header 确认 `MulAddDst`/`Mull` 或 `Axpy` 是否有 VF-safe 形态 |
| `MulAddDst` / `Mull`（VF 融合乘加，可选优化） | RegBase 白名单 VF Binary reg compute（FusedMulAdd surface） | 已确认 | **可选，写码回查** | 仅作 `Muls`+`Add` 的等价 VF 优化；不采用则退回 A2/A3 基线 `Muls`+`Add`，不影响功能一致性 |
| `Cast` | RegBase 白名单 Conversion | 已确认 | 已验证 | 入 CAST_NONE、出 CAST_RINT；round mode 写码回查 `RoundMode` |
| `Load`/`LoadAlign`（helper `LoadOneTensorForDtypeT<T>`） | RegBase 白名单 Reg load/store；同仓 foreach_utils/op_kernel/arch35 helper | 已确认 | 已验证 | UB→Reg 加载并按 dtype 升 fp32 |
| `Store`/`StoreAlign`（helper `StoreOneTensorForDtypeT<T>`） | RegBase 白名单 Reg load/store；同仓 helper | 已确认 | 已验证 | Reg→UB 存回并按 dtype 降窄类型 |
| `UpdateMask<float>` / `MaskReg` | RegBase 白名单 Mask helpers | 已确认 | 已验证 | `maskReg=UpdateMask<float>(sreg)`，VL=VRegSize/sizeof(float) |
| `RegTensor<float>` / `RegTensor<T>` | RegBase 白名单 VF 路径 types | 已确认 | 已验证 | fp16/bf16 用 `RegTensor<float>` 中间计算 |
| `DataCopyPad` | RegBase 白名单 Data movement | 已确认 | 已验证 | 非 32B 对齐必用，沿用 A2/A3 |
| `ListTensorDesc` / `GetDataPtr` / `GetDesc` | 沿用 A2/A3 `fused_sgd_f32.h`（kernel_operator_list_tensor_intf.h） | 已确认 | 已验证 | DYNAMIC TensorList 逐 tensor 解析 |
| `TPipe` / `TQue<VECIN/VECOUT>` / `LocalTensor` | RegBase 白名单 / RegBase 开发指南 | 已确认 | 已验证 | RegBase 外层 shell 仍用 TPipe/TQue |
| `PipeBarrier<PIPE_V>` / `SetFlag`/`WaitFlag` | RegBase 白名单 Sync | 已确认 | 已验证 | 链中途 GM 回写需 V↔MTE3 同步 |

后续动作：无待验证 API；写代码时逐一回查 CANN 9.0.0 `basic_api/reg_compute/` header 确认精确签名与 round mode 枚举。

### 3.8 数据流设计

三级内存层次：GM ↔ UB（DataCopyPad）↔ RegTensor（VF load/store），中间值尽量留寄存器减少 GM 往返（承接 DESIGN_PREP §4.3）。

按 tensor、按 tile 的数据流（单 tile）：

1. **CopyIn（MTE2）**：`DataCopyPad` 从 GM 搬 params、grads 到 UB inQue；有动量时搬 x。
2. **Load + Cast（VF 入口）**：`Load` UB→RegTensor；fp16/bf16 经 `Cast(CAST_NONE)` 升 fp32（fp32 直接用）。
3. **Compute（V，`__VEC_SCOPE__`）**：执行 §3.5 融合链，中间值（g_scaled/g_max/g_wd/v_next/g_final）保留在 RegTensor，不外漏到输出（spec `invariants.no_leak`）。
4. **Store + Cast（VF 出口）**：fp16/bf16 经 `Cast(CAST_RINT)` 降回窄类型；`Store` RegTensor→UB outQue。
5. **GM 回写（MTE3，链中途 + 链末，与 §3.5 同步，HIGH 修订）**：`DataCopyPad` 从 UB 写回 GM，回写点及时序严格对齐 A2/A3——
   - **grads（仅缩放生效）**：在 **Step 1 缩放之后、maximize（Step 2）之前** 立即回写缩放后的 g̃（尚未取负），插 `V_MTE3`/`MTE3_V` 同步。**不在链末尾回写 grads**（否则回写值会被 maximize / weight_decay / 动量污染）。
   - **y/momentum（仅有动量）**：在 Step 4 动量更新后回写 v_next，插 `V_MTE3`/`MTE3_V` 同步；nesterov 须在 v_next 写回后再算 g_final。
   - **params（始终）**：在 Step 6 参数更新后回写 θ_{t+1}，插 `V_MTE3` 同步。

Double Buffer（`BUFFER_NUM=2`）覆盖 MTE2/V/MTE3 流水，多 tile / 多 tensor 间重叠搬运与计算。

### 3.9 内存管理

| 区域 | 用途 | 大小公式 | dtype 影响 |
|---|---|---|---|
| UB inQue（FP32 分支） | params+grads+momentum 三份输入 | `coreCalcMax * sizeof(float) * 3 * BUFFER_NUM` | element size = 4B |
| UB outQue（FP32 分支） | params+grads+momentum 三份输出 | `coreCalcMax * sizeof(float) * 3 * BUFFER_NUM` | element size = 4B |
| UB inQue（FP16/BF16 分支） | 窄类型三份 + fp32 三份 | `coreCalcMax * (sizeof(T)+sizeof(float)) * 3 * BUFFER_NUM` | 窄类型 2B + fp32 4B |
| UB outQue（FP16/BF16 分支） | fp32 三份（Store 前 Cast 回窄类型） | `coreCalcMax * sizeof(float) * 3 * BUFFER_NUM` | fp32 中间 4B |
| RegTensor（VF 内） | 融合链中间值（g_scaled/g_max/g_wd/v_next/g_final） | 寄存器，不占 UB 预算 | fp16/bf16 用 `RegTensor<float>` |
| scalar/register 元数据 | 7 属性 + `1/grad_scale` + tensor 偏移/shape | 标量寄存器，不进 UB | — |
| workspace | 复用 `sysWorkspaceSize`（LibApiWorkSpaceSize） | 沿用 tiling，无新增 | — |

- **Double Buffer 决策**：`BUFFER_NUM=2`，沿用 A2/A3，覆盖 MTE2/V/MTE3 流水。
- **对齐**：32 字节块对齐搬运，非对齐用 `DataCopyPad`。
- **UB tile 32B 块对齐（与所复用 tiling 一致，MED 修订）**：`coreCalcMax`（即 tile 元素上界 `tileFormer`）须按 **32B 块对齐**——权威 `fused_sgd_tiling.cpp:266,271` 用 `alignSize = dtypeSize==FP32 ? ONE_BLK_NUM_FP32(=8) : ONE_BLK_NUM(=16)`，即 **FP32=8 元素、FP16/BF16=16 元素**（对应 32B 一个 block），对齐公式 `coreCalcMax = maxElemNum / alignSize * alignSize`（`maxElemNum` 为可用 UB 反算得到的未对齐上界，见 §3.10）。**此处对齐粒度为 32B 块，非 256B**；tiling.cpp 复用不改，RegBase kernel 的 UB 布局必须与该 32B 块对齐的 `coreCalcMax` 契约一致。
- `coreCalcMax` 由 tiling 依可用 UB（`PlatformAscendC` 返回）反算并 **32B 块对齐**，保证总 UB ≤ 可用 UB；UB 布局须与 tiling `coreCalcMax` 契约一致（窄类型区与 fp32 区偏移布局对齐 A2/A3 `fused_sgd_f16_bf16.h`）。

### 3.10 UB 容量验证

> **公式级承接说明（以所复用 tiling.cpp 为唯一权威基线，HIGH/MED 修订）**：本节 `coreCalcMax`（= `tileFormer`）反算**直接采用权威 `fused_sgd_tiling.cpp:257-271` 的实际公式**，不再引入与 tiling 契约冲突的估算口径。tiling.cpp 实际计算为：`tBuffersize = BUFFER_NUM * BYTE_ONE_BLK = 2 * 32B = 64B`（即 `extraSize = 64B`）；`bufferSize = ubSize - 64B`；`coreCalcMax = bufferSize / coreOnesize / alignSize * alignSize`。其中每元素占用 `coreOnesize` 与对齐 `alignSize` 分 dtype，取值见 3.10.1。**FP16/BF16 分支即 EleWise Step 2 升精度分支**（低精度输入 Cast→FP32 计算→Cast，spec `accumulator_dtype: float32`）；FP32 分支为原 dtype 直算分支。**本节所有取值与 tiling.cpp 逐行对齐，无「运行时 TODO」占位。**

#### 3.10.1 公式参数（本算子代入值）

| 参数 | 本算子取值 | 依据（tiling.cpp 行号） |
|---|---|---|
| `bufferNum`（`BUFFER_NUM`） | 2（Double Buffer） | tiling.cpp:39；§3.9；对齐 A2/A3 |
| `elemBytes`（`dtypeSize_`，窄类型输入） | FP16/BF16 = 2B；FP32 = 4B | tiling.cpp:254-256 |
| `sizeof(float)`（`FP32_DTYPE_SIZE`） | 4B | tiling.cpp:41 |
| **`coreOnesize`（每元素 UB 占用，Byte/元素）** | **FP32 = 48B**；**FP16/BF16 = 60B** | tiling.cpp:261-265：FP32 `= FP32*3*2*BUFFER_NUM = 4*3*2*2 = 48B`；FP16/BF16 `= ((dtypeSize+FP32)*3 + FP32*3)*BUFFER_NUM = ((2+4)*3 + 4*3)*2 = (18+12)*2 = 60B` |
| **`extraSize`（`tBuffersize`，额外预留）** | **64B**（`= BUFFER_NUM * BYTE_ONE_BLK = 2 * 32B`） | tiling.cpp:257（并非未知量，所复用 tiling 已固定为 64B，直接代入） |
| **`alignSize`（32B 块对齐，元素）** | **FP32 = 8 元素、FP16/BF16 = 16 元素**（即一个 32B block） | tiling.cpp:266：`alignSize = dtypeSize==FP32 ? ONE_BLK_NUM_FP32(=8) : ONE_BLK_NUM(=16)` |

#### 3.10.2 UB 预算与 coreCalcMax 反算公式

> 反算公式统一为 tiling.cpp:271 的 `coreCalcMax = (ubSize - extraSize) / coreOnesize / alignSize * alignSize`（`ubSize` 单位 Byte，`coreOnesize`/`extraSize` 见 3.10.1；等价于「先按每元素 Byte 占用整除，再向下取 `alignSize` 元素整数倍」）。

| 平台 | 可用 UB（`ubSize`） | 分支 | `coreOnesize`（每元素 Byte 占用，= tiling.cpp `coreOnesize`） | `coreCalcMax` 反算（32B 块对齐） |
|---|---|---|---|---|
| DAV_3510（Ascend950） | 典型 248 KB（`PlatformAscendC` 运行时返回，**禁止硬编码**） | **FP32 直算** | `FP32 * 3 * 2 * BUFFER_NUM = 4*3*2*2 =` **48B/元素**（三路 params/grads/x，in+out 共 6 份 fp32 = `sizeof(float)*3*2`，再 ×BUFFER_NUM=2） | `coreCalcMax = (ubSize - 64) / 48 / 8 * 8`（`alignSize=8` 元素） |
| DAV_3510（Ascend950） | 同上 | **FP16/BF16 升精度** | `((dtypeSize + FP32) * 3 + FP32 * 3) * BUFFER_NUM = ((2+4)*3 + 4*3)*2 = (18+12)*2 =` **60B/元素**（窄类型三路 + fp32 中间三路 = `(elemBytes+sizeof(float))*3` in、`sizeof(float)*3` out，再 ×BUFFER_NUM=2） | `coreCalcMax = (ubSize - 64) / 60 / 16 * 16`（`alignSize=16` 元素） |

> **注（`coreOnesize` 与 §3.9 布局对齐，HIGH 修订）**：FP16/BF16 分支每元素占用直接取 tiling.cpp:264 的 **60B**（不再用 36B 估算口径）。60B 拆解 = `((dtypeSize + FP32) * 3 + FP32 * 3) * BUFFER_NUM`：`(dtypeSize + FP32) * 3` = 窄类型输入 3 路各 `elemBytes` + 对应 fp32 中间 3 路各 `sizeof(float)`（对齐 f16_bf16.h:92 `inQue = coreCalcMax*(sizeof(T)+sizeof(float))*3`）；`FP32 * 3` = fp32 输出 3 路（对齐 f16_bf16.h:93 `outQue = coreCalcMax*sizeof(float)*3`）；整体 `* BUFFER_NUM` 即 Double Buffer 对 in/out 两组的翻倍。**fp32 中间随 in/outQue 一并计入 Double Buffer 翻倍**（与 tiling.cpp 一致），故每元素 60B，不是「fp32 中间不翻倍」的 36B。FP32 分支 48B 与 tiling.cpp:262 一致，无需改。

**验证结论（数值代入，HIGH 修订）**：以 FP16/BF16 升精度分支（每元素 60B、`extraSize=64B`、`alignSize=16`）为约束上界。以 248 KB（= 253952 B）典型值代入：`coreCalcMax = (253952 - 64) / 60 / 16 * 16 = 253888 / 60 = 4231 → /16*16 = 4224` 元素。FP32 分支（每元素 48B、`alignSize=8`）：`coreCalcMax = (253952 - 64) / 48 / 8 * 8 = 5289 → /8*8 = 5288` 元素。tiling 保证 `总 UB 使用 = coreCalcMax * coreOnesize + extraSize ≤ ubSize`（FP16/BF16：`4224*60 + 64 = 253504 ≤ 253952` ✅；FP32：`5288*48 + 64 = 253888 ≤ 253952` ✅）。实际 `ubSize` 由 Host tiling 按运行时 `PlatformAscendC` 返回值计算，**禁止硬编码 248KB**（上述仅为典型值验证）。**验证通过 ✅（与 tiling.cpp:257-271 逐行一致，无运行时 TODO）**。

#### 3.10.3 契约固定项（复用 tiling 已确定，无运行时 TODO）

- **`extraSize` = 64B（已固定）**：所复用 tiling.cpp:257 `tBuffersize = BUFFER_NUM * BYTE_ONE_BLK = 2 * 32B = 64B`，`bufferSize = ubSize - 64B`。并非未知量，直接代入 64B，不留运行时占位。
- **`coreOnesize`（每元素占用）已固定**：FP32 = 48B、FP16/BF16 = 60B（tiling.cpp:262-264）。RegBase kernel 的 UB 布局须与该每元素占用契约一致（窄类型三路 + fp32 中间三路，in/out 均随 `BUFFER_NUM=2` Double Buffer 翻倍，对齐 `fused_sgd_f16_bf16.h:92-93`）；若 RegBase 实现另需 VF tmpBuffer，须在**不改动 tiling.cpp**的前提下自 UB 预算内消化，或走独立缓冲，不改 `coreOnesize`/`extraSize` 契约。
- **对齐粒度 = 32B 块**：FP32=8 元素、FP16/BF16=16 元素（tiling.cpp:266），非 256B。`coreCalcMax` 由 tiling 依可用 UB 反算并按 32B 块对齐落值。
- **核数**：不写死，`GetBlockDim()` / tiling `usedCoreNum` 动态获取；`ubSize` 由 `PlatformAscendC` 返回，禁止硬编码 248KB。

## 4. 性能优化

### 4.1 并行策略

- **核间切分**：按 TensorList 中的 tensor 与元素总量做多核切分，逐 tensor 独立处理，**无跨核归约**（满足 spec `determinism.partition_constraint`：多核切分不影响结果，bitwise 可复现）。核数由 `PlatformAscendC` 运行时返回、`GetBlockDim()` / tiling `usedCoreNum` 动态获取，**禁止硬编码核数**（DESIGN_PREP §4.1/§4.3）。
- **block 维度**：沿用现有 A2/A3 tiling 契约，单核单次处理 `coreCalcMax` 个元素（`coreCalcMax` 由 tiling 依可用 UB 反算）；RegBase kernel 的 UB 布局须与 tiling `coreCalcMax` 契约一致。
- **tile 粒度与负载均衡**：逐元素为访存密集型，展平为 1D 线性处理（Elewise 场景路由：所有输入输出同 shape → 展平 dim0 线性处理）；按 tensor 数 `tensorsPerCore` 均分至各核；元素数按 512 的倍数对齐、每核至少 4KB 数据（Elewise 通用规则），尾 block 数据量可能小于首 block，循环次数与 tail 大小单独处理。
- **广播说明**：主路径无广播（params/grads/x 同 shape 逐元素）；可选标量 `grad_scale=[1]` 的除法在 Init 阶段以 `GetValue(0)` 读入并求倒数，实现为 `Muls(1/grad_scale)`，**不物化广播缓冲、不进入 VF 广播**（DESIGN_PREP §1.2/§3.3）。

### 4.2 流水线设计

- **Double Buffer**：沿用 A2/A3 的 `BUFFER_NUM=2`，覆盖 MTE2（CopyIn）/ V（Compute）/ MTE3（CopyOut）三级流水（DESIGN_PREP §4.2）。
- **CopyIn/Compute/CopyOut 流水**：GM ↔ UB 用 `DataCopyPad`（非 32 字节对齐必用，沿用 A2/A3 对齐约定）；UB ↔ RegTensor 用 VF load/store helper（`LoadOneTensorForDtypeT` / `StoreOneTensorForDtypeT`）；中间值尽量留寄存器，减少 GM 往返（三级内存层次 GM ↔ UB ↔ RegTensor）。
- **同步策略**：简单逐元素默认按 stage 顺序即可；**链中途 grads/momentum 的 GM 回写点需 `V↔MTE3`（`V_MTE3` / `MTE3_V`）同步**，对齐 A2/A3；尤其 nesterov 分支须在动量写回 GM 之后再计算 `g_final = ḡ + μ·v_{t+1}`（DESIGN_PREP §4.3、REQUIREMENTS §8.1）。

### 4.3 性能目标与基线

- REQUIREMENTS §7 明确**无强制性能指标**（本次为平台功能对齐需求）。性能验收为可选：若执行，对标 A2/A3 同规模用例的相对加速比或带宽利用率。
- 以功能正确和基础带宽利用率（访存密集型逐元素向量吞吐）为验收起点。

## 5. 风险评估

### 5.1 API 风险

- **平台/dtype 支持**：候选 RegBase API（`Muls`/`Add`/`Sub`/`Mul`/`Axpy`/`Cast`/`Load`/`Store`/`UpdateMask`/`RegTensor`/`MaskReg` 等 VF 内层，`DataCopyPad`/`ListTensorDesc`/`TPipe`/`TQue` 等外层 shell）在 DAV_3510 均已验证可用，且已被同仓真实 arch35 实现（`foreach_addcmul_scalar_regbase.h`，已编译运行）使用，**无待验证项、无约束冲突**（DESIGN_PREP §3.1/§3.2/§3.3）。dtype 覆盖 float32/float16/bfloat16（grad_scale 恒 float32），与 A2/A3 一致。
- **参数签名残余风险**：VF 侧 API 的精确参数签名、mask 用法、`RoundMode` 取值与模板默认值须在写代码时回查 CANN 9.0.0-beta.2 `basic_api/reg_compute/` header，禁止凭函数名猜测（DESIGN_PREP §3 表头、§7 风险①）。
- **平台差异**：A5 走 RegBase 全新 kernel，与 A2/A3 高阶 API kernel 并存、互不影响；不得改动 A2/A3 既有语义与精度基线（REQUIREMENTS §0/§8.4）。
- **TilingKey 路由约束**：DESIGN.md / 生成代码一律用模板参数 `ASCENDC_TPL_ARGS_DECL` / `ASCENDC_TPL_SEL_PARAM`（编译期 `if constexpr`），**禁用废弃宏 `TILING_KEY_IS` / `BEGIN_TILING_DATA_DEF`**（即便 foreach 参考出现该废弃宏也不采用，仅作结构参考）。

### 5.2 精度风险

- **数值容差**（承接 spec `numerical_tolerance`，MERE/MARE Threshold 单标杆）：FP16 = 2^-10（≈9.77e-4）、BF16 = 2^-7（≈7.81e-3）、FP32 = 2^-13（≈1.22e-4）；通过标准为 MERE < Threshold 且 MARE < 10 × Threshold。**A5 精度基线 = A2/A3**（同为低精度输入 FP32 中间计算）。
- **精度策略**（spec `accumulator_dtype: float32`）：fp16/bf16 输入 `Cast(CAST_NONE)` 升 fp32 → 全程 fp32 融合链 → `Cast(CAST_RINT)` 降回原 dtype 写回；fp32 输入全程 fp32。**`CAST_RINT` 舍入模式须匹配 A2/A3** 以对齐精度基线（DESIGN_PREP §3.3/§7 风险③）。
- **数值稳定性**：spec `numerical_stability.required: false`（无需 max-subtraction 等稳定化技巧），逐元素融合链无额外稳定化处理。
- **极端输入**（承接 spec `extreme_inputs`）：含单个 NaN → 逐元素传播到对应位置（`produces_nan`）；含单个 +inf → 逐元素传播（`matches_oracle`）；全零输入（params=grads=x=0）→ params 不变、动量为 0（`matches_oracle`）。逐元素无跨元素依赖，异常值天然按位置传播。
- **确定性**（承接 spec `determinism`）：`required: true`；逐元素运算、无跨元素累加 / 无归约（`accumulation_order: none`），按 tensor 独立切分、无跨核归约，`bitwise_reproducible: true`。

### 5.3 性能风险

- **UB 容量**：`coreCalcMax` 由 tiling 依可用 UB（`PlatformAscendC` 返回，DAV_3510 典型 248KB，禁止硬编码）反算，须保证总 UB 使用 ≤ 可用 UB（§3.10 逐项核算）。FP16/BF16 分支需额外 fp32 中间 buffer（窄类型三份 + fp32 三份），UB 压力高于 FP32 分支，`coreCalcMax` 相应减小。
- **带宽**：访存密集型逐元素算子，性能主要受 GM ↔ UB 搬运带宽约束；Double Buffer 掩盖搬运与计算。
- **workspace**：复用现有 tiling `sysWorkspaceSize`（LibApiWorkSpaceSize），本次不新增额外 workspace（REQUIREMENTS §8.2）。
- **多 dtype / 尾块**：3 个 TilingKey（FP32/FP16/BF16 分支）；尾 block 数据量可能小于首 block，循环次数与 tail 大小单独处理（Elewise 首尾 block 区分规则），避免尾块处理错误或效率下降。
- **广播**：主路径无广播（标量除法转 `Muls`），无 broadcast 性能开销。

### 5.4 应对措施

- 写码前回查 CANN 9.0.0-beta.2 `basic_api/reg_compute/` header 确认 VF API 精确签名、mask 与 `RoundMode`，并对照同仓 `foreach_addcmul_scalar_regbase.h` 真实用法。
- 精度：fp16/bf16 严格执行「`CAST_NONE` 升 fp32 → fp32 全程 → `CAST_RINT` 降回」，逐项对照 A2/A3（`fused_sgd_f32.h`/`fused_sgd_f16_bf16.h`）核对舍入；ST 用 MERE/MARE Threshold 验收，oracle 为 `torch._fused_sgd_`。
- UB：§3.10 逐项列表核算 `coreCalcMax` 下各 buffer 占用并显式给出 ≤ 可用 UB 的结论；UB 布局与 tiling `coreCalcMax` 契约对齐。
- 分支一致性：条件分支（gradScale / maximize / weightDecay / useMomentum / isFirstStep / nesterov）逐一对齐 A2/A3，尤其 nesterov 须在动量写回 GM 之后再算 `g_final`、无动量分支 `g_final = ḡ_t`、梯度缩放生效时回写缩放后 grads。
- 边界：空 TensorList no-op；单 tensor 元素数为 0 跳过（continue）；null 必填输入 / dtype 不支持 / shape 不一致 / 属性越界（lr,momentum,weight_decay<0、grad_scale=0）报错（错误码 161001 空指针 / 161002 参数非法）；ST/UT 逐项覆盖。
- 核数：用 `GetBlockDim()` / tiling `usedCoreNum` 动态获取，禁止写死。

## 6. 交付件清单

| 交付件 | 说明 |
|--------|------|
| `op_api/` | 复用现有 `aclnn_fused_sgd.cpp/.h`（已含 `ASCEND950_DTYPE_SUPPORT_LIST` 与 `DAV_3510` 分支）、`fused_sgd.cpp/.h`（SoC 无关），A5 无需改动 |
| `op_host/` | 新增 `fused_sgd_def.cpp` 的 `AddConfig("ascend950")` 平台注册 + `config/ascend950/fused_sgd_binary.json`（A5 binary config）；`fused_sgd_infershape.cpp`、`fused_sgd_tiling.cpp/.h` 复用（SoC 无关，A5 UB/核数由 `PlatformAscendC` 返回） |
| `op_kernel/` | **新增 A5 RegBase 实现**：`arch35/fused_sgd.cpp`（arch35 入口，TilingKey 路由）+ `arch35/fused_sgd_regbase.h`（RegBase body：Init/Process/CopyIn/Compute/CopyOut + VF 融合链）；A2/A3 `fused_sgd.cpp` + `fused_sgd_f32.h`/`fused_sgd_f16_bf16.h`/`fused_sgd_base.h` 保留不动 |
| `op_graph/` | 复用现有 `FusedSgd` 算子原型 + InferShape（SoC 无关，A5 复用；平台注册在 op def 完成） |
| `tests/ut/` | A5 RegBase kernel UT（全 dtype + 边界 + 分支覆盖）；Host 侧 UT 复用 |
| `tests/st/` | A5 平台 ST（L0+L1 全覆盖：全 dtype + 边界 + 跨调用状态保持 + 极端输入），MERE/MARE Threshold 验收，oracle = `torch._fused_sgd_` |
| `CMakeLists.txt` | 新增 arch35 编译单元与 A5 config 纳入构建（按 `AddConfig("ascend950")` 编译 arch35 目录） |
| `README.md` | 更新支持平台，新增 Atlas A5（Ascend 950）说明 |
| `docs/TEST.md` | A5 测试方案与用例说明 |
| `docs/PLAN.md` | 迭代执行计划（与本文件 §7 一致） |

## 7. 迭代规划

`iteration_count = 1`（依据：DESIGN_PREP §2.2，TilingKey 基线数量 = 3 ≤ 3 → 无需穿刺），单迭代内一次性全覆盖，与独立 `PLAN.md` 保持一致。

- **迭代范围**：本次仅新增 A5（Ascend 950 / DAV_3510）RegBase kernel，功能/语义/dtype 与 A2/A3 完全一致（REQUIREMENTS §0）；A2/A3 高阶 API 实现保留不动。3 个 TilingKey（FP32/FP16/BF16）无穿刺依赖，Host 侧（infershape/tiling/aclnn）绝大部分已 SoC 无关，故不拆迭代。
- **交付说明**：迭代交付 §6 全部交付件（op_kernel arch35 RegBase 实现 + op_def `ascend950` 注册 + A5 binary config + UT/ST + 文档），出口为结构与完整性校验通过、ST 按 MERE/MARE Threshold 对齐 A2/A3 精度基线。

| 迭代 | 目标 | 代码开发 | UT 开发 | ST 用例 |
| --- | --- | --- | --- | --- |
| 迭代一 | 全功能实现 | A5 RegBase 全功能（FP32/FP16/BF16 三 TilingKey 分支 + 7 属性条件分支 + 链中途 grads/momentum GM 回写 + op_def `ascend950` 注册 + A5 binary config） | 全覆盖用例（全 dtype + 边界：空 TensorList/空 tensor/rank=0/首步/错误码 161001·161002 + 分支覆盖） | L0+L1 全覆盖（全 dtype + 边界 + 跨调用状态保持 + 极端输入，MERE/MARE Threshold 验收对齐 A2/A3） |

## 8. Design Contract

> 以下章节为开发阶段的强制约束，Developer 实现必须逐条符合。

| 约束类别 | DESIGN.md 来源 |
|---------|---------------|
| Programming Model | §3.1（RegBase 全新 A5 kernel，落 `op_kernel/arch35/`；TilingKey 路由用 `ASCENDC_TPL_ARGS_DECL` / `ASCENDC_TPL_SEL_PARAM`，禁用废弃宏；核数动态获取禁止硬编码） |
| Compute Chain | §3.5, §3.6（逐元素融合 SGD 链：scale（缩放后**立即回写 g̃**、maximize 之前）→ maximize → weight_decay → 动量更新（首步/非首步，回写 v_next）→ nesterov 合并 → param update（回写 params）；grads 回写内嵌于 scale 阶段、绝不挪到链末；无外漏中间 tensor） |
| API Constraints | §3.6, §3.7（VF 内层 `Muls`/`Add`/`Sub`/`Mul`/`Axpy`/`Cast`/`Load`/`Store`/`UpdateMask`/`RegTensor`/`MaskReg`；外层 `DataCopyPad`/`ListTensorDesc`/`TPipe`/`TQue`；标量除法转 `Muls(1/grad_scale)`；参数签名写码时回查 SDK header） |
| Precision Strategy | §4.2, §5.2（fp16/bf16：`CAST_NONE` 升 fp32 → fp32 全程 → `CAST_RINT` 降回，匹配 A2/A3；fp32 全程 fp32；MERE/MARE Threshold FP16=2^-10/BF16=2^-7/FP32=2^-13；accumulator_dtype=float32） |
| Memory Strategy | §3.9, §3.10（GM ↔ UB（DataCopyPad）↔ RegTensor 三级；Double Buffer BUFFER_NUM=2；UB 布局与 tiling `coreCalcMax` 契约一致，总 UB ≤ 可用 UB；workspace 复用现有 sysWorkspaceSize） |
