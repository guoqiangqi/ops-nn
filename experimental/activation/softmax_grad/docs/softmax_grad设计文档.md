# 【社区任务】SoftmaxGrad 算子设计文档

## 提交位置

- 仓库：`ops-nn`（示例，实际以本 PR 所在仓库为准）。
- TBE 源码：`/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe/impl/softmax_grad.py`（参考 `softmax_grad` 的 TBE Python 实现）。
- （本任务不改动）acLNN 接口：`ops-nn/experimental/activation/softmax_grad/op_host/op_api/aclnn_softmax_backward.cpp`。
- （本任务不改动）L0 OP：`ops-nn/experimental/activation/softmax_grad/op_host/op_api/softmax_grad.cpp`。
- Ascend C 内核：`ops-nn/experimental/activation/softmax_grad/op_kernel/softmax_grad.cpp` / `ops-nn/experimental/activation/softmax_grad/op_kernel/softmax_grad.h`。

> 以上路径为示例性描述，用于说明本设计文档关联的源码位置，实际仓库结构请以 PR 中给出的目录为准。

---

## 一、需求背景

### 1.1 需求来源

Softmax 反向算子在分类网络、注意力机制、语言模型等训练场景中被高频调用，对性能与数值稳定性都比较敏感。现网图模式中已存在 TBE 版本 `softmax_grad`，但现有实现主要基于 TBE Python 实现，为进一步提升 AI Core 端性能并扩展对多种 format 的支持，需要补充 Ascend C 内核实现。

本次算子开发来自社区任务需求，目标是：

- 复用并对齐 **TBE `softmax_grad` 源码** 的数值实现，保证 Ascend C 内核与现有 TBE 行为一致；
- 在 Ascend C 侧实现支持 `FRACTAL_NZ`、`NC1HWC0`、`ND`、`NDC1HWC0` 四种 format 的 softmax_grad 核心计算；
- 形成面向 Ascend C 内核的设计文档，便于后续社区同学在此基础上维护与优化性能。

### 1.2 背景介绍

#### 1.2.1 SoftmaxGrad 算子实现优化

在训练场景下，Softmax 反向通常出现在：

- 多分类任务的最后一层（配合交叉熵损失）；
- Transformer 中的注意力权重归一化梯度计算；
- 其他需要对概率分布做归一化的模块。

算子调用频率高且张量规模大，对 **算子性能、LocalMemory 利用率和数值稳定性** 都有较高要求。TBE 版本已经在图模式下经过长期验证，但其实现偏向 AI Core 图模式、支持广播和多轴归约，无法直接满足 L0 端 acLNN 的接口语义。因此，需要在继承 TBE 公式与思路的基础上，针对 L0 的运行时和内存模型重新设计 SoftmaxGrad 的 Host 封装与 Ascend C 内核。

#### 1.2.2 SoftmaxGrad 算子现状分析

##### 1.2.2.1 TBE 算子支持的数据类型和数据格式

结合 TBE 源码 `softmax_grad`，其能力范围如下：

- **数据类型（dtype）**
  - 支持：`float16`、`float32`；
  - 在计算过程中可将 `float16` 提升为 `float32` 做乘加与归约，再根据需要 cast 回 `float16`。

- **数据格式（format）**
  - 支持：`ND`、`NC1HWC0`、`NDC1HWC0`、`FRACTAL_NZ` 等多种格式；
  - 对于非 `ND` 格式，通过内部 shape 转换与广播逻辑，将输入统一映射到逻辑上的 ND 视图进行计算。

- **形状与 axis 能力**
  - `softmax` 与 `grad_softmax` 的 shape 可不一致，TBE 通过 `shape_util.broadcast_shapes` 进行广播，计算逻辑在广播后的 `shape_max` 上完成；
  - `axis` 支持单轴或多轴（`int` 或 `list[int]`），可为负轴，内部通过规范化将负轴转换为正轴；
  - 广播与多轴归约提升了算子适配能力，但也增加了实现复杂度。


（与源码对齐补充）

- `op_select_format` 显式给出 **FRACTAL_NZ / NC1HWC0 / ND / NDC1HWC0** 的组合，以及 `float16/float32/bfloat16` 的成对支持；当输入为 *unknown shape* 时退化为 ND 三路组合；当 `ori_shape == [4096,4096]` 的 2D 特例时也退化走 ND 路径（便于选择最优实现）。
- 计算实现 `softmax_grad_compute` 中：
  - **BF16** 输入会首先 **cast→FP32** 计算，输出阶段 `tbe.round(..., "bfloat16")` 再转换回 BF16；
  - `impl_mode == "high_performance"` 且 FP16 时，归约在 FP32 计算、`data_sum` 临时回写为 FP16 再做差与乘；否则统一在 FP32 计算，最后按需 cast 回；
  - 当 `axes` 为 **两个维度** 且 `format ∈ {NC1HWC0, NDC1HWC0, FRACTAL_NZ}` 时，源码对 **C 维 padding** 做了边界屏蔽（`tbe.set_value(...)=0`），避免对填充通道做无效累加。
- `NC1HWC0` 的 **2/3 维 ori_shape** 会在脚本侧重写为 4 维，并相应平移 `axes`（例如 2D -> `[1,C,W,1]`，3D -> `[1,C,H,W]`），保证逻辑 ND 轴与物理块格式的映射正确。

##### 1.2.2.2 TBE 算子实现描述

TBE `softmax_grad` 的核心数学公式为：

$$
\mathrm{grad\_input}
=
\mathrm{output}
\cdot
\left(
\mathrm{grad\_output}
-
\sum_{\mathrm{axes}}
\left(
\mathrm{grad\_output} \cdot \mathrm{output}
\right)
\right)
$$

其中，$\sum_{\mathrm{axes}}$ 表示沿 `axes` 指定的维度，对 $\mathrm{grad\_output} \cdot \mathrm{output}$ 进行求和。

其实现流程概括如下：

1. **输入检查与广播**
   - 校验 `softmax` 与 `grad_softmax` 的 dtype、format 和 shape；
   - 若两者 shape 不一致，通过 `shape_util.broadcast_shapes` 得到公共 shape，并将两者广播到该 shape 上。

2. **精度提升与类型处理**
   - 当输入为 `float16` 时，在计算阶段统一提升为 `float32`，减少乘加与归约的舍入误差；
   - 若输出需要保持 `float16`，会在结果阶段再 cast 回去。

3. **逐元素乘法与归约**
   - 计算 `data_vmul = softmax * grad_softmax`；
   - 沿 `axis` 做 `reduce_sum(data_vmul, keepdims=True)` 得到 `data_sum`，形状在 `axis` 上保持维度 1，便于后续广播。

4. **广播与差分计算**
   - 若发生过 shape 广播，则将 `data_sum` 再次广播到 `shape_max`；
   - 计算 `data_sub = grad_softmax - data_sum_tmp`，得到与 `grad_softmax` 同形状的中间结果。

5. **最终输出**
   - 计算 `res = softmax * data_sub`；
   - 视需求 cast 为输出 dtype，得到最终 `grad_input`。

整体实现逻辑与上述公式完全一致，重点在于对广播、多轴归约和精度提升的处理。

##### 1.2.2.3 TBE 算子实现流程图

下图基于 TBE Python 源码整理了 `softmax_grad` 的实现流程，用于后续与 Ascend C 内核进行对比：

```mermaid
flowchart TD
    A0["输入：softmax, grad_softmax, axes, attrs(format, dtype, impl_mode)"]
    A0 --> A1["校验 dtype / format / shape / axes"]
    A1 --> A2{"shape 是否一致？"}
    A2 -- 否 --> A3["shape_util.broadcast_shapes<br/>得到 shape_max"]
    A2 -- 是 --> A4["shape_max = 原始 shape"]
    A3 --> F0
    A4 --> F0

    subgraph F["format / axis 处理"]
        F0["按 ND 语义规范化 axes<br/>支持负轴 / 多轴"]
        F0 --> F1{"format 类型"}
        F1 -- ND --> F2["直接使用逻辑 ND shape 与 axes"]
        F1 -- NC1HWC0 --> F3["若 ori_shape 为 2D/3D<br/>先补齐为 4D 并平移 axes"]
        F3 --> F4["将逻辑轴映射到 C1/C0 物理维"]
        F1 -- NDC1HWC0 --> F5["将逻辑轴映射到 D/C1/H/W/C0 物理维"]
        F1 -- FRACTAL_NZ --> F6["将逻辑轴映射到 NZ 矩阵物理维"]
        F2 --> F7
        F4 --> F7
        F5 --> F7
        F6 --> F7
        F7{"非 ND 且 axes 为两个维度？"}
        F7 -- 是 --> F8["对 C padding 区域做 mask / set_value = 0<br/>避免无效累加"]
        F7 -- 否 --> F9["无需额外 padding 屏蔽"]
    end

    F8 --> B0
    F9 --> B0

    subgraph P["高精度 / 高性能分支"]
        B0{"dtype / impl_mode"}
        B0 -- BF16 --> B1["softmax, grad_softmax 先 cast 到 FP32"]
        B0 -- "FP16 + high_precision<br/>或默认模式" --> B2["全流程使用 FP32 计算"]
        B0 -- "FP16 + high_performance" --> B3["乘法与 reduce_sum 使用 FP32<br/>data_sum 临时 cast 回 FP16"]
        B0 -- FP32 --> B4["保持 FP32 计算"]
    end

    B1 --> C0
    B2 --> C0
    B4 --> C0
    B3 --> C1

    C0["data_vmul = softmax * grad_softmax"] --> C2["data_sum = reduce_sum(data_vmul, axes, keepdims = True)"]
    C2 --> C3["data_sum_tmp = broadcast(data_sum, shape_max)"]
    C3 --> C4["data_sub = grad_softmax - data_sum_tmp"]
    C4 --> C5["res = softmax * data_sub"]

    C1["data_vmul_fp32 = softmax_fp32 * grad_softmax_fp32"] --> C6["data_sum_fp32 = reduce_sum(data_vmul_fp32, axes, keepdims = True)"]
    C6 --> C7["data_sum_fp16 = cast(data_sum_fp32, float16)"]
    C7 --> C8["data_sum_tmp = broadcast(data_sum_fp16, shape_max)"]
    C8 --> C9["data_sub_fp16 = grad_softmax_fp16 - data_sum_tmp"]
    C9 --> C10["res_fp16 = softmax_fp16 * data_sub_fp16"]

    C5 --> D0
    C10 --> D0

    D0{"输出 dtype"}
    D0 -- BF16 --> D1["round / cast 到 bfloat16"]
    D0 -- FP16 --> D2["cast 到 float16"]
    D0 -- FP32 --> D3["保持 float32"]

    D1 --> E0["返回 grad_input"]
    D2 --> E0
    D3 --> E0
```



---

## 二、需求分析

### 2.1 外部组件依赖

本任务仅开发 **Ascend C softmax_grad 内核**，不新增 acLNN 或 L0 OP 实现。算子运行时仍依赖既有的算子调度与 TBE 框架，这些组件由基础平台提供，本 PR 不做改动，仅作为运行环境前提条件简要列出：

- **TBE 算子调度框架**：负责根据算子原型与 format，将输入张量映射为逻辑 ND 视图，并完成 tiling 信息（`SoftmaxGradTilingData`）的生成与下发；
- **AI Core Runtime**：负责将 Ascend C 编译得到的 kernel 部署到 AI Core 上执行；
- **算子注册与编译链路**：负责将 Ascend C 源码编译为可执行 kernel，并通过 op 描述文件与 TBE 脚本完成整体注册。

### 2.2 内部适配模块

由于本任务不涉及 acLNN 与 L0 OP 改动，Ascend C 内核只需与已有 TBE softmax_grad 的形状、dtype 与 format 约束保持一致。内部适配模块主要包括：

- **shape/axis 适配**：由 TBE 脚本完成，将不同物理 format（`FRACTAL_NZ`、`NC1HWC0`、`ND`、`NDC1HWC0`）统一映射为逻辑 ND 视图，并根据 axis 属性计算出对应的 reduce 维度；
- **tiling 数据生成**：由 tiling 组件填充 `SoftmaxGradTilingData`（`batchSize`、`lastDimSize`、`needCoreNum`、`tileSize`），Ascend C 内核按该结构组织并行计算；
- **kernel 调度**：由运行时根据 `SoftmaxGradTilingData` 中的 `needCoreNum` 将任务分发到多核执行。

本设计文档后续章节主要围绕 Ascend C 内核本身的输入输出约束与运算流程进行展开。

### 2.3 需求模块设计

#### 2.3.1 算子原型表

> 以下定义与算子信息库 SoftmaxGrad 条目保持一致，其中属性名为 **axes**，类型为 listInt，默认值为 -1。:contentReference[oaicite:2]{index=2}

| 名称         | 类别 | dtype              | format                            | shape | 介绍                                                         |
| ------------ | ---- | ------------------ | --------------------------------- | ----- | ------------------------------------------------------------ |
| softmax      | 输入 | fp16 / fp32 / bf16 | FRACTAL_NZ, NC1HWC0, ND, NDC1HWC0 | all   | 输入，Softmax 前向输出，作为反向计算的基础概率分布           |
| grad_softmax | 输入 | fp16 / fp32 / bf16 | FRACTAL_NZ, NC1HWC0, ND, NDC1HWC0 | all   | 输入，来自上游损失对 Softmax 输出的梯度，运行时要求与 softmax 形状一致 |
| axes         | 属性 | listInt            | /                                 | /     | 可选属性，类型为 listInt，默认值为 [-1]，取值范围为 all 维度索引；用于指定 Softmax 计算的维度轴（支持单轴或多轴），缺省表示在最后一维上计算 |
| grad_x       | 输出 | fp16 / fp32 / bf16 | FRACTAL_NZ, NC1HWC0, ND, NDC1HWC0 | all   | 输出，损失对 Softmax 输入的梯度，shape 为 all，运行时与 softmax/grad_softmax 保持一致 |

> 根据算子信息库定义，SoftmaxGrad 仅包含一个可选属性 **axes**（listInt，默认 -1），支持动态 shape / 动态 rank / 动态 format，输入输出 `softmax`、`grad_softmax`、`grad_x` 的 shape 均标记为 `all`。

#### 2.3.2 AscendC 算子原型

Ascend C 内核的原型如下（简化后的逻辑形式）：

```cpp
__aicore__ inline void softmax_grad(
    GM_ADDR    grad_output_gm,
    GM_ADDR    output_gm,
    GM_ADDR    grad_input_gm,
    GM_ADDR    workspace_gm,
    GM_ADDR    tiling_data_gm)
{
    // 1. 从 tiling_data_gm 读取 SoftmaxGradTilingData（batchSize、lastDimSize、needCoreNum、tileSize）
    // 2. 根据输入 dtype 选择对应的模板实例 SoftmaxGradND<half/float/bfloat16_t>
    // 3. 完成两遍扫描：第一次计算每行 s_row，第二次计算最终 grad_input 并写回
}
```

内部通过模板类 `SoftmaxGradND<T>` 针对不同数据类型（`half/float/bfloat16_t`）分别实例化，`SoftmaxGradTilingData` 则描述逻辑上的 `[N, D]` 视图及每个核负责的行区间。

#### 2.3.3 AscendC 算子相关约束

Ascend C 内核在设计上有以下关键约束：

- **维度约束**
  - 通过 `OP_CHECK_MAX_DIM` 将 Tensor 维度数限制在不超过 8 维；:contentReference[oaicite:6]{index=6}  
  - Host 侧在广播后的 `shapeMax` 与映射后的 `axes`（允许多个，要求在存储维上连续）上调用 `ComputeNAndDFromShapeAndAxes`，将 ND 视图折叠为逻辑二维 `[batchSize, lastDimSize]`：`lastDimSize` 为 **所有归约维度的乘积**，`batchSize` 为其余维度的乘积。Ascend C 内核只在 `lastDimSize` 方向做归约运算，而不直接依赖“最后一维”的位置。

- **形状约束**
  - 要求 `gradOutput`、`output` 与 `out` 三者的 shape 完全一致，不再支持 TBE 中的广播场景；
  - 不支持多轴归约，`dim` 为单轴。

- **axis / dim 约束**
  - `dim` 取值范围为 `[-rank, rank-1]`，支持负轴；
  - 内部在 Host 侧统一将 `dim` 规范化为非负整型。

- **dtype 约束**
  - 内核支持 `float16`、`float32`、`bfloat16` 三种数据类型；
  - BF16 仅在 Ascend 910B~910E 等支持 BF16 的 SoC 上启用。

---

## 三、需求详细设计

### 3.1 使能方式

SoftmaxGrad Ascend C 内核由 C++ tiling + Runtime 调度链路统一调用：

- Host 侧 C++ tiling（`softmax_grad_tiling.cpp`）根据算子原型、输入 `format`、`axes` 属性以及算子信息库，在 **originShape（ND 语义）** 上先调用 `NormalizeAxes` 规范化 `axes`（处理负轴、排序、去重），再结合存储格式 `NC1HWC0/ND/NDC1HWC0/FRACTAL_NZ` 通过 `MapAxesByFormat` 将 ND 语义轴映射到存储维度；随后使用 `GetBroadcastShape` 和 `ComputeNAndDFromShapeAndAxes` 计算广播后的 `shapeMax`，并折叠为逻辑二维视图 `[batchSize, lastDimSize]`。  
- C++ tiling 根据上一步得到的 `[batchSize, lastDimSize]` 和平台信息（UB 大小、核数等）填充 `SoftmaxGradTilingData`（`batchSize`、`lastDimSize`、`needCoreNum`、`tileSize`），并通过模板参数 `schMode` 选择 FP16 / FP32 / BF16 三条 kernel 分支。  
- 运行时根据 tiling 信息在多核上调度 `softmax_grad` Ascend C 内核执行，内核始终只看到展平后的连续视图 `[batchSize, lastDimSize]`。

当前设计仅涉及 Ascend C kernel 及其 C++ tiling，本任务不改动 acLNN 接口。

### 3.2 需求总体设计

本任务仅涉及 **Ascend C 内核** 实现，所有格式解析、轴映射等操作均由 **Ascend C 内核** 处理，不涉及脚本侧的实现。Host 侧通过 C++ tiling 完成 `axes` 规范化、格式映射等工作，内核直接接收展平后的 `[batchSize, lastDimSize]` 视图进行计算。相关的内存管理、格式转换、归约逻辑都在内核层实现。

#### 3.2.1 host 侧设计

##### 3.2.1.1 核策略

核数策略由 tiling 模块统一规划，Host 侧不显式指定每个核的行数，而是：

- 在编译 / Tiling 阶段，根据张量规模等因素填充 `SoftmaxGradTilingData`（`batchSize`、`lastDimSize`、`needCoreNum`、`tileSize`）：
  - 逻辑视图为 `[batchSize, lastDimSize]`，其中 `lastDimSize` 为所有归约维度的尺寸乘积，`batchSize` 为其余维度的乘积。具体的 `lastDimSize` 是通过 `axes` 属性处理后，折叠所有归约维度得到的；而 `batchSize` 则为剩余维度的乘积。该逻辑视图由 C++ tiling 计算得出，而不是直接通过展平 `[N, D]` 得到。
  - 根据参与计算的 AICore 数量设置 `needCoreNum`；
  - 同时预估合适的 `tileSize`，保证单核在 UB 和 LocalMemory 约束下有足够的并行度。

Host 侧仅负责将 `tiling_data` 传递给 Ascend C 内核，AICore 在 `SoftmaxGradND<T>::Process` 中根据 `batchSize` 和 `needCoreNum` 动态计算每个核的 `rowStart/rowEnd`，实现负载均衡。

##### 3.2.1.2 数据分块和内存优化策略

Host 侧与 LocalMemory 相关的优化主要体现在：

- **Contiguous 规整**
  - 通过 `l0op::Contiguous` 将输入 Tensor 转为连续布局，简化内核访问逻辑；
  - 避免在 Ascend C 内核中处理复杂的 stride 逻辑，降低访存开销。

- **workspace 与中间 Tensor 管理**
  - 所有中间 Tensor 均通过 `aclOpExecutor` 进行统一分配和回收；
  - 中间 Tensor 尽量复用已有 buffer，避免多次分配释放造成的额外开销；
  - Ascend C 内核不强依赖 `workspace_gm`，但保留参数以支持后续可能的优化（如多次调用间复用中间结果）。

- **数据分块策略**
  - 内部通过 tiling 将每行 `[D]` 切分为多个 `tileSize` 大小的块；
  - Ascend C 内核在 UB 中以 tile 为单位进行加载和计算，从而提高带宽利用率。

##### 3.2.1.3 tilingKey 规划策略

当前 **kernel entry** 使用 `TILING_KEY_IS(1/2/3)` 进行 **dtype 派发**：

- `1` → `SoftmaxGradND<half>`（FP16）
- `2` → `SoftmaxGradND<float>`（FP32）
- `3` → `SoftmaxGradND<bfloat16_t>`（BF16）

> 说明：`tilingKey` 是随 **tiling bytes** 一并下发的标识，并**非** `SoftmaxGradTilingData` 的结构字段；Host/脚本在生成 tiling 时按输入 dtype 设置该 key。若在非 220 架构下，源码回退到 `SoftmaxGradND<float>` 的单一路径。

该派发与模板实例化配合使用，避免在内核内部做分支判断，保持执行路径简洁高效。

- ##### 3.2.1.4 axes 处理逻辑（含非最后一维场景）

  - Host 侧通过 `GetAxesAttr` 读取 `axes` 属性，如果用户未显式指定则默认为 `[-1]`。随后调用 `NormalizeAxes` 在 originShape（ND 语义）上规范化 `axes`：将负轴转换为非负索引、再排序去重，保证所有轴落在 `[0, rank)` 范围内。  
  - 对于 `NC1HWC0/NDC1HWC0/FRACTAL_NZ` 等非 ND 格式，`MapAxesByFormat` 会结合 `originFormat` 字符串（如 `"NCHW"`、`"NDHWC"`）把 ND 语义下的轴映射到存储维度。例如在 `NC1HWC0` 下，如果用户在 `C` 维上做 softmax，则内部会自动把 `C` 映射为 `[C1, C0]` 两个连续存储轴；在 `NDC1HWC0` 下还会考虑 `D` 维偏移。  
  - 映射完成后要求 `axes` 在存储维度上形成一个连续区间 `[k, k+1, ..., k+m-1]`。`ComputeNAndDFromShapeAndAxes` 在此基础上，把该区间内所有维度的尺寸乘积作为 `lastDimSize`，其余维度的乘积作为 `batchSize`，并在 ND 场景下同时给出一个额外的步长维 `stepSize`，用于描述“被归约轴之后仍然存在的尾部维度”。  
    - 当 `axes` 只包含最后一维时，`stepSize = 1`，此时逻辑上可以直接视为二维 `[batchSize, lastDimSize]`，每一行在内存中是连续的；  
    - 当 `axes` 不包含最后一维（例如 ND 下的 `axis = -2`）或包含多个维度时，`stepSize` 为 **所有在 `axes` 最大下标之后的维度乘积**，逻辑视图变为三维 `[batchSize, lastDimSize, stepSize]`，此时每一行在 `lastDimSize` 方向上的访问不再是简单的连续内存，而是带步长的访问。
    - **示例（ND 场景，`axes = -2`）**  
      - 假设 ND 语义下的 `originShape = [N, C, H, W]`，`axes = [-2]`。规范化后得到 `axes = [2]`，表示在 `H` 这一维上做 softmax 反向：  
        - 归约维为 `H`，其大小记为 `lastDimSize = H`；  
        - 归约维之前的所有维度乘积为 `batchSize = N * C`；  
        - 归约维之后仍然存在 `W` 这一维，因此有 `stepSize = W`。  
        逻辑上可将张量视为 `[batchSize, lastDimSize, stepSize] = [N*C, H, W]`。  
      - 在 Ascend C 内核中，会对每个 `(batchIdx, stepIdx)` 组合（即每个 `(n, c, w)`）单独在 `lastDimSize` 方向做两遍扫描：  
        - 第一遍计算  
          \[
            s\_\text{row}(n,c,w) = \sum\nolimits\_{h=0}^{H-1} 
            \text{grad\_softmax}[n,c,h,w] \cdot \text{softmax}[n,c,h,w]
          \]
        - 第二遍对同一 `(n,c,w)` 上的所有 `h` 计算  
          \[
            \text{grad\_x}[n,c,h,w] = \text{softmax}[n,c,h,w] \cdot 
            \big(\text{grad\_softmax}[n,c,h,w] - s\_\text{row}(n,c,w)\big)
          \]
      - 由于存在 `stepSize = W`，在物理内存上的访问是“按固定步长跨越”的三维访问模式，而不是把整个 `[batchSize, lastDimSize]` 行当成一段完全连续的内存区域简单一次性读入；C++ tiling 会将 `batchSize`、`lastDimSize` 和 `stepSize` 一并编码到 tiling 数据中，供内核在循环展开和地址计算时使用。
  
    - 因此，Ascend C 内核本身不关心 `axes` 是否为最后一维，而是依赖 C++ tiling 通过 `ComputeNAndDFromShapeAndAxes` 等函数将 ND 形状和 `axes` 映射为 `[batchSize, lastDimSize, stepSize]`（或退化为二维 `[batchSize, lastDimSize]`），从而既能覆盖 `axes = -1` 的常见场景，也能在 `axes = -2` 等非最后一维时通过带步长的方式正确访问数据。

#### 3.2.2 kernel 侧设计

##### 3.2.2.1 kernel 侧实现描述

（关键实现要点与源码对齐）

- **入口派发**：`GET_TILING_DATA` 解析 tiling；`TILING_KEY_IS(1/2/3)` 选择 `SoftmaxGradND<T>` 模板实例。
- **逻辑视图**：脚本层已将不同物理 `format` 还原到逻辑 ND，并展平为 `[N,D]`（`N=∏非归约维, D=∏归约维`）。
- **两遍扫描**：第一遍计算 `s = Σ(dy * y)`（FP32），第二遍计算 `dx = y * (dy - s)`（FP32，回写前按需 cast）。
- **UB ping-pong**：单核 UB 划分为两半，每半包含 `dy(T)/y(T)/dyFp32/yFp32` 四段；以事件 `EVENT_ID0/1` 进行 `MTE3↔MTE2` 与 `VEC` 的流水重叠。
- **按块处理**：`tileSize` 控制每次处理的元素数，上限 `PP_ELEMENT_NUM=1024`，尾块使用掩码/循环保证不越界。

Ascend C 内核的核心目标是在逻辑二维视图 `[batchSize, lastDimSize]` 上实现如下公式。该二维视图并不是简单的“ND 展开成 `[N, D]`”，而是由 **算子内部的 C++ tiling** 根据输入的 `originShape`、`storageShape`、`format（FRACTAL_NZ/NC1HWC0/ND/NDC1HWC0）` 以及 `axes` 属性计算得到：先在 ND 语义下规范化 `axes`，再通过 `MapAxesByFormat` 将其映射到存储维度，并要求这些轴在存储维上形成一段连续区间；随后 `ComputeNAndDFromShapeAndAxes` 将该连续轴区间的尺寸乘积记为 `lastDimSize`，其余维度的乘积记为 `batchSize`。  

以下公式中的 `N`、`D` 分别对应 `batchSize` 和 `lastDimSize`：

\[
  \mathrm{grad\_input}[i,j] =
  \mathrm{output}[i,j] \cdot
  \left(\mathrm{grad\_output}[i,j] -
  \sum\nolimits_{k=0}^{D-1}(\mathrm{grad\_output}[i,k] \cdot \mathrm{output}[i,k])\right)
\]

其中 `i ∈ [0, N)` 表示行索引，`j ∈ [0, D)` 表示列索引。实现分为两遍扫描：

1. **第一遍：计算每行标量 s_row**
   - 对于每个 AICore：
     - 根据 `SoftmaxGradTilingData` 读取该核负责的行区间 `[rowStart, rowEnd)`；
     - 对于每一行，按 `tileSize` 从 GM 加载 `grad_output_tile` 与 `output_tile` 至 UB；
     - 根据 dtype 选择是否将数据提升为 `float32`；
     - 逐元素计算 `tmp = grad_output_tile * output_tile`，并对该 tile 向量归约累加到 `s_row`（FP32 标量）；
     - 处理完所有 tile 后，得到该行的 `s_row`。

2. **第二遍：计算最终梯度 grad_input**
   - 对同一行区间再次遍历：
     - 从 GM 加载 `grad_output_tile` 与 `output_tile`；
     - 在 FP32 中计算 `dx_tile = output_tile * (grad_output_tile - s_row)`；
     - 若目标 dtype 为 FP16/BF16，则在写回前 cast 为目标类型；
     - 将 `dx_tile` 写回 GM 对应的 `grad_input` 位置。

3. **尾块处理**
   - 当 `D` 不是 `tileSize` 的整数倍时，通过向量掩码或标量路径处理最后一个不足一块的尾部；
   - 确保不会访问越界，同时保证每个元素都参与计算。

##### 3.2.2.2 AscendC 实现流程图

```mermaid
flowchart TD
    K0["读取 SoftmaxGradTilingData<br/>(batchSize,lastDimSize,needCoreNum,tileSize)"] --> K1["计算当前核负责的<br/>rowStart,rowEnd"]
    K1 --> K2{"遍历每一行 row∈[rowStart,rowEnd)"}
    K2 --> K3["初始化 s_row = 0 (FP32)"]
    K3 --> K4{"第一遍: col = 0..D-1<br/>步长 tileSize"}
    K4 --> K5["GM→UB 加载 grad_output_tile, output_tile"]
    K5 --> K6["根据 dtype 做 cast<br/>(FP16/BF16→FP32)"]
    K6 --> K7["向量乘加: s_row += sum(grad_output_tile * output_tile)"]
    K7 --> K4
    K4 --> K8["完成第一遍归约<br/>得到该行 s_row"]
    K8 --> K9{"第二遍: col = 0..D-1<br/>步长 tileSize"}
    K9 --> K10["GM→UB 再次加载 grad_output_tile, output_tile"]
    K10 --> K11["逐元素计算<br/>dx_tile = output_tile * (grad_output_tile - s_row) (FP32)"]
    K11 --> K12["如需则 cast FP32→目的 dtype"]
    K12 --> K13["UB→GM 写回 dx_tile 到 grad_input"]
    K13 --> K9
    K9 --> K2
    K2 --> KEND["当前核处理完成，等待 Runtime 汇总"]
```

##### 3.2.2.3 AscendC 实现流程图与 TBE 流程图存在的差异点总结

与 1.2.2.3 中的 TBE 流程图相比，Ascend C 实现存在以下差异：

1. **广播能力**
   - TBE 支持 `softmax` 与 `grad_softmax` 之间的 shape 广播；
   - Ascend C 内核要求三路 Tensor shape 完全一致，不再支持广播逻辑；
   - 这样可以简化 kernel 实现，避免在 AICore 中处理复杂的广播索引。

2. **多轴归约**
   - TBE 允许 `axes` 为任意组合（不要求在存储维上连续），并直接在该列表上做 `reduce_sum`。
   - Ascend C 实现同样支持 `axes` 为任意组合。Host 侧在 C++ tiling 中完成 `axes` 的规范化、format 映射以及逻辑归约域构造；对于物理上非连续的多轴组合，会额外生成地址映射或步长描述，内核据此完成统一归约计算。
   - 因此，Ascend C 与 TBE 在 `axes` 能力边界上保持一致，差异主要体现在实现方式上：TBE 在表达式层直接描述多轴归约，而 Ascend C 通过 tiling + kernel 的方式完成等价语义的多轴归约。 

3. **dtype 支持范围**
   - TBE 仅支持 FP16/FP32；
   - Ascend C 内核在此基础上新增 BF16 支持（限 Ascend 910B~910E），通过模板类 `SoftmaxGradND<T>` 对 `half/float/bfloat16_t` 分别实例化完成派发，而不再依赖 `tilingKey` 字段。

4. **数据布局处理**
   - TBE 版本在 Python 脚本中直接处理多种 format（包括 5HD / FRACTAL_NZ）的 shape 转换、广播和轴映射。:contentReference[oaicite:15]{index=15}  
   - L0 版本则在 C++ tiling（`softmax_grad_tiling.cpp`）中通过 `MapAxesByFormat`、`GetBroadcastShape` 等函数完成同样的 format / axes 映射，并在必要时配合 `AutoContiguous` 将输入规整为连续存储；Ascend C 内核看到的始终是按 `[batchSize, lastDimSize]` 展平后的连续内存，不再直接感知具体 format。

整体而言，Ascend C 实现以 **对齐数值公式** 为前提，适当收缩了 TBE 的广播与多轴能力，以换取更简单的内核逻辑和更好的性能。

### 3.3 支持硬件

SoftmaxGrad L0 算子计划支持如下 Ascend 硬件平台（以算子任务书为准）：

- Ascend 910 系列（910、910A 等）：支持 FP16 / FP32 计算路径；
- Ascend 910B~910E 系列：在 FP16 / FP32 的基础上新增 BF16 计算路径；
- 其他支持 L0 + Ascend C 的 SoC 平台，可在后续验证通过后补充到支持列表中。

硬件支持列表需与算子任务书保持一致，后续若有新增或下线平台，需要同步更新本设计文档。

### 3.4 算子约束限制

SoftmaxGrad L0 算子具有如下约束：

- 输入 `gradOutput`、`output` 与输出 `out` 的 shape 必须完全一致；
- 不支持广播与多轴归约，`dim` 为单轴，范围为 `[-rank, rank-1]`；
- Tensor 维度数不超过 8 维；
- 支持 dtype：FP16 / FP32 / BF16，其中 BF16 仅在 Ascend 910B~910E 等平台开启；
- 输入 Tensor 需满足 L0 框架的基本对齐与连续性要求，若不满足则通过 `Contiguous` 规整后再参与计算。

---

## 四、特性交叉分析

从系统整体角度看，SoftmaxGrad L0 算子主要与以下模块存在交叉影响：

- **前向 Softmax 算子**
  - 需要确保前向 Softmax 与 `aclnnSoftmaxBackward` 使用相同的 `dim` 语义和 dtype 支持范围；
  - 前向输出 `output` 将直接作为本算子输入之一，必须在数值和形状上与框架约定保持一致。

- **训练链路与自动求导系统**
  - SoftmaxGrad 是分类网络和注意力模块训练中不可或缺的一环，数值精度和稳定性直接影响训练收敛；
  - 在梯度检查（gradient check）和混合精度训练（AMP）场景中，需要确保本算子与其他梯度算子的行为一致。

- **性能与资源管理模块**
  - SoftmaxGrad 的性能会影响整体训练吞吐，该算子需要在 AICore 利用率和 LocalMemory 占用之间进行权衡；
  - workspace 和中间 Tensor 的使用需与其他算子共享 Executor 资源，避免因单算子占用过多导致整体性能下降。

综合来看，SoftmaxGrad 主要作用于 **训练阶段的后向传播链路**，不会改变前向推理结果，但会对训练速度和稳定性产生直接影响。

---

## 五、可测试分析

### 5.1 精度标准 / 性能标准

**精度标准**

- 与 CPU 参考实现（或高精度浮点实现）对齐：
  - FP32：最大绝对误差 `max_abs_err ≤ 1e-4`；
  - FP16 / BF16：最大绝对误差 `max_abs_err ≤ 1e-3`。
- 在与 TBE `softmax_grad` 对比测试中，随机输入数据下的输出差异需满足上述阈值，确保 L0 实现 **精度不低于 TBE**。

**性能标准**

- 在典型训练场景下（如 Transformer 注意力、分类网络最后一层等），SoftmaxGrad L0 内核性能需满足：
  - all-core 场景下，单次调用耗时不高于 TBE 版本的 105%（误差范围内），即 **性能不低于 TBE**；
  - 对关键形状（如 `[batch, head, seq_len] = [32, 16, 1024]`、`[256, 1000]` 等）进行重点测试。

测试指标包括：

- 单次算子调用耗时；
- 吞吐量（samples/s）；
- AICore 利用率和 GM 带宽利用率。

### 5.2 兼容性分析

为了确保兼容性，SoftmaxGrad L0 需要通过以下方面验证：

1. **框架兼容性**
   - 与 PyTorch 前端的 Softmax + CrossEntropy 等组合使用时，训练曲线与参考实现一致或差异可接受；
   - 与现有 acLNN 算子组合使用时，不引入额外的 shape、dtype 或 dim 约束冲突。

2. **平台兼容性**
   - 在 Ascend 910 与 910B~910E 等不同 SoC 上完成功能与性能回归，确认 BF16 分支仅在支持平台上启用；
   - 在不同固件版本和 CANN 版本下进行基础回归测试。

3. **混合精度与图模式兼容性**
   - 在 AMP / 混合精度训练场景下，确认 SoftmaxGrad 与其他精度转换算子协同工作，不产生溢出或数值异常；
   - 虽然本算子主要面向 L0 场景，但需要确认与图模式 pipeline 在同一工程中共存时不会引入编译与链接冲突。

通过以上兼容性分析与测试，确保 SoftmaxGrad L0 算子在不同框架、不同硬件平台和不同训练策略下均能稳定运行。
