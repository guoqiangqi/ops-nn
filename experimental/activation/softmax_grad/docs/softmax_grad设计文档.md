# 【社区任务】SoftmaxGrad 算子设计文档

## 提交位置

- 仓库：`ops-nn`（示例，实际以本 PR 所在仓库为准）。
- TBE 参考源码：
  - 静态图实现：`/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe/impl/softmax_grad.py`；
  - 动态实现：`/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe/impl/ops_legacy/dynamic/softmax_grad.py`。
- （本任务不改动）acLNN 接口：`ops-nn/experimental/activation/softmax_grad/op_host/op_api/aclnn_softmax_backward.cpp`。
- （本任务不改动）L0 OP：`ops-nn/experimental/activation/softmax_grad/op_host/op_api/softmax_grad.cpp`。
- Ascend C 内核：`ops-nn/experimental/activation/softmax_grad/op_kernel/softmax_grad.cpp` / `ops-nn/experimental/activation/softmax_grad/op_kernel/softmax_grad.h`。

> 以上路径为示例性描述，用于说明本设计文档关联的源码位置，实际仓库结构请以 PR 中给出的目录为准。

---

## 一、需求背景

### 1.1 需求来源

Softmax 反向算子在分类网络、注意力机制、语言模型等训练场景中被高频调用，对性能与数值稳定性都比较敏感。现网图模式中已存在 TBE 版本 `softmax_grad`，但现有实现主要基于 TBE Python 实现。为进一步提升 AI Core 端性能，并在 L0 路径中落地与动态实现一致的核心计算流程，需要补充 Ascend C 内核实现。

本次算子开发来自社区任务需求，目标是：

- 复用并对齐 **TBE `softmax_grad` 源码** 的数值实现，保证 Ascend C 内核与现有 TBE 行为一致；
- 在 Ascend C 侧落地 `softmax_grad` 的核心数值计算，并基于 `AutoContiguous/Contiguous` 将输入规整为 ND 连续视图后执行；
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

结合静态脚本 `impl/softmax_grad.py` 与动态脚本 `impl/ops_legacy/dynamic/softmax_grad.py`，`softmax_grad` 的公共计算主干如下：

- **数据类型（dtype）**
  - 动态实现的主计算链围绕 `vmul / sum / broadcast / vsub / vmul` 展开；
  - 静态脚本会在该主链外补充精度提升、cast 与实现模式分支，但这些分支不影响核心数学公式。

- **形状与 axis 能力**
  - `softmax` 与 `grad_softmax` 支持按广播语义对齐，动态实现会先得到公共 shape，再在该 shape 上完成计算；
  - `axes` 支持单轴或多轴（`int` 或 `list[int]`），可为负轴，内部会先做规范化；
  - 动态实现主流程中的归约始终保持 `keepdims=True`，以便后续结果能够直接参与广播减法。

- 本文的 **TBE 流程图** 结合 `softmax_grad` 入口与 `softmax_grad_compute` 主链来组织，覆盖 format 轴转换、padding 屏蔽和精度策略等关键分支；
- 为避免与参考文档中的图示完全重复，本文对节点命名、分组方式和连线组织做了重新编排，但流程语义与 TBE 实现保持一致。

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

结合 `softmax_grad` 与 `softmax_grad_compute` 的实现，TBE 主流程可概括如下：

1. **入口检查与 axis 预处理**
   - 校验 `shape`、`dtype` 与 `axes` 合法性；
   - 对 `NC1HWC0` 的 2D/3D 输入做 `ori_shape` 扩展，并同步修正 `axes`；
   - 将 `axes` 统一归一化为 `list_axis`。

2. **format 适配与 placeholder 构造**
   - 按输入 format 执行 5HD/FRACTAL_NZ 轴映射；
   - 双轴归约且命中特定 format 时记录 `disable_fuse_axes`；
   - 构造 placeholder 后进入 `softmax_grad_compute`，最终由 `auto_schedule/build` 完成 kernel 构建。

3. **compute 前置处理**
   - `bfloat16` 输入先提升到 `float32`；
   - 仅在双轴归约且 format 命中 5HD/NZ 时推导 `pad_c`，并通过 `set_value` 屏蔽 padding 区域。

4. **精度分支与主计算链**
   - `high_performance` 分支会先以 `float32` 完成乘法与归约，再将 `data_sum` 回落到 `float16`；
   - 默认分支会在需要时提升到 `float32`，然后完成 `vmul -> reduce_sum -> broadcast -> vsub -> vmul` 主链。

5. **结果收尾**
   - 默认分支根据 dtype 做 `cast_to(float16)` 或 `round(bfloat16)`；
   - `high_performance` 分支直接返回结果。

整体实现逻辑与上述公式完全一致，其关键特征是：在入口侧完成 format/axis 适配，在 compute 侧围绕“乘法、归约、广播、差分、再乘法”完成主体计算，并按 dtype 与 `impl_mode` 选择不同的精度路径。

##### 1.2.2.3 TBE 算子实现流程图

下图基于 TBE `softmax_grad` 入口与 `softmax_grad_compute` 的联合执行路径整理，用于后续与 Ascend C 内核进行对比：

```mermaid
flowchart TB
    S0["softmax_grad 入口"] --> S1["校验 shape / dtype / axes"]
    S1 --> S2{"NC1HWC0 且 ori_shape 为 2D/3D?"}
    S2 -- 是 --> S3["扩展 ori_shape<br/>并修正 axes"]
    S2 -- 否 --> S4["保持原始 ori_shape / axes"]
    S3 --> S5["将 axes 归一化为 list_axis"]
    S4 --> S5

    S5 --> S6{"format 需要轴映射?"}
    S6 -- 5HD --> S7["update_5hd_axis"]
    S6 -- FRACTAL_NZ --> S8["to_frac_z_axis"]
    S6 -- ND等其他格式 --> S9["沿用当前 list_axis"]
    S7 --> S10["得到计算轴 list_axis"]
    S8 --> S10
    S9 --> S10

    S10 --> S11{"特定 format 且双轴归约?"}
    S11 -- 是 --> S12["记录 disable_fuse_axes"]
    S11 -- 否 --> S13["直接进入 compute"]
    S12 --> S14["构造 placeholder<br/>调用 softmax_grad_compute"]
    S13 --> S14

    S14 --> C0

    subgraph C["softmax_grad_compute 主链"]
        C0["进入 compute"] --> C1["若 dtype 为 bfloat16<br/>先转 float32"]
        C1 --> C2{"双轴归约且命中 5HD/NZ?"}
        C2 -- 是 --> C3["推导 pad_c，并对 softmax<br/>执行 set_value 屏蔽 padding"]
        C2 -- 否 --> C4["跳过 padding 处理"]
        C3 --> C5{"high_performance 且<br/>float16 支持 float32 归约?"}
        C4 --> C5

        C5 -- 是 --> H1["临时转 float32 完成<br/>vmul + reduce_sum，再将 data_sum 转回 float16"]
        C5 -- 否 --> D0{"float16 且支持 float32 归约?"}

        D0 -- 是 --> D1["输入提升到 float32<br/>标记 has_improve_precision"]
        D0 -- 否 --> D2["按当前计算类型执行主链"]
        D1 --> D3["data_vmul = vmul(softmax, grad_softmax)"]
        D2 --> D3
        H1 --> D4
        D3 --> D4["data_sum = reduce_sum(..., keepdims=True)"]

        D4 --> B0{"多轴且包含最后一维?"}
        B0 -- 是 --> B1["先广播到 tmp_shape<br/>再广播到完整 shape"]
        B0 -- 否 --> B2["直接广播到目标 shape"]
        B1 --> R0["data_sub = vsub(grad_softmax, data_sum_tmp)"]
        B2 --> R0
        R0 --> R1["res = vmul(softmax, data_sub)"]

        R1 --> R2{"是否需要输出回转?"}
        R2 -- high_performance --> R3["直接返回 res"]
        R2 -- float16 --> R4["cast_to float16 后返回"]
        R2 -- bfloat16 --> R5["round 到 bfloat16 后返回"]
        R2 -- 否 --> R6["保持当前精度返回"]
    end

    R3 --> S16["tbe.auto_schedule"]
    R4 --> S16
    R5 --> S16
    R6 --> S16
    S16 --> S17["tbe.build"]
    S17 --> S18["生成 softmax_grad kernel"]
```



---

## 二、需求分析

### 2.1 外部组件依赖

本任务仅开发 **Ascend C softmax_grad 内核**，不新增 acLNN 或 L0 OP 实现。算子运行时仍依赖既有的算子调度与 TBE 框架，这些组件由基础平台提供，本 PR 不做改动，仅作为运行环境前提条件简要列出：

- **TBE 算子调度框架**：负责根据算子原型与 format，将输入张量映射为逻辑 ND 视图，并完成 tiling 信息（`SoftmaxGradTilingData`）的生成与下发；
- **AI Core Runtime**：负责将 Ascend C 编译得到的 kernel 部署到 AI Core 上执行；
- **算子注册与编译链路**：负责将 Ascend C 源码编译为可执行 kernel，并通过 op 描述文件与 TBE 脚本完成整体注册。

### 2.2 内部适配模块

由于本任务不涉及 acLNN 与 L0 OP 改动，Ascend C 内核只需与当前 experimental `softmax_grad` 的形状、dtype 与轴语义保持一致。内部适配模块主要包括：

- **连续化与 ND 视图规整**：`OpDef` 侧通过 `AutoContiguous`，aclnn 路径通过 `l0op::Contiguous` 将输入规整为连续内存，内核只处理 ND 连续视图；
- **shape/axis 适配**：Host 侧读取 `axes`/`dim` 属性，对负轴做规范化、排序去重；若为多轴，则要求这些轴在排序后连续；
- **tiling 数据生成**：由 tiling 组件计算 `outer`、`axisSize`、`inner`、`needCoreNum`、`tileSize` 并填充 `SoftmaxGradTilingData`；
- **kernel 调度**：由运行时根据 `needCoreNum` 将任务分发到多核执行，kernel 内部按 `rows = outer * inner` 做行级切分。

本设计文档后续章节主要围绕 Ascend C 内核本身的输入输出约束与运算流程进行展开。

### 2.3 需求模块设计

#### 2.3.1 算子原型表

> 以下定义与算子信息库 SoftmaxGrad 条目保持一致，其中属性名为 **axes**，类型为 listInt，默认值为 -1。:contentReference[oaicite:2]{index=2}

| 名称         | 类别 | dtype              | format | shape | 介绍                                                         |
| ------------ | ---- | ------------------ | ------ | ----- | ------------------------------------------------------------ |
| softmax      | 输入 | fp16 / fp32 / bf16 | ND     | all   | 输入，Softmax 正向输出，作为反向计算的基础概率分布           |
| grad_softmax | 输入 | fp16 / fp32 / bf16 | ND     | all   | 输入，来自上游损失对 Softmax 输出的梯度，运行时要求与 softmax 形状一致 |
| axes         | 属性 | listInt            | /      | /     | 可选属性，类型为 listInt，默认值为 `[-1]`；内部支持负轴，若传入多轴则在规范化后要求连续 |
| grad_x       | 输出 | fp16 / fp32 / bf16 | ND     | all   | 输出，损失对 Softmax 输入的梯度，shape 为 all，运行时与 softmax/grad_softmax 保持一致 |

> 根据当前 `experimental/activation/softmax_grad/op_host/softmax_grad_def.cpp` 的定义，SoftmaxGrad 支持动态 shape / 动态 rank，输入输出格式固定为 ND；连续化由 `AutoContiguous/Contiguous` 在框架侧完成。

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
    // 1. 从 tiling_data_gm 读取 SoftmaxGradTilingData（outer、axisSize、inner、needCoreNum、tileSize）
    // 2. 根据输入 dtype 选择对应的模板实例 SoftmaxGradND<half/float/bfloat16_t>
    // 3. 完成两遍扫描：第一次计算每行 s_row，第二次计算最终 grad_input 并写回
}
```

内部通过模板类 `SoftmaxGradND<T>` 针对不同数据类型（`half/float/bfloat16_t`）分别实例化，`SoftmaxGradTilingData` 则描述逻辑上的 `[N, D]` 视图及每个核负责的行区间。

#### 2.3.3 AscendC 算子相关约束

Ascend C 内核在设计上有以下关键约束：

- **维度约束**
  - aclnn 路径通过 `OP_CHECK_MAX_DIM` 将 Tensor 维度数限制在不超过 8 维；
  - Host 侧通过 `ComputeOuterAxisInner` 将输入 shape 与 `axes` 映射为 `outer`、`axisSize`、`inner` 三元组，其中 `axisSize` 为归约轴尺寸乘积，`outer` / `inner` 分别为归约轴前后维度乘积。

- **形状约束**
  - 要求 `gradOutput`、`output` 与 `out` 三者的 shape 完全一致，不支持当前实现中的广播场景。

- **axis / dim 约束**
  - `dim` 取值范围为 `[-rank, rank-1]`，支持负轴；
  - Host 侧优先读取 `axes(listInt)`，兼容读取标量 `dim(int)`；若为多轴，则在排序去重后要求各轴连续。

- **dtype 约束**
  - 内核支持 `float16`、`float32`、`bfloat16` 三种数据类型；
  - BF16 仅在 Ascend 910B~910E 等支持 BF16 的 SoC 上启用。

---

## 三、需求详细设计

### 3.1 使能方式

SoftmaxGrad Ascend C 内核由 C++ tiling + Runtime 调度链路统一调用：

- Host 侧 C++ tiling（`softmax_grad_tiling.cpp`）基于 `originShape` 读取 `axes`/`dim` 属性，完成负轴规范化、排序去重；当传入多轴时，要求这些轴在排序后连续。
- 随后通过 `ComputeOuterAxisInner` 计算 `outer`、`axisSize`、`inner`，并结合平台信息（UB 大小、核数等）填充 `SoftmaxGradTilingData`（`outer`、`axisSize`、`inner`、`needCoreNum`、`tileSize`）；同时依据 dtype 设置 FP16 / FP32 / BF16 三条 kernel 分支对应的 `tilingKey`。
- `OpDef` 的 `AutoContiguous` 以及 aclnn 路径中的 `l0op::Contiguous` 会提前将输入规整为 ND 连续内存；运行时根据 tiling 信息在多核上调度 `softmax_grad` Ascend C 内核执行。

当前设计仅涉及 Ascend C kernel 及其 C++ tiling，本任务不改动 acLNN 接口。

### 3.2 需求总体设计

本任务仅涉及 **Ascend C 内核** 实现。框架侧负责输入连续化与基本参数检查，Host 侧通过 C++ tiling 完成 `axes` 规范化以及 `outer/axisSize/inner` 计算，内核直接对连续 ND 视图执行两遍扫描。相关的并行切分、tile 规划与写回逻辑均在 Host + Kernel 协同下完成。

#### 3.2.1 host 侧设计

##### 3.2.1.1 核策略

核数策略由 tiling 模块统一规划，Host 侧不显式指定每个核的行数，而是：

- 在编译 / Tiling 阶段，根据张量规模等因素填充 `SoftmaxGradTilingData`（`outer`、`axisSize`、`inner`、`needCoreNum`、`tileSize`）：
  - tiling 数据实际为 `outer`、`axisSize`、`inner`、`needCoreNum`、`tileSize`；
  - kernel 侧将 `rows = outer * inner` 作为总行数，把 `axisSize` 作为每一行需要归约的长度；
  - 根据参与计算的 AICore 数量设置 `needCoreNum`；
  - 同时预估合适的 `tileSize`，保证单核在 UB 和 LocalMemory 约束下有足够的并行度。

Host 侧仅负责将 `tiling_data` 传递给 Ascend C 内核，AICore 在 `SoftmaxGradND<T>::Process` 中根据 `rows = outer * inner` 和 `needCoreNum` 动态计算每个核的 `rowStart/rowEnd`，实现负载均衡。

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

##### 3.2.1.4 axes 处理逻辑（含非最后一维场景）

- Host 侧通过 `GetAxesAttr` 读取属性：优先读取 `axes(listInt)`，若不存在则兼容读取标量 `dim(int)`，两者都未设置时默认使用最后一维。
- 规范化逻辑与 `softmax_grad_tiling.cpp` 一致：
  - 负轴会先转换为非负索引；
  - 多轴场景会先排序、去重；
  - 若去重后轴数大于 1，则要求这些轴在排序后连续，否则直接报错 `only contiguous axes supported`。
- 规范化后的轴列表会交给 `ComputeOuterAxisInner` 计算：
  - `outer = ∏ shape[0:firstAxis)`；
  - `axisSize = ∏ shape[firstAxis:lastAxis+1]`；
  - `inner = ∏ shape[lastAxis+1:rank)`。
- kernel 侧不直接保存原始 `axes` 列表，而是按 `rows = outer * inner` 逐行处理；对某一行 `rowIndex`，地址计算公式为 `idx = (o * axisSize + a) * inner + in`，其中 `o = rowIndex / inner`，`in = rowIndex % inner`。这意味着即使归约轴不是最后一维，也能通过 `inner` 这一跨步维正确访问数据。

**示例 1：单轴、非最后一维**

- 设 `originShape = [N, C, H, W]`，`axes = [-2]`，规范化后为 `[2]`。
- 此时 `outer = N * C`，`axisSize = H`，`inner = W`。
- kernel 会把总行数视为 `rows = outer * inner = N * C * W`，每一行沿 `H` 方向完成两遍扫描：
  第一遍先计算 `s_row(n,c,w)`，含义是对固定的 `(n,c,w)`，沿 `h = 0..H-1` 累加
  `grad_softmax[n,c,h,w] * softmax[n,c,h,w]`。
  第二遍再对同一 `(n,c,w)` 上的每个 `h` 计算
  `grad_x[n,c,h,w] = softmax[n,c,h,w] * (grad_softmax[n,c,h,w] - s_row(n,c,w))`。

**示例 2：多轴、连续归约**

- 设 `originShape = [N, C, H, W]`，`axes = [1, 2]`。
- 规范化后轴列表保持 `[1, 2]`，满足“连续多轴”约束。
- 此时 `outer = N`，`axisSize = C * H`，`inner = W`；kernel 会把 `C` 与 `H` 两个归约轴折叠为一段长度为 `C * H` 的连续逻辑归约区间，再沿 `W` 做跨步访问。

#### 3.2.2 kernel 侧设计

##### 3.2.2.1 kernel 侧实现描述

（关键实现要点与源码对齐）

- **入口派发**：`GET_TILING_DATA` 解析 tiling；`TILING_KEY_IS(1/2/3)` 选择 `SoftmaxGradND<T>` 模板实例。
- **逻辑视图**：输入已由框架侧规整为 ND 连续内存；Host 侧通过 `outer / axisSize / inner` 描述归约结构，kernel 将其视为 `rows = outer * inner` 行、每行长度为 `axisSize` 的扫描问题。
- **两遍扫描**：第一遍计算 `s = Σ(dy * y)`（FP32），第二遍计算 `dx = y * (dy - s)`（FP32，回写前按需 cast）。
- **UB ping-pong**：单核 UB 划分为两半，每半包含 `dy(T)/y(T)/dyFp32/yFp32` 四段；以事件 `EVENT_ID0/1` 进行 `MTE3↔MTE2` 与 `VEC` 的流水重叠。
- **按块处理**：`tileSize` 控制每次处理的元素数，上限 `PP_ELEMENT_NUM=1024`，尾块使用掩码/循环保证不越界。

Ascend C 内核的核心目标是在“逐行归约”的逻辑视图上实现 softmax 反向公式。若记 `N = outer * inner`，`D = axisSize`，则每一行都执行一次长度为 `D` 的归约与回写：

- 对于当前行 `i`，先计算
  `sum_i = sum_{k=0..D-1}(grad_output[i,k] * output[i,k])`
- 再对该行每个位置 `j` 计算
  `grad_input[i,j] = output[i,j] * (grad_output[i,j] - sum_i)`

其中 `i ∈ [0, N)` 表示行索引，`j ∈ [0, D)` 表示该行上的归约位置。实现分为两遍扫描：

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
    K0["读取 SoftmaxGradTilingData<br/>(outer,axisSize,inner,needCoreNum,tileSize)"] --> K1["计算当前核负责的<br/>rowStart,rowEnd"]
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

与 1.2.2.3 中基于动态 TBE 实现整理的流程图相比，当前 Ascend C 实现存在以下差异：

1. **广播能力**
   - 动态 TBE 实现支持 `softmax` 与 `grad_softmax` 之间的 shape 广播；
   - Ascend C 内核要求三路 Tensor shape 完全一致，不再支持广播逻辑；
   - 这样可以简化 kernel 实现，避免在 AICore 中处理复杂的广播索引。

2. **axes 能力边界**
   - 动态 TBE 主流程直接在 `axes` 列表上做 `reduce_sum(..., keepdims=True)`；
   - Ascend C Host 侧也支持读取 `axes(listInt)`，但若传入多轴，则要求排序去重后连续；aclnn 当前调用路径实际传入的是单轴 `dim`。
   - 因此，两者在“支持负轴、支持多轴表达”这一点上方向一致，但 Ascend C 对多轴输入增加了“连续区间”约束，以便映射到 `outer/axisSize/inner` 三元组。

3. **数据布局处理**
   - 动态 TBE 流程图聚焦的是表达式层的广播、归约与逐元素运算主链；
   - 当前 experimental Ascend C 实现的 `OpDef` 只注册了 ND 格式，并通过 `AutoContiguous/Contiguous` 将输入规整为连续内存；kernel 不再直接处理多种物理 format。

4. **执行组织方式**
   - 动态 TBE 以张量表达式方式描述整个算子主链；
   - Ascend C 版本则将计算拆分为“第一遍求每行 `s = Σ(dy * y)`、第二遍求 `dx = y * (dy - s)`”两次显式扫描，并在 UB 中按 `tileSize` 分块执行。

整体而言，Ascend C 实现以 **对齐动态 TBE 的核心数学公式** 为前提，收缩了广播和部分多轴自由度，并把表达式层主链改写为面向 AICore 的两遍扫描实现。

### 3.3 支持硬件

SoftmaxGrad L0 算子计划支持如下 Ascend 硬件平台（以算子任务书为准）：

- Ascend 910 系列（910、910A 等）：支持 FP16 / FP32 计算路径；
- Ascend 910B~910E 系列：在 FP16 / FP32 的基础上新增 BF16 计算路径；
- 其他支持 L0 + Ascend C 的 SoC 平台，可在后续验证通过后补充到支持列表中。

硬件支持列表需与算子任务书保持一致，后续若有新增或下线平台，需要同步更新本设计文档。

### 3.4 算子约束限制

SoftmaxGrad L0 算子具有如下约束：

- 输入 `gradOutput`、`output` 与输出 `out` 的 shape 必须完全一致；
- 不支持广播；
- aclnn 当前调用路径使用单轴 `dim`，范围为 `[-rank, rank-1]`；若直接从 L0 层传入 `axes(listInt)`，则多轴需在规范化后连续；
- Tensor 维度数不超过 8 维；
- 支持 dtype：FP16 / FP32 / BF16，其中 BF16 仅在 Ascend 910B~910E 等平台开启；
- 输入 Tensor 需满足 L0 框架的基本对齐与连续性要求，若不满足则通过 `AutoContiguous/Contiguous` 规整后再参与计算。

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
