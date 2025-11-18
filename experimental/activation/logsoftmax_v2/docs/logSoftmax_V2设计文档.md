# 【社区任务】LogSoftmaxV2 算子设计文档

## 提交位置

- 仓库：`ops-nn`（示例，实际以本 PR 所在仓库为准）。
- TBE 源码：`/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe/impl/logsoftmax_v2.py`（参考 `logsoftmax_v2` 的 TBE Python 实现）。
- acLNN 接口：`ops-nn/experimental/activation/logsoftmax_v2/op_host/op_api/aclnn_logsoftmax_v2.cpp`。
- L0 OP：`ops-nn/experimental/activation/logsoftmax_v2/op_host/op_api/logsoftmax_v2.cpp`。
- Ascend C 内核：`ops-nn/experimental/activation/logsoftmax_v2/op_kernel/logsoftmax_v2.cpp` / `ops-nn/experimental/activation/logsoftmax_v2/op_kernel/logsoftmax_v2.h`。

> 以上路径为示例性描述，用于说明本设计文档关联的源码位置，实际仓库结构请以 PR 中给出的目录为准。

---

## 一、需求背景

### 1.1 需求来源

LogSoftmax 算子在分类网络、语言模型以及序列建模任务中被大量使用，典型场景包括：

- 配合 `NLLLoss`/`CrossEntropyLoss` 作为最后一层输出。
- Transformer 中注意力得分的对数归一化。
- 其他需要对概率分布取对数形式的模块。

现网图模式中已存在 TBE 版本 `logsoftmax_v2`，但在 L0 场景中，需要一套对齐 PyTorch 等主流框架行为的 acLNN 接口与 Ascend C 内核，实现端到端训练与推理链路的统一调用。

本次算子开发来自社区任务需求，目标是：

- 在 **不改变框架调用语义** 的前提下，实现 `aclnnLogSoftmaxV2` 接口；
- 复用并对齐 **TBE `logsoftmax_v2` 源码** 的数值实现，保证精度与行为一致；
- 提供 L0 端专用的 **LogSoftmaxV2 Ascend C 内核 + Host 封装**；
- 形成完整的设计文档，便于社区后续维护与性能优化。

### 1.2 背景介绍

#### 1.2.1 LogSoftmaxV2 算子实现优化

在深度学习中，Softmax 的对数形式 `log_softmax` 具有以下优势：

- 将概率空间中的乘法转化为对数空间中的加法，数值更稳定；
- 在 `log_softmax + NLLLoss` 组合中，避免重复计算 `log(sum(exp(x)))`，可降低整体计算量；
- 在极大似然训练中更易于梯度推导和实现。

在实际实现中，LogSoftmaxV2 通常采用 **Log-Sum-Exp 稳定技巧**：

\[
\mathrm{logsoftmax}(x_i) = x_i - \log\sum_j e^{x_j}
= x_i - \left(m + \log\sum_j e^{x_j - m}\right),
\]
其中 \(m = \max_j x_j\) 用于避免指数溢出。

算子调用频率高且张量规模大，对 **算子性能、LocalMemory 利用率和数值稳定性** 都有较高要求。TBE 版本已经在图模式下经过长期验证，但其实现偏向 AI Core 图模式、支持广播和多轴归约，无法直接满足 L0 端 acLNN 的接口语义。因此，需要在继承 TBE 公式与思路的基础上，针对 L0 的运行时和内存模型重新设计 LogSoftmaxV2 的 Host 封装与 Ascend C 内核。

#### 1.2.2 LogSoftmaxV2 算子现状分析

##### 1.2.2.1 TBE 算子支持的数据类型和数据格式

**与算子信息库保持一致**：本节严格对齐 `logsoftmax_v2` 的算子信息库登记（dtype/format/axis 能力以信息库为准；若库侧更新，以库为准）。结合当前 TBE 源码能力核对如下：

- **数据类型（dtype）**
  - 支持：`float16`、`float32`（源码 `para_check.check_dtype` 白名单仅含 `float16/float32`）。当输入为 `float16` 且平台支持 `tbe.dsl.vexp(float32)` 时，计算阶段会**临时提升到 `float32`** 以提高数值精度，输出前再 cast 回输入 dtype。

- **数据格式（format）**
  - 与算子信息库登记一致（常见登记为 `ND / NC1HWC0(5HD) / NDC1HWC0 / FRACTAL_NZ` 等）。TBE 源码以 **逻辑 ND 视图** 组织计算，不在源码中硬编码具体 format；底层由框架完成 format→逻辑 ND 的 shape 映射。**以算子信息库为准**。

- **形状与 axis 能力**
  - 输入与输出 **shape 相同**；`axis` 支持 `int` 或 `list[int]`（可为负轴，内部统一规范化为正轴）。源码通过 `shape_util.axis_check / shape_refine / simplify_axis_shape` 完成 axis 归一与维度化简。

> 备注：TBE 在特定 SoC（如 `Ascend610/Ascend310P/Ascend910/BS9SX1A`）与**白名单形状**下，采用 `dyn_impl.log_softmax_v2` 的静态路径优化，不影响对外 dtype/format/axis 能力声明。

##### 1.2.2.2 TBE 算子实现描述

TBE `logsoftmax_v2` 的实现严格遵循 **Log-Sum-Exp 稳定技巧**，并包含精度改进与特殊路径优化。源码关键逻辑概述如下：

1. **参数与模式检查**
   - `impl_mode ∈ {high_performance, high_precision}`，高精度模式在 `reduce_max` 中开启 `priority_flag=True`；其余流程一致。
   - 检查 dtype（`float16/float32`）与 shape 合法性；将 `axis` 规范为合法取值（支持负轴、列表）。

2. **形状规整与占位创建**
   - 通过 `shape_refine / simplify_axis_shape` 将形状化简；创建 `tvm.placeholder(shape, dtype)` 作为输入占位。

3. **核心计算（`log_softmax_v2_compute`）**
   - 计算 `x_max = reduce_max(x, axis, keepdims=True)`；广播为输入 shape。
   - 计算 `x_shift = x - x_max`；
   - **精度提升分支**：若 `inp_dtype == float16` 且平台支持 `vexp(float32)`，则将 `x_shift` **cast 到 `float32`** 后再继续计算，并在输出前 cast 回 `float16`。
   - 计算 `exp(x_shift)`、沿 `axis` 求和 `sum_exp`、取对数 `log_sum_exp = log(sum_exp)`；
   - 最终 `y = x_shift - log_sum_exp`，必要时 cast 回输入 dtype。

4. **特殊路径（白名单形状 + 特定 SoC）**
   - 当 SoC 属于 `Ascend610 / BS9SX1A / Ascend310P / Ascend910` 且 shape 命中白名单
     `[[2105352, 21], [8, 81, 25276], [1003520, 11]]` 时，进入 **静态上下文** 并调用 `dyn_impl.log_softmax_v2`，以获得更优排布与性能。

5. **调度与构建**
   - 以 `auto_schedule(result)` 生成调度，`build(sch, config)` 产出 kernel。

##### 1.2.2.3 TBE 算子实现流程图

下面的流程图对齐 TBE 源码（含高精度模式与白名单形状静态路径）：

```mermaid
flowchart TD
  I0["输入: x(dtype), axis, impl_mode, attrs"] --> I1["dtype/shape/axis 合法性检查"]
  I1 --> I2["axis 规范化 + shape_refine/simplify_axis"]
  I2 --> I3{"SoC∈{610,310P,910,BS9SX1A}<br/>且 shape ∈ 白名单?"}
  I3 -- 是 --> S0["进入静态上下文 OpContext('static')"]
  S0 --> S1["调用 dyn_impl.log_softmax_v2()"]
  S1 --> RET["返回"]
  I3 -- 否 --> N0["tvm.placeholder(shape,dtype)"]
  N0 --> N1{"impl_mode == high_precision ?"}
  N1 -- 是 --> P0["reduce_max(x, axis, keepdims=True,<br/>priority_flag=True)"]
  N1 -- 否 --> P1["reduce_max(x, axis, keepdims=True)"]
  P0 --> P2
  P1 --> P2
  P2["x_shift = x - broadcast(x_max)"] --> P3{"inp_dtype==fp16 且支持 vexp(fp32) ?"} 
  P3 -- 是 --> P4["cast x_shift → fp32"]
  P3 -- 否 --> P5["保持原 dtype"]
  P4 --> Q0
  P5 --> Q0
  Q0["exp(x_shift) → sum(axis, keepdims=True) → log()"] --> Q1["y = x_shift - broadcast(log_sum_exp)"]
  Q1 --> Q2{"是否需要 cast 回输入 dtype ?"}
  Q2 -- 是 --> Q3["cast(y, input_dtype)"]
  Q2 -- 否 --> Q4["保持当前 dtype"]
  Q3 --> B0["auto_schedule → build"]
  Q4 --> B0
  B0 --> RET
```

## 二、需求分析

### 2.1 外部组件依赖

LogSoftmaxV2 L0 实现依赖如下外部组件和基础库：

- **CANN Runtime / ACL**
  - 依赖 ACL 运行时提供的 `aclTensor`、`aclrtStream`、workspace 分配及算子执行接口；
  - 依赖 CommonOpExecutor 相关基础设施统一管理 workspace 与中间 Tensor 生命周期。
- **acLNN 框架**
  - 通过 `aclnnLogSoftmaxV2` 相关接口对外暴露算子能力；
  - 承接上层框架（如 PyTorch）传入的 Tensor、`dim` 与 stream 等运行时信息。
- **编译与构建工具链**
  - Ascend C 编译器，用于将 `logsoftmax_v2` Ascend C 源码编译为 AICore 可执行 kernel；
  - CMake / 编译脚本，用于将 Host 侧 C++ 源码编译并链接到算子库中。

上述依赖组件均为 CANN 体系既有模块，本算子不再新增新的外部库依赖。

### 2.2 内部适配模块

围绕 LogSoftmaxV2，L0 需要适配的内部模块主要包括：

- **Tensor 适配模块**
  - `l0op::Contiguous`：将输入 `x` 转换为连续内存布局，屏蔽外部 format 差异；
  - `l0op::Cast`：用于将 Ascend C 中间结果转换为用户期望的输出 dtype；
  - `l0op::ViewCopy`：用于在保持 View 语义的前提下，将计算结果拷贝到最终输出 Tensor。
- **算子封装模块**
  - `l0op::LogSoftmaxV2`：封装 AICore kernel 的 Launch 参数与属性；
  - `ADD_TO_LAUNCHER_LIST_AICORE` 宏：用于将 LogSoftmaxV2 kernel 加入执行队列。
- **tiling 与调度模块**
  - `LogSoftmaxV2TilingData`：与 Ascend C 头文件保持一致，包含 `batchSize`（行数 N）、`lastDimSize`（每行长度 D）、`needCoreNum`（参与计算的 AICore 数量）、`tileSize`（D 方向单次处理的元素数）等字段；
  - 内核内部根据 `batchSize` 和 `needCoreNum` 动态计算每个核的 `rowStart/rowEnd`，不再在 tiling 结构中显式保存 `rowsPerCore` 或 `tilingKey`。

这些模块在 CANN 中已有通用实现，本算子只需按规范接入和调用。

为便于对照头文件，这里给出 acLNN 与 L0 公共接口的原型说明（与 `aclnn_logsoftmax_v2.h`、`logsoftmax_v2.h` 保持一致）：

```c
// level2: acLNN 接口
ACLNN_API aclnnStatus aclnnLogSoftmaxV2GetWorkspaceSize(const aclTensor* input,
                                                         int64_t dim,
                                                         aclTensor* output,
                                                         uint64_t* workspaceSize,
                                                         aclOpExecutor** executor);

ACLNN_API aclnnStatus aclnnLogSoftmaxV2(void* workspace,
                                        uint64_t workspaceSize,
                                        aclOpExecutor* executor,
                                        aclrtStream stream);

```

```c++
// level0: L0 OP 封装接口
namespace l0op {
aclTensor* LogSoftmaxV2(const aclTensor* input,
                        int64_t dim,
                        aclOpExecutor* executor);
} // namespace l0op

```

### 2.3 需求模块设计

#### 2.3.1 AscendC 算子原型

Ascend C 内核的原型如下（简化后的逻辑形式）：

```c++
__aicore__ inline void logsoftmax_v2(
    GM_ADDR    input_gm,
    GM_ADDR    output_gm,
    GM_ADDR    workspace_gm,
    GM_ADDR    tiling_data_gm)
{
    // 1. 从 tiling_data_gm 读取 LogSoftmaxV2TilingData（batchSize、lastDimSize、needCoreNum、tileSize）
    // 2. 根据输入 dtype 选择对应的模板实例 LogSoftmaxV2ND<half/float/bfloat16_t>
    // 3. 完成两遍扫描：第一遍计算每行的 log_sum_exp，第二遍计算最终 output 并写回
}

```

内部通过模板类 `LogSoftmaxV2ND<T>` 针对不同数据类型（`half/float/bfloat16_t`）分别实例化，`LogSoftmaxV2TilingData` 则描述逻辑上的 `[N, D]` 视图及每个核负责的行区间。

#### 2.3.1 AscendC 算子相关约束

Ascend C 内核在设计上有以下关键约束：

- **维度约束**
  - 通过 `OP_CHECK_MAX_DIM` 将 Tensor 维度数限制在不超过 8 维；
  - 逻辑上将 ND Tensor 展开为 `[N, D]`，其中 `D` 为沿 `dim` 的长度，`N` 为其余维度乘积。
- **形状约束**
  - 要求输入 `input` 与输出 `output` 的 shape 完全一致，不再支持 TBE 中的广播场景；
  - 不支持多轴归约，`dim` 为单轴。
- **axis / dim 约束**
  - `dim` 取值范围为 `[-rank, rank-1]`，支持负轴；
  - 内部在 Host 侧统一将 `dim` 规范化为非负整型。
- **dtype 约束**
  - 内核支持 `float16`、`float32`、`bfloat16` 三种数据类型；
  - BF16 仅在 Ascend 910B~910E 等支持 BF16 的 SoC 上启用。

------

## 三、需求详细设计

### 3.1 使能方式

LogSoftmaxV2 在 L0 端主要通过 acLNN 框架使能，整体调用关系如下：

- 上层框架（如 PyTorch 前端）调用 `aclnnLogSoftmaxV2`；
- acLNN 接口内部构建 `aclOpExecutor`，完成参数检查、Contiguous 处理与中间 Tensor 分配；
- 通过 `l0op::LogSoftmaxV2` 将算子封装为 AICore kernel 任务，并加入执行队列；
- 由 Runtime 在指定 `aclrtStream` 上调度执行。

当前主要使能方式为 **ACLNN + L0 + Ascend C** 链路，不再依赖图模式下的 TBE 调度。

### 3.2 需求总体设计

LogSoftmaxV2 L0 实现整体采用“三层结构”：

1. acLNN 接口层：负责 API 对接与通用参数检查；
2. L0 OP 封装层：负责构造 AICore kernel 调用、Contiguous/Cast/ViewCopy 等辅助算子调用；
3. Ascend C 内核层：负责具体的逐元素运算与归约，实现核心数学公式。

#### 3.2.1 host 侧设计

##### 3.2.1.1 核策略

核数策略由 tiling 模块统一规划，Host 侧不显式指定每个核的行数，而是：

- 在编译 / Tiling 阶段，根据张量规模等因素填充 `LogSoftmaxV2TilingData`（`batchSize`、`lastDimSize`、`needCoreNum`、`tileSize`）：
  - 将逻辑形状展开为 `[N, D]`，并分别写入 `batchSize = N`、`lastDimSize = D`；
  - 根据参与计算的 AICore 数量设置 `needCoreNum`；
  - 同时预估合适的 `tileSize`，保证单核在 UB 和 LocalMemory 约束下有足够的并行度。

Host 侧仅负责将 `tiling_data` 传递给 Ascend C 内核，AICore 在 `LogSoftmaxV2ND<T>::Process` 中根据 `batchSize` 和 `needCoreNum` 动态计算每个核的 `rowStart/rowEnd`，实现负载均衡。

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

当前版本的 Ascend C 头文件中不再显式保存 `tilingKey` 字段，而是通过模板参数 `T` 对不同数据类型进行静态实例化：

- 编译阶段分别生成 `LogSoftmaxV2ND<half>`、`LogSoftmaxV2ND<float>` 和 `LogSoftmaxV2ND<bfloat16_t>` 三个内核实现；
- Host 侧在调用时根据 `input` 的 dtype 选择对应的模板实例，无需再在 `LogSoftmaxV2TilingData` 中传递 `tilingKey`；
- 如后续需要引入更复杂的 tiling 场景（例如不同的 tileSize/UB 布局组合），可以在保持现有接口不变的前提下，在 tiling 结构或编译期宏中扩展类似 `tilingKey` 的标识位。

这种设计兼顾了接口的简洁性和后续扩展空间，与当前头文件中的定义保持一致。

#### 3.2.2 kernel 侧设计

##### 3.2.2.1 kernel 侧实现描述

AscendC 内核实现以逻辑二维视图 `[N, D]` 为目标，对齐 TBE 公式但**不承载** TBE 的广播与多轴能力。核心为两遍扫描的 Log-Sum-Exp：

- **第一遍（归约）**：分块加载每行数据（步长 `tileSize`）到 UB，计算 `rowMax` 与 `sumExp`，得到该行 `log_sum_exp = rowMax + log(sumExp)`；必要时在 UB 中提升到 `fp32` 以保证数值稳定。
- **第二遍（写回）**：再次分块读取原始行，计算 `y = x - log_sum_exp`，按目标 dtype 写回 GM。尾块通过掩码/标量路径处理，保证不越界。

与 TBE 的对应关系：数值公式完全一致；但 Axis 固定为单轴 `dim`，由 Host 将 ND 张量展平为 `[N, D]`；不涉及 SoC/白名单分支与 `priority_flag` 差异，精度策略由模板与 `fp16→fp32` 中间计算实现。

##### 3.2.2.2 AscendC 实现流程图

```mermaid
flowchart TD
  K0["读取 LogSoftmaxV2TilingData<br/>(batchSize=N,lastDimSize=D,needCoreNum,tileSize)"]
  --> K1["根据核号计算 rowStart,rowEnd"]
  K1 --> K2{"遍历行 row ∈ [rowStart,rowEnd)"}
  K2 --> K3["初始化 rowMax=-INF, sumExp=0 (fp32)"]
  K3 --> K4{"第一遍: col=0..D-1, step=tileSize"}
  K4 --> K5["GM→UB 读入 x_tile"]
  K5 --> K6["必要时 cast x_tile→fp32"]
  K6 --> K7["更新 rowMax；累加 sumExp=∑exp(x_tile-rowMax)"]
  K7 --> K4
  K4 --> K8["log_sum_exp = rowMax + log(sumExp)"]
  K8 --> K9{"第二遍: col=0..D-1, step=tileSize"}
  K9 --> K10["GM→UB 读入 x_tile"]
  K10 --> K11["y_tile = x_tile - log_sum_exp (在 fp32)"]
  K11 --> K12["如需 cast 回目标 dtype"]
  K12 --> K13["UB→GM 写回 y_tile"]
  K13 --> K9
  K9 --> K2
  K2 --> KEND["该核完成"]
```

##### 3.2.2.3 AscendC 实现流程图与 TBE 流程图存在的差异点总结

对齐最新 TBE 源码后，AscendC 流程与 TBE 流程的差异总结如下：

1. **广播与多轴能力**：TBE 支持广播与 `axis=list[int]` 的多轴归约；AscendC 仅支持**单轴**，且要求输入/输出 shape 一致，广播由 Host/上层改写。
2. **精度路径**：TBE 的高精度模式在 `reduce_max` 使用 `priority_flag=True`，并在 `fp16` 场景下条件性使用 `vexp(fp32)` 提升精度；AscendC 采用统一的 `fp16→fp32` 中间计算模板，无 `priority_flag` 分支。
3. **平台/形状特化**：TBE 对 `Ascend610/310P/910/BS9SX1A` 的**白名单形状**走 `dyn_impl` 静态路径；AscendC 不区分该路径，由 tiling 与两遍扫描统一覆盖。
4. **调度与构建**：TBE 经 `auto_schedule → build` 生成 TVM 内核；AscendC 为手写 kernel，由 L0 OP 封装负责 launch 与资源管理。

### 3.3 支持硬件

LogSoftmaxV2 L0 算子计划支持如下 Ascend 硬件平台（以算子任务书为准）：

- Ascend 910 系列（910、910A 等）：支持 FP16 / FP32 计算路径；
- Ascend 910B~910E 系列：在 FP16 / FP32 的基础上新增 BF16 计算路径；
- 其他支持 L0 + Ascend C 的 SoC 平台，可在后续验证通过后补充到支持列表中。

硬件支持列表需与算子任务书保持一致，后续若有新增或下线平台，需要同步更新本设计文档。

### 3.4 算子约束限制

LogSoftmaxV2 L0 算子具有如下约束：

- 输入 `input` 与输出 `output` 的 shape 必须完全一致；
- 不支持广播与多轴归约，`dim` 为单轴，范围为 `[-rank, rank-1]`；
- Tensor 维度数不超过 8 维；
- 支持 dtype：FP16 / FP32 / BF16，其中 BF16 仅在 Ascend 910B~910E 等平台开启；
- 输入 Tensor 需满足 L0 框架的基本对齐与连续性要求，若不满足则通过 `Contiguous` 规整后再参与计算。

------

## 四、特性交叉分析

从系统整体角度看，LogSoftmaxV2 L0 算子主要与以下模块存在交叉影响：

- **后续损失函数（NLLLoss / CrossEntropyLoss 等）**
  - 需要确保 LogSoftmaxV2 的 `dim` 语义、数值范围与上游 / 下游算子约定一致；
  - `logsoftmax + NLLLoss` 组合应与直接使用 `CrossEntropyLoss` 的结果在数值上等价或在允许误差范围内。
- **LogSoftmax 反向算子（LogSoftmaxGrad）**
  - 前向输出 `logsoftmax` 将直接作为反向算子的输入之一；
  - 需保证前向与反向在 shape、dim 和 dtype 上严格对齐，确保自动求导链路闭合。
- **训练链路与自动求导系统**
  - LogSoftmaxV2 的数值精度与稳定性直接影响梯度大小和训练收敛行为；
  - 在混合精度训练（AMP）场景中，需与其他激活类算子（Softmax、GELU 等）共同维持合理的数值区间。
- **性能与资源管理模块**
  - LogSoftmaxV2 的性能会影响整体训练与推理吞吐，该算子需要在 AICore 利用率和 LocalMemory 占用之间进行权衡；
  - workspace 和中间 Tensor 的使用需与其他算子共享 Executor 资源，避免因单算子占用过多导致整体性能下降。

综合来看，LogSoftmaxV2 既服务于 **训练阶段** 也服务于 **推理阶段**，是多类任务输出端的重要基础算子，其数值行为和性能表现直接影响模型收敛速度与线上推理稳定性。

------

## 五、可测试分析

### 5.1 精度标准 / 性能标准

**精度标准**

- 与 CPU 参考实现（或高精度浮点实现）对齐：
  - FP32：最大绝对误差 `max_abs_err ≤ 1e-4`；
  - FP16 / BF16：最大绝对误差 `max_abs_err ≤ 1e-3`。
- 在与 TBE `logsoftmax_v2` 对比测试中，随机输入数据下的输出差异需满足上述阈值，确保 L0 实现 **精度不低于 TBE**。

测试覆盖场景应包括：

- 不同维度数（1D~8D）、不同 `dim`（包含负轴）；
- 典型网络中的实际 shape（如 `[batch, num_classes]`、`[batch, head, seq_len]` 等）；
- 不同 dtype（FP16 / FP32 / BF16）以及混合精度场景（输入/输出 dtype 不同）。

**性能标准**

- 在典型训练和推理场景下，LogSoftmaxV2 L0 内核性能需满足：
  - all-core 场景下，单次调用耗时不高于 TBE 版本的 105%（误差范围内），即 **性能不低于 TBE**；
  - 对关键形状（如 `[256, 1000]`、`[32, 16, 1024]` 等）进行重点测试。

测试指标包括：

- 单次算子调用耗时；
- 吞吐量（samples/s 或 tokens/s）；
- AICore 利用率和 GM 带宽利用率。

### 5.2 兼容性分析

为了确保兼容性，LogSoftmaxV2 L0 需要通过以下方面验证：

1. **框架兼容性**
   - 与 PyTorch 前端的 `log_softmax + NLLLoss`、`log_softmax + CrossEntropyLoss` 等组合使用时，训练与推理结果与参考实现一致或差异可接受；
   - 与现有 acLNN 算子组合使用时，不引入额外的 shape、dtype 或 dim 约束冲突。
2. **平台兼容性**
   - 在 Ascend 910 与 910B~910E 等不同 SoC 上完成功能与性能回归，确认 BF16 分支仅在支持平台上启用；
   - 在不同固件版本和 CANN 版本下进行基础回归测试。
3. **混合精度与图模式兼容性**
   - 在 AMP / 混合精度训练场景下，确认 LogSoftmaxV2 与 Cast、Loss 等算子协同工作，不产生溢出或数值异常；
   - 虽然本算子主要面向 L0 场景，但需要确认与图模式 pipeline 在同一工程中共存时不会引入编译与链接冲突。

通过以上精度、性能与兼容性分析与测试，确保 LogSoftmaxV2 L0 算子在不同框架、不同硬件平台和不同训练/推理策略下均能稳定运行。

