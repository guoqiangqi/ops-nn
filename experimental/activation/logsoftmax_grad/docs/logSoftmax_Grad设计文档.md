# 【社区任务】LogSoftmaxGrad 算子设计文档

## 提交位置

- 仓库：`ops-nn`（示例，实际以本 PR 所在仓库为准）。
- TBE 源码：`/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe/impl/logsoftmax_grad.py`（参考 `logsoftmax_grad` 的 TBE Python 实现）。
- acLNN 接口：`ops-nn/experimental/activation/logsoftmax_grad/op_host/op_api/aclnn_logsoftmax_backward.cpp`。
- L0 OP：`ops-nn/experimental/activation/logsoftmax_grad/op_host/op_api/logsoftmax_grad.cpp`。
- Ascend C 内核：`ops-nn/experimental/activation/logsoftmax_grad/op_kernel/logsoftmax_grad.cpp` / `ops-nn/experimental/activation/logsoftmax_grad/op_kernel/logsoftmax_grad.h`。

> 以上路径为示例性描述，用于说明本设计文档关联的源码位置，实际仓库结构请以 PR 中给出的目录为准。

## 一、需求背景

### 1.1 需求来源

LogSoftmax 反向算子在分类网络（`LogSoftmax + NLLLoss`）、注意力机制、语言模型等训练场景中被高频调用，对性能与数值稳定性都比较敏感。现网图模式中已存在 TBE 版本 `logsoftmax_grad`，但在 L0 场景中，需要一套对齐 PyTorch 等主流框架行为的 acLNN 接口与 Ascend C 内核，实现端到端训练链路。

本次算子开发来自社区任务需求，目标是：

- 在 **不改变框架调用语义** 的前提下，实现 `aclnnLogSoftmaxBackward` 接口；
- 复用并对齐 **TBE `logsoftmax_grad` 源码** 的数值实现，保证精度与行为一致；
- 提供 L0 端专用的 **LogSoftmaxGrad Ascend C 内核 + Host 封装**；
- 形成完整的设计文档，便于社区后续维护与性能优化。

### 1.2 背景介绍

#### 1.2.1 LogSoftmaxGrad 算子实现优化

在训练场景下，LogSoftmax 反向通常出现在：

- 多分类任务最后一层的概率归一化（如 `Linear → LogSoftmax → NLLLoss`）；
- Transformer/语言模型中，对 logits 做对数归一化后计算序列损失；
- 其他需要对数概率分布的模块中（提升数值稳定性，避免直接对很小概率取 log）。

算子调用频率高且张量规模大，对 **算子性能、LocalMemory 利用率和数值稳定性** 都有较高要求。TBE 版本已经在图模式下经过长期验证，但其实现偏向 AI Core 图模式、支持广播和多轴归约，无法直接满足 L0 端 acLNN 的接口语义。因此，需要在继承 TBE 公式与思路的基础上，针对 L0 的运行时和内存模型重新设计 LogSoftmaxGrad 的 Host 封装与 Ascend C 内核。

#### 1.2.2 LogSoftmaxGrad 算子现状分析

##### 1.2.2.1 TBE 算子支持的数据类型和数据格式

结合当前 TBE 源码 `log_softmax_grad`，其能力范围大体如下：

- **数据类型（dtype）**
  - 支持：`float16`、`float32`；
  - 计算阶段：当输入为 `float16` 且平台支持 `tbe.dsl.vexp` 的 `float32` 实现时，会将 `input_x`、`input_dy` 提升为 `float32` 做指数、归约和乘加运算（`has_improve_precision = True`）；
  - 写回阶段：若启用了精度提升，则在得到 `result` 后再 cast 回 `float16`，保持输出 dtype 与输入一致。

- **数据格式（format）**
  - 源码中仅对 `input_dy` / `input_x` 的 shape 进行校验与精简，未显式区分多种物理格式；
  - 结合前端调用约定，可认为 TBE 实现逻辑上按 **ND 连续布局** 进行处理，NCHW / NHWC 等格式均由上游在进入 TBE 之前完成 layout 转换；
  - 因此，在本设计文档中统一将 TBE 版本的 `log_softmax_grad` 视为 **仅支持 ND 逻辑格式**。

- **形状与 axis 能力**
  - `input_dy["shape"]` 与 `input_x["shape"]` 必须完全一致，否则通过 `error_manager_vector.raise_err_two_input_shape_invalid` 直接报错，不支持输入之间的 shape 广播；
  - `axis` 支持单轴或多轴（`int` 或 `list[int]`），可为负轴；在进入计算前会经过：
    - `shape_util.axis_check` 做合法性检查与负轴归一化；
    - `shape_util.shape_refine` / `shape_util.simplify_axis_shape` 做维度折叠，简化为更适合计算的 shape / axis 组合；
  - 在 `log_softmax_grad_compute` 中，沿归约轴调用 `tbe.sum(input_dy, axis, True)` 得到保持归约维度为 1 的 `data_sum`，再 broadcast 到 `shape1`，从而完成梯度公式中 `∑_j grad_output_j` 的实现。

##### 1.2.2.2 TBE 算子实现描述

LogSoftmax 前向定义为（记 `x` 为输入，`y` 为输出）：

yi=log⁡(exi∑jexj)=xi−log⁡∑jexj  y_i = \log\left(\frac{e^{x_i}}{\sum_j e^{x_j}}\right)      = x_i - \log \sum_j e^{x_j}yi=log(∑jexjexi)=xi−logj∑exj

其梯度公式可写为：

grad_inputi=grad_outputi−eyi⋅∑jgrad_outputj  \mathrm{grad\_input}_i  = \mathrm{grad\_output}_i  - e^{y_i} \cdot \sum_j \mathrm{grad\_output}_jgrad_inputi=grad_outputi−eyi⋅j∑grad_outputj

其中 eyie^{y_i}eyi 即 Softmax 输出 softmax(x)i\mathrm{softmax}(x)_isoftmax(x)i。在张量形式下（沿给定 `axis` 做 LogSoftmax），核心数学公式为：

grad_input=grad_output−exp⁡(output)⋅∑axis(grad_output)  \mathrm{grad\_input} =  \mathrm{grad\_output} -  \exp(\mathrm{output}) \cdot  \sum\nolimits_{\text{axis}}(\mathrm{grad\_output})grad_input=grad_output−exp(output)⋅∑axis(grad_output)

其实现流程概括如下：

1. **输入检查与广播**
   - 校验 `output` 与 `grad_output` 的 dtype、format 和 shape；
   - 若两者 shape 不一致，通过 `shape_util.broadcast_shapes` 得到公共 shape，并将两者广播到该 shape 上。
2. **精度提升与类型处理**
   - 当输入为 `float16` 时，在计算阶段统一提升为 `float32`，减少指数与归约运算的舍入误差；
   - 若输出需要保持 `float16`，会在结果阶段再 cast 回去。
3. **梯度归约与指数计算**
   - 计算 `data_sum = reduce_sum(grad_output, axis, keepdims=True)`，得到沿 `axis` 的梯度和，形状在该轴上保持维度 1，便于后续广播；
   - 计算 `data_exp = exp(output)`，得到 Softmax 结果（逻辑上的 `softmax(x)`）。
4. **广播与逐元素运算**
   - 若发生过 shape 广播，则将 `data_sum` 再次广播到 `shape_max`；
   - 计算 `data_mul = data_exp * data_sum_tmp`；
   - 最终 `res = grad_output - data_mul`。
5. **最终输出**
   - 视需求 cast 为输出 dtype，得到最终 `grad_input`。

整体实现逻辑与上述公式完全一致，重点在于对广播、多轴归约和精度提升的处理。

##### 1.2.2.3 TBE 算子实现流程图

下图基于 TBE Python 源码整理了 `logsoftmax_grad` 的实现流程，用于后续与 Ascend C 内核进行对比：

```mermaid
flowchart TD
    A0["输入：input_dy, input_x, output_z, axis, kernel_name"] --> A1["获取 SHORT_SOC_VERSION 并判断 is_support"]
    A1 --> A2{"is_support 且<br/>is_white_shape(input_x.shape) ?"}
    A2 -- 是 --> A3["进入 static 上下文<br/>调用 dyn_impl.log_softmax_grad(...)"]
    A3 --> AEND["返回（动态算子路径）"]
    A2 -- 否 --> B0["规范化 axis（int→list 可选）<br/>读取 shape1=input_dy.shape, shape2=input_x.shape"]
    B0 --> B1["check_shape / check_dtype 检查<br/>axis_check 规范化 axis"]
    B1 --> B2{"shape1 与 shape2 是否完全一致？"}
    B2 -- 否 --> B3["raise_err_two_input_shape_invalid<br/>报错退出"]
    B3 --> BEND["结束"]
    B2 -- 是 --> B4["shape_refine / simplify_axis_shape<br/>得到精简后的 shape 与 axis"]
    B4 --> B5["根据 shape 构造 data1, data2<br/>调用 log_softmax_grad_compute"]

    %% 进入 compute 流程
    B5 --> C0["读取 dtype 与 shape1"]
    C0 --> C1{"dtype == float16 且<br/>vexp 支持 float32 ?"}
    C1 -- 是 --> C2["cast input_x / input_dy → float32<br/>has_improve_precision = True"]
    C1 -- 否 --> C3["保持原始 dtype<br/>has_improve_precision = False"]
    C2 --> C4
    C3 --> C4

    C4["data_exp = vexp(input_x)"] --> C5["data_sum = sum(input_dy, axis, keepdims=True)"]
    C5 --> C6["data_sum_broadcast = broadcast(data_sum, shape1)"]
    C6 --> C7["data_softmax = vmul(data_exp, data_sum_broadcast)"]
    C7 --> C8["result = vsub(input_dy, data_softmax)"]
    C8 --> C9{"has_improve_precision 为 True ?"}
    C9 -- 是 --> C10["cast(result → float16)"]
    C9 -- 否 --> C11["保持当前 dtype"]
    C10 --> CEND["返回 result 作为输出"]
    C11 --> CEND["返回 result 作为输出"]
```

> 后续 L0 版本不再支持输入广播与多轴归约，但在数值公式与单轴 `dim` 语义上与上述 TBE 实现保持一致。

## 二、需求分析

### 2.1 外部组件依赖

LogSoftmaxGrad L0 实现依赖如下外部组件和基础库：

- **CANN Runtime / ACL**
  - 依赖 ACL 运行时提供的 `aclTensor`、`aclrtStream`、workspace 分配及算子执行接口；
  - 依赖 CommonOpExecutor 相关基础设施统一管理 workspace 与中间 Tensor 生命周期。
- **acLNN 框架**
  - 通过 `aclnnLogSoftmaxBackwardGetWorkspaceSize` 与 `aclnnLogSoftmaxBackward` 接口对外暴露算子能力；
  - 承接上层框架（如 PyTorch）传入的 Tensor、`dim` 与 stream 等运行时信息。
- **编译与构建工具链**
  - Ascend C 编译器，用于将 `logsoftmax_grad` Ascend C 源码编译为 AICore 可执行 kernel；
  - CMake / 编译脚本，用于将 Host 侧 C++ 源码编译并链接到算子库中。

上述依赖组件均为 CANN 体系既有模块，本算子不再新增新的外部库依赖。

### 2.2 内部适配模块

围绕 LogSoftmaxGrad，L0 需要适配的内部模块主要包括：

- **Tensor 适配模块**
  - `l0op::Contiguous`：将输入 `gradOutput`、`output` 转换为连续内存布局，屏蔽外部 format 差异；
  - `l0op::Cast`：用于将 Ascend C 中间结果转换为用户期望的输出 dtype；
  - `l0op::ViewCopy`：用于在保持 View 语义的前提下，将计算结果拷贝到最终输出 Tensor。
- **算子封装模块**
  - `l0op::LogSoftmaxGrad`：封装 AICore kernel 的 Launch 参数与属性；
  - `ADD_TO_LAUNCHER_LIST_AICORE` 宏：用于将 LogSoftmaxGrad kernel 加入执行队列。
- **tiling 与调度模块**
  - `LogSoftmaxGradTilingData`：与 Ascend C 头文件保持一致，包含 `batchSize`（行数 N）、`lastDimSize`（每行长度 D）、`needCoreNum`（参与计算的 AICore 数量）、`tileSize`（D 方向单次处理的元素数）等字段；
  - 内核内部根据 `batchSize` 和 `needCoreNum` 动态计算每个核的 `rowStart/rowEnd`，不再在 tiling 结构中显式保存 `rowsPerCore` 或 `tilingKey`。

这些模块在 CANN 中已有通用实现，本算子只需按规范接入和调用。

为便于对照头文件，这里给出 acLNN 与 L0 公共接口的原型说明（与 `aclnn_logsoftmax_backward.h`、`logsoftmax_grad.h` 保持一致）：

```c
// level2: acLNN 接口
ACLNN_API aclnnStatus aclnnLogSoftmaxBackwardGetWorkspaceSize(const aclTensor* gradOutput,
                                                              const aclTensor* output,
                                                              int64_t dim,
                                                              aclTensor* out,
                                                              uint64_t* workspaceSize,
                                                              aclOpExecutor** executor);

ACLNN_API aclnnStatus aclnnLogSoftmaxBackward(void* workspace,
                                              uint64_t workspaceSize,
                                              aclOpExecutor* executor,
                                              aclrtStream stream);

```

```c++
// level0: L0 OP 封装接口
namespace l0op {
aclTensor* LogSoftmaxGrad(const aclTensor* gradOutput,
                          const aclTensor* output,
                          int64_t dim,
                          aclOpExecutor* executor);
} // namespace l0op

```

### 2.3 需求模块设计

#### 2.3.1 TBE / AscendC 算子原型

**TBE Python 端算子原型**（与当前 TBE 源码一致）：

```python
@register_operator_compute("log_softmax_grad", op_mode="static", support_fusion=True)
def log_softmax_grad_compute(input_dy, input_x, output_z, axis,
                             kernel_name="log_softmax_grad"):
    """TVM 计算图构建函数，核心实现 dy - exp(x) * sum(dy)。"""
    ...

@para_check.check_op_params(para_check.REQUIRED_INPUT, para_check.REQUIRED_INPUT,
                            para_check.REQUIRED_OUTPUT,
                            (para_check.OPTION_ATTR_INT, para_check.OPTION_ATTR_LIST_INT),
                            para_check.KERNEL_NAME)
def log_softmax_grad(input_dy, input_x, output_z, axis=-1,
                     kernel_name="log_softmax_grad"):
    """TBE 对外接口，负责 shape/dtype/axis 校验及 white_list 分支选择。"""
    ...
```

其中：`log_softmax_grad` 为图模式对外暴露的算子入口，完成参数检查、形状精简和白名单形状的动态路径选择；`log_softmax_grad_compute` 则在 TVM 中构建具体的计算图，通过 `vexp`、`sum`、`broadcast`、`vmul` 和 `vsub` 等算子完成梯度公式：`dy - exp(x) * sum(dy)`。

**Ascend C 内核原型** 与 TBE 接口解耦，通过 L0 OP 封装调用，其内核形式如下（简化后的逻辑形式）：

```c++
__aicore__ inline void logsoftmax_grad(
    GM_ADDR    grad_output_gm,
    GM_ADDR    output_gm,
    GM_ADDR    grad_input_gm,
    GM_ADDR    workspace_gm,
    GM_ADDR    tiling_data_gm)
{
    // 1. 从 tiling_data_gm 读取 LogSoftmaxGradTilingData（batchSize、lastDimSize、needCoreNum、tileSize）
    // 2. 根据输入 dtype 选择对应的模板实例 LogSoftmaxGradND<half/float/bfloat16_t>
    // 3. 完成两遍扫描：第一次计算每行 sum_dy，第二次计算最终 grad_input 并写回
}
```

内部通过模板类 `LogSoftmaxGradND<T>` 针对不同数据类型（`half/float/bfloat16_t`）分别实例化，`LogSoftmaxGradTilingData` 则描述逻辑上的 `[N, D]` 视图及每个核负责的行区间。

## 三、需求详细设计

### 3.1 需求总体设计


#### 3.1.1 host 侧设计

#### 3.1.2 核策略

核数策略由 tiling 模块统一规划，Host 侧不显式指定每个核的行数，而是：

- 在编译 / Tiling 阶段，根据张量规模等因素填充 `LogSoftmaxGradTilingData`（`batchSize`、`lastDimSize`、`needCoreNum`、`tileSize`）：
  - 将逻辑形状展开为 `[N, D]`，并分别写入 `batchSize = N`、`lastDimSize = D`；
  - 根据参与计算的 AICore 数量设置 `needCoreNum`；
  - 同时预估合适的 `tileSize`，保证单核在 UB 和 LocalMemory 约束下有足够的并行度。

Host 侧仅负责将 `tiling_data` 传递给 Ascend C 内核，AICore 在 `LogSoftmaxGradND<T>::Process` 中根据 `batchSize` 和 `needCoreNum` 动态计算每个核的 `rowStart/rowEnd`，实现负载均衡。

##### 3.1.2.1 数据分块和内存优化策略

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

##### 3.1.2.2 tilingKey 规划策略

当前版本的 Ascend C 头文件中不再显式保存 `tilingKey` 字段，而是通过模板参数 `T` 对不同数据类型进行静态实例化：

- 编译阶段分别生成 `LogSoftmaxGradND<half>`、`LogSoftmaxGradND<float>` 和 `LogSoftmaxGradND<bfloat16_t>` 三个内核实现；
- Host 侧在调用时根据 `gradOutput` 的 dtype 选择对应的模板实例，无需再在 `LogSoftmaxGradTilingData` 中传递 `tilingKey`；
- 如后续需要引入更复杂的 tiling 场景（例如不同的 tileSize/UB 布局组合），可以在保持现有接口不变的前提下，在 tiling 结构或编译期宏中扩展类似 `tilingKey` 的标识位。

这种设计兼顾了接口的简洁性和后续扩展空间，与当前头文件中的定义保持一致。

#### 3.1.3 kernel 侧设计

##### 3.1.3.1 kernel 侧实现描述

Ascend C 内核的核心目标是在逻辑二维视图 `[N, D]` 上实现如下公式：

grad_input[i,j]=grad_output[i,j]−exp⁡(output[i,j])⋅∑k=0D−1(grad_output[i,k])  \mathrm{grad\_input}[i,j] =  \mathrm{grad\_output}[i,j] -  \exp(\mathrm{output}[i,j]) \cdot  \sum\nolimits_{k=0}^{D-1}(\mathrm{grad\_output}[i,k])grad_input[i,j]=grad_output[i,j]−exp(output[i,j])⋅∑k=0D−1(grad_output[i,k])

其中 `i ∈ [0, N)` 表示行索引，`j ∈ [0, D)` 表示列索引。实现同样分为两遍扫描：

1. **第一遍：计算每行标量 sum_dy**

   - 对于每个 AICore：
     - 根据 `LogSoftmaxGradTilingData` 读取该核负责的行区间 `[rowStart, rowEnd)`；
     - 对于每一行，按 `tileSize` 从 GM 加载 `grad_output_tile` 至 UB；
     - 根据 dtype 选择是否将数据提升为 `float32`；
     - 逐元素对该 tile 向量归约累加到 `sum_dy`（FP32 标量）；
     - 处理完所有 tile 后，得到该行的 `sum_dy = \sum_k \mathrm{grad\_output}[i,k]`。

2. **第二遍：计算最终梯度 grad_input**

   - 对同一行区间再次遍历：

     - 从 GM 加载 `grad_output_tile` 与 `output_tile`；

     - 在 FP32 中计算 `exp_y_tile = exp(output_tile)`；

     - 逐元素计算

       dx_tile=grad_output_tile−exp_y_tile×sum_dy  dx\_tile = grad\_output\_tile - exp\_y\_tile \times sum\_dydx_tile=grad_output_tile−exp_y_tile×sum_dy

     - 若目标 dtype 为 FP16/BF16，则在写回前 cast 为目标类型；

     - 将 `dx_tile` 写回 GM 对应的 `grad_input` 位置。

3. **尾块处理**

   - 当 `D` 不是 `tileSize` 的整数倍时，通过向量掩码或标量路径处理最后一个不足一块的尾部；
   - 确保不会访问越界，同时保证每个元素都参与计算。

##### 3.1.3.2 AscendC 实现流程图

```mermaid
flowchart TD
    K0["读取 LogSoftmaxGradTilingData<br/>(batchSize,lastDimSize,needCoreNum,tileSize)"] --> K1["计算当前核负责的<br/>rowStart,rowEnd"]
    K1 --> K2{"遍历每一行 row∈[rowStart,rowEnd)"}
    K2 --> K3["初始化 sum_dy = 0 (FP32)"]
    K3 --> K4{"第一遍: col = 0..D-1<br/>步长 tileSize"}
    K4 --> K5["GM→UB 加载 grad_output_tile"]
    K5 --> K6["根据 dtype 做 cast<br/>(FP16/BF16→FP32)"]
    K6 --> K7["向量归约: sum_dy += sum(grad_output_tile)"]
    K7 --> K4
    K4 --> K8["完成第一遍归约<br/>得到该行 sum_dy"]
    K8 --> K9{"第二遍: col = 0..D-1<br/>步长 tileSize"}
    K9 --> K10["GM→UB 再次加载 grad_output_tile, output_tile"]
    K10 --> K11["计算 exp_y_tile = exp(output_tile) (FP32)"]
    K11 --> K12["逐元素计算<br/>dx_tile = grad_output_tile - exp_y_tile * sum_dy"]
    K12 --> K13["如需则 cast FP32→目的 dtype"]
    K13 --> K14["UB→GM 写回 dx_tile 到 grad_input"]
    K14 --> K9
    K9 --> K2
    K2 --> KEND["当前核处理完成，等待 Runtime 汇总"]

```

##### 3.1.3.3 AscendC 实现流程图与 TBE 流程图存在的差异点总结

与 1.2.2.3 中的 TBE 流程图相比，Ascend C 实现存在以下差异：

1. **广播能力**
   - TBE 支持 `output` 与 `grad_output` 之间的 shape 广播；
   - Ascend C 内核要求三路 Tensor shape 完全一致，不再支持广播逻辑；
   - 这样可以简化 kernel 实现，避免在 AICore 中处理复杂的广播索引。
2. **多轴归约**
   - TBE 允许 `axis` 为多轴列表；
   - Ascend C 内核仅支持单轴 `dim`，通过将 ND 视图展开为 `[N, D]`，所有归约沿 `D` 进行；
   - 多轴场景由上层框架拆分或改写。
3. **dtype 支持范围**
   - TBE 仅支持 FP16/FP32；
   - Ascend C 内核在此基础上新增 BF16 支持（限 Ascend 910B~910E），通过模板类 `LogSoftmaxGradND<T>` 对 `half/float/bfloat16_t` 分别实例化完成派发，而不再依赖 `tilingKey` 字段。
4. **数据布局处理**
   - TBE 内部处理多种 format 的 shape 转换与广播；
   - L0 实现则依赖 Host 侧的 `Contiguous` 将输入规整为连续 ND 布局，Ascend C 内核只需处理简单的 `[N, D]` 访问逻辑。

整体而言，Ascend C 实现以 **对齐数值公式** 为前提，适当收缩了 TBE 的广播与多轴能力，以换取更简单的内核逻辑和更好的性能。

### 3.2 支持硬件

LogSoftmaxGrad L0 算子当前主要面向 **Ascend 910B 系列** AI 处理器进行适配和优化，依赖 910B 上提供的 BF16 指令集以及 L0 运行时环境：

- Ascend 910B 系列（如 910B1 / 910B2 等）：支持 FP16 / FP32 / BF16 计算路径；
- 其他 SoC 平台如需支持本算子，需要在后续版本中补充适配与验证，再更新至支持列表。

硬件支持列表需与算子任务书保持一致，后续若有新增或下线平台，需要同步更新本设计文档。

### 3.3 算子约束限制

LogSoftmaxGrad L0 算子具有如下约束：

- 输入 `gradOutput`、`output` 与输出 `out` 的 shape 必须完全一致；
- 不支持广播与多轴归约，`dim` 为单轴，范围为 `[-rank, rank-1]`；
- Tensor 维度数不超过 8 维；
- 支持 dtype：FP16 / FP32 / BF16，其中 BF16 仅在 Ascend 910B~910E 等平台开启；
- 输入 Tensor 需满足 L0 框架的基本对齐与连续性要求，若不满足则通过 `Contiguous` 规整后再参与计算。

------

## 四、特性交叉分析

从系统整体角度看，LogSoftmaxGrad L0 算子主要与以下模块存在交叉影响：

- **前向 LogSoftmax 算子**
  - 需要确保前向 LogSoftmax 与 `aclnnLogSoftmaxBackward` 使用相同的 `dim` 语义和 dtype 支持范围；
  - 前向输出 `output` 将直接作为本算子输入之一，必须在数值和形状上与框架约定保持一致；
  - 在部分实现中，LogSoftmax 可能复用 Softmax 内部逻辑，因此需要整体验证“前向 LogSoftmax + 反向 LogSoftmaxGrad”链路的数值一致性。
- **训练链路与自动求导系统**
  - LogSoftmaxGrad 是分类网络和语言模型训练中不可或缺的一环，数值精度和稳定性直接影响训练收敛；
  - 在梯度检查（gradient check）和混合精度训练（AMP）场景中，需要确保本算子与其他梯度算子的行为一致。
- **性能与资源管理模块**
  - LogSoftmaxGrad 的性能会影响整体训练吞吐，该算子需要在 AICore 利用率和 LocalMemory 占用之间进行权衡；
  - workspace 和中间 Tensor 的使用需与其他算子共享 Executor 资源，避免因单算子占用过多导致整体性能下降。

综合来看，LogSoftmaxGrad 主要作用于 **训练阶段的后向传播链路**，不会改变前向推理结果，但会对训练速度和稳定性产生直接影响。

------

## 五、可测试分析

### 5.1 精度标准 / 性能标准

**精度标准**

- 与 CPU 参考实现（或高精度浮点实现）对齐：
  - FP32：最大绝对误差 `max_abs_err ≤ 1e-4`；
  - FP16 / BF16：最大绝对误差 `max_abs_err ≤ 1e-3`。
- 在与 TBE `logsoftmax_grad` 对比测试中，随机输入数据下的输出差异需满足上述阈值，确保 L0 实现 **精度不低于 TBE**。

**性能标准**

- 在典型训练场景下（如分类头、Transformer/语言模型中的 logits 归一化等），LogSoftmaxGrad L0 内核性能需满足：
  - all-core 场景下，单次调用耗时不高于 TBE 版本的 105%（误差范围内），即 **性能不低于 TBE**；
  - 对关键形状（如 `[batch, class] = [256, 1000]`、`[batch, seq_len, vocab] = [32, 128, 50257]` 等）进行重点测试。

测试指标包括：

- 单次算子调用耗时；
- 吞吐量（samples/s 或 tokens/s）；
- AICore 利用率和 GM 带宽利用率。

### 5.2 兼容性分析

为了确保兼容性，LogSoftmaxGrad L0 需要通过以下方面验证：

1. **框架兼容性**
   - 与 PyTorch 前端的 `LogSoftmax + NLLLoss` 等组合使用时，训练曲线与参考实现一致或差异可接受；
   - 与现有 acLNN 算子组合使用时，不引入额外的 shape、dtype 或 dim 约束冲突。
2. **平台兼容性**
   - 在 Ascend 910 与 910B~910E 等不同 SoC 上完成功能与性能回归，确认 BF16 分支仅在支持平台上启用；
   - 在不同固件版本和 CANN 版本下进行基础回归测试。
3. **混合精度与图模式兼容性**
   - 在 AMP / 混合精度训练场景下，确认 LogSoftmaxGrad 与其他精度转换算子协同工作，不产生溢出或数值异常；
   - 虽然本算子主要面向 L0 场景，但需要确认与图模式 pipeline 在同一工程中共存时不会引入编译与链接冲突。

通过以上兼容性分析与测试，确保 LogSoftmaxGrad L0 算子在不同框架、不同硬件平台和不同训练策略下均能稳定运行。
