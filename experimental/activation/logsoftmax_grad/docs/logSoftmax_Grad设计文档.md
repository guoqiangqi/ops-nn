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
  - 支持：`float16`、`float32`、`bfloat16`；
  - 在 `log_softmax_grad` 接口中，通过 `para_check.check_dtype(dtype, ("float16", "float32", "bfloat16"), param_name="x")` 进行统一校验；
  - 在 `log_softmax_grad_compute` 中，针对 `float16` 场景，如果 `tbe_platform.api_check_support("te.lang.cce.vexp", "float32")` 为真，会将 `input_x`、`input_dy` 提升为 `float32` 做指数、归约和乘加运算（`has_improve_precision = True`），计算完成后再 cast 回 `float16`，降低舍入误差；
  - 对于 `bfloat16`，按照图模式统一精度策略，由 classify / schedule 层进行内部 cast 处理，接口层面视为原生支持 dtype。

- **数据格式（format）**
  - 源码侧仅对 `input_dy` / `input_x` 的形状与 dtype 做检查和精简，没有对 `NC1HWC0`、`FRACTAL_NZ` 等物理格式的显式分支；
  - 结合前端调用约定，可认为 TBE 实现逻辑上按 **ND 连续布局** 进行处理，NCHW / NHWC 等格式均在进入 TBE 之前完成 layout 转换；
  - 因此，在本设计文档中统一将 TBE 版本的 `log_softmax_grad` 视为 **仅支持 ND 逻辑格式**。

- **形状与 axis 能力**
  - `input_dy["shape"]` 与 `input_x["shape"]` 必须完全一致，否则通过 `error_manager_vector.raise_err_two_input_shape_invalid` 直接报错，不支持输入之间的 shape 广播；
  - `axis` 支持单轴或多轴（`int` 或 `list[int]` / `tuple`），允许负轴写法；在进入计算前会经过：
    - `shape_util.axis_check` 做轴合法性检查与负轴归一化；
    - `shape_util.variable_shape` / `shape_util.simplify_axis_shape` 做维度折叠，精简出更适合计算的 shape / axis 组合；
  - 在 `log_softmax_grad_compute` 中，沿归约轴调用 `tbe.reduce_sum(input_dy, axis, True)` 得到保持归约维度为 1 的 `data_sum`，再广播到 `input_dy.shape`，从而完成梯度公式中 `∑_j grad_output_j` 的实现。

##### 1.2.2.2 TBE 算子实现描述

LogSoftmax 前向定义为（记 `x` 为输入，`y` 为输出）：

\[
  y_i = \log\left(\frac{e^{x_i}}{\sum_j e^{x_j}}\right)
      = x_i - \log \sum_j e^{x_j}
\]

其梯度公式可写为：

\[
  \mathrm{grad\_input}_i
  = \mathrm{grad\_output}_i

  - e^{y_i} \cdot \sum_j \mathrm{grad\_output}_j
    \]

其中 \( e^{y_i} \) 即 Softmax 输出 \( \mathrm{softmax}(x)_i \)。在张量形式下（沿给定 `axis` 做 LogSoftmax），核心数学公式为：

\[
  \mathrm{grad\_input} =
  \mathrm{grad\_output} -
  \exp(\mathrm{output}) \cdot
  \sum\nolimits_{\text{axis}}(\mathrm{grad\_output})
\]

当前 TBE 实现（`log_softmax_grad` + `log_softmax_grad_compute`）围绕上述公式，整体流程可以概括为：

1. **参数检查与归一化**
   - 通过 `para_check.check_shape` 与 `check_dtype` 校验 `input_x` 的 shape 和 dtype，仅接受 `float16` / `float32` / `bfloat16`；
   - 根据 `axis` 类型处理三类场景：`None`（归约未知模式，走 NormPattern.REDUCE_UNKNOWN_MODE）、`int` 单轴、`list/tuple` 多轴；
   - 经由 `shape_util.axis_check`、`shape_util.variable_shape` 与 `shape_util.simplify_axis_shape`，得到等价但更适合执行计划的 shape / axis 组合；
   - `input_dy` 与 `input_x` 在 classify 过程中被拆分为若干 `(dy, x, reduce_axis)` 子任务，每个子任务对应一套 shape / axis。

2. **精度提升与类型处理**
   - 在 `log_softmax_grad_compute` 中读取 `input_dy.dtype`：
     - 若为 `float16` 且 `tbe_platform.api_check_support("te.lang.cce.vexp", "float32")` 为真，则将 `input_x`、`input_dy` 提升为 `float32`，`has_improve_precision = True`；
     - 其他情况（`float32` / `bfloat16`）保持原始 dtype，`has_improve_precision = False`；
   - 这样在 FP16 场景下可减少指数和归约的舍入误差，同时不改变接口的外部 dtype 行为。

3. **梯度归约与指数计算**
   - 计算 `data_exp = tbe.vexp(input_x)`，得到逻辑上的 Softmax 输出；
   - 计算 `data_sum = tbe.reduce_sum(input_dy, axis, True)`，得到沿 `axis` 的梯度和，且保持归约维度长度为 1，便于后续广播；
   - 通过 `tbe.broadcast(data_sum, input_dy.shape)` 得到 `data_sum_broadcast`，其 shape 与 `input_dy` 完全一致。

4. **逐元素运算与结果写回**
   - 计算 `data_softmax = tbe.vmul(data_exp, data_sum_broadcast)`；
   - 计算 `result = tbe.vsub(input_dy, data_softmax)`，即公式中的 `grad_output - exp(x) * sum(grad_output)`；
   - 若前面启用了精度提升（`has_improve_precision == True`），则在返回前将 `result` cast 回 `float16`。

整体来看，TBE 实现严格遵循标注公式，不对 `input_dy` 和 `input_x` 做形状广播，要求两者在逻辑 ND 视图上的 shape 完全一致，仅在归约方向使用 `reduce_sum + broadcast` 实现梯度累加。

##### 1.2.2.3 TBE 算子实现流程图

下图基于 TBE Python 源码整理了 `logsoftmax_grad` 的实现流程，用于后续与 Ascend C 内核进行对比：

```mermaid
flowchart TD
    A0["输入：input_dy, input_x, output_z, axis, kernel_name"] --> A1["读取 input_x.shape / dtype"]
    A1 --> A2["check_shape(shape, param_name='x') / check_dtype(dtype, ['float16','float32','bfloat16'])"]
    A2 --> A3{"axis 是否为 None ？"}
    A3 -- 是 --> A4["设置 list_axis = NormPattern.REDUCE_UNKNOWN_MODE<br/>填充 extra_params（REDUCE_SINGLE_TYPE）"]
    A3 -- 否 --> A5{"axis 是否为 int ？"}
    A5 -- 是 --> A6["list_axis = [axis]"]
    A5 -- 否 --> A7["list_axis = list(axis)"]
    A4 --> B0
    A6 --> B0
    A7 --> B0

    B0["ins = classify([input_dy, input_x, list_axis], OpPatternMode.NORM, extra_params)"] --> B1{"遍历 (dy, x, reduce_axis) in ins"}
    B1 --> B2["使用 variable_shape 得到 dy/x 的动态 shape 变量"]
    B2 --> B3["构建 TVM placeholder: input_dy, input_x"]
    B3 --> B4["调用 log_softmax_grad_compute(input_dy, input_x, output_z, reduce_axis, kernel_name) 构建计算图"]
    B4 --> B5["追加到 tensors / schedules 列表"]

    B5 --> C0["基于 schedules / tensors 调用 tbe.build 完成内核构建与注册"]
```

##### 1.2.2.4 算子原型表

表 1-1 给出了 LogSoftmaxGrad 在算子信息库中的原型配置，用于约束属性、输入输出的数据类型和数据格式。

**表 1-1 LogSoftmaxGrad 算子原型**

- 属性（Attr）说明：

| 属性名 | 参数类型 | 数据类型 | 默认值 | 取值范围 | 说明                                                         |
| ------ | -------- | -------- | ------ | -------- | ------------------------------------------------------------ |
| axis   | 可选     | listInt  | -1     | all      | 归约维度，支持沿任意维度归约，支持负轴。`axis` 为 list 形式时可指定多维度。 |

- 输入 / 输出（Input / Output）说明：

| 名称 | 索引 | 参数类型 | 说明                          | 支持数据类型                       | 支持数据格式 | 形状约束                 |
| ---- | ---- | -------- | ----------------------------- | ---------------------------------- | ------------ | ------------------------ |
| x    | 0    | 必选     | LogSoftmax 前向输出或中间张量 | `float16` / `float32` / `bfloat16` | ND           | all（动态 / 静态均可）   |
| grad | 1    | 必选     | 关于 `x` 的梯度 `grad_output` | `float16` / `float32` / `bfloat16` | ND           | 与 `x` 形状一致          |
| y    | 0    | 必选     | 关于 LogSoftmax 输入的梯度    | `float16` / `float32` / `bfloat16` | ND           | 与 `x` / `grad` 形状一致 |

其中：

- `dtype` 取值来自算子信息库中 `input0/input1/output0` 的 `dtype` 字段：`"float16,float,bfloat16"`；
- `format` 由算子信息库中的 `format` 字段统一约束为逻辑 ND 布局；
- `shape="all"` / `unknownshape_format="ND,ND,ND"` 表明该算子同时支持静态形状和动态形状场景。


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
@register_operator_compute("LogSoftmaxGrad", op_mode="dynamic", support_fusion=False, support_bfp16=True)
def log_softmax_grad_compute(input_dy, input_x, output_z, axis,
                             kernel_name="log_softmax_grad"):
    """TVM 计算图构建函数，核心实现 dy - exp(x) * sum(dy)。"""
    ...

@register_operator("LogSoftmaxGrad")
@para_check.check_op_params(para_check.REQUIRED_INPUT, para_check.REQUIRED_INPUT,
                            para_check.REQUIRED_OUTPUT,
                            (para_check.OPTION_ATTR_INT, para_check.OPTION_ATTR_LIST_INT),
                            para_check.KERNEL_NAME)
def log_softmax_grad(input_dy, input_x, output_z, axis=-1,
                     kernel_name="log_softmax_grad"):
    """TBE 对外接口，负责 shape/dtype/axis 校验及 classify / schedule 流程。"""
    ...
```

其中：`log_softmax_grad` 为图模式对外暴露的算子入口，完成参数检查、axis 归一化和 `classify` 切分；`log_softmax_grad_compute` 则在 TVM 中构建具体的计算图，通过 `vexp`、`reduce_sum`、`broadcast`、`vmul` 和 `vsub` 等算子完成梯度公式：`dy - exp(x) * sum(dy)`。

**L0 acLNN 接口与 Ascend C 内核原型** 对应关系如下：

- acLNN 层接口：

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

- L0 OP 封装接口：

```c++
namespace l0op {
aclTensor* LogSoftmaxGrad(const aclTensor* grad_output,
                          const aclTensor* output,
                          int64_t dim,
                          aclOpExecutor* executor);
} // namespace l0op
```

- Ascend C 内核入口（与 `logsoftmax_grad.cpp`/`logsoftmax_grad.h` 对齐）：

```c++
extern "C" __global__ __aicore__
void logsoftmax_grad(GM_ADDR y, GM_ADDR gy, GM_ADDR gx,
                     GM_ADDR workspace,
                     GM_ADDR tiling);
```

其中 `tiling` 对应 `LogSoftmaxGradTilingData`，包含 `outerSize/axisSize/innerSize/totalElems/needCoreNum/tileSize` 等字段，用于指导 kernel 在 `[outerSize, axisSize, innerSize]` 逻辑视图上的切片与并行。

## 三、需求详细设计

### 3.1 需求总体设计


#### 3.1.1 host 侧设计

##### 3.1.1.1 核策略

核数策略由 tiling 模块统一规划，Host 侧不显式指定每个核的行数，而是：

- 在编译 / Tiling 阶段，根据张量规模等因素填充 `LogSoftmaxGradTilingData`（`batchSize`、`lastDimSize`、`needCoreNum`、`tileSize`）：
  - 将逻辑形状展开为 `[N, D]`，并分别写入 `batchSize = N`、`lastDimSize = D`；
  - 根据参与计算的 AICore 数量设置 `needCoreNum`；
  - 同时预估合适的 `tileSize`，保证单核在 UB 和 LocalMemory 约束下有足够的并行度。

Host 侧仅负责将 `tiling_data` 传递给 Ascend C 内核，AICore 在 `LogSoftmaxGradND<T>::Process` 中根据 `batchSize` 和 `needCoreNum` 动态计算每个核的 `rowStart/rowEnd`，实现负载均衡。

##### 3.1.1.2 数据分块和内存优化策略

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

##### 3.1.1.3 tilingKey 规划策略

在本算子实现中，tilingKey 主要用于 **区分数据类型**，以便在 AICore 侧选择合适的模板实例：

- 在 host 侧（`logsoftmax_grad_tiling.cpp`）中：
  - 读取输入 0 的 `DataType`，将其映射为
    - `TILING_KEY_FP16 = 1`（`ge::DT_FLOAT16`）、
    - `TILING_KEY_FP32 = 2`（`ge::DT_FLOAT`）、
    - `TILING_KEY_BF16 = 3`（`ge::DT_BF16`）；
  - 通过 `ctx_->SetTilingKey(tilingKey)` 将类型信息下发给 kernel；
  - 同时在 `PrepareBasic` 中计算 `outer_ / axisSize_ / inner_`，估算 `needCoreNum_` 与粗略的 `tileSize_` 并写入 `LogSoftmaxGradTilingData`。

- 在 Ascend C 内核侧（`logsoftmax_grad.cpp`）中：
  - 通过 `GET_TILING_DATA(td, tiling)` 反序列化 `LogSoftmaxGradTilingData`；
  - 在 `__CCE_AICORE__ == 220` 条件下，根据 `TILING_KEY_IS(1/2/3)` 分别实例化
    - `Kernel<half>`、`Kernel<float>`、`Kernel<bfloat16_t>`，完成 FP16 / FP32 / BF16 三种路径的派发；
  - 对于不支持 tilingKey 的旧平台，则退化为统一的 `Kernel<float>` 路径。

因此，tilingKey 在本算子中只承担 “dtype → 模板实例” 的选择作用，形状与并行度相关的信息全部由 `LogSoftmaxGradTilingData` 携带，不再额外编码在 tilingKey 中。


#### 3.1.2 kernel 侧设计

##### 3.1.2.1 kernel 侧实现描述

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

##### 3.1.2.2 AscendC 实现流程图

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

##### 3.1.2.3 AscendC 实现流程图与 TBE 流程图存在的差异点总结

与 1.2.2.3 中的 TBE 流程图相比，Ascend C 实现存在以下差异（和一致点）：

1. **输入形状约束**
   - TBE 与 Ascend C 实现均要求 `input_dy` 与 `input_x` 形状完全一致，不支持输入之间的 shape 广播，仅在归约轴上通过 `reduce_sum + broadcast` 构造 `∑_j grad_output_j`；
   - 两侧在逻辑上都工作在 ND 视图上，差异主要体现在是否支持多轴归约和内部调度方式。

2. **多轴归约能力**
   - TBE 允许 `axis` 为 `None`、单轴或多轴列表，通过 NormPattern 与 `simplify_axis_shape` 支持更一般的归约场景；
   - 当前 Ascend C 内核仅支持单轴 `dim`，通过将 ND 视图展开为 `[outerSize, axisSize, innerSize]`，所有归约沿 `axisSize` 维进行；多轴场景由上层在 TBE / acLNN 层拆分或改写。

3. **dtype 支持范围与派发方式**
   - TBE 在接口层接受 `float16` / `float32` / `bfloat16`，在 compute 内对 `float16` 通过 cast 到 `float32` 提升精度；
   - Ascend C 内核在此基础上新增 BF16 路径（限 Ascend 910B~910E），并通过 tilingKey 在 kernel 内部选择 `Kernel<half>` / `Kernel<float>` / `Kernel<bfloat16_t>` 实例。

4. **数据布局与访存优化**
   - TBE 由 TVM 调度负责访存与算子融合，开发者只需关心计算图本身；
   - L0 实现则显式管理 GM/UB 数据搬运、tile 大小和 ping/pong 缓冲，通过 `DataCopy` / `DataCopyStrided`、tile 对齐和双遍扫描（先 `PassReduceSum` 再 `PassGradOut`）进一步榨取带宽和 AICore 利用率。

整体而言，Ascend C 实现以 **对齐 TBE 数值公式** 为前提，在更强的 dtype 区分和显式访存控制下，对单轴归约场景做了针对性的性能优化。

### 3.2 支持硬件

从 acLNN 与 Ascend C 实现来看，LogSoftmaxGrad L0 算子可在支持 L0 的 Ascend AICore 平台上运行，不同 SoC 上的数据类型能力略有差异：

- **Ascend 910 / 910A 等早期平台**
  - 支持 FP16 / FP32 路径；
  - BF16 在 `CheckSocVersionIsSupportBf16` 中被显式禁止，若用户传入 BF16 Tensor，会返回参数非法错误。

- **Ascend 910B ~ 910E 系列**
  - 在 FP16 / FP32 的基础上新增 BF16 路径，acLNN 通过 `GetCurrentPlatformInfo().GetSocVersion()` 判断是否处于 `[ASCEND910B, ASCEND910E]` 区间，以决定是否放行 BF16；
  - Ascend C 内核通过 tilingKey 区分三种 dtype，并在 910B 对应的 `__CCE_AICORE__ == 220` 配置下选择具体模板实例。

当前版本的重点适配与性能调优工作集中在 **Ascend 910B 系列**，但在 FP16/FP32 模式下，算子同样可在其它支持 L0 的 Ascend 平台上运行。硬件支持列表需与算子任务书保持一致，后续若有新增或下线平台，需要同步更新本设计文档。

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
