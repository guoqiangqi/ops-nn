# 【社区任务】log_softmax_grad 算子设计文档

## 提交位置

- 仓库：`ops-nn`（示例，实际以本 PR 所在仓库为准）。
- TBE 源码：`/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe/impl/dynamic/log_softmax_grad.py`（参考 `logsoftmax_grad` 的 TBE Python 实现）。
- acLNN 接口：`ops-nn/experimental/activation/log_softmax_grad/op_host/op_api/aclnn_log_softmax_backward.cpp`。
- L0 OP：`ops-nn/experimental/activation/logsoftmax_grad/op_host/op_api/log_softmax_grad.cpp`。
- Ascend C 内核：`ops-nn/experimental/activation/logsoftmax_grad/op_kernel/log_softmax_grad.cpp` / `ops-nn/experimental/activation/logsoftmax_grad/op_kernel/log_softmax_grad.h`。

> 以上路径为示例性描述，用于说明本设计文档关联的源码位置，实际仓库结构请以 PR 中给出的目录为准。

## 一、需求背景

### 1.1 需求来源

log_softmax 反向算子在分类网络（`log_softmax + NLLLoss`）、注意力机制、语言模型等训练场景中被高频调用，对性能与数值稳定性都比较敏感。现网图模式中已存在 TBE 版本 `log_softmax_grad`，但在 L0 场景中，需要一套对齐 PyTorch 等主流框架行为的 acLNN 接口与 Ascend C 内核，实现端到端训练链路。

本次算子开发来自社区任务需求，目标是：

- 在 **不改变框架调用语义** 的前提下，实现 `aclnnLogSoftmaxBackward` 接口；
- 复用并对齐 **TBE `log_softmax_grad` 源码** 的数值实现，保证精度与行为一致；
- 提供 L0 端专用的 **LogSoftmaxGrad Ascend C 内核 + Host 封装**；
- 形成完整的设计文档，便于社区后续维护与性能优化。

### 1.2 背景介绍

#### 1.2.1 log_softmax_grad 算子实现优化

在训练场景下，log_softmax_grad 反向通常出现在：

- 多分类任务最后一层的概率归一化（如 `Linear → log_softmax_grad → NLLLoss`）；
- Transformer/语言模型中，对 logits 做对数归一化后计算序列损失；
- 其他需要对数概率分布的模块中（提升数值稳定性，避免直接对很小概率取 log）。

算子调用频率高且张量规模大，对 **算子性能、LocalMemory 利用率和数值稳定性** 都有较高要求。TBE 版本已经在图模式下经过长期验证，但其实现偏向 AI Core 图模式、支持广播和多轴归约，无法直接满足 L0 端 acLNN 的接口语义。因此，需要在继承 TBE 公式与思路的基础上，针对 L0 的运行时和内存模型重新设计 log_softmax_grad 的 Host 封装与 Ascend C 内核。

#### 1.2.2 LogSoftmaxGrad 算子现状分析

##### 1.2.2.1 TBE 算子支持的数据类型和数据格式

- - 结合当前 TBE 源码 `log_softmax_grad` 以及算子信息库配置，其数据类型和数据格式能力如下：
  
    - **数据类型（dtype）**
      - 算子信息库中 `input0` / `input1` / `output0` 的 `dtype` 字段均为 `"float16,float,bfloat16"`，即算子对外支持 `float16`、`float32`、`bfloat16` 三种数据类型；
      - 在 TBE 接口 `log_softmax_grad` 中，通过 `para_check.check_dtype(dtype, ("float16", "float32", "bfloat16"), param_name="x")` 对输入类型进行统一校验；
      - 在计算函数 `log_softmax_grad_compute` 中，若 `input_dy.dtype == "float16"` 且 `tbe_platform.api_check_support("te.lang.cce.vexp", "float32")` 为真，则将 `input_x`、`input_dy` 临时提升为 `float32` 参与 `vexp`、`reduce_sum` 等运算，计算完成后再将结果 cast 回 `float16`，以提升 FP16 场景下的数值稳定性；对于 `float32` 和 `bfloat16`，则直接在原始数据类型上完成计算，不再做额外类型转换。
  
    - **数据格式（format）**
      - 算子信息库中 `input0`、`input1`、`output0` 的 `format` 字段均配置为 `"ND,ND,ND"`，`unknownshape_format` 也统一为 `"ND,ND,ND"`，并开启了 `dynamicRankSupport` / `dynamicShapeSupport` 标志，表示该算子在静态形状和动态形状场景下均按 ND 逻辑格式处理；
      - TBE 源码侧仅依赖 `classify` 与 `shape_util.variable_shape` 处理形状与归约轴，并未对 `NC1HWC0`、`FRACTAL_NZ` 等物理格式做显式分支判断，因此可以认为算子实现逻辑上工作在 ND 连续布局的视图上，外部物理格式差异由框架和前置算子负责统一到 ND 视图后再进入本算子。
  
    - **形状与 axis 能力**
      - `input_dy["shape"]` 与 `input_x["shape"]` 必须完全一致，否则通过 `error_manager_vector.raise_err_two_input_shape_invalid` 直接报错，不支持输入之间的 shape 广播；
      - `axis` 支持单轴或多轴（`int` 或 `list[int]` / `tuple`），允许负轴写法；在进入计算前会经过：
        - `shape_util.axis_check` 做轴合法性检查与负轴归一化；
        - `shape_util.variable_shape` / `shape_util.simplify_axis_shape` 做维度折叠，精简出更适合计算的 shape / axis 组合；
      - 在 `log_softmax_grad_compute` 中，沿归约轴调用 `tbe.reduce_sum(input_dy, axis, True)` 得到保持归约维度为 1 的 `data_sum`，再广播到 `input_dy.shape`，从而完成梯度公式中 `∑_j grad_output_j` 的实现。
      - **如果 `axis` 不是最后一维（`axis != -1`）**，需要通过 `shape_util.axis_check(axis)` 确保 `axis` 的有效性，并通过 `shape_util.simplify_axis_shape(axis)` 进行归一化处理，确保 `axis` 对应的维度是合法的。

##### 1.2.2.2 TBE 算子实现描述

log_softmax_grad 前向定义为（记 `x` 为输入，`y` 为输出）：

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

下图基于 TBE Python 源码整理了 `log_softmax_grad` 的实现流程，用于后续与 Ascend C 内核进行对比：

```mermaid
flowchart TD
    L0["输入：input_dy, input_x, output_z, axis, kernel_name"] --> L1["shape = input_x['shape']<br/>dtype = input_x['dtype'].lower()"]
    L1 --> L2["check_shape(shape, 'x')<br/>check_dtype(dtype, ['float16','float32','bfloat16'])"]
    L2 --> L3["extra_params = dict()"]
    L3 --> L4{"axis is None ?"}
    L4 -- 是 --> L5["list_axis = NormPattern.REDUCE_UNKNOWN_MODE<br/>extra_params.update(REDUCE_SINGLE_TYPE)<br/>add_compile_info(...)"]
    L4 -- 否 --> L6{"axis 是否为 int ?"}
    L6 -- 否 --> L7["list_axis = list(axis)"]
    L6 -- 是 --> L8["list_axis = [axis]"]
    L5 --> L9["schedules = []<br/>tensors = []"]
    L7 --> L9
    L8 --> L9
    L9 --> L10["ins = classify([input_dy, input_x, list_axis],<br/>OpPatternMode.NORM, extra_params)"]
    L10 --> L11{"遍历 (dy, x, reduce_axis) in ins"}
    L11 --> L12["with tbe.compute():<br/>dy_shape_var_new, x_shape_var_new = variable_shape([dy, x])<br/>input_dy = placeholder(dy_shape_var_new)<br/>input_x = placeholder(x_shape_var_new)<br/>output = log_softmax_grad_compute(input_dy, input_x, output_z, reduce_axis, kernel_name)<br/>tensors.append([input_dy, input_x, output])"]
    L12 --> L13["with tvm.target.cce():<br/>sch = auto_schedule(output)<br/>schedules.append(sch)"]
    L13 --> L11
    L11 --> L14["循环结束"]
    L14 --> L15["config = {'name': kernel_name,<br/>'tensor_list': tensors}"]
    L15 --> L16["tbe.build(schedules, config)"]
```

下图给出 `log_softmax_grad_compute` 的数值计算流程：

```mermaid
flowchart TD
    C0["输入：input_dy, input_x, axis"] --> C1["dtype = input_dy.dtype<br/>has_improve_precision = False"]
    C1 --> C2{"dtype == 'float16'<br/>且 vexp 支持 float32 ?"}
    C2 -- 是 --> C3["input_x = cast_to(input_x, 'float32')<br/>input_dy = cast_to(input_dy, 'float32')<br/>has_improve_precision = True"]
    C2 -- 否 --> C4["保持原始 dtype，不做提升"]
    C3 --> C5
    C4 --> C5
    C5["data_exp = vexp(input_x)"] --> C6["data_sum = reduce_sum(input_dy, axis, True)"]
    C6 --> C7["data_sum_broadcast = broadcast(data_sum, input_dy.shape)"]
    C7 --> C8["data_softmax = vmul(data_exp, data_sum_broadcast)"]
    C8 --> C9["result = vsub(input_dy, data_softmax)"]
    C9 --> C10{"has_improve_precision 为 True ?"}
    C10 -- 是 --> C11["result = cast_to(result, 'float16')"]
    C10 -- 否 --> C12["保持当前 dtype"]
    C11 --> CEND["返回 result"]
    C12 --> CEND["返回 result"]
```

> 后续 L0 版本不再支持输入广播与多轴归约，但在数值公式与单轴 `dim` 语义上与上述 TBE 实现保持一致。


##### 1.2.2.4 算子原型表

本小节给出 log_softmax_grad在算子信息库中的原型配置，用于约束属性、输入输出的数据类型和数据格式。

**表 1-1 log_softmax_grad 算子原型**

- 属性（Attr）说明：

| 属性名 | 参数类型 | 数据类型 | 默认值 | 取值范围 | 说明                                                         |
| ------ | -------- | -------- | ------ | -------- | ------------------------------------------------------------ |
| axis   | 可选     | listInt  | -1     | all      | 归约维度，支持沿任意维度归约，支持负轴。`axis` 为 list 形式时可指定多维度。 |

- 输入 / 输出（Input / Output）说明：

| 名称 | 索引 | 参数类型 | 说明                                | 支持数据类型                 | 支持数据格式 | 形状约束               |
| ---- | ---- | -------- | ----------------------------------- | ---------------------------- | ------------ | ---------------------- |
| x    | 0    | 必选     | log_softmax_grad 前向输出或中间张量 | float16 / float32 / bfloat16 | ND           | all（动态 / 静态均可） |
| grad | 1    | 必选     | 关于 `x` 的梯度 grad_output         | float16 / float32 / bfloat16 | ND           | 与 `x` 形状一致        |
| y    | 0    | 必选     | 关于 log_softmax_grad 输入的梯度    | float16 / float32 / bfloat16 | ND           | 与 `x` / `grad` 一致   |

说明：

- 上表中的 `dtype` 取值来自算子信息库中 `input0` / `input1` / `output0` 的 `dtype` 字段 `"float16,float,bfloat16"`；
- `format` 由算子信息库中的 `format` / `unknownshape_format` 字段统一约束为逻辑 ND 布局 `"ND,ND,ND"`，同时支持静态形状与动态形状场景。

## 二、需求分析

### 2.1 外部组件依赖

log_softmax_grad L0 实现依赖如下外部组件和基础库：

- **CANN Runtime / ACL**
  - 依赖 ACL 运行时提供的 `aclTensor`、`aclrtStream`、workspace 分配及算子执行接口；
  - 依赖 CommonOpExecutor 相关基础设施统一管理 workspace 与中间 Tensor 生命周期。
- **acLNN 框架**
  - 通过 `aclnnLogSoftmaxBackwardGetWorkspaceSize` 与 `aclnnLogSoftmaxBackward` 接口对外暴露算子能力；
  - 承接上层框架（如 PyTorch）传入的 Tensor、`dim` 与 stream 等运行时信息。
- **编译与构建工具链**
  - Ascend C 编译器，用于将 `log_softmax_grad` Ascend C 源码编译为 AICore 可执行 kernel；
  - CMake / 编译脚本，用于将 Host 侧 C++ 源码编译并链接到算子库中。

上述依赖组件均为 CANN 体系既有模块，本算子不再新增新的外部库依赖。

### 2.2 内部适配模块

围绕 log_softmax_grad，L0 需要适配的内部模块主要包括：

- **Tensor 适配模块**
  - `l0op::Contiguous`：将输入 `gradOutput`、`output` 转换为连续内存布局，屏蔽外部 format 差异；
  - `l0op::Cast`：用于将 Ascend C 中间结果转换为用户期望的输出 dtype；
  - `l0op::ViewCopy`：用于在保持 View 语义的前提下，将计算结果拷贝到最终输出 Tensor。
- **算子封装模块**
  - `l0op::log_softmax_grad`：封装 AICore kernel 的 Launch 参数与属性；
  - `ADD_TO_LAUNCHER_LIST_AICORE` 宏：用于将 log_softmax_gradkernel 加入执行队列。
- **tiling 与调度模块**
  - `log_softmax_gradTilingData`：与 Ascend C 头文件保持一致，包含 `batchSize`（行数 N）、`lastDimSize`（每行长度 D）、`needCoreNum`（参与计算的 AICore 数量）、`tileSize`（D 方向单次处理的元素数）等字段；
  - 内核内部根据 `batchSize` 和 `needCoreNum` 动态计算每个核的 `rowStart/rowEnd`，不再在 tiling 结构中显式保存 `rowsPerCore` 或 `tilingKey`。

这些模块在 CANN 中已有通用实现，本算子只需按规范接入和调用。

为便于对照头文件，这里给出 acLNN 与 L0 公共接口的原型说明（与 `aclnn_log_softmax_backward.h`、`log_softmax_grad.h` 保持一致）：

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
aclTensor* log_softmax_grad(const aclTensor* gradOutput,
                          const aclTensor* output,
                          int64_t dim,
                          aclOpExecutor* executor);
} // namespace l0op

```

### 2.3 需求模块设计

#### 2.3.1 AscendC 算子原型

Ascend C 内核的原型如下（简化后的逻辑形式）：

```c++
__aicore__ inline void log_softmax_grad(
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

内部通过模板类 `log_softmax_grad<T>` 针对不同数据类型（`half/float/bfloat16_t`）分别实例化，`LogSoftmaxGradTilingData` 则描述逻辑上的 `[N, D]` 视图及每个核负责的行区间。

#### 2.3.2 AscendC 算子相关约束

Ascend C 内核在设计上有以下关键约束：

- **维度约束**
  - 通过 `OP_CHECK_MAX_DIM` 将 Tensor 维度数限制在不超过 8 维；
  
  - 逻辑上将 ND Tensor 折叠为 **三段式视图** `outer × axis × inner`：其中
  
    - `axis = dim` 对应长度为 **`axisSize`**；
  
    - `outer` 为 `dim` 之前各维度的乘积 **`outerSize`**；
  
    - `inner` 为 `dim` 之后各维度的乘积 **`innerSize`**；
       在内核调度中进一步使用二维切片视图 **`[S, D]`**，其中 **`S = outerSize × innerSize`**（每个切片是一行），**`D = axisSize`**（沿归约轴的长度）。这些量在 tiling 数据结构中以 `outerSize/axisSize/innerSize/totalElems` 明确给出，`totalSlices = outerSize × innerSize` 用于分配 AICore 负载。
  
      > 说明：`outer/axis/inner` 的计算由 tiling 侧根据 `shape` 和 `axis` 得出；`axis` 先经负轴归一化再使用。
  
- **形状约束**
  - 要求 `gradOutput`、`output` 与 `out` 三者的 shape 完全一致，不再支持 TBE 中的广播场景；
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

log_softmax_grad 在 L0 端主要通过 acLNN 框架使能，整体调用关系如下：

- 上层框架（如 PyTorch 前端）调用 `aclnnLogSoftmaxBackward`；
- acLNN 接口内部构建 `aclOpExecutor`，完成参数检查、Contiguous 处理与中间 Tensor 分配；
- 通过 `l0op::log_softmax_grad` 将算子封装为 AICore kernel 任务，并加入执行队列；
- 由 Runtime 在指定 `aclrtStream` 上调度执行。

当前主要使能方式为 **ACLNN + L0 + Ascend C** 链路，不再依赖图模式下的 TBE 调度。

### 3.2 需求总体设计

log_softmax_grad L0 实现整体采用“三层结构”：

1. acLNN 接口层：负责 API 对接与通用参数检查；
2. L0 OP 封装层：负责构造 AICore kernel 调用、Contiguous/Cast/ViewCopy 等辅助算子调用；
3. Ascend C 内核层：负责具体的逐元素运算与归约，实现核心数学公式。

#### 3.2.1 host 侧设计

##### 3.2.1.1 核策略

核数策略由 tiling 模块统一规划，Host 侧不显式指定每个核的行数，而是：

- 在编译 / Tiling 阶段，根据张量规模等因素填充 `LogSoftmaxGradTilingData`（`batchSize`、`lastDimSize`、`needCoreNum`、`tileSize`）：
  - Host/Tiling 不使用 `batchSize/lastDimSize` 字段。Tiling 侧根据 `shape` 与 `axis` 计算并**写入**：
    - `outerSize`（`dim` 之前维度乘积）、`axisSize`（沿 `dim` 的长度）、`innerSize`（`dim` 之后维度乘积）、`totalElems = outerSize × axisSize × innerSize`；
    - `needCoreNum`（不超过物理核数且不超过 `totalSlices = outerSize × innerSize`）；
    - `tileSize`（依据 `axisSize/innerSize/UB` 能力由 `ChooseTileSize` 估计，`innerSize>1` 时更保守）。
       AICore 在运行时依据 `needCoreNum` 将 **`totalSlices = outerSize × innerSize`** 平均划分到各核处理（每个切片对应一行 `D = axisSize` 的计算）。
  - 根据参与计算的 AICore 数量设置 `needCoreNum`；
  - 同时预估合适的 `tileSize`，保证单核在 UB 和 LocalMemory 约束下有足够的并行度。

Host 侧仅负责将 `tiling_data` 传递给 Ascend C 内核，AICore 在 `log_softmax_grad ND<T>::Process` 中根据 `batchSize` 和 `needCoreNum` 动态计算每个核的 `rowStart/rowEnd`，实现负载均衡。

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

Ascend C **通过 tilingKey 的 `schMode`** 选择 FP16/FP32/BF16 的模板实例（`LOGSOFTMAX_GRAD_TPL_SCH_MODE_FP16/FP32/BF16`），Kernel 入口处用 `TILING_KEY_IS(...)` 分派到对应 `log_softmax_grad<T>` 实现。

- 编译阶段分别生成 `log_softmax_gradND<half>`、`log_softmax_gradND<float>` 和 `log_softmax_gradND<bfloat16_t>` 三个内核实现；
- Host 侧在调用时根据 `gradOutput` 的 dtype 选择对应的模板实例，无需再在 `LogSoftmaxGradTilingData` 中传递 `tilingKey`；
- 如后续需要引入更复杂的 tiling 场景（例如不同的 tileSize/UB 布局组合），可以在保持现有接口不变的前提下，在 tiling 结构或编译期宏中扩展类似 `tilingKey` 的标识位。

这种设计兼顾了接口的简洁性和后续扩展空间，与当前头文件中的定义保持一致。

#### 3.2.2 kernel 侧设计

##### 3.2.2.1 kernel 侧实现描述

Ascend C 内核的核心目标是在 **二维切片 × 轴长** 的视图上计算：将 ND 形状按 `outer × axis × inner` 折叠，形成切片数 **`S = outerSize × innerSize`**，每个切片长度 **`D = axisSize`**。内核对每个切片执行**两遍扫描**实现

grad_input[j]=grad_output[j]−exp⁡(output[j])⋅∑k=0D−1grad_output[k]\mathrm{grad\_input}[j] = \mathrm{grad\_output}[j] - \exp(\mathrm{output}[j]) \cdot \sum\nolimits_{k=0}^{D-1}\mathrm{grad\_output}[k]grad_input[j]=grad_output[j]−exp(output[j])⋅∑k=0D−1grad_output[k]

第一遍在 FP32 中归约整行 `sum_dy`，第二遍用 `exp(output)` 与 `sum_dy` 逐元素计算并写回，必要时再 cast 至目标 dtype。切片在核内通过 `outerSize/innerSize` 计算 `sliceBeg/sliceEnd`，并根据是否**最后一维**决定连续/跨步拷贝路径（`contiguous_ = (innerSize == 1)`）。

1. **第一遍：计算每行标量 sum_dy**

   - 对于每个 AICore：
     - 根据 `log_softmax_gradTilingData` 读取该核负责的行区间 `[rowStart, rowEnd)`；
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

##### 3.2.2.2 AscendC 实现流程图

```mermaid
flowchart TD
    K0["读取 TilingData(outerSize, axisSize, innerSize, needCoreNum, tileSize)"] --> K1["根据 blockIdx 计算切片区间 sliceBeg/sliceEnd<br/>其中 totalSlices = outerSize × innerSize"]
    K1 --> K2{"遍历切片 s ∈ [sliceBeg, sliceEnd)"}
    K2 --> K2a["outerIdx = s / innerSize<br/>innerIdx = s % innerSize"]
    K2a --> K3["计算该切片在 GM 的起始 base 与 innerStride<br/>(innerStride = innerSize，contiguous = (innerSize==1))"]

    %% Pass 1: reduce_sum(dy) in FP32 with (contiguous vs strided) path
    K3 --> P1S["第一遍：归约整行 sum_dy (长度 D=axisSize)"]
    P1S --> P1L{"left > 0 ?"}
    P1L -->|是| P1T["cnt = min(tileSize, left)；预取下一 tile（如有）"]
    P1T --> P1C{"contiguous ?"}
    P1C -->|是| P1B0["DataCopy(gy_tile, gyGm[base + k*innerStride], cnt)"]
    P1C -->|否| P1B1["DataCopyStrided(gy_tile, gyGm, base + k*innerStride, innerStride, cnt)"]
    P1B0 --> P1Cast["Cast gy_tile → FP32"] --> P1Acc["sum_dy += sum(gy_tile)"]
    P1B1 --> P1Cast
    P1Acc --> P1Upd["k += cnt；left -= cnt；若存在下一 tile：ping↔pong 切换"] --> P1L
    P1L -->|否| P1E["完成该行 sum_dy (FP32 标量)"]

    %% Pass 2: compute grad_input using sum_dy
    P1E --> P2S["第二遍：逐元素计算 dx = gy - exp(y) * sum_dy"]
    P2S --> P2L{"left > 0 ?"}
    P2L -->|是| P2T["cnt = min(tileSize, left)；预取下一 tile（如有）"]
    P2T --> P2C{"contiguous ?"}
    P2C -->|是| P2B0["DataCopy(gy_tile, gyGm[...], cnt)；DataCopy(y_tile, yGm[...], cnt)"]
    P2C -->|否| P2B1["DataCopyStrided(gy_tile, ... stride=innerStride)；同理 y_tile"]
    P2B0 --> P2Cast["Cast gy/y → FP32"] --> P2Ops["exp(y_tile)；mul(sum_dy)；sub(gy - ...)"]
    P2B1 --> P2Cast
    P2Ops --> P2W["必要时 cast → 目标 dtype 并 DataCopy 写回 gx"]
    P2W --> P2Upd["k += cnt；left -= cnt；若存在下一 tile：ping↔pong 切换"] --> P2L
    P2L -->|否| K2

    K2 --> KEND["该核完成，等待调度汇总"]

```

##### 3.2.2.3 AscendC 实现流程图与 TBE 流程图存在的差异点总结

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
   - Ascend C 内核在此基础上新增 BF16 支持（限 Ascend 910B~910E），通过模板类 `log_softmax_gradND<T>` 对 `half/float/bfloat16_t` 分别实例化完成派发，而不再依赖 `tilingKey` 字段。
4. **数据布局处理**
   - TBE 内部处理多种 format 的 shape 转换与广播；
   - L0 实现则依赖 Host 侧的 `Contiguous` 将输入规整为连续 ND 布局，Ascend C 内核只需处理简单的 `[N, D]` 访问逻辑。

整体而言，Ascend C 实现以 **对齐数值公式** 为前提，适当收缩了 TBE 的广播与多轴能力，以换取更简单的内核逻辑和更好的性能。

### 3.3 支持硬件

log_softmax_grad L0 算子计划支持如下 Ascend 硬件平台（以算子任务书为准）：

- Ascend 910 系列（910、910A 等）：支持 FP16 / FP32 计算路径；
- Ascend 910B~910E 系列：在 FP16 / FP32 的基础上新增 BF16 计算路径；
- 其他支持 L0 + Ascend C 的 SoC 平台，可在后续验证通过后补充到支持列表中。

硬件支持列表需与算子任务书保持一致，后续若有新增或下线平台，需要同步更新本设计文档。

### 3.4 算子约束限制

log_softmax_grad L0 算子具有如下约束：

- 输入 `gradOutput`、`output` 与输出 `out` 的 shape 必须完全一致；
- 不支持广播与多轴归约，`dim` 为单轴，范围为 `[-rank, rank-1]`；
- Tensor 维度数不超过 8 维；
- 支持 dtype：FP16 / FP32 / BF16，其中 BF16 仅在 Ascend 910B~910E 等平台开启；
- 输入 Tensor 需满足 L0 框架的基本对齐与连续性要求，若不满足则通过 `Contiguous` 规整后再参与计算。

------

## 四、特性交叉分析

从系统整体角度看，log_softmax_grad L0 算子主要与以下模块存在交叉影响：

- **前向 LogSoftmax 算子**
  - 需要确保前向 LogSoftmax 与 `aclnnLogSoftmaxBackward` 使用相同的 `dim` 语义和 dtype 支持范围；
  - 前向输出 `output` 将直接作为本算子输入之一，必须在数值和形状上与框架约定保持一致；
  - 在部分实现中，LogSoftmax 可能复用 Softmax 内部逻辑，因此需要整体验证“前向 LogSoftmax + 反向 log_softmax_grad”链路的数值一致性。
- **训练链路与自动求导系统**
  - log_softmax_grad是分类网络和语言模型训练中不可或缺的一环，数值精度和稳定性直接影响训练收敛；
  - 在梯度检查（gradient check）和混合精度训练（AMP）场景中，需要确保本算子与其他梯度算子的行为一致。
- **性能与资源管理模块**
  - log_softmax_grad 的性能会影响整体训练吞吐，该算子需要在 AICore 利用率和 LocalMemory 占用之间进行权衡；
  - workspace 和中间 Tensor 的使用需与其他算子共享 Executor 资源，避免因单算子占用过多导致整体性能下降。

综合来看，log_softmax_grad主要作用于 **训练阶段的后向传播链路**，不会改变前向推理结果，但会对训练速度和稳定性产生直接影响。

------

## 五、可测试分析

### 5.1 精度标准 / 性能标准

**精度标准**

- 与 CPU 参考实现（或高精度浮点实现）对齐：
  - FP32：最大绝对误差 `max_abs_err ≤ 1e-4`；
  - FP16 / BF16：最大绝对误差 `max_abs_err ≤ 1e-3`。
- 在与 TBE `log_softmax_grad` 对比测试中，随机输入数据下的输出差异需满足上述阈值，确保 L0 实现 **精度不低于 TBE**。

**性能标准**

- 在典型训练场景下（如分类头、Transformer/语言模型中的 logits 归一化等），log_softmax_grad L0 内核性能需满足：
  - all-core 场景下，单次调用耗时不高于 TBE 版本的 105%（误差范围内），即 **性能不低于 TBE**；
  - 对关键形状（如 `[batch, class] = [256, 1000]`、`[batch, seq_len, vocab] = [32, 128, 50257]` 等）进行重点测试。

测试指标包括：

- 单次算子调用耗时；
- 吞吐量（samples/s 或 tokens/s）；
- AICore 利用率和 GM 带宽利用率。

### 5.2 兼容性分析

为了确保兼容性，log_softmax_grad L0 需要通过以下方面验证：

1. **框架兼容性**
   - 与 PyTorch 前端的 `LogSoftmax + NLLLoss` 等组合使用时，训练曲线与参考实现一致或差异可接受；
   - 与现有 acLNN 算子组合使用时，不引入额外的 shape、dtype 或 dim 约束冲突。
2. **平台兼容性**
   - 在 Ascend 910 与 910B~910E 等不同 SoC 上完成功能与性能回归，确认 BF16 分支仅在支持平台上启用；
   - 在不同固件版本和 CANN 版本下进行基础回归测试。
3. **混合精度与图模式兼容性**
   - 在 AMP / 混合精度训练场景下，确认 log_softmax_grad与其他精度转换算子协同工作，不产生溢出或数值异常；
   - 虽然本算子主要面向 L0 场景，但需要确认与图模式 pipeline 在同一工程中共存时不会引入编译与链接冲突。

通过以上兼容性分析与测试，确保 log_softmax_grad L0 算子在不同框架、不同硬件平台和不同训练策略下均能稳定运行。
