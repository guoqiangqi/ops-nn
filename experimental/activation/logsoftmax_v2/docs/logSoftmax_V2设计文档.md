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

**与算子信息库保持一致**（以库侧为准，库侧更新时本节随之更新）：

- **数据类型（dtype）**
  - 支持：`float16`、`float32`（库中记为 `float`）、`bfloat16`。

- **数据格式（format）**
  - **仅支持：`ND`**（静/动态均为 `ND,ND,ND`）。

- **属性与 axis 能力**
  - `axes`：类型 `listInt`，**可选**，默认值 `-1`；允许负轴并在内部统一为正轴。

- **动态能力**
  - `dynamicShapeSupport: true`，`dynamicRankSupport: true`，`dynamicCompileStatic: true`。

##### 1.2.2.2 TBE 算子实现描述

TBE `logsoftmax_v2` 的实现以下述源码逻辑为准（变量名与源码一致）：

1. **计算 `vcmax_flag`**
   - `last_dim = len(input_x.shape) - 1`；遍历 `axes`，只要出现 `-1` 或 `last_dim`，置 `vcmax_flag = True`。

2. **`reduce_max` 的两条路径**
   - **高性能特殊分支**（仅当 *同时满足* `inp_dtype == "float32"`、`impl_mode == OpImplMode.HIGH_PERFORMANCE`、`vcmax_flag == True`）：
     1) `data_max_input = tbe.cast_to(input_x, "float16")`
     2) `data_max_output = tbe.reduce_max(data_max_input, axis=axes, keepdims=True)`
     3) `data_max = tbe.cast_to(data_max_output, "float32")`
   - **常规分支**（其它情况）：
     1) `data_max = tbe.reduce_max(input_x, axis=axes, keepdims=True)`

3. **中心化与广播**
   - `data_max_broadcast = tbe.broadcast(data_max, input_x.shape)`
   - `data_sub = tbe.vsub(input_x, data_max_broadcast)`

4. **精度提升（仅 FP16 且平台支持 `vexp(fp32)` 时）**
   - `has_improve_precision = False`
   - 若 `inp_dtype == "float16"` 且 `tbe_platform.api_check_support("te.lang.cce.vexp", "float32")`：
     1) `data_sub = tbe.cast_to(data_sub, "float32")`
     2) `has_improve_precision = True`

5. **指数 / 求和 / 取对数与输出**
   - `data_exp = tbe.vexp(data_sub)`
   - `data_sum = tbe.reduce_sum(data_exp, axis=axes, keepdims=True)`
   - `data_log = tbe.vlog(data_sum)`
   - `data_log_broadcast = tbe.broadcast(data_log, input_x.shape)`
   - `res = tbe.vsub(data_sub, data_log_broadcast)`

6. **按需回写为输入类型**
   - 若 `has_improve_precision`：`res = tbe.cast_to(res, "float16")`；否则保持当前 dtype。

##### 1.2.2.3 TBE 算子实现流程图

**严格按 TBE 源码绘制**（含 `check_op_impl_mode/shape&dtype 检查 → classify → compute 核心分支 → auto_schedule/build`）：

```mermaid
flowchart TD
  S0["输入: input_x(dict), output_y, axes(可 int/list/tuple), kernel_name, impl_mode"] --> S1["check_op_impl_mode(impl_mode, {HIGH_PERFORMANCE,HIGH_PRECISION})"]
  S1 --> S2["shape = input_x['shape']; dtype = lower(input_x['dtype'])"]
  S2 --> S3["para_check.check_shape(shape); para_check.check_dtype(dtype, {'float16','float32','bfloat16'})"]
  S3 --> AX0{"axes is None ?"}
  AX0 -- 是 --> AX1["list_axis = NormPattern.REDUCE_UNKNOWN_MODE; extra_params += NormPattern.REDUCE_SINGLE_TYPE(axes)"]
  AX0 -- 否 --> AX2{"axes 是 int ?"}
  AX2 -- 是 --> AX3["list_axis = [axes]"]
  AX2 -- 否 --> AX4["list_axis = list(axes)"]
  AX1 --> C0
  AX3 --> C0
  AX4 --> C0
  C0["ins = classify([input_x, list_axis], OpPatternMode.NORM, extra_params)"] --> L0{"遍历 (x, reduce_axis) ∈ ins"}

  L0 --> T0["with tbe.compute(): shape_var = shape_util.variable_shape([x],'norm')[0]; ph = tvm.placeholder(shape_var,dtype,'input_x')"]
  T0 --> CMP["output = log_softmax_v2_compute(ph, output_y, reduce_axis, kernel_name, impl_mode)"]
  CMP --> SCH["with tvm.target.cce(): sch = tbe.auto_schedule(output)"]
  SCH --> APP["收集 schedules & tensors"]
  APP --> L0

  L0 --> B0["tbe.build(schedules, {'name':kernel_name,'tensor_list':tensors})"]

  %% --- inner compute ---
  subgraph compute: log_softmax_v2_compute
    C1["inp_dtype = input_x.dtype; vcmax_flag=False; last_dim=len(input_x.shape)-1; 遍历 axes 若含(-1或last_dim)置 True"]
    C1 --> C2{"inp_dtype=='float32' 且 impl_mode==HIGH_PERFORMANCE 且 vcmax_flag ?"}
    C2 -- 是 --> HP0["data_max_input = cast(input_x,'float16')"]
    HP0 --> HP1["data_max_output = reduce_max(data_max_input, axis=axes, keepdims=True)"]
    HP1 --> HP2["data_max = cast(data_max_output,'float32')"]
    C2 -- 否 --> NRM0["data_max = reduce_max(input_x, axis=axes, keepdims=True)"]
    HP2 --> BR
    NRM0 --> BR
    BR["data_max_broadcast = broadcast(data_max, input_x.shape); data_sub = vsub(input_x, data_max_broadcast)"] --> ACC{"inp_dtype=='float16' 且 支持 vexp('float32') ?"}
    ACC -- 是 --> ACC1["data_sub = cast(data_sub,'float32'); has_improve_precision=True"]
    ACC -- 否 --> ACC0["has_improve_precision=False"]
    ACC1 --> E0
    ACC0 --> E0
    E0["data_exp = vexp(data_sub) → data_sum = reduce_sum(..., keepdims=True) → data_log = vlog(data_sum)"] --> OUT["res = vsub(data_sub, broadcast(data_log, shape))"]
    OUT --> CAST{"has_improve_precision ?"}
    CAST -- 是 --> CAST1["res = cast(res,'float16')"]
    CAST -- 否 --> OUT2["保持当前 dtype"]
  end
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

Ascend C 内核的核心目标是在逻辑二维视图 `[N, D]` 上实现如下公式：

y[i,j]=x[i,j]−log⁡∑k=0D−1ex[i,k]  y[i,j] =  x[i,j] - \log\sum\nolimits_{k=0}^{D-1} e^{x[i,k]}y[i,j]=x[i,j]−log∑k=0D−1ex[i,k]

其中 `i ∈ [0, N)` 表示行索引，`j ∈ [0, D)` 表示列索引。实现流程可分为两遍扫描：

1. **第一遍：计算每行 log_sum_exp**
   - 对于每个 AICore：
     - 根据 `LogSoftmaxV2TilingData` 读取该核负责的行区间 `[rowStart, rowEnd)`；
     - 对于每一行，按 `tileSize` 从 GM 加载 `x_tile` 至 UB；
     - 根据 dtype 选择是否将数据提升为 `float32`；
     - 在第一遍中，先沿行方向计算 `rowMax`，再使用 Log-Sum-Exp 技巧累加 `sumExp`：
       - `rowMax = max(rowMax, x_tile)`；
       - 对于每个元素，累加 `sumExp += exp(x - rowMax)`；
     - 一行处理完毕后，计算该行的 `log_sum_exp = rowMax + log(sumExp)`。
2. **第二遍：计算最终输出**
   - 对同一行区间再次遍历：
     - 从 GM 加载 `x_tile`；
     - 在 FP32 中计算 `y_tile = x_tile - log_sum_exp`；
     - 若目标 dtype 为 FP16/BF16，则在写回前 cast 为目标类型；
     - 将 `y_tile` 写回 GM 对应的 `output` 位置。
3. **尾块处理**
   - 当 `D` 不是 `tileSize` 的整数倍时，通过向量掩码或标量路径处理最后一个不足一块的尾部；
   - 确保不会访问越界，同时保证每个元素都参与计算。

##### 3.2.2.2 AscendC 实现流程图

```mermaid
flowchart TD
  H0["Host 侧：规范 dim 到 [0, rank-1]，并将 ND 视图展平为 [N,D]；准备 LogSoftmaxV2TilingData(N,D,needCoreNum,tileSize)"] --> K0["Kernel 读取 TilingData"]
  K0 --> K1["根据核号计算 rowStart,rowEnd"]
  K1 --> LOOP{"遍历行 row ∈ [rowStart,rowEnd)"}
  LOOP --> INIT["初始化 rowMax=-INF, sumExp=0 (fp32)"]
  INIT --> PASS1{"第一遍: col=0..D-1, step=tileSize"}
  PASS1 --> L1["GM→UB 读入 x_tile"]
  L1 --> C1["必要时 cast x_tile→fp32"]
  C1 --> U1["更新 rowMax；累加 sumExp=∑exp(x_tile - rowMax)"]
  U1 --> PASS1
  PASS1 --> LSE["log_sum_exp = rowMax + log(sumExp)"]
  LSE --> PASS2{"第二遍: col=0..D-1, step=tileSize"}
  PASS2 --> L2["GM→UB 读入 x_tile"]
  L2 --> C2["y_tile = x_tile - log_sum_exp (在 fp32)"]
  C2 --> C3["如需 cast 回目标 dtype (fp16/bf16/fp32) (fp16/bf16/fp32)"]
  C3 --> W1["UB→GM 写回 y_tile"]
  W1 --> PASS2
  PASS2 --> LOOP
  LOOP --> END["该核完成（不涉及 dyn_impl/白名单路径）"]
```

##### 3.2.2.3 AscendC 实现流程图与 TBE 流程图存在的差异点总结


**补充**：TBE 在 `inp_dtype==float32` 且 `impl_mode==HIGH_PERFORMANCE` 且归约维为最后一维时，采用 `cast(fp32→fp16) → reduce_max → cast(fp16→fp32)` 的特化路径；AscendC 不包含该路径，统一两遍扫描实现。

与 1.2.2.3 中的 TBE 流程图相比，Ascend C 实现存在以下差异：

1. **广播能力**
   - TBE 支持输入在不同 shape 之间的广播；
   - Ascend C 内核要求输入与输出 shape 完全一致，不再支持广播逻辑；
   - 这样可以简化 kernel 实现，避免在 AICore 中处理复杂的广播索引。
2. **多轴归约**
   - TBE 允许 `axis` 为多轴列表；
   - Ascend C 内核仅支持单轴 `dim`，通过将 ND 视图展开为 `[N, D]`，所有归约沿 `D` 进行；
   - 多轴场景由上层框架拆分或改写。
3. **dtype 支持范围**
   - TBE 仅支持 FP16/FP32；
   - Ascend C 内核在此基础上新增 BF16 支持（限 Ascend 910B~910E），通过模板类 `LogSoftmaxV2ND<T>` 对 `half/float/bfloat16_t` 分别实例化完成派发，而不再依赖 `tilingKey` 字段。
4. **数据布局处理**
   - TBE 内部处理多种 format 的 shape 转换与广播；
   - L0 实现则依赖 Host 侧的 `Contiguous` 将输入规整为连续 ND 布局，Ascend C 内核只需处理简单的 `[N, D]` 访问逻辑。

整体而言，Ascend C 实现在 **对齐数值公式** 的前提下，适当收缩了 TBE 的广播与多轴能力，以换取更简单的内核逻辑和更好的性能。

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

