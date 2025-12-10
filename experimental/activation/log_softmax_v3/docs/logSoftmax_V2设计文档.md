# 【社区任务】LogSoftmaxV3 算子设计文档

## 提交位置

- 仓库：`ops-nn`（示例，实际以本 PR 所在仓库为准）。
- TBE 源码：`/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe/impl/dynamic/logsoftmax_v2.py`（参考 `logsoftmax_v2` 的 TBE Python 实现）。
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

- 在 **不改变框架调用语义** 的前提下，实现 `aclnnLogSoftmaxV3` 接口；
- 复用并对齐 **TBE `logsoftmax_v2` 源码** 的数值实现，保证精度与行为一致；
- 提供 L0 端专用的 **LogSoftmaxV3 Ascend C 内核 + Host 封装**；
- 形成完整的设计文档，便于社区后续维护与性能优化。

### 1.2 背景介绍

#### 1.2.1 LogSoftmaxV3 算子实现优化

在深度学习中，Softmax 的对数形式 `log_softmax` 具有以下优势：

- 将概率空间中的乘法转化为对数空间中的加法，数值更稳定；
- 在 `log_softmax + NLLLoss` 组合中，避免重复计算 `log(sum(exp(x)))`，可降低整体计算量；
- 在极大似然训练中更易于梯度推导和实现。

在实际实现中，LogSoftmaxV3 通常采用 **Log-Sum-Exp 稳定技巧**：

\[
\mathrm{logsoftmax}(x_i) = x_i - \log\sum_j e^{x_j}
= x_i - \left(m + \log\sum_j e^{x_j - m}\right),
\]
其中 \(m = \max_j x_j\) 用于避免指数溢出。

算子调用频率高且张量规模大，对 **算子性能、LocalMemory 利用率和数值稳定性** 都有较高要求。TBE 版本已经在图模式下经过长期验证，但其实现偏向 AI Core 图模式、支持广播和多轴归约，无法直接满足 L0 端 acLNN 的接口语义。因此，需要在继承 TBE 公式与思路的基础上，针对 L0 的运行时和内存模型重新设计 LogSoftmaxV3 的 Host 封装与 Ascend C 内核。

#### 1.2.2 LogSoftmaxV3 算子现状分析

##### 1.2.2.1 TBE 算子支持的数据类型和数据格式

**与算子信息库保持一致**：

- **数据类型（dtype）**：`float16`、`float32`、`bfloat16`。
- **数据格式（format）**：仅 `ND`（静/动态均为 `ND,ND,ND`）。
- **属性**：`axes` 为 `listInt`，可选，默认 `-1`，支持负轴；内部统一到非负轴。

##### 1.2.2.2 TBE 算子实现描述

TBE `logsoftmax_v2` 的实现以源码为准：

1. **`vcmax_flag` 判定**：`last_dim = len(input_x.shape) - 1`，若 `axes` 中包含 `-1` 或 `last_dim`，置 `vcmax_flag=True`。

2. **`reduce_max` 两路径**：
   - 高性能特化（需同时满足 `inp_dtype=="float32"`、`impl_mode==HIGH_PERFORMANCE`、`vcmax_flag`）：
     `cast(input_x,"float16") → reduce_max(keepdims=True) → cast(...,"float32")`。
   - 常规路径：`reduce_max(input_x, axis=axes, keepdims=True)`。

3. **中心化与广播**：`broadcast(data_max, shape) → vsub` 得 `data_sub`。

4. **精度提升（条件）**：若 `inp_dtype=="float16"` 且 `api_check_support("vexp","float32")`，则 `data_sub → cast("float32")`，并置 `has_improve_precision=True`。

5. **主计算**：`vexp → reduce_sum(keepdims=True) → vlog → broadcast → vsub` 得 `res`。

6. **回写类型**：若启用了精度提升，则 `cast(res,"float16")`；否则保持当前 dtype。

##### 1.2.2.3 TBE 算子实现流程图

**（A）外层构建流程：`log_softmax_v3`**

```mermaid
flowchart TD
  S0["输入: input_x(dict), output_y(dict), axes(int/list/tuple/None), kernel_name, impl_mode"] --> S1["check_op_impl_mode(impl_mode, {HIGH_PERFORMANCE, HIGH_PRECISION})"]
  S1 --> S2["shape = input_x['shape']; dtype = lower(input_x['dtype'])"]
  S2 --> S3["para_check.check_shape(shape,'x'); para_check.check_dtype(dtype, {'float16','float32','bfloat16'}, 'x')"]

  S3 --> AX0{"axes is None ?"}
  AX0 -- 是 --> AX1["list_axis = NormPattern.REDUCE_UNKNOWN_MODE;<br/>extra_params.update(NormPattern.REDUCE_SINGLE_TYPE);<br/>operation.add_compile_info(REDUCE_ATTR_IDX=0, NAME='axes', DTYPE='ListInt')"]
  AX0 -- 否 --> AXT{"axes 是 int ?"}
  AXT -- 是 --> AXI["list_axis = [axes]"]
  AXT -- 否 --> AXL["list_axis = list(axes)"]

  AX1 --> C0
  AXI --> C0
  AXL --> C0

  C0["ins = classify([input_x, list_axis], OpPatternMode.NORM, extra_params)"] --> L0{"for (x, reduce_axis) in ins"}
  L0 --> T0["with tbe.compute():<br/>shape_var = shape_util.variable_shape([x], 'norm')[0];<br/>ph = tvm.placeholder(shape_var, dtype, name='input_x')"]
  T0 --> CMP["output = log_softmax_v3_compute(ph, output_y, reduce_axis, kernel_name, impl_mode)"]
  CMP --> SCH["with tvm.target.cce(): sch = tbe.auto_schedule(output)"]
  SCH --> APP["收集 schedules 与 tensors"]
  APP --> L0

  L0 --> B0["config = {'name':kernel_name,'tensor_list':tensors}; tbe.build(schedules, config)"]
```

**（B）计算核心流程：`log_softmax_v3_compute`**

```mermaid
flowchart TD
  C0["inp_dtype = input_x.dtype;<br/>vcmax_flag=False;<br/>last_dim=len(input_x.shape)-1;<br/>遍历 axes 若含(-1 或 last_dim) 则 vcmax_flag=True"]
  C0 --> HP{"inp_dtype=='float32' 且 impl_mode==HIGH_PERFORMANCE 且 vcmax_flag ?"}
  HP -- 是 --> HP1["data_max_input = tbe.cast_to(input_x,'float16')"]
  HP1 --> HP2["data_max_output = tbe.reduce_max(data_max_input, axis=axes, keepdims=True)"]
  HP2 --> HP3["data_max = tbe.cast_to(data_max_output,'float32')"]
  HP -- 否 --> RM["data_max = tbe.reduce_max(input_x, axis=axes, keepdims=True)"]

  HP3 --> BR
  RM --> BR
  BR["data_max_broadcast = tbe.broadcast(data_max, input_x.shape)"] --> SUB["data_sub = tbe.vsub(input_x, data_max_broadcast)"]

  SUB --> ACC{"inp_dtype=='float16' 且 tbe_platform.api_check_support('te.lang.cce.vexp','float32') ?"}
  ACC -- 是 --> ACC1["data_sub = tbe.cast_to(data_sub,'float32'); has_improve_precision=True"]
  ACC -- 否 --> ACC0["has_improve_precision=False"]

  ACC1 --> EXP
  ACC0 --> EXP

  EXP["data_exp = tbe.vexp(data_sub)"] --> SUM["data_sum = tbe.reduce_sum(data_exp, axis=axes, keepdims=True)"]
  SUM --> LOG["data_log = tbe.vlog(data_sum)"]
  LOG --> LBR["data_log_broadcast = tbe.broadcast(data_log, input_x.shape)"]
  LBR --> OUT["res = tbe.vsub(data_sub, data_log_broadcast)"]

  OUT --> CAST{"has_improve_precision ?"}
  CAST -- 是 --> CAST1["res = tbe.cast_to(res,'float16')"]
  CAST -- 否 --> RET["保持当前 dtype"]
  CAST1 --> RET
```


#### 1.2.2.4 算子原型表（对齐算子信息库）

| 类别     | 名称       | 位置    | dtype                  | format   | unknownshape_format | shape/取值 | 可选性   | 默认值/说明                 |
| -------- | ---------- | ------- | ---------------------- | -------- | ------------------- | ---------- | -------- | --------------------------- |
| **输入** | logits     | input0  | float16,float,bfloat16 | ND,ND,ND | ND,ND,ND            | –          | required | –                           |
| **输出** | logsoftmax | output0 | float16,float,bfloat16 | ND,ND,ND | ND,ND,ND            | all        | required | –                           |
| **属性** | axes       | attr    | –                      | –        | –                   | all        | optional | 默认值：-1（类型：listInt） |

## 二、需求分析

### 2.1 外部组件依赖

LogSoftmaxV3 L0 实现依赖如下外部组件和基础库：

- **CANN Runtime / ACL**
  - 依赖 ACL 运行时提供的 `aclTensor`、`aclrtStream`、workspace 分配及算子执行接口；
  - 依赖 CommonOpExecutor 相关基础设施统一管理 workspace 与中间 Tensor 生命周期。
- **acLNN 框架**
  - 通过 `aclnnLogSoftmaxV3` 相关接口对外暴露算子能力；
  - 承接上层框架（如 PyTorch）传入的 Tensor、`dim` 与 stream 等运行时信息。
- **编译与构建工具链**
  - Ascend C 编译器，用于将 `logsoftmax_v2` Ascend C 源码编译为 AICore 可执行 kernel；
  - CMake / 编译脚本，用于将 Host 侧 C++ 源码编译并链接到算子库中。

上述依赖组件均为 CANN 体系既有模块，本算子不再新增新的外部库依赖。

### 2.2 内部适配模块

围绕 LogSoftmaxV3，L0 需要适配的内部模块主要包括：

- **Tensor 适配模块**
  - `l0op::Contiguous`：将输入 `x` 转换为连续内存布局，屏蔽外部 format 差异；
  - `l0op::Cast`：用于将 Ascend C 中间结果转换为用户期望的输出 dtype；
  - `l0op::ViewCopy`：用于在保持 View 语义的前提下，将计算结果拷贝到最终输出 Tensor。
- **算子封装模块**
  - `l0op::LogSoftmaxV3`：封装 AICore kernel 的 Launch 参数与属性；
  - `ADD_TO_LAUNCHER_LIST_AICORE` 宏：用于将 LogSoftmaxV3 kernel 加入执行队列。
- **tiling 与调度模块**
  - `LogSoftmaxV3TilingData`：与 Ascend C 头文件保持一致，包含 `batchSize`（行数 N）、`lastDimSize`（每行长度 D）、`needCoreNum`（参与计算的 AICore 数量）、`tileSize`（D 方向单次处理的元素数）等字段；
  - 内核内部根据 `batchSize` 和 `needCoreNum` 动态计算每个核的 `rowStart/rowEnd`，不再在 tiling 结构中显式保存 `rowsPerCore` 或 `tilingKey`。

这些模块在 CANN 中已有通用实现，本算子只需按规范接入和调用。

为便于对照头文件，这里给出 acLNN 与 L0 公共接口的原型说明（与 `aclnn_logsoftmax_v2.h`、`logsoftmax_v2.h` 保持一致）：

```c
// level2: acLNN 接口
ACLNN_API aclnnStatus aclnnLogSoftmaxV3GetWorkspaceSize(const aclTensor* input,
                                                         int64_t dim,
                                                         aclTensor* output,
                                                         uint64_t* workspaceSize,
                                                         aclOpExecutor** executor);

ACLNN_API aclnnStatus aclnnLogSoftmaxV3(void* workspace,
                                        uint64_t workspaceSize,
                                        aclOpExecutor* executor,
                                        aclrtStream stream);

```

```c++
// level0: L0 OP 封装接口
namespace l0op {
aclTensor* LogSoftmaxV3(const aclTensor* input,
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
    // 1. 从 tiling_data_gm 读取 LogSoftmaxV3TilingData（batchSize、lastDimSize、needCoreNum、tileSize）
    // 2. 根据输入 dtype 选择对应的模板实例 LogSoftmaxV3ND<half/float/bfloat16_t>
    // 3. 完成两遍扫描：第一遍计算每行的 log_sum_exp，第二遍计算最终 output 并写回
}

```

内部通过模板类 `LogSoftmaxV3ND<T>` 针对不同数据类型（`half/float/bfloat16_t`）分别实例化，`LogSoftmaxV3TilingData` 则描述逻辑上的 `[N, D]` 视图及每个核负责的行区间。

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

LogSoftmaxV3 在 L0 端主要通过 acLNN 框架使能，整体调用关系如下：

- 上层框架（如 PyTorch 前端）调用 `aclnnLogSoftmaxV3`；
- acLNN 接口内部构建 `aclOpExecutor`，完成参数检查、Contiguous 处理与中间 Tensor 分配；
- 通过 `l0op::LogSoftmaxV3` 将算子封装为 AICore kernel 任务，并加入执行队列；
- 由 Runtime 在指定 `aclrtStream` 上调度执行。

当前主要使能方式为 **ACLNN + L0 + Ascend C** 链路，不再依赖图模式下的 TBE 调度。

### 3.2 需求总体设计

LogSoftmaxV3 L0 实现整体采用“三层结构”：

1. acLNN 接口层：负责 API 对接与通用参数检查；
2. L0 OP 封装层：负责构造 AICore kernel 调用、Contiguous/Cast/ViewCopy 等辅助算子调用；
3. Ascend C 内核层：负责具体的逐元素运算与归约，实现核心数学公式。

#### 3.2.1 host 侧设计

##### 3.2.1.1 核策略

**Tiling 数据结构（与代码一致）**：`LogSoftmaxV3TilingData` 包含字段：`totalSize`、`outerSize`、`axisSize`、`innerSize`、`needCoreNum`、`axis`。

**三元展开**：将 ND 视图按 `axis` 展为 `[outerSize, axisSize, innerSize]`；每个 `(outerIdx,innerIdx)` 上对长度为 `axisSize` 的行执行 logsoftmax。

**核数与行段**：`needCoreNum = min(totalLines, coreNum)`（`totalLines=outerSize*innerSize`，兜底为 1）。每核行段：`linesPerCore = ceil(totalLines/needCoreNum)`，据 `blockIdx` 计算 `[rowStart,rowEnd)`。

##### 3.2.1.2 数据分块和内存优化策略

**UB 分块与两遍扫描**：沿 `axis` 方向以常量 `LOGSOFTMAX_AXIS_TILE_MAX`（当前为 1024）分块；第一遍求 `rowMax` 与 `sumExp`（经 `rowMax` 归一化），第二遍计算 `y = x - (rowMax + log(sumExp))` 并回写。

**Contiguous/Workspace**：Host 侧进行连续化（如需）；本算子当前不需要额外 workspace（设置为 0）。

##### 3.2.1.3 tilingKey 规划策略

**tilingKey 映射**：由 optiling 按输入 dtype 设置 `tilingKey`：`1=FP16`、`2=FP32`、`3=BF16`。

**Kernel 派发**：入口使用 `TILING_KEY_IS(1/2/3)` 将计算派发到 `LogSoftmaxV3DNZFloat16/Float/Bfloat16` 对应模板实例；未知 key 兜底到 FP32 实例。

#### 3.2.2 kernel 侧设计

##### 3.2.2.1 kernel 侧实现描述

Ascend C 内核在逻辑二维视图 `[outerSize*innerSize, axisSize]` 上工作。关键实现：

- **索引映射**：一行的第 `i` 个元素 flat 下标  
  `idx = outerIdx * axisSize * innerSize + i * innerSize + innerIdx`（`baseOffset = outerIdx*axisSize*innerSize + innerIdx`）。
- **行分配**：由 `needCoreNum` 和 `blockIdx` 计算每核的 `[rowStart,rowEnd)`。
- **两遍扫描**：第一遍统计 `rowMax` 和 `sumExp`，第二遍计算 `y = x - (rowMax + log(sumExp))` 并写回。
- **UB 分块**：每行按 `LOGSOFTMAX_AXIS_TILE_MAX` 分块处理；UB 中以 `float` 累加（模板提供 ToFloat/FromFloat 转换）。

##### 3.2.2.2 AscendC 实现流程图

```mermaid
flowchart TD
  H0["Host：规范 dim→axis∈[0,rank-1]，optiling 计算三元展开与 needCoreNum，填充 LogSoftmaxV3TilingData 并设置 tilingKey(1/2/3)"] --> K0["Kernel 入口：依据 tilingKey 派发 FP16/FP32/BF16 模板"]
  K0 --> K1["读取 TilingData，totalLines=outerSize*innerSize"]
  K1 --> K2["linesPerCore=ceil(totalLines/needCoreNum); 由 blockIdx 计算 rowStart,rowEnd"]
  K2 --> LOOP{"row ∈ [rowStart,rowEnd)"}
  LOOP --> INIT["rowMax=-INF, sumExp=0 (fp32 累加)"]
  INIT --> PASS1{"第一遍: a=0..axisSize-1, step=LOGSOFTMAX_AXIS_TILE_MAX"}
  PASS1 --> L1["GM→UB 读 x_tile（步长 innerSize）"]
  L1 --> RMAX["tileMax = max(x_tile); rowMax = max(rowMax,tileMax)"]
  RMAX --> PASS1
  PASS1 --> LSE1["sumExp += ∑ exp(x_tile - rowMax)"]
  LSE1 --> PASS2{"第二遍: a=0..axisSize-1, step=LOGSOFTMAX_AXIS_TILE_MAX"}
  PASS2 --> L2["GM→UB 读 x_tile"]
  L2 --> Y0["y_tile = x_tile - (rowMax + log(sumExp))"]
  Y0 --> CAST["模板 FromFloat<T> 回写目标 dtype"]
  CAST --> W1["UB→GM 写回 y_tile"]
  W1 --> PASS2
  PASS2 --> LOOP
  LOOP --> END["该核完成"]
```



##### 3.2.2.3 AscendC 算子原型表（L0）

| 类别     | 名称   | 位置    | dtype                      | format | shape/取值                                                 | 可选性   | 说明                                                         |
| -------- | ------ | ------- | -------------------------- | ------ | ---------------------------------------------------------- | -------- | ------------------------------------------------------------ |
| **输入** | input  | input0  | float16, float32, bfloat16 | ND     | 任意 ND，**展开为三元组 [outerSize, axisSize, innerSize]** | required | Host 统一 `dim` 后生成 tiling。                              |
| **输出** | output | output0 | float16, float32, bfloat16 | ND     | 与输入 **相同 shape**                                      | required | 不支持广播。                                                 |
| **属性** | dim    | attr    | –                          | –      | [-rank, rank-1]（支持负轴）                                | required | 内部统一到非负轴后生成 tiling；若 `dim` 不是最后一维，内核通过 `axis` 对输入 `ND` 展开为三元组 `[outerSize, axisSize, innerSize]`，并对每个 `(outerIdx, innerIdx)` 上的长度为 `axisSize` 的行执行 logsoftmax。 |

> 说明：AscendC 内核两遍扫描，沿 `axis` 以 `LOGSOFTMAX_AXIS_TILE_MAX` 分块；模板实例化支持 FP16/FP32/BF16。

##### 3.2.2.4 AscendC 实现流程图与 TBE 流程图存在的差异点总结

- **维度/广播**：TBE 支持多轴与广播；AscendC 统一为单轴（经三元展开）且输入/输出 shape 必须一致。
- **特化分支**：TBE 在 `inp_dtype==float32` 且 `impl_mode==HIGH_PERFORMANCE` 且归约为最后一维时，采用 `fp32→fp16 reduce_max→fp32` 的特化；AscendC 不包含该分支，统一两遍扫描。
- **分块方式**：TBE 由调度决定算子图层次；AscendC 在内核中以固定常量 `LOGSOFTMAX_AXIS_TILE_MAX` 沿 `axis` 分块处理。

### 3.3 支持硬件

LogSoftmaxV3 L0 算子计划支持如下 Ascend 硬件平台（以算子任务书为准）：

- Ascend 910 系列（910、910A 等）：支持 FP16 / FP32 计算路径；
- Ascend 910B~910E 系列：在 FP16 / FP32 的基础上新增 BF16 计算路径；
- 其他支持 L0 + Ascend C 的 SoC 平台，可在后续验证通过后补充到支持列表中。

硬件支持列表需与算子任务书保持一致，后续若有新增或下线平台，需要同步更新本设计文档。

### 3.4 算子约束限制

LogSoftmaxV3 L0 算子具有如下约束：

- 输入 `input` 与输出 `output` 的 shape 必须完全一致；
- 不支持广播与多轴归约，`dim` 为单轴，范围为 `[-rank, rank-1]`；
- Tensor 维度数不超过 8 维；
- 支持 dtype：FP16 / FP32 / BF16，其中 BF16 仅在 Ascend 910B~910E 等平台开启；
- 输入 Tensor 需满足 L0 框架的基本对齐与连续性要求，若不满足则通过 `Contiguous` 规整后再参与计算。

------

## 四、特性交叉分析

从系统整体角度看，LogSoftmaxV3 L0 算子主要与以下模块存在交叉影响：

- **后续损失函数（NLLLoss / CrossEntropyLoss 等）**
  - 需要确保 LogSoftmaxV3 的 `dim` 语义、数值范围与上游 / 下游算子约定一致；
  - `logsoftmax + NLLLoss` 组合应与直接使用 `CrossEntropyLoss` 的结果在数值上等价或在允许误差范围内。
- **LogSoftmax 反向算子（LogSoftmaxGrad）**
  - 前向输出 `logsoftmax` 将直接作为反向算子的输入之一；
  - 需保证前向与反向在 shape、dim 和 dtype 上严格对齐，确保自动求导链路闭合。
- **训练链路与自动求导系统**
  - LogSoftmaxV3 的数值精度与稳定性直接影响梯度大小和训练收敛行为；
  - 在混合精度训练（AMP）场景中，需与其他激活类算子（Softmax、GELU 等）共同维持合理的数值区间。
- **性能与资源管理模块**
  - LogSoftmaxV3 的性能会影响整体训练与推理吞吐，该算子需要在 AICore 利用率和 LocalMemory 占用之间进行权衡；
  - workspace 和中间 Tensor 的使用需与其他算子共享 Executor 资源，避免因单算子占用过多导致整体性能下降。

综合来看，LogSoftmaxV3 既服务于 **训练阶段** 也服务于 **推理阶段**，是多类任务输出端的重要基础算子，其数值行为和性能表现直接影响模型收敛速度与线上推理稳定性。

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

- 在典型训练和推理场景下，LogSoftmaxV3 L0 内核性能需满足：
  - all-core 场景下，单次调用耗时不高于 TBE 版本的 105%（误差范围内），即 **性能不低于 TBE**；
  - 对关键形状（如 `[256, 1000]`、`[32, 16, 1024]` 等）进行重点测试。

测试指标包括：

- 单次算子调用耗时；
- 吞吐量（samples/s 或 tokens/s）；
- AICore 利用率和 GM 带宽利用率。

### 5.2 兼容性分析

为了确保兼容性，LogSoftmaxV3 L0 需要通过以下方面验证：

1. **框架兼容性**
   - 与 PyTorch 前端的 `log_softmax + NLLLoss`、`log_softmax + CrossEntropyLoss` 等组合使用时，训练与推理结果与参考实现一致或差异可接受；
   - 与现有 acLNN 算子组合使用时，不引入额外的 shape、dtype 或 dim 约束冲突。
2. **平台兼容性**
   - 在 Ascend 910 与 910B~910E 等不同 SoC 上完成功能与性能回归，确认 BF16 分支仅在支持平台上启用；
   - 在不同固件版本和 CANN 版本下进行基础回归测试。
3. **混合精度与图模式兼容性**
   - 在 AMP / 混合精度训练场景下，确认 LogSoftmaxV3 与 Cast、Loss 等算子协同工作，不产生溢出或数值异常；
   - 虽然本算子主要面向 L0 场景，但需要确认与图模式 pipeline 在同一工程中共存时不会引入编译与链接冲突。

通过以上精度、性能与兼容性分析与测试，确保 LogSoftmaxV3 L0 算子在不同框架、不同硬件平台和不同训练/推理策略下均能稳定运行。



