# CtcLossV2

## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
|  <term>Ascend 950PR&950DT系列产品</term>   |     √    |
|  <term>Atlas A3系列产品</term>  |     √    |
|  <term>Atlas A2系列产品</term>     |     √    |
|  <term>Atlas 200I/500 A2推理产品</term>    |     ×    |
|  <term>Atlas推理系列产品</term>     |     ×    |
|  <term>Atlas训练系列产品</term>    |     ×    |

## 功能说明

- 算子功能：计算连接时序分类损失值。

- 计算公式：
  定义$y_{k}^{t}$表示在时刻$t$时真实字符为$k$的概率。（一般地，$y_{k}^{t}$是经过softmax之后的输出矩阵中的一个元素）。将字符集$L^{'}$可以构成的所有序列的集合称为$L^{'T}$，将$L^{'T}$中的任意一个序列称为路径，并标记为$π$。$π$的分布为公式(1)：

  $$
  p(π|x)=\prod_{t=1}^{T}y^{t}_{π_{t}} , \forall π \in L'^{T}. \tag{1}
  $$

  定义多对一(many to one)映射B: $L^{'T} \to L^{\leq T}$，通过映射B计算得到$l \in L^{\leq T}$的条件概率，等于对应于$l$的所有可能路径的概率之和，公式(2):

  $$
  p(l|x)=\sum_{π \in B^{-1}(l)}p(π|x).\tag{2}
  $$

  将找到使$p(l|x)$值最大的$l$的路径的任务称为解码，公式(3)：

  $$
  h(x)=^{arg \  max}_{l \in L^{ \leq T}} \ p(l|x).\tag{3}
  $$

  当zeroInfinity为True时

  $$
  h(x)=\begin{cases}0,&h(x) == Inf \text{ or } h(x) == -Inf \\h(x),&\text { else }\end{cases}
  $$

## 参数说明

<table style="undefined;table-layout: fixed; width: 1005px"><colgroup>
    <col style="width: 170px">
    <col style="width: 170px">
    <col style="width: 352px">
    <col style="width: 213px">
    <col style="width: 100px">
  </colgroup>
    <thead>
      <tr>
      <th>参数名</th>
      <th>输入/输出/属性</th>
      <th>描述</th>
      <th>数据类型</th>
      <th>数据格式</th>
    </tr></thead>
  <tbody>
      <tr>
      <td>log_probs</td>
      <td>输入</td>
      <td>表示输出的对数概率，公式中的y。shape为(T, N, C)或(T, C)，其中T为输入长度、N为批处理大小、C为类别数（含空白标识）。</td>
      <td>FLOAT16、FLOAT、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>targets</td>
      <td>输入</td>
      <td>表示包含目标序列的标签，公式中的π。shape为(N, S)或(SUM(target_lengths))，其中S为不小于target_lengths中最大值的值。</td>
      <td>INT32、INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>input_lengths</td>
      <td>输入</td>
      <td>表示输入序列的实际长度，公式中的T为input_lengths中的元素。元素个数为N。</td>
      <td>INT32、INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>target_lengths</td>
      <td>输入</td>
      <td>表示目标序列的实际长度，公式中的l的长度为target_lengths中的元素。元素个数为N。</td>
      <td>INT32、INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>blank</td>
      <td>属性</td>
      <td>表示空白标识的位置，默认值为0。</td>
      <td>INT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>reduction</td>
      <td>属性</td>
      <td>指定计算输出的归约方式，取值为'none' | 'mean' | 'sum'。当前算子实现未读取该属性，neg_log_likelihood 始终按 batch 逐条输出，详见“约束说明”。</td>
      <td>STRING</td>
      <td>-</td>
    </tr>
    <tr>
      <td>zero_infinity</td>
      <td>属性</td>
      <td>表示是否将无限损失和相关的梯度置零，默认值为false。</td>
      <td>BOOL</td>
      <td>-</td>
    </tr>
    <tr>
      <td>neg_log_likelihood</td>
      <td>输出</td>
      <td>表示输出的损失值，公式中的h。shape为(N)，数据类型与log_probs一致。</td>
      <td>FLOAT16、FLOAT、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>log_alpha</td>
      <td>输出</td>
      <td>表示输入到目标的可能跟踪的概率，公式中的p(l|x)。shape为(N, T, X)，数据类型与log_probs一致。</td>
      <td>FLOAT16、FLOAT、BFLOAT16</td>
      <td>ND</td>
    </tr>
  </tbody></table>

## 约束说明

- 值域限制说明：
  - `targets`的值域要求为$[0, C - 1]$且不包括blank对应的数值，其中$C$代表`log_probs`中的最后一维，即类别数。
  - `input_lengths`的值域要求为$[1, T]$，其中$T$代表`log_probs`中的第0维，代表输入长度。
  - `target_lengths`的值域要求为大于等于1。
  - `target_lengths`中的元素要求小于等于`input_lengths`中对应的元素。
  - `blank`的值域要求为$[0, C)$。
  - `input_lengths`与`target_lengths`的元素个数均要求等于$N$。

  若不满足前三条值域约束，计算结果可能与CPU/GPU存在差异。若不满足第四条值域约束，`log_alpha`在对应batch上的计算结果与CPU/GPU存在差异。

- 标签长度限制：`target_lengths`中元素的最大值不超过1000。

- `reduction`属性说明（**默认值存在跨注册面冲突，尚未统一，待裁定**）：

  该属性在三个注册面上的默认值不一致，且当前实现并未读取它：

  | 注册面 | 位置 | 默认值 |
  |:---|:---|:---|
  | OpDef（算子注册/二进制配置通路） | `op_host/ctc_loss_v2_def.cpp` | `"none"` |
  | IR 原型（GE 图模式通路） | `op_graph/ctc_loss_v2_proto.h` 的`.ATTR(reduction, String, "mean")` | `"mean"` |
  | 二进制配置 | `op_host/config/ascend*/ctc_loss_v2_binary.json` | `value: null`（未固化取值） |

  因此**省略该属性时的实际取值取决于调用通路**，不是单一确定值：GE 图模式按 IR 原型取 `"mean"`，算子注册通路按 OpDef 取 `"none"`。两者尚未统一，统一注册默认值属于对外行为变更，需与该属性"声明未实现"问题一并评审裁定，当前版本未做变更。

  此外，无论取何默认值，当前 Host 与 Kernel 均未读取该属性（`op_host/arch35/ctc_loss_v2_tiling_arch35.cpp` 与 `op_host/ctc_loss_v2_infershape.cpp` 只读取属性索引 0 即 `blank`，`TilingData` 中无对应字段，`op_kernel/` 中该属性零出现），`neg_log_likelihood`始终按batch逐条输出，与`reduction='none'`的行为一致。调用方应显式传入`reduction`，不要依赖默认值；跨batch的归约由调用方自行完成。

  `aclnn`直调通路不受此冲突影响：`aclnnCtcLossGetWorkspaceSize`的对外签名未暴露`reduction`参数，该通路在内部恒按`"mean"`下发（`op_api/ctc_loss_v2.cpp`三条分发路径均为`OP_ATTR(blank, REDUCTION_MEAN, zeroInfinity)`），调用方无法经由该接口设置此属性。

- 参数命名对应关系：本文档使用IR端口名，aclnn接口使用驼峰命名，对应关系如下。

  | IR端口名 | aclnn参数名 |
  |:---|:---|
  | log_probs | logProbs |
  | targets | targets |
  | input_lengths | inputLengths |
  | target_lengths | targetlengths |
  | blank | blank |
  | zero_infinity | zeroInfinity |
  | neg_log_likelihood | negLogLikelihoodOut |
  | log_alpha | logAlphaOut |

- 交付通路说明：本算子目录交付两条调用通路，另有一类未交付。

  | 通路 | 是否交付 | 仓内依据 |
  |:---|:---|:---|
  | GE 图模式 | 已交付 | `op_graph/ctc_loss_v2_proto.h`的`REG_OP(CTCLossV2)`注册 IR 原型；`op_host/ctc_loss_v2_infershape.cpp`的`IMPL_OP_INFERSHAPE(CTCLossV2)`注册 InferShape/InferDataType；`op_graph/CMakeLists.txt`经`add_graph_plugin_sources()`构建图插件 |
  | aclnn 单算子直调 | 已交付 | `op_api/aclnn_ctc_loss.h`的`aclnnCtcLossGetWorkspaceSize`/`aclnnCtcLoss`两段式接口 |
  | PyTorch / TensorFlow 适配层 | 未交付 | 目录下无`torch_extension/`、`tf_plugin/`等适配层源码，相关框架通路不在当前交付范围内 |

## 调用说明

| 调用方式 | 调用样例                                                                   | 说明                                                             |
|--------------|------------------------------------------------------------------------|----------------------------------------------------------------|
| aclnn调用 | [test_aclnn_ctc_loss_v2](./examples/arch35/test_aclnn_ctc_loss_v2.cpp) | 通过[aclnnCtcLoss](./docs/aclnnCtcLoss.md)接口方式调用CtcLossV2算子。    |
