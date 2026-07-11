# aclnnInTrainingReduceV2

> ✅ **本接口已确定落地**（Q4 已决策：需要 aclnn 接口）。接口风格对齐同族 `bn_training_reduce` 的 `aclnnBatchNormReduce`（NCHW 输入 → ND fp32 输出）；与图模式（GE REG_OP + 图构造）并存。
> - format 已按 Q1 决策定为**标准 NCHW**（不沿用 legacy NC1HWC0/NDC1HWC0）。
> - dtype：输入 FLOAT/FLOAT16/BFLOAT16（Q2 已决策支持 bf16），输出 sum/squareSum 恒 FLOAT32。
> - 调用示例代码将在开发阶段（examples/）实现完成后补入本文档。

## 产品支持情况

| 产品 | 是否支持 |
| :----------------------------------------- | :------:|
| <term>Ascend 950PR/Ascend 950DT</term> | √ |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term> | × |
| <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term> | × |
| <term>Atlas 200I/500 A2 推理产品</term> | × |
| <term>Atlas 推理系列产品</term> | × |
| <term>Atlas 训练系列产品</term> | × |

> 本次需求目标平台为 Ascend 950（arch35 / DAV_3510），故仅 Ascend 950PR/950DT 支持。

## 功能说明

- 接口功能：`INTrainingReduceV2` 是 Instance Normalization（实例归一化）训练前向的 reduce（规约）阶段算子，与 `INTrainingUpdateV2` 配对使用。对每个实例通道 (n, c)，在其空间维度（4D 的 H、W）上分别求和与求平方和，输出统计量 `sum`（Σx）与 `squareSum`（Σx²）。**规约仅沿空间轴，N 与 C 保留**；输出为**原始和**，不做 1/R 缩放（均值/方差在下游 `INTrainingUpdateV2` 阶段计算）。
- 计算公式：

  $$
  sum_{(n,c)} = \sum_{h=0}^{H-1} \sum_{w=0}^{W-1} x_{(n,c,h,w)}
  $$

  $$
  squareSum_{(n,c)} = \sum_{h=0}^{H-1} \sum_{w=0}^{W-1} x_{(n,c,h,w)}^2
  $$

  其中 $x$ 为 NCHW 输入特征图，$sum$、$squareSum$ 为 per-(N,C) 的统计量（保留 N、C，空间轴规约为 1）。

## 函数原型

每个算子分为两段式接口，必须先调用“aclnnInTrainingReduceV2GetWorkspaceSize”接口获取计算所需 workspace 大小以及包含了算子计算流程的执行器，再调用“aclnnInTrainingReduceV2”接口执行计算。

```cpp
aclnnStatus aclnnInTrainingReduceV2GetWorkspaceSize(
  const aclTensor  *x,
  aclTensor        *sum,
  aclTensor        *squareSum,
  uint64_t         *workspaceSize,
  aclOpExecutor    **executor)
```

```cpp
aclnnStatus aclnnInTrainingReduceV2(
  void           *workspace,
  uint64_t        workspaceSize,
  aclOpExecutor  *executor,
  aclrtStream     stream)
```

## aclnnInTrainingReduceV2GetWorkspaceSize

- **参数说明**

  <table style="table-layout: fixed; width: 1500px"><colgroup>
  <col style="width: 180px">
  <col style="width: 120px">
  <col style="width: 300px">
  <col style="width: 350px">
  <col style="width: 250px">
  <col style="width: 100px">
  <col style="width: 100px">
  <col style="width: 100px">
  </colgroup>
  <thead>
    <tr>
      <th>参数名</th>
      <th>输入/输出</th>
      <th>描述</th>
      <th>使用说明</th>
      <th>数据类型</th>
      <th>数据格式</th>
      <th>维度(shape)</th>
      <th>非连续Tensor</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>x（aclTensor*）</td>
      <td>输入</td>
      <td>表示需要规约的输入特征图，对应公式中的x。</td>
      <td><ul><li>支持空Tensor（Q3 已决策：R=0 空规约轴时输出全0）。</li><li>仅沿空间轴（H、W）规约，N、C轴保留。</li></ul></td>
      <td>FLOAT、FLOAT16、BFLOAT16</td>
      <td>NCHW</td>
      <td>4</td>
      <td>√</td>
    </tr>
    <tr>
      <td>sum（aclTensor*）</td>
      <td>输出</td>
      <td>表示对x沿空间轴求和的结果，对应公式中的sum。</td>
      <td><ul><li>数据类型固定为FLOAT32，与输入x的dtype无关。</li><li>shape为输入x将空间轴（H、W）置1、保留N与C，即[N, C, 1, 1]。</li></ul></td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>4</td>
      <td>√</td>
    </tr>
    <tr>
      <td>squareSum（aclTensor*）</td>
      <td>输出</td>
      <td>表示对x沿空间轴求平方和的结果，对应公式中的squareSum。</td>
      <td><ul><li>数据类型固定为FLOAT32，与输入x的dtype无关。</li><li>shape与sum保持一致，即[N, C, 1, 1]。</li></ul></td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>4</td>
      <td>√</td>
    </tr>
    <tr>
      <td>workspaceSize（uint64_t*）</td>
      <td>输出</td>
      <td>返回需要在Device侧申请的workspace大小。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>executor（aclOpExecutor**）</td>
      <td>输出</td>
      <td>返回op执行器，包含了算子计算流程。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
  </tbody></table>

  - <term>Ascend 950PR/Ascend 950DT</term>：支持 FLOAT、FLOAT16、BFLOAT16（Q2 已决策支持 bf16）。
  - 5D（NCDHW）输入为可选扩展（§9.1）；基线支持 4D NCHW。

- **返回值**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/context/aclnn返回码.md)。

  第一段接口完成入参校验，出现以下场景时报错：

  <table style="table-layout: fixed; width: 1000px"><colgroup>
  <col style="width: 300px">
  <col style="width: 150px">
  <col style="width: 550px">
  </colgroup>
  <thead>
    <tr>
      <th>返回值</th>
      <th>错误码</th>
      <th>描述</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>ACLNN_ERR_PARAM_NULLPTR</td>
      <td>161001</td>
      <td>x、sum、squareSum存在空指针。</td>
    </tr>
    <tr>
      <td rowspan="3">ACLNN_ERR_PARAM_INVALID</td>
      <td rowspan="3">161002</td>
      <td>输入或输出的数据类型不在支持的范围之内。</td>
    </tr>
    <tr>
      <td>输入或输出的数据格式不在支持的范围之内。</td>
    </tr>
    <tr>
      <td>输入x与输出sum、squareSum的shape关系不符合预期（空间轴未置1或N、C未对齐）。</td>
    </tr>
  </tbody></table>

## aclnnInTrainingReduceV2

- **参数说明**

  <table style="table-layout: fixed; width: 1000px"><colgroup>
  <col style="width: 180px">
  <col style="width: 120px">
  <col style="width: 700px">
  </colgroup>
  <thead>
    <tr><th>参数名</th><th>输入/输出</th><th>描述</th></tr>
  </thead>
  <tbody>
    <tr><td>workspace</td><td>输入</td><td>在Device侧申请的workspace内存地址。</td></tr>
    <tr><td>workspaceSize</td><td>输入</td><td>在Device侧申请的workspace大小，由第一段接口aclnnInTrainingReduceV2GetWorkspaceSize获取。</td></tr>
    <tr><td>executor</td><td>输入</td><td>op执行器，包含了算子计算流程。</td></tr>
    <tr><td>stream</td><td>输入</td><td>指定执行任务的Stream。</td></tr>
  </tbody></table>

- **返回值**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/context/aclnn返回码.md)。

## 约束说明

- 确定性说明：aclnnInTrainingReduceV2默认确定性实现（相同输入产生相同输出；并行/分块累加保证折叠顺序一致）。该项最终以需求开放项 Q5（精度红线）与方案设计确定。
- 数据类型约束：输出 `sum`、`squareSum` 恒为 FLOAT32，与输入 `x` 的 dtype 无关。
- 计算语义约束：输出为**原始和**（Σx、Σx²），不做 1/R 缩放；均值/方差由下游 `INTrainingUpdateV2` 计算。
- shape 约束：输出 `sum`、`squareSum` 的空间轴（H、W）为 1，N、C 与输入 `x` 一致。

## 调用示例

示例代码如下，仅供参考，具体编译和执行过程请参考[编译与运行样例](../../../docs/context/编译与运行样例.md)。

```Cpp
// 调用示例占位：将在开发阶段（examples/test_aclnn_in_training_reduce_v2.cpp）完成后补入。
// 若落地，可参考同族 bn_training_reduce 的 test_aclnn_batch_norm_reduce.cpp
// （aclnnInTrainingReduceV2GetWorkspaceSize → 申请 workspace → aclnnInTrainingReduceV2 → 同步）。
```
