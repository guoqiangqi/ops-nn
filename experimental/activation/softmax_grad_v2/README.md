# SoftmaxGradV2

## 产品支持情况

| 产品                                                         | 是否支持 |
| ------------------------------------------------------------ | :------: |
| Atlas A3 训练系列产品/Atlas A3 推理系列产品                  |    √     |
| Atlas A2 训练系列产品/Atlas 800I A2 推理产品/A200I A2 Box 异构组件 |    √     |

## 功能说明

- **算子功能**：  
  SoftmaxGradV2 用于计算 Softmax 正向输入的梯度。给定 Softmax 正向输出 `softmax` 以及损失对其的梯度 `grad_softmax`，在指定 `axes` 维度上计算 `grad_x`。

- **计算公式**：  

  对任意位置的元素，有
  \[
  \text{grad\_x} = \text{softmax} \cdot \Big(\text{grad\_softmax} - \mathrm{sum}(\text{grad\_softmax} \cdot \text{softmax},\ \text{axes})\Big)
  \]

  其中：

  - `softmax` 为 Softmax 正向输出；
  - `grad_softmax` 为损失对 `softmax` 的梯度；
  - `axes` 为归约维度（可为单轴或多轴，支持负轴）；
  - `grad_x` 为损失对 Softmax 正向输入的梯度。

## 参数说明

<table style="table-layout: fixed; width: 100%;">
  <colgroup>
    <col style="width: 100px">
    <col style="width: 150px">
    <col style="width: 280px">
    <col style="width: 260px">
    <col style="width: 140px">
  </colgroup>
  <thead>
    <tr>
      <th>参数名</th>
      <th>输入/输出/属性</th>
      <th>描述</th>
      <th>数据类型</th>
      <th>数据格式</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>softmax</td>
      <td>输入</td>
      <td>Softmax 正向输出张量。</td>
      <td>FLOAT、FLOAT16、BFLOAT16</td>
      <td>ND、NC1HWC0、NDC1HWC0、FRACTAL_NZ</td>
    </tr>
    <tr>
      <td>grad_softmax</td>
      <td>输入</td>
      <td>损失对 Softmax 正向输出的梯度张量，形状需与 softmax 保持一致。</td>
      <td>FLOAT、FLOAT16、BFLOAT16</td>
      <td>ND、NC1HWC0、NDC1HWC0、FRACTAL_NZ</td>
    </tr>
    <tr>
      <td>axes</td>
      <td>属性</td>
      <td>
        归约维度列表，类型为整型数组。<br/>
        - 支持正轴与负轴写法，例如 [-1] 表示最后一维；<br/>
        - 支持单轴或多轴归约；<br/>
        - 未显式设置时，默认为 [-1]（在最后一维上计算）。
      </td>
      <td>LIST_INT（INT64）</td>
      <td>-</td>
    </tr>
    <tr>
      <td>grad_x</td>
      <td>输出</td>
      <td>损失对 Softmax 正向输入的梯度张量，形状与 softmax/grad_softmax 保持一致。</td>
      <td>FLOAT、FLOAT16、BFLOAT16</td>
      <td>ND、NC1HWC0、NDC1HWC0、FRACTAL_NZ</td>
    </tr>
  </tbody>
</table>

## 约束说明

- `softmax` 与 `grad_softmax` 的 shape 必须完全一致，`grad_x` 的 shape 与其保持一致。
- 支持的张量维度数不超过 8 维。
- `axes` 中的每个维度索引必须在 `[-rank, rank-1]` 范围内，rank 为输入张量的维度数。
- 当 `axes` 包含多个维度时，内部会在存储格式对应的维度上进行多轴归约，并将这些轴折叠为一维进行计算。
- 支持的数据类型与数据格式组合以 `aclnnSoftmaxGradV2` API 文档为准。

更多约束与边界条件说明可参考 `docs/aclnnSoftmaxGradV2.md` 中的「约束说明」章节。

## 调用说明

| 调用方式   | 调用样例                                                     | 说明                                                         |
| ---------- | ------------------------------------------------------------ | ------------------------------------------------------------ |
| aclnn 调用 | [aclnn_softmax_grad_v2_example](./examples/aclnn_softmax_grad_v2_example.cpp) | 通过 [aclnnSoftmaxGradV2](./docs/aclnnSoftmaxGradV2.md) 接口方式调用 SoftmaxGradV2 算子。 |

> 典型调用流程为：  
> 1. 创建 `softmax`、`grad_softmax`、`grad_x` 的 `aclTensor`，以及 `axes` 的 `aclIntArray`；  
> 2. 调用 `aclnnSoftmaxGradV2GetWorkspaceSize` 获取 `workspaceSize` 和 `executor`；  
> 3. 在 Device 上按 `workspaceSize` 申请 workspace 内存；  
> 4. 调用 `aclnnSoftmaxGradV2` 在指定 `stream` 上执行；  
> 5. 同步 `stream`，拷回 `grad_x` 进行结果校验；  
> 6. 释放 tensor、workspace、executor、stream 等资源（详见示例代码与文档）。
