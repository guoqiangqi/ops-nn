# INTrainingUpdateGradGammaBeta

## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
|  <term>Ascend 950PR/Ascend 950DT</term>   |     √    |

## 功能说明

- 算子功能：InstanceNorm 训练反向传播两段式流水线的第二阶段（最后一环）。上游算子
  `INTrainingUpdateGrad`（空间维归约，输出 per-(N, C) 部分和 res_gamma / res_beta）的输出接入本算子，
  沿 **N 维（dim0）** 各自 keepdims 求和，得到最终 gamma / beta 梯度。双通道相互独立
  （pd_gamma ← res_gamma、pd_beta ← res_beta，无数据交叉）。
- 计算公式：

  $$
  pd\_gamma[0, j] = \sum_{n=0}^{N-1} res\_gamma[n, j], \qquad
  pd\_beta[0, j] = \sum_{n=0}^{N-1} res\_beta[n, j]
  $$

- 归约轴固定为 dim0 且 keepdims=True，属算子内禀语义，不暴露为属性。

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
      <td>res_gamma</td>
      <td>输入</td>
      <td>表示对 gamma 梯度的部分和（上游空间维归约结果，空间维为 1）。典型链路形态 [N, C, 1, 1]。</td>
      <td>FLOAT32</td>
      <td>NCHW、NHWC</td>
    </tr>
    <tr>
      <td>res_beta</td>
      <td>输入</td>
      <td>表示对 beta 梯度的部分和。shape 必须与 res_gamma 完全一致。典型链路形态 [N, C, 1, 1]。</td>
      <td>FLOAT32</td>
      <td>NCHW、NHWC</td>
    </tr>
    <tr>
      <td>pd_gamma</td>
      <td>输出</td>
      <td>表示 gamma 的最终梯度，shape 为输入 shape 且 dim0=1（keepdims），对应公式中的 pd_gamma。</td>
      <td>FLOAT32</td>
      <td>NCHW、NHWC</td>
    </tr>
    <tr>
      <td>pd_beta</td>
      <td>输出</td>
      <td>表示 beta 的最终梯度，shape 为输入 shape 且 dim0=1（keepdims），对应公式中的 pd_beta。</td>
      <td>FLOAT32</td>
      <td>NCHW、NHWC</td>
    </tr>
  </tbody></table>

## 约束说明

- 仅支持图模式调用（GE IR / GEIR，不提供 aclnn 接口）。
- 仅支持 float32（输入与输出全 fp32，无中间精度转换）。
- 输入 rank ≥ 1；rank=0（标量）输入报错。
- 两个输入的 shape 必须完全一致，否则报错（内存安全防御校验）。
- N=0 时输出为全 0（空和语义）；dim0 之外的维含 0（即输出 0 元素）时为空输出直通。

## 调用说明

| 调用方式   | 样例代码           | 说明                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| 图模式 | [test_geir_in_training_update_grad_gamma_beta](examples/test_geir_in_training_update_grad_gamma_beta.cpp) | 通过[算子IR](op_graph/in_training_update_grad_gamma_beta_proto.h)构图方式调用INTrainingUpdateGradGammaBeta算子。 |
