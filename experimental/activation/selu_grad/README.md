# SeluGrad

## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
|  <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>     |     √    |
|  <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>     |     √    |

## 功能说明

- 算子功能：计算 SELU 激活函数的反向梯度，即由正向输出反推激活导数并与上游梯度相乘，得到本层输入梯度。

- 计算公式：

  设 SELU 正向输出为 `outputs`，上游回传梯度为 `gradients`。逐元素计算激活导数：

  $$
  deriv_i = \begin{cases} scale, & outputs_i \geq 0 \\ outputs_i + scale \cdot alpha, & outputs_i < 0 \end{cases}
  $$

  再与上游梯度相乘得到输出：

  $$
  y_i = gradients_i \cdot deriv_i
  $$

  其中 `scale = 1.0507009873554804934193349852946`，`alpha = 1.6732632423543772848170429916717`。

## 参数说明

<table style="undefined;table-layout: fixed; width: 1576px"><colgroup>
  <col style="width: 170px">
  <col style="width: 170px">
  <col style="width: 310px">
  <col style="width: 212px">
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
      <td>gradients</td>
      <td>输入</td>
      <td>公式中的输入gradients，上游回传梯度。</td>
      <td>BFLOAT16、FLOAT16、FLOAT、INT32、INT8、UINT8</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>outputs</td>
      <td>输入</td>
      <td>公式中的输入outputs，SELU 正向输出，dtype 与 gradients 一致。</td>
      <td>BFLOAT16、FLOAT16、FLOAT、INT32、INT8、UINT8</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y</td>
      <td>输出</td>
      <td>公式中的输出y，本层输入梯度，dtype 与 gradients 一致。</td>
      <td>BFLOAT16、FLOAT16、FLOAT、INT32、INT8、UINT8</td>
      <td>ND</td>
    </tr>
  </tbody></table>

## 约束说明

- `gradients` 与 `outputs` 的 shape、dtype 需保持一致。
- `y` 的 shape、dtype 与 `gradients` 一致。
- 不支持广播。

## 调用说明

| 调用方式 | 调用样例 | 说明 |
|---------|---------|------|
| aclnn调用 | [test_aclnn_selu_grad](./examples/test_aclnn_selu_grad.cpp) | 通过 aclnnSeluGrad 两段式接口（先调用 aclnnSeluGradGetWorkspaceSize 获取所需 workspace 大小，再调用 aclnnSeluGrad 执行）方式调用 selu_grad 算子。 |

## 贡献说明

| 贡献者 | 贡献方 | 贡献算子 | 贡献时间 | 贡献内容 |
| ---- | ---- | ---- | ---- | ---- |
| weixin_45448057 | 个人开发者 | SeluGrad | 2026/07/14 | SeluGrad算子适配开源仓 |
