# SoftShrinkGrad

## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
|  <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>     |     √    |
|  <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>     |     √    |

## 功能说明

- 算子功能：计算 Softshrink 激活函数的反向梯度，即根据正向输入的绝对值与阈值 `lambd` 的关系，选择透传上游梯度或置零。

- 计算公式：

  对每个位置 `i`，设正向输入为 `input_x`、上游梯度为 `input_grad`：

  $$
  output\_y_i = \begin{cases} input\_grad_i, & |input\_x_i| > lambd \\ 0, & |input\_x_i| \leq lambd \end{cases}
  $$

  即 Softshrink 正向在 `|x| > lambd` 区间导数为 1、其余为 0，故反向在 `|input_x| > lambd` 时透传梯度，否则置 0。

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
      <td>input_grad</td>
      <td>输入</td>
      <td>公式中的输入input_grad，上游回传梯度。</td>
      <td>BFLOAT16、FLOAT16、FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>input_x</td>
      <td>输入</td>
      <td>公式中的输入input_x，Softshrink 正向输入，dtype 与 input_grad 一致。</td>
      <td>BFLOAT16、FLOAT16、FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>lambd</td>
      <td>可选属性</td>
      <td>公式中的输入lambd，Softshrink 阈值，参与 |input_x| 与阈值比较。默认为 0.5。</td>
      <td>FLOAT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>output_y</td>
      <td>输出</td>
      <td>公式中的输出output_y，本层输入梯度，dtype 与 input_grad 一致。</td>
      <td>BFLOAT16、FLOAT16、FLOAT</td>
      <td>ND</td>
    </tr>
  </tbody></table>

## 约束说明

- `input_grad` 与 `input_x` 的 shape、dtype 需保持一致。
- `output_y` 的 shape、dtype 与 `input_grad` 一致。
- 不支持广播。

## 调用说明

| 调用方式 | 调用样例 | 说明 |
|---------|---------|------|
| aclnn调用 | [test_aclnn_soft_shrink_grad](./examples/test_aclnn_soft_shrink_grad.cpp) | 通过 aclnnSoftShrinkGrad 两段式接口（先调用 aclnnSoftShrinkGradGetWorkspaceSize 获取所需 workspace 大小，再调用 aclnnSoftShrinkGrad 执行）方式调用 soft_shrink_grad 算子。 |

## 贡献说明

| 贡献者 | 贡献方 | 贡献算子 | 贡献时间 | 贡献内容 |
| ---- | ---- | ---- | ---- | ---- |
| weixin_45448057 | 个人开发者 | SoftShrinkGrad | 2026/07/14 | SoftShrinkGrad算子适配开源仓 |
