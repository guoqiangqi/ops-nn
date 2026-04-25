# SoftShrink

## 贡献说明

| 贡献者      | 贡献算子 | 贡献时间    | 贡献内容     |
|----------|------|-----------|----------|
| CANN-BOT SIMT | soft_shrink | 2026/04/25 | 新增soft_shrink算子 |

## 产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 950PR/Ascend 950DT</term>                     |     √    |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>    |    ×     |
| <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>    |    ×     |
| <term>Atlas 200I/500 A2 推理产品</term>                      |    ×     |
| <term>Atlas 推理系列产品</term>                               |    ×     |
| <term>Atlas 训练系列产品</term>                               |    ×     |

## 功能说明

- 算子功能：对输入张量的每个元素执行软阈值收缩（SoftShrink）激活函数。

- 计算公式：

$$
\text{SoftShrink}(x, \lambda) = \begin{cases} x - \lambda, & \text{if } x > \lambda \\ x + \lambda, & \text{if } x < -\lambda \\ 0, & \text{otherwise} \end{cases}
$$

其中 $\lambda$ 为阈值参数（lambd），默认值 0.5，必须 $\geq 0$。

## 参数说明

<table style="undefined;table-layout: fixed; width: 980px"><colgroup>
  <col style="width: 100px">
  <col style="width: 150px">
  <col style="width: 280px">
  <col style="width: 330px">
  <col style="width: 120px">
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
      <td>input_x</td>
      <td>输入</td>
      <td>待进行soft_shrink计算的输入张量。</td>
      <td>FLOAT16、FLOAT32、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>output_y</td>
      <td>输出</td>
      <td>soft_shrink计算的输出张量，shape和dtype与输入相同。</td>
      <td>FLOAT16、FLOAT32、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>lambd</td>
      <td>属性</td>
      <td>软阈值收缩的阈值参数，必须 >= 0。</td>
      <td>FLOAT（默认值 0.5）</td>
      <td>-</td>
    </tr>
  </tbody></table>

## 约束说明

- lambd 必须 >= 0，否则算子报错
- 仅支持浮点类型：FLOAT16、FLOAT32、BFLOAT16
- 输入张量支持任意维度（ND格式）
- NaN输入将直接透传为NaN输出

## 调用说明

<table><thead>
  <tr>
    <th>调用方式</th>
    <th>调用样例</th>
    <th>说明</th>
  </tr></thead>
<tbody>
  <tr>
    <td>aclnn调用</td>
    <td><a href="./examples/test_aclnn_soft_shrink.cpp">test_aclnn_soft_shrink</a></td>
    <td rowspan="2">参见<a href="../../docs/zh/invocation/quick_op_invocation.md">算子调用</a>完成算子编译和验证。</td>
  </tr>
  <tr>
    <td>图模式调用</td>
    <td><a href="./examples/test_geir_soft_shrink.cpp">test_geir_soft_shrink</a></td>
  </tr>
</tbody></table>
