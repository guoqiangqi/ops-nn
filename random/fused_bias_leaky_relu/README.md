# FusedBiasLeakyRelu

## 贡献说明

| 贡献者      | 贡献算子 | 贡献时间       | 贡献内容     |
|----------|------|------------|----------|
| CANN-BOT SIMT | fused_bias_leaky_relu | 2026/04/18 | 新增fused_bias_leaky_relu算子 |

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

- 算子功能：融合操作，包括偏置加法、Leaky ReLU激活和缩放乘法。

- 计算公式：

设 temp = x + bias

当 temp >= 0 时:
    y = temp * scale

当 temp < 0 时:
    y = temp * negative_slope * scale

等价公式：

$$
y = (x + bias) \times scale \times (1 \text{ if } (x + bias) \geq 0 \text{ else } negative\_slope)
$$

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
      <td>x</td>
      <td>输入</td>
      <td>输入张量，公式中的x。shape必须与bias相同。</td>
      <td>FLOAT、FLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>bias</td>
      <td>输入</td>
      <td>偏置张量，公式中的bias。shape必须与x相同。</td>
      <td>FLOAT、FLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>scale</td>
      <td>属性</td>
      <td>缩放因子，应用于所有激活后的元素。</td>
      <td>FLOAT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>negative_slope</td>
      <td>属性</td>
      <td>Leaky ReLU的负斜率，控制负值部分的衰减程度。</td>
      <td>FLOAT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>y</td>
      <td>输出</td>
      <td>输出张量，公式中的y。shape和dtype与输入x相同。</td>
      <td>FLOAT、FLOAT16</td>
      <td>ND</td>
    </tr>
  </tbody></table>

## 约束说明

- 输入x和bias的shape必须完全一致，否则运行时报错。
- 支持的数据类型为FLOAT和FLOAT16。
- scale和negative_slope为FLOAT32类型的属性。
- 对于FLOAT16输入，中间计算在FLOAT32精度下进行，最终结果转换回FLOAT16。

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
    <td><a href="./examples/test_aclnn_fused_bias_leaky_relu.cpp">test_aclnn_fused_bias_leaky_relu</a></td>
    <td rowspan="2">参见<a href="../../docs/zh/invocation/quick_op_invocation.md">算子调用</a>完成算子编译和验证。</td>
  </tr>
  <tr>
    <td>图模式调用</td>
    <td><a href="./examples/test_geir_fused_bias_leaky_relu.cpp">test_geir_fused_bias_leaky_relu</a></td>
  </tr>
</tbody>
</table>