# HardSigmoid

## 贡献说明

| 贡献者      | 贡献算子 | 贡献时间       | 贡献内容     |
|----------|------|------------|----------|
| CANN-BOT SIMT | hard_sigmoid | 2026/04/25 | 新增hard_sigmoid算子 |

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

- 算子功能：HardSigmoid 是一种分段线性激活函数，是标准 Sigmoid 函数的分段线性近似，将输入张量中的每个元素映射到 [0, 1] 区间。

- 计算公式：

$$
\text{HardSigmoid}(x) = \frac{\min(\max(x + 3, 0), 6)}{6}
$$

等价于：

$$
\text{HardSigmoid}(x) = \text{clamp}(x \times \alpha + \beta, 0, 1)
$$

其中 $\alpha = \frac{1}{6} \approx 0.16666666$，$\beta = 0.5$。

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
      <td>输入张量，待进行HardSigmoid计算的输入。</td>
      <td>FLOAT、FLOAT16、INT32、BF16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>output_y</td>
      <td>输出</td>
      <td>输出张量，HardSigmoid计算结果，shape与输入相同。</td>
      <td>FLOAT、FLOAT16、BF16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>alpha</td>
      <td>属性</td>
      <td>线性部分的斜率，默认值为1/6。</td>
      <td>Float</td>
      <td>-</td>
    </tr>
    <tr>
      <td>beta</td>
      <td>属性</td>
      <td>线性部分的偏移，默认值为0.5。</td>
      <td>Float</td>
      <td>-</td>
    </tr>
  </tbody></table>

## 约束说明

- 输入INT32类型时，输出自动提升为FLOAT32类型。
- 输入为空张量（numel=0）时，返回空张量，shape和dtype不变。
- 输入为NaN时，NaN会自然传播。
- 输入为+Inf时输出1.0，输入为-Inf时输出0.0。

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
    <td><a href="./examples/test_aclnn_hard_sigmoid.cpp">test_aclnn_hard_sigmoid</a></td>
    <td rowspan="2">参见<a href="../../docs/zh/invocation/quick_op_invocation.md">算子调用</a>完成算子编译和验证。</td>
  </tr>
  <tr>
    <td>图模式调用</td>
    <td><a href="./examples/test_geir_hard_sigmoid.cpp">test_geir_hard_sigmoid</a></td>
  </tr>
</tbody>
</table>
