# SwiGlu

## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
|  <term>Ascend 950PR&950DT系列产品</term>   |     √    |
|  <term>Atlas A3系列产品</term>   |     √    |
|  <term>Atlas A2系列产品</term>     |     √    |
|  <term>Atlas 200I/500 A2推理产品</term>    |     ×    |
|  <term>Atlas推理系列产品</term>     |     √    |
|  <term>Atlas训练系列产品</term>    |     ×    |
|  <term>kirin X90处理器系列产品</term>    |     √    |
|  <term>Kirin 9030处理器系列产品</term>    |     √    |

## 功能说明

- 接口功能：Swish门控线性单元激活函数，实现x的SwiGlu计算。

- 计算公式：

  <p style="text-align: center">
  out<sub>i</sub> = SwiGlu(x<sub>i</sub>)=Swish(A<sub>i</sub>)*B<sub>i</sub>
  </p>
  对于 dim 之前各维的每个索引，从 dim 起将剩余各维展平。A 和 B 分别取展平序列的前半段和后半段。

  图模式推导输出形状时，若切分轴长度为偶数，将该轴长度减半并保留其余维度。若为奇数，将从该轴起的各维合并为一维，长度取展平后元素数的一半。例如，输入形状为 `(2, 3, 4)` 且 `dim=1` 时，输出形状为 `(2, 6)`。

## 参数说明

<table style="undefined;table-layout: fixed; width: 970px"><colgroup>
  <col style="width: 181px">
  <col style="width: 144px">
  <col style="width: 273px">
  <col style="width: 256px">
  <col style="width: 116px">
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
      <td>公式中的输入x。</td>
      <td>BFLOAT16、FLOAT16、FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>dim</td>
      <td>可选属性</td>
      <td><ul><li>开始展平的维度序号，从该维起的各维长度之积必须为偶数。</li><li>取值范围为[-x.dim(), x.dim()-1]，默认值为 -1（最后一维）。</li></ul></td>
      <td>INT64</td>
      <td>-</td>
    </tr>
    <tr>
      <td>out</td>
      <td>输出</td>
      <td>公式中的out<sub>i</sub>。</td>
      <td>BFLOAT16、FLOAT16、FLOAT32</td>
      <td>ND</td>
    </tr>
  </tbody></table>

- <term>Atlas推理系列产品</term>：数据类型支持FLOAT16、FLOAT32。
- <term>kirin X90处理器系列产品</term>、<term>Kirin 9030处理器系列产品</term>：不支持BFLOAT16。

## 约束说明

无

## 调用说明

| 调用方式 | 调用样例                                                                   | 说明                                                             |
|--------------|------------------------------------------------------------------------|----------------------------------------------------------------|
| aclnn调用 | [test_aclnn_swi_glu](./examples/test_aclnn_swi_glu.cpp) | 通过[aclnnSwiGlu](./docs/aclnnSwiGlu.md)接口方式调用SwiGlu算子。    |
| 图模式调用 | -   | 通过[算子IR](./op_graph/swi_glu_proto.h)构图方式调用SwiGlu算子。 |
