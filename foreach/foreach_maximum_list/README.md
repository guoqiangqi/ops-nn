# ForeachMaximumList

## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
|  <term>Ascend 950PR&950DT系列产品</term>   |     √    |
|  <term>Atlas A3系列产品</term>   |     √    |
|  <term>Atlas A2系列产品</term>     |     √    |
|  <term>Atlas 200I/500 A2推理产品</term>    |     ×    |
|  <term>Atlas推理系列产品</term>    |     ×    |
|  <term>Atlas训练系列产品</term>    |     ×    |
|  <term>Kirin X90处理器系列产品</term> | √ |
|  <term>Kirin 9030处理器系列产品</term> | √ |

## 功能说明

- 算子功能：对张量列表x1和张量列表x2执行逐元素比较，计算每个元素对应的最大值。
- 计算公式：

  $$
  x1 = [{x1_0}, {x1_1}, ... {x1_{n-1}}], x2 = [{x2_0}, {x2_1}, ... {x2_{n-1}}]\\
  y = [{y_0}, {y_1}, ... {y_{n-1}}]\\
  $$

  $$
  {\rm y}_i = \max(x1_i, x2_i) (i=0,1,...n-1)
  $$

- 特殊值语义：A5（arch35）实现为 NaN 传播，即 x1、x2 中任一元素为 NaN 时输出对应元素为 NaN；+0 与 -0 视为相等，此时输出取 x2 对应元素。A2/A3 使用内建 Max 指令，特殊值以平台实现为准。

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
      <td>x1</td>
      <td>输入</td>
      <td>表示取最大值运算的第一个输入张量列表，对应公式中的`x1`。shape与入参`x2`的shape一致。该参数中所有Tensor的数据类型保持一致。</td>
      <td>FLOAT32、FLOAT16、INT32、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>x2</td>
      <td>输入</td>
      <td>表示取最大值运算的第二个输入张量列表，对应公式中的`x2`。数据类型、数据格式和shape与入参`x1`的数据类型、数据格式和shape一致。该参数中所有Tensor的数据类型保持一致。</td>
      <td>FLOAT32、FLOAT16、INT32、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y</td>
      <td>输出</td>
      <td>表示取最大值运算的输出张量列表，对应公式中的`y`。数据类型和数据格式与入参`x1`的数据类型和数据格式一致，成员数与逐成员shape均与入参`x1`一致。该参数中所有Tensor的数据类型保持一致。</td>
      <td>FLOAT32、FLOAT16、INT32、BFLOAT16</td>
      <td>ND</td>
    </tr>
  </tbody></table>

- <term>Kirin X90处理器系列产品</term>、<term>Kirin 9030处理器系列产品</term>：不支持BFLOAT16。

## 约束说明

- 输出支持非连续Tensor（内部先连续化计算，再回写输出）。
- 数据格式仅支持 ND 等公开格式，不支持私有格式（FRACTAL_NZ、FRACTAL_Z 等），否则第一段接口返回参数错误。
- x1、x2、y 三个张量列表的成员数必须相等，且逐个成员的 shape、数据类型、数据格式必须一致。
- 单个张量列表的成员数不超过 256；超出时 Tiling 返回失败。
- 支持空 Tensor：shape 中含 0 的成员按逐元素计算，输出 shape 与输入一致。
- 成员 Tensor 的维度范围为 0~8 维，超过 8 维返回参数错误。
- Kernel 侧（图模式直连 Tiling）负向用例的拒绝以 Tiling/图执行失败为准，不保证与 aclnn 相同的精确错误码。
- -1/-2 动态维：ascend950 已注册动态 shape/rank，InferShape 按输入原样传播（维度 -1 表示未知长度，秩 -2 表示未知秩，输出对应维度/秩随输入）；Tiling 以运行期实际 shape 计算，不做拒绝。

## 调用说明

| 调用方式   | 样例代码           | 说明                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| aclnn API  | [test_aclnn_foreach_maximum_list](examples/test_aclnn_foreach_maximum_list.cpp) | 通过[aclnnForeachMaximumList](docs/aclnnForeachMaximumList.md)接口方式调用ForeachMaximumList算子。 |
| GE图模式 | -  | 通过[算子IR](op_graph/foreach_maximum_list_proto.h)构图方式调用ForeachMaximumList算子。         |
