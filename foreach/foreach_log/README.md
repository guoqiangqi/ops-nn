# ForeachLog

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

- 算子功能：对张量列表执行逐元素自然对数运算（ln(x)）。
- 计算公式：

  $$
  x = [{x_0}, {x_1}, ... {x_{n-1}}]\\
  y = [{y_0}, {y_1}, ... {y_{n-1}}]\\
  $$

  $$
  {\rm y}_i = {\rm log}_e(x_i) (i=0,1,...n-1)
  $$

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
      <td>x</td>
      <td>输入</td>
      <td>表示按元素以e为底做对数函数运算的输入张量列表，对应公式中的`x`。该参数中所有Tensor的数据类型保持一致。</td>
      <td>FLOAT32、FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y</td>
      <td>输出</td>
      <td>表示按元素以e为底做对数函数运算的输出张量列表，对应公式中的`y`。数据类型和数据格式与入参`x`的数据类型和数据格式一致，shape size大于等于入参`x`的shape size。该参数中所有Tensor的数据类型保持一致。</td>
      <td>FLOAT32、FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
  </tbody></table>

- <term>Kirin X90处理器系列产品</term>、<term>Kirin 9030处理器系列产品</term>：不支持BFLOAT16。

## 约束说明

- `x`、`y` 均为必选参数，缺失时构图失败。
- Tensor 维度不超过 8。
- 输入、输出支持非连续 Tensor：aclnn 接口内部先转换为连续 Tensor 再计算，输出结果再回写原 Tensor；图模式构图时请保证输入为连续 Tensor。
- 输入/输出张量列表的成员个数必须一致；单个 TensorList 最多 256 个成员。超过 256 个成员时不同产品处理不同：Ascend 950 系列产品在 tiling 阶段直接返回失败；Atlas A2/A3 系列、Kirin X90/9030 产品只处理前 256 个成员，多余成员被忽略（其对应输出不会被写入）。
- 支持空 Tensor（含零个元素的 Tensor）；成员数为 0 的空 TensorList 在 aclnn 接口直接返回成功、workspaceSize 为 0。
- 图模式下输入支持未知维（-1）或未知秩（-2），由框架在图编译/执行前具体化；aclnn 接口要求调用时形状已确定（各维为非负整数）。未具体化的负维输入不受支持：Ascend 950 系列产品在 tiling 阶段返回失败；其余产品请确保构图前形状已具体化。

## 调用说明

| 调用方式   | 样例代码           | 说明                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| aclnn接口  | [test_aclnn_foreach_log](examples/test_aclnn_foreach_log.cpp) | 通过[aclnnForeachLog](docs/aclnnForeachLog.md)接口方式调用ForeachLog算子。 |
| 图模式 | -  | 通过[算子IR](op_graph/foreach_log_proto.h)构图方式调用ForeachLog算子。         |
