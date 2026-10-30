# ForeachCosh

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

- 算子功能：按元素进行双曲余弦函数运算。
- 计算公式：

  $$
  x = [{x_0}, {x_1}, ... {x_{n-1}}]\\
  y = [{y_0}, {y_1}, ... {y_{n-1}}]\\
  $$

  $$
  {\rm y}_i = \cosh(x_i) (i=0,1,...n-1)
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
      <td>表示进行双曲余弦函数运算的输入张量列表，对应公式中的`x`。该参数中所有Tensor的数据类型保持一致。</td>
      <td>FLOAT32、FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y</td>
      <td>输出</td>
      <td>表示进行双曲余弦函数运算的输出张量列表，对应公式中的`y`。数据类型和数据格式与入参`x`的数据类型和数据格式一致，`x` 与 `y` 的列表成员数量必须相等，逐成员shape需与入参`x`对应成员shape完全相等。该参数中所有Tensor的数据类型保持一致。</td>
      <td>FLOAT32、FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
  </tbody></table>

- <term>Kirin X90处理器系列产品</term>、<term>Kirin 9030处理器系列产品</term>：不支持BFLOAT16。

## 约束说明

- 输出支持非连续Tensor（实现会先连续化输出，计算后回写到调用者的原始输出张量）。
- 维度：`x` 与 `y` 中每个 Tensor 支持 0-8 维；超过 8 维时在 Tiling 阶段返回失败。
- TensorList 成员上限为 256：Ascend 950PR/950DT 系列产品在 Tiling 阶段对超过 256 的成员返回失败；Atlas A3/A2、Kirin X90/9030 当前只处理前 256 个成员，超出成员不参与计算、不回写输出，接口不保证返回失败。
- 空 TensorList（成员数量为 0）视为无操作：接口成功返回且不写入输出。
- 容量与视图：未对单成员的元素数/字节数设额外上限，受设备内存与 UB 容量约束；Kernel 按成员元素逐元素访问，不依赖额外对齐。零 stride、非零 storage offset、storage 大小大于逻辑 shape 的视图未定义额外语义。

## 调用说明

| 调用方式   | 样例代码           | 说明                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| aclnn API  | [test_aclnn_foreach_cosh](examples/test_aclnn_foreach_cosh.cpp) | 通过[aclnnForeachCosh](docs/aclnnForeachCosh.md)接口方式调用ForeachCosh算子。 |
| GE图模式 | -  | 通过[算子IR](op_graph/foreach_cosh_proto.h)构图方式调用ForeachCosh算子。         |
