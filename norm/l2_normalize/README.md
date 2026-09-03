# L2Normalize

## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
|  <term>Ascend 950PR/Ascend 950DT</term>   |     √    |
|  <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>   |     ×    |
|  <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>     |     ×    |
|  <term>Atlas 200I/500 A2 推理产品</term>    |     ×    |
|  <term>Atlas 推理系列产品</term>     |     ×    |
|  <term>Atlas 训练系列产品</term>    |     ×    |

## 功能说明

- 算子功能：沿属性`axis`指定的一个或多个维度对输入执行L2归一化。单输入`x`，单输出`y`。

- 计算公式（`axis`为归一化轴集合，负轴按输入rank转正，多轴归约保留归约维以便广播）：

  先沿`axis`计算平方和：

  $$
  s=\sum_{axis}x^2\quad(\mathrm{keepdims}=\mathrm{true})
  $$

  再以`eps`作为平方和的逐元素下限取平方根作为分母，对输入归一化：

  $$
  y=\frac{x}{\sqrt{\max(s,\ eps)}}
  $$

  其中`eps`位于开方内部（先`max`后`sqrt`）；当`axis`为空列表（默认值`{}`）时不执行归约，此时$s=x^2$，即对每个元素做逐元素归一化。

- 数值路径：`x`为FLOAT16时，中间的平方、归约、下限、开方和除法以FLOAT32执行，输出转回FLOAT16；`x`为FLOAT32时全程FLOAT32。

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
      <td>表示待归一化的输入，对应公式中的`x`。</td>
      <td>FLOAT16、FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y</td>
      <td>输出</td>
      <td>表示归一化结果，对应公式中的`y`。shape与数据类型与入参`x`一致。</td>
      <td>FLOAT16、FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>axis</td>
      <td>属性</td>
      <td>表示归一化轴，支持一个或多个轴，负轴取值范围为[-`x`.dim(), `x`.dim()-1]。空列表`{}`表示不归约（默认值）。</td>
      <td>LIST_INT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>eps</td>
      <td>属性</td>
      <td>表示平方和的下限，位于开方内部，默认值为1e-4。</td>
      <td>FLOAT</td>
      <td>-</td>
    </tr>
  </tbody></table>

## 约束说明

- 输入`x`为ND格式、rank 1-8的Tensor；仅支持FLOAT16、FLOAT32，输出`y`的shape与数据类型与`x`一致。
- `x`为空Tensor（任一维为0）时调用成功，`y`为同shape的空Tensor。
- 输入含NaN或±Inf时不做拦截，按浮点路径传播：归约分组内含NaN或±Inf时，该分组输出为NaN。
- `eps`不做值域校验，按浮点路径计算：`eps`为NaN时输出为NaN；`eps`为+Inf时有限值输入输出为0；`eps`为-Inf时正常归一化；`eps`为0且平方和为0时输出为NaN（0/0）。

## 调用说明

| 调用方式   | 样例代码           | 说明                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| 图模式 | [test_geir_l2_normalize](examples/test_geir_l2_normalize.cpp) | 通过[算子IR](op_graph/l2_normalize_proto.h)构图方式调用L2Normalize算子。 |

本算子不提供aclnn接口（不存在`aclnnL2Normalize`），仅支持GE IR构图后经registry invoke调用。
