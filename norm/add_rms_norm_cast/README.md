# AddRmsNormCast

## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
|  <term>Ascend 950PR&950DT系列产品</term>   |     √    |
|  <term>Atlas A3系列产品</term>   |     √    |
|  <term>Atlas A2系列产品</term>     |     √    |
|  <term>Atlas 200I/500 A2推理产品</term>    |     ×    |
|  <term>Atlas推理系列产品</term>    |     ×    |
|  <term>Atlas训练系列产品</term>    |     ×    |
|  <term>KirinX90处理器系列产品</term> | √ |
|  <term>Kirin9030处理器系列产品</term> | √ |

## 功能说明

- 算子功能：RmsNorm算子是大模型常用的归一化操作，AddRmsNormCast算子将AddRmsNorm后的Cast算子融合起来，减少搬入搬出操作。
- 计算公式：

  $$
  x_i=float(x1_{i})+float(x2_{i})
  $$

  $$
  y_1=\operatorname{RmsNorm}(x_i)=\frac{x_i}{\operatorname{Rms}(\mathbf{x})} g_i, \quad \text { where } \operatorname{Rms}(\mathbf{x})=\sqrt{\frac{1}{n} \sum_{i=1}^n x_i^2+eps}
  $$

  $$
  y_2=cast(y_1)
  $$

  其中`x`、`y1`的计算使用FLOAT32精度，`y2`由`y1`转换得到。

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
      <td>需要归一化的原始数据输入，公式中的输入`x1`。</td>
      <td>FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>x2</td>
      <td>输入</td>
      <td>需要归一化的原始数据输入，公式中的输入`x2`。</td>
      <td>FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>gamma</td>
      <td>输入</td>
      <td>数据缩放因子，公式中的输入`g`。shape需要与`x1`后几维保持一致，后几维为x1需要norm的维度。</td>
      <td>FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>epsilon</td>
      <td>可选属性</td>
      <td><ul><li>添加到分母中的值，以确保数值稳定，用于防止除0错误，对应公式中的eps。</li><li>默认值为1e-6。</li></ul></td>
      <td>FLOAT32</td>
      <td>-</td>
    </tr>
    <tr>
      <td>y1</td>
      <td>输出</td>
      <td>归一化后经过类型转换的输出数据，公式中的输出`y1`。</td>
      <td>FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y2</td>
      <td>输出</td>
      <td>归一化后的输出数据，公式中的输出`y2`。</td>
      <td>FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>rstd</td>
      <td>输出</td>
      <td>x的标准差的倒数，即公式中`Rms(x)`的倒数。</td>
      <td>FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>x</td>
      <td>输出</td>
      <td>归一化的数据和，公式中的输出`x`。</td>
      <td>FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
  </tbody></table>

- <term>KirinX90处理器系列产品</term>、<term>Kirin9030处理器系列产品</term>：x1、x2、gamma、y2和x的数据类型不支持BFLOAT16。

## 约束说明

- 维度与shape：
  - `x1`、`x2`、`gamma`的维度数须在[1, 8]范围内，且`x1`的维度数须大于等于`gamma`的维度数；`x1`、`x2`、`y1`、`y2`、`x`的维度数须一致。
  - `y1`、`y2`、`x`的shape须与`x1`一致；`gamma`的shape须与`x1`的后几维（需要归一化的维度）一致；`rstd`的非归一化维与`x1`一致，归一化维为1。
  - 各参数shape中每一维大小都不大于INT32的最大值2147483647；<term>Atlas A3系列产品</term>、<term>Atlas A2系列产品</term>下非归一化维元素总数与归一化维元素总数均不大于UINT32的最大值4294967295。
- 数据类型：`x1`、`x2`、`gamma`的数据类型必须一致，`y2`、`x`的数据类型与输入一致；`y1`、`rstd`固定为FLOAT32。不支持混合数据类型输入组合。
- `epsilon`须大于等于0，负值在Host Tiling阶段校验失败并返回`GRAPH_FAILED`。
- 空Tensor：<term>Ascend 950PR&950DT系列产品</term>支持空进空出（非归一化维元素总数为0）与空归约（非归一化维元素总数大于0且归一化维元素总数为0，此时`y1`、`y2`、`x`为空Tensor，`rstd`为NaN）；<term>Atlas A3系列产品</term>、<term>Atlas A2系列产品</term>不支持空归约。
- 动态shape：<term>Ascend 950PR&950DT系列产品</term>注册DynamicShapeSupportFlag与DynamicRankSupportFlag，支持动态shape与动态rank；shape含-1表示该维大小未知，-2表示rank未知，标记在InferShape阶段透传，运行时由框架按实际shape重跑Tiling。
- 非连续Tensor：输入支持非连续Tensor（OpDef声明AutoContiguous，由框架自动连续化）；输出不支持非连续Tensor。
- Cast链路：本算子只提供AddRmsNorm与Cast融合的图算子原型，未提供Cast链路的图插件或能力声明，图模式下的Cast通路按图框架的通用Cast处理。
- 拒绝阶段：数据类型组合由图OpDef校验，rank/shape关系由InferShape与Host Tiling校验，`epsilon`由Host Tiling校验；校验失败返回`GRAPH_FAILED`并输出`OP_LOGE_FOR_INVALID_*`诊断文本，文本中包含参数名、实际取值与期望条件。
- 边界值：当输入为Inf时，`x`输出为Inf，`rstd`输出为0，`y1`、`y2`输出为NaN；当输入为NaN时，输出为NaN。
- 确定性计算：默认确定性实现。

## 调用说明

| 调用方式   | 样例代码           | 说明                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| aclnn接口  | [test_aclnn_add_rms_norm_cast](examples/test_aclnn_add_rms_norm_cast.cpp) | 通过[aclnnAddRmsNormCast](docs/aclnnAddRmsNormCast.md)接口方式调用AddRmsNormCast算子。 |
| 图模式 | -  | 通过[算子IR](op_graph/add_rms_norm_cast_proto.h)构图方式调用AddRmsNormCast算子。         |
