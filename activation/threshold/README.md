# Threshold

## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
|  <term>Ascend 950PR&950DT系列产品</term>   |     √    |
|  <term>Atlas A3系列产品</term>   |     √    |
|  <term>Atlas A2系列产品</term>     |     √    |
|  <term>Atlas 200I/500 A2推理产品</term>    |     ×    |
|  <term>Atlas推理系列产品</term>     |     ×    |
|  <term>Atlas训练系列产品</term>    |     √    |

> [!NOTE]说明
> Atlas训练系列产品不支持BFLOAT16数据类型。本算子目录交付的两条调用通路（图模式与aclnn接口）功能语义不同，详见[功能说明](#功能说明)；aclnn接口的产品与数据类型支持情况详见[《aclnnThreshold&aclnnInplaceThreshold》](./docs/aclnnThreshold&aclnnInplaceThreshold.md)。

## 功能说明

- 算子功能：对输入x进行阈值操作。当x中的elements大于threshold时，返回1；否则，返回0。

- 计算公式：

$$
y = (x > threshold) \; ? \; 1 : 0
$$

> [!NOTE]说明
> 本算子目录交付两条语义不同的调用通路：
> - 图模式（算子IR，REG_OP(Threshold)）：即本节所述二值化语义，threshold为属性（FLOAT，默认0.0），输入输出仅支持FLOAT、FLOAT16、BFLOAT16。
> - aclnn接口（aclnnThreshold/aclnnInplaceThreshold）：语义为 out = (x > threshold) ? x : value，threshold与value为两个标量输入（必选，无默认值），支持BFLOAT16、FLOAT16、FLOAT32、INT32、INT8、UINT8、INT16、INT64（Atlas训练系列不支持BFLOAT16），由ThresholdV2算子承接实现，详见[《aclnnThreshold&aclnnInplaceThreshold》](./docs/aclnnThreshold&aclnnInplaceThreshold.md)。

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
      <td>待进行threshold计算的入参，公式中的x。</td>
      <td>FLOAT、FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y</td>
      <td>输出</td>
      <td>threshold计算后的出参，公式中的y。</td>
      <td>FLOAT、FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>threshold</td>
      <td>属性</td>
      <td>阈值，x中大于此值的元素输出1，否则输出0。默认值为0.0。</td>
      <td>FLOAT</td>
      <td>-</td>
    </tr>
  </tbody></table>

## 约束说明

以下约束适用于图模式（REG_OP(Threshold)）算子；aclnn接口的约束详见[《aclnnThreshold&aclnnInplaceThreshold》](./docs/aclnnThreshold&aclnnInplaceThreshold.md)。

- 输入输出为任意维度张量（ND格式）。
- 输入输出数据类型必须一致。
- 输出值为离散值（0.0或1.0），与Golden结果bit-exact一致。
- NaN输入输出0.0（NaN 与任意值比较恒为False）。
- +Inf输入输出1.0（+Inf > threshold 恒为True）。
- -Inf输入输出0.0（-Inf > threshold 恒为False）。
- 支持动态shape：输入shape可含-1（未知维度）或-2（未知rank）标记，输出shape与输入一致（标记原样传播）。
- 上述约束及参数说明中的数据类型、数据格式由框架在构图与编译阶段校验；算子资料不声明独立的参数校验拒绝错误码，直接调用算子kernel入口时不承诺上述约束的拒绝行为。

## 调用说明

| 调用方式 | 调用样例                                                                   | 说明                                                             |
|--------------|------------------------------------------------------------------------|----------------------------------------------------------------|
| aclnn调用 | [test_aclnn_threshold](./examples/test_aclnn_threshold.cpp) | 通过[aclnnThreshold&aclnnInplaceThreshold](./docs/aclnnThreshold&aclnnInplaceThreshold.md)接口方式调用，其语义为out = (x > threshold) ? x : value（经ThresholdV2算子承接），与本README图模式算子的二值化语义不同。    |
| aclnn调用 | [test_aclnn_inplace_threshold](./examples/test_aclnn_inplace_threshold.cpp) | 通过[aclnnThreshold&aclnnInplaceThreshold](./docs/aclnnThreshold&aclnnInplaceThreshold.md)接口方式调用（结果写回输入张量），其语义为out = (x > threshold) ? x : value（经ThresholdV2算子承接），与本README图模式算子的二值化语义不同。    |
| 图模式调用 | [test_geir_threshold](./examples/test_geir_threshold.cpp)   | 通过<a href="op_graph/threshold_relu_proto.h">算子IR</a>构图方式调用Threshold算子。 |
