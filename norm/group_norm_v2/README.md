# GroupNormV2

## 产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------------------------- | :------: |
|  <term>Ascend 950PR&950DT系列产品</term>                   |     √     |
|  <term>Atlas A3系列产品</term>   |     √    |
|  <term>Atlas A2系列产品</term>    |     √   |
|  <term>Atlas 200I/500 A2推理产品</term>    |     ×    |
|  <term>Atlas推理系列产品</term>    |     ×    |
|  <term>Atlas训练系列产品</term>    |     √    |

> 说明：本版本构建注册的AI Core配置为ascend950、ascend350、ascend960dt、ascend960pr，上表产品档位与构建配置的对应关系以实际构建产物为准。

## 功能说明

- 算子功能：计算输入x的组归一化结果out，均值meanOut，以及标准差的倒数rstdOut。

- 计算公式：
  - **GroupNorm：**
  记 $E[x] = \bar{x}$代表$x$的均值，$Var[x] = \frac{1}{n} * \sum_{i=1}^n(x_i - E[x])^2$代表$x$的方差，则

  $$
  \left\{
  \begin{array} {rcl}
  y& &= \frac{x - E[x]}{\sqrt{Var[x] + eps}} * \gamma + \beta \\
  mean& &= E[x]\\
  rstd& &= \frac{1}{\sqrt{Var[x] + eps}}\\
  \end{array}
  \right.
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
      <td>out计算公式中的x。</td>
      <td>FLOAT16、FLOAT、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>gamma</td>
      <td>输入</td>
      <td>out计算公式中的gamma。必选输入，不支持缺省；须为1维，长度等于x的第2维（channel）大小。</td>
      <td>FLOAT16、FLOAT、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>beta</td>
      <td>输入</td>
      <td>out计算公式中的beta。必选输入，不支持缺省；须为1维，长度等于x的第2维（channel）大小。</td>
      <td>FLOAT16、FLOAT、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>num_groups</td>
      <td>属性</td>
      <td>将x的第2维（channel）分为num_groups组，num_groups须大于0且能整除channel。</td>
      <td>INT64</td>
      <td>-</td>
    </tr>
     <tr>
      <td>data_format</td>
      <td>可选属性</td>
      <td>输入数据格式。保留属性，当前实现不生效，默认值为"NHWC"；算子仅支持ND格式。</td>
      <td>STRING</td>
      <td>-</td>
    </tr>
    <tr>
      <td>eps</td>
      <td>可选属性</td>
      <td>out和rstdOut计算公式中的eps值，默认值为0.00001f，取值须大于等于0。</td>
      <td>FLOAT32</td>
      <td>-</td>
    </tr>
    <tr>
      <td>is_training</td>
      <td>可选属性</td>
      <td>标记是否训练场景，true表示训练场景，false表示推理场景，默认值为true。当前实现不区分训练与推理，均使用当前batch的统计量计算，该属性不改变计算结果。</td>
      <td>BOOL</td>
      <td>-</td>
    </tr>
    <tr>
      <td>y</td>
      <td>输出</td>
      <td>输出张量。</td>
      <td>FLOAT16、FLOAT、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>mean</td>
      <td>输出</td>
      <td>mean输出张量，shape为(num_groups*N,)，N为x的第1维大小。</td>
      <td>FLOAT16、FLOAT、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>rstd</td>
      <td>输出</td>
      <td>rstd输出张量（标准差的倒数），shape为(num_groups*N,)，N为x的第1维大小。</td>
      <td>FLOAT16、FLOAT、BFLOAT16</td>
      <td>ND</td>
    </tr>
  </tbody></table>

## 约束说明

- `x`的维度数须大于等于2，且各维大小须大于0；不支持0尺寸维（空Tensor）。不满足时在Host Tiling阶段校验失败并返回`GRAPH_FAILED`。
- `x`的第2维（channel）须能被`num_groups`整除。
- `gamma`、`beta`为必选输入，不支持缺省；缺省时Host Tiling阶段判空失败并返回`GRAPH_FAILED`。两者的shape须为1维且长度等于`x`的第2维（channel）大小。
- `gamma`、`beta`的数据类型须一致，且与`x`的数据类型相同；当`x`为FLOAT16或BFLOAT16时，`gamma`、`beta`支持FLOAT32混合精度，即(x, gamma, beta)的合法组合为(FLOAT16, FLOAT32, FLOAT32)、(BFLOAT16, FLOAT32, FLOAT32)及三者同dtype。
- 当`x`为FLOAT32时，每组通道数（channel/num_groups）须为8的整数倍；当`x`为FLOAT16或BFLOAT16时，每组通道数须为16的整数倍。
- 动态shape：OpDef中DynamicShapeSupportFlag与DynamicRankSupportFlag为true。`x`的shape含-1表示该维大小未知，此时InferShape将mean/rstd推断为(-1,)；`x`的shape为-2表示rank未知，此时InferShape将mean/rstd推断为(-2,)。上述标记仅在InferShape阶段透传，Host Tiling阶段仍要求各维大小大于0，含未知维时由框架按实际shape重跑。
- `eps`须大于等于0，不支持负值。
- 算子各校验在Host Tiling阶段执行，失败时返回`GRAPH_FAILED`，并输出`OP_LOGE_FOR_INVALID_SHAPE`/`OP_LOGE_FOR_INVALID_DTYPE`/`OP_LOGE_FOR_INVALID_VALUE`/`OP_LOGE_FOR_INVALID_SHAPEDIM`等诊断文本，文本中包含参数名、实际取值和期望条件。

## 调用说明

| 调用方式   | 样例代码           | 说明                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| 图模式调用 | [test_geir_group_norm_v2](./examples/test_geir_group_norm_v2.cpp)   | 通过[算子IR](./op_graph/group_norm_v2_proto.h)构图方式调用GroupNormV2算子。 |
