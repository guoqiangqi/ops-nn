# RmsNormDynamicQuant

## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
|  <term>Ascend 950PR/Ascend 950DT</term>   |     ×    |
|  <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>   |     √    |
|  <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>     |     √    |
|  <term>Atlas 200I/500 A2 推理产品</term>    |     ×    |
|  <term>Atlas 推理系列产品</term>    |     ×    |
|  <term>Atlas 训练系列产品</term>    |     ×    |
|  <term>Kirin X90 处理器系列产品</term>       |     ×    |
|  <term>Kirin 9030 处理器系列产品</term> | × |

## 功能说明

- 算子功能：RmsNorm算子是大模型常用的归一化操作，相比LayerNorm算子，其去掉了减去均值的部分。DynamicQuant算子则是为输入张量进行对称动态量化的算子。RmsNormDynamicQuant算子将RmsNorm归一化和DynamicQuant动态量化融合起来，减少搬入搬出操作。

- 计算公式：

  $$
  y = \operatorname{RmsNorm}(x)=\frac{x}{\operatorname{Rms}(\mathbf{x})}\cdot gamma + beta, \quad \text { where } \operatorname{Rms}(\mathbf{x})=\sqrt{\frac{1}{n} \sum_{i=1}^n x_i^2+epsilon}
  $$

  $$
  input1 =\begin{cases}
    y\cdot smoothScale1 & \ \ smoothScale1\ != null \\
    y & \ \  smoothScale1\ = null
    \end{cases}
  $$

  $$
  input2 =\begin{cases}
    y\cdot smoothScale2 & \ \ smoothScale2\ != null  \\
    y & \ \ smoothScale2\ = null
    \end{cases}
  $$

  $$
  scale1Out=\begin{cases}
    row\_max(abs(input1))/max\_val & outputMask[0]=True\ ||\ outputMask\ = null \\
    无效输出 & outputMask[0]=False
    \end{cases}
  $$

  $$
  y1Out=\begin{cases}
    round(input1/scale1Out) & outputMask[0]=True\ ||\ outputMask\ = null \\
    无效输出 & outputMask[0]=False
    \end{cases}
  $$

  $$
  scale2Out=\begin{cases}
    row\_max(abs(input2))/max\_val & outputMask[1]=True\ ||\ (outputMask\ = null\ \&\ smoothScale1\ != null\ \&\ smoothScale2\ != null) \\
    无效输出 & outputMask[1]=False\ ||\ (outputMask\ = null\ \&\ (smoothScale1\ = null\ ||\ smoothScale2\ = null))
    \end{cases}
  $$

  $$
  y2Out=\begin{cases}
    round(input2/scale2Out) & outputMask[1]=True\ ||\ (outputMask\ = null\ \&\ smoothScale1\ != null\ \&\ smoothScale2\ != null)\\
    无效输出 & outputMask[1]=False\ ||\ (outputMask\ = null\ \&\ (smoothScale1\ = null\ ||\ smoothScale2\ = null))
    \end{cases}
  $$

  公式中的row\_max代表每行求最大值。max\_val在INT8时为127，在INT4时为7。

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
      <td>表示标准化过程中的源数据张量。公式中的`x`。</td>
      <td>FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>gamma</td>
      <td>输入</td>
      <td>表示标准化过程中的权重张量，公式中的`gamma`。shape需要与x最后一维一致。</td>
      <td>FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>smooth_scale1</td>
      <td>可选输入</td>
      <td>表示量化过程中得到y1使用的smoothScale张量，公式中的`smoothScale1`。</td>
      <td>FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>smooth_scale2</td>
      <td>可选输入</td>
      <td>表示量化过程中得到y2使用的smoothScale张量，公式中的`smoothScale2`。</td>
      <td>FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>beta</td>
      <td>可选输入</td>
      <td>表示标准化过程中的偏置项，公式中的`beta`。shape和dtype需要与`gamma`一致。</td>
      <td>FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>epsilon</td>
      <td>可选属性</td>
      <td><ul><li>用于防止除0错误，公式中的`epsilon`。</li><li>默认值为1e-6。</li></ul></td>
      <td>FLOAT32</td>
      <td>-</td>
    </tr>
    <tr>
      <td>output_mask</td>
      <td>可选属性</td>
      <td><ul><li>表示输出的掩码，公式中的`outputMask`。只支持空指针，或者长度为2的数组。</li><li>默认值为nullptr。</li></ul></td>
      <td>LISTBOOL</td>
      <td>-</td>
    </tr>
    <tr>
      <td>dst_type</td>
      <td>可选属性</td>
      <td><ul><li>表示输出y1和y2的数据类型枚举值。</li><li>默认值为DT_INT8。</li></ul></td>
      <td>INT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>y1</td>
      <td>输出</td>
      <td>表示第一路量化输出Tensor，公式中的`y1Out`。shape与`x`一致。</td>
      <td>INT8、HIFLOAT8、FLOAT8_E5M2、FLOAT8_E4M3FN、INT4</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y2</td>
      <td>输出</td>
      <td>表示第二路量化输出Tensor，公式中的`y2Out`。smooth_scale2存在时shape与x一致，不存在时为{1}。</td>
      <td>INT8、HIFLOAT8、FLOAT8_E5M2、FLOAT8_E4M3FN、INT4</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>scale1</td>
      <td>输出</td>
      <td>第一路量化的scale输出，公式中的`scale1Out`。shape为x去掉最后一维。</td>
      <td>FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>scale2</td>
      <td>输出</td>
      <td>第二路量化的scale输出，公式中的`scale2Out`。smooth_scale2存在时shape与scale1一致，不存在时为{1}。</td>
      <td>FLOAT32</td>
      <td>ND</td>
    </tr>
  </tbody></table>

  - <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>、<term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>：

    输出参数`y1`、`y2`的数据类型仅支持INT8、INT4。

## 约束说明

- 输入`gamma`的维度必须为1维，且其shape必须与输入`x`的最后一维一致，dtype需与x一致。

- 可选输入`smooth_scale1`、`smooth_scale2`和`beta`的shape需要与`gamma`的shape保持一致，dtype需与x一致。

- 当output_mask不为空时，若output_mask[0]为True，参数smooth_scale1必须有值；若output_mask[1]为True，参数smooth_scale2必须有值。

- 当output_mask为空且参数smooth_scale2有值时，参数smooth_scale1必须也有值。

- 输出`y1`的shape与x相同；输出`y2`的shape在smooth_scale2存在时与x相同，不存在时为{1}。

- 输出scale1的shape为x去掉最后一维后的shape；输出scale2的shape在smooth_scale2存在时与scale1相同，不存在时为{1}。

- 输出`y1`和`y2`的dtype必须相同，由`dst_type`属性指定。

- 属性`epsilon`必须大于0。

- <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>、<term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>：输出`y1`、`y2`仅支持INT8和INT4。

## 调用说明

| 调用方式   | 样例代码           | 说明                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| aclnn接口  | [test_aclnn_rms_norm_dynamic_quant](examples/test_aclnn_rms_norm_dynamic_quant.cpp) | 通过[aclnnRmsNormDynamicQuant](docs/aclnnRmsNormDynamicQuant.md)接口方式调用RmsNormDynamicQuant算子。 |
| 图模式 | -  | 通过[算子IR](op_graph/rms_norm_dynamic_quant_proto.h)构图方式调用RmsNormDynamicQuant算子。         |
