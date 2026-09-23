# DuaQuantizeAddLayerNorm

## 产品支持情况

| 产品 | 是否支持 |
| :--- | :---: |
| <term>Ascend 950PR/Ascend 950DT</term> | √ |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term> | √ |
| <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term> | √ |
| <term>Atlas 200I/500 A2 推理产品</term> | × |
| <term>Atlas 推理系列产品</term> | × |
| <term>Atlas 训练系列产品</term> | × |
| <term>Kirin X90 处理器系列产品</term> | × |
| <term>Kirin 9030 处理器系列产品</term> | × |

## 功能说明

- 算子功能：DuaQuantizeAddLayerNorm是一个融合算子，把加法、层归一化（Layer Normalization）与双路量化合并为一次计算。算子先求出`x1 + x2 + bias`，再对结果沿最后一维做层归一化，最后把归一化结果按两组缩放因子与偏移量分别量化，得到两个整型输出；同时可选输出未归一化的加法结果。

- 计算公式：

  $$
  x = x1 + x2 + bias
  $$

  $$
  rstd = {{1}\over\sqrt {Var(x)+epsilon}}
  $$

  $$
  norm\_out = (x-\bar{x}) * rstd * gamma + beta
  $$

  - 当axis=-65535时：

    $$
    y1 = round(norm\_out * scales1)+zero\_points1
    $$

    $$
    y2 = round(norm\_out * scales2)+zero\_points2
    $$

  - 当axis≠-65535时：

    $$
    y1 = round(norm\_out/scales1)+zero\_points1
    $$

    $$
    y2 = round(norm\_out/scales2)+zero\_points2
    $$

  其中，`\bar{x}`表示均值，`Var(x)`表示方差，均沿最后一维在算子内部计算得到；两路量化结果在写出前先按`[-128, 127]`饱和再转成INT8。

## 参数说明

<table style="table-layout: fixed; width: 1576px">
<colgroup>
<col style="width: 170px">
<col style="width: 170px">
<col style="width: 200px">
<col style="width: 200px">
<col style="width: 170px">
</colgroup>
<thead>
<tr>
<th>参数名</th>
<th>输入/输出/属性</th>
<th>描述</th>
<th>数据类型</th>
<th>数据格式</th>
</tr>
</thead>
<tbody>
<tr>
<td>x1</td>
<td>输入</td>
<td>加法计算的第一个加数，对应公式中的`x1`。</td>
<td>FLOAT32、FLOAT16、BFLOAT16</td>
<td>ND</td>
</tr>
<tr>
<td>x2</td>
<td>输入</td>
<td>加法计算的第二个加数，对应公式中的`x2`。</td>
<td>FLOAT32、FLOAT16、BFLOAT16</td>
<td>ND</td>
</tr>
<tr>
<td>gamma</td>
<td>输入</td>
<td>归一化计算的权重，对应公式中的`gamma`。</td>
<td>FLOAT32、FLOAT16、BFLOAT16</td>
<td>ND</td>
</tr>
<tr>
<td>beta</td>
<td>输入</td>
<td>归一化计算的偏移量，对应公式中的`beta`。</td>
<td>FLOAT32、FLOAT16、BFLOAT16</td>
<td>ND</td>
</tr>
<tr>
<td>bias</td>
<td>输入</td>
<td>加法计算的偏置，对应公式中的`bias`。</td>
<td>FLOAT32、FLOAT16、BFLOAT16</td>
<td>ND</td>
</tr>
<tr>
<td>scales1</td>
<td>输入</td>
<td>第一路量化的缩放因子，对应公式中的`scales1`。</td>
<td>FLOAT32、FLOAT16、BFLOAT16</td>
<td>ND</td>
</tr>
<tr>
<td>scales2</td>
<td>输入</td>
<td>第二路量化的缩放因子，对应公式中的`scales2`。</td>
<td>FLOAT32、FLOAT16、BFLOAT16</td>
<td>ND</td>
</tr>
<tr>
<td>zero_points1</td>
<td>可选输入</td>
<td>第一路量化的偏移量，对应公式中的`zero_points1`；缺省时按0处理。</td>
<td>FLOAT32、FLOAT16、BFLOAT16</td>
<td>ND</td>
</tr>
<tr>
<td>zero_points2</td>
<td>可选输入</td>
<td>第二路量化的偏移量，对应公式中的`zero_points2`；缺省时按0处理。</td>
<td>FLOAT32、FLOAT16、BFLOAT16</td>
<td>ND</td>
</tr>
<tr>
<td>dtype</td>
<td>属性</td>
<td>量化输出的数据类型标识，对应算子IR属性`dtype`，无默认值；当前实现不校验该属性取值，y1、y2固定为INT8。</td>
<td>INT</td>
<td>-</td>
</tr>
<tr>
<td>axis</td>
<td>可选属性</td>
<td>表示静态量化处理scale的方法是乘法或除法，axis取-65535时使用乘法，取其他值时使用除法，默认值为-1。</td>
<td>INT</td>
<td>-</td>
</tr>
<tr>
<td>epsilon</td>
<td>可选属性</td>
<td>添加到方差分母中的值，用于保证数值稳定，对应公式中的`epsilon`，默认值为1e-5。</td>
<td>FLOAT</td>
<td>-</td>
</tr>
<tr>
<td>additional_output</td>
<td>可选属性</td>
<td>表示是否输出未归一化的加法结果，默认值为false；当前实现无论该属性取何值均写出x。</td>
<td>BOOL</td>
<td>-</td>
</tr>
<tr>
<td>y1</td>
<td>输出</td>
<td>第一路量化结果，对应公式中的`y1`。</td>
<td>INT8</td>
<td>ND</td>
</tr>
<tr>
<td>y2</td>
<td>输出</td>
<td>第二路量化结果，对应公式中的`y2`。</td>
<td>INT8</td>
<td>ND</td>
</tr>
<tr>
<td>x</td>
<td>输出</td>
<td>未归一化的加法结果，对应公式中的`x`，数据类型与x1一致。</td>
<td>FLOAT32、FLOAT16、BFLOAT16</td>
<td>ND</td>
</tr>
</tbody>
</table>

- 各产品支持数据类型说明：

  | x1/x2/gamma/beta/bias/scales1/scales2/zero_points1/zero_points2/x数据类型 | y1/y2数据类型 |
  | -------- | -------- |
  | FLOAT32 | INT8 |
  | FLOAT16 | INT8 |
  | BFLOAT16 | INT8 |

## 约束说明

- 数据类型组合：x1、x2、gamma、beta、bias、scales1、scales2、zero_points1、zero_points2必须取同一种数据类型，不支持跨类型混合；x的数据类型与x1一致。
- 数据格式支持：ND。
- 归一化维度为输入张量的最后一维，gamma、beta、bias、scales1、scales2、zero_points1、zero_points2为一维张量，长度必须等于最后一维的长度。
- x1、x2、y1、y2、x的shape必须完全一致。
- 输入张量的rank取值范围为1-8，rank为0的标量输入被拒收。
- epsilon必须大于0，否则算子报错拒收。
- 支持空Tensor：当前导维（除最后一维外的各维乘积）为0时，算子不执行任何计算与搬运，直接返回。最后一维必须大于0，最后一维为0时算子报错拒收。
- 未支持类型说明：不支持DOUBLE；y1、y2仅支持INT8，不支持UINT8、INT32。
- 溢出与特殊值：y1、y2为整型输出，量化结果越界时按`[-128, 127]`饱和后输出；Inf、NaN等特殊值会原样传播到浮点输出x。

## 调用说明

| 调用方式 | 样例代码 | 说明 |
| ---------------- | --------------------------- | --------------------------------------------------- |
| aclnn API | [test_aclnn_dua_quantize_add_layer_norm](examples/test_aclnn_dua_quantize_add_layer_norm.cpp) | 通过[aclnnDuaQuantizeAddLayerNorm](docs/aclnnDuaQuantizeAddLayerNorm.md)接口调用DuaQuantizeAddLayerNorm算子。 |
| GE图模式 | [test_geir_dua_quantize_add_layer_norm](examples/test_geir_dua_quantize_add_layer_norm.cpp) | 通过[算子IR](op_graph/dua_quantize_add_layer_norm_proto.h)构图方式调用DuaQuantizeAddLayerNorm算子。 |
