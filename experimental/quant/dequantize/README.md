# Dequantize

## 产品支持情况

| 产品 | 是否支持 |
| :----------------------------------------- | :------:|
| <term>Ascend 950PR/Ascend 950DT</term> | √ |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term> | × |
| <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term> | × |
| <term>Atlas 200I/500 A2 推理产品</term> | × |
| <term>Atlas 推理系列产品</term> | × |
| <term>Atlas 训练系列产品</term> | × |

## 功能说明

- 算子功能：将量化后的整型输入tensor反量化为浮点输出tensor。支持三种反量化模式：MIN_COMBINED、MIN_FIRST和SCALED。
- 计算公式：

  **MIN_COMBINED模式**（mode=0）：

  对于有符号类型（int8/int32）：

  $$
  in\_float = cast(in) + 2^{num\_bits - 1}
  $$

  对于无符号类型（uint8）：

  $$
  in\_float = cast(in)
  $$

  统一计算：

  $$
  out = min\_range + in\_float \times \frac{max\_range - min\_range}{2^{num\_bits} - 1}
  $$

  **MIN_FIRST模式**（mode=1）：

  基础计算与MIN_COMBINED相同。对于8bit类型（int8/uint8），额外进行偏移校正：

  $$
  least\_quantize = -round\left(min\_range \times \frac{2^8 - 1}{max\_range - min\_range}\right)
  $$

  $$
  offset = min\_range + least\_quantize \times \frac{max\_range - min\_range}{2^8 - 1}
  $$

  $$
  result = base\_result - offset
  $$

  对于int32类型，MIN_FIRST与MIN_COMBINED计算结果相同（无偏移校正）。

  **SCALED模式**（mode=2）：

  对于有符号类型（int8/int32）：

  $$
  s = \frac{2 \times max\_range}{2 \times (2^{num\_bits-1} - 1)}
  $$

  对于无符号类型（uint8）：

  $$
  s = \frac{max\_range}{2^{num\_bits} - 1}
  $$

  统一计算：

  $$
  out = cast(in) \times s
  $$

  其中`num_bits = sizeof(T) × 8`，int8/uint8为8，int32为32。

## 参数说明

<table style="table-layout: fixed; width: 1576px"><colgroup>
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
  </tr></thead>
<tbody>
  <tr>
    <td>x</td>
    <td>输入</td>
    <td>量化后的整型输入tensor。shape需要和minRange/maxRange满足broadcast关系。</td>
    <td>INT8、UINT8、INT32</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>min_range</td>
    <td>输入</td>
    <td>量化最小范围。SCALED模式下不参与计算。shape必须与maxRange相同。</td>
    <td>FLOAT</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>max_range</td>
    <td>输入</td>
    <td>量化最大范围。shape必须与minRange相同。</td>
    <td>FLOAT</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>mode</td>
    <td>属性</td>
    <td><ul><li>反量化模式。0=MIN_COMBINED，1=MIN_FIRST，2=SCALED。</li><li>默认值为0。</li></ul></td>
    <td>INT</td>
    <td>-</td>
  </tr>
  <tr>
    <td>y</td>
    <td>输出</td>
    <td>反量化后的浮点输出tensor。shape为x与range broadcast后的结果shape。</td>
    <td>FLOAT</td>
    <td>ND</td>
  </tr>
</tbody></table>

## 约束说明

- aclnnDequantize默认确定性实现。
- <term>Ascend 950PR/Ascend 950DT</term>：x仅支持INT8、UINT8、INT32数据类型；minRange和maxRange仅支持FLOAT数据类型；y仅支持FLOAT数据类型。
- SCALED模式（mode=2）下，minRange不参与计算，但其shape仍需与maxRange相同。
- 输入x的rank范围为0-8维。
- minRange和maxRange的shape必须相同，且与x的shape满足numpy广播规则。

## 调用说明

<table><thead>
  <tr>
    <th>调用方式</th>
    <th>调用样例</th>
    <th>说明</th>
  </tr></thead>
<tbody>
  <tr>
    <td>aclnn调用</td>
    <td><a href="./examples/test_aclnn_dequantize.cpp">test_aclnn_dequantize</a></td>
    <td rowspan="2">参见<a href="./examples/run.sh">编译与运行脚本</a>完成算子编译和验证。</td>
  </tr>
  <tr>
    <td>图模式调用</td>
    <td><a href="./examples/test_geir_dequantize.cpp">test_geir_dequantize</a></td>
  </tr>
</tbody></table>
