# aclnnDequantize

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

- 接口功能：将量化后的整型张量反量化为浮点张量。支持三种反量化模式：MIN_COMBINED、MIN_FIRST、SCALED。
- 计算公式：

  根据 `mode` 参数选择不同的反量化模式：

  **MIN_COMBINED 模式（mode="MIN_COMBINED"）**：

  $$
  num\_bits = sizeof(T) \times 8
  $$

  $$
  in\_float_i = \begin{cases} float(x_i) + 2^{num\_bits-1}, & T \in \{int8, int32\} \\ float(x_i), & T = uint8 \end{cases}
  $$

  $$
  y_i = min\_range + in\_float_i \times \frac{max\_range - min\_range}{2^{num\_bits} - 1}
  $$

  **MIN_FIRST 模式（mode="MIN_FIRST"）**：

  $$
  res\_tmp_i = min\_range + in\_float_i \times \frac{max\_range - min\_range}{2^{num\_bits} - 1}
  $$

  $$
  least\_quantize = -round\left(min\_range \times \frac{2^8 - 1}{max\_range - min\_range}\right)
  $$

  $$
  offset = min\_range + least\_quantize \times \frac{max\_range - min\_range}{2^8 - 1}
  $$

  $$
  y_i = res\_tmp_i - offset
  $$

  **SCALED 模式（mode="SCALED"）**：

  $$
  s = \begin{cases} \frac{2.0 \times max\_range}{2^{num\_bits-1} - 1 - (-(2^{num\_bits-1} - 1))}, & T \in \{int8, int32\} \\ \frac{1.0 \times max\_range}{2^{num\_bits} - 1}, & T = uint8 \end{cases}
  $$

  $$
  y_i = float(x_i) \times s
  $$

  其中 `T` 为输入数据类型，`num_bits` 为数据类型的位宽。

## 函数原型

```cpp
aclnnStatus aclnnDequantizeGetWorkspaceSize(
  const aclTensor  *x,
  const aclTensor  *minRange,
  const aclTensor  *maxRange,
  const char       *mode,
  aclTensor        *y,
  uint64_t         *workspaceSize,
  aclOpExecutor   **executor)
```

```cpp
aclnnStatus aclnnDequantize(
  void           *workspace,
  uint64_t        workspaceSize,
  aclOpExecutor  *executor,
  aclrtStream     stream)
```

## aclnnDequantizeGetWorkspaceSize

- **参数说明**

  <table style="table-layout: fixed; width: 1500px"><colgroup>
  <col style="width: 180px">
  <col style="width: 120px">
  <col style="width: 300px">
  <col style="width: 350px">
  <col style="width: 250px">
  <col style="width: 100px">
  <col style="width: 100px">
  <col style="width: 100px">
  </colgroup>
  <thead>
    <tr>
      <th>参数名</th>
      <th>输入/输出</th>
      <th>描述</th>
      <th>使用说明</th>
      <th>数据类型</th>
      <th>数据格式</th>
      <th>维度(shape)</th>
      <th>非连续Tensor</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>x（aclTensor*）</td>
      <td>输入</td>
      <td>量化输入张量，对应公式中x。</td>
      <td><ul><li>支持空Tensor。</li><li>数据类型仅支持INT8、UINT8、INT32。</li></ul></td>
      <td>INT8、UINT8、INT32</td>
      <td>ND</td>
      <td>0-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>minRange（aclTensor*）</td>
      <td>输入</td>
      <td>量化范围最小值，对应公式中min_range。</td>
      <td><ul><li>不支持空Tensor。</li><li>shape需与x的shape兼容（经broadcast到x的shape）。</li></ul></td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>0-8</td>
      <td>×</td>
    </tr>
    <tr>
      <td>maxRange（aclTensor*）</td>
      <td>输入</td>
      <td>量化范围最大值，对应公式中max_range。</td>
      <td><ul><li>不支持空Tensor。</li><li>shape需与x的shape兼容（经broadcast到x的shape）。</li></ul></td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>0-8</td>
      <td>×</td>
    </tr>
    <tr>
      <td>mode（const char*）</td>
      <td>输入</td>
      <td>反量化模式。"MIN_COMBINED"表示MIN_COMBINED模式，"MIN_FIRST"表示MIN_FIRST模式，"SCALED"表示SCALED模式。</td>
      <td><ul><li>取值范围："MIN_COMBINED"、"MIN_FIRST"、"SCALED"。</li><li>默认值为"MIN_COMBINED"。</li></ul></td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>y（aclTensor*）</td>
      <td>输出</td>
      <td>反量化输出张量，对应公式中y。</td>
      <td><ul><li>不支持空Tensor。</li><li>数据类型必须为FLOAT。</li><li>shape必须与x相同。</li></ul></td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>0-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>workspaceSize（uint64_t*）</td>
      <td>输出</td>
      <td>返回需要在Device侧申请的workspace大小。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>executor（aclOpExecutor**）</td>
      <td>输出</td>
      <td>返回op执行器，包含了算子计算流程。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
  </tbody></table>

- **返回值**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/context/aclnn返回码.md)。

  第一段接口完成入参校验，出现以下场景时报错：

  <table style="table-layout: fixed; width: 1000px"><colgroup>
  <col style="width: 300px">
  <col style="width: 150px">
  <col style="width: 550px">
  </colgroup>
  <thead>
    <tr>
      <th>返回值</th>
      <th>错误码</th>
      <th>描述</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>ACLNN_ERR_PARAM_NULLPTR</td>
      <td>161001</td>
      <td>x、minRange、maxRange、y存在空指针。</td>
    </tr>
    <tr>
      <td rowspan="4">ACLNN_ERR_PARAM_INVALID</td>
      <td rowspan="4">161002</td>
      <td>x的数据类型不在INT8、UINT8、INT32范围内。</td>
    </tr>
    <tr>
      <td>minRange或maxRange的数据类型不是FLOAT。</td>
    </tr>
    <tr>
      <td>y的数据类型不是FLOAT。</td>
    </tr>
    <tr>
      <td>mode的取值不在"MIN_COMBINED"、"MIN_FIRST"、"SCALED"范围内。</td>
    </tr>
    <tr>
      <td>ACLNN_ERR_PARAM_INVALID</td>
      <td>161002</td>
      <td>x的shape维度不在0-8范围内，或y的shape与x不一致。</td>
    </tr>
  </tbody></table>

## aclnnDequantize

- **参数说明**

  <table style="table-layout: fixed; width: 1000px"><colgroup>
  <col style="width: 180px">
  <col style="width: 120px">
  <col style="width: 700px">
  </colgroup>
  <thead>
    <tr><th>参数名</th><th>输入/输出</th><th>描述</th></tr>
  </thead>
  <tbody>
    <tr><td>workspace</td><td>输入</td><td>在Device侧申请的workspace内存地址。</td></tr>
    <tr><td>workspaceSize</td><td>输入</td><td>在Device侧申请的workspace大小，由第一段接口aclnnDequantizeGetWorkspaceSize获取。</td></tr>
    <tr><td>executor</td><td>输入</td><td>op执行器，包含了算子计算流程。</td></tr>
    <tr><td>stream</td><td>输入</td><td>指定执行任务的Stream。</td></tr>
  </tbody></table>

- **返回值**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/context/aclnn返回码.md)。

## 约束说明

- aclnnDequantize默认确定性实现。
- MIN_COMBINED和MIN_FIRST模式要求`max_range > min_range`，即`max_range - min_range`不能为0。
- SCALED模式要求`max_range > 0`。
- <term>Ascend 950PR/Ascend 950DT</term>：仅支持D（DAV_3510）架构。

## 调用示例

示例代码如下，仅供参考，具体编译和执行过程请参考[编译与运行样例](../../../docs/context/编译与运行样例.md)。

```Cpp
// 调用示例占位，待开发阶段代码完成后补充
```
