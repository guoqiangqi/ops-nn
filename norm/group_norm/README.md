# GroupNorm

## 产品支持情况

| 产品 | 是否支持 |
| :--- | :---: |
| <term>Ascend 950PR/Ascend 950DT</term> | √ |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term> | √ |
| <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term> | √ |
| <term>Atlas 200I/500 A2 推理产品</term> | × |
| <term>Atlas 推理系列产品</term> | √ |
| <term>Atlas 训练系列产品</term> | √ |

## 功能说明

- 算子功能：将输入 Tensor 的 channel 维划分为若干组，在每个样本的每个组内计算均值和
  总体方差，再执行归一化和逐 channel 仿射变换。GroupNorm 不依赖 batch 维统计量，适合
  batch size 较小的训练和推理场景。
- 输入布局：输入按 `(N, C, *)` 解释，`*` 表示 0 个或多个空间维。空间维在计算时展平。
- 计算公式：设 group 数为 `G`，每组元素数为 `M=(C/G)*product(*)`。对第 `n` 个样本、
  第 `g` 个组，有：

  $$
  mean_{n,g}=\frac{1}{M}\sum_{i=1}^{M}x_i
  $$

  $$
  var_{n,g}=\frac{1}{M}\sum_{i=1}^{M}(x_i-mean_{n,g})^2
  $$

  $$
  rstd_{n,g}=\frac{1}{\sqrt{var_{n,g}+eps}}
  $$

  $$
  y_{n,c,*}=(x_{n,c,*}-mean_{n,g})\times rstd_{n,g}\times gamma_c+beta_c
  $$

## 参数说明

<table style="table-layout: fixed; width: 100%"><colgroup>
<col style="width: 13%">
<col style="width: 13%">
<col style="width: 28%">
<col style="width: 25%">
<col style="width: 14%">
<col style="width: 7%">
</colgroup>
<thead>
  <tr>
    <th>参数名</th>
    <th>输入/输出/属性</th>
    <th>描述</th>
    <th>使用说明</th>
    <th>数据类型</th>
    <th>数据格式</th>
  </tr>
</thead>
<tbody>
  <tr>
    <td>x</td>
    <td>输入</td>
    <td>待归一化的输入，对应公式中的<code>x</code>。</td>
    <td>shape为<code>(N, C, *)</code>，维度为2-8。</td>
    <td>FLOAT32、FLOAT16、BFLOAT16</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>gamma</td>
    <td>可选输入</td>
    <td>逐channel缩放参数，对应公式中的<code>gamma</code>。</td>
    <td>一维Tensor，元素数量为C。aclnn接口传入空指针时按全1处理。</td>
    <td>FLOAT32、FLOAT16、BFLOAT16</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>beta</td>
    <td>可选输入</td>
    <td>逐channel偏移参数，对应公式中的<code>beta</code>。</td>
    <td>一维Tensor，元素数量为C。aclnn接口传入空指针时按全0处理。</td>
    <td>FLOAT32、FLOAT16、BFLOAT16</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>num_groups</td>
    <td>必选属性</td>
    <td>channel维的分组数量，对应公式中的<code>G</code>。</td>
    <td>取值大于0，且C必须可以被num_groups整除。</td>
    <td>INT</td>
    <td>-</td>
  </tr>
  <tr>
    <td>data_format</td>
    <td>可选属性</td>
    <td>数据格式标识。</td>
    <td>默认值为<code>NHWC</code>。当前为保留属性，不改变按<code>(N, C, *)</code>解释输入的计算逻辑。</td>
    <td>STRING</td>
    <td>-</td>
  </tr>
  <tr>
    <td>eps</td>
    <td>可选属性</td>
    <td>加到方差上的数值稳定项，对应公式中的<code>eps</code>。</td>
    <td>默认值为<code>1e-5</code>。aclnn接口要求取值大于0。</td>
    <td>FLOAT</td>
    <td>-</td>
  </tr>
  <tr>
    <td>is_training</td>
    <td>可选属性</td>
    <td>训练模式标识。</td>
    <td>默认值为<code>true</code>。当前为保留属性，计算始终使用本次输入的统计量。</td>
    <td>BOOL</td>
    <td>-</td>
  </tr>
  <tr>
    <td>y</td>
    <td>输出</td>
    <td>归一化和仿射变换结果，对应公式中的<code>y</code>。</td>
    <td>shape和数据类型与x相同。</td>
    <td>FLOAT32、FLOAT16、BFLOAT16</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>mean</td>
    <td>输出</td>
    <td>每个样本、每个组的均值。</td>
    <td>shape为<code>(N, num_groups)</code>，数据类型与x相同。</td>
    <td>FLOAT32、FLOAT16、BFLOAT16</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>rstd</td>
    <td>输出</td>
    <td>每个样本、每个组的标准差倒数。</td>
    <td>shape为<code>(N, num_groups)</code>，数据类型与x相同。</td>
    <td>FLOAT32、FLOAT16、BFLOAT16</td>
    <td>ND</td>
  </tr>
</tbody>
</table>

- <term>Ascend 950PR/Ascend 950DT</term>图模式支持以下 mixed affine 组合：x为FLOAT16或
  BFLOAT16时，gamma和beta可为FLOAT32，输出数据类型仍与x相同。
- aclnn接口要求self、非空gamma、非空beta和三个输出的数据类型相同。
- <term>Atlas 训练系列产品</term>、<term>Atlas 推理系列产品</term>不支持BFLOAT16。

## 约束说明

- `x`按`(N, C, *)`解释，`C`必须可以被`num_groups`整除。
- gamma和beta不为空时必须为一维，元素数量为C，且二者数据类型相同。
- aclnn接口支持空Tensor。self为空时，y为空，mean输出0，rstd输出NaN。
- aclnn接口支持非连续Tensor，会在内部完成连续化和输出回写。
- aclnn接口支持ND、NCL、NCHW、NCDHW格式，不支持私有格式、NHWC、HWCN和NDHWC格式。
- GroupNorm始终使用当前输入的统计量，不维护训练阶段的running mean或running variance。
- aclnnGroupNorm默认确定性实现。

## 调用说明

| 调用方式 | 样例代码 | 说明 |
| --- | --- | --- |
| aclnn接口 | [test_aclnn_GroupNorm](examples/test_aclnn_GroupNorm.cpp) | 通过[aclnnGroupNorm](docs/aclnnGroupNorm.md)接口调用GroupNorm算子。 |
| 图模式 | - | 通过[算子IR](op_graph/group_norm_proto.h)构图调用GroupNorm算子。 |
