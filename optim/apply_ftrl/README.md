# ApplyFtrl

## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
|  <term>Ascend 950PR&950DT系列产品</term>   |     √    |
|  <term>Atlas A3系列产品</term>  |     √    |
|  <term>Atlas A2系列产品</term>     |     √    |
|  <term>Atlas 200I/500 A2推理产品</term>    |     ×    |
|  <term>Atlas推理系列产品</term>     |     √    |
|  <term>Atlas训练系列产品</term>    |     √    |

## 功能说明

- 算子功能：根据Ftrl-proximal方案更新变量"var"。

- 计算公式：

  $$
  accum\_new = accum + grad \times grad
  $$

  $$
  linear = linear + grad - \frac{accum\_new^{-lr\_power} - accum^{-lr\_power}}{lr} \times var
  $$

  $$
  quadratic = \frac{accum\_new^{-lr\_power}}{lr} + 2 \times l2
  $$

  - 若 $|linear| > l1$:

    $$
    var = \frac{sign(linear) \times l1 - linear}{quadratic}
    $$

  - 否则:

    $$
    var = 0.0
    $$

  $$
  accum = accum\_new
  $$

## 参数说明

<table style="undefined;table-layout: fixed; width: 980px"><colgroup>
<col style="width: 100px">
<col style="width: 150px">
<col style="width: 260px">
<col style="width: 240px">
<col style="width: 110px">
<col style="width: 120px">
</colgroup>
<thead>
    <tr>
    <th>参数名</th>
    <th>输入/输出/属性</th>
    <th>描述</th>
    <th>数据类型</th>
    <th>维度</th>
    <th>数据格式</th>
    </tr></thead>
<tbody>
    <tr>
    <td>var</td>
    <td>输入（Ref，原地更新）</td>
    <td>待更新的参数张量，应来自Variable。var既是输入也是输出：计算完成后更新值原地写回输入内存。</td>
    <td>BFLOAT16、FLOAT16、FLOAT</td>
    <td>0~8</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>accum</td>
    <td>输入（Ref，原地更新）</td>
    <td>梯度累积值，应来自Variable，要求各元素≥0。更新值原地写回输入内存。</td>
    <td>BFLOAT16、FLOAT16、FLOAT</td>
    <td>0~8</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>linear</td>
    <td>输入（Ref，原地更新）</td>
    <td>校正项，应来自Variable。更新值原地写回输入内存。</td>
    <td>BFLOAT16、FLOAT16、FLOAT</td>
    <td>0~8</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>grad</td>
    <td>输入</td>
    <td>梯度张量。</td>
    <td>BFLOAT16、FLOAT16、FLOAT</td>
    <td>0~8</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>lr</td>
    <td>输入</td>
    <td>缩放因子，标量（0维张量或元素数为1的张量），要求≠0。</td>
    <td>BFLOAT16、FLOAT16、FLOAT</td>
    <td>0或1</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>l1</td>
    <td>输入</td>
    <td>L1正则化系数，标量（0维张量或元素数为1的张量），要求≥0。</td>
    <td>BFLOAT16、FLOAT16、FLOAT</td>
    <td>0或1</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>l2</td>
    <td>输入</td>
    <td>L2正则化系数，标量（0维张量或元素数为1的张量），要求≥0。</td>
    <td>BFLOAT16、FLOAT16、FLOAT</td>
    <td>0或1</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>lr_power</td>
    <td>输入</td>
    <td>缩放因子的幂次，标量（0维张量或元素数为1的张量），需使accum^(-lr_power)可计算（推荐取≤0）。</td>
    <td>BFLOAT16、FLOAT16、FLOAT</td>
    <td>0或1</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>use_locking</td>
    <td>属性</td>
    <td>是否使用锁机制保护更新操作，默认为False。仅支持False；该属性在当前Ascend实现中不生效（不改变计算行为），仅作为图模式接口的兼容性声明保留。</td>
    <td>Bool</td>
    <td>-</td>
    <td>-</td>
    </tr>
    <tr>
    <td>var</td>
    <td>输出（Ref，原地更新）</td>
    <td>更新后的参数张量。输出与输入var为同一内存：输出形状与数据类型和输入var一致。var/accum/linear三个张量的更新值均原地写回各自输入内存。</td>
    <td>BFLOAT16、FLOAT16、FLOAT</td>
    <td>0~8</td>
    <td>ND</td>
    </tr>
</tbody></table>

## 约束说明

- 形状与类型：var、accum、linear、grad四个张量必须具有相同的形状和数据类型；lr、l1、l2、lr_power须与var具有相同的数据类型。
- 标量形态：lr、l1、l2、lr_power须为0维（0-D）张量或元素数为1的张量；元素数为0（空张量）或元素数不为1的输入将被拒绝。
- 维度与秩：输入/输出均为ND格式，张量维度（rank）支持0~8，rank大于8的输入将被拒绝。
- 动态形状：支持动态维度标记-1（该维度未知）与未知秩标记-2（秩未知），由算子声明的动态形状与动态秩能力使能。
- 数据格式：仅支持ND格式；非ND逻辑格式的输入不在支持域内，其行为无保证。
- 取值范围：lr要求≠0；accum各元素要求≥0；l1、l2要求≥0；lr_power需使accum^(-lr_power)可计算（推荐取≤0，如-0.5）。
- 空输入：var支持空张量（元素数为0）：此时更新为空操作，输出为同形状、同数据类型的空张量。
- 非有限值与极值：输入包含inf、nan等非有限值时，输出按IEEE浮点语义传播，不保证精度；接近数据类型表示上限的极值输入可能因中间计算溢出产生精度损失。精度保证仅针对有限常规值域内的输入。
- 容量：本算子未声明显式的元素数或字节容量上限；实际规模受GE引擎边界（单个维度不超过2^31-1）与设备内存限制约束。
- 错误码：输入缺失或为空（EZ0004）、标量形态不合法（EZ0009）、accum/linear/grad与var形状不一致（EZ0010）、dtype不在支持域（EZ0019）、dtype与var不一致（EZ0021）、Tiling失败（EZ1008）、InferShape失败（EZ1014）时算子报错并拒绝执行；其余未在上文定义的错误码均为未定义行为，以执行日志为准。

## 调用说明

| 调用方式 | 样例代码 | 说明 |
| -------------- | -------------- | -------------- |
| GE图模式调用 | [test_geir_apply_ftrl.cpp](examples/test_geir_apply_ftrl.cpp) | 通过[算子IR](op_graph/apply_ftrl_proto.h)构图方式调用ApplyFtrl算子。 |

本算子op_host以`ACLNNTYPE aclnn_inner`方式注册，不对外提供aclnn API调用方式，仅支持GE图模式调用。
