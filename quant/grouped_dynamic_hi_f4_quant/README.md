# GroupedDynamicHiF4Quant

## 产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 950PR&950DT系列产品</term>                       |    ×     |
| <term>Atlas A3系列产品</term>                                 |    ×     |
| <term>Atlas A2系列产品</term>                                 |    ×     |
| <term>Atlas 200I/500 A2推理产品</term>                        |    ×     |
| <term>Atlas推理系列产品</term>                                |    ×     |
| <term>Atlas训练系列产品</term>                                |    ×     |

## 功能说明

- 算子功能：根据传入的分组索引对输入张量进行分组的HiF4（HiFloat4）动态量化。每个group内按64个元素为一组（Block），计算三层缩放因子Ea、Eb、Ec，将输入量化为S1P2格式的HiFloat4元素。

- 计算公式：

  将输入x在第0维上按group_index分组，每个group内按64个元素为一组（Block），计算该组的三层缩放因子Ea、Eb、Ec：

  1. 每4个元素取最大绝对值：
  $$
  max\_per4 = \max_{i \in [1,4]} |x_i|
  $$

  2. 每8个元素取最大绝对值（由两个max_per4归约）：
  $$
  max\_per8 = \max(max\_per4_a, max\_per4_b)
  $$

  3. 每64个元素取最大绝对值（由8个max_per8归约），得到Block Scale（Ea，E6M2格式）：
  $$
  Ea = cast\_to\_e6m2(max\_per8_{max} \times \frac{1}{7})
  $$

  4. 得到Sub-block Scale（Eb，E1M0格式，8元素共享）：
  $$
  Eb = \begin{cases} 1, & max\_per8 / Ea \ge 4 \\ 0.5, & \text{其它} \end{cases}
  $$

  5. 得到Micro-block Scale（Ec，E1M0格式，4元素共享）：
  $$
  Ec = \begin{cases} 1, & max\_per4 \times Eb / Ea \ge 2 \\ 0.5, & \text{其它} \end{cases}
  $$

  6. 最终量化输出：
  $$
  P_i = cast\_to\_hif4(x_i \times Ec \times Eb \times (1/Ea))
  $$

  量化后的$P_i$按对应的$x_i$位置组成输出y，Ea、Eb、Ec按三层拼接打包后按对应的group_index分组组成输出scale。

## 参数说明

<table>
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
      <td>x</td>
      <td>输入</td>
      <td>输入张量，计算公式中的输入x。shape仅支持2维，支持非连续Tensor，支持空Tensor。</td>
      <td>FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>group_index</td>
      <td>输入</td>
      <td>输入张量，量化分组的起始索引。shape仅支持1维，支持非连续Tensor，不支持空Tensor。索引必须大于等于0且非递减，最后一个值必须等于x第0维的大小。</td>
      <td>INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>scale_alg</td>
      <td>可选属性</td>
      <td>整型属性，指定Eb、Ec缩放因子的比较阈值。取值{0, 1}，默认值为0；0表示阈值为4/2，1表示阈值为3.75/1.875。</td>
      <td>INT64</td>
      <td>-</td>
    </tr>
    <tr>
      <td>y</td>
      <td>输出</td>
      <td>输出张量，计算公式中的输出y，输入x量化后的结果。shape仅支持2维且与x一致，支持空Tensor。</td>
      <td>HIFLOAT4</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>scale</td>
      <td>输出</td>
      <td>输出张量，HiF4三层缩放因子（Ea、Eb、Ec）的拼接输出，数据类型HIFLOAT4_SCALE（物理存储为float32）。shape仅支持3维，支持空Tensor。假设x的shape为[m, n]、group_index的shape为[g]，则scale的shape为[(m/64+g), n, 1]，每个Block占4字节（Ea、Eb、Ec打包）。</td>
      <td>HIFLOAT4_SCALE</td>
      <td>ND</td>
    </tr>
  </tbody>
</table>

## 约束说明

- 输入x的维度仅支持2维，尾轴（-1轴）大小必须为64的倍数。
- group_index的维度仅支持1维，索引必须大于等于0且非递减，最后一个值必须等于x第0维的大小。
- scale_alg仅支持0和1，默认0。
- 输出y为HIFLOAT4格式（S1P2），每2个4-bit元素打包为1个uint8，shape与x一致。
- 输出scale为HIFLOAT4_SCALE格式，不支持非连续Tensor。

## 调用说明

| 调用方式 | 调用样例 | 说明 |
| :--- | :--- | :--- |
| aclnn API | [test_aclnn_grouped_dynamic_hi_f4_quant](./examples/arch92/test_aclnn_grouped_dynamic_hi_f4_quant.cpp) | 通过[aclnnGroupedDynamicHiF4Quant](./docs/aclnnGroupedDynamicHiF4Quant.md)接口方式调用GroupedDynamicHiF4Quant算子。 |
| GE图模式 | - | 通过[算子IR](./op_graph/grouped_dynamic_hi_f4_quant_proto.h)构图方式调用GroupedDynamicHiF4Quant算子。 |
