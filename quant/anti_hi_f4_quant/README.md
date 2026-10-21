# AntiHiF4Quant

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

- 算子功能：将HiFloat4（S1P2编码，4-bit）量化数据通过三层缩放因子（Ea、Eb、Ec）反量化为高精度浮点格式（FLOAT16或BFLOAT16）。支持PER_CHANNEL和PER_HEAD两种量化模式，根据scale的shape自动判定。

- 计算公式：
  $$
  y = element\_value \times E_c \times E_b \times E_a
  $$

  其中：
  - $y$：反量化后的输出张量，数据类型为FLOAT16或BFLOAT16。
  - $element\_value$：S1P2（E1M2）解码后的元素值，$element\_value = (-1)^S \times (P + M \times 0.25)$，其中$S \in \{0,1\}$，$P \in \{0,1\}$（P=1为Normal数，P=0为Subnormal数），$M \in \{0,1,2,3\}$。
  - $E_a$：Block Scale（E6M2格式，8-bit），每64个元素共享，$E_a = (1 + M \times 0.25) \times 2^{(E - 48)}$。
  - $E_b$：Sub-block Scale（E1M0格式，1-bit），每8个元素共享，取值$\{1, 2\}$。
  - $E_c$：Micro-block Scale（E1M0格式，1-bit），每4个元素共享，取值$\{1, 2\}$。

- 量化模式判定规则：
  - PER_CHANNEL（axis=-1）：scale shape为[x[0], ..., x[n-2], ceil(x[-1]/64), 1]。
  - PER_HEAD（axis=-2）：scale shape为[x[0], ..., ceil(x[-2]/64), x[-1], 1]。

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
      <td>输入张量，计算公式中的输入x，HiFloat4量化数据（S1P2编码，4-bit）。支持非连续Tensor，不支持空Tensor。维度支持2-7维，最后一维和倒数第二维必须为64的倍数。</td>
      <td>HIFLOAT4</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>scale</td>
      <td>输入</td>
      <td>输入张量，HiF4三层缩放因子（Ea、Eb、Ec）的打包数据，数据类型HIFLOAT4_SCALE（物理存储为float32）。维度为rank(x)+1维，末维固定为1，来自DynamicHiF4Quant的scale输出。支持非连续Tensor，不支持空Tensor。</td>
      <td>HIFLOAT4_SCALE</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>dst_type</td>
      <td>可选属性</td>
      <td>整型属性，指定反量化输出的数据类型。取值{1, 27}，1表示FLOAT16，27表示BFLOAT16，默认值为27。</td>
      <td>INT64</td>
      <td>-</td>
    </tr>
    <tr>
      <td>y</td>
      <td>输出</td>
      <td>输出张量，计算公式中的输出y，反量化后的结果。shape与x一致，数据类型由dst_type决定。支持非连续Tensor，不支持空Tensor。</td>
      <td>FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
  </tbody>
</table>

## 约束说明

- 输入x的维度范围为2-7维，最后一维和倒数第二维必须均为64的倍数（HiF4 Block粒度约束）。
- scale的维度为rank(x)+1维，末维固定为1，shape须为以下两种模式之一：
  - PER_CHANNEL（axis=-1）：scale[-2] == x[-1]/64，scale[-3] == x[-2]。
  - PER_HEAD（axis=-2）：scale[-2] == x[-1]，scale[-3] == x[-2]/64。
- 输出y的shape与x完全一致，数据类型必须与dst_type属性值一致。

## 调用说明

| 调用方式 | 调用样例 | 说明 |
| :--- | :--- | :--- |
| aclnn API | [test_aclnn_anti_hif4_quant](./examples/arch92/test_aclnn_anti_hif4_quant.cpp) | 通过[aclnnAntiHiF4Quant](./docs/aclnnAntiHiF4Quant.md)接口方式调用AntiHiF4Quant算子。 |
| GE图模式 | - | 通过[算子IR](./op_graph/anti_hi_f4_quant_proto.h)构图方式调用AntiHiF4Quant算子。 |
