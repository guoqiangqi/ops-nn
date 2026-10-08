# AntiHiF4Quant

## 产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------------------------- | :------: |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>     |    ×     |
| <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term> |    ×     |
| <term>Atlas 200I/500 A2 推理产品</term>                      |    ×     |
| <term>Atlas 推理系列产品</term>                             |    ×     |
| <term>Atlas 训练系列产品</term>                              |    ×     |

## 功能说明

- 接口功能：将HiFloat4（S1P2编码，4-bit）量化数据通过三层缩放因子（Ea/Eb/Ec）反量化为高精度浮点格式（FLOAT16或BFLOAT16）。支持两种量化模式（PER_CHANNEL和PER_HEAD），根据scale的shape自动判定。

- 计算公式：

  HiF4反量化采用三层缩放因子还原原始数值：

  $$
  y = \text{element\_value} \times E_a \times 2^{(\text{ec\_bit} + \text{eb\_bit})}
  $$

  等价展开：

  $$
  y = \text{element\_value} \times E_c \times E_b \times E_a
  $$

  其中：
  - $y$：反量化后的输出张量（FLOAT16或BFLOAT16）
  - $\text{element\_value}$：S1P2(E1M2)解码后的元素值
  - $E_a$：Block Scale（E6M2格式，8-bit），每64个元素共享
  - $E_b$：Sub-block Scale（E1M0格式，1-bit），取值{1, 2}，每8个元素共享
  - $E_c$：Micro-block Scale（E1M0格式，1-bit），取值{1, 2}，每4个元素共享

- 三层缩放因子格式说明：

  | 缩放因子 | 格式  | 位宽 | 共享粒度 |
  | :------: | :---: | :--: | :------: |
  | Ea (Block Scale)       | E6M2  | 8-bit | 64元素共享 |
  | Eb (Sub-block Scale)   | E1M0  | 1-bit | 8元素共享  |
  | Ec (Micro-block Scale) | E1M0  | 1-bit | 4元素共享  |

- 量化模式自动判定规则：

  根据输入scale的shape判定量化轴：
  - **PER_CHANNEL**（axis=-1）：scale shape = [x[0], ..., x[n-2], ceil(x[-1]/64), 1]，即 scale[-2] == ceil(x[-1]/64)
  - **PER_HEAD**（axis=-2）：scale shape = [x[0], ..., ceil(x[-2]/64), x[-1], 1]，即 scale[-2] == x[-1]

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
        <th>输入/输出</th>
        <th>描述</th>
        <th>数据类型</th>
        <th>数据格式</th>
      </tr></thead>
    <tbody>
      <tr>
        <td>x</td>
        <td>输入</td>
        <td>Device侧的aclTensor，计算公式中的输入x，HiFloat4量化数据（S1P2编码，4-bit）。shape支持2-7维，支持非连续的Tensor，不支持空Tensor。最后一维和倒数第二维必须为64的倍数。</td>
        <td>HIFLOAT4</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>scale</td>
        <td>输入</td>
        <td>Device侧的aclTensor，HiF4三层缩放因子，包含Ea、Eb、Ec的组合（物理存储为float32，4 bytes/element）。shape为rank(x)+1维，来自DynamicHiF4Quant的scale输出。末维固定为1。支持非连续的Tensor，不支持空Tensor。</td>
        <td>HIFLOAT4_SCALE</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>dst_type</td>
        <td>输入（属性）</td>
        <td>输出数据类型属性。1=FLOAT16，27=BFLOAT16。默认值27。</td>
        <td>INT64</td>
        <td>-</td>
      </tr>
      <tr>
        <td>y</td>
        <td>输出</td>
        <td>Device侧的aclTensor，反量化后的输出结果。shape与x一致，数据类型由dst_type决定。支持非连续的Tensor，不支持空Tensor。</td>
        <td>FLOAT16、BFLOAT16</td>
        <td>ND</td>
      </tr>
    </tbody></table>

## 约束说明

- 输入x的最后一维和倒数第二维必须均为64的倍数（HiF4 Block粒度约束）。
- 输入x的维度范围为[2, 7]维。
- scale的维度为rank(x)+1维，末维固定为1。
- scale shape须满足以下两种模式之一：
  - PER_CHANNEL：scale[-2] == x[-1]/64，scale[-3] == x[-2]
  - PER_HEAD：scale[-2] == x[-1]，scale[-3] == x[-2]/64
- y.shape与x.shape完全一致。
- y的数据类型必须与dst_type属性值一致。
- aclnnAntiHiF4Quant默认确定性实现。

## 算子约束

| 约束项      | 具体约束  |
|:---|:---|
| x的数据类型   | HIFLOAT4（物理存储：UINT8，S1P2打包）   |
| x的维度      | 2-7维           |
| x最后一维大小    | 必须为64的倍数    |
| x倒数第二维大小    | 必须为64的倍数    |
| scale的数据类型 | HIFLOAT4_SCALE（物理存储：float32） |
| scale的维度  | 3-8维（=rank(x)+1维），末维=1 |
| scale shape (PER_CHANNEL) | [x[0],...,x[n-2], ceil(x[-1]/64), 1] |
| scale shape (PER_HEAD) | [x[0],...,ceil(x[-2]/64), x[-1], 1] |
| dst_type取值   | 1=FLOAT16, 27=BFLOAT16     |
| y的数据类型   | FLOAT16或BFLOAT16（由dst_type决定） |
| y的维度      | 与x相同，shape与x相同   |

## 调用说明

| 调用方式 | 调用样例                                                                   | 说明                                                           |
|--------------|------------------------------------------------------------------------|--------------------------------------------------------------|
| aclnn调用 | [test_aclnn_anti_hif4_quant](./examples/test_aclnn_anti_hif4_quant.cpp) | 通过[aclnnAntiHiF4Quant](./docs/aclnnAntiHiF4Quant.md)接口方式调用AntiHiF4Quant算子。 |
