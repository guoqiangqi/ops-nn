# DynamicHiF4Quant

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

- 算子功能：对输入张量进行基于HiF4（HiFloat4）量化规范的动态量化。沿指定axis方向按64个元素为一组（Block），计算三层缩放因子Ea、Eb、Ec，将输入值归一化后量化为S1P2格式的HiFloat4元素。

- 计算公式：

  将输入按Block=64、Sub-block=8、Micro-block=4三层粒度划分，逐层计算缩放因子，量化后的数值通过三层缩放因子组合还原：
  $$
  x \approx y \times E_a \times E_b \times E_c
  $$
  量化过程为该式的逆过程：
  $$
  y = \text{cast\_to\_s1p2}\left(x \times \frac{1}{E_a \times E_b \times E_c}\right)
  $$

  三层缩放因子说明如下：

  | 层级 | 名称 | 格式 | 位宽 | 共享粒度 |
  | :---: | :---: | :---: | :---: | :---: |
  | Level 0 | Block Scale（Ea） | E6M2 | 8-bit | 64元素共享 |
  | Level 1 | Sub-block Scale（Eb） | E1M0 | 1-bit | 8元素共享 |
  | Level 2 | Micro-block Scale（Ec） | E1M0 | 1-bit | 4元素共享 |

- 输出形状推导：
  - y的shape与x一致。
  - rank(scale) = rank(x) + 1，将axis对应的维度替换为$\lceil dim/64 \rceil$，末尾追加一维1。
  - 以x.shape = [1024, 512]、axis = -1为例：y.shape = [1024, 512]，scale.shape = [1024, 8, 1]。
  - 以x.shape = [1024, 512]、axis = -2为例：y.shape = [1024, 512]，scale.shape = [16, 512, 1]。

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
      <td>输入张量，计算公式中的输入x。支持非连续Tensor，支持空Tensor。维度支持2-7维。</td>
      <td>FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>axis</td>
      <td>可选属性</td>
      <td>整型属性，指定量化轴。仅支持取值-1和-2，默认值为-1。</td>
      <td>INT64</td>
      <td>-</td>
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
      <td>输出张量，计算公式中的输出y，S1P2格式的量化结果。shape与x一致，支持空Tensor。</td>
      <td>HIFLOAT4</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>scale</td>
      <td>输出</td>
      <td>输出张量，HiF4三层缩放因子（Ea、Eb、Ec）的拼接输出，数据类型HIFLOAT4_SCALE（物理存储为float32）。rank(scale) = rank(x) + 1，每个Block占4字节（Ea、Eb、Ec打包），支持空Tensor。</td>
      <td>HIFLOAT4_SCALE</td>
      <td>ND</td>
    </tr>
  </tbody>
</table>

## 约束说明

- 输入x的维度范围为2-7维。
- axis仅支持-1和-2。
- axis = -1时，输入x的-1轴必须为64的倍数；axis = -2时，输入x的-1轴和-2轴都必须为64的倍数。
- scale_alg仅支持0和1，默认0。
- 输出y为HIFLOAT4格式（S1P2），每2个4-bit元素打包为1个uint8。
- 输出scale为HIFLOAT4_SCALE格式，每个Block占4字节（Ea、Eb、Ec打包）。

## 调用说明

| 调用方式 | 调用样例 | 说明 |
| :--- | :--- | :--- |
| aclnn API | [test_aclnn_dynamic_hi_f4_quant](./examples/arch92/test_aclnn_dynamic_hi_f4_quant.cpp) | 通过[aclnnDynamicHiF4Quant](./docs/aclnnDynamicHiF4Quant.md)接口方式调用DynamicHiF4Quant算子。 |
| GE图模式 | - | 通过[算子IR](./op_graph/dynamic_hi_f4_quant_proto.h)构图方式调用DynamicHiF4Quant算子。 |
