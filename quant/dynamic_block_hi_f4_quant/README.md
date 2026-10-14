# DynamicBlockHiF4Quant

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

- 算子功能：对输入张量进行基于HiF4（HiFloat4）量化规范的动态量化。同时沿-1轴和-2轴方向按64×64基本块（Block）划分，采用三层分层缩放架构（Block=64×64、Sub-block=8×8、Micro-block=4×4），逐层计算缩放因子Ea、Eb、Ec，将输入量化为S1P2格式的HiFloat4元素，并分别输出-1轴、-2轴方向的缩放因子scale1、scale2。

- 计算公式：
  $$
  y_{(i,j)} = \text{cast\_to\_s1p2}\left(\frac{x_{(i,j)}}{Ea_b \times Eb_s \times Ec_m},\ \text{round\_mode}\right)
  $$

  其中：
  - $Ea_b$：Block Scale（E6M2格式，8-bit），每个64×64基本块共享，$Ea_b = (1 + M \times 0.25) \times 2^{(E - 48)}$。
  - $Eb_s$：Sub-block Scale（E1M0格式，1-bit），每个8×8子块共享，取值$\{1, 2\}$。
  - $Ec_m$：Micro-block Scale（E1M0格式，1-bit），每个4×4微块共享，取值$\{1, 2\}$。
  - $\text{cast\_to\_s1p2}(\cdot)$：按round_mode取整后转换为S1P2（E1M2）4-bit编码。

  量化过程与还原互为逆过程，还原时：
  $$
  x_{(i,j)} \approx y_{(i,j)} \times Ea_b \times Eb_s \times Ec_m
  $$

- 输出形状推导：
  - y的shape与x一致。
  - rank(scale1) = rank(x) + 1，将-1轴对应的维度替换为$\lceil dim/64 \rceil$，末尾追加一维1。
  - rank(scale2) = rank(x) + 1，将-2轴对应的维度替换为$\lceil dim/64 \rceil$，末尾追加一维1。
  - 以x.shape = [128, 128]为例：y.shape = [128, 128]，scale1.shape = [128, 2, 1]，scale2.shape = [2, 128, 1]。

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
      <td>输入张量，计算公式中的输入x。支持非连续Tensor，支持空Tensor。维度支持2-7维，-1轴和-2轴大小必须均为64的倍数。</td>
      <td>FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>round_mode</td>
      <td>可选属性</td>
      <td>字符串属性，指定数据转换时的取整模式。支持"rint"和"trunc"，默认值为"rint"。</td>
      <td>STRING</td>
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
      <td>scale1</td>
      <td>输出</td>
      <td>输出张量，-1轴方向的三层缩放因子拼接输出，数据类型HIFLOAT4_SCALE（物理存储为float32）。rank(scale1) = rank(x) + 1，每个Block占4字节（Ea、Eb、Ec打包），支持空Tensor。</td>
      <td>HIFLOAT4_SCALE</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>scale2</td>
      <td>输出</td>
      <td>输出张量，-2轴方向的三层缩放因子拼接输出，数据类型HIFLOAT4_SCALE（物理存储为float32）。rank(scale2) = rank(x) + 1，每个Block占4字节（Ea、Eb、Ec打包），支持空Tensor。</td>
      <td>HIFLOAT4_SCALE</td>
      <td>ND</td>
    </tr>
  </tbody>
</table>

## 约束说明

- 输入x的维度范围为2-7维。
- 输入x的-1轴和-2轴大小必须均为64的倍数。
- round_mode仅支持"rint"和"trunc"，默认"rint"。
- scale_alg仅支持0和1，默认0。
- 输出y为HIFLOAT4格式（S1P2），每2个4-bit元素打包为1个uint8。
- 输出scale1、scale2为HIFLOAT4_SCALE格式，每个Block占4字节（Ea、Eb、Ec打包）。

## 调用说明

| 调用方式 | 调用样例 | 说明 |
| :--- | :--- | :--- |
| aclnn API | [test_aclnn_dynamic_block_hi_f4_quant](./examples/arch92/test_aclnn_dynamic_block_hi_f4_quant.cpp) | 通过[aclnnDynamicBlockHiF4Quant](./docs/aclnnDynamicBlockHiF4Quant.md)接口方式调用DynamicBlockHiF4Quant算子。 |
| GE图模式 | - | 通过[算子IR](./op_graph/dynamic_block_hi_f4_quant_proto.h)构图方式调用DynamicBlockHiF4Quant算子。 |
