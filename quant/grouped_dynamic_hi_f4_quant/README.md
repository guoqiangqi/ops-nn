# GroupedDynamicHiF4Quant

## 产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 960DT</term>                                   |    √     |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>     |    ×     |
| <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term> |    ×     |
| <term>Atlas 200I/500 A2 推理产品</term>                      |    ×     |
| <term>Atlas 推理系列产品</term>                             |    ×     |
| <term>Atlas 训练系列产品</term>                              |    ×     |

## 功能说明

- 接口功能：根据传入的分组索引的起始值，对传入的数据进行分组的 HiFloat4（HiF4）动态量化。采用三层分层缩放架构，将输入量化为 S1P2 格式的 4-bit 元素。

- 计算公式：
  - 将输入x在第0维上先按照groupIndex进行分组，每个group内按64个数为一组（Block），计算出该组对应的三层缩放因子Ea、Eb、Ec，计算公式为下面公式(1)~(6)。
  
  1. 每4个元素取最大绝对值：
  $$
  max\_per4 = \max_{i \in [1,4]} |x_i| \tag{1}
  $$
  
  2. 每8个元素取最大绝对值（由两个per4归约）：
  $$
  max\_per8 = \max(max\_per4_a, max\_per4_b) \tag{2}
  $$
  
  3. 每64个元素取最大绝对值（由8个per8归约），计算Block Scale（Ea，E6M2格式）：
  $$
  Ea = cast\_to\_e6m2(max\_per8_{max} \times \frac{1}{7}) \tag{3}
  $$
  
  4. 计算Sub-block Scale（Eb，E1M0格式，8元素共享）：
  $$
  Eb = \begin{cases} 1, & \text{if } max\_per8 / Ea \ge 4 \\ 0.5, & \text{otherwise} \end{cases} \tag{4}
  $$
  
  5. 计算Micro-block Scale（Ec，E1M0格式，4元素共享）：
  $$
  Ec = \begin{cases} 1, & \text{if } max\_per4 \times Eb / Ea \ge 2 \\ 0.5, & \text{otherwise} \end{cases} \tag{5}
  $$
  
  6. 最终量化输出：
  $$
  P_i = cast\_to\_hif4(x_i \times Ec \times Eb \times (1/Ea)), \quad i \in block \tag{6}
  $$

  量化后的P<sub>i</sub>按对应的x<sub>i</sub>的位置组成输出y，Ea/Eb/Ec按三层拼接打包后按对应的groupIndex分组组成输出scale。

- 三层缩放因子格式说明：

  | 缩放因子 | 格式  | 位宽 | 共享粒度 |
  | :------: | :---: | :--: | :------: |
  | Ea (Block Scale)       | E6M2  | 8-bit | 64元素共享 |
  | Eb (Sub-block Scale)   | E1M0  | 1-bit | 8元素共享  |
  | Ec (Micro-block Scale) | E1M0  | 1-bit | 4元素共享  |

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
        <td>Device侧的aclTensor，计算公式中的输入x。shape仅支持2维。支持非连续的Tensor，支持空Tensor。</td>
        <td>FLOAT16、BFLOAT16</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>groupIndex</td>
        <td>输入</td>
        <td>Device侧的aclTensor，量化分组的起始索引。shape仅支持1维。支持非连续的Tensor。索引要求大于等于0，且非递减，并且最后一个数需要与x的第一个维度大小相等。</td>
        <td>INT32</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>scaleAlg</td>
        <td>可选属性</td>
        <td>Eb/Ec 缩放因子比较阈值选择，支持 0、1，默认 0。0=mte_first（有偏，建议PTQ推理场景使用）；1=unbiased（无偏，建议训练场景使用）。</td>
        <td>INT</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>y</td>
        <td>输出</td>
        <td>Device侧的aclTensor，公式中的输出y，输入x量化后的对应结果。shape仅支持2维，支持空Tensor，Shape和输入x一致。</td>
        <td>HIFLOAT4</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>scale</td>
        <td>输出</td>
        <td>Device侧的aclTensor，三层缩放因子拼接输出。shape仅支持3维，支持空Tensor。假设x的shape为 $[m,n]$，groupIndex的shape为 $[g]$，则scale的shape为 $[(m/64+g), n, 1]$。存储打包的三层缩放因子（每Block 4字节：Ea + Eb + Ec打包）。</td>
        <td>HIFLOAT4_SCALE</td>
        <td>ND</td>
      </tr>
    </tbody></table>

## 约束说明

- 输入x的尾轴（-1轴）大小必须为64的倍数。
- scale_alg仅支持0和1，默认0。
- 输出y为HIFLOAT4格式（S1P2），每2个4-bit元素打包为1个uint8。
- 输出scale不支持非连续的Tensor。
- aclnnGroupedDynamicHiF4Quant默认确定性实现。

## 算子约束

| 约束项      | 具体约束  |
|:---|:---|
| x的数据类型   | FLOAT16, BFLOAT16   |
| x的维度      | 2维           |
| x尾轴大小    | 必须为64的倍数    |
| groupIndex的数据类型 | INT32  |
| groupIndex的维度 | 1维，索引 ≥ 0 且非递减，最后一个值 = x.dim[0] |
| y的数据类型   | HIFLOAT4     |
| y的维度      | 2维，shape与x相同   |
| scale的数据类型 | HIFLOAT4_SCALE |
| scale的维度  | 3维，shape为 [(m/64+g), n, 1] |

## 调用说明

| 调用方式 | 调用样例                                                                   | 说明                                                           |
|--------------|------------------------------------------------------------------------|--------------------------------------------------------------|
| aclnn调用 | [test_aclnn_grouped_dynamic_hi_f4_quant](./examples/arch92/test_aclnn_grouped_dynamic_hi_f4_quant.cpp) | 通过[aclnnGroupedDynamicHiF4Quant](./docs/aclnnGroupedDynamicHiF4Quant.md)接口方式调用GroupedDynamicHiF4Quant算子。 |
