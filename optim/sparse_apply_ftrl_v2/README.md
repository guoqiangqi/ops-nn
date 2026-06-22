# SparseApplyFtrlV2

## 贡献说明

| 贡献者      | 贡献算子 | 贡献时间       | 贡献内容     |
|----------|------|------------|----------|
| CANN-BOT SIMT | sparse_apply_ftrl_v2 | 2026/06/22 | 新增sparse_apply_ftrl_v2算子 |

## 产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 950PR/Ascend 950DT</term>                     |     √    |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>    |    ×     |
| <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>    |    ×     |
| <term>Atlas 200I/500 A2 推理产品</term>                      |    ×     |
| <term>Atlas 推理系列产品</term>                               |    ×     |
| <term>Atlas 训练系列产品</term>                               |    ×     |

## 功能说明

- 算子功能：对指定索引的稀疏梯度执行 Ftrl-proximal V2 优化算法更新，含 `l2_shrinkage` 正则项，用于大规模稀疏特征训练场景。

- 计算公式（`lr_power == -0.5` 快速路径）：

$$
\begin{aligned}
\text{grad\_shrink} &= \begin{cases} \text{grad} & l2\_shrinkage = 0 \\ \text{grad} + 2 \times l2\_shrinkage \times \text{var} & \text{otherwise} \end{cases} \\
\text{accum} &= \text{accum} + \text{grad}^2 \\
\text{delta} &= (\sqrt{\text{accum\_old}} - \sqrt{\text{accum\_new}}) / lr \\
\text{linear} &= \text{linear} + \text{grad\_shrink} + \text{delta} \times \text{var} \\
\text{l1\_adjust} &= \text{clamp}(\text{linear}, -l1, l1) \\
x &= \text{l1\_adjust} - \text{linear} \\
y &= \sqrt{\text{accum\_new}} / lr + 2 \times l2 \\
\text{var} &= x / y
\end{aligned}
$$

> 仅 `indices` 中指定的行被更新，其余行保持不变。`indices[i]` 越界（<0 或 >=N）则跳过该行。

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
      <th>输入/输出/属性</th>
      <th>描述</th>
      <th>数据类型</th>
      <th>数据格式</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>var</td>
      <td>输入 / 输出</td>
      <td>待优化参数，shape [N, D1, D2, ...]</td>
      <td>float32, float16, bfloat16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>accum</td>
      <td>输入 / 输出</td>
      <td>梯度平方累计，shape 同 var</td>
      <td>同 var</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>linear</td>
      <td>输入 / 输出</td>
      <td>线性项累计，shape 同 var</td>
      <td>同 var</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>grad</td>
      <td>输入</td>
      <td>稀疏梯度，shape [M, D1, D2, ...]</td>
      <td>同 var</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>indices</td>
      <td>输入</td>
      <td>稀疏索引，1-D 向量，shape [M]</td>
      <td>int32, int64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>lr</td>
      <td>输入</td>
      <td>学习率，标量</td>
      <td>同 var</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>l1</td>
      <td>输入</td>
      <td>L1 正则系数，标量</td>
      <td>同 var</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>l2</td>
      <td>输入</td>
      <td>L2 正则系数，标量</td>
      <td>同 var</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>l2_shrinkage</td>
      <td>输入</td>
      <td>L2 收缩系数，标量</td>
      <td>同 var</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>lr_power</td>
      <td>输入</td>
      <td>学习率幂次，标量</td>
      <td>同 var</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>use_locking</td>
      <td>属性</td>
      <td>是否使用锁机制（多线程安全），默认 false</td>
      <td>bool</td>
      <td>-</td>
    </tr>
  </tbody></table>

## 约束说明

- var、accum、linear 的 shape 必须完全一致。
- var 至少为 1 维（N >= 1）。
- indices 必须为 1 维向量。
- grad.dim(0) 必须等于 indices.dim(0)（即 M = len(indices)）。
- var.shape[1:] 必须等于 grad.shape[1:]，即尾维度匹配。
- lr、l1、l2、l2_shrinkage、lr_power 必须为标量（shape 为 [] 或 [1]）。
- indices 值必须唯一，否则结果不可预测。
- 所有数据输入（var/accum/linear/grad/lr/l1/l2/l2_shrinkage/lr_power）的 dtype 必须一致。
- 不支持空 tensor（shape 含 0 维）。
- lr 应大于 0，否则分母为 0 产生 Inf。

## 调用说明

<table><thead>
  <tr>
    <th>调用方式</th>
    <th>调用样例</th>
    <th>说明</th>
  </tr></thead>
<tbody>
  <tr>
    <td>图模式调用</td>
    <td><a href="./examples/arch35/test_geir_sparse_apply_ftrl_v2.cpp">test_geir_sparse_apply_ftrl_v2</a></td>
    <td>参见<a href="../../docs/zh/invocation/quick_op_invocation.md">算子调用</a>完成算子编译和验证。</td>
  </tr>
</tbody>
</table>
