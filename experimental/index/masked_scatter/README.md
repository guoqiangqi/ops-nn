# MaskedScatter

## 产品支持情况

| 产品 | 是否支持 |
| ---- | :----:|
|Atlas A2 训练系列产品/Atlas 800I A2 推理产品/A200I A2 Box 异构组件|√|

## 功能说明

- 算子功能：根据布尔掩码（mask）将 `updates` 张量中的值填充到输出张量中对应位置。

- 计算公式：
  给定输入张量 $x$、布尔掩码张量 $mask$ 和更新值张量 $updates$，定义 $M$ 为 mask 中 True 值的数量（即 $updates$ 的元素数）。对每个位置 $i$：
  $$
  y_i = \begin{cases} updates_j & \text{if } mask_i = \text{True（按 mask True 顺序依次取 updates[j]} \\ x_i & \text{if } mask_i = \text{False} \end{cases}
  $$

- 示例：
    假设输入张量 $x = [1, 2, 3, 4, 5]$，掩码张量 $mask = [True, False, True, False, True]$，更新值张量 $updates = [10, 20, 30]$（按 mask 为 True 的顺序排列）：
    那么输出张量 $y = [10, 2, 20, 4, 30]$。

    计算过程：
    - $i=0, mask=True \Rightarrow y[0] = updates[0] = 10$
    - $i=1, mask=False \Rightarrow y[1] = x[1] = 2$
    - $i=2, mask=True \Rightarrow y[2] = updates[1] = 20$
    - $i=3, mask=False \Rightarrow y[3] = x[3] = 4$
    - $i=4, mask=True \Rightarrow y[4] = updates[2] = 30$

    特殊模式（scalar mode）：当 $updates$ 仅含 1 个元素时，该值将填入所有 mask 为 True 的位置：
    - $x = [1, 2, 3, 4, 5]$, $mask = [True, False, True, False, True]$, $updates = [99]$
    - $y = [99, 2, 99, 4, 99]$

## 参数说明

<table style="undefined;table-layout: fixed; width: 1250px">
<colgroup>
  <col style="width: 60px">
  <col style="width: 60px">
  <col style="width: 150px">
  <col style="width: 150px">
  <col style="width: 60px">
</colgroup>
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
    <td>输入张量，输出将在其基础上修改。</td>
    <td>FLOAT、FLOAT16、INT8、UINT8、INT16、INT32、BFLOAT16</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>mask</td>
    <td>输入</td>
    <td>布尔掩码张量，与 x 同形状。True 位置将被 updates 值替换。</td>
    <td>bool</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>updates</td>
    <td>输入</td>
    <td>更新值张量，元素数必须等于 mask 中 True 值的个数（或为 1 时作为标量填充值）。</td>
    <td>FLOAT、FLOAT16、INT8、UINT8、INT16、INT32、BFLOAT16</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>y</td>
    <td>输出</td>
    <td>输出张量，形状与 x 相同。</td>
    <td>FLOAT、FLOAT16、INT8、UINT8、INT16、INT32、BFLOAT16</td>
    <td>ND</td>
  </tr>
</tbody>
</table>

## 约束说明

- mask 中 True 值的数量必须等于 updates 的元素个数，或 updates 仅有 1 个元素（scalar 模式）。
- mask、x、y 必须具有相同形状。
- 当前仅支持 ND 格式。

## 调用说明

| 调用方式 | 调用样例 | 说明 |
|--------------|------------------------------------------------------------------------|--------------------------------------------------------------|
| aclnn调用 | [test_aclnn_masked_scatter.cpp](./examples/test_aclnn_masked_scatter.cpp) | 通过 aclnn 接口方式调用 MaskedScatter 算子。 |
