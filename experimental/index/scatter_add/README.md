# ScatterAdd

## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
|  <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>     |     √    |

## 功能说明

- 算子功能：

  将输入 Tensor `updates` 中的数据，按照 `indices` 指定的 `var` 第 0 维位置，累加到输入 Tensor `var` 对应切片上，输出更新后的 `var`。

- 计算公式：

  给定 `var`、`indices` 和 `updates`，`ScatterAdd` 的计算逻辑如下：

  ```text
  out = var
  flat_indices = flatten(indices)
  update_slices = reshape(updates, [numel(indices)] + var.shape[1:])
  for i in range(numel(indices)):
      out[flat_indices[i], ...] += update_slices[i, ...]
  ```

## 参数说明

<table style="undefined;table-layout: fixed; width: 970px"><colgroup>
  <col style="width: 181px">
  <col style="width: 144px">
  <col style="width: 273px">
  <col style="width: 256px">
  <col style="width: 116px">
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
      <td>输入/输出</td>
      <td>被更新的Tensor，计算结果写回该Tensor。</td>
      <td>FLOAT16、FLOAT、INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>indices</td>
      <td>输入</td>
      <td>更新目标在var第0维上的索引。</td>
      <td>INT32、INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>updates</td>
      <td>输入</td>
      <td>待累加的数据，shape需要满足indices.shape + var.shape[1:]。</td>
      <td>FLOAT16、FLOAT、INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>use_locking</td>
      <td>属性</td>
      <td>是否启用锁语义，默认false。</td>
      <td>BOOL</td>
      <td>-</td>
    </tr>
  </tbody></table>

## 约束说明

- 仅支持ND数据格式。
- `var`与`updates`的数据类型必须一致。
- `indices`仅支持INT32、INT64。
- `updates`的前缀shape必须等于`indices.shape`。
- `updates`的后缀shape必须等于`var.shape[1:]`。
- 当`var.shape[0]`为0时，`indices`必须为空。
- 暂不支持广播。

## 调用说明

| 调用方式 | 调用样例                                                                   | 说明                                                             |
|--------------|------------------------------------------------------------------------|----------------------------------------------------------------|
| aclnn调用 | [test_aclnn_scatter_add](./examples/test_aclnn_scatter_add.cpp) | 通过[aclnnScatterAdd](./docs/aclnnScatterAdd.md)接口方式调用ScatterAdd算子。 |
| 图模式调用 | -   | 通过[算子IR](./op_graph/scatter_add_proto.h)构图方式调用ScatterAdd算子。 |
