# ScatterAdd

## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
|  <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>     |     √    |

## 功能说明

- 算子功能：

  将输入 Tensor `src` 中的数据，按照 `index` 指定的位置，沿 `dim` 维逐元素累加到输入 Tensor `self` 上，输出更新后的 `self`。

- 计算公式：

  给定 `self`、`dim`、`index` 和 `src`，`ScatterAdd` 的计算逻辑如下：

  ```text
  out = self
  for each coordinate coord in index:
      target = coord
      target[dim] = index[coord]
      out[target] += src[coord]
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
      <td>self</td>
      <td>输入</td>
      <td>被更新的Tensor。</td>
      <td>FLOAT16、FLOAT、INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>dim</td>
      <td>属性</td>
      <td>指定scatter add的维度，支持负数维度。</td>
      <td>INT64</td>
      <td>-</td>
    </tr>
    <tr>
      <td>index</td>
      <td>输入</td>
      <td>更新目标在self指定dim维上的索引。</td>
      <td>INT32、INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>src</td>
      <td>输入</td>
      <td>待累加的数据。</td>
      <td>FLOAT16、FLOAT、INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>out</td>
      <td>输出</td>
      <td>计算结果，shape和数据类型需要与self一致。</td>
      <td>FLOAT16、FLOAT、INT32</td>
      <td>ND</td>
    </tr>
  </tbody></table>

## 约束说明

- 仅支持ND数据格式。
- `self`、`src`与`out`的数据类型必须一致。
- `index`仅支持INT32、INT64。
- `self`、`index`、`src`、`out`均为1-8维。
- `out`的shape必须与`self`一致。
- `dim`必须在`[-self.dim(), self.dim() - 1]`范围内。
- `index`和`src`需要与`self`同rank。
- `index`各维shape必须小于等于`src`对应维shape；非`dim`维上，`index`各维shape必须小于等于`self`对应维shape。
- 兼容dim为0的ND slice输入：`src.shape = index.shape + self.shape[1:]`。
- 当`self.shape[dim]`为0时，`index`必须为空。
- 暂不支持广播。

## 调用说明

| 调用方式 | 调用样例                                                                   | 说明                                                             |
|--------------|------------------------------------------------------------------------|----------------------------------------------------------------|
| aclnn调用 | [test_aclnn_scatter_add](./examples/test_aclnn_scatter_add.cpp) | 通过[aclnnScatterAdd](./docs/aclnnScatterAdd.md)接口方式调用ScatterAdd算子。 |
| 图模式调用 | -   | 通过[算子IR](./op_graph/scatter_add_proto.h)构图方式调用ScatterAdd算子。 |

## 开发说明

- [ScatterAdd 内部 op type 改名说明](./docs/custom_op_type_alias.md)：说明为什么外部接口保持 `aclnnScatterAdd`，内部 runtime op type 使用 `ScatterAddCustom`。
