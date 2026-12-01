# InplaceUpdate

## 产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 950PR&950DT系列产品</term>                     |     √    |
| <term>Atlas A3系列产品</term>   |    √     |
| <term>Atlas A2系列产品</term>    |    √     |
| <term>Atlas 200I/500 A2推理产品</term>                      |    ×     |
| <term>Atlas推理系列产品</term>                               |    ×     |
| <term>Atlas训练系列产品</term>                               |    ×     |

## 功能说明

- 算子功能：根据indices将updates中的值更新到x中，实现原地更新操作。

- 计算公式：

$$
y = x.copy();\quad y[\text{indices}[i], ...] = v[i, ...]
$$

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
      <td>x</td>
      <td>输入</td>
      <td>被更新的输入张量，支持1D~8D。</td>
      <td>FLOAT16、FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>indices</td>
      <td>输入</td>
      <td>int32类型的一维向量，指定要更新的索引。</td>
      <td>INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>v</td>
      <td>输入</td>
      <td>更新值张量，与x同dtype，第0维大小等于indices的长度。</td>
      <td>FLOAT16、FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y</td>
      <td>输出</td>
      <td>更新后的张量，shape与x相同，dtype与x相同。</td>
      <td>FLOAT16、FLOAT32</td>
      <td>ND</td>
    </tr>
  </tbody></table>

## 约束说明

输入输出仅支持ND格式，x和v的 dtype 必须相同，v.shape[0]必须等于indices的长度，x.shape[1:] 必须等于 v.shape[1:]。当 indices 中存在重复值时，结果为非确定性。

- 支持静态Shape、动态Shape和动态Rank。图编译期可用 `-1` 表示未知维度、`-2` 表示未知Rank；输出 `y` 的shape继承 `x` 的shape。
- 当输入存在未知Rank时，InferShape跳过具体维度一致性校验并透传 `x` 的shape；Rank确定后，执行期仍需满足上述 `indices`、`v` 与 `x` 的维度约束。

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
    <td><a href="./examples/test_geir_inplace_update.cpp">test_geir_inplace_update</a></td>
    <td>参见<a href="../../docs/zh/invocation/quick_op_invocation.md">算子调用</a>完成算子编译和验证。</td>
  </tr>
</tbody>
</table>
