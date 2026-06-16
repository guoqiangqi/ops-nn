# ScatterNonAliasingAdd

## 贡献说明

| 贡献者      | 贡献类型 | 贡献时间       | 贡献内容     |
|----------|------|------------|----------|
| CANN-BOT SIMT | scatter_non_aliasing_add | 2026/06/08 | 新增scatter_non_aliasing_add算子 |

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

- 算子功能：实现 ScatterND Non-Aliasing Add，首先将输入张量 x 全量拷贝到输出 y，然后根据 indices 指定的多维索引位置，将 updates 中的值累加到 y 的对应位置。与 ScatterNdAdd 的区别在于本算子操作普通 Tensor（非 Variable/Ref），输入输出不共享内存。

- 计算公式：

$$
y = copy(x)
$$
$$
y[indices[i]] += updates[i] \quad \text{for each } i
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
      <td>输入数据张量，rank ≥ 1。</td>
      <td>FLOAT16、FLOAT、INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>indices</td>
      <td>输入</td>
      <td>多维索引张量，indices.shape[-1] ≤ rank(x)。</td>
      <td>INT32、INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>updates</td>
      <td>输入</td>
      <td>更新值张量，shape = indices.shape[:-1] + x.shape[indices.shape[-1]:]。</td>
      <td>FLOAT16、FLOAT、INT32（与 x 同类型）</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y</td>
      <td>输出</td>
      <td>输出张量，shape 和 dtype 与 x 相同。</td>
      <td>FLOAT16、FLOAT、INT32（与 x 同类型）</td>
      <td>ND</td>
    </tr>
  </tbody></table>

## 约束说明

- 输入 x 最大支持 8 维。
- indices.shape[-1] 必须 ≤ rank(x)。
- updates 的 dtype 必须与 x 相同。
- 不检查 indices 越界，由调用方保证合法性。
- 仅支持 ND 格式连续 tensor。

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
    <td><a href="./examples/test_geir_scatter_non_aliasing_add.cpp">test_geir_scatter_non_aliasing_add</a></td>
    <td>参见<a href="../../docs/zh/invocation/quick_op_invocation.md">算子调用</a>完成算子编译和验证。</td>
  </tr>
</tbody>
</table>
