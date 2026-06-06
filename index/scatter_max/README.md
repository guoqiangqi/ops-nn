# ScatterMax

## 贡献说明

| 贡献者      | 贡献算子 | 贡献时间       | 贡献内容     |
|----------|------|------------|----------|
| CANN-BOT SIMT | scatter_max | 2026/06/06 | 新增scatter_max算子 |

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

- 算子功能：散射取最大值操作。对 indices 中的每个索引值，将 var 中对应行与 updates 中对应行逐元素取最大值并原地更新。

- 计算公式：

$$$
\text{var}[\text{indices}[i]] = \max(\text{var}[\text{indices}[i]], \text{updates}[i]) \quad \text{for each } i
$$$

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
      <td>输入</td>
      <td>被更新的目标张量，支持1D~8D，inplace操作（输出与输入共享地址）。</td>
      <td>FLOAT16、FLOAT、INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>indices</td>
      <td>输入</td>
      <td>索引张量，指定var的第一维索引位置。</td>
      <td>INT32、INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>updates</td>
      <td>输入</td>
      <td>更新值张量，dtype与var相同，shape满足 updates_shape = indices_shape + var_shape[1:]。</td>
      <td>FLOAT16、FLOAT、INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>var</td>
      <td>输出</td>
      <td>更新后的张量，shape和dtype与输入var相同（inplace操作）。</td>
      <td>FLOAT16、FLOAT、INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>use_locking</td>
      <td>属性</td>
      <td>是否使用锁机制保证更新一致性，默认false。当前SIMT实现不使用此属性控制计算逻辑。</td>
      <td>Bool</td>
      <td>-</td>
    </tr>
  </tbody></table>

## 约束说明

- var 和 updates 的 dtype 必须相同。
- indices 的 dtype 必须为 int32 或 int64。
- updates 的 shape 必须满足：updates_shape = indices_shape + var_shape[1:]。
- 索引越界将导致报错（与 TensorFlow ScatterMax 一致）。
- 支持 1D~8D 张量。
- 当 indices 为空 tensor（shape 含0维度）时，不执行计算，直接返回空 tensor。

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
    <td><a href="./examples/test_geir_scatter_max.cpp">test_geir_scatter_max</a></td>
    <td>参见<a href="../../docs/zh/invocation/quick_op_invocation.md">算子调用</a>完成算子编译和验证。</td>
  </tr>
</tbody>
</table>