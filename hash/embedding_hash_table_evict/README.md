# EmbeddingHashTableEvict

## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
| <term>Ascend 950PR/Ascend 950DT</term> |√|
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>     |    ✗     |
| <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term> |    ✗     |

## 功能说明

- 算子功能：根据key从embedding hash表中删除对应条目，并按初始化模式填充value。

## 参数说明

<table style="undefined;table-layout: fixed; width: 1005px"><colgroup>
  <col style="width: 170px">
  <col style="width: 170px">
  <col style="width: 352px">
  <col style="width: 213px">
  <col style="width: 100px">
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
      <td>table_handle</td>
      <td>输入</td>
      <td>hash表句柄。</td>
      <td>INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>keys</td>
      <td>输入</td>
      <td>待删除的key序列。</td>
      <td>INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>sampled_values</td>
      <td>输入</td>
      <td>可选，初始化填充值。</td>
      <td>FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>table_cap</td>
      <td>属性</td>
      <td>hash表容量。</td>
      <td>INT64</td>
      <td>--</td>
    </tr>
    <tr>
      <td>embedding_dim</td>
      <td>属性</td>
      <td>embedding维度。</td>
      <td>INT64</td>
      <td>--</td>
    </tr>
    <tr>
      <td>init_mode</td>
      <td>属性</td>
      <td>初始化模式，random/constant。</td>
      <td>STRING</td>
      <td>--</td>
    </tr>
    <tr>
      <td>const_val</td>
      <td>属性</td>
      <td>init_mode为constant时的填充值。</td>
      <td>FLOAT</td>
      <td>--</td>
    </tr>
  </tbody></table>

## 约束说明

- keys仅支持INT64，sampled_values仅支持FLOAT。

## 调用说明

| 调用方式   | 样例代码           | 说明                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
