# EmbeddingHashTableImport

## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
| <term>Ascend 950PR&950DT系列产品</term> |√|
| <term>Atlas A3系列产品</term>    |    ✗     |
| <term>Atlas A2系列产品</term> |    ✗     |
| <term>Atlas 200I/500 A2推理产品</term> |      ✗     |
| <term>Atlas推理系列产品</term> |      ✗     |
| <term>Atlas训练系列产品</term> |      ✗     |

## 功能说明

- 算子功能：将输入的key和value插入hash表。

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
      <td>table_handles</td>
      <td>输入</td>
      <td>输入hash表handle句柄，里面包含了hash表的表头地址等。</td>
      <td>INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>embedding_dims</td>
      <td>输入</td>
      <td>hash表桶深度。</td>
      <td>INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>bucket_sizes</td>
      <td>输入</td>
      <td>hash表桶数量。</td>
      <td>INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>keys</td>
      <td>输入</td>
      <td>插入key序列。</td>
      <td>INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>counters</td>
      <td>输入</td>
      <td>插入key数量。</td>
      <td>UINT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>filter_flags</td>
      <td>输入</td>
      <td>准入标志，按元素取值1表示准入、0表示不准入，写入桶的准入标志位，供export按准入标志过滤导出。</td>
      <td>UINT8</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>values</td>
      <td>输入</td>
      <td>插入key对应的value序列。</td>
      <td>FLOAT</td>
      <td>ND</td>
    </tr>
  </tbody></table>

## 约束说明

- embedding_dims、bucket_sizes 各元素值必须大于 0。
- table_handles、embedding_dims、bucket_sizes 必须均为 1-D 张量且元素数相等（等于表数）。
- 四列表实例数相等且等于表数；counters、filter_flags 不短于 keys；values 元素数等于 keys 元素数 × embedding_dim。
- 空 keys（零 key 导入）为合法空操作：表内容与 handle 计数不变。
- 同一批 keys 不应重复：重复 key 会并发更新同一桶，counter/values 的最终取值不保证。
- 表满（所有桶已占用且线性探测无匹配 key）时，该 key 及其 value/counter 被静默丢弃且不报错；调用方应保证导入 key 数不超过表剩余容量，可通过 handle 的 size 字段前后差值检测丢弃数。
- 非连续 Tensor 输入/输出由框架自动转换为连续 Tensor 后执行。

## 调用说明

| 调用方式   | 样例代码           | 说明                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| 无 | 无 | 无 |
