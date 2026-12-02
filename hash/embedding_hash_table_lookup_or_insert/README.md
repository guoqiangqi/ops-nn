# EmbeddingHashTableLookupOrInsert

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

- 算子功能：根据key值查看table中是否存在key；如果存在则不插入value值，并且导出key当前位置上的值；如果不存在则对对key进行hash，找到位置后插入value。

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
      <td>输入hash表handle句柄，里面包含了hash表的表头地址等。</td>
      <td>INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>keys</td>
      <td>输入</td>
      <td>查询key序列。</td>
      <td>INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>values</td>
      <td>输出</td>
      <td>查询key如果已存在返回的对应位置上的value序列。</td>
      <td>FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>bucket_size</td>
      <td>输入属性</td>
      <td>hash表桶数量。</td>
      <td>INT64</td>
      <td>-</td>
    </tr>
    <tr>
      <td>embedding_dim</td>
      <td>输入属性</td>
      <td>hash表桶深度。</td>
      <td>INT64</td>
      <td>-</td>
    </tr>
    <tr>
      <td>filter_mode</td>
      <td>输入属性</td>
      <td>准入过滤模式，取值no_filter（不过滤）或counter（按频次准入），默认no_filter；其它取值报错。counter模式下键的累计命中次数达到filter_freq才准入：准入前返回default_value，准入后返回桶内值并置准入标志。</td>
      <td>STRING</td>
      <td>-</td>
    </tr>
    <tr>
      <td>filter_freq</td>
      <td>输入属性</td>
      <td>准入频次阈值，filter_mode为counter时生效且须大于等于1，默认0。</td>
      <td>INT64</td>
      <td>-</td>
    </tr>
    <tr>
      <td>default_key_or_value</td>
      <td>输入属性</td>
      <td>是否使用默认key或value，默认false。为true时命中filter_key的键按default_key访问哈希表，调用方的keys输入张量不会被修改。</td>
      <td>BOOL</td>
      <td>-</td>
    </tr>
    <tr>
      <td>default_key</td>
      <td>输入属性</td>
      <td>默认key值，默认0。</td>
      <td>INT64</td>
      <td>-</td>
    </tr>
    <tr>
      <td>default_value</td>
      <td>输入属性</td>
      <td>默认value值，默认0.0。</td>
      <td>FLOAT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>filter_key_flag</td>
      <td>输入属性</td>
      <td>是否启用filter_key过滤，默认false。</td>
      <td>BOOL</td>
      <td>-</td>
    </tr>
    <tr>
      <td>filter_key</td>
      <td>输入属性</td>
      <td>需要过滤的key值，默认-1。</td>
      <td>INT64</td>
      <td>-</td>
    </tr>
  </tbody></table>

## 约束说明

- bucket_size 必须大于 0；embedding_dim 取值范围 (0, 2^31-1]。keys 元素数 × embedding_dim 不得超过 2^32-1。
- table_handle 为只含 1 个元素的 int64 张量，存放 hash 表句柄结构的地址；句柄结构至少包含 5 个 int64 字段（[0] 表地址、[2] 已插入 key 数、[4] 未导出 key 数）。
- default_key、filter_key 为 int64，default_value 为 float32；filter_mode 仅支持 "no_filter" 与 "counter"，counter 模式要求 filter_freq ≥ 1。
- keys 可为任意长度（含空张量，此时返回空张量且表不变）；同一批 keys 应去重，否则同一 key 的并发插入结果不保证。
- filter_key_flag 为 true 且 key 等于 filter_key 时：default_key_or_value 为 true 则按 default_key 访问表并返回其值，为 false 则返回 default_value；两种情况下调用方的 keys 输入张量均不会被修改。
- 输入/输出 Tensor 须为连续内存的 ND Tensor，不支持非连续 Tensor（原型未声明 AutoContiguous）。
- 需要查表或插入时，`bucket_size`必须大于0。空`keys`返回空张量。当`filter_key_flag=true`、`default_key_or_value=false`且所有key均等于`filter_key`时，每行返回`default_value`，允许桶数为非正数。
## 调用说明

| 调用方式   | 样例代码           | 说明                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| 无 | 无 | 无 |
