# LRUCacheV2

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

- 算子功能：面向推荐系统嵌入表的组相联（set-associative）LRU 缓存。按 `index_list` 访问缓存：
  - 命中：刷新该表项的最近使用时间，并在 `index_offset_list` 中输出其在 cache 中的偏移；
  - 未命中：按 LRU 淘汰同组内最久未使用的表项并回写到 `data`，再从 `data` 载入缺失 index 的嵌入到 cache；
  - `is_last_call` 非 0 时，把整个 cache 全量回写 `data`（用于收尾）。

> ⚠️ 约束：`data`、`cache`、`tag` 为原地更新（输入/输出同名、共享内存），算子对其就地读写。

## 参数说明

<table style="undefined;table-layout: fixed; width: 1005px"><colgroup>
  <col style="width: 200px">
  <col style="width: 130px">
  <col style="width: 420px">
  <col style="width: 150px">
  </colgroup>
  <thead>
    <tr>
      <th>参数名</th>
      <th>输入/输出/属性</th>
      <th>描述</th>
      <th>数据类型</th>
    </tr></thead>
  <tbody>
    <tr><td>index_list</td><td>输入</td><td>待访问的 index 序列，1 维。</td><td>INT32、INT64</td></tr>
    <tr><td>data</td><td>输入/输出</td><td>宿主嵌入表，形状 [N, embedding_dim]；命中/淘汰时原地更新。</td><td>FLOAT16、FLOAT</td></tr>
    <tr><td>cache</td><td>输入/输出</td><td>GM 缓存，1 维，长度为 tag_num * embedding_dim；原地更新。</td><td>FLOAT16、FLOAT</td></tr>
    <tr><td>tag</td><td>输入/输出</td><td>缓存 tag，1 维，长度为 tag_num = set_num * way_num；原地更新。</td><td>INT32、INT64</td></tr>
    <tr><td>is_last_call</td><td>输入</td><td>标量，非 0 表示收尾，将整个 cache 回写 data。</td><td>INT32、INT64</td></tr>
    <tr><td>index_offset_list</td><td>输出</td><td>每个 index 在 cache 中的偏移；未命中为 -1。</td><td>INT32、INT64</td></tr>
    <tr><td>not_in_cache_index_list</td><td>输出</td><td>本次访问时不在 cache 中的 index 集合。</td><td>INT32、INT64</td></tr>
    <tr><td>not_in_cache_number</td><td>输出</td><td>标量，未命中个数。</td><td>INT32、INT64</td></tr>
    <tr><td>pre_route_count</td><td>属性</td><td>组号计算因子，必须为 2 的幂。</td><td>INT</td></tr>
  </tbody>
</table>

## 约束说明

- `way_num` 固定为 64；`tag_num` 必须为 64 的整数倍；`set_num = tag_num / 64` 必须为 2 的幂。
- `cache` 元素个数必须等于 `tag_num * embedding_dim`。
- `pre_route_count` 必须为 2 的幂。

## 调用说明

| 调用方式 | 调用样例 | 说明 |
|----------|----------|------|
| 图模式调用 | [test_geir_lru_cache_v2](./examples/test_geir_lru_cache_v2.cpp) | 通过[算子IR](./op_graph/lru_cache_v2_proto.h)构图方式调用LRUCacheV2算子。|
