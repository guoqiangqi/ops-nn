# LRUCacheV2

## Product Support

|Product             |  Supported  |
|:-------------------------|:----------:|
| <term>Ascend 950PR&950DT products</term> |√|
| <term>Atlas A3 products</term>    |    ✗     |
| <term>Atlas A2 products</term> |    ✗     |
| <term>Atlas 200I/500 A2 inference products</term> |      ✗     |
| <term>Atlas inference products</term> |      ✗     |
| <term>Atlas training products</term> |      ✗     |

## Description

- Function: set-associative LRU cache for recommendation embedding tables. Each index in `index_list` is accessed against the cache:
  - Hit: refresh the recency of the entry and output its cache offset in `index_offset_list`;
  - Miss: evict the least recently used entry of the same set and write it back to `data`, then load the embedding of the missed index from `data` into the cache;
  - When `is_last_call` is non-zero, flush the whole cache back to `data`.

> ⚠️ `data`, `cache` and `tag` are updated in place (inputs and outputs share names and memory).

## Parameters

|Name|In/Out/Attr|Description|Dtype|
|---|---|---|---|
|index_list|Input|1-D index sequence.|INT32, INT64|
|data|In/Out|Host embedding table, shape [N, embedding_dim], updated in place.|FLOAT16, FLOAT|
|cache|In/Out|GM cache, length tag_num * embedding_dim, updated in place.|FLOAT16, FLOAT|
|tag|In/Out|Cache tag, length tag_num = set_num * way_num, updated in place.|INT32, INT64|
|is_last_call|Input|Scalar; non-zero means flush cache to data.|INT32, INT64|
|index_offset_list|Output|Cache offset of every index, -1 for a miss.|INT32, INT64|
|not_in_cache_index_list|Output|Indices not in cache at access time.|INT32, INT64|
|not_in_cache_number|Output|Scalar, number of misses.|INT32, INT64|
|pre_route_count|Attr|Set-index factor, must be power of 2.|INT|

## Constraints

- `way_num` is fixed to 64; `tag_num` must be a multiple of 64; `set_num = tag_num / 64` must be a power of 2.
- `cache` element count must equal `tag_num * embedding_dim`.
- `pre_route_count` must be a power of 2.

## Invocation Description

| Invocation method | Invocation sample | Description |
|----------|----------|------|
| Graph-mode invocation | [test_geir_lru_cache_v2](./examples/test_geir_lru_cache_v2.cpp) | Invoke the LRUCacheV2 operator by constructing a graph through the [operator IR](./op_graph/lru_cache_v2_proto.h). |
