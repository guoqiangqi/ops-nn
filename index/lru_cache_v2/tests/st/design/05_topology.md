# Factor Dependency Topology

## Solve Order

**level_0_intermediate (pure anchor intermediate):**
  - `_rows.value`  [domain: []]
  - `_last_call_scenario.value`  [domain: [0, 1]]
  - `_set_num.value_range`  [domain: [[1, 64]]]
  - `_rows.value_range`  [domain: [[1, 64], [65, 512], [513, 2048], [2049, 8192]]]
  - `_emb.value`  [domain: []]
  - `_emb.value_range`  [domain: [[1, 1], [2, 8], [9, 64], [65, 256]]]

**level_0_anchors (anchor factors):**
  - `data.dtype`  [domain: ['float16', 'float32']]
  - `index_offset_list.dimensions`  [domain: [1]]
  - `cache.dimensions`  [domain: [1]]
  - `is_last_call.exist`  [domain: [True]]
  - `not_in_cache_number.format`  [domain: ['ND']]
  - `data.dimensions`  [domain: [2]]
  - `index_list.dtype`  [domain: ['int32', 'int64']]
  - `index_list.exist`  [domain: [True]]
  - `cache.format`  [domain: ['ND']]
  - `index_offset_list.exist`  [domain: [True]]
  - `tag.exist`  [domain: [True]]
  - `not_in_cache_index_list.exist`  [domain: [True]]
  - `pre_route_count.value_range_int64`  [domain: [[1, 64]]]
  - `cache.exist`  [domain: [True]]
  - `data.format`  [domain: ['ND']]
  - `index_list.format`  [domain: ['ND']]
  - `is_last_call.format`  [domain: ['ND']]
  - `not_in_cache_number.shape`  [domain: [[1]]]
  - `data.exist`  [domain: [True]]
  - `index_offset_list.format`  [domain: ['ND']]
  - `not_in_cache_number.dimensions`  [domain: [1]]
  - `index_list.dimensions`  [domain: [1]]
  - `tag.dimensions`  [domain: [1]]
  - `not_in_cache_index_list.dimensions`  [domain: [1]]
  - `not_in_cache_index_list.format`  [domain: ['ND']]
  - `tag.format`  [domain: ['ND']]
  - `is_last_call.shape`  [domain: [[1]]]
  - `not_in_cache_number.exist`  [domain: [True]]
  - `is_last_call.dimensions`  [domain: [1]]

**level_1:**
  - `cache.dtype`  <- [data.dtype]  (@solves: solve_cache_dtype)
  - `data.value_range`  <- [data.dtype]  (built-in: IMPL-RANGE)
  - `tag.dtype`  <- [index_list.dtype]  (@solves: solve_tag_dtype)
  - `is_last_call.dtype`  <- [index_list.dtype]  (@solves: solve_is_last_call_dtype)
  - `index_offset_list.dtype`  <- [index_list.dtype]  (@solves: solve_index_offset_list_dtype)
  - `not_in_cache_index_list.dtype`  <- [index_list.dtype]  (@solves: solve_not_in_cache_index_list_dtype)
  - `not_in_cache_number.dtype`  <- [index_list.dtype]  (@solves: solve_not_in_cache_number_dtype)
  - `index_list.value_range`  <- [index_list.dtype]  (built-in: IMPL-RANGE)
  - `pre_route_count.value`  <- [pre_route_count.value_range_int64]  (@solves: solve_pre_route_count_value)
  - `is_last_call.value_range_int32`  <- [_last_call_scenario.value]  (@solves: solve_is_last_call_value_range_int32)
  - `is_last_call.value_range_int64`  <- [_last_call_scenario.value]  (@solves: solve_is_last_call_value_range_int64)
  - `_set_num.value`  <- [_set_num.value_range]  (@solves: solve_set_num_value)
  - `index_list.shape`  <- [index_list.dimensions]  (built-in: IMPL-SHAPE)
  - `data.shape`  <- [_rows.value, _emb.value]  (@solves: solve_data_shape)

**level_2:**
  - `cache.value_range`  <- [cache.dtype]  (built-in: IMPL-RANGE)
  - `tag.value_range`  <- [tag.dtype]  (built-in: IMPL-RANGE)
  - `is_last_call.value_range`  <- [is_last_call.dtype]  (built-in: IMPL-RANGE)
  - `tag.shape`  <- [_set_num.value]  (@solves: solve_tag_shape)
  - `index_offset_list.shape`  <- [index_list.shape]  (@solves: solve_index_offset_list_shape)
  - `not_in_cache_index_list.shape`  <- [index_list.shape]  (@solves: solve_not_in_cache_index_list_shape)
  - `index_list.value_range_int32`  <- [data.shape]  (@solves: solve_index_list_value_range_int32)
  - `index_list.value_range_int64`  <- [data.shape]  (@solves: solve_index_list_value_range_int64)
  - `tag.value_range_int32`  <- [data.shape]  (@solves: solve_tag_value_range_int32)
  - `tag.value_range_int64`  <- [data.shape]  (@solves: solve_tag_value_range_int64)

**level_3:**
  - `cache.shape`  <- [tag.shape, data.shape]  (@solves: solve_cache_shape)

## Factor Coverage

- Total factors: 60 (including 7 intermediate)
- Anchor factors: 35
- Explicit constraint coverage: 19
- Built-in derivation coverage: 6
- Uncovered factors: 0