# Factor Dependency Topology

## Solve Order

**level_0_intermediate (pure anchor intermediate):**
  - `_seq_mode.value`  [domain: [0, 1]]
  - `_batch_hi.value`  [domain: []]
  - `_seq_hi.value`  [domain: []]
  - `_batch_mode.value`  [domain: [0, 1]]
  - `_et_mode.value`  [domain: [0]]
  - `_seq_hi.value_range`  [domain: [[1, 7]]]
  - `_rank.value_range`  [domain: [[2, 8]]]
  - `_batch_hi.value_range`  [domain: [[1, 7]]]
  - `_batch_len.value_range`  [domain: [[1, 64]]]
  - `_batch_len.value`  [domain: []]

**level_0_anchors (anchor factors):**
  - `seq_lengths.exist`  [domain: [True]]
  - `x.exist`  [domain: [True]]
  - `seq_lengths.format`  [domain: ['ND']]
  - `seq_dim.dtype`  [domain: ['int64']]
  - `x.dtype`  [domain: ['float16', 'float32', 'bfloat16', 'int8', 'uint8', 'int16', 'uint16', 'int32', 'int64', 'bool', 'float64', 'complex64']]
  - `x.format`  [domain: ['ND']]
  - `y.format`  [domain: ['ND']]
  - `batch_dim.dtype`  [domain: ['int64']]
  - `seq_dim.exist`  [domain: [True]]
  - `seq_lengths.dtype`  [domain: ['int32', 'int64']]
  - `batch_dim.exist`  [domain: [True]]
  - `y.exist`  [domain: [True]]

**level_1:**
  - `y.dtype`  <- [x.dtype]  (@solves: solve_y_dtype)
  - `x.value_range`  <- [x.dtype]  (built-in: IMPL-RANGE)
  - `_rank.value`  <- [_rank.value_range]  (@solves: solve_rank_value)
  - `seq_lengths.shape`  <- [_batch_len.value, _et_mode.value]  (@solves: solve_seq_lengths_shape)

**level_2:**
  - `seq_dim.value`  <- [_seq_mode.value, _seq_hi.value_range, _rank.value, _batch_mode.value]  (@solves: solve_seq_dim_value)

**level_3:**
  - `batch_dim.value`  <- [_batch_mode.value, _batch_hi.value_range, _rank.value, seq_dim.value]  (@solves: solve_batch_dim_value)

**level_4:**
  - `x.shape`  <- [_rank.value, _batch_len.value, seq_dim.value, batch_dim.value]  (@solves: solve_x_shape)

**level_5:**
  - `seq_lengths.value_range`  <- [x.shape, seq_dim.value, _et_mode.value]  (@solves: solve_seq_lengths_value_range)
  - `y.shape`  <- [x.shape]  (@solves: solve_y_shape)

## Factor Coverage

- Total factors: 31 (including 11 intermediate)
- Anchor factors: 22
- Explicit constraint coverage: 8
- Built-in derivation coverage: 1
- Uncovered factors: 0
