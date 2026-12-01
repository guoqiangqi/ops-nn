# Factor Dependency Topology

## Solve Order


**level_0_anchors (anchor factors):**
  - `x.dimensions`  [domain: [0, 1, 2, 3, 4, 5, 6, 7, 8]]
  - `y.format`  [domain: ['ND']]
  - `x.dtype`  [domain: ['float32', 'float16', 'float64', 'int32', 'int64', 'int16', 'int8', 'uint8', 'bool', 'bfloat16', 'uint16', 'uint32', 'uint64']]
  - `y.dtype`  [domain: ['int64', 'int32']]
  - `transpose.value`  [domain: [True, False]]
  - `x.format`  [domain: ['ND']]
  - `y.dimensions`  [domain: [2]]

**level_1:**
  - `x.shape`  <- [x.dimensions]  (built-in: IMPL-SHAPE)
  - `x.value_range`  <- [x.dtype]  (built-in: IMPL-RANGE)

**level_2:**
  - `y.shape`  <- [x.shape, transpose.value]  (@solves: solve_y_shape)

## Factor Coverage

- Total factors: 10 (including 0 intermediate)
- Anchor factors: 7
- Explicit constraint coverage: 1
- Built-in derivation coverage: 2
- Uncovered factors: 0
