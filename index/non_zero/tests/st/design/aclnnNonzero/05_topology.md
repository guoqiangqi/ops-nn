# Factor Dependency Topology

## Solve Order


**level_0_anchors (anchor factors):**
  - `self.dimensions`  [domain: [0, 1, 2, 3, 4, 5, 6, 7, 8]]
  - `out.dimensions`  [domain: [2]]
  - `self.dtype`  [domain: ['float32', 'float16', 'float64', 'int32', 'int64', 'int16', 'int8', 'uint8', 'bool', 'bfloat16', 'uint16', 'uint32', 'uint64']]
  - `self.format`  [domain: ['ND']]
  - `out.dtype`  [domain: ['int64']]
  - `out.format`  [domain: ['ND']]

**level_1:**
  - `self.shape`  <- [self.dimensions]  (built-in: IMPL-SHAPE)
  - `self.value_range`  <- [self.dtype]  (built-in: IMPL-RANGE)

**level_2:**
  - `out.shape`  <- [self.shape]  (@solves: solve_out_shape)

## Factor Coverage

- Total factors: 9 (including 0 intermediate)
- Anchor factors: 6
- Explicit constraint coverage: 1
- Built-in derivation coverage: 2
- Uncovered factors: 0
