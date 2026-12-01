# Factor Dependency Topology

## Solve Order


**level_0_anchors (anchor factors):**
  - `x1.format`  [domain: ['ND']]
  - `x1.dtype`  [domain: ['float32', 'float16', 'bfloat16', 'int32', 'int16', 'int8', 'uint8']]
  - `x1.exist`  [domain: [True]]
  - `x1.length_ranges`  [domain: [[1, 256]]]
  - `alpha.exist`  [domain: [True]]
  - `out.length_ranges`  [domain: [[1, 256]]]
  - `x2.length_ranges`  [domain: [[1, 256]]]
  - `x1.dimensions`  [domain: [0, 1, 2, 3, 4, 5, 6, 7, 8]]
  - `x2.format`  [domain: ['ND']]
  - `out.format`  [domain: ['ND']]
  - `x2.exist`  [domain: [True]]
  - `out.exist`  [domain: [True]]

**level_1:**
  - `x2.dtype`  <- [x1.dtype]  (@solves: solve_x2_dtype)
  - `out.dtype`  <- [x1.dtype]  (@solves: solve_out_dtype)
  - `alpha.dtype`  <- [x1.dtype]  (@solves: solve_alpha_dtype)
  - `x1.value_range`  <- [x1.dtype]  (built-in: IMPL-RANGE)
  - `x1.length`  <- [x1.length_ranges]  (built-in: IMPL-LENGTH)
  - `x1.shape`  <- [x1.dimensions]  (built-in: IMPL-SHAPE)

**level_2:**
  - `x2.value_range`  <- [x2.dtype]  (built-in: IMPL-RANGE)
  - `alpha.value_range`  <- [alpha.dtype]  (built-in: IMPL-RANGE)
  - `x2.length`  <- [x1.length]  (@solves: solve_x2_length)
  - `out.length`  <- [x1.length]  (@solves: solve_out_length)
  - `x1.shape_list`  <- [x1.length, x1.dimensions]  (built-in: IMPL-SHAPE-LIST)

**level_3:**
  - `alpha.value`  <- [alpha.value_range, alpha.dtype]  (built-in: IMPL-SCALAR-VALUE)
  - `x2.shape_list`  <- [x1.shape_list]  (@solves: solve_x2_shape_list)
  - `out.shape_list`  <- [x1.shape_list]  (@solves: solve_out_shape_list)

## Factor Coverage

- Total factors: 26 (including 0 intermediate)
- Anchor factors: 12
- Explicit constraint coverage: 7
- Built-in derivation coverage: 7
- Uncovered factors: 0
