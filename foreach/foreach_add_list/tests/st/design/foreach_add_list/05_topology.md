# Factor Dependency Topology

## Solve Order


**level_0_anchors (anchor factors):**
  - `x2.length_ranges`  [domain: [[1, 128]]]
  - `y.format`  [domain: ['ND']]
  - `x1.dimensions`  [domain: [0, 1, 2, 3, 4, 5, 6, 7, 8]]
  - `y.length_ranges`  [domain: [[1, 128]]]
  - `alpha.exist`  [domain: [True]]
  - `alpha.format`  [domain: ['ND']]
  - `x1.dtype`  [domain: ['float16', 'float32', 'int32', 'bfloat16', 'int16', 'int8', 'uint8']]
  - `x1.format`  [domain: ['ND']]
  - `x1.exist`  [domain: [True]]
  - `x2.exist`  [domain: [True]]
  - `x1.length_ranges`  [domain: [[1, 128]]]
  - `y.exist`  [domain: [True]]
  - `x2.format`  [domain: ['ND']]

**level_0:**
  - `alpha.shape`  (@solves: solve_alpha_shape)

**level_1:**
  - `x1.shape`  <- [x1.dimensions]  (built-in: IMPL-SHAPE)
  - `x2.dtype`  <- [x1.dtype]  (@solves: solve_x2_dtype)
  - `y.dtype`  <- [x1.dtype]  (@solves: solve_y_dtype)
  - `alpha.dtype`  <- [x1.dtype]  (@solves: solve_alpha_dtype)
  - `x1.value_range`  <- [x1.dtype]  (built-in: IMPL-RANGE)
  - `x1.length`  <- [x1.length_ranges]  (built-in: IMPL-LENGTH)
  - `alpha.dimensions`  <- [alpha.shape]  (@solves: solve_alpha_dimensions)

**level_2:**
  - `x2.value_range`  <- [x2.dtype]  (built-in: IMPL-RANGE)
  - `alpha.value_range`  <- [alpha.dtype]  (built-in: IMPL-RANGE)
  - `x2.length`  <- [x1.length]  (@solves: solve_x2_length)
  - `y.length`  <- [x1.length]  (@solves: solve_y_length)
  - `x1.shape_list`  <- [x1.length, x1.dimensions]  (built-in: IMPL-SHAPE-LIST)

**level_3:**
  - `x2.shape_list`  <- [x1.shape_list]  (@solves: solve_x2_shape_list)
  - `y.shape_list`  <- [x1.shape_list]  (@solves: solve_y_shape_list)

## Factor Coverage

- Total factors: 28 (including 0 intermediate)
- Anchor factors: 13
- Explicit constraint coverage: 9
- Built-in derivation coverage: 6
- Uncovered factors: 0
