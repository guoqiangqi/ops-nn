# Factor Dependency Topology

## Solve Order


**level_0_anchors (anchor factors):**
  - `out.length_ranges`  [domain: [[1, 128]]]
  - `x1.format`  [domain: ['ND']]
  - `out.exist`  [domain: [True]]
  - `x1.dtype`  [domain: ['float32', 'float16', 'bfloat16', 'int32', 'int16', 'int8', 'uint8']]
  - `alpha.format`  [domain: ['ND']]
  - `x1.dimensions`  [domain: [0, 1, 2, 3, 4, 5, 6, 7, 8]]
  - `x2.length_ranges`  [domain: [[1, 128]]]
  - `x2.format`  [domain: ['ND']]
  - `alpha.exist`  [domain: [True]]
  - `x1.exist`  [domain: [True]]
  - `x1.length_ranges`  [domain: [[1, 128]]]
  - `x2.dimensions`  [domain: []]
  - `out.format`  [domain: ['ND']]
  - `x2.exist`  [domain: [True]]
  - `out.dimensions`  [domain: []]

**level_0:**
  - `alpha.shape`  (@solves: solve_alpha_shape)

**level_1:**
  - `x2.dtype`  <- [x1.dtype]  (@solves: solve_x2_dtype)
  - `out.dtype`  <- [x1.dtype]  (@solves: solve_out_dtype)
  - `alpha.dtype`  <- [x1.dtype]  (@solves: solve_alpha_dtype)
  - `x1.value_range`  <- [x1.dtype]  (built-in: IMPL-RANGE)
  - `x1.shape`  <- [x1.dimensions]  (built-in: IMPL-SHAPE)
  - `x1.length`  <- [x1.length_ranges]  (built-in: IMPL-LENGTH)
  - `x2.shape`  <- [x2.dimensions]  (built-in: IMPL-SHAPE)
  - `alpha.dimensions`  <- [alpha.shape]  (@solves: solve_alpha_dimensions)
  - `out.shape`  <- [out.dimensions]  (built-in: IMPL-SHAPE)

**level_2:**
  - `x2.value_range`  <- [x2.dtype]  (built-in: IMPL-RANGE)
  - `alpha.value_range`  <- [alpha.dtype]  (built-in: IMPL-RANGE)
  - `x2.length`  <- [x1.length]  (@solves: solve_x2_length)
  - `out.length`  <- [x1.length]  (@solves: solve_out_length)
  - `x1.shape_list`  <- [x1.length, x1.dimensions]  (built-in: IMPL-SHAPE-LIST)

**level_3:**
  - `x2.shape_list`  <- [x1.shape_list]  (@solves: solve_x2_shape_list)
  - `out.shape_list`  <- [x1.shape_list]  (@solves: solve_out_shape_list)

## Factor Coverage

- Total factors: 32 (including 0 intermediate)
- Anchor factors: 15
- Explicit constraint coverage: 9
- Built-in derivation coverage: 8
- Uncovered factors: 0
