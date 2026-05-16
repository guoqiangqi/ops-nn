# Factor Dependency Topology

## Solve Order

**level_0_intermediate (pure anchor intermediate):**
  - `_C.value`  [domain: []]
  - `_N.value`  [domain: []]
  - `_N.value_range`  [domain: [[1, 64]]]
  - `_C.value_range`  [domain: [[1, 128]]]
  - `_W_in.value_range`  [domain: [[1, 512]]]
  - `_W_in.value`  [domain: []]
  - `_H_in.value`  [domain: []]
  - `_H_in.value_range`  [domain: [[1, 512]]]

**level_0_anchors (anchor factors):**
  - `outputSize.dtype`  [domain: ['int64']]
  - `indicesDtype.exist`  [domain: [True]]
  - `indices.exist`  [domain: [True]]
  - `input.dimensions`  [domain: [3, 4]]
  - `output.format`  [domain: ['ND']]
  - `indices.format`  [domain: ['ND']]
  - `input.dtype`  [domain: ['float16', 'bfloat16', 'float32']]
  - `outputSize.value_range_int64`  [domain: [[1, 1], [1, 3], [3, 10], [10, 50], [50, 224], [224, 1000]]]
  - `output.exist`  [domain: [True]]
  - `indicesDtype.dtype`  [domain: ['string']]
  - `outputSize.length_ranges`  [domain: [[2, 2]]]
  - `indicesDtype.value`  [domain: ['int32', 'int64']]
  - `input.exist`  [domain: [True]]
  - `outputSize.exist`  [domain: [True]]
  - `input.format`  [domain: ['ND']]

**level_1:**
  - `outputSize.value_range`  <- [outputSize.dtype]  (built-in: IMPL-RANGE)
  - `output.dimensions`  <- [input.dimensions]  (@solves: solve_output_dimensions)
  - `output.dtype`  <- [input.dtype]  (@solves: solve_output_dtype)
  - `input.value_range`  <- [input.dtype]  (built-in: IMPL-RANGE)
  - `indicesDtype.value_range`  <- [indicesDtype.dtype]  (built-in: IMPL-RANGE)
  - `outputSize.length`  <- [outputSize.length_ranges]  (built-in: IMPL-LENGTH)
  - `indices.dtype`  <- [indicesDtype.value]  (@solves: solve_indices_dtype)
  - `input.shape`  <- [input.dimensions, _N.value, _C.value, _H_in.value, _W_in.value]  (@solves: solve_input_shape)
  - `outputSize.value`  <- [_H_in.value, _W_in.value, outputSize.value_range_int64]  (@solves: solve_outputSize_value)

**level_2:**
  - `indices.dimensions`  <- [output.dimensions]  (@solves: solve_indices_dimensions)
  - `output.shape`  <- [input.shape, outputSize.value]  (@solves: solve_output_shape)

**level_3:**
  - `indices.shape`  <- [output.shape]  (@solves: solve_indices_shape)

## Factor Coverage

- Total factors: 35 (including 8 intermediate)
- Anchor factors: 23
- Explicit constraint coverage: 8
- Built-in derivation coverage: 4
- Uncovered factors: 0