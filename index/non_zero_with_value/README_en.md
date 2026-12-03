# NonZeroWithValue

English | [简体中文](./README.md)

## Applicable Products

The table covers the artifacts delivered by this directory. Refer to the applicable CANN version documentation for built-in operator support on other products.

| Product                                                         | Support |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 950PR&950DT products</term>                       |    √     |
| <term>Atlas A3 products</term>    |    ×     |
| <term>Atlas A2 products</term>     |    ×     |
| <term>Atlas 200I/500 A2 inference products</term>                      |    ×     |
| <term>Atlas inference products</term>                              |    ×     |
| <term>Atlas training products</term>                              |    ×     |

## Function

- Operator function: finds the non-zero elements of the 2D input `x`. With a static max-size, the three outputs `value`, `index`, and `count` are returned at one time, and the valid length is given by `count`.
- Computation description:
  - `value`: the values of the non-zero elements.
  - `index`: the coordinates of the non-zero elements, flattened in coordinate-major order (`[2, numel]`, the first half is row numbers and the second half is column numbers).
  - `count`: the number of non-zero elements.
  - The non-zero determination follows the IEEE semantics: nan and ±inf are counted as non-zero, and -0.0 is regarded as zero. The traversal is in row-major order, and the result is deterministic.

## Parameters

<table style="undefined;table-layout: fixed; width: 980px"><colgroup>
  <col style="width: 100px">
  <col style="width: 150px">
  <col style="width: 280px">
  <col style="width: 330px">
  <col style="width: 120px">
  </colgroup>
  <thead>
    <tr>
      <th>Parameter name</th>
      <th>Input/Output/Attribute</th>
      <th>Description</th>
      <th>Data type</th>
      <th>Data format</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>x</td>
      <td>Input</td>
      <td>The target tensor to be computed, strictly 2D.</td>
      <td>DOUBLE, FLOAT, FLOAT16, INT8, UINT8, INT16, UINT16, INT32, UINT32, INT64, UINT64, BOOL</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>value</td>
      <td>Output</td>
      <td>The values of the non-zero elements. The data type is the same as x. It is a static max-size output, and the shape is [row*col].</td>
      <td>DOUBLE, FLOAT, FLOAT16, INT8, UINT8, INT16, UINT16, INT32, UINT32, INT64, UINT64, BOOL</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>index</td>
      <td>Output</td>
      <td>The coordinates of the non-zero elements, flattened in coordinate-major order. The shape is [2*row*col].</td>
      <td>INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>count</td>
      <td>Output</td>
      <td>The number of non-zero elements. The shape is [1].</td>
      <td>INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>transpose</td>
      <td>Optional attribute</td>
      <td>Specifies the layout of index. Defaults to true. Only true (coordinate-major order) is supported.</td>
      <td>BOOL</td>
      <td>-</td>
    </tr>
    <tr>
      <td>dtype</td>
      <td>Optional attribute</td>
      <td>Specifies the output data type of index. Defaults to INT32. Only INT32 is supported.</td>
      <td>INT</td>
      <td>-</td>
    </tr>
  </tbody></table>

## Constraints

- At execution time, `x` must have rank 2. Tiling rejects an input whose element count `row * col` exceeds `INT32_MAX` (2³¹−1).
- In a GE graph with known rank 2, `-1` denotes an unknown dimension. If either dimension is unknown, shape inference sets `value` and `index` to `[-1]` and `count` to `[1]`. The input shape `[-2]` denotes unknown rank. In this case, all three inferred output shapes are `[-2]`.
- Once the input dimensions are known, `value` and `index` are sized for their maximum capacity. `count` gives the valid length.
- Deterministic Computation: deterministic by default.

The following operator callbacks return `ge::GRAPH_FAILED` when they reject an input. The `EZ` codes below identify operator diagnostics. The GE API determines the status returned to callers.

| Rejection condition | Validation stage | Diagnostic code |
| ------------------- | ---------------- | --------------- |
| The input rank is known and differs from 2 | InferShape or tiling | `EZ0012` |
| Output sizes cannot be safely inferred from the known input shape, for example when `2 * row * col` exceeds INT64 range | InferShape | `EZ0015` |
| The input element count exceeds `INT32_MAX` | Tiling | `EZ0015` |
| `transpose=false` | Tiling | `EZ0026` |
| `dtype` specifies a type other than INT32 | GEIR InferDataType or Tiling on the direct kernel route | `EZ0026` |

## Invocation Description

| Invocation method   | Sample code                                                     | Description                                                         |
| ---------- | ------------------------------------------------------------ | ------------------------------------------------------------ |
| Graph-mode invocation | [test_geir_non_zero_with_value](examples/test_geir_non_zero_with_value.cpp) | Invoke the NonZeroWithValue operator by constructing a graph through the [operator IR](op_graph/non_zero_with_value_proto.h). |
| TensorFlow graph import | — | The CANN [TensorFlow adapter](framework/non_zero_with_value_tf_plugin.cpp) recognizes nodes with the original type `NonZeroWithValue` and maps `output_type` to the GE attribute `dtype`. The index type must be INT32, and `transpose` must be `true`. |

### Build and Run the GE Sample

Install the CANN development toolkit and the matching operator package on a Linux system with an Ascend 950PR or 950DT device. The sample uses GE headers and shared libraries from the toolkit and the built-in operator prototype header `array_ops.h` from the operator package. For setup and graph construction details, see [Operator Invocation](../../docs/en/invocation/quick_op_invocation.md).

Run the following commands from this directory. Set `CANN_INSTALL_PATH` to the local CANN installation directory. The environment script sets `ASCEND_HOME_PATH`.

```bash
CANN_INSTALL_PATH=/usr/local/Ascend/cann
source "${CANN_INSTALL_PATH}/bin/setenv.bash"
c++ -std=c++17 \
  -I"${ASCEND_HOME_PATH}/include" \
  -I"${ASCEND_HOME_PATH}/include/ge" \
  -I"${ASCEND_HOME_PATH}/include/graph" \
  -I"${ASCEND_HOME_PATH}/opp/built-in/op_proto/inc" \
  examples/test_geir_non_zero_with_value.cpp \
  -L"${ASCEND_HOME_PATH}/lib64" -lge_runner -lgraph -lgraph_base \
  -o test_geir_non_zero_with_value
./test_geir_non_zero_with_value
```

The sample uses device 0 and runs built-in FLOAT, INT32, and BOOL inputs. No input files are required. A successful run prints the output data types and shape sizes, followed by a graph execution success message for each case.
