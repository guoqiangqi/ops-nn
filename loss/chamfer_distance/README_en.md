# ChamferDistance

English | [简体中文](./README.md)

## Applicable Products

| Product                                                         | Support |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 950PR&950DT products</term>                       |    √     |
| <term>Atlas A3 products</term>    |    √     |
| <term>Atlas A2 products</term>     |    √     |
| <term>Atlas 200I/500 A2 inference products</term>                      |    ×     |
| <term>Atlas inference products</term>                              |    ×     |
| <term>Atlas training products</term>                              |    ×     |

## Function

- Operator function: Computes the Chamfer Distance between two sets of 2D points. For each point in the first set, the operator finds the closest point in the second set and outputs the closest distance and the index of the closest point. It then symmetrically performs the same operation for the second set. The distance is the squared Euclidean distance, and no square root is taken.

- Formula:

  Assume that the point sets are stored separately by coordinate plane, $xyz[0]$ holds all x coordinates and $xyz[1]$ holds all y coordinates, $B$ is the number of batches, and $N$ is the number of points in each point set. Let the $i$-th point in the $b$-th batch be $p_{b,i}=(x_{b,i}, y_{b,i})$. Then:

  $$
  d(b, i, j) = (x^1_{b,i} - x^2_{b,j})^2 + (y^1_{b,i} - y^2_{b,j})^2
  $$

  $$
  \text{dist1}_{b,i} = \min_{j} d(b, i, j), \quad \text{idx1}_{b,i} = \arg\min_{j} d(b, i, j)
  $$

  $$
  \text{dist2}_{b,j} = \min_{i} d(b, i, j), \quad \text{idx2}_{b,j} = \arg\min_{i} d(b, i, j)
  $$

  Here:

  - Batches are independent of each other, and the number of points $N$ in the two point sets must be the same.
  - When tied minimum values exist, the smallest index is taken.

## Parameters

| Parameter name | Input/Output/Attribute | Description                                                         | Data type        | Data format |
| ------ | -------------- | ------------------------------------------------------------ | --------------- | -------- |
| xyz1   | Input           | First set of 2D points, with shape $(2, B, N)$: xyz1[0] holds all x coordinates, and xyz1[1] holds all y coordinates. | FLOAT16, FLOAT, BFLOAT16 | ND       |
| xyz2   | Input           | Second set of 2D points. Both the shape and data type are the same as those of xyz1.                 | FLOAT16, FLOAT, BFLOAT16 | ND       |
| dist1  | Output           | Minimum squared distance from each point in xyz1 to xyz2, with shape $(B, N)$. The data type is the same as that of xyz1. | FLOAT16, FLOAT, BFLOAT16 | ND       |
| dist2  | Output           | Minimum squared distance from each point in xyz2 to xyz1, with shape $(B, N)$. The data type is the same as that of xyz1. | FLOAT16, FLOAT, BFLOAT16 | ND       |
| idx1   | Output           | Index of the closest point corresponding to dist1. The value range is $[0, N)$, and the shape is $(B, N)$.   | INT32           | ND       |
| idx2   | Output           | Index of the closest point corresponding to dist2. The value range is $[0, N)$, and the shape is $(B, N)$.   | INT32           | ND       |

## Constraints

- The shape of xyz1 is fixed to 3 dimensions with the first dimension being 2. The first dimension contains the two coordinate planes x and y, and is not the coordinate dimension of points.
- The shape and data type of xyz2 must be the same as those of xyz1, that is, the two point sets have the same number of batches and the same number of points.
- The data types of dist1 and dist2 are the same as that of xyz1. The data types of idx1 and idx2 are fixed to INT32.
- The shape of each output is $(B, N)$, the last two dimensions of xyz1.
- In a GE graph descriptor, `-1` denotes an unknown dimension. An input `(2, -1, N)` infers output shapes `(-1, N)`. An xyz1 shape of `(-2,)` denotes unknown rank and infers unknown rank for all four outputs. Runtime inputs must have valid concrete shapes.
- Inputs and outputs use contiguous ND storage. Materialize strided views into contiguous tensors before calling the operator.
- BFLOAT16 is supported only by <term>Ascend 950PR&950DT products</term>. The data types supported by other products are FLOAT16 and FLOAT.
- When $B$ or $N$ of xyz1 is 0 (both point sets are empty at the same time), dist1, dist2, idx1, and idx2 output the corresponding empty tensors, and the operator returns normally.
- When coordinate values contain inf or nan, they participate in comparison and propagation according to IEEE rules, and no interception is performed.
- On <term>Ascend 950PR&950DT products</term>, a nonempty input must have at most `INT32_MAX + 1` points per batch so its largest index `N - 1` fits in INT32. The input size `2 × B × N × bytes per element` must fit in INT64. Device memory and framework limits determine the executable sizes.

### Validation diagnostics on Ascend 950PR/950DT

The host callback returns `ge::GRAPH_FAILED` on validation errors. The following diagnostics identify the callback checks. GE can also reject inputs that violate the prototype before invoking these callbacks. Check the return value and logs of the entry point used.

| Input error | Diagnostic |
| --- | --- |
| Input rank is not 3 | `EZ0011` |
| First dimension is not 2 or a runtime dimension is negative | `EZ0009` |
| The known dimensions of the inputs differ | Inference: `EZ0010`, Tiling: `EZ0009` |
| A point index or the input byte size exceeds its representable range | `EZ0015` |
| Input dtype is unsupported | `EZ0019` |
| The input dtypes differ | Inference: `EZ0021`, Tiling: `EZ0019` |

## Invocation Description

| Invocation method | Sample code | Description |
| -------- | -------- | ---- |
| GE graph mode | [test_geir_chamfer_distance.cpp](examples/test_geir_chamfer_distance.cpp) | Calls the ChamferDistance operator through graph construction with the [operator IR](./op_graph/chamfer_distance_proto.h). |

### Build and run the GE example

Install the CANN SDK and the operator package that matches the device on Linux. For a custom operator package, add its OPP directory (for example, `opp/vendors/<vendor>` under the install path) to `ASCEND_CUSTOM_OPP_PATH`. Run the following commands from this directory, replacing the install path and device ID as needed.

```bash
source /usr/local/Ascend/cann/bin/setenv.bash
c++ -std=c++17 \
  -I"${ASCEND_HOME_PATH}/include" \
  -I"${ASCEND_HOME_PATH}/include/ge" \
  -I"${ASCEND_HOME_PATH}/include/graph" \
  -I"${ASCEND_HOME_PATH}/opp/built-in/op_proto/inc" \
  examples/test_geir_chamfer_distance.cpp \
  -L"${ASCEND_HOME_PATH}/lib64" -lge_runner -lgraph -lgraph_base \
  -o test_geir_chamfer_distance
./test_geir_chamfer_distance 0
```

The example defaults to device 0 and creates two FLOAT point sets of shape `(2, 4, 64)`. A successful run prints the rank of each of the four outputs. See the [test notes](tests/st/arch35/README.md) for Kernel and GEIR testing and third-party comparison requirements.
