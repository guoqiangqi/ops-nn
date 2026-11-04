# Centralization

English | [简体中文](./README.md)

## Applicable Products

| Product | Support |
| :--- | :---: |
| <term>Ascend 950PR&950DT products</term> | √ |
| <term>Atlas A3 products</term> | √ |
| <term>Atlas A2 products</term> | √ |
| <term>Atlas 200I/500 A2 inference products</term> | √ |
| <term>Atlas inference products</term> | × |
| <term>Atlas training products</term> | √ |

## Function

- Operator function: Computes the mean of the input tensor on the specified axes and elementwise subtracts it from the corresponding elements of the input.
- Formula:

  $$
  y = x - mean(x, axes)
  $$

## Parameters

| Parameter name | Input/Output/Attribute | Description | Data type | Data format | Constraints |
| :--- | :--- | :--- | :--- | :--- | :--- |
| x | Input | Tensor to be centralized. | FLOAT, FLOAT16 | ND | The rank is 1 to 8. Each execution-time dimension and the total number of input elements must not exceed 9223372036854775807. Dynamic shape/rank graph building is supported, and each dimension must already be determined at execution time. Empty tensors are supported. |
| axes | Attribute | Mean reduction axes. | LIST_INT | - | Optional, with the default value `{-1}`. Negative axes are supported, and the range is `[-rank, rank)`. Duplicate axes are deduplicated. If the parameter is not set, the last axis is used. An explicitly empty list indicates no reduction (the output is 0). |
| y | Output | Centralization result. | FLOAT, FLOAT16 | ND | The shape, dtype, and format are the same as those of x. |

## Constraints

- <term>Ascend 950PR&950DT products</term>:
  - Only ND is supported. FRACTAL_NZ and FRACTAL_Z are not supported.
  - Dynamic shape/rank graph building is supported, and each dimension must already be determined at execution time (unresolved `-1` or unknown rank is rejected by tiling).
  - Empty tensors are supported, and the output keeps the same shape and dtype as the input.
  - For parameter-level constraints (dtype; rank; default value, range, deduplication, and empty list of axes; shape consistency), see the "Parameters" table.

## Invocation Description

| Invocation method | Sample code | Description |
| :--- | :--- | :--- |
| Graph-mode invocation | [test_geir_centralization](examples/test_geir_centralization.cpp) | Calls the Centralization operator by building a graph through the operator IR. The IR definition is in [centralization_proto.h](op_graph/centralization_proto.h). |
| TensorFlow parsing path | - | Executed through GE parsing with the TensorFlow custom operator `Centralization` (OriginOpType=Centralization); x is the input, y is the output, and `axes` is `list(int)` in the TF graph and optional on the GE IR side (default `{-1}`). |

Currently, the GE graph mode and the TensorFlow parsing path are supported, and no dedicated aclnn, PyTorch, or ONNX interface is provided. This operator supports only the ND format and does not support FRACTAL_NZ, FRACTAL_Z, or other formats.
