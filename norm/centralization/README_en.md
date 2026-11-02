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

| Parameter name | Input/Output/Attribute | Description | Data type | Data format |
| :--- | :--- | :--- | :--- | :--- |
| x | Input | Tensor to be centralized. The rank is 1 to 8, and each dimension must be a concrete non-negative integer at execution time. | FLOAT, FLOAT16 | ND |
| axes | Attribute | Mean reduction axes, LIST_INT, with the default value `{-1}`. Negative axes are supported. The axes must be unique and within `[-rank, rank)`. When it is not set or is set to empty, the last axis is used. | LIST_INT | - |
| y | Output | Has the same shape and dtype as x. | FLOAT, FLOAT16 | ND |

## Constraints

- <term>Ascend 950PR&950DT products</term>:
  - The input and output must have the same shape and dtype. The reduction axes must be unique and within the valid range.
  - Dynamic shape/rank graph building is supported. Each dimension must already be determined at execution time.
  - Empty tensors are supported, and the output keeps the same shape and dtype as the input.
  - The input and output support the ND format.

## Invocation Description

| Invocation method | Sample code | Description |
| :--- | :--- | :--- |
| Graph-mode invocation | [test_geir_centralization](examples/test_geir_centralization.cpp) | Calls the Centralization operator by building a graph through the operator IR. |

Currently, the GE graph mode and the TensorFlow parsing path are supported, and no dedicated aclnn, PyTorch, or ONNX interface is provided.
