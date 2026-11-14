# BatchNormGrad

English | [简体中文](./README.md)

## Product Support Status

| Product | Supported |
| :--- | :---: |
| <term>Ascend 950PR&950DT products</term> | √ |

The repository has `batch_norm_grad_binary.json` under each of `op_host/config/ascend350`, `op_host/config/ascend950`, `op_host/config/ascend960dt` and `op_host/config/ascend960pr`. Per the operator README template, support status follows what a user sees after installing the CANN package, not the platforms open-sourced in the repository; the local CANN package only confirms `ascend950`, so the table lists that row only.

## Function Description

- Operator function: computes the gradients of BatchNorm for backpropagation, producing the gradient of input x and the gradients of scale and offset.
- Inputs y_backprop and x, and output x_backprop, support FLOAT, FLOAT16 and BF16; the remaining inputs and outputs are FLOAT.

## Parameter Description

| Name | Input/Output/Attribute | Description | Data Type | Data Format |
| :--- | :--- | :--- | :--- | :--- |
| y_backprop | Input | Backpropagated gradient of the output. | FLOAT, FLOAT16, BF16 | NCDHW, NCHW, NHWC, NDHWC |
| x | Input | Input of the forward computation. | FLOAT, FLOAT16, BF16 | NCDHW, NCHW, NHWC, NDHWC |
| scale | Input | Scale parameter of the forward computation. | FLOAT | ND |
| reserve_space_1 | Input | Mean reserved by the forward computation. | FLOAT | ND |
| reserve_space_2 | Input | Intermediate value saved by the BatchNorm forward pass: the saved inverse standard deviation of x in training mode, and the running variance of x in inference mode. | FLOAT | ND |
| reserve_space_3 | Optional input | Intermediate result reserved by the forward computation. | FLOAT | ND |
| x_backprop | Output | Gradient of input x. | FLOAT, FLOAT16, BF16 | NCDHW, NCHW, NHWC, NDHWC |
| scale_backprop | Output | Gradient of scale. | FLOAT | ND |
| offset_backprop | Output | Gradient of offset. | FLOAT | ND |
| reserve_space_4 | Output | Intermediate result reserved by the backward computation. | FLOAT | ND |
| reserve_space_5 | Output | Intermediate result reserved by the backward computation. | FLOAT | ND |
| epsilon | Attribute | Numerical stability parameter, default 1e-4. | FLOAT | - |
| data_format | Attribute | Data layout, default NHWC. | STRING | - |
| is_training | Attribute | Whether training mode is used, default true. | BOOL | - |
| output_mask | Attribute | Output mask, default {true, false, false}. | LIST_BOOL | - |

## Constraint Description

- Inputs y_backprop and x, and output x_backprop, support NCDHW, NCHW, NHWC and NDHWC; the remaining inputs and outputs use ND.
- reserve_space_3 is an optional input.

## Invocation Description

| Invocation Method | Sample Code | Description |
| :--- | :--- | :--- |
| Graph-mode invocation | - | Invokes the BatchNormGrad operator by building a graph through the [operator IR](./op_graph/batch_norm_grad_proto.h) |
| TensorFlow | - | Invokes the BatchNormGrad operator through the FusedBatchNormGradV3 interface |

This operator has no examples directory. Interfaces and constraints are described in op_graph/batch_norm_grad_proto.h.
