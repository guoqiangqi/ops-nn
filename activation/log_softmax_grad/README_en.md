# LogsoftmaxGrad

English | [简体中文](./README.md)


This directory contains only the aclnn interface corresponding to the LogsoftmaxGrad operator. If you want to contribute the AscendC implementation of this operator, refer to the [contribution process](../../CONTRIBUTING_en.md).

## Constraints

- The rank of each input tensor must not exceed 8; a rank greater than 8 is rejected with `EZ0012` during host inference (graph compilation).

## Invocation Description

| Invocation Method | Sample Code | Description |
| --- | --- | --- |
| aclnn invocation | [test\_aclnn\_log\_softmax\_grad](./examples/test_aclnn_log_softmax_grad.cpp) | Invokes the log_softmax_grad operator through the [aclnnLogSoftmaxBackward](./docs/aclnnLogSoftmaxBackward_en.md) APIs |
