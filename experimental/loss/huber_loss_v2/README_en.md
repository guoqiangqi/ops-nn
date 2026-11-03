# HuberLossV2

## Product Support

| Product | Supported |
|:-------------------------|:----------:|
|  <term>Atlas A2 series products</term>     |     Yes    |
|  <term>Atlas A3 series products</term>  |     Yes    |

## Description

- Operator function:

  Huber loss with scalar delta (param): out = 0.5*d^2 if |d| < param else param*(|d| - 0.5*param), where d = x - y.

## Parameters

| Name | Input/Output | Type | Description |
|:------|:--------:|:----:|:-----|
| x     | Input    | tensor | Input tensor, supports float16 / float / bfloat16, ND format |
| y     | Input    | tensor | Target tensor, same shape/dtype as x, ND format |
| param | Input    | float  | Scalar delta parameter, see the formula |
| out   | Output   | tensor | Output tensor, same shape/dtype as x |

## Constraints

- Input tensors must be contiguous (AutoContiguous).

## Supported Product Series

- Atlas A2 training series products (ascend910b / ascend910_93)

## Example

See examples/test_aclnn_huber_loss_v2.cpp and docs/aclnnHuberLossV2.md.
