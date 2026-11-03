# PoissonNllLossV2

## Product Support

| Product | Supported |
|:-------------------------|:----------:|
|  <term>Atlas A2 series products</term>     |     Yes    |
|  <term>Atlas A3 series products</term>  |     Yes    |

## Description

- Operator function:

  out = exp(x) - y*x (+ logStirling).

## Parameters

| Name | Input/Output | Type | Description |
|:------|:--------:|:----:|:-----|
| x     | Input    | tensor | Input tensor, supports float16 / float / bfloat16, ND format |
| y     | Input    | tensor | Target tensor, same shape/dtype as x, ND format |
| param | Input    | float  | Scalar computation parameter, see the formula |
| out   | Output   | tensor | Output tensor, same shape/dtype as x |

## Constraints

- Input tensors must be contiguous (AutoContiguous).

## Supported Product Series

- Atlas A2 training series products (ascend910b / ascend910_93)

## Example

See examples/test_aclnn_poisson_nll_loss_v2.cpp and docs/aclnnPoissonNllLossV2.md.
