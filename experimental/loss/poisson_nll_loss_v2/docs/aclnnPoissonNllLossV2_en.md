# aclnnPoissonNllLossV2

## Product Support

| Product | Supported |
|:-------------------------|:----------:|
|  <term>Atlas A2 series products</term>     |     Yes    |
|  <term>Atlas A3 series products</term>  |     Yes    |

## Description

- API function:

  Two-phase aclnn interface of the poisson_nll_loss_v2 experimental operator. out = exp(x) - y*x (+ logStirling).

- Formula:

  $$
  out = exp(x) - y*x (+ logStirling)
  $$

## Prototype

Each operator has a [two-phase API](../../../../docs/zh/context/two_phase_api.md). You must first call "aclnnPoissonNllLossV2GetWorkspaceSize" to obtain the input parameters and compute the required workspace size, then call "aclnnPoissonNllLossV2" to execute the computation.

```Cpp
aclnnStatus aclnnPoissonNllLossV2GetWorkspaceSize(
  const aclTensor *x,
  const aclTensor *y,
  float            param,
  aclTensor       *out,
  uint64_t        *workspaceSize,
  aclOpExecutor  **executor)
```

```cpp
aclnnStatus aclnnPoissonNllLossV2(
  void            *workspace,
  uint64_t         workspaceSize,
  aclOpExecutor   *executor,
  aclrtStream      stream)
```

## aclnnPoissonNllLossV2GetWorkspaceSize

- **x:**
  Input tensor, supports float16 / float / bfloat16, ND format.

- **y:**
  Target tensor, same shape/dtype as x.

- **param:**
  Float scalar parameter of poisson_nll_loss_v2, see the formula.

- **out:**
  Output tensor, same shape/dtype as x.

- **Return value:**

  aclnnStatus: the return status code. For details, see [aclnn return codes](../../../../docs/zh/context/aclnn_return_code.md).

## Constraints

- x and out support float16 / float / bfloat16, ND format.
- The shape of out is the same as x.

## Example

See examples/test_aclnn_poisson_nll_loss_v2.cpp.
