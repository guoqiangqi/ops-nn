# aclnnReluGradV3

## Product support

| Product | Supported |
| --- | :---: |
| Atlas A2 series | Yes |

## Function

Computes the ReLU gradient:

$$
`grad_input = (x > 0) ? grad_output : 0`
$$

The API uses two phases: call `aclnnReluGradV3GetWorkspaceSize` to validate inputs and obtain the workspace size and executor, then call `aclnnReluGradV3` to enqueue execution.

## Function prototypes

```Cpp
aclnnStatus aclnnReluGradV3GetWorkspaceSize(
    const aclTensor* x,
    const aclTensor* y,
    aclTensor*       z,
    uint64_t*        workspaceSize,
    aclOpExecutor**  executor)
```

```Cpp
aclnnStatus aclnnReluGradV3(
    void            *workspace,
    uint64_t         workspaceSize,
    aclOpExecutor   *executor,
    aclrtStream      stream)
```

## `aclnnReluGradV3GetWorkspaceSize` parameters

| Parameter | Direction | Description | Shape and type requirements |
| --- | --- | --- | --- |
| `x` | Input | Input to the forward ReLU. | Must be broadcast-compatible with `y`; data types must match. |
| `y` | Input | Upstream gradient (`grad_output`). | Must be broadcast-compatible with `x`; data types must match. |
| `z` | Output | Gradient result (`grad_input`). | Its shape must equal the broadcast result of `x` and `y`; data type must match the inputs. |
| `workspaceSize` | Output | Required device workspace size. | — |
| `executor` | Output | Executor containing the operator execution. | — |

Broadcasting follows NumPy-style, right-aligned rules: each pair of aligned dimensions must be equal or one of them must be 1. The output rank must fit the operator's supported rank limit.

## Return values

The first-phase API returns `aclnnStatus`. It reports an error when an input pointer is null, an input data type is unsupported, `x` and `y` are not broadcast-compatible, or `z` does not have the resulting broadcast shape.

## `aclnnReluGradV3` parameters

| Parameter | Direction | Description |
| --- | --- | --- |
| `workspace` | Input | Device workspace address. |
| `workspaceSize` | Input | Workspace size returned by `aclnnReluGradV3GetWorkspaceSize`. |
| `executor` | Input | Executor returned by `aclnnReluGradV3GetWorkspaceSize`. |
| `stream` | Input | Stream on which to enqueue the operation. |

See [test_aclnn_relu_grad_v3.cpp](../examples/test_aclnn_relu_grad_v3.cpp) for an API call and general broadcast example.
