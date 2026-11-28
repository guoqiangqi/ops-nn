# L1LossGrad

English | [简体中文](./README.md)

## Applicable Products

| Product                                                      | Support |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 950PR&950DT products</term>                     |    √     |
| <term>Atlas A3 products</term>                               |    √     |
| <term>Atlas A2 products</term>                               |    √     |
| <term>Atlas 200I/500 A2 inference products</term>            |    ×     |
| <term>Atlas inference products</term>                        |    √     |
| <term>Atlas training products</term>                         |    √     |

## Function

- Operator function: Computes the gradient of the L1 loss (mean absolute error) with respect to the input predict.

- Formula:

  $$
  y = sign(predict - label) \times grads
  $$

  where sign(x) denotes the sign function of x:
  $$
  sign(x) =\begin{cases}
  1,& x>0 \\
  0,& x=0 \\
  -1,& x<0
  \end{cases}
  $$

  reduction is inherited from the forward loss and specifies the reduction mode of the loss: 'mean' divides each gradient element by the total number of elements; 'none' and 'sum' perform no extra scaling. In all three modes, the output y retains the broadcast shape of grads, predict and label.

## Parameters

- gradOutput (aclTensor*, computation input): Backward input gradient, the input `gradOutput` in the formula, an aclTensor on the Device side. The data type of gradOutput must satisfy the data type deduction rules with self and target (see [mutual deduction relationship](../../docs/en/context/deduction_relationship.md)). The shape must satisfy the [broadcast relationship](../../docs/en/context/broadcast_relationship.md) with self and target and supports 0-8 dimensions (0 dimension means a scalar input). [Non-contiguous tensors](../../docs/en/context/non_contiguous_tensor.md) are supported, and the [data format](../../docs/en/context/data_format.md) supports ND.
    - <term>Atlas A2 products</term>, <term>Atlas A3 products</term>, and <term>Ascend 950PR&950DT products</term>: The supported data types are BFLOAT16, FLOAT16, and FLOAT32.
    - <term>Atlas inference products</term> and <term>Atlas training products</term>: The supported data types are FLOAT16 and FLOAT32. BFLOAT16 is not supported.
- self (aclTensor*, computation input): The input `self` in the formula, an aclTensor on the Device side. The data type of self must satisfy the data type deduction rules with gradOutput and target (see [mutual deduction relationship](../../docs/en/context/deduction_relationship.md)). The shape must satisfy the [broadcast relationship](../../docs/en/context/broadcast_relationship.md) with gradOutput and target and supports 0-8 dimensions (0 dimension means a scalar input). [Non-contiguous tensors](../../docs/en/context/non_contiguous_tensor.md) are supported, and the [data format](../../docs/en/context/data_format.md) supports ND.
    - <term>Atlas A2 products</term>, <term>Atlas A3 products</term>, and <term>Ascend 950PR&950DT products</term>: The supported data types are BFLOAT16, FLOAT16, and FLOAT32.
    - <term>Atlas inference products</term> and <term>Atlas training products</term>: The supported data types are FLOAT16 and FLOAT32. BFLOAT16 is not supported.
- target (aclTensor*, computation input): The input `target` in the formula, an aclTensor on the Device side. The data type of target must satisfy the data type deduction rules with self and gradOutput (see [mutual deduction relationship](../../docs/en/context/deduction_relationship.md)). The shape must satisfy the [broadcast relationship](../../docs/en/context/broadcast_relationship.md) with gradOutput and self and supports 0-8 dimensions (0 dimension means a scalar input). [Non-contiguous tensors](../../docs/en/context/non_contiguous_tensor.md) are supported, and the [data format](../../docs/en/context/data_format.md) supports ND.
    - <term>Atlas A2 products</term>, <term>Atlas A3 products</term>, and <term>Ascend 950PR&950DT products</term>: The supported data types are BFLOAT16, FLOAT16, and FLOAT32.
    - <term>Atlas inference products</term> and <term>Atlas training products</term>: The supported data types are FLOAT16 and FLOAT32. BFLOAT16 is not supported.
- reduction (int64_t, computation input): Specifies the computation method of the loss function, an integer on the Host side. The supported values are 0('none') | 1('mean') | 2('sum'). 'none' means that no reduction is applied, 'mean' means that the sum of the output is divided by the number of elements in the output, and 'sum' means that the output is summed.
- gradInput (aclTensor*, computation output): The output `gradInput` in the formula, an aclTensor on the Device side. The data type of gradInput must satisfy the data type deduction rules with self (see [mutual deduction relationship](../../docs/en/context/deduction_relationship.md)). The shape is the shape after [broadcast](../../docs/en/context/broadcast_relationship.md) of the three inputs gradOutput, self, and target, and supports 0-8 dimensions (0 dimension means a scalar input). [Non-contiguous tensors](../../docs/en/context/non_contiguous_tensor.md) are supported, and the [data format](../../docs/en/context/data_format.md) supports ND.
    - <term>Atlas A2 products</term>, <term>Atlas A3 products</term>, and <term>Ascend 950PR&950DT products</term>: The supported data types are BFLOAT16, FLOAT16, and FLOAT32.
    - <term>Atlas inference products</term> and <term>Atlas training products</term>: The supported data types are FLOAT16 and FLOAT32. BFLOAT16 is not supported.

## Constraints

### Parameter Name Mapping

The aclnn interface parameter names of this operator differ from the operator prototype (IR) port names. The mapping is as follows:

| aclnn interface parameter name | IR port name | Description |
|:---|:---|:---|
| gradOutput | grads | Backward gradient input |
| self | predict | Predicted value |
| target | label | Real label |
| gradInput | y | Output gradient |

### Paths and Product Support Scope

- This operator delivers two invocation paths: graph mode (REG_OP(L1LossGrad)) and aclnn direct invocation (aclnnL1LossBackward). The "Applicable Products" above is the support scope of the aclnn path.
- The kernel binary covers the same product lines as the "Applicable Products" table (see COMPUTE_UNITS in op_kernel/CMakeLists.txt). The product × dtype support range follows the product differences of each parameter in "Parameters"; Atlas inference/training products degrade to FLOAT16 and FLOAT32 when used through the aclnn path.

### Data Type and Dimensions

- The data types of gradOutput, self, and target must satisfy the [mutual deduction relationship](../../docs/en/context/deduction_relationship.md). The deduction result must be within the supported data type range of the corresponding product and must be castable to the data type of gradInput; otherwise, 161002 is returned.
- The shapes of all inputs and outputs support 0-8 dimensions, where 0 dimension means a scalar input. More than 8 dimensions returns 161002.
- The reduction value ranges from 0('none'), 1('mean'), to 2('sum'). A value out of this range returns 161002.

### Empty Tensor

When any of gradOutput, self, and target is an empty tensor (including an axis with a length of 0), the two invocation paths behave differently. Confirm the actual path in use:

- aclnn path: aclnnL1LossBackwardGetWorkspaceSize returns success and workspaceSize is 0. No data is written to gradInput, and gradInput keeps the memory content before the invocation.
- Graph mode/kernel direct invocation path: The current implementation rejects empty tensor input and returns a failure in the tiling phase.

The difference above is the actual behavior of the current implementation. Do not assume that the two paths handle empty tensors consistently.

### inf/nan Input

The output behavior is undefined when the input contains inf or nan. This operator provides no guarantee.

### Dynamic Shape and Dynamic Rank

The operator registers the dynamic shape and dynamic rank capability flags (DynamicShapeSupportFlag and DynamicRankSupportFlag), but the public semantics of the dynamic dimension flag -1 and the dynamic rank flag -2 are undefined and not recommended to rely on.

### Data Format

- The data format only declares ND support.
- For the aclnn path, non-ND storage formats (such as FRACTAL_NZ and NCHW) are not rejected. A warning log is printed only in the FRACTAL_NZ scenario, and the precision of the computation result is not guaranteed.

### Non-contiguous Tensor

- aclnn path: Non-contiguous tensors are supported. Internally, the interface converts gradOutput, self, and target once each, writes back the output through ViewCopy, and gradInput can also be a non-contiguous tensor. The description about non-contiguous tensors in "Parameters" above applies only to this path.
- Graph mode (REG_OP)/kernel direct invocation path: The public contract does not declare non-contiguous tensor support, and the current kernel test cases cover only contiguous tensors. The non-contiguous support degree of this path is undefined.

### Deterministic Computation

- aclnnL1LossBackward is deterministic by default.

## Invocation Description

| Invocation method | Sample code                                                 | Description                                                  |
| :---------------- | :---------------------------------------------------------- | :----------------------------------------------------------- |
| aclnn API         | [test_aclnn_l1_loss_grad.cpp](examples/test_aclnn_l1_loss_grad.cpp) | Invokes the L1LossGrad operator through the [aclnnL1LossBackward](docs/aclnnL1LossBackward.md) interface. |
| GE graph mode     | -                                                           | Invokes the L1LossGrad operator by constructing a graph through the [operator IR](op_graph/l1_loss_grad_proto.h) (REG_OP(L1LossGrad)). |
