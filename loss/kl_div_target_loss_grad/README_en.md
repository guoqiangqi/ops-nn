# KlDivTargetLossGrad

English | [简体中文](./README.md)

## Applicable Products

|Product             |  Support  |
|:-------------------------|:----------:|
|  <term>Ascend 950PR&950DT products</term>   |     √    |
|  <term>Atlas A3 products</term>  |     ×    |
|  <term>Atlas A2 products</term>     |     ×    |
|  <term>Atlas 200I/500 A2 inference products</term>    |     ×    |
|  <term>Atlas inference products</term>     |     ×    |
|  <term>Atlas training products</term>    |     ×    |

## Function

- Operator function: Performs the target backward computation for the result of the [aclnnKlDiv](https://gitcode.com/cann/ops-math/blob/master/math/kl_div_v2/docs/aclnnKlDiv.md) API.

- Formula:

$$
out =
\begin{cases}
gradOutput * (log(target) - self + 1), ~~~~~~~~~~~~~~~~~~~~~~~~~logTarget=False \\
gradOutput * exp(target) * (target - self +1), ~~~~~~~~~~logTarget=True
\end{cases}
$$

  Then scale the gradient according to `reduction`:

$$
out = \begin{cases}
out, & reduction = none \\
out, & reduction = sum \\
out / N_{total}, & reduction = mean \\
out / N_{batch}, & reduction = batchmean
\end{cases}
$$

  where $N_{total}$ is the total number of elements of `self`, and $N_{batch}$ is the size of the 0th dimension of `self` (batch size).

## Parameters

<table style="undefined;table-layout: fixed; width: 1420px"><colgroup>
  <col style="width: 215px">
  <col style="width: 163px">
  <col style="width: 287px">
  <col style="width: 439px">
  <col style="width: 135px">
  </colgroup>
  <thead>
      <tr>
        <th>Parameter name</th>
        <th>Input/Output/Attribute</th>
        <th>Description</th>
        <th>Data type</th>
        <th>Data format</th>
      </tr></thead>
    <tbody>
      <tr>
        <td>gradOutput</td>
        <td>Input</td>
        <td>Backward input gradient, gradOutput in the formula. Its shape must be able to broadcast to the shape of self, that is, the broadcast result of self and gradOutput is the same as the shape of self. The rank must not exceed 8.</td>
        <td>FLOAT, FLOAT16, BFLOAT16</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>self</td>
        <td>Input</td>
        <td>Input tensor, self in the formula. Its shape determines the shape of the output out; the shapes of gradOutput and target must be able to broadcast to the shape of self. The rank must not exceed 8.</td>
        <td>FLOAT, FLOAT16, BFLOAT16</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>target</td>
        <td>Input</td>
        <td>Input tensor, target in the formula. Its shape must be able to broadcast to the shape of self, that is, the broadcast result of self and target is the same as the shape of self (target can only be broadcast up to the shape of self). The rank must not exceed 8.</td>
        <td>FLOAT, FLOAT16, BFLOAT16</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>reduction</td>
        <td>Attribute</td>
        <td>Specifies the reduction method applied to the output. 0(none) | 1(mean) | 2(sum) | 3(batchmean) are supported.
            <ul>
            <li>0(none): No reduction is applied</li>
            <li>1(mean): The sum of the output is divided by the total number of elements of self (out has the same shape as self)</li>
            <li>2(sum): The output is summed</li>
            <li>3(batchmean): The sum of the output is divided by the size of the 0th dimension of self (batch size)</li>
            </ul>
        </td>
        <td>STRING</td>
        <td>-</td>
      </tr>
      <tr>
        <td>logTarget</td>
        <td>Attribute</td>
        <td>Whether to convert target to the log space.</td>
        <td>BOOL</td>
        <td>-</td>
      </tr>
      <tr>
        <td>out</td>
        <td>Output</td>
        <td>Output loss gradient, out in the formula. Its shape is the same as that of self.</td>
        <td>FLOAT, FLOAT16, BFLOAT16</td>
        <td>ND</td>
      </tr>
    </tbody></table>

## Constraints

- Only the ND data format is supported.
- The data types of gradOutput, self, target, and out must be the same, and only FLOAT, FLOAT16, and BFLOAT16 are supported.
- The shape of out must be the same as the shape of self.
- The shapes of gradOutput and target must be able to broadcast to the shape of self respectively, that is, the broadcast results of broadcast(self, gradOutput) and broadcast(self, target) must both be the same as the shape of self (target can only be broadcast up to the shape of self along broadcast dimensions, and the broadcast result must not exceed the shape of self). Otherwise, ACLNN_ERR_PARAM_INVALID (161002) is returned when calling the aclnn API.
- The ranks of gradOutput, self, target, and out must not exceed 8.
- When reduction is mean or batchmean, self must not be an empty tensor (with a dimension of size 0); otherwise an error is reported in the tiling stage. The scaling factor is based on the total number of elements of self (mean) or the size of the 0th dimension of self (batchmean).
- Empty tensor (with a zero-length dimension or zero elements in total): when self is an empty tensor, the first-stage API called through the aclnn API directly returns ACLNN_SUCCESS with workspaceSize being 0, no device computation is issued, and the content of out remains unchanged.
- When calling the aclnn API, all input shapes must be determined; unknown dimensions are not supported.

## Invocation Description

| Invocation method | Invocation sample                                                                   | Description                                                           |
|--------------|------------------------------------------------------------------------|--------------------------------------------------------------|
| aclnn invocation | [test_aclnn_kl_div_target_backward](./examples/test_aclnn_kl_div_target_backward.cpp) | Calls the KlDivTargetLossGrad operator through the [aclnnKlDivTargetBackward](./docs/aclnnKlDivTargetBackward_en.md) interface. |
