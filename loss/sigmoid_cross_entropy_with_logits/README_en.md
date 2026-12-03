# SigmoidCrossEntropyWithLogits

English | [简体中文](./README.md)

## Applicable Products

| Product                                                         | Support |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 950PR/Ascend 950DT products</term>                             |    √     |
| <term>Atlas A3 training series products/Atlas A3 inference series products</term>    |    √     |
| <term>Atlas A2 training series products/Atlas A2 inference series products</term> |    √     |
| <term>Atlas 200I/500 A2 inference products</term>                      |    ×     |
| <term>Atlas inference products</term>                             |    √     |
| <term>Atlas training products</term>                              |    √     |

> Notes:
> - Ascend 950PR/950DT and Ascend 960 series products are provided by the Ascend C implementation in this repository (corresponding to ascend950/ascend350/ascend960dt registered in def.cpp); Atlas A3/A2 and Atlas inference/training products are provided by the canndev TBE implementation; Atlas 200I/500 A2 has no corresponding binary configuration and is not supported.

## Function

- Operator function: Computes the Sigmoid Cross Entropy loss between input logits and label target.

- Formula:

  $$
  \text{loss} = \max(\text{predict}, 0) - \text{predict} \times \text{target} + \log(1 + \exp(-|\text{predict}|))
  $$

  Here:

  - predict is the input logits
  - target is the label value
  - loss is the computed loss value

## Parameters

<table style="undefined;table-layout: fixed; width: 980px"><colgroup>
  <col style="width: 100px">
  <col style="width: 150px">
  <col style="width: 280px">
  <col style="width: 330px">
  <col style="width: 120px">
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
      <td>predict</td>
      <td>Input</td>
      <td>Prediction logits.</td>
      <td>fp16, bf16, fp32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>target</td>
      <td>Input</td>
      <td>Label value.</td>
      <td>fp16, bf16, fp32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>loss</td>
      <td>Output</td>
      <td>Loss value. The shape is the same as input predict.</td>
      <td>fp16, bf16, fp32</td>
      <td>ND</td>
    </tr>
  </tbody></table>

## Constraints

- Data type and format: predict, target, and loss must have the same data type, and only fp16, bf16, and fp32 are supported. Only the ND data format is supported.
- Shape and rank: predict, target, and loss must have the same shape. The implementation in this repository does not explicitly limit the rank (the operator is registered with dynamic rank support), and the test cases in this repository cover rank 1 to 5. A rank-0 scalar input is processed as a 1D tensor with shape (1,).
- Empty tensor: Inputs with 0 elements are not supported. The tiling check fails and the invocation returns a failure status.
- Dynamic shape and dynamic rank: The operator is registered with dynamic shape and dynamic rank support (both DynamicShapeSupportFlag and DynamicRankSupportFlag are true). When the input is of unknown rank (-2), loss is also inferred as unknown rank; after concretization, the shape consistency constraint above must still be satisfied.
- Non-contiguous tensor: This operator does not provide non-contiguous tensor semantics. In GE graph mode, the contiguity of tensors is converted by the graph compiler.
- In-place and memory overlap: loss is an independent output and does not support in-place reuse or memory overlap with predict or target.
- Constraint violation behavior: Scenarios such as the predict data type not within the supported data types (fp16, bf16, fp32), the data type of target or loss inconsistent with predict, the shape of target or loss inconsistent with predict, or an empty tensor input are intercepted by the tiling check, and a failure status is returned in GE graph mode.

## Invocation Description

| Invocation method | Sample code | Description |
| ---------------- | --------------------------- | --------------------------------------------------- |
| GE graph mode | - | Calls the SigmoidCrossEntropyWithLogits operator by building a graph with the [operator IR](op_graph/sigmoid_cross_entropy_with_logits_proto.h). |
