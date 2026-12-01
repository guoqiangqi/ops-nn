# SigmoidCrossEntropyWithLogits

English | [简体中文](./README.md)

## Applicable Products

| Product                                                         | Support |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 950PR&950DT products</term>                             |    √     |
| <term>Atlas A3 products</term>    |    √     |
| <term>Atlas A2 products</term> |    √     |
| <term>Atlas 200I/500 A2 inference products</term>                      |    ×     |
| <term>Atlas inference products</term>                             |    √     |
| <term>Atlas training products</term>                              |    √     |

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

<table style="table-layout: fixed; width: 910px"><colgroup>
  <col style="width: 170px">
  <col style="width: 170px">
  <col style="width: 200px">
  <col style="width: 200px">
  <col style="width: 170px">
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
      <td>FLOAT16, FLOAT, BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>target</td>
      <td>Input</td>
      <td>Label value. Must have the same data type and shape as predict.</td>
      <td>FLOAT16, FLOAT, BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>loss</td>
      <td>Output</td>
      <td>Loss value. The data type, data format, and shape are the same as predict and are derived from predict.</td>
      <td>FLOAT16, FLOAT, BFLOAT16</td>
      <td>ND</td>
    </tr>
  </tbody></table>

## Constraints

- Data type and shape consistency:

  - predict, target, and loss must have the same data type and shape.
  - The data type and shape of the output loss are derived from the input predict; when the data type or shape specified for loss is inconsistent with predict, the operator rejects the execution at the Tiling stage.

- Data type range: predict, target, and loss support only FLOAT16, FLOAT, and BFLOAT16; when the data type of predict is outside this range, the operator rejects the execution at the Tiling stage.

- Rank and per-dimension range:

  - The minimum rank is 0 (a scalar Tensor). There is no explicit maximum limit on the rank, and there is no explicit upper or lower bound on any dimension size.
  - A rank-0 scalar input is processed as a one-dimensional Tensor {1}.
  - Empty Tensors are not supported: an input (including predict, target, and loss) with any dimension of 0 or an element count of 0 is rejected by the operator at the Tiling stage. This restriction is a shape restriction added by this implementation on top of the native semantics.

- Dynamic shape and dynamic rank:

  - Dynamic shape (unknown dimensions represented by -1) and dynamic rank (UnknownRank) inputs are supported. InferShape propagates the input shape to the output loss unchanged. When an UnknownRank input (represented by -2) is propagated, the output loss is also UnknownRank.

- Data layout and contiguity:

  - The data format of predict, target, and loss is ND, and they are accessed with contiguous memory semantics.
  - Non-contiguous Tensors are not supported for either input or output: contiguous views with storage offsets, transposed/sliced/stride-modified inputs, and writes back to non-contiguous outputs are outside the support scope of this operator. Complete a contiguous copy of the input before graph construction.

- Input/output overlap and in-place modification:

  - loss is an independent output Tensor. Overlap between input and output storage and in-place modification are not supported.
  - The inputs predict and target remain unchanged after the operator is executed (input-preserving semantics).

- Behavior when constraints are not met: when any of the above constraints is not met (for example, the data types of predict and target are inconsistent, the shape of target or loss is inconsistent with predict, or an empty Tensor is passed), the operator rejects the execution at the Tiling stage with ge::GRAPH_FAILED, and the error details are output through the Ascend error log. This operator does not define any public error code values other than the standard return values of the execution framework.

## Invocation Description

| Invocation method | Sample code | Description |
| :---------------- | :--------------------------- | :--------------------------------------------------- |
| GE graph mode | [test_geir_sigmoid_cross_entropy_with_logits](examples/test_geir_sigmoid_cross_entropy_with_logits.cpp) | Calls the SigmoidCrossEntropyWithLogits operator by building a graph through the [operator IR](op_graph/sigmoid_cross_entropy_with_logits_proto.h). This sample only demonstrates the GE graph construction and invocation process; the output is only written to disk and printed element by element, without reference value comparison, so the range of numerical validation is limited. |

Build and run the sample and tests (requires an installed CANN development environment with environment variables configured):

```bash
# Build and run the GE graph mode sample
bash build.sh --run_example sigmoid_cross_entropy_with_logits graph --soc=ascend950

# Build and run the Host-side UT (operator registration, InferShape, Tiling)
bash build.sh -u --ophost --ops=sigmoid_cross_entropy_with_logits --soc=ascend950
```
