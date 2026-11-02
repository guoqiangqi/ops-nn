# InplaceApplyKerasMomentum

English | [简体中文](./README.md)

## Applicable Products

| Product | Support |
|:-----|:-------:|
| <term>Ascend 950PR&950DT products</term> | √ |
| <term>Atlas A3 products</term>| x |
| <term>Atlas A2 products</term> | x |
| <term>Atlas 200I/500 A2 inference products</term> | × |
| <term>Atlas inference products</term> | × |
| <term>Atlas training products</term> | × |

## Function

- Operator function: Performs a single-step parameter update of the Keras Momentum optimizer. It updates the momentum accumulation accum based on the momentum coefficient momentum, the learning rate lr, and the gradient grad, and updates the weight parameter var in-place (inplace semantics) in standard mode or Nesterov mode. This is the dual-output version: both var and accum are explicitly output and written back in-place. It matches the computation semantics of the `tf.raw_ops.ResourceApplyKerasMomentum` interface in TensorFlow.

- Formula:

  $$
  accum_{new} = momentum \cdot accum - lr \cdot grad
  $$

  - Standard mode (use_nesterov = False):

  $$
  var_{new} = var + accum_{new}
  $$

  - Nesterov mode (use_nesterov = True):

  $$
  var_{new} = var + momentum \cdot accum_{new} - lr \cdot grad
  $$

  Where `momentum` is the momentum coefficient, `lr` is the learning rate, `grad` is the current gradient, `accum` is the momentum accumulation, and `var` is the weight parameter to be updated. State write-back (inplace semantics): `accum ← accum_new` and `var ← var_new`.

## Parameters

| Parameter name | Input/Output/Attribute | Description | Data type | Data format |
|:-------|:--------------|:-----|:--------|:--------|
| var | Input | Weight parameter to be updated, corresponding to var in the formula. It comes from Variable. | FLOAT16, FLOAT, BFLOAT16 | ND |
| accum | Input | Momentum accumulation, corresponding to accum in the formula. Its shape/dtype must be the same as those of var. | FLOAT16, FLOAT, BFLOAT16 | ND |
| lr | Input | Learning rate, corresponding to lr in the formula. It is a scalar tensor. | FLOAT | ND |
| grad | Input | Current gradient tensor, corresponding to grad in the formula. Its shape/dtype must be the same as those of var. | FLOAT16, FLOAT, BFLOAT16 | ND |
| momentum | Input | Momentum coefficient, corresponding to momentum in the formula. It is a scalar tensor. | FLOAT | ND |
| use_locking | Attribute | Whether to lock. NPU single-stream execution ignores it; the attribute is kept for TF compatibility. The default is False. | Bool | - |
| use_nesterov | Attribute | Whether to use Nesterov momentum. When it is True, the var update formula switches to Nesterov mode. The default is False. | Bool | - |
| var | Output | Updated var tensor, sharing Device memory with the input var (inplace). | FLOAT16, FLOAT, BFLOAT16 | ND |
| accum | Output | Updated accum tensor, sharing Device memory with the input accum (inplace). | FLOAT16, FLOAT, BFLOAT16 | ND |

## Constraints

- var, accum, and grad must have the same data type and shape.
- lr and momentum must be scalar tensors with data type FLOAT.
- The outputs var and accum have the same shape as the input var (inplace semantics).
- Broadcasting (broadcast) is not supported.

## Invocation Description

| Invocation method | Invocation sample | Description |
|:--------|:--------|:-----|
| GE graph mode | [test_geir_inplace_apply_keras_momentum](examples/arch35/test_geir_inplace_apply_keras_momentum.cpp) | Invokes the InplaceApplyKerasMomentum operator through the operator IR-based [graph construction](op_graph/inplace_apply_keras_momentum_proto.h) method. |
