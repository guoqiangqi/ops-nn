# CosineEmbeddingLoss

English | [简体中文](./README.md)

## Applicable Products

|Product             |  Support  |
|:-------------------------|:----------:|
|  <term>Ascend 950PR&950DT products</term>   |     √    |
|  <term>Atlas 350 accelerator card</term> (`ascend350`) | √ |
|  <term>Atlas A3 products</term>  |     ×    |
|  <term>Atlas A2 products</term>     |     ×    |
|  <term>Atlas 200I/500 A2 inference products</term>    |     ×    |
|  <term>Atlas inference products</term>     |     ×    |
|  <term>Atlas training products</term>    |     ×    |

## Function

- Operator function: Computes the cosine embedding loss of two input tensors. `x1` and `x2` are first broadcast to a common shape following the ND rules, and the cosine similarity reduction is always performed along dimension 1 (0-based `axis=1`) as the feature dimension; the shape after removing this dimension is then broadcast with `target` to obtain the element-wise loss. Elements equal to 1 in `target` are treated as similar samples, elements equal to -1 are treated as dissimilar samples, and other values output 0.
- Formula:

  $$
  cos_p = \frac{\sum_c x1_{p,c} x2_{p,c}}{\sqrt{\sum_c x1_{p,c}^2 + 1e-12}\sqrt{\sum_c x2_{p,c}^2 + 1e-12}}
  $$

  $$
  loss_p =
  \begin{cases}
 	  1 - cos_p, & target_p = 1 \\
 	  \max(0, cos_p - margin), & target_p = -1 \\
 	  0, & \text{otherwise}
  \end{cases}
  $$

When `reduction` is `none`, the element-wise loss is output, and the output shape is `broadcast(remove_axis_1(broadcast(x1.shape, x2.shape)), target.shape)`; when `sum` is used, the sum of the losses is output, and when `mean` is used, the mean of the losses is output. The output shape of both is `[1]`.

## Parameters

| Parameter name | Input/Output/Attribute | Description | Data type | Data format |
|---|---|---|---|---|
| x1 | Input | The first input tensor, which supports ND broadcasting with `x2`; after broadcasting, dimension 1 is the feature reduction dimension. | INT32, FLOAT16, FLOAT32 | ND |
| x2 | Input | The second input tensor, which supports ND broadcasting with `x1`; the data type must be the same as that of `x1`. | INT32, FLOAT16, FLOAT32 | ND |
| target | Input | The label tensor, which supports ND broadcasting with `remove_axis_1(broadcast(x1.shape, x2.shape))`; values 1 and -1 are supported, and other values are handled as 0 loss. | INT32, FLOAT16, FLOAT32 | ND |
| margin | Attribute | Margin for dissimilar samples. The default is 0.0. For finite cosine scores, [-1, 1] is recommended. FLOAT values outside this interval are evaluated using the same formula. | FLOAT | - |
| reduction | Attribute | The reduction method, which supports `none`, `sum`, and `mean`; the default is `mean`. | STRING | - |
| y | Output | The loss output. `none` outputs the element-wise result, and `sum`/`mean` output shape `[1]`. | FLOAT32 | ND |

## Constraints

- `x1` and `x2` must be broadcastable, and the rank after broadcasting must be at least 2.
- The data types of `x1` and `x2` must be the same; `target` can independently use INT32, FLOAT16, or FLOAT32.
- `target` must be broadcastable to the shape of the `x1`/`x2` broadcast shape after removing dimension 1. Additional leading dimensions can extend the final element-wise output shape. Scalar targets are unsupported.
- Each known input rank must be between 1 and 8, and each runtime dimension must be positive. During shape inference, `-1` denotes an unknown dimension and `[-2]` denotes unknown rank. The value `-2` is reserved for the unknown-rank shape. Unknown rank gives an inferred output of `[-2]` for `none` or `[1]` for `sum` and `mean`.
- Input and broadcast output element counts, strides, and the aligned feature length computed by tiling must fit in INT64. Available device memory and the execution route also limit the input size.
- `reduction` supports only `none`, `sum`, and `mean`.
- The input storage format is ND.
- The delivered test routes are Kernel and GEIR. The public example uses GE graph mode.

Failed GE or Tiling validation returns a graph failure status. Operator diagnostics distinguish unsupported data type (`EZ0020`), unequal `x1/x2` data types (`EZ0021`), incompatible broadcast shapes (`EZ0010`), and an invalid reduction attribute (`EZ0026`).

## Invocation Description

| Invocation method | Invocation sample | Description |
|---|---|---|
| GE graph mode | [test_geir_cosine_embedding_loss.cpp](examples/arch35/test_geir_cosine_embedding_loss.cpp) | Calls `CosineEmbeddingLoss` through the [operator IR](op_graph/cosine_embedding_loss_proto.h) in a graph. |

Use a CANN installation with the target operator package, then build and run from this directory:

```bash
source "${CANN_INSTALL_PATH}/bin/setenv.bash"
c++ -std=c++17 \
  -I"${ASCEND_HOME_PATH}/include" \
  -I"${ASCEND_HOME_PATH}/include/ge" \
  -I"${ASCEND_HOME_PATH}/include/graph" \
  -I"${ASCEND_HOME_PATH}/opp/built-in/op_proto/inc" \
  examples/arch35/test_geir_cosine_embedding_loss.cpp \
  -L"${ASCEND_HOME_PATH}/lib64" -lge_runner -lgraph -lgraph_base \
  -o test_geir_cosine_embedding_loss
./test_geir_cosine_embedding_loss 0
```

Set `CANN_INSTALL_PATH` to the CANN installation directory. The optional device ID defaults to 0. The example supplies two FLOAT32 inputs of shape `[2, 3]` and a label tensor of shape `[2]`, and returns the element-wise loss.
