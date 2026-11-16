# Gru

English | [简体中文](./README.md)

## Applicable Products

| Product                                                         | Support |
| :----------------------------------------- | :------:|
| <term>Ascend 950PR&950DT products</term>                            |     √     |
| <term>Atlas A3 products</term>     |     √     |
| <term>Atlas A2 products</term> |     √     |
| <term>Atlas 200I/500 A2 inference products</term>                      |     ×    |
| <term>Atlas inference products</term>                             |     ×     |
| <term>Atlas training products</term>                              |     ×   |

## Function

- Description: Implements the Gated Recurrent Unit (GRU) computation. This operator is a **single-layer, single-direction (L0)** operator: one invocation runs the GRU recurrence of one layer in one direction (the direction attribute); in training mode (is_training=true) it additionally writes back the intermediate gate results (r, z, n, n_h). Multi-layer stacking, bidirectional composition, batchFirst and PackedSequence orchestration are performed by the upper-layer aclnnGRU interface (see [aclnnGRU](docs/aclnnGRU_en.md)), which calls this operator per layer and per direction.

- Input and output shapes:
  - Fixed-length mode: the shape of the input x is (T, B, I); the shapes of the outputs y/r/z/n/n_h are all (T, B, H); the shape of output_h is (T, B, H) (the per-time-step hidden-state sequence; for the reverse direction it is laid out in reverse time order and the final hidden state is at output_h[0]).
  - Variable-length mode: the shape of the input x is (sum(batch_size), I); the shapes of y/r/z/n/n_h are all (sum(batch_size), H) (slot-major compact rows); the shape of output_h is (B, H) (each row holds the final state of its last valid step).

- Formula:

  $$
  r_t = \sigma(W_{ir} x_t + b_{ir} + W_{hr} h_{(t-1)} + b_{hr})
  $$

  $$
  z_t = \sigma(W_{iz} x_t + b_{iz} + W_{hz} h_{(t-1)} + b_{hz})
  $$

  $$
  n_t = \tanh(W_{in} x_t + b_{in} + r_t \odot (W_{hn} h_{(t-1)} + b_{hn}))
  $$

  $$
  h_t = (1 - z_t) \odot n_t + z_t \odot h_{(t-1)}
  $$

  where:
  - $\sigma$ is the sigmoid activation function.
  - $\odot$ denotes element-wise multiplication.
  - $r_t$, $z_t$, and $n_t$ are the reset gate, update gate, and new gate respectively.
  - $h_t$ is the hidden state at the current time step.

## Parameters

| Parameter name | Input/Output/Attribute | Description | Data type | Data format |
| :--- | :--- | :--- | :--- | :--- |
| x | Input | Denotes the input sequence data, corresponding to $x_t$ in the formula. In fixed-length mode, the shape is (T, B, I) or (B, T, I); in variable-length mode, the shape is (sum(batch_size), I). | FLOAT32, FLOAT16 | ND |
| wi | Input | Denotes the input weight matrix (**transposed**), corresponding to $W_{ir}^T$, $W_{iz}^T$, and $W_{in}^T$ in the formula. The shape is $[I, 3H]$; aclnnGRU transposes the ACLNN-level $[3H, I]$ weights before passing them in, and kernel/GEIR direct callers must likewise pass transposed weights. | FLOAT32, FLOAT16 | ND |
| wh | Input | Denotes the hidden state weight matrix (**transposed**), corresponding to $W_{hr}^T$, $W_{hz}^T$, and $W_{hn}^T$ in the formula. The shape is $[H, 3H]$; the tiling derives H from the second dim (=3H) of wh, and passing the untransposed $[3H, H]$ causes integer-division truncation of H and wrong results. | FLOAT32, FLOAT16 | ND |
| bi | Optional input | Denotes the input bias, corresponding to $b_{ir}$, $b_{iz}$, and $b_{in}$ in the formula. The shape is $[3H]$. | FLOAT32, FLOAT16 | ND |
| bh | Optional input | Denotes the hidden state bias, corresponding to $b_{hr}$, $b_{hz}$, and $b_{hn}$ in the formula. The shape is $[3H]$. | FLOAT32, FLOAT16 | ND |
| batch_sizes | Optional input | Denotes the array of batch sizes of variable-length sequences, corresponding to the PackedSequence mode. The shape is (T). | INT64 | ND |
| init_h | Optional input | Denotes the initial hidden state, corresponding to $h_0$ in the formula. The shape is (B, H); an empty tensor means $h_0$ is the zero vector. | FLOAT32, FLOAT16 | ND |
| y | Output | Denotes the outputs of all time steps, corresponding to $h_t$ in the formula. In fixed-length mode, the shape is (T, B, H); in variable-length mode, the shape is (sum(batch_size), H). | FLOAT32, FLOAT16 | ND |
| output_h | Output | Denotes the per-time-step hidden-state sequence. In fixed-length mode, the shape is (T, B, H) (laid out in reverse time order for the reverse direction); in variable-length mode, the shape is (B, H) (final state per row). | FLOAT32, FLOAT16 | ND |
| r | Output | Denotes the reset gate output, corresponding to $r_t$ in the formula. The shape is the same as y. | FLOAT32, FLOAT16 | ND |
| z | Output | Denotes the update gate output, corresponding to $z_t$ in the formula. The shape is the same as y. | FLOAT32, FLOAT16 | ND |
| n | Output | Denotes the new gate output, corresponding to $n_t$ in the formula. The shape is the same as y. | FLOAT32, FLOAT16 | ND |
| n_h | Output | Denotes the hidden state-new gate output $W_{hn} h_{(t-1)} + b_{hn}$. The shape is the same as y. | FLOAT32, FLOAT16 | ND |
| direction | Attribute | Denotes the GRU direction. The value "UNIDIRECTIONAL" indicates the forward direction (t=0..T-1), and "REDIRECTIONAL" indicates the reverse direction (t=T-1..0, passed by aclnnGRU per direction in bidirectional orchestration). | STRING | - |
| is_training | Attribute | Denotes whether the mode is training mode. The default value is true; when false, r/z/n/n_h are not written with valid values. | BOOL | - |

## Constraints

- The input x can have only 2 dimensions (variable-length mode) or 3 dimensions (fixed-length mode).
- The weights wi/wh must be in the **transposed** shapes: wi is $[I, 3H]$ and wh is $[H, 3H]$ (aclnnGRU performs the Transpose during orchestration; direct callers must transpose themselves — passing $[3H, I]$/$[3H, H]$ causes integer-division truncation of H and wrong results).
- The shapes of the biases bi and bh are $[3H]$.
- The shape of init_h is (B, H); the shape of batch_sizes is (T,), monotonically non-increasing, with the first element equal to B.
- Multi-layer stacking, bidirectional concatenation (D*H) and batchFirst transposition are orchestrated by the aclnnGRU L2 interface; a single invocation of this operator processes only one layer in one direction.
- The data types of all floating-point tensors (x, wi, wh, bi, bh, init_h, y, output_h, r, z, n, n_h) must be consistent (all FLOAT32 or all FLOAT16).
- The -1/-2 dynamic dimension markers are not supported at runtime: inputs carrying dynamic dimensions are rejected with a parameter error (161002); resolve them to concrete dimensions during graph construction.

## Invocation Description

| Invocation method   | Sample code           | Description                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| aclnn interface  | [test_aclnn_gru](examples/test_aclnn_gru.cpp) | Invokes the Gru operator through the [aclnnGRU](docs/aclnnGRU_en.md) interface. The example must be built in custom operator package (cust) mode: first build the operator package with the same vendor name (`bash build.sh --pkg --soc=<soc> --ops=gru --vendor_name=<vendor>`), then build the example (`bash build.sh --run_example gru eager cust --soc=<soc> --vendor_name=<vendor>`); the default form fails to compile because `aclnnop/aclnn_gru.h` only exists in the custom vendor package. |
