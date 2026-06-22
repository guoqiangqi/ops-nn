# Bug Fix: 1D/2D Transpose Convolution output_padding Dimension Mapping

## Problem Description

In the 2D transpose convolution backward path (CalculateConv2DBp), when expanding output_padding from 1D/2D to 5D format for Conv3DBackpropFilter, the dimension mapping was incorrect.

### Original Code (Incorrect)

```cpp
int64_t outputPad0 = params.outputPadding->Size() >= 1 ? (*params.outputPadding)[0] : 0;
int64_t outputPad1 = params.outputPadding->Size() >= 2 ? (*params.outputPadding)[1] : 0;
FVector<int64_t> newOutputPad = {0, 0, 0, outputPad0, outputPad1};
```

This creates a 5D vector: `{0, 0, 0, outputPad0, outputPad1}`

In `NCDHW` format (indices 0-4 = N, C, D, H, W):

- Index 3 (H) = outputPad0
- Index 4 (W) = outputPad1

### Issue with 1D Transpose Convolution

For 1D transpose convolution (NCL format):

- Input: `output_padding = {W_pad}` (1 element)
- Old code: `outputPad0 = W_pad`, `outputPad1 = 0`
- Result: `{0, 0, 0, W_pad, 0}` → H_pad = W_pad, W_pad = 0 ❌ **WRONG!**
- Expected: `{0, 0, 0, 0, W_pad}` → H_pad = 0, W_pad = W_pad ✓

The single spatial dimension in 1D should map to W (the last spatial dimension), not H.

## Solution

Fixed the dimension mapping to correctly handle both 1D and 2D cases:

```cpp
// 扩展为5D格式 {N, C, D, H, W} = {0, 0, 0, H_pad, W_pad}
int64_t outputPadH = params.outputPadding->Size() >= 2 ? (*params.outputPadding)[0] : 0;
int64_t outputPadW = params.outputPadding->Size() >= 1 ? (*params.outputPadding)[params.outputPadding->Size() - 1] : 0;
FVector<int64_t> newOutputPad = {0, 0, 0, outputPadH, outputPadW};
```

### Logic

- **1D case** (size = 1): `outputPadH = 0`, `outputPadW = output_padding[0]`
- **2D case** (size = 2): `outputPadH = output_padding[0]`, `outputPadW = output_padding[1]`

This ensures the last element always maps to W dimension, which is correct for both 1D and 2D.

## Impact

### Affected Scenarios

1. **ConvTranspose1d backward (dw computation)**: Now correctly maps output_padding to W dimension
2. **ConvTranspose2d backward (dw computation)**: Behavior unchanged for symmetric cases, now more explicit for asymmetric cases

### Test Coverage

Existing tests in `test_aclnn_conv_transpose_backward_dw.cpp`:

- `test_ConvTranspose1dBackward_dw_output_padding_1`: Now tests correct 1D mapping
- `test_ConvTranspose2dBackward_dw_output_padding_symmetric`: Unchanged behavior
- `test_ConvTranspose2dBackward_dw_output_padding_asymmetric`: Unchanged behavior

## Files Modified

- `conv/convolution_backward/op_api/aclnn_convolution_backward.cpp` (line 3000-3003)

## Verification

The fix ensures that:

1. 1D transpose convolution correctly maps output_padding to W dimension
2. 2D transpose convolution maintains correct H/W dimension mapping
3. Shape validation in `CheckGradOutputShape` now receives correct output_padding values
