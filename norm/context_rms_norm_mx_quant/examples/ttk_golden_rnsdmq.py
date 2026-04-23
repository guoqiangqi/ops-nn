import numpy as np
import ttk
from .registry import register_golden
from ttk.utilities import get_global_storage


def rms_norm_golden_milan(x, gamma, eps=1e-6):
    import torch

    xFp32 = x.type(torch.float32)
    if 0 in xFp32.shape[:len(xFp32.shape) - len(gamma.shape)]:
        xFp32_1 = xFp32.reshape((*xFp32.shape[:len(xFp32.shape) - len(gamma.shape)], 0))
    else:
        xFp32_1 = xFp32.reshape((*xFp32.shape[:len(xFp32.shape) - len(gamma.shape)], -1))

    rstd = torch.rsqrt(xFp32_1.pow(2)
                              .mean(-1, keepdim=True)
                              .reshape((*xFp32.shape[:len(xFp32.shape) - len(gamma.shape)], *([1] * len(gamma.shape)))) + eps)
    tmpX = xFp32 * rstd

    if x.dtype == torch.bfloat16:
        tmpX = tmpX.type(torch.bfloat16).type(torch.float32)
        y = tmpX * gamma.type(torch.float32)
        y = y.type(x.dtype)
    elif x.dtype == torch.float16:
        tmpX = tmpX.type(torch.float16)
        y = tmpX * gamma
    else:
        y = tmpX * gamma
    return y


def rms_norm_golden_torino(x, gamma, eps=1e-6):
    import torch

    x_fp32 = x.type(torch.float32)

    if 0 in x_fp32.shape[:len(x_fp32.shape) - len(gamma.shape)]:
        x_1 = x_fp32.reshape((*x_fp32.shape[:len(x_fp32.shape) - len(gamma.shape)], 0))
    else:
        x_1 = x_fp32.reshape((*x_fp32.shape[:len(x_fp32.shape) - len(gamma.shape)], -1))
    rstd = torch.rsqrt(x_1.pow(2)
                          .mean(-1, keepdim=True)
                          .reshape((*x_fp32.shape[:len(x_fp32.shape) - len(gamma.shape)], *([1] * len(gamma.shape)))) + eps)
    tmpX = x_fp32 * rstd

    y = tmpX * gamma.type(torch.float32)
    return y.type(x.dtype)


@register_golden(["context_rms_norm_mx_quant"])
def rms_norm_golden_s_dynamic_mx_quant(context: ttk.UniversalTestcaseStructure):
    import torch
    from ml_dtypes import bfloat16
    from ttk.utilities import DATA_TYPE_INT_TO_STR, mx_quantize

    AXIS = -1
    BLOCK_SIZE = 32
    x_data, gamma_data, *rest = context.input_arrays
    smooth_scale_data = rest[0] if rest else None

    input_dtype = x_data.dtype
    if x_data.dtype == np.float16:
        dtype = "fp16"
    elif x_data.dtype == np.float32:
        dtype = "fp32"
    else:
        dtype = "bf16"

    if dtype == "bf16":
        x_tensor = torch.tensor(x_data.astype(np.float32)).to(torch.bfloat16)
        gamma_tensor = torch.tensor(gamma_data.astype(np.float32))
        smooth_scale_tensor = torch.tensor(smooth_scale_data.astype(np.float32)).to(torch.bfloat16) if smooth_scale_data is not None else None
    else:
        x_tensor = torch.tensor(x_data)
        gamma_tensor = torch.tensor(gamma_data)
        smooth_scale_tensor = torch.tensor(smooth_scale_data) if smooth_scale_data is not None else None

    epsilon = context.other_runtime_params.get("epsilon", 1e-6)
    scale_alg = context.other_runtime_params.get("scale_alg", 0)
    round_mode = context.other_runtime_params.get("round_mode", "rint")
    dst_type = context.other_runtime_params.get("dst_type", 35)
    dst_type_str = DATA_TYPE_INT_TO_STR[dst_type]

    # Stage 1: RMS norm (on axis -1), platform-dependent precision behavior
    short_soc_version = get_global_storage().short_soc_version
    if short_soc_version in ["Ascend910B", "Ascend910_93"]:
        y_tensor = rms_norm_golden_milan(x_tensor, gamma_tensor, eps=epsilon)
    else:
        y_tensor = rms_norm_golden_torino(x_tensor, gamma_tensor, eps=epsilon)

    # Stage 1.5: smooth_scale (optional, on last two dims)
    if smooth_scale_tensor is not None:
        y_tensor = y_tensor * smooth_scale_tensor

    if dtype == "bf16":
        y = y_tensor.to(torch.float32).numpy().astype(input_dtype)
    else:
        y = y_tensor.numpy()

    # Stage 2: MX quantize (on flattened last two dims)
    # Flatten last two dims for quant axis (-2, -1)
    orig_shape = y.shape
    if len(orig_shape) >= 3:
        batch_shape = orig_shape[:-2]
        quant_cols = orig_shape[-2] * orig_shape[-1]
        y_flat = y.reshape(*batch_shape, quant_cols)
    else:
        y_flat = y

    res = mx_quantize(
        y_flat, mx_ele_dtype=dst_type_str, axis=AXIS, block_size=BLOCK_SIZE, round_mode=round_mode, scale_alg=scale_alg)

    # mx_quantize returns scale shape (..., ceil(n_blocks/2), 2),
    # flatten the trailing 2 to get (..., n_blocks_padded)
    scale = res[0]
    # scale_shape = list(scale.shape)
    # scale = scale.reshape(*scale_shape[:-2], scale_shape[-2] * scale_shape[-1])

    # return: y (quantized elements), mxscale
    return res[1].reshape(x_data.shape), scale
