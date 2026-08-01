#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import numpy as np

DST_TYPE_MAX_VALUE_MAP = {'int8': 127.0, 'float8_e5m2': 57344.0, 'float8_e4m3fn': 448.0, 'hifloat8': 32768.0}
DST_TYPE_MIN_VALUE_MAP = {'int8': -128.0, 'float8_e5m2': -57344.0, 'float8_e4m3fn': -448.0, 'hifloat8': -32768.0}

__golden__ = {
    "kernel": {
        "add_rms_norm_dynamic_quant": "add_rms_norm_dynamic_quant_golden"
    }
}


def _golden_add_rms_norm(x1, x2, gamma, beta, eps):
    import torch
    ori_dtype = x1.dtype
    if ori_dtype != torch.float32:
        x1 = x1.type(torch.float32)
        x2 = x2.type(torch.float32)
        gamma = gamma.type(torch.float32)
    x = x1 + x2
    rstd = torch.rsqrt(x.pow(2).mean(axis=-1, keepdim=True) + eps)
    y = x * rstd * gamma
    if beta is not None:
        y = y + beta
    if ori_dtype != torch.float32:
        return y, x.type(ori_dtype)
    return y, x


def _golden_dynamic_quant(x, smooth, dtype):
    import torch
    x = x if x.dtype == torch.float32 else x.type(torch.float32)
    if smooth is not None:
        smooth = smooth if smooth.dtype == torch.float32 else smooth.type(torch.float32)
    else:
        smooth = None
    smooth_x = x if smooth is None else x * smooth
    x_max = torch.max(torch.abs(smooth_x), axis=-1, keepdim=True)[0]

    gs_rev = DST_TYPE_MAX_VALUE_MAP[dtype] / x_max
    gs = 1 / gs_rev
    gq = smooth_x * gs_rev
    if dtype == "int8":
        gq = torch.round(gq)
    if dtype in ['int8', 'float8_e5m2', 'float8_e4m3fn', 'hifloat8']:
        gq = gq.clamp(DST_TYPE_MIN_VALUE_MAP[dtype], DST_TYPE_MAX_VALUE_MAP[dtype])
    if dtype == "int8":
        gq = gq.type(torch.int8)
    return gq, gs


def add_rms_norm_dynamic_quant_golden(x1, x2, gamma, smooth1=None, smooth2=None, beta=None,
                                      epsilon=1e-6, output_dtypes=None, **kwargs):
    import torch
    from ttk.utilities import numpy_float8_e5m2, numpy_hifloat8, numpy_float8_e4m3fn

    smooth1_exist = smooth1 is not None
    smooth2_exist = smooth2 is not None
    beta_exist = beta is not None

    dtype = str(output_dtypes[0]) if output_dtypes is not None else "int8"

    dtype_real = x1.dtype

    if 'bf16' in str(dtype_real) or 'bfloat16' in str(dtype_real):
        tensor_x1 = torch.from_numpy(x1.view(np.int16)).view(torch.bfloat16)
        tensor_x2 = torch.from_numpy(x2.view(np.int16)).view(torch.bfloat16)
        tensor_gamma = torch.from_numpy(gamma.view(np.int16)).view(torch.bfloat16)
        tensor_smooth1 = torch.from_numpy(smooth1.view(np.int16)).view(torch.bfloat16) if smooth1_exist else None
        tensor_smooth2 = torch.from_numpy(smooth2.view(np.int16)).view(torch.bfloat16) if smooth2_exist else None
        tensor_beta = torch.from_numpy(beta.view(np.int16)).view(torch.bfloat16) if beta_exist else None
    else:
        tensor_x1 = torch.from_numpy(x1)
        tensor_x2 = torch.from_numpy(x2)
        tensor_gamma = torch.from_numpy(gamma)
        tensor_smooth1 = torch.from_numpy(smooth1) if smooth1_exist else None
        tensor_smooth2 = torch.from_numpy(smooth2) if smooth2_exist else None
        tensor_beta = torch.from_numpy(beta) if beta_exist else None

    if x1.shape[-1] == 0:
        tensor_x1 = torch.from_numpy(x1.astype(np.float32)).to(torch.bfloat16)
        prod = int(torch.prod(torch.tensor(tensor_x1.shape[:-1])))
        gx = torch.empty(x1.shape, dtype=tensor_x1.dtype)
        gq1 = torch.empty(x1.shape, dtype=torch.float32)
        gs1 = torch.full((prod,), -torch.inf, dtype=torch.float32)
        if smooth2_exist:
            gq2 = torch.empty(x1.shape, dtype=torch.float32)
            gs2 = torch.full((prod,), -torch.inf, dtype=torch.float32)
            return gq1.numpy(), gq2.numpy(), gx.to(torch.float32).numpy(), gs1.numpy(), gs2.numpy()
        return gq1.numpy(), None, gx.to(torch.float32).numpy(), gs1.numpy(), None

    gy_fp32, gx = _golden_add_rms_norm(tensor_x1, tensor_x2, tensor_gamma, tensor_beta, epsilon)
    gq1, gs1 = _golden_dynamic_quant(gy_fp32, tensor_smooth1, dtype)
    if smooth2_exist:
        gq2, gs2 = _golden_dynamic_quant(gy_fp32, tensor_smooth2, dtype)
    else:
        gq2, gs2 = None, None

    gq1_np = gq1.numpy()
    gs1_np = gs1.numpy()
    if smooth2_exist:
        gq2_np = gq2.numpy()
        gs2_np = gs2.numpy()
    else:
        gq2_np = None
        gs2_np = None

    if dtype == "float8_e5m2":
        gq1_np = np.nan_to_num(gq1_np, nan=0.0).astype(numpy_float8_e5m2(), copy=False)
        if smooth2_exist:
            gq2_np = np.nan_to_num(gq2_np, nan=0.0).astype(numpy_float8_e5m2(), copy=False)
    elif dtype == "float8_e4m3fn":
        gq1_np = np.nan_to_num(gq1_np, nan=0.0).astype(numpy_float8_e4m3fn(), copy=False)
        if smooth2_exist:
            gq2_np = np.nan_to_num(gq2_np, nan=0.0).astype(numpy_float8_e4m3fn(), copy=False)
    elif dtype == "hifloat8":
        gq1_np = np.nan_to_num(gq1_np, nan=0.0).astype(numpy_hifloat8(), copy=False)
        if smooth2_exist:
            gq2_np = np.nan_to_num(gq2_np, nan=0.0).astype(numpy_hifloat8(), copy=False)

    if 'bf16' in str(dtype_real) or 'bfloat16' in str(dtype_real):
        x_np = gx.view(torch.int16).numpy().view(dtype_real)
    else:
        x_np = gx.numpy()

    return gq1_np, gq2_np, x_np, gs1_np, gs2_np
