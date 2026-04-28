import numpy as np
import torch
from ml_dtypes import bfloat16

def _numpy_to_torch(arr):
    if arr.dtype == bfloat16:
        return torch.from_numpy(arr.astype(np.float32))
    if arr.dtype == np.float16:
        return torch.from_numpy(arr.astype(np.float32))
    return torch.from_numpy(arr.astype(np.float32, copy=False))

def _cast_like(arr_fp32, ref):
    if ref.dtype == bfloat16:
        # 四舍五入后转换，与TBE的round行为一致
        arr_rounded = np.round(arr_fp32)
        return arr_rounded.astype(np.float32).astype(bfloat16)
    return arr_fp32.astype(ref.dtype)

def _silu_grad_core(dy, x):
    """SiLU 梯度核心计算 (CPU参考实现)"""
    dy_t = _numpy_to_torch(dy)
    x_t = _numpy_to_torch(x)

    sigmoid = torch.sigmoid(x_t)
    dx = dy_t * sigmoid * (1 + x_t * (1 - sigmoid))

    return [_cast_like(dx.cpu().numpy(), dy)]

def silu_grad_custom_expect(dy, x):
    """自定义SiluGrad算子的预期函数"""
    return _silu_grad_core(dy, x)

# 如果内置算子接口不同，可在此处添加相应的包装函数
# def silu_backward_builtin_expect(...):
#     return _silu_grad_core(...)