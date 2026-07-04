import torch

__golden__ = {"aclnn": {"aclnnDequantize": "aclnn_dequantize_golden"}}


def aclnn_dequantize_golden(x, minRange, maxRange, mode, y=None, **kwargs):
    x_f = x.to(torch.float32)
    min_r = minRange.to(torch.float32)
    max_r = maxRange.to(torch.float32)

    if x.dtype == torch.int8:
        num_bits = 8
        bias = 128.0
        divisor = 255.0
    elif x.dtype == torch.uint8:
        num_bits = 8
        bias = 0.0
        divisor = 255.0
    elif x.dtype == torch.int32:
        num_bits = 32
        bias = 2147483648.0
        divisor = 4294967295.0
    else:
        raise ValueError(f"Unsupported dtype: {x.dtype}")

    if mode == "MIN_COMBINED":
        in_float = x_f + bias
        result = min_r + in_float * (max_r - min_r) / divisor

    elif mode == "MIN_FIRST":
        in_float = x_f + bias
        res_tmp = min_r + in_float * (max_r - min_r) / divisor
        if num_bits == 8:
            # Use floor(x + 0.5) to match kernel rounding behavior
            val = -min_r * 255.0 / (max_r - min_r)
            least_quantize = torch.floor(val + 0.5)
            offset = min_r + least_quantize * (max_r - min_r) / 255.0
            result = res_tmp - offset
        else:
            result = res_tmp

    elif mode == "SCALED":
        if x.dtype == torch.int8:
            s = max_r / 127.0
        elif x.dtype == torch.uint8:
            s = max_r / 255.0
        elif x.dtype == torch.int32:
            s = max_r / 2147483647.0
        else:
            raise ValueError(f"Unsupported dtype for SCALED: {x.dtype}")
        result = x_f * s

    else:
        raise ValueError(f"Unknown mode: {mode}")

    return result
