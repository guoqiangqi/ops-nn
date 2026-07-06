import math

import torch


E4M3 = torch.float8_e4m3fn
E5M2 = getattr(torch, "float8_e5m2", None)
E8M0 = torch.float8_e8m0fnu

FP32 = torch.float32
BF16 = torch.bfloat16

SUPPORTED_PAYLOAD_DTYPES = {E4M3}
if E5M2 is not None:
    SUPPORTED_PAYLOAD_DTYPES.add(E5M2)

SUPPORTED_SCALE_DTYPES = {FP32, BF16, E8M0}

OUTPUT_BLOCK_SIZE = 32
OUTPUT_SCALE_SLOTS = 2
OUTPUT_PHYSICAL_GROUP = 64

__all__ = [
    "quant_matmul_golden",
    "activation_golden",
    "dynamic_mx_quant_golden",
    "npu_quant_matmul_activation_quant_golden",
    "quant_matmul_activation_quant_golden",
    "fusion_golden",
]


def _cpu(tensor):
    return tensor.detach().cpu()


def _decode_payload(tensor, name):
    if tensor.dtype not in SUPPORTED_PAYLOAD_DTYPES:
        raise NotImplementedError(
            f"{name} dtype {tensor.dtype} is unsupported. "
            "Supported payload dtypes are E4M3 and E5M2. "
            "FP4 and HIFLOAT4 are not supported yet."
        )
    return _cpu(tensor).float()


def _decode_scale(tensor, name):
    if tensor is None:
        return None

    if tensor.dtype not in SUPPORTED_SCALE_DTYPES:
        raise NotImplementedError(
            f"{name} dtype {tensor.dtype} is unsupported. "
            "Supported scale dtypes are FP32, BF16, and E8M0. "
            "HIFLOAT4_SCALE is not supported yet."
        )
    return _cpu(tensor).float()


def _validate_format(tensor_format, name):
    if tensor_format not in ("ND", "NZ"):
        raise ValueError(f"{name} must be 'ND' or 'NZ'")


def _expand_x1_scale(scale, batch_shape, m, k):
    if scale is None:
        return None

    dense_shape = batch_shape + (m, k)
    if tuple(scale.shape) == dense_shape:
        return scale

    packed_rank = len(batch_shape) + 3
    if scale.dim() != packed_rank:
        raise ValueError(
            f"x1_scale must have shape {dense_shape} or "
            f"{batch_shape + (m, 'G', 'S')}"
        )

    if tuple(scale.shape[:-3]) != batch_shape:
        raise ValueError(
            f"x1_scale batch shape must be {batch_shape}, "
            f"got {tuple(scale.shape[:-3])}"
        )

    scale_m, groups, slots = scale.shape[-3:]
    if scale_m != m or groups <= 0 or slots <= 0 or k % groups != 0:
        raise ValueError("invalid x1_scale packed layout")

    physical_group = k // groups
    if physical_group % slots != 0:
        raise ValueError("x1_scale K/G must be divisible by scale slots")

    logical_block = physical_group // slots
    return (
        scale.reshape(*batch_shape, m, groups * slots)
        .repeat_interleave(logical_block, dim=-1)
    )


def _expand_x2_scale(scale, batch_shape, k, n):
    if scale is None:
        return None

    dense_shape = batch_shape + (k, n)
    if tuple(scale.shape) == dense_shape:
        return scale

    packed_rank = len(batch_shape) + 3
    if scale.dim() != packed_rank:
        raise ValueError(
            f"x2_scale must have shape {dense_shape} or "
            f"{batch_shape + ('G', n, 'S')}"
        )

    if tuple(scale.shape[:-3]) != batch_shape:
        raise ValueError(
            f"x2_scale batch shape must be {batch_shape}, "
            f"got {tuple(scale.shape[:-3])}"
        )

    groups, scale_n, slots = scale.shape[-3:]
    if scale_n != n or groups <= 0 or slots <= 0 or k % groups != 0:
        raise ValueError("invalid x2_scale packed layout")

    physical_group = k // groups
    if physical_group % slots != 0:
        raise ValueError("x2_scale K/G must be divisible by scale slots")

    logical_block = physical_group // slots
    prefix_dims = list(range(len(batch_shape)))
    return (
        scale.permute(*prefix_dims, -3, -1, -2)
        .contiguous()
        .reshape(*batch_shape, groups * slots, n)
        .repeat_interleave(logical_block, dim=-2)
    )


def quant_matmul_golden(
    x1,
    x2,
    x2_scale,
    *,
    x1_scale=None,
    bias=None,
    x1_dtype=None,
    x2_dtype=None,
    x1scale_dtype=None,
    x2scale_dtype=None,
    transpose_x1=False,
    transpose_x2=False,
    x1_format="ND",
    x2_format="ND",
):
    """Quantized matmul reference, returning FP32 [..., M, N].

    The Python-call order is intentionally:
        x1, x2, x2_scale, *, x1_scale=..., bias=...

    x1/x2 support logical rank 2..6. NZ denotes format metadata for a
    tensor exposing logical shape; raw physical FRACTAL_NZ tiles are not
    decoded by this CPU golden.
    """
    del x1_dtype, x2_dtype, x1scale_dtype, x2scale_dtype

    if not isinstance(transpose_x1, bool):
        raise TypeError("transpose_x1 must be bool")
    if not isinstance(transpose_x2, bool):
        raise TypeError("transpose_x2 must be bool")

    _validate_format(x1_format, "x1_format")
    _validate_format(x2_format, "x2_format")

    x1 = _decode_payload(x1, "x1")
    x2 = _decode_payload(x2, "x2")
    x1_scale = _decode_scale(x1_scale, "x1_scale")
    x2_scale = _decode_scale(x2_scale, "x2_scale")

    if not 2 <= x1.dim() <= 6 or not 2 <= x2.dim() <= 6:
        raise ValueError("x1 and x2 logical rank must be in [2, 6]")

    if tuple(x1.shape[:-2]) != tuple(x2.shape[:-2]):
        raise ValueError(
            "x1/x2 batch shapes must match exactly; "
            "batch broadcasting is not supported"
        )

    if transpose_x1:
        x1 = x1.transpose(-2, -1)
    if transpose_x2:
        x2 = x2.transpose(-2, -1)

    batch_shape = tuple(x1.shape[:-2])
    m, k = x1.shape[-2:]
    k2, n = x2.shape[-2:]
    if k != k2:
        raise ValueError(f"logical K mismatch: x1 K={k}, x2 K={k2}")

    x1_scale = _expand_x1_scale(x1_scale, batch_shape, m, k)
    x2_scale = _expand_x2_scale(x2_scale, batch_shape, k, n)

    if x1_scale is not None:
        x1 = x1 * x1_scale
    if x2_scale is not None:
        x2 = x2 * x2_scale

    output = x1 @ x2

    if bias is None:
        return output

    if bias.dtype != FP32 or bias.dim() != 1 or bias.numel() != n:
        raise ValueError(f"bias must be FP32 with shape {(n,)}")

    return output + _cpu(bias)


def activation_golden(x, activation_type="gelu_tanh"):
    """FP32 activation followed by a BF16 cast."""
    if x.dtype != FP32:
        raise TypeError("activation input must be FP32")

    x = _cpu(x)

    if activation_type == "gelu_tanh":
        coefficient = math.sqrt(2.0 / math.pi)
        output = 0.5 * x * (
            1.0
            + torch.tanh(
                coefficient * (x + 0.044715 * x.pow(3))
            )
        )
    elif activation_type == "gelu_erf":
        output = 0.5 * x * (1.0 + torch.erf(x / math.sqrt(2.0)))
    elif activation_type == "swiglu":
        if x.shape[-1] % 2 != 0:
            raise ValueError("swiglu requires an even last dimension")
        gate, up = x.chunk(2, dim=-1)
        output = gate * torch.sigmoid(gate) * up
    else:
        raise NotImplementedError(
            "activation_type must be gelu_tanh, gelu_erf, or swiglu"
        )

    return output.to(BF16)


def _resolve_output_dtype(output_dtype):
    if output_dtype in (None, 0, E4M3):
        return E4M3
    if E5M2 is not None and output_dtype == E5M2:
        return E5M2

    raise NotImplementedError(
        "dynamic MX output supports E4M3 and E5M2 only"
    )


def dynamic_mx_quant_golden(
    x,
    output_dtype=None,
    *,
    round_mode="rint",
    scale_alg=0,
    dst_type_max=0.0,
):
    """BF16 -> E4M3/E5M2 payload plus E8M0 scale.

    scale_alg=0: OCP path already used by this golden.
    scale_alg=1: cuBLAS FP8/UE8M0 block-scale rule.
    """
    if x.dtype != BF16:
        raise TypeError("dynamic MX input must be BF16")
    if not 2 <= x.dim() <= 6:
        raise ValueError("dynamic MX input rank must be in [2, 6]")
    if round_mode != "rint":
        raise NotImplementedError("round_mode other than rint is unsupported")
    if scale_alg not in (0, 1):
        raise NotImplementedError(
            "scale_alg supports only 0 (OCP) and 1 (cuBLAS)"
        )
    if dst_type_max != 0.0:
        raise NotImplementedError(
            "dst_type_max other than 0.0 is unsupported"
        )

    output_dtype = _resolve_output_dtype(output_dtype)
    x = _cpu(x).float()

    if not torch.isfinite(x).all():
        raise ValueError("dynamic MX input contains NaN or Inf")

    n = x.shape[-1]
    if n % OUTPUT_PHYSICAL_GROUP != 0:
        raise ValueError("dynamic MX output N must be divisible by 64")

    prefix_shape = x.shape[:-1]
    blocks = x.reshape(
        *prefix_shape,
        n // OUTPUT_BLOCK_SIZE,
        OUTPUT_BLOCK_SIZE,
    )
    max_abs = blocks.abs().amax(dim=-1)
    safe_max = torch.where(
        max_abs > 0,
        max_abs,
        torch.ones_like(max_abs),
    )

    if scale_alg == 0:
        # Existing OCP path: floor(log2(amax)) minus the payload exponent
        # offset, yielding an E8M0 power-of-two block scale.
        exponent_offset = 8 if output_dtype == E4M3 else 15
        exponent = (
            torch.floor(torch.log2(safe_max)).to(torch.int32)
            - exponent_offset
        )
    else:
        # cuBLAS FP8 block quantization:
        # S_fp32 = amax / Amax(output_dtype), then UE8M0 rounds S upward
        # to the next representable power of two.
        target_max = torch.finfo(output_dtype).max
        exponent = torch.ceil(
            torch.log2(safe_max / target_max)
        ).to(torch.int32)

    exponent = torch.where(
        max_abs > 0,
        exponent.clamp(-127, 127),
        torch.full_like(exponent, -127),
    )

    scale = torch.ldexp(torch.ones_like(max_abs), exponent)
    payload = (blocks / scale[..., None]).clamp(
        torch.finfo(output_dtype).min,
        torch.finfo(output_dtype).max,
    )

    y = payload.reshape_as(x).to(output_dtype)
    y_scale = scale.to(E8M0).reshape(
        *prefix_shape,
        n // OUTPUT_PHYSICAL_GROUP,
        OUTPUT_SCALE_SLOTS,
    )
    return y, y_scale


def npu_quant_matmul_activation_quant_golden(
    x1,
    x2,
    x2_scale,
    *,
    x1_scale=None,
    bias=None,
    output_dtype=None,
    x1_dtype=None,
    x2_dtype=None,
    x1scale_dtype=None,
    x2scale_dtype=None,
    group_sizes=None,
    activation_type="gelu_tanh",
    quant_mode="mx",
    round_mode="rint",
    scale_alg=0,
    dst_type_max=0.0,
    transpose_x1=False,
    transpose_x2=False,
    x1_format="ND",
    x2_format="ND",
):
    """Fused CPU golden aligned with the NPU Python wrapper signature."""
    del group_sizes

    if quant_mode != "mx":
        raise NotImplementedError("quant_mode other than mx is unsupported")

    matmul_output = quant_matmul_golden(
        x1,
        x2,
        x2_scale,
        x1_scale=x1_scale,
        bias=bias,
        x1_dtype=x1_dtype,
        x2_dtype=x2_dtype,
        x1scale_dtype=x1scale_dtype,
        x2scale_dtype=x2scale_dtype,
        transpose_x1=transpose_x1,
        transpose_x2=transpose_x2,
        x1_format=x1_format,
        x2_format=x2_format,
    )
    activation_output = activation_golden(
        matmul_output,
        activation_type=activation_type,
    )
    return dynamic_mx_quant_golden(
        activation_output,
        output_dtype=output_dtype,
        round_mode=round_mode,
        scale_alg=scale_alg,
        dst_type_max=dst_type_max,
    )


quant_matmul_activation_quant_golden = (
    npu_quant_matmul_activation_quant_golden
)
fusion_golden = npu_quant_matmul_activation_quant_golden
