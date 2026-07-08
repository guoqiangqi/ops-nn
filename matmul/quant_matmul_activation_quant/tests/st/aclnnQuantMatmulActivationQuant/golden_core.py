import math

import torch


E4M3 = torch.float8_e4m3fn
E5M2 = getattr(torch, "float8_e5m2", None)
E8M0 = torch.float8_e8m0fnu

FP32 = torch.float32
BF16 = torch.bfloat16

INPUT_SLOT_SIZE = 32
INPUT_GROUP_SIZE = 64
OUTPUT_SLOT_SIZE = 32
OUTPUT_GROUP_SIZE = 64

__all__ = [
    "QuantMatmulPrimitive",
    "ActivationPrimitive",
    "DynamicMxQuantPrimitive",
    "quant_matmul_golden",
    "activation_golden",
    "dynamic_mx_quant_golden",
    "npu_quant_matmul_activation_quant_golden",
    "quant_matmul_activation_quant_golden",
    "fusion_golden",
]


class QuantMatmulPrimitive:
    """Primitive 1: FP8 quant matmul.

    Rules after applying transpose flag to both input and scale:

      x1 is the left input:
        x1       [..., m, n]
        x1_scale [m, ceil(n / 64), 2]

      x2 is the right input:
        x2       [..., n, k]
        x2_scale [ceil(n / 64), k, 2]

    Input scale has no batch dimension and is broadcast over input batches.
    """

    def __call__(
        self,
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
        del x1_dtype, x2_dtype, x1scale_dtype, x2scale_dtype

        if x1_format not in ("ND", "NZ") or x2_format not in ("ND", "NZ"):
            raise ValueError("x1_format and x2_format must be ND or NZ")

        x1 = self._prepare_x1(x1, x1_scale, transpose_x1)
        x2 = self._prepare_x2(x2, x2_scale, transpose_x2)

        if x1.shape[-1] != x2.shape[-2]:
            raise ValueError(
                f"matmul K mismatch: {x1.shape[-1]} vs {x2.shape[-2]}"
            )

        y = x1 @ x2

        if bias is None:
            return y

        if bias.dtype != FP32 or bias.shape != (y.shape[-1],):
            raise ValueError(f"bias must be FP32 with shape {(y.shape[-1],)}")

        return y + bias.detach().cpu()

    def _prepare_x1(self, x, scale, transpose):
        x = self._decode_payload(x, "x1")
        if x.dim() < 2:
            raise ValueError("x1 must have at least two dimensions")

        if scale is None:
            return x.transpose(-2, -1) if transpose else x

        if transpose:
            x = x.transpose(-2, -1)
            scale = scale.transpose(-3, -2)

        m, n = x.shape[-2:]
        scale = self._decode_scale(scale, "x1_scale")

        expected = (m, (n + INPUT_GROUP_SIZE - 1) // INPUT_GROUP_SIZE, 2)
        if tuple(scale.shape) != expected:
            raise ValueError(
                f"x1_scale must be {expected} for x1 shape [..., {m}, {n}], "
                f"got {tuple(scale.shape)}"
            )

        scale = scale.reshape(m, -1)
        scale = scale.repeat_interleave(INPUT_SLOT_SIZE, dim=1)[:, :n]

        return x * scale

    def _prepare_x2(self, x, scale, transpose):
        x = self._decode_payload(x, "x2")
        if x.dim() < 2:
            raise ValueError("x2 must have at least two dimensions")

        if scale is None:
            return x.transpose(-2, -1) if transpose else x

        if transpose:
            x = x.transpose(-2, -1)
            scale = scale.transpose(-3, -2)

        n, k = x.shape[-2:]
        scale = self._decode_scale(scale, "x2_scale")

        expected = ((n + INPUT_GROUP_SIZE - 1) // INPUT_GROUP_SIZE, k, 2)
        if tuple(scale.shape) != expected:
            raise ValueError(
                f"x2_scale must be {expected} for x2 shape [..., {n}, {k}], "
                f"got {tuple(scale.shape)}"
            )

        scale = scale.permute(0, 2, 1).reshape(-1, k)
        scale = scale.repeat_interleave(INPUT_SLOT_SIZE, dim=0)[:n, :]

        return x * scale

    @staticmethod
    def _decode_payload(x, name):
        supported = {E4M3}
        if E5M2 is not None:
            supported.add(E5M2)

        if x.dtype not in supported:
            raise NotImplementedError(f"{name} supports E4M3/E5M2 only")

        return x.detach().cpu().float()

    @staticmethod
    def _decode_scale(x, name):
        if x.dtype not in (FP32, BF16, E8M0):
            raise NotImplementedError(f"{name} supports FP32/BF16/E8M0 only")

        return x.detach().cpu().float()


class ActivationPrimitive:
    """Primitive 2: activation. FP32 in, BF16 out."""

    def __call__(self, x, activation_type="gelu_tanh"):
        if x.dtype != FP32:
            raise TypeError("activation input must be FP32")

        x = x.detach().cpu()

        if activation_type == "gelu_tanh":
            y = x / (
                1.0 + torch.exp(
                    -1.5957691 * (x + 0.044715 * torch.pow(x, 3))
                )
            )
        elif activation_type == "gelu_erf":
            y = 0.5 * x * (1 + torch.erf(x / math.sqrt(2)))
        elif activation_type == "swiglu":
            if x.shape[-1] % 2:
                raise ValueError("swiglu requires an even last dimension")
            gate, up = x.chunk(2, dim=-1)
            y = gate * torch.sigmoid(gate) * up
        else:
            raise NotImplementedError(f"unsupported activation_type: {activation_type}")

        return y.to(BF16)


class DynamicMxQuantPrimitive:
    """Primitive 3: dynamic MX output quant. BF16 in, FP8 + E8M0 out."""

    def __call__(
        self,
        x,
        output_dtype=None,
        *,
        round_mode="rint",
        scale_alg=0,
        dst_type_max=0.0,
    ):
        if x.dtype != BF16:
            raise TypeError("dynamic MX input must be BF16")
        if round_mode != "rint":
            raise NotImplementedError("round_mode supports rint only")
        if dst_type_max != 0.0:
            raise NotImplementedError("dst_type_max supports 0.0 only")
        if scale_alg not in (0, 1):
            raise NotImplementedError("scale_alg supports 0 and 1 only")

        dtype = E4M3 if output_dtype in (None, 0, E4M3) else output_dtype
        if dtype != E4M3 and dtype != E5M2:
            raise NotImplementedError("output_dtype supports E4M3/E5M2 only")

        x = x.detach().cpu().float()
        if not torch.isfinite(x).all():
            raise ValueError("dynamic MX input contains NaN or Inf")

        n = x.shape[-1]
        padded_n = ((n + OUTPUT_GROUP_SIZE - 1) // OUTPUT_GROUP_SIZE) * OUTPUT_GROUP_SIZE
        x_pad = torch.nn.functional.pad(x, (0, padded_n - n))

        blocks = x_pad.reshape(*x.shape[:-1], -1, OUTPUT_SLOT_SIZE)
        amax = blocks.abs().amax(dim=-1)
        safe_amax = torch.where(amax == 0, torch.ones_like(amax), amax)

        if scale_alg == 0:
            offset = 8 if dtype == E4M3 else 15
            exponent = torch.floor(torch.log2(safe_amax)).to(torch.int32) - offset
        else:
            exponent = torch.ceil(
                torch.log2(safe_amax / torch.finfo(dtype).max)
            ).to(torch.int32)

        exponent = torch.where(
            amax == 0,
            torch.full_like(exponent, -127),
            exponent.clamp(-127, 127),
        )
        scale = torch.ldexp(torch.ones_like(amax), exponent)

        y = (blocks / scale[..., None]).clamp(
            torch.finfo(dtype).min,
            torch.finfo(dtype).max,
        )
        y = y.reshape_as(x_pad).to(dtype)[..., :n]
        y_scale = scale.to(E8M0).reshape(*x.shape[:-1], -1, 2)
        return y, y_scale

quant_matmul_golden = QuantMatmulPrimitive()
activation_golden = ActivationPrimitive()
dynamic_mx_quant_golden = DynamicMxQuantPrimitive()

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
    """Thin composition: QMM -> Activation -> Dynamic MX Quant."""
    del group_sizes
    if quant_mode != "mx":
        raise NotImplementedError("quant_mode supports mx only")

    y = quant_matmul_golden(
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
    y = activation_golden(y, activation_type)
    return dynamic_mx_quant_golden(
        y,
        output_dtype,
        round_mode=round_mode,
        scale_alg=scale_alg,
        dst_type_max=dst_type_max,
    )

quant_matmul_activation_quant_golden = npu_quant_matmul_activation_quant_golden
fusion_golden = npu_quant_matmul_activation_quant_golden