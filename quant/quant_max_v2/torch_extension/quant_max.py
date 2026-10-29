"""PyTorch binding for aclnnQuantMaxV2."""

import torch
from torch.library import impl

from cann_ops_nn.op_builder import OpBuilder, get_as_library


_OUTPUT_DTYPES = {
    34: torch.uint8,  # HIFLOAT8 bits; PyTorch has no native HIFLOAT8 dtype.
    35: torch.float8_e5m2,
    36: torch.float8_e4m3fn,
}

# Largest finite value each destination type can represent.
_DST_TYPE_MAX = {
    34: 32768.0,
    35: 57344.0,
    36: 448.0,
}


class QuantMaxOpBuilder(OpBuilder):
    def __init__(self):
        super().__init__("quant_max")

    def sources(self):
        return [self.resolve_source("quant_max_v2.cpp")]

    def schema(self):
        return (
            "quant_max(Tensor x, Tensor? scale=None, Tensor? group_list=None, "
            'str round_mode="round", int dst_type=34, '
            "float dst_type_max=15.0) -> (Tensor, Tensor, Tensor?)"
        )

    def register_meta(self):
        @impl(get_as_library(), self.name, "Meta")
        def meta(x, scale=None, group_list=None, round_mode="round", dst_type=34, dst_type_max=15.0):
            torch._check(x.dim() >= 2 and x.dim() <= 8, lambda: "x rank must be 2..8")
            torch._check(dst_type in _OUTPUT_DTYPES, lambda: "unsupported dst_type")
            groups = 1 if group_list is None else group_list.numel()
            # amax is always produced; y_scale only exists in dynamic (scale-less) mode.
            return (
                torch.empty_like(x, dtype=_OUTPUT_DTYPES[dst_type]),
                x.new_empty((groups,)),
                x.new_empty((groups,), dtype=torch.float32) if scale is None else None,
            )


_builder = QuantMaxOpBuilder()
_builder._ensure_initialized()


@impl(get_as_library(), _builder.name, "PrivateUse1")
def quant_max(x, scale=None, group_list=None, round_mode="round", dst_type=34, dst_type_max=15.0):
    """Quantize per tensor or per group and return (y, amax, y_scale).

    Passing ``scale`` selects static quantization and returns ``y_scale`` as ``None``;
    omitting it selects dynamic quantization, where ``amax`` drives the per-group scale.

    ``scale`` is the multiplicative inverse of the conventional quantization scale.
    For dst_type=34, y is torch.uint8 holding HIFLOAT8 bit patterns.
    """
    module = _builder.load()
    return module.quant_max(x, scale, group_list, round_mode, dst_type, dst_type_max)
