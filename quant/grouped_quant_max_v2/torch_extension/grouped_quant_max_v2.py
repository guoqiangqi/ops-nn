"""PyTorch binding for aclnnGroupedQuantMaxV2."""

import torch
from torch.library import impl

from cann_ops_nn.op_builder import OpBuilder, get_as_library


_OUTPUT_DTYPES = {
    34: torch.uint8,  # HIFLOAT8 bits; PyTorch has no native HIFLOAT8 dtype.
    35: torch.float8_e5m2,
    36: torch.float8_e4m3fn,
}


class GroupedQuantMaxV2OpBuilder(OpBuilder):
    def __init__(self):
        super().__init__("grouped_quant_max_v2")

    def sources(self):
        return [self.resolve_source("grouped_quant_max_v2.cpp")]

    def schema(self):
        return (
            "grouped_quant_max_v2(Tensor x, Tensor? scale=None, "
            "Tensor? group_list=None, *, bool? output_amax=None, "
            'str round_mode="round", int dst_type=34, '
            "float dst_type_max=15.0) -> (Tensor, Tensor?, Tensor?)"
        )

    def register_meta(self):
        @impl(get_as_library(), self.name, "Meta")
        def meta(x, scale=None, group_list=None, *, output_amax=None,
                 round_mode="round", dst_type=34, dst_type_max=15.0):
            emit_amax = (scale is None) if output_amax is None else output_amax
            torch._check(x.dim() >= 2 and x.dim() <= 8, lambda: "x rank must be 2..8")
            torch._check(dst_type in _OUTPUT_DTYPES, lambda: "unsupported dst_type")
            torch._check(scale is not None or emit_amax,
                         lambda: "dynamic quantization requires output_amax=True")
            groups = 1 if group_list is None else group_list.numel()
            return (torch.empty_like(x, dtype=_OUTPUT_DTYPES[dst_type]),
                    x.new_empty((groups,), dtype=torch.float32) if scale is None else None,
                    x.new_empty((groups,)) if emit_amax else None)


_builder = GroupedQuantMaxV2OpBuilder()
_builder._ensure_initialized()


@impl(get_as_library(), _builder.name, "PrivateUse1")
def grouped_quant_max_v2(x, scale=None, group_list=None, *, output_amax=None,
                         round_mode="round", dst_type=34, dst_type_max=15.0):
    """Quantize per tensor or per group; None scale selects dynamic mode.

    scale is the multiplicative inverse of the conventional quantization scale.
    Returns (y, y_scale, amax); y_scale is present only in dynamic mode.

    output_amax defaults to True in dynamic mode and False in static mode.
    For dst_type=34, y is torch.uint8 containing HIFLOAT8 bit patterns.
    """
    emit_amax = (scale is None) if output_amax is None else output_amax
    module = _builder.load()
    return module.grouped_quant_max_v2(x, scale, group_list, emit_amax,
                                       round_mode, dst_type, dst_type_max)
