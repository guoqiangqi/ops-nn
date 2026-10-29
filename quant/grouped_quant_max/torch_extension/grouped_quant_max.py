"""Minimal PyTorch binding for aclnnGroupedQuantMax (V1), for benchmarking
against GroupedQuantMaxV2 static mode. No torch.library registration: the
JIT-compiled module is called directly."""

from cann_ops_nn.op_builder import OpBuilder


class GroupedQuantMaxV1Builder(OpBuilder):
    def __init__(self):
        super().__init__("grouped_quant_max_v1")

    def sources(self):
        return [self.resolve_source("grouped_quant_max.cpp")]

    def schema(self):
        # Not registered with torch.library; the schema string is unused but
        # required by the builder interface.
        return "grouped_quant_max_v1(Tensor x, Tensor scale, Tensor? group_list, str round_mode, int dst_type) -> (Tensor y, Tensor amax)"

    def register_meta(self):
        pass


_builder = GroupedQuantMaxV1Builder()
_builder._ensure_initialized()


def grouped_quant_max_v1(x, scale, group_list=None, *, round_mode="rint", dst_type=36):
    """V1 static quantization: y = Cast(x * scale[g]), amax always emitted."""
    module = _builder.load()
    return module.grouped_quant_max_v1(x, scale, group_list, round_mode, dst_type)
