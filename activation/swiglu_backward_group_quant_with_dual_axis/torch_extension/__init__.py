# Copyright (c) 2026 Huawei Technologies Co., Ltd.

from .swiglu_backward_group_quant_with_dual_axis import (
    swiglu_backward_group_quant_with_dual_axis,
)
from .graph_convert_swiglu_backward_group_quant_with_dual_axis import (
    convert_swiglu_backward_group_quant_with_dual_axis,
)

__all__ = [
    "swiglu_backward_group_quant_with_dual_axis",
    "convert_swiglu_backward_group_quant_with_dual_axis",
]
