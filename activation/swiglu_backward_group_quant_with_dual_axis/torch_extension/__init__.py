# Copyright (c) 2026 Huawei Technologies Co., Ltd.

from .swiglu_backward_group_quant_with_dual_axis import (
    swiglu_group_dual_quant_backward,
)
from .graph_convert_swiglu_backward_group_quant_with_dual_axis import (
    convert_swiglu_group_dual_quant_backward,
)

__all__ = [
    "swiglu_group_dual_quant_backward",
    "convert_swiglu_group_dual_quant_backward",
]
