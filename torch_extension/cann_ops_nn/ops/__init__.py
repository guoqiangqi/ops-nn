# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

from .matmul import fused_mat_mul, mat_mul_v3
from .graph_convert.graph_convert_fused_mat_mul import convert_fused_mat_mul
from .graph_convert.graph_convert_mat_mul_v3 import convert_mat_mul_v3
from .quant import swiglu_group_grad
from .graph_convert.graph_convert_swiglu_group_grad import convert_swiglu_group_grad
