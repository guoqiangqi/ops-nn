# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import sys


__all__ = ["npu_grouped_dynamic_mx_quant_with_dual_axis"]

_MODULE_NAME = "grouped_dynamic_mx_quant_with_dual_axis"
_impl = sys.modules.get(_MODULE_NAME)
if _impl is None:
    from . import grouped_dynamic_mx_quant_with_dual_axis as _impl

npu_grouped_dynamic_mx_quant_with_dual_axis = (
    _impl.npu_grouped_dynamic_mx_quant_with_dual_axis
)

del _impl
