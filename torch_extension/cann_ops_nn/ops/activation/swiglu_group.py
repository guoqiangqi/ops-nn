# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import torch
import torch_npu
from torch.library import impl

from cann_ops_nn.op_builder import OpBuilder, get_as_library


class SwigluGroupOpBuilder(OpBuilder):
    def __init__(self):
        super().__init__("swiglu_group")
        self._ensure_initialized()

    def sources(self):
        return ["csrc/activation/swiglu_group.cpp", "csrc/common/aclnn_common.cpp"]

    def schema(self) -> str:
        return (
            "swiglu_group(Tensor x, *, Tensor? weight=None, Tensor? group_index=None, "
            "float clamp_limit=-1.0) -> Tensor"
        )

    def register_meta(self):
        @impl(get_as_library(), self.name, "Meta")
        def swiglu_group_meta(x, *, weight=None, group_index=None, clamp_limit=-1.0):
            torch._check(x.dim() > 0, lambda: "x rank should be greater than 0.")
            torch._check(x.size(-1) % 2 == 0, lambda: "x last dim should be divisible by 2.")
            if weight is not None:
                torch._check(weight.dtype == torch.float32, lambda: "weight dtype should be float32.")
                bs = 1
                for dim in x.shape[:-1]:
                    bs *= dim
                torch._check(weight.numel() == bs, lambda: "weight numel should equal x outer dim product.")
            if group_index is not None:
                torch._check(group_index.dtype == torch.int64, lambda: "group_index dtype should be int64.")
            y_shape = list(x.shape)
            y_shape[-1] //= 2
            return x.new_empty(y_shape)


builder = SwigluGroupOpBuilder()


@impl(get_as_library(), builder.name, "PrivateUse1")
def swiglu_group(x, *, weight=None, group_index=None, clamp_limit=-1.0):
    return builder.load().swiglu_group(x, weight, group_index, clamp_limit)
