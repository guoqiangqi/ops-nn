#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""ATK executors for aclnnNLLLoss (negative log-likelihood loss).

Two executors are registered:
  * golden  BaseApi      -> json api_type      "function_nll_loss"
  * aclnn   AclnnBaseApi  -> json aclnn_api_type "aclnn_function_nll_loss"

aclnn L2 signature (argument order drives the json inputs order):
  aclnnNLLLossGetWorkspaceSize(self, target, weight, reduction, ignoreIndex,
                               out, totalWeightOut, workspaceSize, executor)
`out` and `totalWeightOut` are outputs; they are appended after the declared
inputs by AclnnBaseApi.init_by_input_data (derived from the golden outputs), so
the json only declares self/target/weight/reduction/ignoreIndex.
"""

import torch

from atk.configs.dataset_config import InputDataset
from atk.tasks.api_execute import register
from atk.tasks.api_execute.base_api import BaseApi
from atk.tasks.api_execute.aclnn_base_api import AclnnBaseApi

# reduction enum shared with torch.ops.aten.nll_loss_forward: 0=none, 1=mean, 2=sum
REDUCTION_NONE = 0

NLLLOSS_SIGNATURE = (
    "aclnnStatus aclnnNLLLossGetWorkspaceSize("
    "const aclTensor* self, const aclTensor* target, const aclTensor* weight, "
    "int64_t reduction, int64_t ignoreIndex, "
    "aclTensor* out, aclTensor* totalWeightOut, "
    "uint64_t* workspaceSize, aclOpExecutor** executor)"
)


@register("function_nll_loss")
class NllLossGoldenApi(BaseApi):
    """CPU fp32 golden via torch.ops.aten.nll_loss_forward."""

    def __call__(self, input_data: InputDataset, with_output: bool = False):
        x = input_data.kwargs["self"]
        target = input_data.kwargs["target"]
        weight = input_data.kwargs["weight"]
        reduction = int(input_data.kwargs["reduction"])
        ignore_index = int(input_data.kwargs["ignoreIndex"])
        out_dtype = x.dtype

        # fp32 reference; target upcast to int64 to cover int32/int64/uint8 inputs.
        out, total_weight = torch.ops.aten.nll_loss_forward(
            x.float(), target.long(), weight.float(), reduction, ignore_index
        )

        out = out.reshape(-1)
        total_weight = total_weight.reshape(-1)
        # torch aligns all-ignored mean (0/0) to nan; the op returns 0 there.
        out = torch.nan_to_num(out, nan=0.0)
        if reduction == REDUCTION_NONE:
            # reduction=none: aclnn never fills totalWeightOut -> neutralize both sides.
            total_weight = total_weight.zero_()

        out = out.to(out_dtype).contiguous()
        total_weight = total_weight.to(out_dtype).contiguous()
        return out, total_weight

    def get_cpp_func_signature_type(self):
        return NLLLOSS_SIGNATURE


@register("aclnn_function_nll_loss")
class NllLossAclnnApi(AclnnBaseApi):
    """Calls aclnnNLLLoss on the NPU and returns (out, totalWeightOut)."""

    def init_by_input_data(self, input_data: InputDataset):
        self._reduction = int(input_data.kwargs["reduction"])
        # out / totalWeightOut share self's dtype (aclnn semantics).
        self_dtype = str(input_data.kwargs["self"].dtype)
        for output_data in self.task_result.output_info_list:
            output_data.dtype = self_dtype
        return super().init_by_input_data(input_data)

    def after_call(self, output_packages):
        out, total_weight = super().after_call(output_packages)
        if self._reduction == REDUCTION_NONE:
            total_weight = total_weight.zero_()
        return out, total_weight

    def get_cpp_func_signature_type(self):
        return NLLLOSS_SIGNATURE
