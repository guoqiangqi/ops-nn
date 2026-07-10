#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

import ctypes

import torch
from atk.configs.dataset_config import InputDataset
from atk.configs.results_config import TaskResult
from atk.tasks.api_execute import register
from atk.tasks.api_execute.aclnn_base_api import AclnnBaseApi
from atk.tasks.api_execute.base_api import BaseApi


def _swiglu_group_backward_golden(grad_y, x, weight=None, y_origin=None, group_index=None, clamp_limit=0.0):
    grad_y_f = grad_y.to(torch.float32)
    x_f = x.to(torch.float32)
    hidden = x_f.shape[-1] // 2
    gate = x_f[..., :hidden]
    up = x_f[..., hidden:]

    if clamp_limit > 0:
        gate_tilde = torch.minimum(gate, torch.tensor(float(clamp_limit), dtype=torch.float32))
        up_tilde = torch.clamp(up, -float(clamp_limit), float(clamp_limit))
        gate_mask = (gate < float(clamp_limit)).to(torch.float32)
        up_mask = ((up > -float(clamp_limit)) & (up < float(clamp_limit))).to(torch.float32)
    else:
        gate_tilde = gate
        up_tilde = up
        gate_mask = torch.ones_like(gate)
        up_mask = torch.ones_like(up)

    total_rows = gate.shape[0]
    if group_index is not None:
        valid_rows = min(int(group_index.sum().item()), total_rows)
        row_mask = torch.zeros((total_rows, 1), dtype=torch.float32)
        row_mask[:valid_rows] = 1.0
    else:
        row_mask = torch.ones((total_rows, 1), dtype=torch.float32)

    weight_f = weight.to(torch.float32) if weight is not None else torch.ones((total_rows, 1), dtype=torch.float32)
    sigmoid = torch.sigmoid(gate_tilde)
    silu = gate_tilde * sigmoid
    silu_grad = sigmoid + silu - silu * sigmoid

    grad_gate = grad_y_f * silu_grad * up_tilde * weight_f * gate_mask * row_mask
    grad_up = grad_y_f * silu * weight_f * up_mask * row_mask
    grad_x = torch.cat([grad_gate, grad_up], dim=-1).to(grad_y.dtype)

    if weight is not None and y_origin is not None:
        grad_weight = torch.sum(grad_y_f * y_origin.to(torch.float32), dim=-1, keepdim=True)
    else:
        grad_weight = torch.empty((0,), dtype=torch.float32)

    return grad_x, grad_weight


@register("function_swiglu_group_backward")
class FunctionSwigluGroupBackward(BaseApi):
    def __init__(self, task_result: TaskResult):
        super().__init__(task_result)

    def __call__(self, input_data: InputDataset, with_output: bool = False):
        return _swiglu_group_backward_golden(
            input_data.kwargs["grad_y"],
            input_data.kwargs["x"],
            input_data.kwargs.get("weight", None),
            input_data.kwargs.get("y_origin", None),
            input_data.kwargs.get("group_index", None),
            input_data.kwargs.get("clamp_limit", 0.0),
        )


@register("torch_swiglu_group_backward")
class TorchSwigluGroupBackward(BaseApi):
    def __init__(self, task_result: TaskResult):
        super().__init__(task_result)

    def __call__(self, input_data: InputDataset, with_output: bool = False):
        import ascend_ops_nn  # noqa: F401

        grad_y = input_data.kwargs["grad_y"].npu()
        x = input_data.kwargs["x"].npu()
        weight = input_data.kwargs.get("weight", None)
        y_origin = input_data.kwargs.get("y_origin", None)
        group_index = input_data.kwargs.get("group_index", None)
        return torch.ops.ascend_ops_nn.swiglu_group_backward(
            grad_y,
            x,
            weight=weight.npu() if weight is not None else None,
            y_origin=y_origin.npu() if y_origin is not None else None,
            group_index=group_index.npu() if group_index is not None else None,
            clamp_limit=input_data.kwargs.get("clamp_limit", 0.0),
        )


@register("aclnn_swiglu_group_backward")
class AclnnSwigluGroupBackward(AclnnBaseApi):
    def __call__(self):
        super().__call__()

    def pre_process_data(self, input_data: InputDataset):
        from atk.tasks.backends.lib_interface.acl_wrapper import AclTensor

        acl_tensor_ptr = ctypes.POINTER(AclTensor)
        null_tensor_ptr = ctypes.cast(ctypes.c_void_p(None), acl_tensor_ptr)
        for optional_name in ("weight", "y_origin", "group_index"):
            if input_data.kwargs.get(optional_name, None) is None:
                input_data.kwargs[optional_name] = null_tensor_ptr

    def init_by_input_data(self, input_data: InputDataset):
        self.pre_process_data(input_data)
        return super().init_by_input_data(input_data)

    def after_call(self, output_packages):
        outputs = []
        for output_pack in output_packages:
            outputs.append(self.acl_tensor_to_torch(output_pack))
        return tuple(outputs)
