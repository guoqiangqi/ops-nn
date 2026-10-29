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

import torch

from atk.configs.dataset_config import InputDataset
from atk.tasks.api_execute import register
from atk.tasks.api_execute.base_api import BaseApi


@register("aclnn_softmax_cross_entropy_with_logits")
class SoftmaxCrossEntropyWithLogitsApi(BaseApi):
    def __call__(self, input_data: InputDataset, with_output: bool = False):
        input_features = input_data.kwargs["features"]
        input_labels = input_data.kwargs["labels"]

        data_max = input_features.max(dim=-1, keepdim=True).values
        data_sub = input_features - data_max
        data_exp = torch.exp(data_sub)
        data_sum = data_exp.sum(dim=-1, keepdim=True)
        data_div = data_exp / data_sum  # softmax输出

        # log_softmax
        data_log = data_sub - torch.log(data_sum)

        # 交叉熵损失
        data_mul = data_log * input_labels
        data_muls = data_mul * (-1)
        loss = data_muls.sum(dim=-1, keepdim=True).reshape(-1)
        # 反向传播梯度
        backprop = data_div - input_labels

        return loss, backprop

    def get_cpp_func_signature_type(self):
        return "aclnnStatus aclnnSoftmaxCrossEntropyWithLogitsGetWorkspaceSize(const aclTensor* features, aclTensor* labels, aclTensor* loss, aclTensor* backprop, uint64_t* workspaceSize,aclOpExecutor** executor)"


@register("aclnn_softmax_cross_entropy_with_logits_boundary")
class SoftmaxCrossEntropyWithLogitsBoundaryApi(BaseApi):
    """边界参考：与正常数值参考同一稳定 softmax 数学（issue-176 FR-21 整改）。

    整改内容：
    - CPU 分支原返回全零占位（torch.zeros），无法见证真实精度 → 改为真实计算；
    - 原 pyaclnn 分支引用未绑定变量 loss/backprop（运行必崩的不可达残骸）→ 删除；
      ATK 执行器按 device 派发，非 CPU 设备的参考计算走与正常参考一致的路径。
    """

    def __call__(self, input_data: InputDataset, with_output: bool = False):
        input_features = input_data.kwargs["features"]
        input_labels = input_data.kwargs["labels"]

        data_max = input_features.max(dim=-1, keepdim=True).values
        data_sub = input_features - data_max
        data_exp = torch.exp(data_sub)
        data_sum = data_exp.sum(dim=-1, keepdim=True)
        data_div = data_exp / data_sum

        data_log = data_sub - torch.log(data_sum)
        loss = (data_log * input_labels * (-1)).sum(dim=-1, keepdim=True).reshape(-1)
        backprop = data_div - input_labels

        return loss, backprop

    def get_cpp_func_signature_type(self):
        return "aclnnStatus aclnnSoftmaxCrossEntropyWithLogitsGetWorkspaceSize(const aclTensor* features, aclTensor* labels, aclTensor* loss, aclTensor* backprop, uint64_t* workspaceSize,aclOpExecutor** executor)"


@register("aclnn_softmax_cross_entropy_with_logits_discontinuous")
class SoftmaxCrossEntropyWithLogitsDiscontinuousApi(BaseApi):
    def __call__(self, input_data: InputDataset, with_output: bool = False):
        input_features = input_data.kwargs["features"]
        input_labels = input_data.kwargs["labels"]

        data_max = input_features.max(dim=-1, keepdim=True).values
        data_sub = input_features - data_max
        data_exp = torch.exp(data_sub)
        data_sum = data_exp.sum(dim=-1, keepdim=True)
        data_div = data_exp / data_sum  # softmax输出

        # log_softmax
        data_log = data_sub - torch.log(data_sum)

        # 交叉熵损失
        data_mul = data_log * input_labels
        data_muls = data_mul * (-1)
        loss = data_muls.sum(dim=-1, keepdim=True).reshape(-1)
        # 反向传播梯度
        backprop = data_div - input_labels

        return loss, backprop

    def get_cpp_func_signature_type(self):
        return "aclnnStatus aclnnSoftmaxCrossEntropyWithLogitsGetWorkspaceSize(const aclTensor* features, aclTensor* labels, aclTensor* loss, aclTensor* backprop, uint64_t* workspaceSize,aclOpExecutor** executor)"

    def init_by_input_data(self, input_data: InputDataset):
        origin_shape = input_data.kwargs["features"].shape
        if len(input_data.kwargs["features"].shape) == 2:
            input_data.kwargs["features"].transpose_(0, 1)
            input_data.kwargs["features"] = input_data.kwargs["features"].reshape(
                origin_shape
            )
        if len(input_data.kwargs["labels"].shape) == 2:
            origin_labels_shape = input_data.kwargs["labels"].shape
            input_data.kwargs["labels"].transpose_(0, 1)
            input_data.kwargs["labels"] = input_data.kwargs["labels"].reshape(
                origin_labels_shape
            )


@register("aclnn_softmax_cross_entropy_with_logits_exp")
class SoftmaxCrossEntropyWithLogitsExpApi(BaseApi):
    """指数/空输入参考（issue-176 FR-21 整改：空输入分支返回形状合同一致的输出）。

    整改内容：原空输入分支返回 0 维标量 loss（torch.tensor(0.0)），不符合
    loss [batch] / backprop [batch, class] 的输出合同 → 按输入形状生成一致的空/常规输出。
    """

    def __call__(self, input_data: InputDataset, with_output: bool = False):
        input_features = input_data.kwargs.get("features", None)
        input_labels = input_data.kwargs.get("labels", None)

        # 空输入：按形状合同返回一致的空输出（不做占位数值）
        if (
            input_features is None
            or input_labels is None
            or input_features.numel() == 0
            or input_labels.numel() == 0
        ):
            dtype = (
                input_features.dtype if input_features is not None else torch.float32
            )
            if input_features is not None and input_features.dim() >= 1:
                loss_shape = list(input_features.shape)[:-1]
                backprop = torch.empty_like(input_features)
            else:
                loss_shape = [0]
                backprop = torch.empty(0, dtype=dtype)
            loss = torch.empty(loss_shape, dtype=dtype)
            return loss, backprop

        data_max = input_features.max(dim=-1, keepdim=True).values
        data_sub = input_features - data_max
        data_exp = torch.exp(data_sub)
        data_sum = data_exp.sum(dim=-1, keepdim=True)
        data_div = data_exp / data_sum  # softmax输出

        # log_softmax
        data_log = data_sub - torch.log(data_sum)

        # 交叉熵损失
        data_mul = data_log * input_labels
        data_muls = data_mul * (-1)
        loss = data_muls.sum(dim=-1, keepdim=True).reshape(-1)

        # 反向传播梯度
        backprop = data_div - input_labels

        return loss, backprop

    def get_cpp_func_signature_type(self):
        return "aclnnStatus aclnnSoftmaxCrossEntropyWithLogitsGetWorkspaceSize(const aclTensor* features, aclTensor* labels, aclTensor* loss, aclTensor* backprop, uint64_t* workspaceSize,aclOpExecutor** executor)"
