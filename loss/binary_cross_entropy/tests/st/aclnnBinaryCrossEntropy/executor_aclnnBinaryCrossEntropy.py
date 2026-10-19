#!/usr/bin/env python3
# -- coding: utf-8 --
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
import torch.nn.functional as F
from atk.configs.results_config import TaskResult
from atk.tasks.api_execute import register
from atk.tasks.api_execute.base_api import BaseApi
from atk.tasks.dataset.base_dataset import OpsDataset


@register
class Executor(BaseApi):
    """
    ATK executor for aclnnBinaryCrossEntropy.
    Uses torch.nn.functional.binary_cross_entropy as golden reference.
    """

    def __init__(self):
        super().__init__()

    def parse_args(self, args_map):
        """
        Parse arguments from ATK test case.

        Args:
            args_map: Dictionary containing test case arguments

        Returns:
            Tuple of (inputs_dict, outputs_dict, args_dict)
        """
        inputs = {
            "x": args_map.get("x"),
            "target": args_map.get("target"),
            "weight": args_map.get("weight"),
        }
        outputs = {"out": args_map.get("out")}
        args = {"reduction": args_map.get("reduction", 1)}
        return inputs, outputs, args

    def compute_npu(self, dataset: OpsDataset, **kwargs) -> TaskResult:
        """
        Compute NPU result using aclnn interface.

        Args:
            dataset: OpsDataset containing input tensors
            **kwargs: Additional arguments

        Returns:
            TaskResult containing output tensors
        """
        _, outputs, _ = self.parse_args(dataset.args_map)

        # Call aclnn interface (placeholder for actual aclnn call)
        # In real ATK tests, this would call the actual NPU operator
        out = outputs["out"]

        return TaskResult({"out": out})

    def compute_golden(self, dataset: OpsDataset, **kwargs) -> TaskResult:
        """
        Compute golden result using torch reference implementation.

        Args:
            dataset: OpsDataset containing input tensors
            **kwargs: Additional arguments

        Returns:
            TaskResult containing golden output
        """
        inputs, outputs, args = self.parse_args(dataset.args_map)

        x = inputs["x"]
        target = inputs["target"]
        weight = inputs.get("weight")
        reduction = args["reduction"]

        # Map reduction int to string
        reduction_map = {0: "none", 1: "mean", 2: "sum"}
        reduction_str = reduction_map.get(reduction, "mean")

        # Get original dtype
        ori_dtype = x.dtype

        # Convert to float32 for computation
        x = x.to(torch.float32)
        target = target.to(torch.float32)
        if weight is not None:
            weight = weight.to(torch.float32)

        # Compute using torch reference
        result = F.binary_cross_entropy(
            x, target, weight=weight, reduction=reduction_str
        )

        # Convert back to original dtype
        result = result.to(ori_dtype)

        return TaskResult({"out": result})
