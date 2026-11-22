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
import torch

from atk.configs.dataset_config import InputDataset
from atk.tasks.api_execute import register
from atk.tasks.api_execute.base_api import BaseApi
from atk.tasks.backends.lib_interface.acl_wrapper import AclFormat


def _resolve_api(api_name: str):
    if not isinstance(api_name, str) or not api_name:
        raise ValueError(f"Invalid api_name: {api_name!r}")
    parts = api_name.split(".")
    if any(not part.isidentifier() for part in parts):
        raise ValueError(f"Unsafe api_name: {api_name!r}")
    if parts[0] != "torch":
        raise ValueError(f"Unsupported api_name root: {parts[0]!r}")
    obj = torch
    for attr in parts[1:]:
        if attr.startswith("__"):
            raise ValueError(f"Disallowed dunder attribute in api_name: {api_name!r}")
        obj = getattr(obj, attr)
    if not callable(obj):
        raise ValueError(f"Resolved api_name is not callable: {api_name!r}")
    return obj


@register("aclnn_adaptiveavgpool3d")
class AclnnAdaptiveAvgPool3dApi(BaseApi):
    def __call__(self, input_data: InputDataset, with_output: bool = False):
        output = None
        if not with_output:
            if self.device == "npu":
                torch.npu.set_compile_mode(jit_compile=False)
                output = _resolve_api(self.api_name)(
                    *input_data.args, **input_data.kwargs
                )
            else:
                model = _resolve_api(self.api_name)(input_data.kwargs["outputSize"])
                output = model(input_data.kwargs["input"])
                return output

        if self.device == "cpu":
            model = _resolve_api(self.api_name)(input_data.kwargs["outputSize"])
            output = model(input_data.kwargs["input"])
            return output

        if self.device == "gpu":
            model = _resolve_api(self.api_name)(input_data.kwargs["outputSize"])
            output = model(input_data.kwargs["input"])
            return output

        if self.device == "npu":
            if self.device_id == 0:
                torch.npu.set_compile_mode(jit_compile=False)
                output = _resolve_api(self.api_name)(
                    *input_data.args, **input_data.kwargs
                )
            elif self.device_id == 1:
                torch.npu.set_compile_mode(jit_compile=True)
                model = _resolve_api(self.api_name)(input_data.kwargs["outputSize"])
                output = model(input_data.kwargs["input"])
            return output

        if self.output is None:
            output = _resolve_api(self.api_name)(*input_data.args, **input_data.kwargs)
        else:
            if isinstance(self.output, int):
                output = input_data.args[self.output]
            elif isinstance(self.output, str):
                output = input_data.kwargs[self.output]
            else:
                raise ValueError(f"self.output {self.output} value is error")
        return output

    def get_format(self, input_data: InputDataset, index=None, name=None):
        if len(input_data.kwargs["input"].shape) == 4:
            return AclFormat.ACL_FORMAT_ND
        return AclFormat.ACL_FORMAT_NCDHW
