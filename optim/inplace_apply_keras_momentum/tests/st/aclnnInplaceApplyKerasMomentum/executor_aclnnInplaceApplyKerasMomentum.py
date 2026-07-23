#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

import os
import sys

import numpy as np

_golden_dir = os.path.join(os.path.dirname(__file__), "..", "..", "assets")
if _golden_dir not in sys.path:
    sys.path.insert(0, _golden_dir)
from golden import golden_apply_keras_momentum

from atk.configs.dataset_config import InputDataset
from atk.configs.results_config import TaskResult
from atk.tasks.api_execute import register
from atk.tasks.api_execute.base_api import BaseApi
from atk.tasks.api_execute.aclnn_base_api import AclnnBaseApi
from atk.tasks.dataset.base_dataset import OpsDataset
from atk.tasks.backends.lib_interface.acl_wrapper import AclTensorStruct, AclFormat


@register("aclnn_inplace_apply_keras_momentum")
class InplaceApplyKerasMomentumApi(BaseApi):
    def init_by_input_data(self, input_data: InputDataset):
        pass

    def __call__(self, input_data: InputDataset, with_output: bool = False):
        var = input_data.kwargs["var"]
        accum = input_data.kwargs["accum"]
        lr = input_data.kwargs["lr"]
        grad = input_data.kwargs["grad"]
        momentum = input_data.kwargs["momentum"]
        use_nesterov = input_data.kwargs.get("use_nesterov", False)

        if self.device == "cpu":
            lr_scalar = float(np.asarray(lr).flatten()[0])
            momentum_scalar = float(np.asarray(momentum).flatten()[0])
            var_new, accum_new = golden_apply_keras_momentum(
                var, accum, lr_scalar, grad, momentum_scalar, use_nesterov)
            return var_new, accum_new
        return None, None


@register("sample_aclnn_api")
class SampleAclnnApi(AclnnBaseApi):
    def init_by_input_data(self, input_data: InputDataset):
        del input_data.kwargs["use_locking"]
        del input_data.kwargs["use_nesterov"]
        input_args, output_packages = super().init_by_input_data(input_data)
        return input_args, output_packages

    def after_call(self, output_packages):
        output1, output2 = super().after_call(output_packages)
        return output1, output2
