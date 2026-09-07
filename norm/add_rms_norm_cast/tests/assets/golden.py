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

import numpy as np
import os


__golden__ = {
    "kernel": {"add_rms_norm_cast": "add_rms_norm_cast_golden"},
    "aclnn": {"aclnnAddRmsNormCast": "aclnn_add_rms_norm_cast_golden"},
}


def aclnn_add_rms_norm_cast_golden(
    x1,
    x2,
    gamma,
    epsilon: float = 1e-6,
    y1Out=None,
    y2Out=None,
    rstdOut=None,
    xOut=None,
    **kwargs,
):
    """
    Golden adapter for aclnnAddRmsNormCast.
    参数名与顺序遵循 aclnn_add_rms_norm_cast.h；输出参数在空Tensor分支用于保留
    调用方预构造的shape和dtype，不参与数值计算。aclnn路径输入转为numpy后复用kernel golden。
    """
    import torch

    def to_numpy(t):
        if t is None:
            return None
        if isinstance(t, torch.Tensor):
            if t.dtype == torch.bfloat16:
                from ml_dtypes import bfloat16 as np_bfloat16

                return t.view(torch.uint16).cpu().numpy().view(np_bfloat16)
            return t.cpu().numpy()
        return t

    x1_np = to_numpy(x1)
    x2_np = to_numpy(x2)
    gamma_np = to_numpy(gamma)

    def empty_output(output, default_dtype):
        if output is None:
            return np.empty(0, dtype=default_dtype)
        output_np = to_numpy(output)
        return np.empty(output_np.shape, dtype=output_np.dtype)

    # 空tensor契约: x1为空tensor时算子不执行计算, 所有输出(含rstd)均为空,
    # golden按调用方传入的输出shape和dtype返回空输出, 避免对0列求均值产生NaN。
    if x1_np is not None and x1_np.size == 0:
        out_dtype = x1_np.dtype
        return (
            empty_output(y1Out, np.float32),
            empty_output(y2Out, out_dtype),
            empty_output(rstdOut, np.float32),
            empty_output(xOut, out_dtype),
        )

    return add_rms_norm_cast_golden(x1_np, x2_np, gamma_np, epsilon, **kwargs)


def add_rms_norm_cast_golden(
    x1,
    x2,
    gamma,  # inputs
    epsilon: float = 1e-6,  # attributes
    **kwargs,
):
    """
    Golden function for add_rms_norm_cast.
    All the parameters (names and order) follow @add_rms_norm_cast_def.cpp without outputs.
    All the input Tensors are numpy.ndarray.

    Args:
        **kwargs: {input,output}_{dtypes,ori_shapes,formats,ori_formats},
                  full_soc_version, short_soc_version, testcase_name

    Returns:
        Output tensor
    """
    from pathlib import Path

    current_file = Path(__file__).resolve()
    target_file = Path(
        os.path.join(
            current_file.parent,
            "..",
            "..",
            "..",
            "add_rms_norm",
            "tests",
            "assets",
            "golden.py",
        )
    ).resolve()

    add_rms_norm = import_from_path("golden", target_file)

    kwargs.update({"_post_action": "cast"})
    return add_rms_norm.add_rms_norm_golden(x1, x2, gamma, epsilon, **kwargs)


def import_from_path(module_name, file_path):
    """import module dynamicly"""
    import importlib.util

    spec = importlib.util.spec_from_file_location(module_name, file_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
