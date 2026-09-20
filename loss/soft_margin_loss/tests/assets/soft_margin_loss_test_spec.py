#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").

import numpy as np


__spec__ = {"soft_margin_loss": "SoftMarginLossTestSpec"}


class SoftMarginLossTestSpec:
    @staticmethod
    def customize_inputs(input_x, input_y, **kwargs):
        name = kwargs.get("testcase_name", "")
        if "tiny_log1p" in name:
            values = np.array([16.0, 16.5, 17.0, 17.5, 18.0, 20.0, 40.0, 80.0], dtype=np.float32)
            input_x = np.resize(values, input_x.shape).astype(input_x.dtype)
            input_y = np.ones(input_y.shape, dtype=input_y.dtype)
        elif "extreme" in name:
            values = np.array([-60000.0, -100.0, -20.0, 0.0, 20.0, 100.0, 60000.0, 1.0], dtype=np.float32)
            input_x = np.resize(values, input_x.shape).astype(input_x.dtype)
            input_y = np.ones(input_y.shape, dtype=input_y.dtype)
        return input_x, input_y

    @staticmethod
    def golden(input_x, input_y, reduction="mean", **kwargs):
        x = input_x.astype(np.float64)
        target = input_y.astype(np.float64)
        product = x * target
        elementwise = np.maximum(0.0, -product) + np.log1p(np.exp(-np.abs(product)))
        if reduction == "sum":
            result = np.sum(elementwise, dtype=np.float64)
        elif reduction == "mean":
            result = np.mean(elementwise, dtype=np.float64)
        else:
            result = elementwise
        return [np.asarray(result).astype(input_x.dtype)]

    tolerance = {
        "float32": {"standard": "stat_rel_err", "threshold": 1.0e-4},
        "float16": {"standard": "stat_rel_err", "threshold": 1.0e-3},
        "bfloat16": {"standard": "stat_rel_err", "threshold": 4.0e-3},
    }
