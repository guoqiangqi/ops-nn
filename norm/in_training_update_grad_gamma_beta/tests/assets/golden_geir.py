#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""GEIR three-way precision and compiled competitor performance TestSpec."""

import sys
from pathlib import Path


_ASSET_DIR = str(Path(__file__).resolve().parent)
if _ASSET_DIR not in sys.path:
    sys.path.insert(0, _ASSET_DIR)

import golden as _golden  # noqa: E402


_STATIC_COMPILED_COMPETITOR = None


class _TorchGeirCompetitor:
    """Shape-specialized compiled Torch composition without an eager fallback."""

    def __init__(self, **kwargs):
        del kwargs

    def __call__(self, res_gamma, res_beta, **kwargs):
        global _STATIC_COMPILED_COMPETITOR
        del kwargs
        if _STATIC_COMPILED_COMPETITOR is None:
            _STATIC_COMPILED_COMPETITOR = _golden.torch.compile(
                _golden._torch_competitor,
                dynamic=False,
                fullgraph=True,
                mode="reduce-overhead",
            )
        return _STATIC_COMPILED_COMPETITOR(res_gamma, res_beta)


class INTrainingUpdateGradGammaBetaGeirSpec:
    """CPU FP64 golden versus GEIR NPU output and compiled Torch output."""

    def golden(res_gamma, res_beta, **kwargs):
        return _golden._kernel_golden(res_gamma, res_beta, **kwargs)

    third_party = {"torch": _TorchGeirCompetitor}
    tolerance = {
        "float32": {"standard": "cross_check", "level": "L1"},
    }


class InTrainingUpdateGradGammaBetaTestSpec(INTrainingUpdateGradGammaBetaGeirSpec):
    """Direct-file entry point; directory loading is owned by golden.py."""
