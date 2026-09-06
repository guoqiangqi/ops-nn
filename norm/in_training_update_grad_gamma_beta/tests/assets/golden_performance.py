#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Performance TestSpec using only public TTK extension points."""

import sys
from pathlib import Path


_ASSET_DIR = str(Path(__file__).resolve().parent)
if _ASSET_DIR not in sys.path:
    sys.path.insert(0, _ASSET_DIR)

import golden as _golden  # noqa: E402


_STATIC_COMPILED_COMPETITOR = None


class _TorchStaticPerformance:
    """Shape-specialized compiled Torch composition for the GPU competitor."""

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


class INTrainingUpdateGradGammaBetaPerformanceSpec(
    _golden.INTrainingUpdateGradGammaBetaSpec
):
    """Keep performance collection decoupled from TTK private runtime classes."""

    third_party = {"torch": _TorchStaticPerformance}
    tolerance = {
        "float32": {"standard": "stat_rel_err"},
    }


class InTrainingUpdateGradGammaBetaTestSpec(
    INTrainingUpdateGradGammaBetaPerformanceSpec
):
    """Direct-file entry point; directory loading is owned by golden.py."""
