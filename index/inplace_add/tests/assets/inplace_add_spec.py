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

"""TTK TestSpec adapter for the repository-standard golden/input plugins."""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path


def _load_sibling(module_name):
    module_path = Path(__file__).with_name(f"{module_name}.py")
    module_spec = spec_from_file_location(f"inplace_add_{module_name}", module_path)
    if module_spec is None or module_spec.loader is None:
        raise ImportError(f"failed to load InplaceAdd TTK asset: {module_path}")
    module = module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    return module


inplace_add_golden = _load_sibling("golden").inplace_add_golden
inplace_add_input = _load_sibling("input").inplace_add_input


class InplaceAddTestSpec:
    """Golden and deterministic index generation for ``ttk kernel``."""

    def golden(x, indices, v, **kwargs):
        return [inplace_add_golden(x, indices, v, **kwargs)]

    def customize_inputs(x, indices, v, **kwargs):
        return tuple(inplace_add_input(x, indices, v, **kwargs))


__spec__ = {"inplace_add": "InplaceAddTestSpec"}
