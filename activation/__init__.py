# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import logging

_logger = logging.getLogger(__name__)

_failed_ops = {}

__all__ = [
    "situ_glu",
    "situ_glu_grad",
    "swiglu_group",
    "swiglu_group_backward",
    "swiglu_group_grad",
    "cla_gate_quant",
    "swiglu_group_quant",
]

try:
    from .situ_glu import situ_glu
except (ImportError, RuntimeError) as _load_err:
    _failed_ops["situ_glu"] = _load_err
    _logger.error("Failed to load op 'situ_glu': %s", _load_err)
try:
    from .situ_glu_grad import situ_glu_grad
except (ImportError, RuntimeError) as _load_err:
    _failed_ops["situ_glu_grad"] = _load_err
    _logger.error("Failed to load op 'situ_glu_grad': %s", _load_err)
try:
    from .swiglu_group import swiglu_group
except (ImportError, RuntimeError) as _load_err:
    _failed_ops["swiglu_group"] = _load_err
    _logger.error("Failed to load op 'swiglu_group': %s", _load_err)
try:
    from .swiglu_group_grad import swiglu_group_backward, swiglu_group_grad
except (ImportError, RuntimeError) as _load_err:
    _failed_ops["swiglu_group_grad"] = _load_err
    _logger.error("Failed to load op 'swiglu_group_grad': %s", _load_err)
try:
    from .cla_gate_quant import cla_gate_quant
except (ImportError, RuntimeError) as _load_err:
    _failed_ops["cla_gate_quant"] = _load_err
    _logger.error("Failed to load op 'cla_gate_quant': %s", _load_err)
try:
    from .swiglu_group_quant import swiglu_group_quant
except (ImportError, RuntimeError) as _load_err:
    _failed_ops["swiglu_group_quant"] = _load_err
    _logger.error("Failed to load op 'swiglu_group_quant': %s", _load_err)


def __getattr__(name):
    _err = _failed_ops.get(name)
    if _err is not None:
        raise ImportError("op '%s' failed to load: %s" % (name, _err)) from _err
    raise AttributeError("module %r has no attribute %r" % (__name__, name))
