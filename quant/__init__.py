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

try:
    from .mx_to_block_mx_quant import mx_to_block_mx_quant
except (ImportError, RuntimeError) as _load_err:
    _failed_ops["mx_to_block_mx_quant"] = _load_err
    _logger.error("Failed to load op 'mx_to_block_mx_quant': %s", _load_err)
try:
    from .dequant_situ_quant import dequant_situ_quant
except (ImportError, RuntimeError) as _load_err:
    _failed_ops["dequant_situ_quant"] = _load_err
    _logger.error("Failed to load op 'dequant_situ_quant': %s", _load_err)
try:
    from .situ_mx_quant import situ_mx_quant
except (ImportError, RuntimeError) as _load_err:
    _failed_ops["situ_mx_quant"] = _load_err
    _logger.error("Failed to load op 'situ_mx_quant': %s", _load_err)
try:
    from .swiglu_hi_f4_quant import swiglu_hi_f4_quant
except (ImportError, RuntimeError) as _load_err:
    _failed_ops["swiglu_hi_f4_quant"] = _load_err
    _logger.error("Failed to load op 'swiglu_hi_f4_quant': %s", _load_err)
try:
    from .dynamic_hi_f4_quant import dynamic_hi_f4_quant
except (ImportError, RuntimeError) as _load_err:
    _failed_ops["dynamic_hi_f4_quant"] = _load_err
    _logger.error("Failed to load op 'dynamic_hi_f4_quant': %s", _load_err)
try:
    from .dynamic_block_hi_f4_quant import dynamic_block_hi_f4_quant
except (ImportError, RuntimeError) as _load_err:
    _failed_ops["dynamic_block_hi_f4_quant"] = _load_err
    _logger.error("Failed to load op 'dynamic_block_hi_f4_quant': %s", _load_err)
try:
    from .grouped_dynamic_hi_f4_quant import grouped_dynamic_hi_f4_quant
except (ImportError, RuntimeError) as _load_err:
    _failed_ops["grouped_dynamic_hi_f4_quant"] = _load_err
    _logger.error("Failed to load op 'grouped_dynamic_hi_f4_quant': %s", _load_err)
try:
    from .anti_hi_f4_quant import anti_hi_f4_quant
except (ImportError, RuntimeError) as _load_err:
    _failed_ops["anti_hi_f4_quant"] = _load_err
    _logger.error("Failed to load op 'anti_hi_f4_quant': %s", _load_err)

__all__ = [
    "mx_to_block_mx_quant",
    "dequant_situ_quant",
    "situ_mx_quant",
    "swiglu_hi_f4_quant",
    "dynamic_hi_f4_quant",
    "dynamic_block_hi_f4_quant",
    "grouped_dynamic_hi_f4_quant",
    "anti_hi_f4_quant",
]


def __getattr__(name):
    _err = _failed_ops.get(name)
    if _err is not None:
        raise ImportError("op '%s' failed to load: %s" % (name, _err)) from _err
    raise AttributeError("module %r has no attribute %r" % (__name__, name))
