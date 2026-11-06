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
    from .quant_matmul_activation_quant import quant_matmul_activation_quant
except (ImportError, RuntimeError) as _load_err:
    _failed_ops["quant_matmul_activation_quant"] = _load_err
    _logger.error("Failed to load op 'quant_matmul_activation_quant': %s", _load_err)
try:
    from .flat_quant import flat_quant
except (ImportError, RuntimeError) as _load_err:
    _failed_ops["flat_quant"] = _load_err
    _logger.error("Failed to load op 'flat_quant': %s", _load_err)
try:
    from .rotate_quant import rotate_quant
except (ImportError, RuntimeError) as _load_err:
    _failed_ops["rotate_quant"] = _load_err
    _logger.error("Failed to load op 'rotate_quant': %s", _load_err)
try:
    from .transpose_batch_mat_mul import transpose_batch_mat_mul
except (ImportError, RuntimeError) as _load_err:
    _failed_ops["transpose_batch_mat_mul"] = _load_err
    _logger.error("Failed to load op 'transpose_batch_mat_mul': %s", _load_err)
try:
    from .transpose_quant_batch_mat_mul import transpose_quant_batch_mat_mul
except (ImportError, RuntimeError) as _load_err:
    _failed_ops["transpose_quant_batch_mat_mul"] = _load_err
    _logger.error("Failed to load op 'transpose_quant_batch_mat_mul': %s", _load_err)
try:
    from .confidence_head_fused import confidence_head_fused
except (ImportError, RuntimeError) as _load_err:
    _failed_ops["confidence_head_fused"] = _load_err
    _logger.error("Failed to load op 'confidence_head_fused': %s", _load_err)


__all__ = [
    "quant_matmul_activation_quant",
    "flat_quant",
    "rotate_quant",
    "transpose_batch_mat_mul",
    "transpose_quant_batch_mat_mul",
    "confidence_head_fused",
]


def __getattr__(name):
    _err = _failed_ops.get(name)
    if _err is not None:
        raise ImportError("op '%s' failed to load: %s" % (name, _err)) from _err
    raise AttributeError("module %r has no attribute %r" % (__name__, name))
