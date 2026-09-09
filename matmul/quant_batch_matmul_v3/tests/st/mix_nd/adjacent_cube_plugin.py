#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Expose the repository's existing Cube reference to TTK 3.0.0."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "assets"))
from qbmmv3_kernel_golden import QuantBatchMatmulV3TestSpec

golden = QuantBatchMatmulV3TestSpec.golden
inputs = QuantBatchMatmulV3TestSpec.customize_inputs
__spec__ = {"quant_batch_matmul_v3": "QuantBatchMatmulV3TestSpec"}
__golden__ = {"kernel": {"quant_batch_matmul_v3": "golden"}}
__input__ = {"kernel": {"quant_batch_matmul_v3": "inputs"}}
