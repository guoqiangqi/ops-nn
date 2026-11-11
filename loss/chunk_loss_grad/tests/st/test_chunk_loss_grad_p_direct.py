# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""P split-M epilogue tails against the unchanged independent CPU FP64 math."""

import pytest
import torch

from test_chunk_loss_grad_cv_direct import check
from test_chunk_loss_grad_schedule import make_args


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("hidden", [271, 272, 273, 511, 512])
def test_p_direct_h_tail(hidden, dtype):
    # Three N fragments, V tail2 (one real row per AIV), and H tail
    # 15/16/17/255/256. This rotates the shared L/P slot counter across tasks.
    check(make_args((257, hidden, 4098), dtype))
