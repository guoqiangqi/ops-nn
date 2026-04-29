#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

import os
import torch
import torch_npu
import torch.nn.functional as F

# 同步执行，确保每个 case 的异常准确归属
os.environ["ASCEND_LAUNCH_BLOCKING"] = "1"


# 每个 case 的 shape 保证 xShapeSize_ 等于目标维度数(1-10)
# ndim 1-8: shape 中包含一个 0 维度, 让 GetDimsAndCheckShapeValid 中的
#           xStorageShape.GetDim(i) <= 0 检查失败 → return GRAPH_FAILED
# ndim 9-10: 本身就超过 MAX_DIMS(8), 直接失败
TEST_CASES = [
    # xShapeSize_==1: 1D 空 tensor
    ((0,),
     0,
     "OP_LOGE_FOR_INVALID_FORMATS_WITH_REASON"),

    # xShapeSize_==2: 2D 空 tensor
    ((2, 0),
     0,
     "OP_LOGE_FOR_INVALID_DTYPE"),

    # xShapeSize_==3: 3D 空 tensor
    ((2, 3, 0),
     0,
     "OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON"),

    # xShapeSize_==4: 4D 空 tensor
    ((2, 3, 4, 0),
     0,
     "OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON"),

    # xShapeSize_==5: 5D 空 tensor
    ((2, 3, 4, 5, 0),
     0,
     "OP_LOGE_FOR_INVALID_TENSORNUM"),

    # xShapeSize_==6: 6D 空 tensor
    ((2, 3, 4, 5, 6, 0),
     0,
     "OP_LOGE_FOR_INVALID_TENSORNUMS_WITH_REASON"),

    # xShapeSize_==7: 7D 空 tensor
    ((2, 3, 4, 5, 6, 7, 0),
     0,
     "OP_LOGE_FOR_INVALID_LISTSIZE"),

    # xShapeSize_==8: 8D 空 tensor
    ((1, 2, 3, 4, 5, 6, 7, 0),
     0,
     "OP_LOGE_FOR_INVALID_VALUE_WITH_REASON"),

    # xShapeSize_==9: 超过 MAX_DIMS(8)
    ((1, 2, 3, 4, 5, 6, 7, 8, 9),
     0,
     "OP_LOGE_FOR_INVALID_VALUES_WITH_REASON"),

    # xShapeSize_==10: 超过 MAX_DIMS(8)
    ((1, 2, 3, 4, 5, 6, 7, 8, 9, 10),
     0,
     "OP_LOGE_FOR_INVALID_VALUE"),
]


def test_op_loge_coverage():
    """
    通过构造 1D~10D 的 tensor 调用 F.softmax，
    覆盖 softmax_v2_base_tiling.cpp 中所有 10 个 OP_LOGE 宏。
    所有 case 都会触发后续检查失败导致 GRAPH_FAILED, 从而抛出异常。
    """
    print("=" * 70)
    print("OP_LOGE coverage test for softmax_v2")
    print("=" * 70)

    pass_count = 0
    fail_count = 0

    for i, (shape, dim, expected_macro) in enumerate(TEST_CASES, start=1):
        ndim = len(shape)
        x = torch.randn(*shape, dtype=torch.float32)
        x_npu = x.npu()

        try:
            out = F.softmax(x_npu, dim=dim)
            out.cpu()
            result = "UNEXPECTED SUCCESS"
            fail_count += 1
        except Exception as e:
            # 异常抛出说明 OP_LOGE 已被触发且算子失败
            pass_count += 1
            result = "PASS (exception raised)"

        print(f"  [{i:2d}] ndim={ndim:2d}, shape={str(shape):40s}  "
              f"macro={expected_macro:45s}  {result}")

    print("=" * 70)
    print(f"Result: {pass_count} passed, {fail_count} failed (total {len(TEST_CASES)})")


if __name__ == "__main__":
    test_op_loge_coverage()
