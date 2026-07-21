/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file batch_mat_mul_v4_infershape.cpp
 * \brief
 */
#include "common/op_host/matmul_common_infershape.h"

namespace {
constexpr size_t BATCH_MATMUL_BIAS_IDX = 2;

ge::graphStatus InferShapeForBatchMatMulV4(gert::InferShapeContext* context)
{
    return Ops::NN::InferShapeForBatchMatMul(context, 0, BATCH_MATMUL_BIAS_IDX);
}

ge::graphStatus InferShapeRangeForBatchMatMulV4(gert::InferShapeRangeContext* context)
{
    return Ops::NN::InferShapeRangeForBatchMatMul(context, 0, BATCH_MATMUL_BIAS_IDX);
}
} // namespace

namespace ops {
IMPL_OP_INFERSHAPE(BatchMatMulV4)
    .InferShape(InferShapeForBatchMatMulV4)
    .InferShapeRange(InferShapeRangeForBatchMatMulV4)
    .PrivateAttr("enable_uncache", (int64_t)0L)
    .PrivateAttr("fixed_shift_value", (int64_t)0L);
} // namespace ops
